from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .reference import AMINO_ACIDS, CODON_TO_AA, CODONS, SYNONYMS


PAD_AA = len(AMINO_ACIDS)
IGNORE_TARGET = -100


@dataclass(frozen=True)
class Config:
    seed: int
    embedding_dim: int
    hidden_dim: int
    lstm_layers: int
    attention_heads: int
    attention_radius: int
    dropout: float
    learning_rate: float
    weight_decay: float
    batch_tokens: int
    max_batch_size: int
    epochs: int
    patience: int
    mixed_precision: bool
    ema_decay: float = 0.0
    context_features: bool = False
    recurrent_window: int = 0
    learning_rate_floor: float = 1.0
    gene_balance_power: float = 0.0
    protein_feature_dim: int = 0

    def __post_init__(self):
        if self.lstm_layers != 2 or self.attention_heads != 4:
            raise ValueError("架构固定为两层 BiLSTM 和四头自注意力。")
        if self.hidden_dim < self.attention_heads or self.hidden_dim % 2:
            raise ValueError("hidden_dim 必须是至少 4 的偶数。")
        if min(self.embedding_dim, self.attention_radius, self.batch_tokens, self.max_batch_size, self.epochs) < 1:
            raise ValueError("维度、注意力半径、批次预算和轮数必须为正数。")
        if self.patience < 0 or not 0 <= self.dropout < 1:
            raise ValueError("patience 必须非负，dropout 必须属于 [0, 1)。")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("学习率必须为正，权重衰减必须非负。")
        if not 0 <= self.ema_decay < 1:
            raise ValueError("ema_decay 必须属于 [0, 1)。")
        if self.recurrent_window < 0 or not 0 <= self.learning_rate_floor <= 1:
            raise ValueError("recurrent_window 必须非负，learning_rate_floor 必须属于 [0, 1]。")
        if not 0 <= self.gene_balance_power <= 1:
            raise ValueError("gene_balance_power 必须属于 [0, 1]。")
        if self.protein_feature_dim < 0:
            raise ValueError("protein_feature_dim 必须非负。")


class FourHeadLocalAttention(nn.Module):
    def __init__(self, width, heads, radius, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.radius = radius
        self.window_size = 2 * radius + 1
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, states, lengths):
        batch, sequence, width = states.shape
        queries, keys, values = self.qkv(states).chunk(3, dim=-1)

        def split_heads(tensor):
            return tensor.reshape(batch, sequence, self.heads, self.head_dim).transpose(1, 2)

        queries = split_heads(queries)
        keys = functional.pad(split_heads(keys), (0, 0, self.radius, self.radius))
        values = functional.pad(split_heads(values), (0, 0, self.radius, self.radius))
        key_windows = keys.unfold(2, self.window_size, 1).permute(0, 1, 2, 4, 3)
        value_windows = values.unfold(2, self.window_size, 1).permute(0, 1, 2, 4, 3)
        scores = torch.einsum("bhld,bhlwd->bhlw", queries, key_windows) * self.scale

        position = torch.arange(sequence, device=states.device)
        offsets = torch.arange(-self.radius, self.radius + 1, device=states.device)
        key_positions = position[:, None] + offsets[None, :]
        valid_keys = (key_positions[None, :, :] >= 0) & (key_positions[None, :, :] < lengths[:, None, None])
        valid_queries = position[None, :] >= lengths[:, None]
        valid_keys[:, :, self.radius] |= valid_queries
        weights = torch.softmax(scores.masked_fill(~valid_keys[:, None, :, :], -torch.inf), dim=-1)
        weights = self.dropout(weights)
        attended = torch.einsum("bhlw,bhlwd->bhld", weights, value_windows)
        attended = attended.transpose(1, 2).reshape(batch, sequence, width)
        return self.output(attended)


class MaskedSiteClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = 2 * config.hidden_dim
        self.recurrent_window = config.recurrent_window
        self.embedding = nn.Embedding(len(AMINO_ACIDS) + 1, config.embedding_dim, padding_idx=PAD_AA)
        self.context = None
        if config.context_features:
            self.context = nn.Sequential(
                nn.Linear(3 * len(AMINO_ACIDS) + 4, config.embedding_dim),
                nn.LayerNorm(config.embedding_dim),
                nn.GELU(),
            )
            self.context_prior = nn.Linear(config.embedding_dim, len(CODONS), bias=False)
        self.encoder = nn.LSTM(
            config.embedding_dim * (2 if config.context_features else 1),
            config.hidden_dim,
            num_layers=config.lstm_layers,
            dropout=config.dropout,
            bidirectional=True,
            batch_first=True,
        )
        self.attention = FourHeadLocalAttention(width, config.attention_heads, config.attention_radius, config.dropout)
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(4 * width, width),
        )
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, len(CODONS))
        self.dropout = nn.Dropout(config.dropout)
        self.protein_projection = None
        if config.protein_feature_dim:
            self.protein_projection = nn.Sequential(
                nn.LayerNorm(config.protein_feature_dim),
                nn.Linear(config.protein_feature_dim, config.embedding_dim, bias=False),
                nn.Dropout(config.dropout),
            )
        self.register_buffer("synonyms", torch.from_numpy(SYNONYMS))

    def encode(self, embedded, lengths):
        if self.recurrent_window:
            batch, sequence, width = embedded.shape
            padded = functional.pad(embedded, (0, 0, 0, -sequence % self.recurrent_window))
            states, _ = self.encoder(padded.reshape(-1, self.recurrent_window, width))
            return states.reshape(batch, padded.shape[1], -1)[:, :sequence]
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=True)
        packed_states, _ = self.encoder(packed)
        states, _ = pad_packed_sequence(packed_states, batch_first=True, total_length=embedded.shape[1])
        return states

    def forward(self, amino_acids, lengths, protein_features=None):
        if amino_acids.ndim != 2 or len(lengths) != amino_acids.shape[0]:
            raise ValueError("输入必须是按长度降序排列的二维氨基酸 batch。")
        if bool((amino_acids[:, :-1] == PAD_AA).logical_and(amino_acids[:, 1:] != PAD_AA).any()):
            raise ValueError("序列 padding 必须是右侧连续填充。")
        embedded = self.embedding(amino_acids)
        if (protein_features is None) != (self.protein_projection is None):
            raise ValueError("模型与冻结蛋白特征的输入配置不一致。")
        if protein_features is not None:
            projected = self.protein_projection(protein_features.to(dtype=embedded.dtype))
            embedded = embedded + projected.masked_fill(amino_acids.eq(PAD_AA).unsqueeze(-1), 0)
        lengths_device = lengths.to(amino_acids.device)
        context = None
        if self.context is not None:
            features, padding = protein_context(amino_acids, lengths_device)
            context = self.context(features).masked_fill(padding, 0)
            embedded = torch.cat((embedded, context.to(embedded.dtype)), dim=-1)
        states = self.encode(embedded, lengths)
        attended = self.attention(states, lengths_device)
        states = self.attention_norm(states + self.dropout(attended))
        states = self.output_norm(states + self.dropout(self.feed_forward(states)))
        aa_for_projection = amino_acids.clamp_max(len(AMINO_ACIDS) - 1)
        logits = self.output(states)
        if context is not None:
            logits = logits + self.context_prior(context)
        logits = logits.masked_fill(~self.synonyms[aa_for_projection], -torch.inf)
        return functional.log_softmax(logits.float(), dim=-1)


def protein_context(amino_acids, lengths):
    position = torch.arange(amino_acids.shape[1], device=amino_acids.device)[None, :]
    lengths = lengths[:, None]
    suffix = (lengths - position - 1).clamp_min(0)
    padding = (position >= lengths).unsqueeze(-1)
    aa_count = len(AMINO_ACIDS)
    encoded = functional.one_hot(amino_acids, num_classes=aa_count + 1)[..., :aa_count]
    prefix = functional.pad(encoded.cumsum(dim=1, dtype=torch.float32), (0, 0, 1, 0))
    global_fraction = (prefix[:, -1:] / lengths.unsqueeze(-1)).expand(-1, position.shape[1], -1)
    fractions = [global_fraction]
    for radius in (16, 96):
        start = torch.minimum((position - radius).clamp_min(0), lengths)
        end = torch.minimum(position + radius + 1, lengths)
        start_counts = prefix.gather(1, start.unsqueeze(-1).expand(-1, -1, aa_count))
        end_counts = prefix.gather(1, end.unsqueeze(-1).expand(-1, -1, aa_count))
        fractions.append((end_counts - start_counts) / (end - start).clamp_min(1).unsqueeze(-1))
    positions = torch.stack((
        position / lengths,
        torch.log1p(position).expand_as(suffix) / 8,
        torch.log1p(suffix) / 8,
        torch.log1p(lengths).expand_as(suffix) / 8,
    ), dim=-1)
    return torch.cat((*fractions, positions), dim=-1), padding


class SequencePool:
    def __init__(self, records):
        if not records:
            raise ValueError("训练/评估集合为空。")
        self.records = list(records)
        self.amino_acids = [CODON_TO_AA[record.codons].astype(np.int64) for record in self.records]
        self.lengths = np.asarray([len(sequence) for sequence in self.amino_acids], dtype=np.int64)
        self.targets = [record.codons.astype(np.int64) for record in self.records]
        self.gene_names = sorted({record.gene for record in self.records}, key=int)
        self.gene_index = {gene: index for index, gene in enumerate(self.gene_names)}
        self.record_gene_indices = np.asarray([self.gene_index[record.gene] for record in self.records], dtype=np.int64)
        self.codon_count = int(self.lengths.sum())
        self.feature_values = None
        self.feature_starts = None

    def attach_features(self, values, starts=None):
        if starts is None:
            if values.shape[0] != self.codon_count:
                raise ValueError("蛋白特征必须覆盖集合内所有蛋白位点。")
            starts = np.r_[0, np.cumsum(self.lengths[:-1])]
        if starts.shape != self.lengths.shape or np.any(starts < 0) or np.any(starts + self.lengths > len(values)):
            raise ValueError("蛋白特征对应的记录偏移有误。")
        self.feature_values = values
        self.feature_starts = starts

    def batch_features(self, indices, lengths):
        if self.feature_values is None:
            return None
        device = self.feature_values.device
        position = torch.arange(int(lengths[0]), device=device)
        starts = torch.as_tensor(self.feature_starts[indices], device=device)
        last = lengths.to(device) - 1
        rows = starts[:, None] + torch.minimum(position, last[:, None])
        return self.feature_values[rows]

    def batches(self, config, seed, shuffle, with_indices=False):
        rng = np.random.default_rng(seed)
        if shuffle:
            order = rng.permutation(len(self.records))
            bucket_size = max(config.max_batch_size * 64, 1024)
            buckets = [order[start : start + bucket_size] for start in range(0, len(order), bucket_size)]
        else:
            order = np.argsort(-self.lengths, kind="stable")
            buckets = [order]

        batches = []
        for bucket in buckets:
            bucket = sorted(bucket.tolist(), key=lambda index: self.lengths[index], reverse=True)
            current = []
            maximum_length = 0
            for index in bucket:
                length = int(self.lengths[index])
                new_maximum = max(maximum_length, length)
                exceeds_tokens = current and (len(current) + 1) * new_maximum > config.batch_tokens
                exceeds_count = len(current) >= config.max_batch_size
                if exceeds_tokens or exceeds_count:
                    batches.append(current)
                    current = []
                    maximum_length = 0
                current.append(index)
                maximum_length = max(maximum_length, length)
            if current:
                batches.append(current)

        if shuffle:
            rng.shuffle(batches)
        for batch in batches:
            lengths = np.asarray([self.lengths[index] for index in batch], dtype=np.int64)
            maximum = int(lengths.max())
            amino_acids = np.full((len(batch), maximum), PAD_AA, dtype=np.int64)
            targets = np.full((len(batch), maximum), IGNORE_TARGET, dtype=np.int64)
            genes = np.empty(len(batch), dtype=np.int64)
            for row, index in enumerate(batch):
                length = int(self.lengths[index])
                amino_acids[row, :length] = self.amino_acids[index]
                targets[row, :length] = self.targets[index]
                genes[row] = self.record_gene_indices[index]
            tensors = (
                torch.from_numpy(amino_acids),
                torch.from_numpy(targets),
                torch.from_numpy(lengths),
                genes,
            )
            yield (*tensors, np.asarray(batch)) if with_indices else tensors


def autocast_context(device, enabled):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled and device.type == "cuda")


def predict_batch(model, amino_acids, lengths, device, mixed_precision, protein_features=None):
    amino_acids = amino_acids.to(device, non_blocking=True)
    if protein_features is not None:
        protein_features = protein_features.to(device, non_blocking=True)
    with autocast_context(device, mixed_precision):
        return model(amino_acids, lengths, protein_features)
