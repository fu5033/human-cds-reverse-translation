import argparse
import contextlib
import io
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from .metrics import StreamingSummary, jsd_bits
from .reference import (
    AMINO_ACIDS,
    CODON_BASES,
    CODONS,
    CODON_TO_AA,
    SOURCE,
    SOURCE_SHA256,
    SYNONYMS,
    load_reference,
    sha256,
)
HUMAN_TOKEN = "<H_sapiens>"
CODON_INDEX = {codon: index for index, codon in enumerate(CODONS)}
AA_INDEX = {amino_acid: index for index, amino_acid in enumerate(AMINO_ACIDS)}


@dataclass(frozen=True)
class Window:
    codons: tuple
    amino_acids: str


def verify_split(sites, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("reference_sha256") != SOURCE_SHA256:
        raise ValueError("锁定拆分清单与固定 RefSeq 数据哈希不一致。")
    gene_ids = manifest.get("gene_ids")
    if set(gene_ids or {}) != {"fit", "dev", "held_out"}:
        raise ValueError("锁定拆分清单必须包含 fit、dev 和 held_out 三组基因 ID。")
    sets = {name: set(values) for name, values in gene_ids.items()}
    if any(len(sets[name]) != len(gene_ids[name]) for name in sets):
        raise ValueError("锁定拆分清单含重复基因 ID。")
    split_names = ("fit", "dev", "held_out")
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            if sets[left] & sets[right]:
                raise ValueError("锁定拆分清单中存在跨集合基因。")
    expected_genes = set.union(*sets.values())
    observed_genes = {site.gene for site in sites}
    if expected_genes != observed_genes:
        raise ValueError("参考 CDS 与锁定清单的基因覆盖不一致。")
    membership = {gene: name for name, genes in sets.items() for gene in genes}
    partitions = {name: [] for name in sets}
    digest_owner = {}
    for site in sites:
        split_name = membership[site.gene]
        owner = digest_owner.setdefault(site.digest, split_name)
        if owner != split_name:
            raise ValueError("完全相同的 CDS 跨越锁定集合。")
        partitions[split_name].append(site)
    return partitions, gene_ids, manifest


class HardPredictionSummary:
    def __init__(self, gene_count):
        self.gene_count = gene_count
        self.site_count = 0
        self.correct_count = 0
        self.valid_site_count = 0
        self.valid_record_count = 0
        self.record_count = 0
        self.gene_hits = np.zeros(gene_count, dtype=np.int64)
        self.gene_counts = np.zeros(gene_count, dtype=np.int64)
        self.aa_hits = np.zeros(len(AMINO_ACIDS), dtype=np.int64)
        self.aa_counts = np.zeros(len(AMINO_ACIDS), dtype=np.int64)
        self.degeneracy_hits = np.zeros(7, dtype=np.int64)
        self.degeneracy_counts = np.zeros(7, dtype=np.int64)
        self.reference_counts = np.zeros(len(CODONS), dtype=np.int64)
        self.prediction_counts = np.zeros(len(CODONS), dtype=np.int64)
        self.reference_pairs = np.zeros(len(CODONS) ** 2, dtype=np.int64)
        self.prediction_pairs = np.zeros(len(CODONS) ** 2, dtype=np.int64)
        self.reference_base_counts = np.zeros(4, dtype=np.int64)
        self.prediction_base_counts = np.zeros(4, dtype=np.int64)
        self.base_hits = np.zeros(3, dtype=np.int64)
        self.base_counts = np.zeros(3, dtype=np.int64)
        self.gene_accuracy_rows = {}

    def update(self, targets, predictions, gene_index, gene_name):
        targets = np.asarray(targets, dtype=np.int64)
        predictions = np.asarray(predictions, dtype=np.int64)
        if targets.ndim != 1 or predictions.shape != targets.shape:
            raise ValueError("生成预测必须与一条 CDS 的天然密码子序列等长。")
        if np.any((predictions < 0) | (predictions >= len(CODONS))):
            raise ValueError("模型输出包含非标准密码子。")
        reference_aa = CODON_TO_AA[targets]
        prediction_aa = CODON_TO_AA[predictions]
        valid = reference_aa == prediction_aa
        correct = targets == predictions

        self.record_count += 1
        self.valid_record_count += int(valid.all())
        self.valid_site_count += int(valid.sum())
        self.site_count += len(targets)
        self.correct_count += int(correct.sum())
        self.gene_hits[gene_index] += int(correct.sum())
        self.gene_counts[gene_index] += len(targets)
        self.aa_hits += np.bincount(reference_aa, weights=correct, minlength=len(AMINO_ACIDS)).astype(np.int64)
        self.aa_counts += np.bincount(reference_aa, minlength=len(AMINO_ACIDS))
        degeneracy = SYNONYMS.sum(axis=1)[reference_aa]
        self.degeneracy_hits += np.bincount(degeneracy, weights=correct, minlength=7).astype(np.int64)
        self.degeneracy_counts += np.bincount(degeneracy, minlength=7)
        self.reference_counts += np.bincount(targets, minlength=len(CODONS))
        self.prediction_counts += np.bincount(predictions, minlength=len(CODONS))
        self.reference_base_counts += np.bincount(CODON_BASES[targets, 2], minlength=4)
        self.prediction_base_counts += np.bincount(CODON_BASES[predictions, 2], minlength=4)
        self.base_hits += (CODON_BASES[targets] == CODON_BASES[predictions]).sum(axis=0)
        self.base_counts += len(targets)
        if len(targets) > 1:
            reference_pair_ids = targets[:-1] * len(CODONS) + targets[1:]
            prediction_pair_ids = predictions[:-1] * len(CODONS) + predictions[1:]
            self.reference_pairs += np.bincount(reference_pair_ids, minlength=len(self.reference_pairs))
            self.prediction_pairs += np.bincount(prediction_pair_ids, minlength=len(self.prediction_pairs))
        row = self.gene_accuracy_rows.setdefault(
            gene_name,
            {"codons": 0, "correct": 0, "translation_valid": True},
        )
        row["codons"] += int(len(targets))
        row["correct"] += int(correct.sum())
        row["translation_valid"] = row["translation_valid"] and bool(valid.all())

    def result(self):
        active_genes = self.gene_counts > 0
        supported_amino_acids = np.flatnonzero(self.aa_counts)
        amino_acid_jsd = np.asarray([
            jsd_bits(
                self.reference_counts[SYNONYMS[amino_acid_index]],
                self.prediction_counts[SYNONYMS[amino_acid_index]],
            )
            for amino_acid_index in supported_amino_acids
        ])
        amino_acid_weighted_jsd = float(
            np.dot(amino_acid_jsd, self.aa_counts[supported_amino_acids]) / self.site_count
        )
        return {
            "accuracy": {
                "micro": float(self.correct_count / self.site_count),
                "macro_gene": float(np.mean(self.gene_hits[active_genes] / self.gene_counts[active_genes])),
                "by_codon_base": (self.base_hits / self.base_counts).tolist(),
                "by_amino_acid": {
                    AMINO_ACIDS[index]: float(self.aa_hits[index] / self.aa_counts[index])
                    for index in supported_amino_acids
                },
                "by_synonymous_degeneracy": {
                    str(degree): float(self.degeneracy_hits[degree] / self.degeneracy_counts[degree])
                    for degree in range(1, len(self.degeneracy_counts))
                    if self.degeneracy_counts[degree]
                },
                "translation_validity": {
                    "site": float(self.valid_site_count / self.site_count),
                    "complete_record": float(self.valid_record_count / self.record_count),
                },
            },
            "hard_label_distribution": {
                "jsd_weighted_bits": amino_acid_weighted_jsd,
                "jsd_aa_macro_bits": float(amino_acid_jsd.mean()),
                "n_observed_aa": int(len(supported_amino_acids)),
                "jsd_third_base_bits": jsd_bits(self.reference_base_counts, self.prediction_base_counts),
                "jsd_codon_pair_bits": jsd_bits(self.reference_pairs, self.prediction_pairs),
                "tv_codon": float(
                    np.abs(self.reference_counts / self.site_count - self.prediction_counts / self.site_count).sum() / 2
                ),
            },
            "gene_rows": self.gene_accuracy_rows,
        }


def protein_for_site(site):
    return "".join(AMINO_ACIDS[CODON_TO_AA[int(codon)]] for codon in site.codons)


def token_log_probs_to_common(log_probs, amino_acids, token_candidates):
    result = np.full((len(amino_acids), len(CODONS)), -np.inf, dtype=np.float32)
    for amino_acid in AMINO_ACIDS:
        positions = np.flatnonzero(np.fromiter((value == amino_acid for value in amino_acids), dtype=bool))
        if not len(positions):
            continue
        token_ids, common_ids = token_candidates[amino_acid]
        values = log_probs[positions][:, token_ids]
        normalized = functional.log_softmax(values.float(), dim=-1).detach().cpu().numpy()
        result[np.ix_(positions, common_ids)] = normalized
    return result


def codontransformer_predictor(checkpoint, source, device):
    sys.path.insert(0, str(source))
    from transformers import AutoTokenizer, BigBirdForMaskedLM
    from CodonTransformer.CodonUtils import AMINO_ACID_TO_INDEX, INDEX2TOKEN, ORGANISM2ID

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = BigBirdForMaskedLM.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
    model.bert.set_attention_type("original_full")
    organism_id = ORGANISM2ID["Homo sapiens"]
    token_candidates = {}
    for amino_acid in AMINO_ACIDS:
        token_ids = []
        common_ids = []
        for raw_token_id in AMINO_ACID_TO_INDEX[amino_acid]:
            token_id = int(raw_token_id)
            codon = str(INDEX2TOKEN[token_id])[-3:].upper()
            if codon not in CODON_INDEX:
                continue
            if CODON_TO_AA[CODON_INDEX[codon]] != AA_INDEX[amino_acid]:
                continue
            token_ids.append(token_id)
            common_ids.append(CODON_INDEX[codon])
        token_candidates[amino_acid] = (token_ids, common_ids)

    def predict(site):
        protein = protein_for_site(site)
        q = np.full((len(protein), len(CODONS)), -np.inf, dtype=np.float32)
        max_positions = int(model.config.max_position_embeddings) - 3
        for offset in range(0, len(protein), max_positions):
            piece = protein[offset : offset + max_positions]
            merged = " ".join([*(f"{amino_acid}_UNK" for amino_acid in piece), "__UNK"])
            encoded = tokenizer(merged, return_tensors="pt").to(device)
            encoded["token_type_ids"] = torch.full_like(encoded["input_ids"], organism_id)
            with torch.inference_mode():
                logits = model(**encoded, return_dict=True).logits[0, 1 : 1 + len(piece)]
            piece_q = token_log_probs_to_common(logits, piece, token_candidates)
            q[offset : offset + len(piece)] = piece_q
        return q, np.argmax(q, axis=1).astype(np.int16)

    return predict, {
        "name": "CodonTransformer published checkpoint",
        "checkpoint_path": str(checkpoint),
        "host_condition": "Homo sapiens",
        "probability_conditioning": "protein plus human organism token; simultaneous masked-site logits",
    }


def read_gemorna_generated(result, captured):
    candidates = [result]
    if isinstance(result, (tuple, list)):
        candidates.extend(result)
    for candidate in candidates:
        if isinstance(candidate, str):
            sequence = candidate.upper().replace("U", "T")
            if sequence and len(sequence) % 3 == 0 and set(sequence) <= set("ACGT"):
                return sequence
    for line in reversed(captured.splitlines()):
        fields = line.strip().split()
        for field in fields:
            sequence = field.upper().replace("U", "T")
            if sequence and len(sequence) % 3 == 0 and set(sequence) <= set("ACGT"):
                return sequence
    raise ValueError(f"未能从 GEMORNA 原生生成器输出解析 CDS：{captured[:300]!r}")


def gemorna_forward(model, protein_tensor, decoder_tensor, device):
    protein_mask = (protein_tensor != model.prot_pad_idx).unsqueeze(1).unsqueeze(2)
    decoder_pad_mask = (decoder_tensor != model.cds_pad_idx).unsqueeze(1).unsqueeze(2)
    decoder_length = decoder_tensor.shape[1]
    causal_mask = torch.tril(torch.ones((decoder_length, decoder_length), device=device)).bool()
    decoder_mask = decoder_pad_mask & causal_mask
    encoded_protein = model.encoder(protein_tensor, protein_mask)
    logits, _ = model.decoder(decoder_tensor, encoded_protein, decoder_mask, protein_mask)
    return logits


def load_gemorna(checkpoint, source, device):
    sys.path.insert(0, str(source / "src"))
    sys.path.insert(0, str(source))
    import pickle
    from config import GEMORNA_CDS_Config
    from models.gemorna_cds import CDS, Decoder, Encoder

    with (source / "vocab" / "prot_vocab.pkl").open("rb") as handle:
        protein_vocab = pickle.load(handle)
    with (source / "vocab" / "cds_vocab.pkl").open("rb") as handle:
        codon_vocab = pickle.load(handle)
    configuration = GEMORNA_CDS_Config()
    model = CDS(
        Encoder(
            configuration.input_dim,
            configuration.hidden_dim,
            configuration.num_layers,
            configuration.num_heads,
            configuration.ff_dim,
            configuration.dropout,
            device,
            configuration.cnn_kernel_size,
            configuration.cnn_padding,
        ),
        Decoder(
            configuration.output_dim,
            configuration.hidden_dim,
            configuration.num_layers,
            configuration.num_heads,
            configuration.ff_dim,
            configuration.dropout,
            device,
        ),
        configuration.prot_pad_idx,
        configuration.cds_pad_idx,
        device,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False))
    model.eval()
    return model, protein_vocab, codon_vocab


def gemorna_predictor(checkpoint, source, device, seed, decode_mode):
    model, protein_vocab, codon_vocab = load_gemorna(checkpoint, source, device)
    max_piece = int(model.encoder.pos_embedding.num_embeddings) - 2
    candidate_tokens = {}
    for amino_acid in AMINO_ACIDS:
        token_ids = []
        common_ids = []
        for common_id, codon_amino_acid in enumerate(CODON_TO_AA):
            if codon_amino_acid != AA_INDEX[amino_acid]:
                continue
            codon = CODONS[common_id].lower()
            token_id = int(codon_vocab[codon])
            if token_id == int(codon_vocab["<unk>"]):
                raise ValueError(f"GEMORNA vocab 未覆盖标准密码子 {codon}。")
            token_ids.append(token_id)
            common_ids.append(common_id)
        candidate_tokens[amino_acid] = (token_ids, common_ids)

    def generate_piece(protein, record_seed):
        if decode_mode == "teacher_forced_top1":
            raise RuntimeError("teacher-forced GEMORNA decoding is computed from the forward logits")
        torch.manual_seed(record_seed)
        random.seed(record_seed)
        np.random.seed(record_seed % (2**32 - 1))
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            result = model.gen(protein, protein_vocab, codon_vocab, device)
        return read_gemorna_generated(result, captured.getvalue())

    def predict(site, record_index):
        protein = protein_for_site(site)
        reference_codons = [CODONS[int(codon)] for codon in site.codons]
        log_probs = np.full((len(protein), len(CODONS)), -np.inf, dtype=np.float32)
        generated = []
        for offset in range(0, len(protein), max_piece):
            piece_protein = protein[offset : offset + max_piece]
            piece_codons = reference_codons[offset : offset + max_piece]
            protein_ids = [protein_vocab["<sos>"]]
            protein_ids.extend(protein_vocab[amino_acid.lower()] for amino_acid in piece_protein)
            protein_ids.append(protein_vocab["<eos>"])
            decoder_ids = [codon_vocab["<sos>"]]
            decoder_ids.extend(codon_vocab[codon.lower()] for codon in piece_codons[:-1])
            protein_tensor = torch.tensor([protein_ids], dtype=torch.long, device=device)
            decoder_tensor = torch.tensor([decoder_ids], dtype=torch.long, device=device)
            with torch.inference_mode():
                logits = gemorna_forward(model, protein_tensor, decoder_tensor, device)
            piece_logits = logits[0, : len(piece_protein)]
            piece_q = token_log_probs_to_common(piece_logits, piece_protein, candidate_tokens)
            log_probs[offset : offset + len(piece_protein)] = piece_q
            if decode_mode == "teacher_forced_top1":
                generated.extend(np.argmax(piece_q, axis=1).astype(np.int16).tolist())
            else:
                generated_dna = generate_piece(piece_protein, seed + record_index + offset)
                if len(generated_dna) != len(piece_protein) * 3:
                    raise ValueError(
                        f"GEMORNA CDS 长度与蛋白不匹配：{len(generated_dna) // 3} codons vs {len(piece_protein)} aa."
                    )
                generated.extend(
                    CODON_INDEX[generated_dna[index : index + 3]]
                    for index in range(0, len(generated_dna), 3)
                )
        return log_probs, np.asarray(generated, dtype=np.int16)

    return predict, {
        "name": "GEMORNA published CDS checkpoint",
        "checkpoint_path": str(checkpoint),
        "host_condition": "checkpoint-native; no explicit host token",
        "probability_conditioning": "protein plus previous natural codons (teacher-forced autoregressive logits)",
        "generation_seed": seed,
        "max_piece_codons": max_piece,
        "hard_decode": decode_mode,
    }


class SynonymLogitsProcessor:
    def __init__(self, amino_acid_windows, candidate_ids):
        self.amino_acid_windows = amino_acid_windows
        self.candidate_ids = candidate_ids

    def __call__(self, input_ids, scores):
        position = input_ids.shape[-1] - 2
        if position < 0:
            raise ValueError("ReverTra 解码前缀必须包含 decoder start 与人类宿主 token。")
        scores = scores.clone()
        for row_index, amino_acids in enumerate(self.amino_acid_windows):
            if position >= len(amino_acids):
                continue
            allowed = self.candidate_ids[AA_INDEX[amino_acids[position]]]
            restricted = torch.full_like(scores[row_index], -torch.inf)
            restricted[torch.tensor(allowed, device=scores.device)] = scores[row_index, allowed]
            scores[row_index] = restricted
        return scores


def revertra_predictor(checkpoint, device, window_size, batch_size):
    from transformers import AutoTokenizer, BartForConditionalGeneration, LogitsProcessorList
    from .train_revertra_human import (
        canonical_log_probs,
        codon_candidate_token_ids,
        encode_batch,
        synonymous_logits,
    )

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = BartForConditionalGeneration.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
    model.config.forced_eos_token_id = None
    model.generation_config.forced_eos_token_id = None
    human_id = tokenizer.convert_tokens_to_ids(HUMAN_TOKEN)
    if human_id == tokenizer.unk_token_id:
        raise ValueError("ReverTra 人类适配 checkpoint 缺少新增的人类宿主 token。")
    candidate_ids = codon_candidate_token_ids(tokenizer)

    def predict(site):
        protein = protein_for_site(site)
        codons = tuple(CODONS[int(codon)] for codon in site.codons)
        record_windows = []
        for start in range(0, len(protein), window_size):
            end = min(start + window_size, len(protein))
            record_windows.append((start, Window(codons[start:end], protein[start:end])))
        log_probs = np.full((len(protein), len(CODONS)), -np.inf, dtype=np.float32)
        predictions = np.full(len(protein), -1, dtype=np.int16)
        windows_by_length = defaultdict(list)
        for start, window in record_windows:
            windows_by_length[len(window.amino_acids)].append((start, window))

        for piece_length, entries in windows_by_length.items():
            for batch_start in range(0, len(entries), batch_size):
                batch_entries = entries[batch_start : batch_start + batch_size]
                windows = [window for _, window in batch_entries]
                input_ids, attention_mask, labels, amino_indices, _ = encode_batch(
                    windows, tokenizer, human_id, device, window_size
                )
                decoder_ids = model.prepare_decoder_input_ids_from_labels(labels)
                with torch.inference_mode():
                    output = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        decoder_input_ids=decoder_ids,
                        use_cache=False,
                        return_dict=True,
                    )
                    codon_logits = output.logits[:, 1 : 1 + piece_length, :]
                    token_log_probs, _ = synonymous_logits(codon_logits, amino_indices, candidate_ids)
                    common_log_probs = canonical_log_probs(token_log_probs, amino_indices, tokenizer, candidate_ids)
                    decoder_prefix = torch.full(
                        (len(windows), 2),
                        model.config.decoder_start_token_id,
                        dtype=torch.long,
                        device=device,
                    )
                    decoder_prefix[:, 1] = human_id
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        decoder_input_ids=decoder_prefix,
                        max_new_tokens=piece_length,
                        do_sample=False,
                        use_cache=True,
                        logits_processor=LogitsProcessorList([
                            SynonymLogitsProcessor([window.amino_acids for window in windows], candidate_ids)
                        ]),
                    )
                generated_ids = generated[:, 2 : 2 + piece_length].detach().cpu().tolist()
                common_q = common_log_probs.detach().cpu().numpy()
                for row_index, (start, window) in enumerate(batch_entries):
                    if len(generated_ids[row_index]) != piece_length:
                        raise ValueError("ReverTra constrained generation 输出长度与窗口长度不一致。")
                    codon_predictions = []
                    for token_id in generated_ids[row_index]:
                        token = tokenizer.convert_ids_to_tokens(int(token_id))
                        codon = str(token).upper()
                        if codon not in CODON_INDEX:
                            raise ValueError(f"ReverTra 输出了非标准密码子 token：{token!r}")
                        codon_predictions.append(CODON_INDEX[codon])
                    log_probs[start : start + piece_length] = common_q[row_index, :piece_length]
                    predictions[start : start + piece_length] = codon_predictions
        if (predictions < 0).any():
            raise ValueError("ReverTra 有未覆盖的测试位点。")
        return log_probs, predictions

    return predict, {
        "name": "ReverTra human-adapted 75-window checkpoint",
        "checkpoint_path": str(checkpoint),
        "host_condition": HUMAN_TOKEN,
        "probability_conditioning": "protein plus previous natural codons (teacher-forced autoregressive logits)",
        "window_size": window_size,
        "window_stride": window_size,
    }


def checkpoint_digest(path):
    path = Path(path)
    if path.is_file():
        return sha256(path)
    for filename in ("model.safetensors", "pytorch_model.bin"):
        candidate = path / filename
        if candidate.is_file():
            return sha256(candidate)
    raise FileNotFoundError(f"checkpoint weight file not found in {path}")


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    if args.output.exists():
        raise FileExistsError(f"输出目录已存在：{args.output}")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    started = time.perf_counter()
    sites, exclusions = load_reference(args.reference)
    partitions, gene_ids, source_manifest = verify_split(sites, args.split_manifest)
    records = partitions["held_out"]
    test_genes = sorted(gene_ids["held_out"], key=int)
    gene_index = {gene: index for index, gene in enumerate(test_genes)}

    if args.model == "codontransformer":
        predictor, model_info = codontransformer_predictor(args.checkpoint, args.codontransformer_source, device)
        model_info["checkpoint_repo_id"] = "adibvafa/CodonTransformer"
    elif args.model == "gemorna":
        predictor, model_info = gemorna_predictor(
            args.checkpoint, args.gemorna_source, device, args.seed, args.gemorna_decode
        )
        model_info["source_revision"] = args.gemorna_revision
    else:
        predictor, model_info = revertra_predictor(args.checkpoint, device, args.window_size, args.batch_size)
        model_info["source_revision"] = args.revertra_revision

    args.output.mkdir(parents=True, exist_ok=False)
    total_sites = sum(site.length for site in records)
    probability_map = np.lib.format.open_memmap(
        args.output / "probabilities.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_sites, len(CODONS)),
    )
    prediction_map = np.lib.format.open_memmap(
        args.output / "predicted_codons.npy",
        mode="w+",
        dtype=np.int16,
        shape=(total_sites,),
    )
    probability_summary = StreamingSummary(len(test_genes))
    hard_summary = HardPredictionSummary(len(test_genes))
    cursor = 0
    prediction_rows = []
    for record_index, site in enumerate(records):
        log_probs, predictions = predictor(site) if args.model != "gemorna" else predictor(site, record_index)
        targets = np.asarray(site.codons, dtype=np.int64)
        if log_probs.shape != (site.length, len(CODONS)) or predictions.shape != (site.length,):
            raise ValueError(f"模型输出与 CDS 长度不匹配：gene={site.gene}, digest={site.digest}")
        if not np.isfinite(log_probs[np.arange(site.length), targets]).all():
            raise ValueError(f"模型对真实密码子给出非有限概率：gene={site.gene}, digest={site.digest}")
        if not np.array_equal(CODON_TO_AA[targets], CODON_TO_AA[predictions]):
            raise ValueError(f"模型生成序列不能忠实翻译回输入蛋白：gene={site.gene}, digest={site.digest}")
        probability_summary.update(
            log_probs[None, :, :],
            targets[None, :],
            np.asarray([gene_index[site.gene]], dtype=np.int64),
        )
        hard_summary.update(targets, predictions, gene_index[site.gene], site.gene)
        probability_map[cursor : cursor + site.length] = log_probs
        prediction_map[cursor : cursor + site.length] = predictions
        predicted_cds = "".join(CODONS[int(codon)] for codon in predictions)
        prediction_rows.append((record_index, site.gene, site.digest, site.length, cursor, predicted_cds))
        cursor += site.length
        if (record_index + 1) % 100 == 0 or record_index + 1 == len(records):
            print(f"{args.model}: {record_index + 1}/{len(records)} CDS; {cursor:,}/{total_sites:,} codons", flush=True)
    probability_map.flush()
    prediction_map.flush()

    probability_results = probability_summary.result()
    hard_results = hard_summary.result()
    probability_metrics = probability_results["probability"]
    probability_metrics["teacher_forced_top_k"] = probability_results["accuracy"]["top_k"]
    probability_metrics["teacher_forced_top1_micro"] = probability_results["accuracy"]["micro"]
    probability_metrics["conditioning"] = model_info["probability_conditioning"]
    metrics = {
        "model": model_info["name"],
        "evaluation_split": "held_out",
        "task": "human CDS reverse translation from amino-acid input",
        "n_records": len(records),
        "n_genes": len(test_genes),
        "n_sense_codons": total_sites,
        "accuracy": hard_results["accuracy"],
        "hard_label_distribution": hard_results["hard_label_distribution"],
        "probability": probability_metrics,
        "probability_sitewise_summary": {
            "micro_top1": probability_results["accuracy"]["micro"],
            "macro_gene_top1": probability_results["accuracy"]["macro_gene"],
        },
    }
    write_json(args.output / "metrics.json", metrics)
    with (args.output / "predictions.tsv").open("w", encoding="utf-8") as handle:
        handle.write("record_index\tgene_id\texact_cds_sha256\tsense_codons\tprobability_offset\tpredicted_cds\n")
        for row in prediction_rows:
            handle.write("\t".join(map(str, row)) + "\n")
    with (args.output / "gene_metrics.tsv").open("w", encoding="utf-8") as handle:
        handle.write("gene_id\tcodons\tcorrect\tmicro_accuracy\ttranslation_valid\n")
        for gene_name, row in sorted(hard_results["gene_rows"].items(), key=lambda value: int(value[0])):
            handle.write(
                f"{gene_name}\t{row['codons']}\t{row['correct']}\t{row['correct'] / row['codons']:.9f}\t{int(row['translation_valid'])}\n"
            )

    checkpoint_path = Path(args.checkpoint)
    write_json(args.output / "run_manifest.json", {
        **model_info,
        "model_family": args.model,
        "checkpoint_sha256": checkpoint_digest(checkpoint_path),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "reference_release": "GCF_000001405.40-RS_2023_03",
        "reference_source": SOURCE,
        "reference_sha256": SOURCE_SHA256,
        "split_manifest_sha256": sha256(args.split_manifest),
        "split_purpose": source_manifest.get("purpose", "not_recorded"),
        "split_gene_counts": {name: len(values) for name, values in gene_ids.items()},
        "test_records": len(records),
        "test_sense_codons": total_sites,
        "synonymous_constraint": "all output codons restricted to the input amino acid's standard synonymous set",
        "random_seed": args.seed,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "excluded_reference_records": exclusions,
        "elapsed_seconds": time.perf_counter() - started,
        "saved_sitewise_log_probabilities": "probabilities.npy; rows follow predictions.tsv offsets; columns follow cds_audit.reference.CODONS",
        "saved_hard_predictions": "predicted_codons.npy; int16 codon indices in the same order",
    })
    print(
        f"{args.model} held_out: generated top1={metrics['accuracy']['micro']:.4%}; "
        f"JSD={metrics['hard_label_distribution']['jsd_weighted_bits']:.6f} bits; "
        f"NLL={metrics['probability']['nll_nats']:.6f} nats",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="在固定人类 held_out 集合上评估官方/适配逆翻译模型")
    parser.add_argument("--model", choices=("codontransformer", "gemorna", "revertra"), required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--window-size", type=int, default=75)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--codontransformer-source", type=Path, default=Path("/home/minto/hla/CodonTransformer"))
    parser.add_argument("--gemorna-source", type=Path, default=Path("/home/minto/GEMORNA-main"))
    parser.add_argument("--gemorna-revision", default="3bba88e4c0a32377dcfac8caa492709b954f9d9e")
    parser.add_argument(
        "--gemorna-decode",
        choices=("teacher_forced_top1", "native_sampling"),
        default="teacher_forced_top1",
        help="GEMORNA hard-output protocol; native_sampling calls the very slow official generator.",
    )
    parser.add_argument("--revertra-revision", default="bf363f29d7c4ac2f3b9059add20d09d69de52ee2")
    args = parser.parse_args()
    if args.batch_size < 1 or args.window_size < 1:
        parser.error("batch-size 和 window-size 必须为正数。")
    try:
        run(args)
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
