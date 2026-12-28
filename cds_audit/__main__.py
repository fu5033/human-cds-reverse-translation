import argparse
import json
import math
import os
import platform
import random
import time
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import yaml

from .metrics import PSEUDOCOUNT, StreamingSummary
from .reference import (
    AMINO_ACIDS,
    CODON_TO_AA,
    CODONS,
    RELEASE,
    SOURCE,
    SOURCE_SHA256,
    SYNONYMS,
    load_reference,
    sha256,
)
from .sequence_model import Config, IGNORE_TARGET, MaskedSiteClassifier, SequencePool, predict_batch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path):
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Config(**values)


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_locked_split(sites, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("reference_sha256") != SOURCE_SHA256:
        raise ValueError("锁定拆分清单与固定 RefSeq 数据哈希不一致。")
    gene_ids = manifest.get("gene_ids")
    if set(gene_ids or {}) != {"fit", "dev", "held_out"}:
        raise ValueError("锁定清单必须包含 fit、dev 和 held_out 三组基因 ID。")
    sets = {name: set(ids) for name, ids in gene_ids.items()}
    if any(len(sets[name]) != len(gene_ids[name]) for name in sets):
        raise ValueError("锁定拆分清单中存在重复基因 ID。")
    if any(sets[left] & sets[right] for left, right in (("fit", "dev"), ("fit", "held_out"), ("dev", "held_out"))):
        raise ValueError("锁定拆分中存在跨集合基因。")
    expected_genes = set.union(*sets.values())
    observed_genes = {site.gene for site in sites}
    if expected_genes != observed_genes:
        missing = len(expected_genes - observed_genes)
        extra = len(observed_genes - expected_genes)
        raise ValueError(f"参考数据与锁定清单覆盖不一致：清单中缺少 {missing} 个可用基因，另有 {extra} 个清单外基因。")
    membership = {gene: name for name, genes in sets.items() for gene in genes}
    partitions = {name: [] for name in sets}
    digest_owner = {}
    for site in sites:
        name = membership.get(site.gene)
        if name is None:
            raise ValueError(f"参考 CDS 中出现清单外基因 {site.gene}。")
        if digest_owner.setdefault(site.digest, name) != name:
            raise ValueError("完全相同的 CDS 跨越锁定集合。")
        partitions[name].append(site)
    return partitions, gene_ids, manifest


def make_model(config, device):
    seed_everything(config.seed)
    return MaskedSiteClassifier(config).to(device)


def train_epoch(model, pool, config, device, optimizer, epoch, ema_model=None):
    model.train()
    started = time.perf_counter()
    total_loss = 0.0
    total_tokens = 0
    batches = 0
    gene_weights = None
    if config.gene_balance_power:
        transcript_counts = np.bincount(pool.record_gene_indices)
        gene_weights = transcript_counts.astype(np.float32) ** -config.gene_balance_power
    for amino_acids, targets, lengths, genes, indices in pool.batches(config, config.seed + epoch, shuffle=True, with_indices=True):
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        features = pool.batch_features(indices, lengths)
        log_probs = predict_batch(model, amino_acids, lengths, device, config.mixed_precision, features)
        valid_targets = targets != IGNORE_TARGET
        selected_log_probs = log_probs.gather(2, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        unweighted_loss = -selected_log_probs[valid_targets].mean()
        if gene_weights is not None:
            weights = torch.from_numpy(gene_weights[genes]).to(device)[:, None].expand_as(targets)[valid_targets]
            loss = -(selected_log_probs[valid_targets] * weights).sum() / weights.sum()
        else:
            loss = unweighted_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if ema_model is not None:
            with torch.no_grad():
                for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
                    ema_parameter.lerp_(parameter, 1 - config.ema_decay)
        batch_tokens = int((targets != IGNORE_TARGET).sum().item())
        total_loss += float(unweighted_loss.detach()) * batch_tokens
        total_tokens += batch_tokens
        batches += 1
    elapsed = time.perf_counter() - started
    if total_tokens != pool.codon_count:
        raise ValueError(f"训练轮次只覆盖 {total_tokens}/{pool.codon_count} 个 fit 密码子。")
    return {
        "fit_nll_nats": total_loss / total_tokens,
        "fit_codons": total_tokens,
        "fit_batches": batches,
        "train_seconds": elapsed,
        "fit_codons_per_second": total_tokens / elapsed,
    }


@torch.inference_mode()
def evaluate_loss(model, pool, config, device):
    model.eval()
    total_nll = 0.0
    total_correct = 0
    token_count = 0
    gene_nll = np.zeros(len(pool.gene_names), dtype=np.float64)
    gene_counts = np.zeros(len(pool.gene_names), dtype=np.int64)
    for amino_acids, targets, lengths, genes, indices in pool.batches(config, config.seed, shuffle=False, with_indices=True):
        features = pool.batch_features(indices, lengths)
        log_probs = predict_batch(model, amino_acids, lengths, device, config.mixed_precision, features)
        targets_device = targets.to(device, non_blocking=True)
        reference = log_probs.gather(2, targets_device.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        valid = targets_device != IGNORE_TARGET
        nll = -reference[valid].double().sum().item()
        correct = ((log_probs.argmax(dim=-1) == targets_device) & valid).sum().item()
        row_sums = (-reference).masked_fill(~valid, 0).sum(dim=1).double().cpu().numpy()
        row_counts = valid.sum(dim=1).cpu().numpy()
        total_nll += nll
        total_correct += int(correct)
        token_count += int(valid.sum().item())
        np.add.at(gene_nll, genes, row_sums)
        np.add.at(gene_counts, genes, row_counts)
    active = gene_counts > 0
    return {
        "dev_nll_nats": total_nll / token_count,
        "dev_macro_gene_nll_nats": float(np.mean(gene_nll[active] / gene_counts[active])),
        "dev_micro_accuracy": total_correct / token_count,
        "dev_codons": token_count,
    }


def train_model(train_pool, dev_pool, config, device, phase, output=None):
    model = make_model(config, device)
    ema_model = deepcopy(model) if config.ema_decay else None
    if ema_model is not None:
        ema_model.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = None
    if config.learning_rate_floor < 1 and config.epochs > 1:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs - 1, eta_min=config.learning_rate * config.learning_rate_floor,
        )
    history = []
    best_state = None
    best_epoch = config.epochs
    best_nll = math.inf
    stale_epochs = 0
    for epoch in range(1, config.epochs + 1):
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **train_epoch(model, train_pool, config, device, optimizer, epoch, ema_model),
        }
        if dev_pool is not None:
            evaluation_model = ema_model if ema_model is not None else model
            validation = evaluate_loss(evaluation_model, dev_pool, config, device)
            row.update(validation)
            row["evaluation_weights"] = "ema" if ema_model is not None else "online"
            if validation["dev_nll_nats"] < best_nll:
                best_nll = validation["dev_nll_nats"]
                best_epoch = epoch
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in evaluation_model.state_dict().items()
                }
                if output is not None:
                    temporary = output / "model_state.pt.tmp"
                    torch.save({"config": asdict(config), "state_dict": best_state, "epoch": best_epoch}, temporary)
                    temporary.replace(output / "model_state.pt")
                stale_epochs = 0
            else:
                stale_epochs += 1
        history.append(row)
        if output is not None:
            write_json(output / "training.json", history)
        if scheduler is not None:
            scheduler.step()
        text = f"{phase} epoch {epoch}: fit NLL={row['fit_nll_nats']:.6f}"
        if dev_pool is not None:
            text += f"; dev NLL={row['dev_nll_nats']:.6f}; dev gene-macro NLL={row['dev_macro_gene_nll_nats']:.6f}"
        text += f"; {row['fit_codons_per_second']:.0f} fit codons/s"
        print(text, flush=True)
        if dev_pool is not None and stale_epochs >= config.patience and config.patience > 0:
            break
    if dev_pool is not None:
        evaluation_model = ema_model if ema_model is not None else model
        evaluation_model.load_state_dict(best_state)
    return (ema_model if ema_model is not None else model), history, best_epoch


@torch.inference_mode()
def evaluate_model(model, pool, config, device):
    summary = StreamingSummary(len(pool.gene_names))
    model.eval()
    for amino_acids, targets, lengths, genes, indices in pool.batches(config, config.seed, shuffle=False, with_indices=True):
        features = pool.batch_features(indices, lengths)
        log_probs = predict_batch(model, amino_acids, lengths, device, config.mixed_precision, features).cpu().numpy()
        summary.update(log_probs, targets.numpy(), genes)
    return summary.result()


def baseline_log_probs(targets, fit_counts):
    target_array = targets.numpy()
    safe_targets = target_array.clip(min=0)
    amino_acids = CODON_TO_AA[safe_targets]
    result = np.full((*target_array.shape, len(CODONS)), -np.inf, dtype=np.float32)
    log_counts = np.log(fit_counts)
    for aa in range(len(AMINO_ACIDS)):
        rows, columns = np.nonzero((amino_acids == aa) & (target_array != IGNORE_TARGET))
        if len(rows):
            allowed = SYNONYMS[aa]
            result[rows[:, None], columns[:, None], np.flatnonzero(allowed)[None, :]] = (
                log_counts[allowed] - np.log(fit_counts[allowed].sum())
            )
    return result


@torch.inference_mode()
def evaluate_baseline(pool, config, fit_counts):
    summary = StreamingSummary(len(pool.gene_names))
    for _, targets, _, genes in pool.batches(config, config.seed, shuffle=False):
        log_probs = baseline_log_probs(targets, fit_counts)
        summary.update(log_probs, targets.numpy(), genes)
    return summary.result()


def audit_counts(partitions, gene_ids):
    return {
        name: {
            "genes": len(gene_ids[name]),
            "cds_records": len(records),
            "sense_codons": sum(record.length for record in records),
            "mean_sense_codons_per_record": float(np.mean([record.length for record in records])),
        }
        for name, records in partitions.items()
    }


def run(args):
    started = time.perf_counter()
    config = load_config(args.config)
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    if args.dev_calibration_only and args.phase != "tune":
        raise ValueError("--dev-calibration-only 仅用于开发阶段。")
    if args.protein_features is not None and not args.dev_calibration_only:
        raise ValueError("--protein-features 仅用于 --dev-calibration-only 的人类开发实验。")
    if config.protein_feature_dim and args.protein_features is None:
        raise ValueError("启用蛋白特征的模型必须提供 --protein-features。")
    sites, exclusions = load_reference(args.reference)
    partitions, gene_ids, source_manifest = verify_locked_split(sites, args.split_manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    split_copy = args.output / "split_manifest_copy.json"
    split_copy.write_bytes(args.split_manifest.read_bytes())

    counts = audit_counts(partitions, gene_ids)
    write_json(args.output / "data_audit.json", {
        "purpose": "protein_only_full_CDS_reverse_translation",
        "reference_release": RELEASE,
        "reference_sha256": SOURCE_SHA256,
        "records_scanned": len(sites) + sum(exclusions.values()),
        "excluded_by_first_reason": exclusions,
        "by_split": counts,
    })

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用；请检查 PyTorch/驱动或使用 --device cpu。")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    torch.use_deterministic_algorithms(True)

    if args.phase == "tune":
        train_records = partitions["fit"]
        evaluation_records = partitions["dev"]
        evaluation_split = "dev"
    else:
        train_records = partitions["fit"] + partitions["dev"]
        evaluation_records = partitions["held_out"]
        evaluation_split = "held_out"
    train_pool = SequencePool(train_records)
    evaluation_pool = SequencePool(evaluation_records)
    dev_pool = evaluation_pool if args.phase == "tune" else None
    split_hash = sha256(args.split_manifest)
    if args.protein_features is not None:
        from .protein_features import WIDTH, cache_manifest, load_features

        features_manifest = cache_manifest(args.protein_features, split_hash)
        train_pool.attach_features(load_features(args.protein_features, features_manifest, "fit", train_pool, device))
        evaluation_pool.attach_features(load_features(args.protein_features, features_manifest, "dev", evaluation_pool, device))
        config = replace(config, protein_feature_dim=WIDTH)
    if args.dev_calibration_only:
        from .v3_eval import calibration_genes

        genes = set(calibration_genes(evaluation_records))
        indices = [index for index, record in enumerate(evaluation_records) if record.gene in genes]
        dev_pool = SequencePool([evaluation_records[index] for index in indices])
        if evaluation_pool.feature_values is not None:
            dev_pool.attach_features(evaluation_pool.feature_values, evaluation_pool.feature_starts[indices])
    print(
        f"phase={args.phase}; input=protein amino acids only; train={train_pool.codon_count:,} sense codons; "
        f"{evaluation_split}={evaluation_pool.codon_count:,} sense codons; device={device}",
        flush=True,
    )

    fit_started = time.perf_counter()
    output = args.output if args.phase == "tune" and args.save_tuning_checkpoint else None
    model, history, best_epoch = train_model(train_pool, dev_pool, config, device, args.phase, output)
    fit_seconds = time.perf_counter() - fit_started
    write_json(args.output / "training.json", history)

    checkpoint_path = args.output / "model_state.pt"
    if args.phase == "final":
        torch.save({"config": asdict(config), "state_dict": model.state_dict()}, checkpoint_path)
    model_metrics = evaluate_model(model, evaluation_pool, config, device)

    fit_counts = np.bincount(
        np.concatenate([record.codons.astype(np.int64) for record in train_records]),
        minlength=len(CODONS),
    ).astype(np.float64) + PSEUDOCOUNT
    baseline_metrics = evaluate_baseline(evaluation_pool, config, fit_counts)
    write_json(args.output / "metrics.json", {
        "evaluation_split": evaluation_split,
        "task": "full_sequence_reverse_translation_from_amino_acids_only",
        "model": model_metrics,
        "fit_codon_frequency_baseline": baseline_metrics,
    })

    run_manifest = {
        "phase": args.phase,
        "evaluation_split": evaluation_split,
        "task": "full_sequence_reverse_translation_from_amino_acids_only",
        "reference_release": RELEASE,
        "reference_source": SOURCE,
        "reference_archive_sha256": SOURCE_SHA256,
        "locked_split_manifest_sha256": split_hash,
        "split_purpose": source_manifest.get("purpose", "not_recorded"),
        "config": asdict(config),
        "selected_epoch_by_dev_nll": best_epoch if args.phase == "tune" else None,
        "final_epochs_frozen_before_held_out": config.epochs if args.phase == "final" else None,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "training_records": len(train_records),
        "training_sense_codons": train_pool.codon_count,
        "evaluation_records": len(evaluation_records),
        "evaluation_sense_codons": evaluation_pool.codon_count,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pyyaml": yaml.__version__,
        },
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "fit_seconds": fit_seconds,
        "total_seconds": time.perf_counter() - started,
    }
    if checkpoint_path.is_file():
        run_manifest["checkpoint_sha256"] = sha256(checkpoint_path)
    if args.dev_calibration_only:
        run_manifest["development_checkpoint_selection"] = "calibration_genes_only"
        run_manifest["development_checkpoint_selection_genes"] = len(dev_pool.gene_names)
    if args.protein_features is not None:
        run_manifest["protein_features_manifest_sha256"] = sha256(args.protein_features / "manifest.json")
    write_json(args.output / "run_manifest.json", run_manifest)
    for label, metrics in (("model", model_metrics), ("fit_codon_frequency_baseline", baseline_metrics)):
        print(
            f"{evaluation_split} {label}: micro={metrics['accuracy']['micro']:.4%}; "
            f"gene-macro={metrics['accuracy']['macro_gene']:.4%}; "
            f"JSD={metrics['hard_label_distribution']['jsd_weighted_bits']:.6f} bits; "
            f"NLL={metrics['probability']['nll_nats']:.6f} nats; "
            f"gene-macro NLL={metrics['probability']['macro_gene_nll_nats']:.6f} nats",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description="在固定人类基因拆分上优化蛋白质条件的 BiLSTM + 4-head 逆翻译模型")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path, help="既有锁定基因拆分清单")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="必须是新的实验目录")
    parser.add_argument("--phase", choices=("tune", "final"), default="tune")
    parser.add_argument("--save-tuning-checkpoint", action="store_true", help="保存最低 dev NLL 轮次及训练记录")
    parser.add_argument("--dev-calibration-only", action="store_true", help="仅用开发校准折的基因选择轮次")
    parser.add_argument("--protein-features", type=Path, help="固定人类 fit/dev 的 ESM-2 缓存目录")
    parser.add_argument("--seed", type=int, help="覆盖配置中的随机种子")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
