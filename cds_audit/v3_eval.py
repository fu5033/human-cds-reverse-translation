import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .__main__ import verify_locked_split, write_json
from .external_eval import HardPredictionSummary
from .metrics import StreamingSummary
from .reference import CODONS, CODON_TO_AA, SOURCE_SHA256, SYNONYMS, gene_components, load_reference, sha256
from .sequence_model import Config, IGNORE_TARGET, MaskedSiteClassifier, SequencePool, predict_batch


CODON_COUNT = len(CODONS)
GROUPS = [np.flatnonzero(synonyms) for synonyms in SYNONYMS]
CHOICES = np.full((len(GROUPS), max(map(len, GROUPS))), CODON_COUNT, dtype=np.int64)
CHOICE_INDEX = np.empty(CODON_COUNT, dtype=np.int64)
for amino_index, codons in enumerate(GROUPS):
    CHOICES[amino_index, :len(codons)] = codons
    CHOICE_INDEX[codons] = np.arange(len(codons))
CALIBRATION_SEED = 20261227
TEMPERATURES = (0.90, 0.95, 1.00, 1.05, 1.10, 1.15)
MEMORY_WEIGHTS = ((0, 0), (0.15, 0.35), (0.25, 0.50), (0.35, 0.65), (0.50, 0.80))
DECODE_STRENGTHS = (0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60, 0.80, 1.0)
ACCURACY_BUDGET = 0.003
RECIPE_VERSION = 1


class Evaluation:
    def __init__(self, records):
        self.records = records
        self.pool = SequencePool(records)
        self.targets = np.concatenate([record.codons for record in records])
        self.amino = CODON_TO_AA[self.targets]
        self.offsets = np.r_[0, np.cumsum(self.pool.lengths)]
        self.genes = np.repeat(self.pool.record_gene_indices, self.pool.lengths)
        self.reference_slots = CHOICE_INDEX[self.targets]

    def target_probabilities(self, probabilities):
        return probabilities[np.arange(len(self.targets)), self.reference_slots]

    def decode(self, probabilities, bias=None, strength=0):
        choices = CHOICES[self.amino]
        scores = probabilities if not strength else probabilities + strength * np.r_[bias, 0.0][choices]
        winners = np.where(choices < CODON_COUNT, scores, -np.inf).argmax(axis=1)
        return choices[np.arange(len(choices)), winners]


def jensen_shannon_counts(reference, prediction):
    mixture = (reference + prediction) / 2
    total = np.zeros_like(mixture, dtype=np.float64)
    for counts in (reference, prediction):
        ratio = np.divide(counts, mixture, out=np.ones_like(total), where=counts > 0)
        total += counts * np.log2(ratio)
    return total.sum(axis=-1) / (2 * reference.sum(axis=-1))


def scores(targets, predictions, truth_probabilities):
    if not len(targets):
        return None
    reference = np.bincount(targets, minlength=CODON_COUNT)
    prediction = np.bincount(predictions, minlength=CODON_COUNT)
    return {
        "n_sites": len(targets),
        "accuracy": float(np.mean(predictions == targets)),
        "jsd_weighted_bits": float(jensen_shannon_counts(reference, prediction)),
        "nll_nats": float(-np.log(truth_probabilities).mean(dtype=np.float64)),
    }


@torch.inference_mode()
def checkpoint_probabilities(path, evaluation, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = Config(**payload["config"])
    model = MaskedSiteClassifier(config).to(device).eval()
    model.load_state_dict(payload["state_dict"])
    result = np.empty((len(evaluation.targets), CHOICES.shape[1]), dtype=np.float32)
    for amino, targets, lengths, _, indices in evaluation.pool.batches(config, config.seed, False, with_indices=True):
        rows, positions = np.nonzero(targets.numpy() != IGNORE_TARGET)
        flat_indices = evaluation.offsets[indices[rows]] + positions
        choices = CHOICES[evaluation.amino[flat_indices]]
        features = evaluation.pool.batch_features(indices, lengths) if config.protein_feature_dim else None
        log_probs = predict_batch(model, amino, lengths, device, config.mixed_precision, features)
        gathered = log_probs[rows, positions].gather(1, torch.from_numpy(choices.clip(max=CODON_COUNT - 1)).to(device))
        result[flat_indices] = gathered.exp().cpu().numpy() * (choices < CODON_COUNT)
    if not np.allclose(result.sum(axis=1), 1, atol=2e-5) or np.any(evaluation.target_probabilities(result) <= 0):
        raise ValueError(f"权重概率未在正确的同义密码子集合内归一化：{path}")
    return result


def fit_checkpoint(path, split_hash):
    manifest = json.loads((path.parent / "run_manifest.json").read_text())
    digest = sha256(path)
    if (manifest["phase"] != "tune" or manifest["evaluation_split"] != "dev"
            or manifest["locked_split_manifest_sha256"] != split_hash or manifest["checkpoint_sha256"] != digest):
        raise ValueError(f"候选权重不是当前拆分中完整的 fit-only 权重：{path}")
    return {"path": str(path.resolve()), "sha256": digest}


def motif_keys(protein, width, omitted):
    if len(protein) < width:
        return np.empty(0, dtype=np.uint64)
    powers = 20 ** np.arange(width, dtype=np.uint64)
    powers[list(omitted)] = 0
    return np.lib.stride_tricks.sliding_window_view(protein.astype(np.uint64), width) @ powers


def motif_counts(training, width, omitted):
    by_gene = defaultdict(list)
    radius = width // 2
    for site in training:
        keys = motif_keys(CODON_TO_AA[site.codons], width, omitted)
        centers = site.codons[radius:len(site.codons) - radius].astype(np.uint64)
        by_gene[site.gene].append((keys << 6) | centers)
    unique_per_gene = [np.unique(np.concatenate(pieces)) for pieces in by_gene.values()]
    return np.unique(np.concatenate(unique_per_gene), return_counts=True)


def pattern_prior(training, evaluation, width, omitted, eligible):
    prior = np.zeros((len(evaluation.targets), CHOICES.shape[1]), dtype=np.float32)
    index, counts = motif_counts(training, width, omitted)
    if not len(index):
        return prior
    radius = width // 2
    for start, end in zip(evaluation.offsets[:-1], evaluation.offsets[1:]):
        if end - start < width:
            continue
        positions = np.flatnonzero(eligible[start + radius:end - radius])
        if not len(positions):
            continue
        keys = motif_keys(evaluation.amino[start:end], width, omitted)[positions]
        sites = start + radius + positions
        choices = CHOICES[evaluation.amino[sites]]
        query = (keys[:, None] << 6) | choices.astype(np.uint64)
        locations = np.searchsorted(index, query).clip(max=len(index) - 1)
        votes = np.where((index[locations] == query) & (choices < CODON_COUNT), counts[locations], 0)
        totals = votes.sum(axis=1)
        has_match = totals > 0
        prior[sites[has_match]] = votes[has_match] / totals[has_match, None]
    return prior


def motif_prior(training, evaluation, spaced):
    widths = np.zeros(len(evaluation.targets), dtype=np.int8)
    prior = pattern_prior(training, evaluation, 13, (), widths == 0)
    widths[prior.sum(axis=1) > 0] = 13
    shorter = pattern_prior(training, evaluation, 9, (), widths == 0)
    prior += shorter
    widths[shorter.sum(axis=1) > 0] = 9
    del shorter
    if spaced:
        combined = np.zeros_like(prior)
        matches = np.zeros(len(widths), dtype=np.int8)
        for left in range(6):
            spaced_prior = pattern_prior(training, evaluation, 13, (left, 12 - left), widths == 0)
            combined += spaced_prior
            matches += spaced_prior.sum(axis=1) > 0
        has_match = matches > 0
        prior[has_match] = combined[has_match] / matches[has_match, None]
        widths[has_match] = 11
    return prior, widths


def temperature_scale(probability, temperature):
    scaled = probability ** (1 / temperature)
    return scaled / scaled.sum(axis=1, keepdims=True)


def mix_memory(base, memory, widths, weights):
    mixture = np.where(widths == 13, weights[1], np.where(widths > 0, weights[0], 0)).astype(np.float32)
    return base * (1 - mixture[:, None]) + memory * mixture[:, None]


def calibration_genes(records):
    groups = gene_components(records)
    ordered = np.random.default_rng(CALIBRATION_SEED).permutation(len(groups))
    genes = {gene for index in ordered[:len(groups) // 2] for gene in groups[index]}
    return sorted(genes, key=int)


def calibration_split(evaluation):
    genes = calibration_genes(evaluation.records)
    return np.isin(evaluation.genes, [evaluation.pool.gene_index[gene] for gene in genes]), genes


def fit_bias(probabilities, amino, fit_frequencies):
    bias = np.zeros(CODON_COUNT, dtype=np.float32)
    for amino_index, codons in enumerate(GROUPS):
        values = probabilities[amino == amino_index, :len(codons)]
        if len(codons) < 2 or not len(values):
            continue
        desired = fit_frequencies[codons] / fit_frequencies[codons].sum()
        offsets = np.zeros(len(codons), dtype=np.float32)
        for _ in range(10):
            for choice, share in enumerate(desired):
                other = np.arange(len(codons)) != choice
                margin = (values[:, other] + offsets[other]).max(axis=1) - values[:, choice]
                offsets[choice] = np.quantile(margin, share)
            offsets -= offsets.mean()
        bias[codons] = offsets
    return bias


def tune(basis, evaluation, memory, widths, fit_frequencies):
    cal, genes = calibration_split(evaluation)
    selection = ~cal
    if not cal.any() or not selection.any():
        raise ValueError("开发集必须有相互独立的校准及选择基因组。")
    slots = evaluation.reference_slots[cal]
    indices = np.arange(len(slots))
    memory_truth = memory[cal][indices, slots]
    grid = []
    for temperature in TEMPERATURES:
        base_truth = temperature_scale(basis[cal], temperature)[indices, slots]
        for weights in MEMORY_WEIGHTS:
            mixed = mix_memory(base_truth[:, None], memory_truth[:, None], widths[cal], weights).ravel()
            grid.append({"temperature": temperature, "memory_weights": weights,
                         "calibration_nll": float(-np.log(mixed).mean(dtype=np.float64))})
    selected = min(grid, key=lambda row: row["calibration_nll"])
    calibrated = temperature_scale(basis, selected["temperature"])
    probabilities = mix_memory(calibrated, memory, widths, selected["memory_weights"])
    bias = fit_bias(probabilities[cal], evaluation.amino[cal], fit_frequencies)
    truth = evaluation.target_probabilities(probabilities)
    decoder_grid = []
    for strength in DECODE_STRENGTHS:
        hard = evaluation.decode(probabilities, bias, strength)
        decoder_grid.append({"strength": strength,
                             **scores(evaluation.targets[selection], hard[selection], truth[selection])})
    eligible = [row for row in decoder_grid if row["accuracy"] >= decoder_grid[0]["accuracy"] - ACCURACY_BUDGET]
    choice = min(eligible, key=lambda row: (row["jsd_weighted_bits"], -row["accuracy"]))
    return {**selected, "codon_bias": bias.tolist(), "decode_strength": choice["strength"]}, {
        "calibration_genes": genes,
        "selection_genes": sorted(set(evaluation.pool.gene_names) - set(genes), key=int),
        "probability_grid": grid,
        "decoder_grid": decoder_grid,
        "selection_accuracy_loss_budget": ACCURACY_BUDGET,
    }


def gene_statistics(evaluation, hard, truth, mask=slice(None)):
    shape = (len(evaluation.pool.gene_names), CODON_COUNT)
    genes = evaluation.genes[mask]
    targets = evaluation.targets[mask]
    hard = hard[mask]
    truth = truth[mask]
    by_gene = genes * CODON_COUNT
    return {
        "gene_ids": np.asarray(evaluation.pool.gene_names),
        "observed": np.bincount(by_gene + targets, minlength=np.prod(shape)).reshape(shape),
        "predicted": np.bincount(by_gene + hard, minlength=np.prod(shape)).reshape(shape),
        "correct": np.bincount(genes, weights=(hard == targets), minlength=shape[0]),
        "loss": np.bincount(genes, weights=-np.log(truth), minlength=shape[0]),
    }


def detailed_scores(evaluation, probabilities, hard):
    hard_summary = HardPredictionSummary(len(evaluation.pool.gene_names))
    probability_summary = StreamingSummary(len(evaluation.pool.gene_names))
    for record, start, end, gene_index in zip(
        evaluation.records, evaluation.offsets[:-1], evaluation.offsets[1:], evaluation.pool.record_gene_indices,
    ):
        hard_summary.update(evaluation.targets[start:end], hard[start:end], gene_index, record.gene)
        dense = np.zeros((end - start, CODON_COUNT + 1), dtype=np.float32)
        np.put_along_axis(dense, CHOICES[evaluation.amino[start:end]], probabilities[start:end], axis=1)
        with np.errstate(divide="ignore"):
            log_probs = np.log(dense[None, :, :CODON_COUNT])
        probability_summary.update(log_probs, evaluation.targets[None, start:end], [gene_index])
    result = hard_summary.result()
    del result["gene_rows"]
    result["probability"] = probability_summary.result()["probability"]
    result["n_sites"] = len(evaluation.targets)
    result["n_genes"] = len(evaluation.pool.gene_names)
    result["n_records"] = len(evaluation.records)
    return result


def paired_intervals(model, reference, draws=2000):
    if not np.array_equal(model["gene_ids"], reference["gene_ids"]) or not np.array_equal(model["observed"], reference["observed"]):
        raise ValueError("配对区间要求相同的基因及天然密码子计数。")
    gene_count = len(model["gene_ids"])
    weights = np.random.default_rng(CALIBRATION_SEED).multinomial(gene_count, np.full(gene_count, 1 / gene_count), size=draws)
    weights = weights.astype(np.float64)
    observed = weights @ model["observed"]
    sites = observed.sum(axis=1)
    deltas = {
        "accuracy": (weights @ (model["correct"] - reference["correct"])) / sites,
        "jsd_weighted_bits": (jensen_shannon_counts(observed, weights @ model["predicted"])
                              - jensen_shannon_counts(observed, weights @ reference["predicted"])),
        "nll_nats": (weights @ (model["loss"] - reference["loss"])) / sites,
    }
    return {"draws": draws, "seed": CALIBRATION_SEED,
            **{name: np.quantile(values, [0.025, 0.975]).tolist() for name, values in deltas.items()}}


def protein_overlap(training, evaluation):
    def digest(codons):
        return hashlib.sha256(CODON_TO_AA[codons].astype(np.uint8).tobytes()).digest()

    fit_proteins = {digest(site.codons) for site in training}
    overlapping_genes = {site.gene for site in evaluation.records if digest(site.codons) in fit_proteins}
    indices = [evaluation.pool.gene_index[gene] for gene in overlapping_genes]
    return np.isin(evaluation.genes, indices), len(overlapping_genes)


def external_comparison(path, evaluation, split_hash, model_stats):
    manifest = json.loads((path / "run_manifest.json").read_text())
    metrics = json.loads((path / "metrics.json").read_text())
    if (manifest["split_manifest_sha256"] != split_hash or manifest["reference_sha256"] != SOURCE_SHA256
            or metrics["evaluation_split"] != "held_out" or manifest["test_records"] != len(evaluation.records)
            or manifest["test_sense_codons"] != len(evaluation.targets)):
        raise ValueError(f"外部结果与当前历史评测面板不一致：{path}")
    with (path / "predictions.tsv").open(encoding="utf-8") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        for index, (site, row) in enumerate(zip(evaluation.records, rows, strict=True)):
            expected = (str(index), site.gene, site.digest, str(site.length), str(evaluation.offsets[index]))
            observed = tuple(row[field] for field in (
                "record_index", "gene_id", "exact_cds_sha256", "sense_codons", "probability_offset",
            ))
            if expected != observed:
                raise ValueError(f"外部结果与当前评测记录顺序不一致：{path} record={index}")
    hard = np.load(path / "predicted_codons.npy", mmap_mode="r")
    probability = np.load(path / "probabilities.npy", mmap_mode="r")
    if (hard.shape != evaluation.targets.shape or probability.shape != (len(hard), CODON_COUNT)
            or np.any(hard < 0) or np.any(hard >= CODON_COUNT) or not np.array_equal(CODON_TO_AA[hard], evaluation.amino)):
        raise ValueError(f"外部结果包含无效输出：{path}")
    truth = np.exp(probability[np.arange(len(hard)), evaluation.targets])
    external = scores(evaluation.targets, hard, truth)
    expected = (metrics["accuracy"]["micro"], metrics["hard_label_distribution"]["jsd_weighted_bits"],
                metrics["probability"]["nll_nats"])
    observed = (external["accuracy"], external["jsd_weighted_bits"], external["nll_nats"])
    if not np.allclose(expected, observed, atol=2e-6, rtol=0):
        raise ValueError(f"外部评测数组与既有指标不一致：{path}")
    return {
        "source": str(path), "model": manifest["name"], "checkpoint_sha256": manifest["checkpoint_sha256"],
        "hard_decode": manifest.get("hard_decode", "independent output"),
        "probability_conditioning": manifest["probability_conditioning"], **external,
        "paired_gene_bootstrap_95_percent": paired_intervals(model_stats, gene_statistics(evaluation, hard, truth)),
    }


def run(args):
    split_hash = sha256(args.split_manifest)
    recipe = json.loads(args.recipe.read_text()) if args.recipe else None
    if recipe and (recipe.get("version") != RECIPE_VERSION or recipe["reference_sha256"] != SOURCE_SHA256
                   or recipe["split_sha256"] != split_hash):
        raise ValueError("冻结配方版本、输入数据或拆分不一致。")
    paths = [Path(row["path"]) for row in recipe["checkpoints"]] if recipe else args.checkpoint
    checkpoints = [fit_checkpoint(path, split_hash) for path in paths]
    if len({row["sha256"] for row in checkpoints}) != len(checkpoints):
        raise ValueError("集成不能包含重复的候选权重。")
    if recipe and checkpoints != recipe["checkpoints"]:
        raise ValueError("冻结配方中的 checkpoint 与现有权重不一致。")
    if args.v2_checkpoint:
        v2_manifest = json.loads((args.v2_checkpoint.parent / "run_manifest.json").read_text())
        if (v2_manifest["phase"] != "final" or v2_manifest["locked_split_manifest_sha256"] != split_hash
                or v2_manifest["checkpoint_sha256"] != sha256(args.v2_checkpoint)):
            raise ValueError("V2 最终权重或拆分哈希不匹配。")

    sites, _ = load_reference(args.reference)
    partitions, _, _ = verify_locked_split(sites, args.split_manifest)
    split_name = "held_out" if recipe else "dev"
    evaluation = Evaluation(partitions[split_name])
    device = torch.device(args.device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)

    inputs = []
    results = {}
    for index, path in enumerate(paths, start=1):
        probability = checkpoint_probabilities(path, evaluation, device)
        inputs.append(probability)
        if not recipe:
            results[f"member_{index}"] = scores(evaluation.targets, evaluation.decode(probability),
                                                 evaluation.target_probabilities(probability))
        print(f"{split_name}: inferred {path.parent.name}", flush=True)
    basis = np.mean(inputs, axis=0, dtype=np.float32)
    del inputs
    spaced = recipe.get("spaced_motifs", False) if recipe else args.spaced_motifs
    memory, widths = motif_prior(partitions["fit"], evaluation, spaced)
    if not recipe:
        frequencies = np.bincount(np.concatenate([site.codons for site in partitions["fit"]]), minlength=CODON_COUNT) + 0.5
        choices, development = tune(basis, evaluation, memory, widths, frequencies)
        recipe = {**choices, "version": RECIPE_VERSION, "checkpoints": checkpoints,
                  "reference_sha256": SOURCE_SHA256, "split_sha256": split_hash,
                  "spaced_motifs": spaced, "fitted_on": "fit checkpoints; dev calibration and dev decoder selection"}
        write_json(args.output / "frozen_recipe.json", recipe)
        write_json(args.output / "development.json", development)
    else:
        write_json(args.output / "frozen_recipe.json", recipe)

    calibrated = temperature_scale(basis, recipe["temperature"])
    mixed = mix_memory(calibrated, memory, widths, recipe["memory_weights"])
    del memory
    hard = evaluation.decode(mixed, recipe["codon_bias"], recipe["decode_strength"])
    truth = evaluation.target_probabilities(mixed)
    basis_truth = evaluation.target_probabilities(basis)
    ensemble_hard = evaluation.decode(basis)
    greedy = evaluation.decode(mixed)
    overlap, overlap_genes = protein_overlap(partitions["fit"], evaluation)
    results.update({
        "ensemble": scores(evaluation.targets, ensemble_hard, basis_truth),
        "temperature_only": scores(evaluation.targets, ensemble_hard, evaluation.target_probabilities(calibrated)),
        "memory_greedy": scores(evaluation.targets, greedy, truth),
        "v3": scores(evaluation.targets, hard, truth),
        "strata": {
            str(width): {
                "ensemble": scores(evaluation.targets[widths == width], ensemble_hard[widths == width],
                                   basis_truth[widths == width]),
                "v3": scores(evaluation.targets[widths == width], hard[widths == width], truth[widths == width]),
            } for width in (0, 9, 11, 13) if (widths == width).any()
        },
        "exact_protein_overlap": {
            "n_genes_with_exact_protein_in_fit": overlap_genes,
            "ensemble_excluding_genes": scores(evaluation.targets[~overlap], ensemble_hard[~overlap], basis_truth[~overlap]),
            "v3_excluding_genes": scores(evaluation.targets[~overlap], hard[~overlap], truth[~overlap]),
        },
    })
    write_json(args.output / "metrics.json", {
        "evaluation_split": split_name, "n_genes": len(evaluation.pool.gene_names), "n_records": len(evaluation.records),
        "run_mode": "historical_comparison" if args.recipe else "development", **results,
    })
    write_json(args.output / "v3_detailed.json", detailed_scores(evaluation, mixed, hard))
    model_stats = gene_statistics(evaluation, hard, truth)
    np.savez_compressed(args.output / "v3_gene_stats.npz", **model_stats)
    if args.v2_checkpoint:
        baseline = checkpoint_probabilities(args.v2_checkpoint, evaluation, device)
        baseline_hard = evaluation.decode(baseline)
        baseline_truth = evaluation.target_probabilities(baseline)
        baseline_stats = gene_statistics(evaluation, baseline_hard, baseline_truth)
        np.savez_compressed(args.output / "v2_gene_stats.npz", **baseline_stats)
        write_json(args.output / "vs_v2.json", {
            "v2": scores(evaluation.targets, baseline_hard, baseline_truth),
            "v3": results["v3"],
            "paired_gene_bootstrap_95_percent": paired_intervals(model_stats, baseline_stats),
        })
    if args.external:
        write_json(args.output / "external_comparisons.json", [
            external_comparison(path, evaluation, split_hash, model_stats) for path in args.external
        ])
    write_json(args.output / "run_manifest.json", {
        "evaluation_split": split_name, "reference_sha256": SOURCE_SHA256, "split_sha256": split_hash,
        "checkpoint_entries": checkpoints, "frozen_recipe_sha256": sha256(args.output / "frozen_recipe.json"),
        "v2_checkpoint_sha256": sha256(args.v2_checkpoint) if args.v2_checkpoint else None,
        "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in ("v3_eval.py", "sequence_model.py")},
        "numpy": np.__version__, "torch": torch.__version__, "device": str(device),
    })
    print(json.dumps(results["v3"], ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description="人类固定 CDS 拆分的 V3 开发集校准或冻结历史对比")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path, action="append", help="一个或多个已完成的 fit-only 候选")
    mode.add_argument("--recipe", type=Path, help="冻结配方，仅用于历史 held_out 的复算")
    parser.add_argument("--v2-checkpoint", type=Path)
    parser.add_argument("--external", type=Path, action="append", help="现有 held_out 外部评测产物目录")
    parser.add_argument("--spaced-motifs", action="store_true", help="开发集上测试只见间隔片段的位置")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if (args.v2_checkpoint or args.external) and not args.recipe:
        parser.error("V2 最终权重和缓存的外部结果只能参与历史 held_out 配对。")
    if args.spaced_motifs and args.recipe:
        parser.error("历史评测必须使用冻结的检索设置。")
    try:
        run(args)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
