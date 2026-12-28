import numpy as np

from .reference import AMINO_ACIDS, CODON_BASES, CODONS, CODON_TO_AA, SYNONYMS


PSEUDOCOUNT = 0.5


def frequency_baseline(fit_targets, amino_acids):
    counts = np.bincount(fit_targets, minlength=len(CODONS)) + PSEUDOCOUNT
    totals = (SYNONYMS @ counts)[amino_acids]
    return np.where(SYNONYMS[amino_acids], np.log(counts[None, :] / totals[:, None]), -np.inf)


def jsd_bits(observed, chosen):
    observed = observed / observed.sum()
    chosen = chosen / chosen.sum()
    mixture = (observed + chosen) / 2

    def kl(distribution):
        present = distribution > 0
        return np.sum(distribution[present] * np.log2(distribution[present] / mixture[present]))

    return float((kl(observed) + kl(chosen)) / 2)


def calibration(confidence, correct, bins):
    assignment = np.minimum((confidence * bins).astype(int), bins - 1)
    counts = np.bincount(assignment, minlength=bins)
    sums_confidence = np.bincount(assignment, weights=confidence, minlength=bins)
    sums_correct = np.bincount(assignment, weights=correct, minlength=bins)
    table = [
        {
            "lower": index / bins,
            "upper": (index + 1) / bins,
            "n": int(count),
            "mean_confidence": float(sums_confidence[index] / count) if count else None,
            "accuracy": float(sums_correct[index] / count) if count else None,
        }
        for index, count in enumerate(counts)
    ]
    return {"ece": float(np.abs(sums_confidence - sums_correct).sum() / len(correct)), "bins": table}


def summarize(log_probs, targets, genes):
    log_probs = np.asarray(log_probs, dtype=np.float64)
    reference_aa = CODON_TO_AA[targets]
    allowed = SYNONYMS[reference_aa]
    probabilities = np.exp(log_probs)
    if not np.allclose(probabilities.sum(axis=1), 1) or np.any(probabilities[~allowed] != 0):
        raise ValueError("概率必须在同义密码子内归一化。")
    positions = np.arange(len(targets))
    reference_log_prob = log_probs[positions, targets]
    if not np.all(np.isfinite(reference_log_prob)):
        raise ValueError("参考密码子的对数概率必须为有限值。")

    ranked = np.argsort(-log_probs, axis=1, kind="stable")
    chosen = ranked[:, 0]
    correct = chosen == targets
    confidence = probabilities[positions, chosen]
    nll = -reference_log_prob.mean()
    _, gene_index = np.unique(genes, return_inverse=True)
    gene_accuracy = np.bincount(gene_index, weights=correct) / np.bincount(gene_index)
    observed = np.bincount(targets, minlength=len(CODONS))
    hard = np.bincount(chosen, minlength=len(CODONS))
    aa_counts = np.bincount(reference_aa, minlength=len(AMINO_ACIDS))
    supported = np.flatnonzero(aa_counts)
    aa_jsd = np.array([jsd_bits(observed[SYNONYMS[index]], hard[SYNONYMS[index]]) for index in supported])
    degeneracy = allowed.sum(axis=1)

    return {
        "n_sites": len(targets),
        "n_genes": len(gene_accuracy),
        "accuracy": {
            "micro": float(correct.mean()),
            "macro_gene": float(gene_accuracy.mean()),
            "top_k": {str(rank): float((ranked[:, :rank] == targets[:, None]).any(axis=1).mean()) for rank in (1, 2, 3)},
            "by_codon_base": (CODON_BASES[chosen] == CODON_BASES[targets]).mean(axis=0).tolist(),
            "by_aa": {AMINO_ACIDS[index]: float(correct[reference_aa == index].mean()) for index in supported},
            "by_degeneracy": {str(degree): float(correct[degeneracy == degree].mean()) for degree in np.unique(degeneracy)},
        },
        "hard_label_distribution": {
            "jsd_weighted_bits": float(np.dot(aa_jsd, aa_counts[supported]) / len(targets)),
            "jsd_aa_macro_bits": float(aa_jsd.mean()),
            "n_observed_aa": len(supported),
            "jsd_third_base_bits": jsd_bits(
                np.bincount(CODON_BASES[targets, 2], minlength=4),
                np.bincount(CODON_BASES[chosen, 2], minlength=4),
            ),
            "tv": float(np.abs(observed - hard).sum() / (2 * len(targets))),
        },
        "probability": {
            "nll_nats": float(nll),
            "perplexity": float(np.exp(nll)),
            "brier": float((np.square(probabilities).sum(axis=1) - 2 * probabilities[positions, targets] + 1).mean()),
            "calibration_10": calibration(confidence, correct, 10),
            "calibration_20": calibration(confidence, correct, 20),
            "calibration_by_degeneracy": {
                str(degree): calibration(confidence[degeneracy == degree], correct[degeneracy == degree], 10)
                for degree in np.unique(degeneracy)
            },
        },
    }


class StreamingSummary:
    def __init__(self, gene_count):
        self.gene_count = gene_count
        self.n = 0
        self.nll_sum = 0.0
        self.brier_sum = 0.0
        self.topk_hits = np.zeros(3, dtype=np.int64)
        self.position_hits = np.zeros(3, dtype=np.int64)
        self.position_counts = np.zeros(3, dtype=np.int64)
        self.observed = np.zeros(len(CODONS), dtype=np.int64)
        self.predicted = np.zeros(len(CODONS), dtype=np.int64)
        self.aa_hits = np.zeros(len(AMINO_ACIDS), dtype=np.int64)
        self.aa_counts = np.zeros(len(AMINO_ACIDS), dtype=np.int64)
        self.degeneracy_hits = np.zeros(7, dtype=np.int64)
        self.degeneracy_counts = np.zeros(7, dtype=np.int64)
        self.gene_hits = np.zeros(gene_count, dtype=np.int64)
        self.gene_counts = np.zeros(gene_count, dtype=np.int64)
        self.gene_nll = np.zeros(gene_count, dtype=np.float64)
        self.calibration_counts = {bins: np.zeros(bins, dtype=np.int64) for bins in (10, 20)}
        self.calibration_confidence = {bins: np.zeros(bins, dtype=np.float64) for bins in (10, 20)}
        self.calibration_correct = {bins: np.zeros(bins, dtype=np.int64) for bins in (10, 20)}

    def update(self, log_probs, targets, genes):
        log_probs = np.asarray(log_probs, dtype=np.float32).reshape(-1, len(CODONS))
        targets = np.asarray(targets, dtype=np.int64)
        if targets.ndim != 2:
            raise ValueError("批量目标必须为带 -100 padding 的二维数组。")
        genes = np.asarray(genes, dtype=np.int64)
        valid_rows, positions = np.nonzero(targets >= 0)
        genes = genes[valid_rows]
        valid = targets >= 0
        log_probs = log_probs[valid.reshape(-1)]
        targets = targets[valid]
        if not len(targets):
            return

        aa = CODON_TO_AA[targets]
        probabilities = np.exp(log_probs)
        expected = SYNONYMS[aa]
        if not np.allclose(probabilities.sum(axis=1), 1, atol=2e-5) or np.any(probabilities[~expected] != 0):
            raise ValueError("模型概率未在对应氨基酸的同义密码子集合内归一化。")
        rows = np.arange(len(targets))
        reference_log_probs = log_probs[rows, targets]
        ranked = np.argsort(-log_probs, axis=1, kind="stable")[:, :3]
        chosen = ranked[:, 0]
        correct = chosen == targets
        confidence = probabilities[rows, chosen]
        degeneracy = expected.sum(axis=1)

        self.n += len(targets)
        self.nll_sum += float(-reference_log_probs.sum(dtype=np.float64))
        self.brier_sum += float((np.square(probabilities).sum(axis=1) - 2 * probabilities[rows, targets] + 1).sum(dtype=np.float64))
        self.topk_hits += np.asarray([(ranked[:, :k] == targets[:, None]).any(axis=1).sum() for k in (1, 2, 3)])
        self.position_hits += np.bincount(positions % 3, weights=correct, minlength=3).astype(np.int64)
        self.position_counts += np.bincount(positions % 3, minlength=3)
        self.observed += np.bincount(targets, minlength=len(CODONS))
        self.predicted += np.bincount(chosen, minlength=len(CODONS))
        self.aa_hits += np.bincount(aa, weights=correct, minlength=len(AMINO_ACIDS)).astype(np.int64)
        self.aa_counts += np.bincount(aa, minlength=len(AMINO_ACIDS))
        self.degeneracy_hits += np.bincount(degeneracy, weights=correct, minlength=7).astype(np.int64)
        self.degeneracy_counts += np.bincount(degeneracy, minlength=7)
        self.gene_hits += np.bincount(genes, weights=correct, minlength=self.gene_count).astype(np.int64)
        self.gene_counts += np.bincount(genes, minlength=self.gene_count)
        self.gene_nll += np.bincount(genes, weights=-reference_log_probs, minlength=self.gene_count)
        for bins in (10, 20):
            assignment = np.minimum((confidence * bins).astype(int), bins - 1)
            self.calibration_counts[bins] += np.bincount(assignment, minlength=bins)
            self.calibration_confidence[bins] += np.bincount(assignment, weights=confidence, minlength=bins)
            self.calibration_correct[bins] += np.bincount(assignment[correct], minlength=bins)

    def _calibration(self, bins):
        counts = self.calibration_counts[bins]
        confidence = self.calibration_confidence[bins]
        correct = self.calibration_correct[bins]
        table = [
            {
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "n": int(count),
                "mean_confidence": float(confidence[index] / count) if count else None,
                "accuracy": float(correct[index] / count) if count else None,
            }
            for index, count in enumerate(counts)
        ]
        return {"ece": float(np.abs(confidence - correct).sum() / self.n), "bins": table}

    def result(self):
        if not self.n:
            raise ValueError("没有可评估的密码子位点。")
        aa_counts = self.aa_counts
        supported = np.flatnonzero(aa_counts)
        aa_jsd = np.asarray([
            jsd_bits(self.observed[SYNONYMS[index]], self.predicted[SYNONYMS[index]])
            for index in supported
        ])
        gene_valid = self.gene_counts > 0
        nll = self.nll_sum / self.n
        return {
            "n_sites": int(self.n),
            "n_genes": int(gene_valid.sum()),
            "accuracy": {
                "micro": float(self.topk_hits[0] / self.n),
                "macro_gene": float(np.mean(self.gene_hits[gene_valid] / self.gene_counts[gene_valid])),
                "top_k": {str(index + 1): float(self.topk_hits[index] / self.n) for index in range(3)},
                "by_codon_base": (self.position_hits / self.position_counts).tolist(),
                "by_aa": {AMINO_ACIDS[index]: float(self.aa_hits[index] / aa_counts[index]) for index in supported},
                "by_degeneracy": {
                    str(index): float(self.degeneracy_hits[index] / self.degeneracy_counts[index])
                    for index in range(1, len(self.degeneracy_counts))
                    if self.degeneracy_counts[index]
                },
            },
            "hard_label_distribution": {
                "jsd_weighted_bits": float(np.dot(aa_jsd, aa_counts[supported]) / self.n),
                "jsd_aa_macro_bits": float(aa_jsd.mean()),
                "n_observed_aa": int(len(supported)),
                "jsd_third_base_bits": jsd_bits(
                    np.bincount(CODON_BASES[:, 2], weights=self.observed, minlength=4),
                    np.bincount(CODON_BASES[:, 2], weights=self.predicted, minlength=4),
                ),
                "tv": float(np.abs(self.observed - self.predicted).sum() / (2 * self.n)),
            },
            "probability": {
                "nll_nats": float(nll),
                "macro_gene_nll_nats": float(np.mean(self.gene_nll[gene_valid] / self.gene_counts[gene_valid])),
                "perplexity": float(np.exp(nll)),
                "brier": float(self.brier_sum / self.n),
                "calibration_10": self._calibration(10),
                "calibration_20": self._calibration(20),
            },
        }
