# E. coli Reverse-Translation Handoff: AA-CNN + Whole-Protein TCN

2026-12-15 · Fixed test set · Statistical-reproduction edition

## Executive Summary

This handoff covers a logit-stacking model that combines an amino-acid CNN (AA-CNN) with a whole-protein temporal convolutional network (TCN). On the fixed test set, it exactly recovered **75,714 of 134,342** reference codons: a micro-averaged reverse-translation accuracy of **56.3591%**. The unweighted mean of per-gene accuracy is **55.2406%**. The 1.12-percentage-point difference reflects the greater influence of longer genes in the micro average.

The original archive contains all 423 test-gene IDs, hit counts, scored-site counts, a verification script, and SHA-256 entries. This English handoff preserves the scientific interpretation and metric limitations. It does not contain the original sequences, model weights, or training implementation, so it cannot reproduce model inference or retrain the model. The human benchmark and its four-model comparison are documented in the [main benchmark report](human-cds-reverse-translation-benchmark.md).

## Task and Model

Several synonymous codons can encode the same amino acid. The task is to infer, from a protein sequence, the codon used at each position in its natural reference CDS. The test input contains neither reference codons nor measured expression values. A predicted codon can differ from the reference while still encoding the same amino acid.

```text
                 Protein amino-acid sequence
                ┌────────┴────────┐
             AA-CNN          Whole-protein TCN
       local, multiscale       sequence context and
       sequence patterns       global summary features
                └────────┬────────┘
                   logit fusion
                         ↓
            prediction among synonymous codons
                         ↓
Reference CDS ────────→ position-wise comparison ──→ per-gene counts
```

The AA-CNN models local patterns across neighboring positions. The TCN combines positional features with a summary of the full protein. Logits are scores before conversion to probabilities. The calibration set determines the fusion settings. Aggregate scores do not identify the independent contribution of either branch.

## Data and Version

The split manifest records seed 42 and uses `exact_cds_group`, grouping identical CDS records. The train, calibration, and test sets contain 3,418, 425, and 423 records, respectively, for 4,266 unique IDs. The manifest's `validation` split corresponds to calibration. Disjoint IDs and exact-CDS grouping do **not** establish protein-family isolation.

The evaluated record is `baseline_test` under `structure_proxy_stack_v3_full`. That directory also contains later experiments; only the `baseline` fields correspond to this handoff. The 56.8536% result on 85 shared held-out records belongs to a different three-seed ensemble and must not replace this baseline. An older project document reports 55.2160%; the cause of that discrepancy has not been established.

| Statistic | Value | Evidence |
|---|---:|---|
| Calibration-set codon accuracy | 74,392 / 130,422 = 57.0395% | `baseline_calibration` summary |
| Test-set micro codon accuracy | 56.359143% | Recomputable from the appendix |
| Test-set macro gene accuracy | 55.240567% | Recomputable from the appendix |
| Test-set mean negative log-likelihood (NLL) | 0.9615513862 nat/site | Historical summary; per-site probabilities unavailable |
| Test-set perplexity (PPL) | 2.615751368 | Consistent with `exp(NLL)`; per-site probabilities unavailable |
| Translation consistency | 100% | Historical summary; per-site outputs unavailable |

Micro accuracy is total correct codons divided by total scored codons. Macro gene accuracy is the arithmetic mean of the 423 per-gene accuracy ratios. The scored-site count uses the archive's `codons` field. The appendix alone cannot independently establish how terminal or invalid positions were handled. Recovering a natural codon is not evidence of improved expression, stability, or clinical effect.

## Evaluation Criteria and Evidence Status

The requested comparison has three complementary axes. For this archived baseline, the available evidence does **not** support a complete three-axis comparison.

| Criterion | Strict operational definition | Status for this handoff |
|---|---|---|
| **Reverse-translation accuracy** | Micro accuracy: exact predicted-versus-reference codon matches divided by all scored sense-codon sites. Also report macro gene accuracy separately. Another synonymous codon counts as a mismatch. | Available: **56.359143% micro**, **55.240567% gene-macro**. |
| **Output-distribution fidelity** | For each amino acid `a`, form `P_a` from reference synonymous-codon frequencies and `Q_a` from predicted frequencies over the same test sites. Compute `JSD_a = 0.5 KL₂(P_a‖M_a) + 0.5 KL₂(Q_a‖M_a)`, where `M_a=(P_a+Q_a)/2`; report `Σ_a (N_a/N) JSD_a` in bits, lower is better. | **Unavailable.** Per-gene hit counts do not identify which wrong codons were predicted. Per-site predicted codons or amino-acid-stratified codon counts are required. Do not infer JSD from accuracy or fill it with zero. |
| **Probabilistic predictive performance** | Mean site-wise NLL: `−(1/N) Σᵢ ln pᵢ(yᵢ)`, where `yᵢ` is the observed reference codon and probabilities are normalized over synonymous candidates. PPL is `exp(NLL)`. Lower is better. | Historical summary reports NLL **0.9615513862 nat/site** and PPL **2.615751368**. Without saved probabilities, these values cannot be independently recomputed. NLL and PPL are two representations of one score, not separate wins. |

### Relation to the PNAS/ReverTra Study

The PNAS ReverTra study evaluates codon prediction with accuracy and masking-mode perplexity, and examines how prediction scores vary with gene-expression level when discussing evolutionary patterns in codon usage [1]. Under natural-log cross-entropy, `PPL = exp(NLL)`, so the probability-score definitions are mathematically related. This does not make scores directly comparable: the model, data, input context, inference mode, and aggregation protocol differ. In particular, this handoff's NLL is only a historical summary, and no per-site probabilities or expression annotations are included here.

NLL/PPL alone should not be described as proof that this model recovered an evolutionary signal. A claim about evolutionary predictive ability requires a prespecified analysis relating prediction performance to relevant biological annotations, such as expression level or conservation, on a suitably controlled test set. The current exact-CDS split does not isolate protein families.

## Independent Verification

The original archive's verifier, 423-row appendix, and SHA-256 entries are not reproduced in this English summary. To independently audit the baseline, preserve the original handoff archive and run its Python verifier against the archived Markdown. A successful audit should reproduce 423 records, 75,714 total hits, 134,342 scored sites, 56.359143% micro accuracy, and 55.240567% macro gene accuracy.

The archive verifier's second mode checks four JSON files byte-for-byte against their SHA-256 hashes. A newline conversion changes a file hash; preserve the original file and investigate any mismatch rather than editing the expected digest.

## Handoff and Next Steps

1. Report the audit scope, sample count, total hits, and both accuracy aggregations. If only this English summary is available, state that the original predictions have not been independently verified.
2. For any historical-score comparison, first align IDs, per-gene scored-site counts, reference versions, and shared records. Report excluded and missing records. Per-gene totals cannot reveal which individual sites changed from incorrect to correct or vice versa.
3. No verified paired record for CodonTransformer post-processing is currently available. Its processed accuracy and change are unknown, not zero. Reanalysis of already viewed results is exploratory.
4. To complete the distribution-fidelity criterion, recover per-site predictions or synonymous-codon counts stratified by amino acid. To verify probabilistic scores, recover per-site probabilities. For evolutionary interpretation, add prespecified expression/conservation analyses and use a family-aware, independently held-out test set.
5. Preserve the version summary, raw statistics, discrepancy notes, and unresolved questions at handoff. Do not infer PPL from accuracy; PPL can only be derived from NLL, and neither can be independently verified here without the probability output.

## Reference

1. Sidi, T., Bahiri-Elitzur, S., Tuller, T. & Kolodny, R. [Predicting gene sequences with AI to study codon usage patterns](https://doi.org/10.1073/pnas.2410003121). *Proceedings of the National Academy of Sciences* 122(1), e2410003121 (2025; first published online December 31, 2024). [Author code](https://github.com/siditom-cs/ReverTra).
