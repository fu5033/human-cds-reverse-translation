# Human Native-CDS Reverse Translation Benchmark

This project asks how much natural synonymous-codon information in a human reference coding sequence (CDS) can be recovered when only the protein amino-acid sequence is known. It implements and evaluates a BiLSTM + four-head local self-attention model and compares it with CodonTransformer, human-adapted ReverTra, and GEMORNA on a common human CDS holdout panel.

## What This Project Does

Once a protein sequence is fixed, multiple synonymous codons remain possible. This benchmark treats reverse translation as an information-recovery problem: given only the amino-acid sequence, it measures whether a model can recover the reference CDS's per-site codon choices, aggregate synonymous-codon distribution, and probability assigned to the natural codon.

This is not a codon-optimization project aimed at increasing expression or designing an optimal mRNA, and it does not measure expression, antigen presentation, or immunogenicity. The main protocol does not provide a natural codon prefix; autoregressive comparators receive deployment probability scores along their own independently generated prefixes.

## Current Benchmark

- **Data panel:** Human RefSeq GRCh38.p14; approximately 90% development and 10% holdout by gene. The complete filtering and split protocol is documented in the [English benchmark report](docs/human-cds-reverse-translation-benchmark.md) and the [Chinese report](docs/human-cds-reverse-translation-benchmark.zh.md).
- **Holdout size:** 1,931 genes, 4,755 CDSs, and 2,812,139 non-terminal codon sites.
- **Models:** BiLSTM + four-head local self-attention, CodonTransformer, human-adapted ReverTra, and GEMORNA.
- **Primary metrics:** reverse-translation micro-accuracy (higher is better), amino-acid-site-weighted JSD (lower is better), and deployment NLL (lower is better). Strict definitions and model-level results are provided in the report and the [full-precision CSV](docs/human-cds-reverse-translation-benchmark.csv).

### Four-Model Holdout Comparison

| Model | Reverse-translation micro-accuracy ↑ | Weighted JSD ↓ (bit) | Deployment NLL ↓ (nat/site) |
|---|---:|---:|---:|
| **BiLSTM + four-head self-attention (ours)** | **55.2426%** | **0.021079** | **0.983655** |
| CodonTransformer | 48.5877% | 0.100754 | 1.306167 |
| ReverTra (human-adapted) | 48.4172% | 0.062431 | 1.252619 |
| GEMORNA (synonymous-constrained independent greedy) | 43.4885% | 0.079904 | 1.398818 |

**Metric definitions and the PNAS relationship:** Reverse-translation accuracy measures per-site hard-output matches; weighted JSD measures differences in first-order synonymous-codon frequencies; NLL scores the probability assigned to the natural codon. `PPL=exp(NLL)` is an alternative representation of the same probabilistic score, not a separate fourth primary metric. The PNAS ReverTra study also analyzed accuracy and PPL by expression level and used the findings to discuss evolution-related codon patterns. This project has not yet performed expression, conservation, or orthology stratification, so the current scores are not presented as validated evolutionary predictive ability.

**Current advantage:** Our model achieves the best value on all three primary metrics in this comparison. Relative to the strongest external comparator for each metric, accuracy is higher by **6.6550 percentage points** (CodonTransformer), while weighted JSD is lower by **0.041352 bit** and deployment NLL is lower by **0.268964 nat/site** (both relative to ReverTra). These values are measured by this project on the same historical holdout panel, not copied from the original papers.

**Interpretation boundary:** This shows that the current configuration leads under the data and inference protocol defined in the report. It does not establish superiority on every dataset, on unfamiliar homologous families, or under equal training budgets. The holdout panel was inspected in earlier project experiments and is not a newly sealed blind test; external-model pretraining, host adaptation, and probability conditions are also not identical. See the [benchmark report](docs/human-cds-reverse-translation-benchmark.md) for the full limitations.

## Files

- [English benchmark report (primary)](docs/human-cds-reverse-translation-benchmark.md): background, data protocol, metric definitions, comparison results, limitations, and next steps.
- [Chinese benchmark report](docs/human-cds-reverse-translation-benchmark.zh.md): Chinese version of the primary report.
- [Machine-readable results](docs/human-cds-reverse-translation-benchmark.csv): unrounded primary results for all four models.
- [AA-CNN/TCN English handoff](docs/AA-CNN-TCN-handoff.en.md): fixed *E. coli* baseline, evidence status, and PNAS/ReverTra metric boundaries.
- [Model architecture](cds_audit/sequence_model.py), [training entry point](cds_audit/__main__.py), and [frozen evaluator](cds_audit/v3_eval.py).
- [Training configuration](configs/v3-protein-context.yaml) and [dependency list](requirements.txt).
- [Current version](VERSION) and [changelog](CHANGELOG.md).

## Running

```bash
python -m pip install -r requirements.txt
python -m cds_audit --help
python -m cds_audit.v3_eval --help
```

The configuration defaults to seed `2026`; the second seed model used in the report is passed through the training entry point with `--seed 2027`. Training and evaluation require the corresponding RefSeq CDS file and locked split list. The historical evaluation also requires the frozen recipe and model checkpoints. External comparators require their respective weights, code, or prediction caches. These large files and experimental inputs are not distributed with the repository, so the historical results cannot be reproduced by cloning the repository alone; see the report's section on code, results, and reproducibility materials.

## Versioning

The current benchmark is **1.0.0**, representing the first public report, code snapshot, and four-model results. `VERSION` records the current repository content version, and `CHANGELOG.md` records each change. For a formal release, use the corresponding Git tag, such as `v1.0.0`.

The project follows `MAJOR.MINOR.PATCH`:

- **PATCH:** Documentation, link, or implementation fixes that do not change the data, protocol, or reported values.
- **MINOR:** Additional models, ablations, or results under the existing benchmark definition; previous results remain available and new results are clearly versioned.
- **MAJOR:** Protocol changes that break direct comparability, such as changing the reference-data version, split, natural-prefix rule, or primary metric definitions.

If a code correction changes reported values, the changelog must describe the impact and the result version must be updated; reported results must not be silently overwritten.
