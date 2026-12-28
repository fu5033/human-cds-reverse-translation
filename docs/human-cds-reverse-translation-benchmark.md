# Human Native-CDS Reverse Translation: A Four-Model Benchmark of BiLSTM with Four-Head Self-Attention

## Abstract

The same protein can be encoded by many synonymous codon sequences. This study asks: **given only an amino-acid sequence, how much of the natural codon information in a human reference coding sequence (CDS) can a model recover?** We evaluate a BiLSTM + four-head self-attention model on a fixed historical human RefSeq holdout panel and compare it with CodonTransformer, human-adapted ReverTra, and GEMORNA. The evaluation contains **1,931 genes, 4,755 CDSs, and 2,812,139 non-terminal codon sites**.

Under the main protocol, which does not provide a natural codon prefix, our model achieves **55.2426% reverse-translation micro-accuracy, 0.021079 bit weighted Jensen–Shannon divergence (JSD), and 0.983655 nat/site deployment negative log-likelihood (NLL)**. It is better on all three metrics than the three comparator configurations under this protocol. Relative to the strongest external comparator for each metric, accuracy is higher by **6.6550 percentage points**, JSD is lower by **0.041352 bit**, and deployment NLL is lower by **0.268964 nat/site**. Ablations show that matching protein fragments in the training data provide most of the accuracy and probabilistic gains. These results do not establish the same advantage on unfamiliar homologous families, and they do not evaluate expression efficiency, antigen presentation, or immunogenicity.

## 1. Data and Splits

We used the fixed NCBI RefSeq human GRCh38.p14 annotation release [1], `GCF_000001405.40-RS_2023_03`, specifically `GCF_000001405.40_GRCh38.p14_cds_from_genomic.fna.gz`. We retained CDSs corresponding to `NP_` proteins with a GeneID on primary nuclear chromosomes, used the standard genetic code (table 1), and required complete annotations that start with ATG and contain a terminal stop codon. We excluded internal stops, ambiguous bases, non-standard translations, partial CDSs, and records shorter than 19 triplets including the terminal triplet. Terminal stop codons and padding are excluded from evaluation.

Identical CDSs within a gene were deduplicated after removing the terminal stop codon. If different genes shared an identical non-terminal CDS, they were assigned to the same connected component before splitting so that the same CDS could not cross split boundaries. The outer split contains approximately **90% development data and 10% holdout data**; the development pool was further divided into `fit` and `dev`. Split seeds are `2026` and `2027`, and all four models use exactly the same `held_out` panel.

| Set | Genes | CDSs | Non-terminal codon sites | Use for our model |
|---|---:|---:|---:|---|
| `fit` | 15,638 | 40,823 | 24,556,825 | Update weights; build protein-fragment statistics and synonymous-codon reference frequencies |
| `dev` | 1,737 | 4,367 | 2,525,047 | Select epochs, calibrate probabilities, and select hard decisions; not included in our weight training or fragment statistics |
| `held_out` | 1,931 | 4,755 | 2,812,139 | Historical benchmark evaluation after the configuration is frozen |

The `held_out` panel had already been inspected in earlier project experiments and is not a newly sealed blind test set. It was not used to select the final configuration in this evaluation, but the split did not isolate close homologous families or exclude possible pretraining exposure of public external weights.

## 2. Our Model and Evaluation Protocol

### Our model

1. **Neural backbone.** Two BiLSTM layers, with hidden width 48 per direction, are followed by four-head local self-attention. The bidirectional recurrent pass processes chunks of 128 sites; local attention can cross chunk boundaries with a radius of 32 sites. Inputs include the amino-acid sequence, full-length and local amino-acid composition features with local radii 16 and 96, and relative/end-point positional features. Probabilities are normalized over synonymous codons and trained with per-site cross-entropy. Seeds `2026` and `2027` are each trained for 8 epochs. Each backbone has 222,365 parameters, and the two models are combined as an equal-weight **probability** ensemble using the lowest-`dev`-NLL checkpoints from epochs 6 and 8, respectively.
2. **Probability calibration and fragment statistics.** In `fit`, we count natural synonymous codons at the center positions of protein fragments; each gene contributes at most one count for a given fragment and codon. We first match contiguous 13-site patterns and then contiguous 9-site patterns. If neither matches, we try omitting one symmetric pair of flanking sites within a 13-site window and retain the center-containing 11-site pattern. Distributions are averaged over matched patterns. The ensemble probabilities are temperature-scaled and linearly mixed with the empirical fragment distribution; when no fragment matches, only the temperature-scaled ensemble probability is used. On 871 `dev` calibration genes, the frozen temperature is **1.05**, and the mixture weights for contiguous 13-site matches and the other matched patterns are **0.50** and **0.25**, respectively.
3. **Hard decisions.** Using `fit` synonymous frequencies as the target, we estimate an additive bias for each synonymous codon on the calibration genes. On the other 866 `dev` genes, we select the bias strength with the lowest JSD subject to a micro-accuracy loss of no more than **0.30 percentage points**; the final strength is **0.30**. The hard label is the maximum-scoring codon after adding the bias. The bias does not change the probability vector and does not use natural frequencies from `held_out`.

Inference for our model requires only the amino-acid sequence and frozen training-side statistics. It does not use a test GeneID, genomic coordinates, or a natural codon prefix. See the [sequence model](../cds_audit/sequence_model.py), [training module](../cds_audit/__main__.py), [training configuration](../configs/v3-protein-context.yaml), and [frozen evaluator](../cds_audit/v3_eval.py).

### External comparators and common constraints

| Comparator | Weights and host conditions | Hard output and probability used in the main evaluation |
|---|---|---|
| CodonTransformer [2] | Released weights `adibvafa/CodonTransformer`; `Homo sapiens` condition; no fine-tuning on this development pool | All codons to be predicted are masked simultaneously; per-site distributions are produced directly and decoded by taking the maximum |
| ReverTra [3] | Official 75-site weights `mask-rexpr-75w-1ft` used for initialization, with an added `<H_sapiens>` condition; trained on `fit`, selected for 8 epochs on `dev`, and then retrained for 8 epochs on `fit+dev` | Non-overlapping 75-site windows, independently greedy-decoded; per-site probabilities are recomputed along the stored self-generated prefix |
| GEMORNA [4] | Released CDS weights `gemorna_cds.pt`; no explicit host token; no fine-tuning on this development pool | Non-overlapping chunks of at most 185 sites, 17,583 chunks in total; synonymous-constrained independent greedy decoding, scored along the model's own prefix; **not the official native sampling strategy** |

The evaluator aligns sample order, GeneID, reference-CDS hash, length, and site offsets. All four systems score only the synonymous candidates for the input amino acid, and all hard outputs have **100% translation consistency**. This verifies only that the predicted codons encode the same amino-acid sequence; it does not show that the natural CDS was recovered. We replayed 96 ReverTra windows with natural prefixes to verify the cached probability convention; after replacing those prefixes with the model's own prefixes, the per-site argmax outputs exactly match the saved independent-decoding results. For GEMORNA, cached single-step logits were checked against uncached causal forward passes on three different sequence lengths.

## 3. Strict Definitions of the Three Primary Metrics

Let $N$ be the number of valid sites. At site $i$, let the input amino acid be $a_i$, the natural codon be $y_i$, the independently decoded hard output be $d_i$, and the synonymous candidate set be $S(a_i)$. The model probability $p_i$ is normalized within $S(a_i)$. Sites have equal weight, including Met and Trp sites with only one synonymous candidate.

### Reverse-translation accuracy: hard-output micro-accuracy ↑

$$
\mathrm{Acc} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[d_i=y_i].
$$

We report the result as a percentage. A different synonymous codon does not count as a hit even when it translates correctly. If the hard output includes a bias, $d_i$ need not equal $\arg\max_c p_i(c)$. Without additional stratification, this overall score cannot be interpreted as the recovery rate for multi-synonymous sites or complete CDSs.

### Distribution fidelity: amino-acid-site-weighted JSD ↓

Let $N_a$ be the number of sites with amino acid $a$. Let $P_a(c)$ and $Q_a(c)$ be the empirical frequencies of natural and **hard-output** codons $c$ at those sites, with both distributions normalized by $N_a$. Let $M_a=(P_a+Q_a)/2$. Then

$$
\mathrm{JSD}_{\mathrm{weighted}} =
\sum_{a:N_a>0}\frac{N_a}{N}\cdot
\frac{D_{\mathrm{KL},2}(P_a\|M_a)+D_{\mathrm{KL},2}(Q_a\|M_a)}{2},
\qquad D_{\mathrm{KL},2}(P\|M)=\sum_{c:P(c)>0}P(c)\log_2\frac{P(c)}{M(c)}.
$$

The unit is bit, the range is $[0,1]$, and lower values indicate greater similarity. This compares aggregate first-order synonymous-codon usage frequencies. It is not a per-site matching score and does not test codon pairs or within-gene positional structure.

### Probabilistic predictive score: per-site deployment NLL ↓ (`PPL = exp(NLL)`)

$$
\mathrm{NLL}_{\mathrm{deploy}}=-\frac{1}{N}\sum_{i=1}^{N}\ln p_i(y_i).
$$

The unit is nat/site. Lower values mean that the model assigns better log-score probability to the natural codon. For our model and CodonTransformer, $p_i$ is the directly produced per-site distribution. For autoregressive models, $p_i(c)$ is the conditional distribution computed under the model's **own independently greedy prefix** $d_{<i}$ within the same window. For example, when predicting site 10 in a window, the main protocol lets the decoder read only its own first nine generated codons; the natural-prefix diagnostic replaces them with the first nine reference CDS codons. Both protocols score the reference codon at site 10 rather than revealing the answer while predicting that site.

Deployment NLL does not marginalize over other possible prefixes and is not the joint NLL of the natural CDS under an autoregressive model. The main protocol uniformly prohibits natural prefixes and compares the four configurations under independent inference; it does not make their probability factorizations identical.

**Auxiliary diagnostics, not additional primary rankings:** PPL (perplexity) is $\exp(\mathrm{NLL})$ and therefore has the same ranking as NLL. The multiclass Brier score is the mean, over sites, of $\sum_{c\in S(a_i)}(p_i(c)-\mathbf{1}[c=y_i])^2$; lower is better. ECE-10 (expected calibration error) places the maximum probability into 10 equal-width bins over $[0,1]$ and computes the bin-size-weighted absolute difference between mean confidence and the hit rate of the maximum-probability codon in each bin; lower is better. ECE-10 uses the probability argmax, not the hard-decision bias, and cannot replace calibration analyses stratified by amino acid or gene.

**Relationship to the PNAS/ReverTra study.** Sidi et al. evaluated prediction with natural-codon accuracy and masking-mode PPL, analyzed accuracy and PPL by gene expression and other features, and used those analyses to discuss the relationship between learnable codon patterns and evolution [3]. Under the natural-log convention, this report's NLL and PPL obey $\mathrm{PPL}=e^{\mathrm{NLL}}$; they are two representations of the same probabilistic score. This does not mean that the inference protocol, sample aggregation, or numerical values are directly comparable with the paper. The autoregressive deployment NLL in this report is computed along the model's own greedy prefix, whereas the PNAS paper reports masking-mode PPL. Here NLL/PPL is a reproducible score for probabilistic predictive ability; its relationship to expression, conservation, and other biological features is a future validation analysis, not an evolutionary metric created by NLL alone. The current human benchmark has no stratification by expression level, cross-species conservation, or orthology, and fragment matching is not an evolutionary stratum. Therefore, the current results support natural-CDS recovery, synonymous-frequency fidelity, and probabilistic scoring performance, but do not yet validate an evolutionary association or a codon-selection mechanism.

## 4. Historical Holdout Results

### Main protocol: no natural prefix

| Model | Reverse-translation micro-accuracy ↑ | Weighted JSD ↓ (bit) | Deployment NLL ↓ (nat/site) |
|---|---:|---:|---:|
| **BiLSTM + four-head self-attention (ours)** | **55.2426%** | **0.021079** | **0.983655** |
| CodonTransformer | 48.5877% | 0.100754 | 1.306167 |
| ReverTra (human-adapted) | 48.4172% | 0.062431 | 1.252619 |
| GEMORNA (synonymous-constrained independent greedy) | 43.4885% | 0.079904 | 1.398818 |

All values are evaluation results from this project on the fixed panel, not original paper scores. ReverTra and GEMORNA deployment NLL are computed along their own greedy paths. The unrounded primary results are available in the [machine-readable results table](human-cds-reverse-translation-benchmark.csv), where accuracy is represented as a 0–1 proportion.

### Pairwise differences and uncertainty

All differences are **ours − comparator**. Values in brackets are **95% percentile intervals from 2,000 gene-paired bootstrap resamples** with seed `20261227`. Each resample draws the same set of genes with replacement for both models, retains all CDSs for each sampled gene, aggregates site counts, hits, and log loss, and then recomputes the metrics; JSD is recalculated from the aggregated frequencies. Differences are calculated from unrounded scores.

| Comparator | Accuracy difference (percentage points) ↑ | Weighted JSD difference (bit) ↓ | Deployment NLL difference (nat/site) ↓ |
|---|---:|---:|---:|
| CodonTransformer | +6.6550 [+5.9241, +7.4871] | −0.079674 [−0.085877, −0.073815] | −0.322512 [−0.346836, −0.297435] |
| ReverTra (human-adapted) | +6.8254 [+6.1993, +7.5796] | −0.041352 [−0.044743, −0.037854] | −0.268964 [−0.287079, −0.250433] |
| GEMORNA (synonymous-constrained independent greedy) | +11.7541 [+11.0712, +12.5547] | −0.058824 [−0.062569, −0.055013] | −0.415163 [−0.433043, −0.397068] |

None of the nine intervals crosses zero. They are pairwise intervals for fixed weights, the historical panel, and the specified decoding strategies; no multiple-comparison correction was applied, and they do not quantify uncertainty from training seeds, homologous-family overlap, or new datasets.

### Where each comparator is strongest

- **CodonTransformer: the closest per-site probabilistic comparator.** Like our model, it does not read previously generated codons and has the highest independent-decoding accuracy among the three comparators. The gap supports an advantage for our configuration on this human panel; it does not test CodonTransformer's cross-host, multispecies design.
- **ReverTra: the strongest external distribution and deployment-probability comparator.** It has the lowest JSD and deployment NLL among the three comparators. With a natural prefix, its conditional NLL is lower still, but that answers a different problem in which part of the true CDS is already known.
- **GEMORNA: the decoding condition requires the strongest qualification.** Its accuracy and deployment-NLL gaps relative to our model are the largest, but the result is specific to synonymous-constrained independent greedy decoding. It is not an evaluation of the official sampling strategy or of the mRNA functional objective in its paper.

### Probability and distribution diagnostics: not additional rankings

- Our gene-macro-average accuracy is **57.0953%**; PPL is **2.674214**, Brier is **0.545213**, and ECE-10 is **0.004947**.
- Accuracy stratified by the number of synonymous candidates for our model is **100%** for one-candidate sites and **68.83%, 57.11%, 46.79%, and 38.01%** for sites with 2, 3, 4, and 6 candidates, respectively. Overall micro-accuracy cannot be interpreted as the recovery rate for multi-candidate sites or complete CDSs.
- Our adjacent-codon-pair JSD is **0.099799 bit**. A reduction in first-order distribution error does not imply that higher-order patterns have been recovered.
- With an additional **natural preceding codon prefix** under teacher forcing, the per-site NLLs of human-adapted ReverTra and GEMORNA are **0.967765** and **1.033430 nat/site**, respectively. ReverTra is then lower than our protein-conditioned NLL of **0.983655**, but the information condition has changed, so this must not be ranked with the main protocol.

## 5. Component Ablations and Information Gain

The following table decomposes the frozen components of our model. Every row uses the same historical holdout and the same two neural weights.

| Component | Reverse-translation micro-accuracy ↑ | Weighted JSD ↓ (bit) | NLL ↓ (nat/site) |
|---|---:|---:|---:|
| Two-seed neural ensemble | 53.9861% | 0.049116 | 1.001396 |
| Add temperature scaling | 53.9861% | 0.049116 | 1.001354 |
| Add `fit` fragment statistics, still decode by probability argmax | 55.4148% | 0.037804 | 0.983655 |
| Add hard-decision bias (full model) | **55.2426%** | **0.021079** | **0.983655** |

Without fragment statistics, temperature scaling, or hard-decision bias, the two-seed neural ensemble still outperforms all three comparators in the main protocol. The arrows in the next table describe **the same two-seed neural ensemble → full model** transition; they are internal changes within our model, not a stratified comparison against external models. Fragment statistics matched **319,137 sites (11.35%)**.

| Training-fragment evidence | Sites | Micro-accuracy ↑ | Weighted JSD ↓ (bit) | NLL ↓ (nat/site) |
|---|---:|---:|---:|---:|
| Contiguous 13-site match | 163,743 | 55.5596% → 75.4976% | 0.049121 → 0.000593 | 0.964478 → 0.707437 |
| Contiguous 9-site match | 79,563 | 56.3742% → 59.5025% | 0.047897 → 0.002603 | 0.970328 → 0.931353 |
| Gapped 11-site match | 75,831 | 56.7064% → 61.9311% | 0.048071 → 0.003174 | 0.956970 → 0.900358 |
| No match | 2,493,002 | 53.7238% → 53.5729% | 0.049571 → 0.027992 | 1.006164 → 1.006001 |

The main accuracy and NLL gains are concentrated at matched sites. For unmatched sites, JSD decreases, but accuracy falls slightly and NLL is nearly unchanged; a closer aggregate frequency does not necessarily mean that more individual sites were recovered correctly. Considering only the final step, the hard-decision bias trades **0.1721 percentage points** of accuracy on the full holdout for a lower first-order JSD, without changing probabilities or NLL.

As a sensitivity analysis, after excluding the 11 holdout genes with an exactly identical protein in `fit`, our model scores **55.2244% / 0.021104 bit / 0.983888 nat/site**. This does not remove close homologs or shared short fragments. Adding `fit` fragment statistics to the temperature-calibrated neural probabilities reduces NLL by approximately **0.017698 nat/site** (about **0.02553 bit/site** in average log-loss difference). This is predictive information gain on a fixed model and dataset; it is not an upper bound on biological mutual information or irrecoverable information, and it is not a direct estimate of a causal codon-selection mechanism.

## 6. Conclusions, Limitations, and Next Steps

**Conclusion.** Under the fixed RefSeq historical panel, synonymous-codon constraints, and no-natural-prefix protocol, our model outperforms the three evaluated comparator configurations in three dimensions: per-site recovery of natural codons, first-order distribution fidelity, and deployment probabilistic scoring. Distribution calibration and probabilistic modeling contribute through different mechanisms and should be reported separately.

**Limitations.** The historical holdout is not a newly sealed blind test, and the gene-level split does not isolate homologous families. Pretraining overlap for the external models has not been fully audited. Their pretraining, host adaptation, and length chunking differ, so this benchmark compares the evaluated configurations rather than pure architectures under equal training budgets. GEMORNA's result depends on the independent greedy strategy used in this evaluation and is not an assessment of its released sampling strategy. This report does not validate expression-level, evolutionary-conservation, or homology-stratified performance, and it contains no biological-function, antigen-presentation, or immunogenicity experiment. Therefore, the reported predictive performance cannot be claimed to reflect evolutionary selection or to improve any of those phenotypes.

**Next steps.** First seal a new blind test set grouped by homologous family, audit shared protein fragments and external pretraining exposure, and then freeze the three metrics, windows, and decoding protocol. Separately collect traceable human gene-expression, cross-species conservation/orthology, and functional annotations. Record tissue and condition for expression data, annotation versions, and missing-value handling; pre-specify strata; compare accuracy and NLL/PPL across strata; and report gene-level effect sizes and intervals. Frozen predictions on the current historical holdout can be reused for exploratory analysis without retraining, but not for confirmatory claims. Formal validation requires retraining, freezing, and evaluation under the new family-level split. If natural-sequence joint likelihood or per-site marginal probability is to be compared, the scoring condition and normalization must be preregistered separately and must not be mixed with deployment NLL here.

## 7. Code, Results, and Reproducibility Materials

This repository contains the model implementation, training entry point, scoring implementation, training configuration, core dependencies, and machine-readable results table corresponding to this report. See the repository [README](../README.md) for code entry points and runtime prerequisites.

To avoid presenting a historical report as a one-click reproducible blind benchmark, this repository **does not include** the original RefSeq CDS file, the locked gene split list, model weights, the frozen evaluation recipe, or cached predictions/weights for external models. Exact reruns require those input files and the corresponding external-model environments. The numbers in this report are results from a completed experiment, not values obtained by rerunning only the current repository.

## References and Data Sources

1. NCBI RefSeq. *Homo sapiens* GRCh38.p14, annotation release `GCF_000001405.40-RS_2023_03`. [Fixed annotation archive](https://ftp.ncbi.nlm.nih.gov/genomes/all/annotation_releases/9606/GCF_000001405.40-RS_2023_03/).
2. Fallahpour, A. et al. [CodonTransformer: a multispecies codon optimizer using context-aware neural networks](https://doi.org/10.1038/s41467-025-58588-7). *Nature Communications* 16, 3205 (2025). [Author code](https://github.com/Adibvafa/CodonTransformer) · [Released weights](https://huggingface.co/adibvafa/CodonTransformer).
3. Sidi, T., Bahiri-Elitzur, S., Tuller, T. & Kolodny, R. [Predicting gene sequences with AI to study codon usage patterns](https://doi.org/10.1073/pnas.2410003121). *Proceedings of the National Academy of Sciences* 122(1), e2410003121 (2025 volume; published online December 31, 2024). [Author code](https://github.com/siditom-cs/ReverTra).
4. Zhang, H. et al. [Deep generative models design mRNA sequences with enhanced translational capacity and stability](https://doi.org/10.1126/science.adr8470). *Science* 390(6773), eadr8470 (2025). [Author code](https://github.com/RainaBio/GEMORNA).
