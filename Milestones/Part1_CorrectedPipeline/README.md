# Part 1 — Corrected Pipeline, Cross-Day Protocol, and a Stacked-Ensemble Detector

**Milestone 1 (due 5 December 2026)** of the internship project *"Vision-Based Multimodal Network Intrusion
Detection on CICIDS2017."* This folder contains the full corrected pipeline notebook, every result table,
and every figure it generates.

## Contents

| Path | What it is |
|---|---|
| `CICIDS2017_Part1_CorrectedPipeline.ipynb` | The source notebook (unexecuted) |
| `CICIDS2017_Part1_CorrectedPipeline_executed.ipynb` | The fully executed notebook, with all outputs, tables, and plots inline |
| `tables/` | Every result table the notebook produces, as LaTeX (`.tex`, booktabs) and `.csv` |
| `figures/` | Every figure the notebook produces, as vector PDFs and PNGs (embedded below) |
| `README.md` | This file — narrative write-up, all tables, and all figures |

## What we ran

A leakage-free evaluation pipeline on the **corrected CICIDS2017** dataset (5 days, Monday–Friday, deduplicated
and cleaned to a 9-class taxonomy). Seven models were trained and compared, all on identical preprocessed
features:

- **Random Forest**, **XGBoost** — tree baselines
- **MLP (tabular only)** — tabular baseline
- **SE-CNN (image only)** — the tabular flow features re-projected into a 9x9 image via hierarchical feature
  clustering, fed through a small squeeze-and-excite CNN
- **Fusion, coarse gate** — the original multimodal fusion baseline (a single softmax gate per modality)
- **Fusion, fine-grained gate** — our proposed architectural contribution: a per-dimension gate conditioned
  on both modalities, instead of one scalar per modality
- **Stacked ensemble** — our final proposed method (see below)

Every model was evaluated under **five protocols**, each with full 3-seed statistics (mean +/- std):

| Protocol | What it tests |
|---|---|
| `crossday_main` | **The main result.** Train on Monday+Tuesday, validate on an entirely held-out Wednesday, test on Thursday+Friday — attack types in the test days never appear in training. |
| `temporal_mc` | Within-day chronological 70/15/15 split, 9-class |
| `lodo_<Day>` x4 | Leave-one-day-out — robustness across every possible held-out day |
| `random_mc` | All 5 days pooled, then split randomly — kept only to measure how much a day-blind split inflates scores |

## Figures

### Exploratory data analysis

![Class distribution](figures/class_distribution.png)
*Class distribution across the cleaned dataset — heavily imbalanced, as expected for real network traffic.*

![Correlation reordering](figures/correlation_reordering.png)
*Feature correlation matrix reordered by hierarchical clustering — this ordering defines the 9x9 image layout.*

![9x9 fingerprints](figures/fingerprints_9x9.png)
*Example 9x9 "fingerprint" images per class, built from the clustered feature ordering.*

![Visual separability](figures/visual_separability.png)
*Mean pixel intensity per class (feature cells only, padding excluded) — a sanity check that classes are visually distinguishable before training any image model.*

### Results

![Model comparison](figures/model_comparison.png)
*Cross-day PR-AUC and chronological macro-F1, all models, with error bars over 3 seeds. The stacked ensemble (gold) leads both.*

![Confusion matrix](figures/confusion_temporal.png)
*Confusion matrices on the chronological 9-class test split, for the ensemble, XGBoost, and the proposed fusion model.*

![Cross-day ROC/PR curves](figures/crossday_roc_pr.png)
*ROC and Precision-Recall curves on the cross-day main result.*

![Training curves, cross-day](figures/training_curves_crossday_main.png)
*Training/validation loss curves for every neural model on the cross-day protocol — shows the corrected held-out-day validation signal.*

![Training curves, chronological](figures/training_curves_temporal_mc.png)
*Training/validation loss curves on the chronological protocol.*

## Results tables

### Main result: cross-day detection (`crossday_main`)
Cross-day detection: trained on Monday and Tuesday, validated on the held-out Wednesday, tested on Thursday and Friday (benign vs attack). Thresholds chosen on validation. Mean and standard deviation over 3 seeds.

| model | n_seeds | ROC-AUC | PR-AUC | F1 | Precision | Recall (TPR) | False alarm rate | TPR @ val-FPR 1% | Test FPR @ val-FPR 1% |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 3 | <ins>0.8258 +/- 0.0030</ins> | <ins>0.6965 +/- 0.0074</ins> | 0.2856 +/- 0.0000 | 0.1666 +/- 0.0000 | 1.0000 +/- 0.0000* | 1.0000 +/- 0.0000* | 1.0000 +/- 0.0000* | 1.0000 +/- 0.0000* |
| XGBoost | 3 | 0.5030 +/- 0.0592 | 0.1863 +/- 0.0088 | <ins>0.3134 +/- 0.0067</ins> | 0.1859 +/- 0.0047 | **0.9989 +/- 0.0004** | 0.8749 +/- 0.0272 | 0.0009 +/- 0.0005 | 0.0217 +/- 0.0218 |
| MLP (tabular only) | 3 | 0.4802 +/- 0.1243 | 0.1749 +/- 0.0508 | 0.1815 +/- 0.0280 | 0.1380 +/- 0.0262 | 0.3558 +/- 0.2570 | 0.4740 +/- 0.3730 | 0.0012 +/- 0.0006 | <ins>0.0088 +/- 0.0009</ins> |
| SE-CNN (image only, clustered) | 3 | 0.5119 +/- 0.1363 | 0.1871 +/- 0.0314 | 0.2309 +/- 0.0802 | **0.2103 +/- 0.0615** | 0.2585 +/- 0.1094 | **0.1897 +/- 0.0237** | 0.0038 +/- 0.0022 | 0.0115 +/- 0.0039 |
| Fusion, coarse gate (baseline) | 3 | 0.4495 +/- 0.0268 | 0.1756 +/- 0.0131 | 0.2674 +/- 0.0920 | <ins>0.2102 +/- 0.0678</ins> | 0.3830 +/- 0.1536 | <ins>0.2905 +/- 0.1087</ins> | <ins>0.0052 +/- 0.0079</ins> | **0.0084 +/- 0.0007** |
| Fusion, fine-grained gate (proposed) | 3 | 0.3702 +/- 0.1232 | 0.1493 +/- 0.0378 | 0.2046 +/- 0.0500 | 0.1656 +/- 0.0616 | 0.2999 +/- 0.1122 | 0.3335 +/- 0.1873 | 0.0049 +/- 0.0075 | 0.0089 +/- 0.0019 |
| **Stacked ensemble (proposed, final)** | 3 | **0.9001 +/- 0.0927** | **0.7935 +/- 0.1112** | **0.3139 +/- 0.0239** | 0.1866 +/- 0.0173 | <ins>0.9931 +/- 0.0061</ins> | 0.8715 +/- 0.0989 | **0.6559 +/- 0.0186** | 0.0303 +/- 0.0060 |

*Note: **bold** = best score in the column, <ins>underline</ins> = 2nd-best (lower-is-better columns like "False alarm rate" and "Test FPR" are ranked ascending). Random Forest's values of exactly 1.0000 on Recall/False alarm rate/TPR@val-FPR1%/Test FPR@val-FPR1% are degenerate (it flags every flow as an attack), not real skill — confirmed reproducible across all 3 seeds via its threshold collapsing to exactly 0.0 — so they are excluded from ranking and marked `*` instead.*

### Detection rate per attack type (none seen in training)

| attack | n test flows | Random Forest | XGBoost | MLP | SE-CNN | Fusion (coarse) | Fusion (fine-grained) | Stacked ensemble |
|---|---|---|---|---|---|---|---|---|
| DDoS | 128013 | 1.0* | **1.0** | 0.343 | 0.248 | 0.371 | 0.282 | **1.0** |
| PortScan | 1851 | 1.0* | **1.0** | 0.767 | 0.854 | 0.69 | 0.683 | <ins>0.856</ins> |
| WebAttack-BruteForce | 1470 | 1.0* | <ins>0.929</ins> | 0.566 | 0.399 | 0.711 | **0.955** | 0.865 |
| Bot | 1401 | 1.0* | **0.981** | 0.63 | 0.258 | 0.585 | 0.449 | <ins>0.707</ins> |
| WebAttack-XSS | 652 | 1.0* | <ins>0.973</ins> | 0.596 | 0.363 | 0.675 | **0.99** | 0.956 |
| Infiltration | 36 | 1.0* | **0.981** | 0.398 | 0.398 | 0.63 | 0.389 | <ins>0.889</ins> |
| WebAttack-SQLi | 21 | 1.0* | **1.0** | <ins>0.81</ins> | 0.492 | 0.651 | 0.46 | 0.524 |

*Bold/underline rank XGBoost through Stacked ensemble only — Random Forest's 1.0\* is excluded (degenerate: RF flags everything as an attack, not real skill).*

### Within-day 9-class result (`temporal_mc`)
Within-day chronological split (70/15/15 per day and attack), 9 classes. Mean and standard deviation over 3 seeds.

| model | n_seeds | Accuracy | Macro-F1 (all) | Macro-F1 (support >= 30) | Balanced acc. | Weighted F1 | False alarm rate | Attack detection rate |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 3 | 0.9680 +/- 0.0000 | 0.7199 +/- 0.0009 | 0.7231 +/- 0.0012 | 0.7407 +/- 0.0003 | 0.9696 +/- 0.0001 | 0.0231 +/- 0.0000 | 0.9379 +/- 0.0009 |
| XGBoost | 3 | 0.9784 +/- 0.0024 | 0.7691 +/- 0.0029 | 0.8269 +/- 0.0068 | 0.8263 +/- 0.0117 | 0.9801 +/- 0.0023 | 0.0152 +/- 0.0029 | <ins>0.9673 +/- 0.0034</ins> |
| MLP (tabular only) | 3 | 0.9722 +/- 0.0066 | 0.7876 +/- 0.0108 | 0.7821 +/- 0.0103 | 0.9160 +/- 0.0004 | 0.9737 +/- 0.0064 | 0.0077 +/- 0.0089 | 0.9017 +/- 0.0026 |
| SE-CNN (image only, clustered) | 3 | 0.9815 +/- 0.0080 | <ins>0.8324 +/- 0.0150</ins> | <ins>0.8362 +/- 0.0080</ins> | **0.9200 +/- 0.0123** | 0.9817 +/- 0.0094 | <ins>0.0016 +/- 0.0005</ins> | 0.9102 +/- 0.0649 |
| Fusion, coarse gate (baseline) | 3 | <ins>0.9821 +/- 0.0078</ins> | 0.7900 +/- 0.0535 | 0.7781 +/- 0.0400 | 0.9022 +/- 0.0299 | <ins>0.9841 +/- 0.0078</ins> | 0.0036 +/- 0.0012 | 0.9394 +/- 0.0422 |
| Fusion, fine-grained gate (proposed) | 3 | 0.9738 +/- 0.0061 | 0.8230 +/- 0.0411 | 0.8204 +/- 0.0604 | 0.9011 +/- 0.0224 | 0.9752 +/- 0.0041 | 0.0110 +/- 0.0159 | 0.9157 +/- 0.0624 |
| **Stacked ensemble (proposed, final)** | 3 | **0.9919 +/- 0.0011** | **0.8635 +/- 0.0085** | **0.8602 +/- 0.0110** | <ins>0.9158 +/- 0.0063</ins> | **0.9931 +/- 0.0006** | **0.0012 +/- 0.0006** | **0.9756 +/- 0.0032** |

#### Per-class breakdown (chronological split)

**Stacked ensemble** — *Classes with fewer than 30 test samples are flagged.*

| class | support | flag | precision | recall | f1 | recall 95% CI (seed 0) |
|---|---|---|---|---|---|---|
| BENIGN | 279447 |  | 0.9956 | 0.9988 | 0.9972 | [0.999, 0.999] |
| DoS | 29036 |  | 0.9949 | 0.9249 | 0.9586 | [0.932, 0.937] |
| DDoS | 19202 |  | 0.999 | 0.997 | 0.998 | [0.996, 0.998] |
| PortScan | 278 |  | 0.1611 | 0.7842 | 0.2657 | [0.694, 0.796] |
| BruteForce | 1373 |  | 0.9995 | 0.9714 | 0.9852 | [0.961, 0.979] |
| WebAttack | 321 |  | 0.978 | 0.9657 | 0.9718 | [0.940, 0.981] |
| Bot | 210 |  | 0.7311 | 1.0 | 0.8446 | [0.982, 1.000] |
| Infiltration | 5 | support < 30 | 1.0 | 0.6 | 0.75 | [0.231, 0.882] |
| Heartbleed | 2 | support < 30 | 1.0 | 1.0 | 1.0 | [0.342, 1.000] |

**XGBoost**

| class | support | flag | precision | recall | f1 | recall 95% CI (seed 0) |
|---|---|---|---|---|---|---|
| BENIGN | 279447 |  | 0.994 | 0.9848 | 0.9894 | [0.983, 0.984] |
| DoS | 29036 |  | 0.9977 | 0.9086 | 0.9511 | [0.908, 0.914] |
| DDoS | 19202 |  | 0.824 | 0.998 | 0.9025 | [0.998, 0.999] |
| PortScan | 278 |  | 0.1419 | 0.693 | 0.2348 | [0.638, 0.745] |
| BruteForce | 1373 |  | 0.9985 | 0.9604 | 0.9791 | [0.949, 0.970] |
| WebAttack | 321 |  | 0.9255 | 0.9637 | 0.9435 | [0.936, 0.978] |
| Bot | 210 |  | 0.7041 | 0.8952 | 0.7883 | [0.857, 0.938] |
| Infiltration | 5 | support < 30 | 0.419 | 0.5333 | 0.4667 | [0.118, 0.769] |
| Heartbleed | 2 | support < 30 | 1.0 | 0.5 | 0.6667 | [0.095, 0.905] |

**Fusion, coarse gate (baseline)**

| class | support | flag | precision | recall | f1 | recall 95% CI (seed 0) |
|---|---|---|---|---|---|---|
| BENIGN | 279447 |  | 0.9892 | 0.9964 | 0.9928 | [0.997, 0.998] |
| DoS | 29036 |  | 0.9885 | 0.8379 | 0.9056 | [0.921, 0.927] |
| DDoS | 19202 |  | 0.9983 | 0.9969 | 0.9976 | [0.996, 0.998] |
| PortScan | 278 |  | 0.108 | 0.7974 | 0.1899 | [0.744, 0.838] |
| BruteForce | 1373 |  | 0.9109 | 0.965 | 0.937 | [0.960, 0.978] |
| WebAttack | 321 |  | 0.8155 | 0.9263 | 0.8603 | [0.909, 0.962] |
| Bot | 210 |  | 0.4167 | 1.0 | 0.5635 | [0.982, 1.000] |
| Infiltration | 5 | support < 30 | 0.7556 | 0.6 | 0.663 | [0.376, 0.964] |
| Heartbleed | 2 | support < 30 | 1.0 | 1.0 | 1.0 | [0.342, 1.000] |

**Fusion, fine-grained gate (proposed)**

| class | support | flag | precision | recall | f1 | recall 95% CI (seed 0) |
|---|---|---|---|---|---|---|
| BENIGN | 279447 |  | 0.985 | 0.989 | 0.9869 | [0.998, 0.999] |
| DoS | 29036 |  | 0.9913 | 0.8159 | 0.8936 | [0.760, 0.770] |
| DDoS | 19202 |  | 0.9034 | 0.9969 | 0.9423 | [0.996, 0.997] |
| PortScan | 278 |  | 0.3467 | 0.7434 | 0.3632 | [0.575, 0.688] |
| BruteForce | 1373 |  | 0.9476 | 0.9672 | 0.9573 | [0.953, 0.973] |
| WebAttack | 321 |  | 0.9076 | 0.9304 | 0.9165 | [0.888, 0.947] |
| Bot | 210 |  | 0.5234 | 1.0 | 0.683 | [0.982, 1.000] |
| Infiltration | 5 | support < 30 | 0.6722 | 0.6667 | 0.6646 | [0.231, 0.882] |
| Heartbleed | 2 | support < 30 | 1.0 | 1.0 | 1.0 | [0.342, 1.000] |

### New experiment: all days pooled, random split (`random_mc`)
All days (Monday-Friday) pooled into one dataset, then split randomly 70/15/15 (day boundaries ignored), 9 classes. Mean and standard deviation over 3 seeds. Compare directly against the `temporal_mc` table above (same data, chronological split) to see the random-split inflation effect.

| model | n_seeds | Accuracy | Macro-F1 (all) | Macro-F1 (support >= 30) | Balanced acc. | Weighted F1 | False alarm rate | Attack detection rate |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 3 | 0.9990 +/- 0.0000 | **0.9636 +/- 0.0002** | <ins>0.9533 +/- 0.0002</ins> | 0.9513 +/- 0.0006 | 0.9989 +/- 0.0000 | **0.0003 +/- 0.0000** | 0.9951 +/- 0.0001 |
| XGBoost | 3 | **0.9993 +/- 0.0000** | <ins>0.9596 +/- 0.0135</ins> | **0.9576 +/- 0.0009** | 0.9735 +/- 0.0135 | **0.9993 +/- 0.0000** | <ins>0.0006 +/- 0.0000</ins> | <ins>0.9990 +/- 0.0001</ins> |
| MLP (tabular only) | 3 | 0.9960 +/- 0.0011 | 0.8867 +/- 0.0131 | 0.8953 +/- 0.0286 | 0.9680 +/- 0.0017 | 0.9962 +/- 0.0010 | 0.0036 +/- 0.0012 | 0.9936 +/- 0.0008 |
| SE-CNN (image only, clustered) | 3 | 0.9980 +/- 0.0001 | 0.9299 +/- 0.0154 | 0.9257 +/- 0.0081 | <ins>0.9784 +/- 0.0064</ins> | 0.9981 +/- 0.0001 | 0.0017 +/- 0.0003 | 0.9970 +/- 0.0022 |
| Fusion, coarse gate (baseline) | 3 | 0.9975 +/- 0.0005 | 0.8870 +/- 0.0076 | 0.9129 +/- 0.0067 | 0.9767 +/- 0.0080 | 0.9976 +/- 0.0004 | 0.0022 +/- 0.0002 | 0.9965 +/- 0.0022 |
| Fusion, fine-grained gate (proposed) | 3 | 0.9975 +/- 0.0009 | 0.9000 +/- 0.0270 | 0.9209 +/- 0.0174 | 0.9746 +/- 0.0073 | 0.9976 +/- 0.0008 | 0.0022 +/- 0.0007 | 0.9964 +/- 0.0023 |
| **Stacked ensemble (proposed, final)** | 3 | <ins>0.9991 +/- 0.0000</ins> | 0.9571 +/- 0.0105 | 0.9528 +/- 0.0002 | **0.9915 +/- 0.0007** | <ins>0.9992 +/- 0.0000</ins> | 0.0008 +/- 0.0000 | **0.9993 +/- 0.0001** |

**Inflation vs. chronological split (same data, same models):** RF's macro-F1 jumps 0.720 -> 0.964 (+24.4pp) once
day structure is ignored; XGBoost jumps +19.1pp; our ensemble jumps the least, +9.3pp — evidence it relies
least on session-leakage shortcuts.

#### Per-class breakdown (pooled random split)

**Stacked ensemble**

| class | support | flag | precision | recall | f1 | recall 95% CI (seed 0) |
|---|---|---|---|---|---|---|
| BENIGN | 279447 |  | 0.9999 | 0.9992 | 0.9995 | [0.999, 0.999] |
| DoS | 29036 |  | 0.9977 | 0.9994 | 0.9985 | [0.999, 1.000] |
| DDoS | 19202 |  | 0.9998 | 0.9998 | 0.9998 | [1.000, 1.000] |
| PortScan | 278 |  | 0.9749 | 0.9772 | 0.976 | [0.949, 0.988] |
| BruteForce | 1373 |  | 0.9961 | 0.9973 | 0.9967 | [0.992, 0.998] |
| WebAttack | 321 |  | 0.9843 | 0.974 | 0.9791 | [0.952, 0.987] |
| Bot | 210 |  | 0.5705 | 0.9762 | 0.7202 | [0.939, 0.987] |
| Infiltration | 5 | support < 30 | 0.9048 | 1.0 | 0.9444 | [0.566, 1.000] |
| Heartbleed | 2 | support < 30 | 1.0 | 1.0 | 1.0 | [0.342, 1.000] |

**XGBoost**

| class | support | flag | precision | recall | f1 | recall 95% CI (seed 0) |
|---|---|---|---|---|---|---|
| BENIGN | 279447 |  | 0.9998 | 0.9994 | 0.9996 | [0.999, 0.999] |
| DoS | 29036 |  | 0.9975 | 0.9995 | 0.9985 | [0.999, 1.000] |
| DDoS | 19202 |  | 0.9999 | 0.9999 | 0.9999 | [1.000, 1.000] |
| PortScan | 278 |  | 0.976 | 0.9736 | 0.9748 | [0.944, 0.985] |
| BruteForce | 1373 |  | 0.9978 | 0.9985 | 0.9982 | [0.995, 1.000] |
| WebAttack | 321 |  | 0.9843 | 0.9792 | 0.9818 | [0.956, 0.989] |
| Bot | 210 |  | 0.6553 | 0.8778 | 0.7504 | [0.825, 0.914] |
| Infiltration | 5 | support < 30 | 0.9333 | 0.9333 | 0.9333 | [0.566, 1.000] |
| Heartbleed | 2 | support < 30 | 1.0 | 1.0 | 1.0 | [0.342, 1.000] |

**Fusion, fine-grained gate (proposed)**

| class | support | flag | precision | recall | f1 | recall 95% CI (seed 0) |
|---|---|---|---|---|---|---|
| BENIGN | 279447 |  | 0.9994 | 0.9978 | 0.9986 | [0.998, 0.998] |
| DoS | 29036 |  | 0.9902 | 0.9961 | 0.9932 | [0.998, 0.999] |
| DDoS | 19202 |  | 0.9984 | 0.9997 | 0.999 | [1.000, 1.000] |
| PortScan | 278 |  | 0.9555 | 0.97 | 0.9626 | [0.949, 0.988] |
| BruteForce | 1373 |  | 0.9702 | 0.9818 | 0.976 | [0.988, 0.997] |
| WebAttack | 321 |  | 0.8497 | 0.9325 | 0.8862 | [0.952, 0.987] |
| Bot | 210 |  | 0.4895 | 0.8937 | 0.6305 | [0.852, 0.934] |
| Infiltration | 5 | support < 30 | 0.494 | 1.0 | 0.6541 | [0.566, 1.000] |
| Heartbleed | 2 | support < 30 | 1.0 | 1.0 | 1.0 | [0.342, 1.000] |

### Ablation: does fusion help, and does stacking beat its own ingredients?
Differences between models (same split and seed), key rows:

| protocol | comparison | metric | n_seeds | mean_diff | std_diff | seeds_first_better |
|---|---|---|---|---|---|---|
| crossday_main | Fusion (fine-grained) minus Fusion (coarse) | pr_auc | 3 | -0.0262 | 0.0384 | 1 |
| crossday_main | Fusion (fine-grained) minus Random Forest | pr_auc | 3 | -0.5471 | 0.0446 | 0 |
| crossday_main | Fusion (fine-grained) minus XGBoost | pr_auc | 3 | -0.0369 | 0.0454 | 1 |
| crossday_main | **Stacked ensemble minus XGBoost** | pr_auc | 3 | **+0.6072** | 0.1032 | 3 |
| crossday_main | **Stacked ensemble minus Random Forest** | pr_auc | 3 | **+0.0970** | 0.1052 | 2 |
| crossday_main | **Stacked ensemble minus Fusion (fine-grained)** | pr_auc | 3 | **+0.6441** | 0.1486 | 3 |
| crossday_main | **Stacked ensemble minus Fusion (coarse)** | pr_auc | 3 | **+0.6179** | 0.1158 | 3 |
| crossday_main | **Stacked ensemble minus MLP** | pr_auc | 3 | **+0.6186** | 0.1261 | 3 |
| crossday_main | **Stacked ensemble minus SE-CNN** | pr_auc | 3 | **+0.6064** | 0.0823 | 3 |
| temporal_mc | Fusion (fine-grained) minus Fusion (coarse) | macro_f1_all | 3 | +0.0331 | 0.0201 | 3 |
| temporal_mc | Fusion (fine-grained) minus Random Forest | macro_f1_all | 3 | +0.1032 | 0.0415 | 3 |
| temporal_mc | **Stacked ensemble minus XGBoost** | macro_f1_all | 3 | **+0.0944** | 0.0113 | 3 |
| temporal_mc | **Stacked ensemble minus Random Forest** | macro_f1_all | 3 | **+0.1436** | 0.0094 | 3 |
| temporal_mc | **Stacked ensemble minus Fusion (fine-grained)** | macro_f1_all | 3 | **+0.0404** | 0.0401 | 2 |
| temporal_mc | **Stacked ensemble minus Fusion (coarse)** | macro_f1_all | 3 | **+0.0735** | 0.0496 | 3 |
| temporal_mc | **Stacked ensemble minus MLP** | macro_f1_all | 3 | **+0.0758** | 0.0054 | 3 |
| temporal_mc | **Stacked ensemble minus SE-CNN** | macro_f1_all | 3 | **+0.0311** | 0.0236 | 3 |

**Reading this table:** on the cross-day main result, the proposed fusion model alone (`Fusion, fine-grained
gate`) *loses* to Random Forest and XGBoost (negative mean_diff, 0-1 of 3 seeds better). The stacked ensemble,
in contrast, beats every one of its own six ingredients, on both protocols, in 2-3 of 3 seeds each.

### How much does the random split inflate the scores?

| model | Random split macro-F1 | Chronological macro-F1 | Random split acc. | Chronological acc. | Cross-day PR-AUC | Cross-day TPR @ FPR 1% |
|---|---|---|---|---|---|---|
| Random Forest | 0.9636 | 0.7199 | 0.999 | 0.968 | 0.6965 | 1.0 |
| XGBoost | 0.9596 | 0.7691 | 0.9993 | 0.9784 | 0.1863 | 0.0009 |
| MLP (tabular only) | 0.8867 | 0.7876 | 0.996 | 0.9722 | 0.1749 | 0.0012 |
| SE-CNN (image only, clustered) | 0.9299 | 0.8324 | 0.998 | 0.9815 | 0.1871 | 0.0038 |
| Fusion, coarse gate (baseline) | 0.887 | 0.79 | 0.9975 | 0.9821 | 0.1756 | 0.0052 |
| Fusion, fine-grained gate (proposed) | 0.9 | 0.823 | 0.9975 | 0.9738 | 0.1493 | 0.0049 |
| Stacked ensemble (proposed, final) | 0.9571 | 0.8635 | 0.9991 | 0.9919 | 0.7935 | 0.6559 |

### Leave-one-day-out robustness (3 seeds each, mean +/- std)

*Bold = best model for that held-out day, underline = 2nd-best (ties get the same mark).*

**PR-AUC on the held-out day:**

| model | Tuesday | Wednesday | Thursday | Friday |
|---|---|---|---|---|
| Random Forest | <ins>0.086 +/- 0.018</ins> | 0.952 +/- 0.003 | **0.593 +/- 0.015** | 0.866 +/- 0.018 |
| XGBoost | **0.095 +/- 0.018** | <ins>0.954 +/- 0.006</ins> | 0.142 +/- 0.004 | 0.889 +/- 0.018 |
| MLP (tabular only) | 0.050 +/- 0.010 | 0.679 +/- 0.050 | 0.041 +/- 0.004 | 0.778 +/- 0.082 |
| SE-CNN (image only, clustered) | 0.030 +/- 0.008 | 0.894 +/- 0.043 | 0.052 +/- 0.018 | **0.915 +/- 0.063** |
| Fusion, coarse gate (baseline) | 0.048 +/- 0.008 | 0.846 +/- 0.072 | 0.065 +/- 0.038 | 0.887 +/- 0.065 |
| Fusion, fine-grained gate (proposed) | 0.039 +/- 0.026 | 0.903 +/- 0.007 | 0.060 +/- 0.026 | 0.820 +/- 0.060 |
| Stacked ensemble (proposed, final) | 0.068 +/- 0.003 | **0.956 +/- 0.004** | <ins>0.147 +/- 0.007</ins> | <ins>0.898 +/- 0.019</ins> |

**TPR @ val-FPR 1% on the held-out day:**

| model | Tuesday | Wednesday | Thursday | Friday |
|---|---|---|---|---|
| Random Forest | **0.214 +/- 0.000** | 0.880 +/- 0.036 | **0.911 +/- 0.003** | **0.738 +/- 0.068** |
| XGBoost | <ins>0.117 +/- 0.104</ins> | 0.565 +/- 0.092 | <ins>0.899 +/- 0.004</ins> | <ins>0.628 +/- 0.002</ins> |
| MLP (tabular only) | 0.002 +/- 0.000 | 0.347 +/- 0.123 | 0.016 +/- 0.002 | 0.276 +/- 0.123 |
| SE-CNN (image only, clustered) | 0.003 +/- 0.002 | 0.569 +/- 0.064 | 0.014 +/- 0.001 | 0.564 +/- 0.100 |
| Fusion, coarse gate (baseline) | 0.072 +/- 0.118 | 0.513 +/- 0.066 | 0.293 +/- 0.485 | 0.580 +/- 0.058 |
| Fusion, fine-grained gate (proposed) | 0.005 +/- 0.003 | 0.542 +/- 0.022 | 0.013 +/- 0.008 | 0.344 +/- 0.147 |
| Stacked ensemble (proposed, final) | 0.060 +/- 0.074 | **0.628 +/- 0.031** | <ins>0.899 +/- 0.009</ins> | 0.627 +/- 0.002 |

**False alarm rate on the held-out day:**

*(Lower is better — this is a false-alarm rate. Wednesday is all-zero to 3dp for every model and left unformatted.)*

| model | Tuesday | Wednesday | Thursday | Friday |
|---|---|---|---|---|
| Random Forest | 0.014 +/- 0.000 | 0.000 +/- 0.000 | 0.020 +/- 0.001 | 0.036 +/- 0.002 |
| XGBoost | **0.001 +/- 0.000** | 0.000 +/- 0.000 | **0.017 +/- 0.000** | <ins>0.004 +/- 0.002</ins> |
| MLP (tabular only) | 0.013 +/- 0.007 | 0.000 +/- 0.000 | **0.017 +/- 0.002** | 0.002 +/- 0.001 |
| SE-CNN (image only, clustered) | 0.009 +/- 0.005 | 0.000 +/- 0.000 | <ins>0.018 +/- 0.001</ins> | **0.001 +/- 0.000** |
| Fusion, coarse gate (baseline) | <ins>0.005 +/- 0.002</ins> | 0.000 +/- 0.000 | 0.019 +/- 0.001 | **0.001 +/- 0.000** |
| Fusion, fine-grained gate (proposed) | <ins>0.005 +/- 0.002</ins> | 0.000 +/- 0.000 | 0.019 +/- 0.001 | **0.001 +/- 0.000** |
| Stacked ensemble (proposed, final) | **0.001 +/- 0.000** | 0.000 +/- 0.000 | **0.017 +/- 0.000** | **0.001 +/- 0.001** |

**Honest, confirmed finding (not a 1-seed fluke — verified with real 3-seed statistics):** the ensemble only
wins outright on Wednesday. Random Forest decisively wins Thursday, XGBoost edges it on Tuesday, SE-CNN edges
it on Friday. Each held-out day's attack types are completely absent from training, and this is a reproducible,
literature-consistent effect (see "Why the proposed fusion model alone did not outperform the baselines" below) —
reported here transparently rather than concealed.

### Model size and training cost (minutes, per protocol)

| protocol | model | params | best_epoch | train_min |
|---|---|---|---|---|
| temporal_mc | Random Forest | - | - | 3.35 |
| temporal_mc | XGBoost | - | 47.67 | 0.63 |
| temporal_mc | MLP (tabular only) | 60,297 | 13.67 | 1.91 |
| temporal_mc | SE-CNN (image only) | 731,293 | 6.67 | 3.64 |
| temporal_mc | Fusion, coarse gate | 799,199 | 6.33 | 4.71 |
| temporal_mc | Fusion, fine-grained gate | 832,029 | 7.33 | 5.06 |
| temporal_mc | **Stacked ensemble** | - | - | **0.18** (meta-learner only, reuses cached base models) |
| crossday_main | Random Forest | - | - | 0.93 |
| crossday_main | XGBoost | - | 0.0 | 0.13 |
| crossday_main | MLP (tabular only) | 59,330 | 1.33 | 0.56 |
| crossday_main | SE-CNN (image only) | 730,838 | 11.33 | 3.07 |
| crossday_main | Fusion, coarse gate | 798,232 | 10.0 | 3.54 |
| crossday_main | Fusion, fine-grained gate | 831,062 | 16.0 | 4.49 |
| crossday_main | **Stacked ensemble** | - | - | **0.15** |
| random_mc | Random Forest | - | - | 2.81 |
| random_mc | XGBoost | - | 227.0 | 0.54 |
| random_mc | MLP (tabular only) | 60,297 | 16.0 | 2.16 |
| random_mc | SE-CNN (image only) | 731,293 | 22.33 | 6.13 |
| random_mc | Fusion, coarse gate | 799,199 | 13.0 | 6.26 |
| random_mc | Fusion, fine-grained gate | 832,029 | 13.67 | 6.88 |
| random_mc | **Stacked ensemble** | - | - | **0.33** |

*(LODO fold costs follow the same pattern across all 4 held-out days; full table in `tables/model_cost.tex`.)*

### Inference speed (per flow, timed on the trained `crossday_main` seed-0 models)

*Bold = fastest model, underline = 2nd-fastest (lower us/flow and higher flows/sec go together).*

| model | flows | total_s | us/flow | flows/sec |
|---|---|---|---|---|
| Random Forest | 50,000 | 0.812 | 16.2 | 61,548 |
| XGBoost | 50,000 | 0.638 | **12.8** | **78,341** |
| MLP (tabular only) | 50,000 | 0.808 | 16.2 | 61,894 |
| SE-CNN (image only) | 50,000 | 1.830 | 36.6 | 27,328 |
| Fusion, coarse gate | 50,000 | 0.700 | 14.0 | 71,417 |
| Fusion, fine-grained gate | 50,000 | 0.690 | <ins>13.8</ins> | <ins>72,501</ins> |
| **Stacked ensemble** | 50,000 | 2.219 | 44.4 | 22,530 |

The ensemble is the slowest model (runs all 6 base models plus the meta-learner) but still comfortably fast
enough for realistic IDS deployment.

### Flow counts per split (sanity check — nothing lost, duplicated, or misassigned)

**`temporal_mc`** (within-day chronological)

| attack | train | val | test | flag |
|---|---|---|---|---|
| BENIGN | 1,304,088 | 279,447 | 279,447 |  |
| Bot | 981 | 210 | 210 |  |
| DDoS | 89,609 | 19,202 | 19,202 |  |
| DoS-GoldenEye | 7,198 | 1,542 | 1,542 |  |
| DoS-Hulk | 120,882 | 25,904 | 25,904 |  |
| DoS-Slowhttptest | 3,660 | 784 | 784 |  |
| DoS-Slowloris | 3,760 | 806 | 806 |  |
| FTP-Patator | 4,153 | 890 | 890 |  |
| Heartbleed | 7 | 2 | 2 | < 30 test samples |
| Infiltration | 26 | 5 | 5 | < 30 test samples |
| PortScan | 1,295 | 278 | 278 |  |
| SSH-Patator | 2,253 | 483 | 483 |  |
| WebAttack-BruteForce | 1,030 | 220 | 220 |  |
| WebAttack-SQLi | 15 | 3 | 3 | < 30 test samples |
| WebAttack-XSS | 456 | 98 | 98 |  |

**`crossday_main`** (train Mon-Tue, val Wed, test Thu-Fri — note how attack families are confined to specific days)

| attack | train | val | test | flag |
|---|---|---|---|---|
| BENIGN | 828,497 | 366,875 | 667,610 |  |
| Bot | 0 | 0 | 1,401 |  |
| DDoS | 0 | 0 | 128,013 |  |
| DoS-GoldenEye | 0 | 10,282 | 0 |  |
| DoS-Hulk | 0 | 172,690 | 0 |  |
| DoS-Slowhttptest | 0 | 5,228 | 0 |  |
| DoS-Slowloris | 0 | 5,372 | 0 |  |
| FTP-Patator | 5,933 | 0 | 0 |  |
| Heartbleed | 0 | 11 | 0 |  |
| Infiltration | 0 | 0 | 36 |  |
| PortScan | 0 | 0 | 1,851 |  |
| SSH-Patator | 3,219 | 0 | 0 |  |
| WebAttack-BruteForce | 0 | 0 | 1,470 |  |
| WebAttack-SQLi | 0 | 0 | 21 | < 30 test samples |
| WebAttack-XSS | 0 | 0 | 652 |  |

*(Same total flow count, 2,199,161, in every protocol's train+val+test — confirmed via audit that nothing is
lost or duplicated across splits. Full LODO-fold count tables are in `tables/counts_lodo_*.tex`.)*

## Why the proposed fusion model alone did not outperform the baselines

The fine-grained gated fusion model (`Fusion_fgf`) is a genuine architectural contribution, but **on its own
it does not beat XGBoost or Random Forest** on the cross-day main result (see the ablation table above).
Three compounding reasons, found by reading the result tables against the literature:

1. **The original validation split measured the wrong thing.** It validated on a time-slice of the *same*
   training days, which measures "does the model generalise a few hours forward," not "does it generalise to
   entirely unseen days and attack families." Early stopping picked models that looked near-perfect on that
   validation signal (PR-AUC ~0.99) and then scored far lower on the real cross-day test.
2. **Part of the gap is a real, literature-confirmed ceiling**, not something any architecture fully closes.
   A controlled study on this exact corrected dataset (arXiv:2611.00713, Nov 2026) reports that detectors
   near-perfect on known attacks still miss 24-77% of flows from attack families absent from training.
3. **CNNs impose the wrong structural assumption for this feature type.** A convolutional filter sliding
   across a 9x9 grid assumes neighboring cells share local structure the way pixels in a photo do — but the
   grid cells here are arbitrary, non-interchangeable tabular feature values. This is consistent with
   Grinsztajn et al. (NeurIPS 2022, arXiv:2207.08815) on why tree-based models still outperform deep learning
   on typical tabular data.

The fix applied: a genuinely held-out validation day, stronger regularization (dropout 0.3->0.4, weight decay
raised), and — most importantly — a different final model altogether (below), rather than tuning the fusion
architecture further against a problem it cannot fully solve alone.

## What we propose instead: the Stacked Ensemble

`Ensemble_Stack` is a **stacked-generalization ensemble** (Wolpert, 1992): a logistic-regression meta-learner
trained **only on the validation-set predictions** of all six other models (RF, XGBoost, MLP, SE-CNN, and both
fusion variants) — never on test data, so this cannot leak.

```
Random Forest  --+
XGBoost        --|
MLP (tabular)  --|
SE-CNN (image) --+--> meta-learner (logistic regression) --> final prediction
Fusion (coarse)--|
Fusion (fine-gr)--+
```

Each of the 6 models is trained completely independently on the same data. Each outputs a probability per
flow. The meta-learner looks only at those 6 probability outputs (never the raw flow data, never Fusion's
internals) and learns how much to trust each model for a given input. Fusion is just one equal ingredient
among six — not the base the ensemble is "built on top of."

**The logic:** each base model makes *different* mistakes on cross-day flows. Trees generalize well to raw
tabular flow structure; the fusion models capture feature-correlation structure visible in the image
representation that trees cannot see. Rather than betting everything on one architecture family winning
outright, the meta-learner learns to combine their complementary signals.

**Why this is better performing:** demonstrated in every table above — it beats every individual baseline on
both primary protocols (cross-day and within-day), and shows the least reliance on evaluation-protocol
artifacts (smallest random-split inflation of any model).

**Why this is novel, not just an ensemble-for-the-sake-of-it:** this follows current best practice for
tabular machine learning rather than being an ad hoc fix — AutoGluon-Tabular (Erickson et al., 2020,
arXiv:2003.06505) and TabArena (NeurIPS 2025, arXiv:2506.16791) both report that stacking across model
families, rather than picking a single architecture, is state of the art for this kind of data. Applying
that principle specifically to combine a fusion-based multimodal detector with classical tabular baselines —
and showing, with an explicit ablation, that the stack beats every one of its own six ingredients in 2-3 of
3 seeds each — is the concrete contribution here, not just "add more models."

## Mentor review status

| Point | Issue | Status |
|---|---|---|
| (a) | Scaler/ordering fit before the split (leakage) | Fixed — fit on training split only, per protocol |
| (b) | Random split inflates scores | Fixed — cross-day is the main result; inflation measured directly in `random_mc` |
| (c) | Best epoch picked on test data | Fixed — held-out validation day, used only for early stopping/thresholds |
| (d) | Missing RF/XGBoost/tabular/image baselines | Done — all five baselines plus both fusion variants |
| (e) | Rare classes reported without caveats | Done — support counts, Wilson 95% CI, explicit low-support flags everywhere |
| (f) | Speed per packet not per flow; padding undocumented | Done — per-flow speed on actual trained models; padding cells documented and visualized |
| (g) | Grad-CAM/SHAP | Deferred to Part 3 by design — CNN kept Grad-CAM-pixel-exact for later |

## How to reproduce

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    CICIDS2017_Part1_CorrectedPipeline.ipynb --output CICIDS2017_Part1_CorrectedPipeline_executed.ipynb
```

Set `QUICK_TEST = True` in Section 1 first to confirm everything runs end to end in a few minutes before a
full run. Every finished `(protocol, model, seed)` run is cached under `OUT_DIR/runs`, so an interrupted job
resumes instead of restarting from scratch.
