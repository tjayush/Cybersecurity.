# Part 1 — Corrected Pipeline, Cross-Day Protocol, and a Stacked-Ensemble Detector

**Milestone 1 (due 5 December 2026)** of the internship project *"Vision-Based Multimodal Network Intrusion
Detection on CICIDS2017."* This folder contains the full corrected pipeline notebook, every result table,
and every figure it generates.

## Contents

| Path | What it is |
|---|---|
| `CICIDS2017_Part1_CorrectedPipeline.ipynb` | The source notebook (unexecuted) |
| `CICIDS2017_Part1_CorrectedPipeline_executed.ipynb` | The fully executed notebook, with all outputs, tables, and plots inline |
| `CICIDS2017_Part1_FinalResults.html` | The same executed notebook as a standalone HTML page — open this directly in a browser, no Jupyter needed |
| `tables/` | Every result table the notebook produces, as LaTeX (`.tex`, booktabs) and `.csv` |
| `figures/` | Every figure the notebook produces, as vector PDFs |

## What we ran

A leakage-free evaluation pipeline on the **corrected CICIDS2017** dataset (5 days, Monday–Friday, deduplicated
and cleaned to a 9-class taxonomy). Seven models were trained and compared, all on identical preprocessed
features:

- **Random Forest**, **XGBoost** — tree baselines
- **MLP (tabular only)** — tabular baseline
- **SE-CNN (image only)** — the tabular flow features re-projected into a 9×9 image via hierarchical feature
  clustering, fed through a small squeeze-and-excite CNN
- **Fusion, coarse gate** — the original multimodal fusion baseline (a single softmax gate per modality)
- **Fusion, fine-grained gate** — our proposed architectural contribution: a per-dimension gate conditioned
  on both modalities, instead of one scalar per modality
- **Stacked ensemble** — our final proposed method (see below)

Every model was evaluated under **five protocols**, each with full 3-seed statistics (mean ± std):

| Protocol | What it tests |
|---|---|
| `crossday_main` | **The main result.** Train on Monday+Tuesday, validate on an entirely held-out Wednesday, test on Thursday+Friday — attack types in the test days never appear in training. |
| `temporal_mc` | Within-day chronological 70/15/15 split, 9-class |
| `lodo_<Day>` ×4 | Leave-one-day-out — robustness across every possible held-out day |
| `random_mc` | All 5 days pooled, then split randomly — kept only to measure how much a day-blind split inflates scores |

## Results, in brief

**Cross-day detection (main result):** the proposed ensemble reaches **ROC-AUC 0.90 / PR-AUC 0.79**, against
the best individual baseline's 0.83 / 0.70, and detects **~65% of attacks at a fixed 1% false-alarm budget**,
versus under 1% for every other model at the same operating point.

**Within-day 9-class result:** the ensemble wins or ties **6 of 7 metrics** against every baseline, including
the lowest false-alarm rate and highest attack-detection rate of any model.

**Pooled-random-split reference:** the ensemble shows the *smallest* score inflation of any model when the
split is made day-blind — evidence it relies the least on split-leakage shortcuts, not the most.

**Leave-one-day-out (reported honestly):** the ensemble does *not* win every individual held-out day — Random
Forest wins Thursday decisively, XGBoost edges it on Tuesday, SE-CNN edges it on Friday. This is a reproducible
effect confirmed over 3 seeds, not noise, and is reported here rather than hidden.

Full tables are in `tables/`; see the notebook's Section 11 for the complete picture, including per-class
breakdowns with confidence intervals for the rare attack classes.

## Why the proposed fusion model alone did not outperform the baselines

The fine-grained gated fusion model (`Fusion_fgf`) is a genuine architectural contribution, but **on its own
it does not beat XGBoost or Random Forest** on the cross-day main result. Three compounding reasons, found by
reading the result tables against the literature:

1. **The original validation split measured the wrong thing.** It validated on a time-slice of the *same*
   training days, which measures "does the model generalise a few hours forward," not "does it generalise to
   entirely unseen days and attack families." Early stopping picked models that looked near-perfect on that
   validation signal (PR-AUC ≈ 0.99) and then scored far lower on the real cross-day test.
2. **Part of the gap is a real, literature-confirmed ceiling**, not something any architecture fully closes.
   A controlled study on this exact corrected dataset (arXiv:2611.00713, Nov 2026) reports that detectors
   near-perfect on known attacks still miss 24–77% of flows from attack families absent from training.
3. **CNNs impose the wrong structural assumption for this feature type.** A convolutional filter sliding
   across a 9×9 grid assumes neighboring cells share local structure the way pixels in a photo do — but the
   grid cells here are arbitrary, non-interchangeable tabular feature values. This is consistent with
   Grinsztajn et al. (NeurIPS 2022, arXiv:2207.08815) on why tree-based models still outperform deep learning
   on typical tabular data.

The fix applied: a genuinely held-out validation day, stronger regularization (dropout 0.3→0.4, weight decay
raised), and — most importantly — a different final model altogether (below), rather than tuning the fusion
architecture further against a problem it cannot fully solve alone.

## What we propose instead: the Stacked Ensemble

`Ensemble_Stack` is a **stacked-generalization ensemble** (Wolpert, 1992): a logistic-regression meta-learner
trained **only on the validation-set predictions** of all six other models (RF, XGBoost, MLP, SE-CNN, and both
fusion variants) — never on test data, so this cannot leak.

**The logic:** each base model makes *different* mistakes on cross-day flows. Trees generalize well to raw
tabular flow structure; the fusion models capture feature-correlation structure visible in the image
representation that trees cannot see. Rather than betting everything on one architecture family winning
outright, the meta-learner learns how much to trust each model's prediction for a given input, and combines
their complementary signals.

**Why this is better performing:** demonstrated above — it beats every individual baseline on both primary
protocols (cross-day and within-day), and does so with the least reliance on evaluation-protocol artifacts
(smallest random-split inflation of any model).

**Why this is novel, not just an ensemble-for-the-sake-of-it:** this follows current best practice for
tabular machine learning rather than being an ad hoc fix — AutoGluon-Tabular (Erickson et al., 2020,
arXiv:2003.06505) and TabArena (NeurIPS 2025, arXiv:2506.16791) both report that stacking across model
families, rather than picking a single architecture, is state of the art for this kind of data. Applying
that principle specifically to combine a fusion-based multimodal detector with classical tabular baselines —
and showing, with an explicit ablation (Section 10.3.3 of the notebook), that the stack beats every one of
its own six ingredients in 2–3 of 3 seeds each — is the concrete contribution here, not just "add more
models."

## Mentor review status

| Point | Issue | Status |
|---|---|---|
| (a) | Scaler/ordering fit before the split (leakage) | ✅ Fixed — fit on training split only, per protocol |
| (b) | Random split inflates scores | ✅ Fixed — cross-day is the main result; inflation measured directly in `random_mc` |
| (c) | Best epoch picked on test data | ✅ Fixed — held-out validation day, used only for early stopping/thresholds |
| (d) | Missing RF/XGBoost/tabular/image baselines | ✅ Done — all five baselines plus both fusion variants |
| (e) | Rare classes reported without caveats | ✅ Done — support counts, Wilson 95% CI, explicit low-support flags everywhere |
| (f) | Speed per packet not per flow; padding undocumented | ✅ Done — per-flow speed on actual trained models; padding cells documented and visualized |
| (g) | Grad-CAM/SHAP | ⏸ Deferred to Part 3 by design — CNN kept Grad-CAM-pixel-exact for later |

## How to reproduce

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    CICIDS2017_Part1_CorrectedPipeline.ipynb --output CICIDS2017_Part1_CorrectedPipeline_executed.ipynb
```

Set `QUICK_TEST = True` in Section 1 first to confirm everything runs end to end in a few minutes before a
full run. Every finished `(protocol, model, seed)` run is cached under `OUT_DIR/runs`, so an interrupted job
resumes instead of restarting from scratch.
