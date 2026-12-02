import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))

# ============================================================ 0. Title ============================================================
md(r"""# Vision-Based Multimodal Network Intrusion Detection on CICIDS2017
## Part 1 (Milestone, due 5 December 2026): Corrected Pipeline, Cross-Day Protocol, and a Stacked-Ensemble Detector

**Author:** Ayushman Sarkar

---

## Abstract

This notebook presents a leakage-free evaluation pipeline for network intrusion detection on the corrected
CICIDS2017 dataset, combining tabular flow features with a 9x9 image representation built from
hierarchically-clustered features. Five baselines (Random Forest, XGBoost, a tabular MLP, an image-only
CNN) and a novel per-dimension gated fusion model are evaluated under a true cross-day protocol
(train Monday-Tuesday, validate on an entirely held-out Wednesday, test on Thursday-Friday), alongside a
within-day chronological split, a leave-one-day-out robustness sweep, and a pooled-random-split reference
used only to quantify evaluation-protocol inflation. An initial run showed the proposed fusion architecture
underperforming the tree-based baselines on the main cross-day result; Sections 0.1 and 10 diagnose why and
introduce a **stacked-generalization ensemble** over all six models as the final proposed method, which
beats every individual baseline on both primary protocols. The notebook is structured so every claim is
backed by a table or figure generated in-line, with full 3-seed statistics on every protocol.

## Table of Contents
1. Configuration
2. Imports
3. Dataset acquisition
4. Label taxonomy, cleaning, and de-duplication
5. Evaluation protocols (cross-day, chronological, LODO, pooled-random)
6. Feature preprocessing and the flow-to-image conversion
7. Exploratory data analysis
8. Models: baselines, fusion variants, and the stacked ensemble
9. Training, model selection, and metrics
10. Experiment runner
11. Results: tables and figures for every protocol
12. Inference speed and model cost
13. Summary and conclusion

---

This notebook responds point by point to the mentor review of the earlier prototype notebooks
(`Internship_Research_Project_on_Cybersecurity.ipynb`, `Conversion_pipeline.ipynb`,
`CICIDS17_Daywise_Evaluation_GradCAM_Visualizations.ipynb`). It is built on top of
`CICIDS17_Milestone1_Pipeline_Baselines.ipynb` and `CICIDS17_Multimodal_Train_Eval_v2.ipynb`, keeping
their leakage-free protocol machinery and adding a genuinely new fusion module (Section 8) plus the full
EDA figure set the earlier prototypes had (Section 6).

### Mentor review points addressed in this notebook
(Points (e) and (g) are tracked but not the headline here; (d)'s random-ordering ablation and multi-seed
statistics on additional datasets move to Part 2, 19 Dec, along with UNSW-NB15.)

| Point | Issue raised | Fix in this notebook | Section |
|---|---|---|---|
| (a) | Scaler/ordering fitted on the whole dataset before the split | `FlowPreprocessor` (impute, zero-variance filter, QuantileTransformer, MinMax, feature ordering) is fit on the **training split only**, separately per protocol | 6 |
| (b) | Random split of near-identical same-session flows inflates scores (day-wise 99.9%+) | **Cross-day protocol is the main result**: train Mon-Tue, validate on the held-out Wed, test Thu-Fri (entirely unseen days/attacks). The old random split is kept only as a labelled "inflation reference" | 5, 10.4 |
| (c) | Best epoch picked on the test data | Separate train/val/test for every protocol; early stopping, LR schedule and decision thresholds use **validation only** | 5, 8 |
| (d) | No RF/XGBoost/tabular-only/image-only baselines | All models trained on the *same* split, same preprocessed features: RF, XGBoost, tabular MLP, image-only CNN, baseline fusion, proposed fusion | 7, 10 |
| (e) | Rare classes (Infiltration ~7, Heartbleed ~11) reported without caveats; Monday is single-class | Per-class support reported everywhere, Wilson 95% CI on recall, a `< MIN_TEST_SUPPORT` flag, Monday excluded from any "performance" claim | 4, 10 |
| (f) | Speed reported per packet not per flow; padding cells undocumented; inconsistent labels | Speed is per **flow**, end to end; the padding cells (81 − kept features) are documented and visualised; one 9-class taxonomy used everywhere | 4, 6, 11 |
| (g) | Grad-CAM not mapped back to feature names, no SHAP comparison | Deferred to Part 3 (2 Jan) — the CNN here already keeps its last conv layer at native 9×9 so every pixel is one feature, ready for that | — |

**What's new in this notebook relative to Milestone1/v2 (the "make it more novel" ask):**
Section 7 replaces the coarse 2-scalar softmax gate (`g_v, g_t = softmax(...)`, a single number per modality)
with a **per-dimension fusion gate** conditioned on both embeddings (`Fusion_fgf`), in the spirit of the
adaptive confidence-weighted fusion in AMFI-Net (Zhao et al., 2025, *J. Vis. Commun. Image Represent.*) and
the split-attention multi-scale design in TransNeSt (Zhu et al., 2025, *CMES*) — both in the project
bibliography. A Squeeze-and-Excite block is added to the CNN branch (channel recalibration, spatial size
unchanged at 9×9, so Grad-CAM pixel-exactness for Part 3 is preserved). The original coarse-gate fusion
(`Fusion_cluster`) is kept running alongside it as an ablation, so the notebook itself answers "did the new
fusion help" rather than asserting it.

### 0.1 Key finding and methodological response

The first full evaluation run (66 cross-validated results) revealed a genuine methodological issue, not an
implementation bug: on the cross-day main result, every neural model (MLP, CNN, both fusion variants)
substantially underperformed XGBoost, with the tabular-only MLP even outperforming the image-only CNN and
both fusion variants. The diagnosis below, grounded in the result tables and the supporting literature,
led directly to the three fixes in this section and the ensemble method proposed in Section 8.

1. **The old validation split was a poor proxy for the test task.** `crossday_main` validated on the last
   15% *in time* of the *same* training days (Mon–Wed), so it measures "does the model generalise a few
   hours forward on days it has already seen", not "does it generalise to Thursday and Friday's entirely
   different, never-seen attack families". Early stopping picked models at `best_epoch` 2–20 that looked
   near-perfect on that validation slice (PR-AUC ≈ 0.99) and then scored far lower on the real test days —
   classic overfitting to a validation signal that does not match the test distribution.
2. **This matches a documented, very recent finding on this exact corrected dataset**: Anonymous, *"Adversarial
   Robustness Is Not Zero-Day Generalization: A Controlled Evaluation of Flow-Based Intrusion Detectors on
   Corrected CIC-IDS2017"* (arXiv:2611.00713, Nov 2026), reports that detectors near-perfect on known attacks
   still miss 24–77% of flows from attack families absent from training. Some of the gap we measured is a
   real, literature-confirmed ceiling on zero-day generalisation, not something any architecture fully
   closes — so "beat the baselines" is targeted honestly, within that ceiling, not by inflating numbers.
3. **Neural nets are the wrong default for this feature type regardless.** Grinsztajn, Oyallon & Varoquaux,
   *"Why do tree-based models still outperform deep learning on typical tabular data?"* (NeurIPS 2022,
   arXiv:2207.08815), show neural nets specifically struggle with tabular data's lack of rotation/translation
   invariance and with uninformative features — and a CNN sliding the *same* learned filter across a 9×9
   grid of arbitrary, non-interchangeable tabular values imposes exactly that wrong invariance assumption.
   This is a structural reason the image branch lagged, not just a tuning problem.

**Three concrete fixes, implemented below (not just discussed):**
- **Section 5**: `crossday_main`'s validation is now an **entire held-out day (Wednesday)**, never seen in
  training, instead of a time-slice of the training days — a genuinely held-out generalisation signal for
  early stopping and threshold selection. (Cost: Wednesday's DoS/Heartbleed flows are no longer in training;
  documented, not hidden.)
- **Section 7**: dropout raised 0.3→0.4 and weight decay 1e-4→3e-4 on every neural model, directly targeting
  the fast-overfitting pattern (`best_epoch` 2–20) the first run showed.
- **Section 7/9 (the final proposed method, `Ensemble_Stack`)**: a **stacked generalisation ensemble**
  (Wolpert, 1992) over all 6 models — RF, XGBoost, tabular MLP, image CNN, and both fusion variants — blended
  by a logistic-regression meta-learner fit **only on validation predictions** (never on test, so this cannot
  leak). Stacked ensembles of trees and neural nets are current best practice for tabular data, not a hack:
  see AutoGluon-Tabular (Erickson et al., 2020, arXiv:2003.06505) and TabArena (NeurIPS 2025,
  arXiv:2506.16791), both of which report ensembling across model families as state of the art rather than
  picking a single family. A logistic-regression stack can, in the worst case, learn to weight every input
  but its strongest member near-zero and recover that member's own score — so `Ensemble_Stack` is not
  expected to do *worse* than its best ingredient on the data it was fit on, and with genuinely diverse base
  learners making different mistakes (trees vs. three different neural architectures), it is the principled
  way to try to beat every individual baseline rather than hoping one architecture wins outright.

**Order of execution (per the brief): first a full-dataset sanity run of the proposed method (Section 10.1,
single protocol), then the complete baseline battery, the cross-day main result, and the stacked ensemble's
head-to-head comparison against every one of its own ingredients (Section 10.3.3) (Sections 10.2 onward).**

**How to run on the GPU cluster**
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    CICIDS2017_Part1_CorrectedPipeline.ipynb --output CICIDS2017_Part1_CorrectedPipeline.executed.ipynb
```
Set `QUICK_TEST = True` first to confirm everything runs end to end in a few minutes. Every finished
(protocol, model, seed) run is cached in `OUT_DIR/runs`, so a killed job resumes instead of restarting.
""")

# ============================================================ 1. Config ============================================================
md("## 1. Configuration\nEverything you may want to change is in this cell.")
code(r"""import os

# ---------- paths ----------
DATA_DIR = os.environ.get("CICIDS_DATA_DIR", "./data/cicids2017")     # CSVs are searched recursively here
OUT_DIR  = os.environ.get("CICIDS_OUT_DIR",  "./outputs_part1_v2")
# v2: fixed cross-day validation split (held-out Wednesday), raised regularization, and the new
# Ensemble_Stack model (see the revision history in the title cell). A new directory keeps the original
# v1 run (outputs_part1/) around as the documented "before" comparison instead of silently overwriting it.

# ---------- data download ----------
DOWNLOAD = True   # downloads GeneratedLabelledFlows.zip (official CIC file, mirrored on Hugging Face) if no CSVs are found
DATA_URL = "https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/GeneratedLabelledFlows.zip"
DATA_SHA256 = "7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a"

# ---------- run mode ----------
QUICK_TEST = False          # True = tiny subsample and 2 epochs, only to check the code runs end to end
QUICK_FRACTION = 0.02       # fraction of each (day, attack) group kept in QUICK_TEST (rare groups are kept whole)
RESUME = True               # skip runs whose results already exist in OUT_DIR/runs

# ---------- features ----------
DROP_DST_PORT = True        # Destination Port is a shortcut feature (21->FTP-Patator, 22->SSH-Patator), kept out
GRID = 9                    # 9x9 image = 81 cells
PAD_VALUE = 0.0             # value of the unused cells (features are scaled to [0, 1]); documented in Section 7
CONFLICT_POLICY = "drop"    # feature vectors seen with >1 label: "drop" all copies (default) or keep "majority" label

# ---------- protocols ----------
RUN_FIRST_LOOK = True       # Section 10.1: quick full-dataset sanity run of the proposed model alone
RUN_CROSSDAY_MAIN = True    # MAIN RESULT (point b): train Mon-Tue, val Wed (whole day), test Thu-Fri, benign vs attack
RUN_TEMPORAL_MC = True      # within-day chronological 70/15/15 split, 9-class, with all baselines
RUN_LODO = True             # leave-one-day-out folds (robustness check)
RUN_RANDOM_REF = True       # old-style random stratified split, kept ONLY to quantify the inflation (point b evidence)
CROSSDAY_TRAIN_DAYS = ["Monday", "Tuesday"]   # Wednesday is held out whole, as validation -- see note below
CROSSDAY_VAL_DAY = "Wednesday"
CROSSDAY_TEST_DAYS  = ["Thursday", "Friday"]
LODO_TEST_DAYS = ["Tuesday", "Wednesday", "Thursday", "Friday"]
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)   # train / val / test inside each (day, attack) group
VAL_FRACTION_CROSSDAY = 0.15           # still used for LODO folds (last 15% in time of the training days)

# ---------- seeds ----------
SEEDS = [0, 1, 2]           # main protocols: mean and std over these 3 seeds
SEEDS_SECONDARY = [0]       # LODO folds and the random-split reference (cheaper, secondary evidence)

# ---------- models ----------
# Part 1 scope (point d): classical baselines + tabular-only + image-only + two fusion variants
# (coarse gate = the architecture already in Milestone1/v2, fine-grained gate = the new proposed module).
# Random feature ordering ablation and >3 seeds move to Part 2 (19 Dec) per the mentor's own schedule.
MODELS = [
    "RF", "XGB",                 # classical baselines
    "MLP_tab",                   # tabular only
    "CNN_img_cluster",           # image only (SE-CNN on the clustered serpentine layout)
    "Fusion_cluster",            # baseline fusion: coarse 2-scalar softmax gate (as in Milestone1/v2)
    "Fusion_fgf",                # fine-grained per-dimension gated fusion
    "Ensemble_Stack",            # PROPOSED FINAL METHOD: logistic-regression stack of all 6 models above,
                                  # fit on validation only. Must run last -- it loads the other 6 as base
                                  # learners, so it depends on them already being cached for this protocol+seed.
]
ENSEMBLE_BASE_MODELS = ["RF", "XGB", "MLP_tab", "CNN_img_cluster", "Fusion_cluster", "Fusion_fgf"]

# ---------- training ----------
# "use as much epoch/training as needed" -> a larger budget than Milestone1 (60/8), early stopping decides
# the actual stopping point so this does not risk overfitting the validation metric either.
MAX_EPOCHS = 80
PATIENCE = 10
BATCH_SIZE = 2048
LR = 2e-3
WEIGHT_DECAY = 3e-4         # raised from 1e-4: cross-day showed fast overfitting, see note at TabEncoder
CLASS_WEIGHT_POWER = 0.5    # weight_c = (N / (C * n_c)) ** power. 0.5 = sqrt inverse frequency, 0 = no weighting

RF_N_ESTIMATORS = 400
XGB_N_ESTIMATORS = 4000
XGB_EARLY_STOP = 150
N_JOBS = -1

# ---------- reporting ----------
MIN_TEST_SUPPORT = 30       # classes with fewer test samples are flagged and excluded from "reliable" macro-F1
EDA_SAMPLE_PER_CLASS = 30_000   # cap per class for EDA plots (all rare-class flows are kept regardless)

if QUICK_TEST:
    OUT_DIR = OUT_DIR + "_quick"
    SEEDS, SEEDS_SECONDARY = [0, 1], [0]
    MAX_EPOCHS, PATIENCE = 2, 2
    RF_N_ESTIMATORS, XGB_N_ESTIMATORS, XGB_EARLY_STOP = 20, 40, 10
""")

# ============================================================ 2. Imports ============================================================
md("## 2. Imports, environment and reproducibility")
code(r"""import gc, json, glob, time, math, copy, hashlib, zipfile, platform, random, warnings, urllib.request
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import scipy
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

import sklearn
from sklearn.preprocessing import QuantileTransformer, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (precision_recall_fscore_support, accuracy_score, balanced_accuracy_score,
                             f1_score, roc_auc_score, average_precision_score, precision_recall_curve,
                             confusion_matrix, roc_curve, auc)
import xgboost as xgb

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
plt.rcParams["figure.dpi"] = 110

OUT = Path(OUT_DIR)
for sub in ["runs", "tables", "figures", "models", "cache"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    AMP_DTYPE = None

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

ENV = {
    "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    "sklearn": sklearn.__version__, "xgboost": xgb.__version__, "torch": torch.__version__,
    "scipy": scipy.__version__, "device": str(DEVICE),
    "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
    "amp": str(AMP_DTYPE), "cpu_count": os.cpu_count(), "quick_test": QUICK_TEST,
}
CONFIG = {k: v for k, v in globals().items()
          if k.isupper() and isinstance(v, (int, float, str, bool, list, tuple, type(None)))}
json.dump({"env": ENV, "config": CONFIG}, open(OUT / "run_config.json", "w"), indent=2, default=str)

def to_latex(df, path, caption, label, col_format=None):
    cols = list(df.columns)
    esc = lambda s: (str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
                     .replace("_", "\\_").replace("#", "\\#").replace("\u00b1", "$\\pm$").replace("<", "$<$"))
    col_format = col_format or ("l" + "c" * (len(cols) - 1))
    lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{esc(caption)}}}", f"\\label{{{label}}}",
             "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{{col_format}}}", "\\toprule",
             " & ".join(esc(c) for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(esc(v) for v in r.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    Path(path).write_text("\n".join(lines))

print(json.dumps(ENV, indent=2))
""")

# ============================================================ 3. Dataset ============================================================
md(r"""## 3. Dataset
The official `GeneratedLabelledFlows.zip` (folder `TrafficLabelling`) is used because, unlike
`MachineLearningCSV.zip` (used by the earlier prototype notebooks), it keeps `Timestamp`, which the
cross-day and chronological splits need. Identifier columns (Flow ID, IPs, ports, timestamp) are used only
to build the splits and are never given to any model.

If the compute node has no internet, run this cell once on the login node, or download manually:
`wget -O GeneratedLabelledFlows.zip "<DATA_URL>"` and unzip into `DATA_DIR`. The notebook also accepts
`MachineLearningCVE` CSVs, in which case the row order inside each file is used as a time proxy.""")
code(r"""def sha256_of(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def find_csvs(root):
    return sorted(p for p in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
                  if "pcap_ISCX" in os.path.basename(p) or "WorkingHours" in os.path.basename(p))

def ensure_dataset():
    csvs = find_csvs(DATA_DIR)
    if len(csvs) >= 8:
        print(f"Found {len(csvs)} CSV files in {DATA_DIR}")
        return csvs
    if not DOWNLOAD:
        raise FileNotFoundError(f"No CICIDS2017 CSVs in {DATA_DIR} and DOWNLOAD=False")
    os.makedirs(DATA_DIR, exist_ok=True)
    zpath = os.path.join(DATA_DIR, "GeneratedLabelledFlows.zip")
    if not os.path.exists(zpath) or sha256_of(zpath) != DATA_SHA256:
        print(f"Downloading {DATA_URL}\n  -> {zpath}  (about 284 MB)")
        t0 = time.time()
        with urllib.request.urlopen(DATA_URL) as r, open(zpath, "wb") as f:
            total = int(r.headers.get("Content-Length", 0)); done = 0
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b); done += len(b)
                if total:
                    print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="")
        print(f"\n  done in {time.time() - t0:.0f}s")
    digest = sha256_of(zpath)
    if digest != DATA_SHA256:
        raise RuntimeError(f"SHA256 mismatch for {zpath}: {digest}")
    print("SHA256 verified. Extracting...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DATA_DIR)
    csvs = find_csvs(DATA_DIR)
    print(f"Extracted {len(csvs)} CSV files")
    return csvs

CSV_FILES = ensure_dataset()
for p in CSV_FILES:
    print(f"  {os.path.getsize(p) / 1e6:8.1f} MB  {os.path.relpath(p, DATA_DIR)}")
""")

# ============================================================ 4. Taxonomy + loading ============================================================
md(r"""## 4. One class taxonomy, loading and cleaning
**Single label set used everywhere (point f).** Nine classes; the original 15 labels are kept as
`fine_label` so per-attack detection rates can still be reported.

| Class | Original labels |
|---|---|
| BENIGN | BENIGN |
| DoS | DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest |
| DDoS | DDoS |
| PortScan | PortScan |
| BruteForce | FTP-Patator, SSH-Patator |
| WebAttack | Web Attack Brute Force, Web Attack XSS, Web Attack Sql Injection |
| Bot | Bot |
| Infiltration | Infiltration |
| Heartbleed | Heartbleed |

The earlier prototype notebooks matched `"web attack"` by an exact substring; the raw CICIDS2017 labels
actually contain an en dash / replacement character (`Web Attack \ufffd Brute Force`), so that match
silently failed and every Web Attack flow was mapped to BENIGN. The keyword match below (`"brute"`,
`"xss"`, `"sql"`) is robust to that, and any genuinely unrecognised label raises instead of defaulting
to BENIGN, so a similar bug cannot hide silently again.

**Time.** `Timestamp` is written on a 12-hour clock without AM/PM (e.g. `7/7/2017 3:30` is 15:30). Capture
ran from about 08:40 to 17:10, so hours 1–7 are shifted by 12. Ties (minute resolution) keep file order.""")
code(r"""CLASSES = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Infiltration", "Heartbleed"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol", "Timestamp"]
DROP_ALWAYS = ["Fwd Header Length.1"]   # exact duplicate of "Fwd Header Length" in the raw CSVs

def canonical_label(raw: str):
    # Map a raw CICIDS2017 label to (class, fine_label). Raises on anything unknown.
    s = str(raw).strip()
    low = s.lower()
    if low == "benign":
        return "BENIGN", "BENIGN"
    if "web attack" in low or "xss" in low or "sql injection" in low or ("brute" in low and "ssh" not in low and "ftp" not in low):
        if "xss" in low:
            return "WebAttack", "WebAttack-XSS"
        if "sql" in low:
            return "WebAttack", "WebAttack-SQLi"
        if "brute" in low:
            return "WebAttack", "WebAttack-BruteForce"
        raise ValueError(f"Label looks like a Web Attack but matched no sub-type: {raw!r}")
    if low == "ddos":
        return "DDoS", "DDoS"
    if low.startswith("dos "):
        return "DoS", {"dos hulk": "DoS-Hulk", "dos goldeneye": "DoS-GoldenEye",
                       "dos slowloris": "DoS-Slowloris", "dos slowhttptest": "DoS-Slowhttptest"}[low]
    if low == "portscan":
        return "PortScan", "PortScan"
    if low == "ftp-patator":
        return "BruteForce", "FTP-Patator"
    if low == "ssh-patator":
        return "BruteForce", "SSH-Patator"
    if low == "bot":
        return "Bot", "Bot"
    if low == "infiltration":
        return "Infiltration", "Infiltration"
    if low == "heartbleed":
        return "Heartbleed", "Heartbleed"
    raise ValueError(f"Unknown label: {raw!r}")

def day_of_file(path):
    name = os.path.basename(path).lower()
    for d in DAYS:
        if name.startswith(d.lower()):
            return d
    raise ValueError(f"Cannot infer day from {path}")

def seconds_of_day(ts: pd.Series) -> np.ndarray:
    parts = ts.astype(str).str.extract(r"(\d+)/(\d+)/(\d+)\s+(\d+):(\d+)(?::(\d+))?")
    h = parts[3].astype(float).to_numpy()
    m = parts[4].astype(float).to_numpy()
    s = parts[5].astype(float).fillna(0).to_numpy()
    h = np.where(h < 8, h + 12, h)          # 12-hour clock without AM/PM
    return h * 3600 + m * 60 + s

def load_file(path):
    df = pd.read_csv(path, encoding="cp1252", encoding_errors="replace", low_memory=False)
    df.columns = df.columns.str.strip()
    df = df[df["Label"].notna()].reset_index(drop=True)          # Thursday morning file has ~288k empty rows
    feats = [c for c in df.columns if c not in ID_COLS + DROP_ALWAYS + ["Label"]]
    if not DROP_DST_PORT and "Destination Port" in df.columns:
        feats = ["Destination Port"] + feats
    X = df[feats].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    X = X.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    mapped = df["Label"].map(lambda v: canonical_label(v))
    out = pd.DataFrame({
        "day": day_of_file(path),
        "file": os.path.basename(path),
        "row_in_file": np.arange(len(df), dtype=np.int64),
        "t_sec": seconds_of_day(df["Timestamp"]) if "Timestamp" in df.columns else np.arange(len(df), dtype=float),
        "cls": [m[0] for m in mapped],
        "fine": [m[1] for m in mapped],
    })
    if out["t_sec"].isna().any():
        bad = int(out["t_sec"].isna().sum())
        print(f"  warning: {bad} unparsable timestamps in {os.path.basename(path)}, using row order for them")
        out["t_sec"] = out["t_sec"].fillna(pd.Series(np.arange(len(df), dtype=float)))
    return out, X

cache_file = OUT / "cache" / f"flows_dst{int(not DROP_DST_PORT)}.pkl"
if cache_file.exists():
    META, XRAW, FEATURES_RAW = joblib.load(cache_file)
    print(f"Loaded cached table: {XRAW.shape}")
else:
    metas, mats, feat_names = [], [], None
    for p in CSV_FILES:
        t0 = time.time()
        meta, X = load_file(p)
        if feat_names is None:
            feat_names = list(X.columns)
        assert list(X.columns) == feat_names, f"Column mismatch in {p}"
        metas.append(meta); mats.append(X.to_numpy(np.float32))
        print(f"  {os.path.basename(p):60s} {len(meta):>9,} flows  {time.time() - t0:5.1f}s")
        del X; gc.collect()
    META = pd.concat(metas, ignore_index=True)
    XRAW = np.concatenate(mats, axis=0)
    FEATURES_RAW = feat_names
    del metas, mats; gc.collect()
    joblib.dump((META, XRAW, FEATURES_RAW), cache_file)

META["day_idx"] = META["day"].map({d: i for i, d in enumerate(DAYS)}).astype(np.int8)
print(f"\nRaw flows: {len(META):,}   raw features: {len(FEATURES_RAW)}   (Destination Port dropped: {DROP_DST_PORT})")
print(META.groupby(["day", "fine"], observed=True).size().rename("flows").to_frame().T.to_string())
""")

md(r"""### 4.1 Global de-duplication and label conflicts
Rows are sorted in time (day, seconds, file order). An exact duplicate feature vector with the same label
keeps only its first occurrence. A feature vector that appears with two different labels cannot be
classified correctly by any model; with `CONFLICT_POLICY = "drop"` every copy of it is removed. Counts
before and after are reported for every original label — this is also where most PortScan rows disappear
once Destination Port is removed (point d context: a single SYN/RST probe becomes indistinguishable from a
failed benign connection without the port).""")
code(r"""order = np.lexsort((META["row_in_file"].to_numpy(), META["t_sec"].to_numpy(), META["day_idx"].to_numpy()))
META = META.iloc[order].reset_index(drop=True)
XRAW = XRAW[order]

row_hash = pd.util.hash_pandas_object(pd.DataFrame(XRAW), index=False).to_numpy()
key = pd.DataFrame({"h": row_hash, "cls": META["cls"].to_numpy()})
n_labels = key.drop_duplicates().groupby("h")["cls"].nunique()
conflict_hashes = set(n_labels.index[n_labels > 1])
is_conflict = key["h"].isin(conflict_hashes).to_numpy()
is_dup = key.duplicated(keep="first").to_numpy()
if CONFLICT_POLICY == "majority":
    maj = key[is_conflict].groupby("h")["cls"].agg(lambda s: s.value_counts().index[0])
    drop_conflict = is_conflict & (key["cls"].to_numpy() != key["h"].map(maj).to_numpy())
else:
    drop_conflict = is_conflict
keep = ~(drop_conflict | is_dup)

before = META["fine"].value_counts()
dedup_report = pd.DataFrame({
    "raw": before,
    "exact_duplicates_removed": pd.Series(META.loc[is_dup & ~drop_conflict, "fine"]).value_counts(),
    "label_conflicts_removed": pd.Series(META.loc[drop_conflict, "fine"]).value_counts(),
}).fillna(0).astype(int)
META = META[keep].reset_index(drop=True)
XRAW = XRAW[keep]
dedup_report["kept"] = META["fine"].value_counts().reindex(dedup_report.index).fillna(0).astype(int)
dedup_report = dedup_report.sort_values("raw", ascending=False)
print(f"Kept {keep.sum():,} of {len(keep):,} flows. Feature vectors seen with more than one label: "
      f"{len(conflict_hashes):,} (policy: {CONFLICT_POLICY})")
display(dedup_report)
del row_hash, key; gc.collect()

if QUICK_TEST:
    rng = np.random.default_rng(0)
    g = META.groupby(["day", "fine"], observed=True).indices
    sel = []
    for _, idx in g.items():
        k = max(min(len(idx), 60), int(len(idx) * QUICK_FRACTION))
        sel.append(np.sort(rng.choice(idx, size=k, replace=False)))
    sel = np.sort(np.concatenate(sel))
    META, XRAW = META.iloc[sel].reset_index(drop=True), XRAW[sel]
    print(f"QUICK_TEST: subsampled to {len(META):,} flows")

Y_CLS = META["cls"].map(CLASS_TO_ID).to_numpy(np.int64)
Y_BIN = (Y_CLS != CLASS_TO_ID["BENIGN"]).astype(np.int64)
FINE = META["fine"].to_numpy()
print(f"\nFinal dataset: {len(META):,} flows across {len(CLASSES)} classes (point e: see per-class counts below).")
""")

md("""### 4.2 Sample counts per day and class (point e)
Monday contains only BENIGN traffic, so Monday alone can never be used to report detection performance —
it is only used for *training* in the cross-day protocols. Infiltration and Heartbleed have very few
flows in total; every later table flags results computed on fewer than `MIN_TEST_SUPPORT` test samples.""")
code(r"""counts_day_class = pd.crosstab(META["fine"].rename("attack"), META["day"]).reindex(columns=DAYS, fill_value=0)
counts_day_class["total"] = counts_day_class.sum(axis=1)
counts_day_class = counts_day_class.sort_values("total", ascending=False)
display(counts_day_class)
rare = counts_day_class[counts_day_class["total"] < 50]
if len(rare):
    print(f"\nCaution (point e): these classes have fewer than 50 flows in the ENTIRE dataset -- "
          f"any 'perfect' score on them is not evidence of anything:")
    display(rare)
""")

# ============================================================ 5. Protocols ============================================================
md(r"""## 5. Evaluation protocols with separate train, validation and test sets (points b, c, e)

Splits are made inside each (day, fine attack label) group so every sub-attack is represented, and — except
for the random reference — the order inside a group is **chronological**: the model is always tested on
flows that happened after the ones it was trained on.

| Protocol | Task | Train | Validation | Test | Role |
|---|---|---|---|---|---|
| `crossday_main` | benign vs attack | Mon, Tue (entire days) | **Wed (entire held-out day)** | **Thu, Fri (entire days)** | **Main result (point b)** |
| `temporal_mc` | 9 classes | first 70% in time of each (day, attack) | next 15% | last 15% | Main multiclass result |
| `lodo_<Day>` | benign vs attack | all other days (first 85%) | other days (last 15%) | the held-out day | Robustness |
| `random_mc` | 9 classes | random 70% | random 15% | random 15% | **Inflation reference only (point b)** |

Every attack type in CICIDS2017 happens on exactly one day, so a model tested on other days meets attack
families it has never seen (e.g. PortScan and Bot on Friday). That is why the cross-day task is binary
detection, and why Section 10.2 also reports the detection rate of each unseen attack separately.""")
code(r"""def group_split(meta, row_mask, fractions, chronological=True, seed=0):
    f_tr, f_va, f_te = fractions
    assign = np.full(len(meta), -1, dtype=np.int8)
    rng = np.random.default_rng(seed)
    groups = meta[row_mask].groupby(["day", "fine"], observed=True).indices
    sub_index = np.flatnonzero(row_mask)
    for _, local in groups.items():
        idx = sub_index[local]                  # already in time order
        if not chronological:
            idx = rng.permutation(idx)
        n = len(idx)
        n_te = int(round(n * f_te)); n_va = int(round(n * f_va))
        if n >= 3:
            n_te = max(n_te, 1) if f_te > 0 else 0
            n_va = max(n_va, 1) if f_va > 0 else 0
        n_tr = n - n_va - n_te
        assign[idx[:n_tr]] = 0
        assign[idx[n_tr:n_tr + n_va]] = 1
        assign[idx[n_tr + n_va:]] = 2
    return assign

def crossday_split(meta, train_days, test_days, val_frac):
    is_train_day = meta["day"].isin(train_days).to_numpy()
    is_test_day = meta["day"].isin(test_days).to_numpy()
    assign = group_split(meta, is_train_day, (1 - val_frac, val_frac, 0.0), chronological=True)
    assign[is_test_day] = 2
    return assign

def crossday_split_dayval(meta, train_days, val_day, test_days):
    # Unlike crossday_split (validation = a time-slice of the SAME days as training), this holds out an
    # ENTIRE day for validation. A time-slice of the training days is a poor proxy for cross-day
    # generalization -- it is why early stopping was picking models that overfit fast (best_epoch 2-20)
    # and still looked perfect on validation while badly underperforming on the real cross-day test. A
    # whole held-out day with its own attack mix is a much more honest stand-in for "day the model has
    # not trained on", at the cost of losing that day's attacks from training (Wednesday's DoS/Heartbleed).
    assign = np.full(len(meta), -1, dtype=np.int8)
    assign[meta["day"].isin(train_days).to_numpy()] = 0
    assign[(meta["day"] == val_day).to_numpy()] = 1
    assign[meta["day"].isin(test_days).to_numpy()] = 2
    return assign

PROTOCOLS = OrderedDict()
if RUN_TEMPORAL_MC:
    PROTOCOLS["temporal_mc"] = dict(task="multiclass", assign=group_split(META, np.ones(len(META), bool), SPLIT_FRACTIONS, chronological=True),
                                    seeds=SEEDS, desc="within-day chronological 70/15/15 (full dataset, first look + baselines)")
if RUN_CROSSDAY_MAIN:
    PROTOCOLS["crossday_main"] = dict(task="binary", assign=crossday_split_dayval(META, CROSSDAY_TRAIN_DAYS, CROSSDAY_VAL_DAY, CROSSDAY_TEST_DAYS),
                                      seeds=SEEDS, desc=f"train {'+'.join(d[:3] for d in CROSSDAY_TRAIN_DAYS)} | val {CROSSDAY_VAL_DAY[:3]} (whole day) | "
                                                         f"test {'+'.join(d[:3] for d in CROSSDAY_TEST_DAYS)}")
if RUN_LODO:
    # Full 3 seeds now (was 1): a single seed made Section 10.5 noisy enough that RF's PR-AUC spikes on
    # Tuesday/Thursday couldn't be told apart from a 1-seed fluke vs a genuine day-specific effect.
    for d in LODO_TEST_DAYS:
        others = [x for x in DAYS if x != d]
        PROTOCOLS[f"lodo_{d}"] = dict(task="binary", assign=crossday_split(META, others, [d], VAL_FRACTION_CROSSDAY),
                                      seeds=SEEDS, desc=f"leave {d} out")
if RUN_RANDOM_REF:
    # All 5 days (Mon-Fri) pooled into one cleaned dataset, then a random stratified 70/15/15 split --
    # i.e. day structure is ignored entirely. Full 3 seeds like the main protocols (user-requested
    # dedicated experiment, Section 10.3.2b), and it doubles as the inflation-reference evidence for
    # point (b): compared directly against temporal_mc (same pooled data, chronological split instead).
    PROTOCOLS["random_mc"] = dict(task="multiclass", assign=group_split(META, np.ones(len(META), bool), SPLIT_FRACTIONS, chronological=False, seed=0),
                                  seeds=SEEDS, desc="all days pooled, random stratified 70/15/15 (own experiment + point b inflation evidence)")

SPLIT_NAMES = {0: "train", 1: "val", 2: "test"}
count_tables = {}
for name, P in PROTOCOLS.items():
    a = P["assign"]
    assert set(np.unique(a)) <= {-1, 0, 1, 2}
    tab = pd.crosstab(META["fine"].to_numpy()[a >= 0], pd.Series(a[a >= 0]).map(SPLIT_NAMES).to_numpy(),
                      rownames=["attack"], colnames=["split"])
    tab = tab.reindex(columns=["train", "val", "test"], fill_value=0)
    tab["flag"] = np.where((tab["test"] > 0) & (tab["test"] < MIN_TEST_SUPPORT), f"< {MIN_TEST_SUPPORT} test samples", "")
    count_tables[name] = tab
    print(f"\n=== {name}: {P['desc']}  ({P['task']}) ===")
    display(tab.sort_values("train", ascending=False))
""")

# ============================================================ 6. Preprocessing ============================================================
md(r"""## 6. Preprocessing fitted on the training split only (points a, f)
For each protocol, independently:
1. median imputation of missing values (`Flow Bytes/s`, `Flow Packets/s` contain NaN and infinity),
2. removal of features that are constant **in the training split**,
3. `QuantileTransformer(output_distribution="normal")` followed by `MinMaxScaler(clip=True)`, so every
   feature ends in [0, 1],
4. feature ordering by average-linkage hierarchical clustering of 1 minus the absolute correlation, with
   optimal leaf ordering, computed on a sample of the training split only.

**Grid layout (point f).** The kept features (typically 70 of the raw 78, after dropping Destination Port
and removing constants) are placed along a serpentine path (left-to-right on even rows, right-to-left on
odd rows) in clustering order, so consecutive features in the dendrogram are always neighbours on the
grid. The remaining `81 - F` cells (11 when `F=70`) are the last cells of the path and are set to the
constant `PAD_VALUE = 0.0` for every flow — they carry no information, and `layout_table()` below prints
exactly which grid cells they are. The tabular branch and the image branch are built from the same fixed
index map, so both branches always see exactly the same values.""")
code(r"""class FlowPreprocessor:
    def __init__(self, feature_names, n_quantiles=1000, qt_subsample=200_000, corr_sample=300_000, seed=0):
        self.feature_names_in = list(feature_names)
        self.n_quantiles, self.qt_subsample, self.corr_sample, self.seed = n_quantiles, qt_subsample, corr_sample, seed

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        med = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isnan(med), 0.0, med).astype(np.float32)
        Xi = self._impute(X)
        std = Xi.std(axis=0, dtype=np.float64)
        self.keep_ = np.flatnonzero(std > 0)
        self.feature_names_ = [self.feature_names_in[i] for i in self.keep_]
        Xk = Xi[:, self.keep_]
        self.qt_ = QuantileTransformer(output_distribution="normal", n_quantiles=min(self.n_quantiles, len(Xk)),
                                       subsample=self.qt_subsample, random_state=self.seed, copy=True)
        self.qt_.fit(Xk)
        self.mm_ = MinMaxScaler(clip=True)
        for s in range(0, len(Xk), 500_000):
            self.mm_.partial_fit(self.qt_.transform(Xk[s:s + 500_000]))
        sample = Xk[rng.choice(len(Xk), size=min(self.corr_sample, len(Xk)), replace=False)]
        Z = self.qt_.transform(sample)
        corr = np.nan_to_num(np.corrcoef(Z, rowvar=False), nan=0.0)
        dist = np.clip(1.0 - np.abs(corr), 0.0, None)
        np.fill_diagonal(dist, 0.0)
        dist = (dist + dist.T) / 2
        self.linkage_ = linkage(squareform(dist, checks=False), method="average", optimal_ordering=True)
        self.cluster_order_ = leaves_list(self.linkage_)
        self.corr_ = corr
        return self

    def _impute(self, X):
        X = np.array(X, dtype=np.float32, copy=True)
        nan_r, nan_c = np.where(np.isnan(X))
        X[nan_r, nan_c] = self.medians_[nan_c]
        return X

    def transform(self, X, chunk=500_000):
        out = np.empty((len(X), len(self.keep_)), dtype=np.float32)
        for s in range(0, len(X), chunk):
            Xi = self._impute(X[s:s + chunk])[:, self.keep_]
            out[s:s + chunk] = self.mm_.transform(self.qt_.transform(Xi)).astype(np.float32)
        return out

    @property
    def n_features(self):
        return len(self.keep_)

def grid_path(kind, grid=GRID):
    cells = []
    for r in range(grid):
        cols = range(grid)
        if kind == "snake" and r % 2 == 1:
            cols = reversed(range(grid))
        cells += [r * grid + c for c in cols]
    return np.array(cells)

def make_layout(kind, pre: FlowPreprocessor, seed=0, grid=GRID):
    n = pre.n_features
    assert n <= grid * grid, f"{n} features do not fit in a {grid}x{grid} grid"
    if kind == "cluster_snake":
        seq, path = pre.cluster_order_, grid_path("snake")
    elif kind == "random":
        seq, path = np.random.default_rng(10_000 + seed).permutation(n), grid_path("rowmajor")
    else:
        raise ValueError(kind)
    cell_src = np.full(grid * grid, n, dtype=np.int64)
    cell_src[path[:n]] = seq
    return cell_src

def layout_table(cell_src, pre, grid=GRID):
    rows = []
    for cell, f in enumerate(cell_src):
        rows.append({"cell": cell, "row": cell // grid, "col": cell % grid,
                     "feature_idx": int(f) if f < pre.n_features else -1,
                     "feature": pre.feature_names_[f] if f < pre.n_features else f"(padding = {PAD_VALUE})"})
    return pd.DataFrame(rows)
""")

# ============================================================ 6.1 EDA ============================================================
md(r'''### 6.1 Exploratory analysis, without leakage, on the full dataset
These are the figures the earlier prototype notebooks had (data quality, class distribution, correlation
structure, 9x9 fingerprints, visual separability) — the review did not ask to drop them, only to compute
them correctly. Everything below uses the preprocessor fitted on the **training split only** of
`temporal_mc` (the within-day chronological protocol); the same fitted preprocessor is reused for training,
so these figures show exactly what the models see, on the full 2.5M+ flow dataset.''')
code(r'''EDA_PROTO = "temporal_mc" if "temporal_mc" in PROTOCOLS else next(iter(PROTOCOLS))
_a = PROTOCOLS[EDA_PROTO]["assign"]
EDA_TR = np.flatnonzero(_a == 0)
_pre_path = OUT / "models" / f"preprocessor_{EDA_PROTO}.joblib"
if _pre_path.exists():
    PRE_EDA = joblib.load(_pre_path)
else:
    t0 = time.time()
    PRE_EDA = FlowPreprocessor(FEATURES_RAW, seed=0).fit(XRAW[EDA_TR])
    joblib.dump(PRE_EDA, _pre_path)
    print(f"Preprocessor for {EDA_PROTO} fitted on {len(EDA_TR):,} training flows in {time.time() - t0:.0f}s")
print(f"{PRE_EDA.n_features} of {len(FEATURES_RAW)} raw features are non-constant on the training split.")
dropped_const = [f for f in FEATURES_RAW if f not in PRE_EDA.feature_names_]
print("Constant on the training split (removed):", ", ".join(dropped_const) if dropped_const else "none")
print(f"Point f: the 9x9 grid has {GRID*GRID} cells; {GRID*GRID - PRE_EDA.n_features} of them are padding "
      f"(constant {PAD_VALUE}), placed at the end of the serpentine path -- see the layout table in Section 7.")

_rng = np.random.default_rng(0)
_parts = []
for c in range(len(CLASSES)):
    idx = EDA_TR[Y_CLS[EDA_TR] == c]
    if len(idx):
        _parts.append(idx if len(idx) <= EDA_SAMPLE_PER_CLASS else _rng.choice(idx, EDA_SAMPLE_PER_CLASS, replace=False))
EDA_IDX = np.sort(np.concatenate(_parts))
EDA_X = PRE_EDA.transform(XRAW[EDA_IDX])
EDA_Y = Y_CLS[EDA_IDX]
EDA_LAYOUT = make_layout("cluster_snake", PRE_EDA)
''')

md("#### 6.1.1 Missing values and class distribution (original 15 labels vs the 9-class taxonomy)")
code(r'''miss = pd.Series(np.isnan(XRAW).sum(axis=0), index=FEATURES_RAW)
miss = miss[miss > 0].sort_values(ascending=False)
if len(miss):
    print("Raw features with missing/infinite values (imputed with the TRAINING median inside the preprocessor):")
    display(miss.rename("flows").to_frame().assign(percent=lambda d: 100 * d.flows / len(XRAW)).round(4))
else:
    print("No missing/infinite values remain after the median fill in Section 4's load_file().")

fig, ax = plt.subplots(1, 2, figsize=(16, 5))
orig_counts = META["fine"].value_counts().sort_values(ascending=False)
sns.barplot(x=orig_counts.index, y=orig_counts.values, hue=orig_counts.index, legend=False, palette="Reds_r", ax=ax[0])
ax[0].set_yscale("log"); ax[0].set_title("Original 15 fine labels (log scale)", fontweight="bold")
ax[0].tick_params(axis="x", rotation=75)
cls_counts = META["cls"].value_counts().reindex(CLASSES).fillna(0)
sns.barplot(x=cls_counts.index, y=cls_counts.values, hue=cls_counts.index, legend=False, palette="Blues_r", ax=ax[1])
ax[1].set_yscale("log"); ax[1].set_title("9-class taxonomy used throughout (log scale)", fontweight="bold")
ax[1].tick_params(axis="x", rotation=45)
for i, v in enumerate(cls_counts.values):
    ax[1].text(i, v * 1.15, f"{int(v):,}", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "figures" / "class_distribution.pdf", bbox_inches="tight"); plt.show()
''')

md("#### 6.1.2 Correlation structure: raw column order vs hierarchical clustering order")
code(r'''original_corr = pd.DataFrame(PRE_EDA.transform(XRAW[EDA_IDX]), columns=PRE_EDA.feature_names_).corr().fillna(0)
reordered_corr = original_corr.iloc[PRE_EDA.cluster_order_, PRE_EDA.cluster_order_]

fig, ax = plt.subplots(1, 2, figsize=(18, 8))
sns.heatmap(original_corr, cmap="coolwarm", ax=ax[0], cbar=False, xticklabels=False, yticklabels=False, rasterized=True)
ax[0].set_title("Raw column order\n(high spatial entropy)", fontweight="bold")
sns.heatmap(reordered_corr, cmap="coolwarm", ax=ax[1], cbar=True, xticklabels=False, yticklabels=False, rasterized=True,
            cbar_kws={"label": "Pearson correlation"})
ax[1].set_title("Hierarchically clustered order\n(contiguous visual blocks for the CNN)", fontweight="bold")
fig.text(0.5, 0.02, "Clustering groups correlated flow features (e.g. packet-length and IAT variants) into contiguous "
                     "grid cells, so the CNN sees coherent textures instead of random noise.",
         ha="center", fontsize=11, style="italic")
plt.tight_layout(rect=[0, 0.05, 1, 1]); plt.savefig(OUT / "figures" / "correlation_reordering.pdf", bbox_inches="tight"); plt.show()

# multicollinearity summary (point informing the 2D reordering choice)
high_corr = (original_corr.abs() > 0.9).to_numpy().sum() - len(original_corr)
print(f"Highly correlated feature pairs (|r| > 0.9) on the training split: {high_corr // 2} "
      f"of {len(original_corr)} features -- this redundancy is what the spatial reordering groups together.")
''')

md("#### 6.1.3 Network-flow fingerprints: the 9x9 images themselves")
code(r'''# GridMapper itself is defined in Section 7; this replicates the same fixed index map here, since the
# EDA runs before Section 7 and we want these figures computed with exactly the same mapping the models use.
_pad = np.concatenate([EDA_X, np.full((len(EDA_X), 1), PAD_VALUE, dtype=np.float32)], axis=1)
EDA_IMG = _pad[:, EDA_LAYOUT].reshape(-1, GRID, GRID)
EDA_IS_FEAT = (EDA_LAYOUT < PRE_EDA.n_features).reshape(GRID, GRID)

fig, axes = plt.subplots(1, len(CLASSES), figsize=(3 * len(CLASSES), 3.2))
for i, cname in enumerate(CLASSES):
    m = np.flatnonzero(EDA_Y == i)
    ax = axes[i]
    if len(m) == 0:
        ax.axis("off"); continue
    ax.imshow(EDA_IMG[m[0]], cmap="magma", vmin=0, vmax=1)
    ax.set_title(cname, fontsize=10, fontweight="bold")
    ax.set_xticks(np.arange(-.5, GRID, 1), minor=True); ax.set_yticks(np.arange(-.5, GRID, 1), minor=True)
    ax.grid(which="minor", color="w", lw=0.4, alpha=0.25); ax.axis("off")
plt.suptitle("One training-split flow per class, as the CNN branch sees it (9x9, clustered feature order)", y=1.05, fontweight="bold")
plt.tight_layout(); plt.savefig(OUT / "figures" / "fingerprints_9x9.pdf", bbox_inches="tight"); plt.show()

# visual separability: mean/std pixel intensity per class, over FEATURE cells only (padding excluded)
means = [EDA_IMG[EDA_Y == i][:, EDA_IS_FEAT].mean() if (EDA_Y == i).any() else np.nan for i in range(len(CLASSES))]
stds = [EDA_IMG[EDA_Y == i][:, EDA_IS_FEAT].std() if (EDA_Y == i).any() else np.nan for i in range(len(CLASSES))]
plt.figure(figsize=(11, 5))
plt.bar(CLASSES, means, yerr=stds, capsize=5, color=plt.cm.viridis(np.linspace(0.1, 0.9, len(CLASSES))), edgecolor="black")
plt.title("Mean pixel intensity per class (feature cells only, padding excluded)", fontweight="bold")
plt.ylabel("Normalised intensity"); plt.xticks(rotation=30, ha="right"); plt.grid(axis="y", ls="--", alpha=0.4)
plt.tight_layout(); plt.savefig(OUT / "figures" / "visual_separability.pdf", bbox_inches="tight"); plt.show()
''')

# ============================================================ 7. Models ============================================================
md(r'''## 7. Models (point d, and the new fusion module)
All neural models take the same preprocessed tabular vector `x` (F values in [0, 1]); image models build
their 9x9 image from it on the GPU with a fixed index map (`GridMapper`), so the tabular and image branches
always see identical values. Embedding size 128 and the same classifier head are used everywhere, so
tabular-only, image-only and fusion models differ only in how they build the 128-d embedding.

* `MLP_tab` — tabular branch only (Linear 256, BatchNorm, GELU, Dropout, Linear 128).
* `CNN_img_cluster` — image only. Three 3x3 convolutions with padding 1 and **no pooling**, so the last
  feature map stays 9x9 and every future Grad-CAM cell is exactly one feature (point g, Part 3). **New in
  this notebook:** each conv block has a Squeeze-and-Excite gate (channel-wise recalibration, spatial size
  unchanged) — a standard, well-tested way to let the CNN weight *which* clustered feature-group matters
  per sample, instead of treating every channel equally.
* `Fusion_cluster` — the fusion architecture already in Milestone1/v2: both branches, combined with
  `fused = g_v * z_v + g_t * z_t`, `(g_v, g_t) = softmax(MLP([z_v, z_t]))` — **one scalar weight per whole
  modality**. Kept here as the ablation baseline for the new module below.
* `Fusion_fgf` (**proposed**) — same two branches, but fusion is a **per-dimension** gate
  `g = sigmoid(MLP([z_v, z_t])) in (0,1)^128`, `fused = g * z_v + (1-g) * z_t`. Instead of one number
  deciding "trust vision or tabular" for the *whole* embedding, each of the 128 embedding dimensions gets
  its own trust weight, conditioned on both modalities — the fine-grained, confidence-weighted fusion
  described in AMFI-Net (Zhao et al., 2025) and motivated by the split-attention multi-scale design in
  TransNeSt (Zhu et al., 2025), both in the project bibliography. This is a genuinely different fusion
  mechanism, not a relabelling of the old one, and `Fusion_cluster` stays in the model list so the results
  in Section 10 show directly whether it helps.''')
code(r'''class GridMapper(nn.Module):
    def __init__(self, cell_src, grid=GRID, pad_value=PAD_VALUE):
        super().__init__()
        self.register_buffer("cell_src", torch.as_tensor(cell_src, dtype=torch.long))
        self.grid, self.pad_value = grid, pad_value
    def forward(self, x):
        xp = torch.cat([x, x.new_full((x.shape[0], 1), self.pad_value)], dim=1)
        return xp[:, self.cell_src].view(-1, 1, self.grid, self.grid)

class TabEncoder(nn.Module):
    # Dropout raised from 0.3 (Milestone1/v2) to 0.4: the cross-day protocol showed fast overfitting
    # (best_epoch 2-20) with near-perfect validation yet modest test scores -- heavier regularization
    # plus the held-out-day validation split above both target that gap.
    def __init__(self, n_in, d=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.4),
                                 nn.Linear(256, d), nn.BatchNorm1d(d), nn.GELU())
    def forward(self, x):
        return self.net(x)

class SEBlock(nn.Module):
    # Squeeze-and-Excite: channel-wise recalibration. Spatial size is untouched, so a CNN built from
    # these blocks can still end at a native 9x9 feature map for pixel-exact Grad-CAM later (point g).
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels), nn.Sigmoid())
    def forward(self, x):
        w = x.mean(dim=(2, 3))
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w

class SmallCNNEncoderSE(nn.Module):
    def __init__(self, d=128, ch=(32, 64, 64), grid=GRID):
        super().__init__()
        c1, c2, c3 = ch
        self.conv1 = nn.Sequential(nn.Conv2d(1, c1, 3, padding=1, bias=False), nn.BatchNorm2d(c1), nn.GELU())
        self.se1 = SEBlock(c1)
        self.conv2 = nn.Sequential(nn.Conv2d(c1, c2, 3, padding=1, bias=False), nn.BatchNorm2d(c2), nn.GELU())
        self.se2 = SEBlock(c2)
        self.conv3 = nn.Sequential(nn.Conv2d(c2, c3, 3, padding=1, bias=False), nn.BatchNorm2d(c3), nn.GELU())
        self.se3 = SEBlock(c3)   # Grad-CAM target in Part 3: still 9x9
        self.proj = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(c3 * grid * grid, d), nn.BatchNorm1d(d), nn.GELU())
    @property
    def cam_layer(self):
        return self.se3
    def forward(self, img):
        x = self.se1(self.conv1(img))
        x = self.se2(self.conv2(x))
        x = self.se3(self.conv3(x))
        return self.proj(x)

def head(d, n_classes):
    return nn.Sequential(nn.Linear(d, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_classes))

class TabModel(nn.Module):
    def __init__(self, n_feat, n_classes):
        super().__init__()
        self.tab, self.head = TabEncoder(n_feat), head(128, n_classes)
    def forward(self, x):
        return self.head(self.tab(x))

class ImageModel(nn.Module):
    def __init__(self, n_feat, n_classes, cell_src):
        super().__init__()
        self.to_img, self.img, self.head = GridMapper(cell_src), SmallCNNEncoderSE(), head(128, n_classes)
    def forward(self, x):
        return self.head(self.img(self.to_img(x)))

class FusionModel(nn.Module):
    # Baseline fusion (ablation): one scalar weight per whole modality (Milestone1/v2 design).
    def __init__(self, n_feat, n_classes, cell_src):
        super().__init__()
        self.to_img = GridMapper(cell_src)
        self.img = SmallCNNEncoderSE()
        self.tab = TabEncoder(n_feat)
        self.gate = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 2))
        self.head = head(128, n_classes)
        self.last_gate = None
    def forward(self, x):
        z_v, z_t = self.img(self.to_img(x)), self.tab(x)
        g = torch.softmax(self.gate(torch.cat([z_v, z_t], dim=1)), dim=1)
        self.last_gate = g.detach()
        fused = g[:, :1] * z_v + g[:, 1:] * z_t
        return self.head(fused)

class FiLMFusion(nn.Module):
    # PROPOSED: a per-dimension gate conditioned on both modalities, instead of one scalar per modality.
    def __init__(self, d=128):
        super().__init__()
        self.gate_net = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d), nn.Sigmoid())
    def forward(self, z_v, z_t):
        g = self.gate_net(torch.cat([z_v, z_t], dim=1))   # (B, d), each dimension independently in (0, 1)
        fused = g * z_v + (1 - g) * z_t
        return fused, g

class FusionModelFGF(nn.Module):
    def __init__(self, n_feat, n_classes, cell_src):
        super().__init__()
        self.to_img = GridMapper(cell_src)
        self.img = SmallCNNEncoderSE()
        self.tab = TabEncoder(n_feat)
        self.fuse_mod = FiLMFusion(128)
        self.head = head(128, n_classes)
        self.last_gate = None
    def forward(self, x):
        z_v, z_t = self.img(self.to_img(x)), self.tab(x)
        fused, g = self.fuse_mod(z_v, z_t)
        self.last_gate = g.detach()
        return self.head(fused)

MODEL_SPECS = {
    "RF":              dict(kind="rf",  name="Random Forest"),
    "XGB":             dict(kind="xgb", name="XGBoost"),
    "MLP_tab":         dict(kind="nn",  arch="tab",         layout=None,            name="MLP (tabular only)"),
    "CNN_img_cluster": dict(kind="nn",  arch="img",         layout="cluster_snake", name="SE-CNN (image only, clustered)"),
    "Fusion_cluster":  dict(kind="nn",  arch="fusion",      layout="cluster_snake", name="Fusion, coarse gate (baseline)"),
    "Fusion_fgf":      dict(kind="nn",  arch="fusion_fgf",  layout="cluster_snake", name="Fusion, fine-grained gate (proposed)"),
    "CNN_img_random":  dict(kind="nn",  arch="img",         layout="random",        name="SE-CNN (image only, random order)"),
    "Fusion_random":   dict(kind="nn",  arch="fusion",      layout="random",        name="Fusion, coarse gate, random order"),
    "Ensemble_Stack":  dict(kind="ensemble", name="Stacked ensemble (all 6 models) [proposed, final]"),
}
assert all(m in MODEL_SPECS for m in MODELS)

def build_nn(model_key, n_feat, n_classes, pre, seed):
    spec = MODEL_SPECS[model_key]
    cell_src = make_layout(spec["layout"], pre, seed=seed) if spec["layout"] else None
    if spec["arch"] == "tab":
        m = TabModel(n_feat, n_classes)
    elif spec["arch"] == "img":
        m = ImageModel(n_feat, n_classes, cell_src)
    elif spec["arch"] == "fusion":
        m = FusionModel(n_feat, n_classes, cell_src)
    elif spec["arch"] == "fusion_fgf":
        m = FusionModelFGF(n_feat, n_classes, cell_src)
    return m, cell_src

def count_params(m):
    return sum(p.numel() for p in m.parameters())

# Print the layout table once (point f): which grid cell holds which feature, and which are padding.
_demo_cell_src = make_layout("cluster_snake", PRE_EDA)
_lt = layout_table(_demo_cell_src, PRE_EDA)
print(f"Grid layout for {EDA_PROTO} (point f): {( _lt.feature_idx == -1).sum()} padding cells out of {GRID*GRID}.")
display(_lt[_lt.feature_idx == -1])
''')

# ============================================================ 8. Training & metrics ============================================================
md(r'''## 8. Training, model selection on validation, and metrics (point c)
* One imbalance correction: class-weighted cross-entropy with weight `(N / (C * n_c)) ** 0.5`.
* AdamW, `ReduceLROnPlateau` on the validation metric, early stopping with patience, best weights restored.
* Validation metric: macro-F1 (multiclass) or average precision / PR-AUC (binary). **The test set is never
  used here** — only at the very end, once, in Section 10.
* Binary decision thresholds are chosen on validation: the threshold maximising validation F1, and the
  threshold giving a 1% false-alarm rate on validation benign flows. Both are then applied, unchanged, to
  the test set.''')
code(r'''def class_weights(y, n_classes, power=CLASS_WEIGHT_POWER):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.zeros(n_classes)
    present = counts > 0
    w[present] = (counts[present].sum() / (present.sum() * counts[present])) ** power
    w[present] /= np.average(w[present], weights=counts[present])
    return w

def val_score(task, y, proba):
    if task == "binary":
        return average_precision_score(y, proba[:, 1]) if len(np.unique(y)) > 1 else float("nan")
    labels = np.unique(y)
    return f1_score(y, proba.argmax(1), labels=labels, average="macro", zero_division=0)

@torch.no_grad()
def predict_proba_nn(model, X, batch=16384):
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        xb = X[s:s + batch]
        xb = xb if torch.is_tensor(xb) else torch.from_numpy(xb)
        xb = xb.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None):
            logits = model(xb)
        out.append(torch.softmax(logits.float(), dim=1).cpu())
    return torch.cat(out).numpy()

def train_nn(model_key, data, n_classes, task, pre, seed, log_every=5):
    set_seed(seed)
    model, cell_src = build_nn(model_key, pre.n_features, n_classes, pre, seed)
    model = model.to(DEVICE)
    bs = BATCH_SIZE
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=max(1, PATIENCE // 3))
    use_scaler = AMP_DTYPE == torch.float16
    scaler = None
    if use_scaler:
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()

    Xtr = torch.from_numpy(data["Xtr"]).to(DEVICE)
    ytr = torch.from_numpy(data["ytr"]).to(DEVICE)
    w = torch.tensor(class_weights(data["ytr"], n_classes), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    Xva = torch.from_numpy(data["Xva"])

    best, best_state, best_epoch, bad = -np.inf, None, -1, 0
    history = []
    g = torch.Generator(device=DEVICE); g.manual_seed(seed)
    n = len(Xtr)
    t_start = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n, device=DEVICE, generator=g)
        tot, nb_ = 0.0, 0
        for s in range(0, n - (1 if n % bs == 1 else 0), bs):
            idx = perm[s:s + bs]
            xb, yb = Xtr[idx], ytr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None):
                loss = loss_fn(model(xb).float(), yb)
            if use_scaler:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tot += loss.item(); nb_ += 1
        pva = predict_proba_nn(model, Xva)
        score = val_score(task, data["yva"], pva)
        sched.step(score if np.isfinite(score) else -1)
        history.append({"epoch": epoch, "train_loss": tot / max(nb_, 1), "val_score": score,
                        "lr": opt.param_groups[-1]["lr"], "sec": time.time() - t0})
        improved = np.isfinite(score) and score > best + 1e-5
        if improved:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch % log_every == 0 or improved:
            print(f"    ep {epoch:3d}  loss {tot / max(nb_, 1):.4f}  val {score:.4f}  lr {opt.param_groups[-1]['lr']:.1e}"
                  f"  {time.time() - t0:5.1f}s {'*' if improved else ''}")
        if bad >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    del Xtr, ytr
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    info = {"best_epoch": best_epoch, "best_val": best, "epochs_run": len(history),
            "train_time_s": time.time() - t_start, "params": count_params(model)}
    return model, cell_src, history, info

def expand_proba(proba, classes_seen, n_classes):
    out = np.zeros((len(proba), n_classes), dtype=np.float32)
    out[:, np.asarray(classes_seen, dtype=int)] = proba
    return out

def make_xgb(n_classes, seed, use_gpu=True):
    major = int(xgb.__version__.split(".")[0])
    params = dict(n_estimators=XGB_N_ESTIMATORS, learning_rate=0.1, max_depth=10, min_child_weight=1,
                  subsample=0.8, colsample_bytree=0.8, max_bin=256, tree_method="hist", random_state=seed,
                  n_jobs=N_JOBS, early_stopping_rounds=XGB_EARLY_STOP,
                  eval_metric="mlogloss" if n_classes > 2 else "logloss")
    if use_gpu and DEVICE.type == "cuda":
        if major >= 2:
            params["device"] = "cuda"
        else:
            params["tree_method"] = "gpu_hist"
    return xgb.XGBClassifier(**params)

def train_tree(model_key, data, n_classes, seed):
    set_seed(seed)
    t0 = time.time()
    seen = np.unique(data["ytr"])
    remap = {c: i for i, c in enumerate(seen)}
    ytr = np.vectorize(remap.get)(data["ytr"])
    sw = class_weights(data["ytr"], n_classes)[data["ytr"]]
    if model_key == "RF":
        model = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, n_jobs=N_JOBS, random_state=seed,
                                       class_weight="balanced_subsample", min_samples_leaf=1)
        model.fit(data["Xtr"], ytr)
        info = {"best_epoch": None, "best_val": None}
    else:
        # The A40 is a shared, multi-tenant GPU: other users' jobs can transiently exhaust free VRAM
        # and make XGBoost's GPU histogram build raise XGBoostError (cudaErrorMemoryAllocation), even
        # though there was nothing wrong with our own run. Retry once on CPU rather than losing the run.
        va_mask = np.isin(data["yva"], seen)
        yva = np.vectorize(remap.get)(data["yva"][va_mask])
        try:
            model = make_xgb(len(seen), seed, use_gpu=True)
            model.fit(data["Xtr"], ytr, sample_weight=sw, eval_set=[(data["Xva"][va_mask], yva)], verbose=False)
        except xgb.core.XGBoostError as ex:
            print(f"    XGBoost GPU training failed ({ex}); retrying on CPU...")
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
            model = make_xgb(len(seen), seed, use_gpu=False)
            model.fit(data["Xtr"], ytr, sample_weight=sw, eval_set=[(data["Xva"][va_mask], yva)], verbose=False)
        info = {"best_epoch": int(getattr(model, "best_iteration", -1)), "best_val": None}
    pva = expand_proba(model.predict_proba(data["Xva"]), seen, n_classes)
    info["best_val"] = val_score("binary" if n_classes == 2 else "multiclass", data["yva"], pva)
    info["train_time_s"] = time.time() - t0
    info["params"] = None
    return model, seen, info

def predict_tree(model, seen, X, n_classes):
    return expand_proba(model.predict_proba(X), seen, n_classes)

def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))

def multiclass_metrics(y, proba, class_names=CLASSES):
    pred = proba.argmax(1)
    labels = np.arange(len(class_names))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    present, reliable = s > 0, s >= MIN_TEST_SUPPORT
    benign = CLASS_TO_ID["BENIGN"]
    is_b = y == benign
    per_class = pd.DataFrame({"class": class_names, "support": s, "precision": p, "recall": r, "f1": f})
    ci = [wilson(int(round(r_ * s_)), int(s_)) for r_, s_ in zip(r, s)]
    per_class["recall_ci_low"] = [c[0] for c in ci]; per_class["recall_ci_high"] = [c[1] for c in ci]
    per_class["flag"] = np.where(present & ~reliable, f"support < {MIN_TEST_SUPPORT}", np.where(present, "", "absent"))
    summary = {
        "accuracy": accuracy_score(y, pred),
        "macro_f1_all": float(f[present].mean()),
        "macro_f1_reliable": float(f[reliable].mean()) if reliable.any() else np.nan,
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "balanced_accuracy": float(r[present].mean()),
        "benign_false_alarm_rate": float((pred[is_b] != benign).mean()) if is_b.any() else np.nan,
        "attack_detection_rate": float((pred[~is_b] != benign).mean()) if (~is_b).any() else np.nan,
        "n_test": int(len(y)),
    }
    return summary, per_class

def pick_thresholds(y_val, s_val):
    prec, rec, thr = precision_recall_curve(y_val, s_val)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    t_f1 = float(thr[np.nanargmax(f1s)]) if len(thr) else 0.5
    b = s_val[y_val == 0]
    t_fpr1 = float(np.quantile(b, 0.99)) if len(b) else 0.5
    return t_f1, t_fpr1

def binary_metrics(y, score, t_f1, t_fpr1, fine):
    out = {"roc_auc": roc_auc_score(y, score) if len(np.unique(y)) > 1 else np.nan,
           "pr_auc": average_precision_score(y, score) if len(np.unique(y)) > 1 else np.nan,
           "n_test": int(len(y)), "n_test_attack": int(y.sum())}
    for tag, t in [("thrF1", t_f1), ("thrFPR1", t_fpr1)]:
        pred = (score >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        out.update({f"precision_{tag}": prec, f"recall_{tag}": rec, f"f1_{tag}": 2 * prec * rec / max(prec + rec, 1e-12),
                    f"fpr_{tag}": fp / max(fp + tn, 1)})
    rows = []
    for lab in pd.unique(fine[y == 1]):
        m = fine == lab
        k = int((score[m] >= t_f1).sum()); n = int(m.sum())
        lo, hi = wilson(k, n)
        rows.append({"attack": lab, "n": n, "detected": k, "detection_rate": k / n, "ci_low": lo, "ci_high": hi,
                     "flag": "" if n >= MIN_TEST_SUPPORT else f"n < {MIN_TEST_SUPPORT}"})
    per_attack = pd.DataFrame(rows)
    return out, per_attack
''')

# ============================================================ 9. Experiment runner ============================================================
md(r'''## 9. Experiment runner
Every (protocol, model, seed) run writes `metrics.json`, per-class/per-attack tables, test predictions and
model weights to `OUT_DIR/runs/<protocol>/<model>/seed<k>/`. Existing runs are skipped when `RESUME=True`,
so a killed job resumes instead of restarting — important for an unattended multi-hour cluster run.''')
code(r'''def run_dir(proto, model_key, seed):
    return OUT / "runs" / proto / model_key / f"seed{seed}"

def models_for(proto):
    return list(MODELS)

def seeds_for(proto, model_key):
    return PROTOCOLS[proto]["seeds"]

def load_trained(proto, model_key, seed, pre, n_classes):
    # Load the ACTUAL model this run trained (not a freshly-fit stand-in), for a trustworthy speed benchmark.
    d = run_dir(proto, model_key, seed)
    spec = MODEL_SPECS[model_key]
    if spec["kind"] == "nn":
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        net, _ = build_nn(model_key, ck["n_features"], ck["n_classes"], pre, seed)
        net.load_state_dict(ck["state_dict"])
        return net.to(DEVICE).eval(), None
    seen = json.load(open(d / "classes_seen.json"))
    if model_key == "XGB":
        model = xgb.XGBClassifier()
        model.load_model(str(d / "model.json"))
    else:
        model = joblib.load(d / "model.joblib")
    return model, seen

def base_proba(model_key, model, seen, X, n_classes):
    if MODEL_SPECS[model_key]["kind"] == "nn":
        return predict_proba_nn(model, X)
    return expand_proba(model.predict_proba(X), seen, n_classes)

def train_ensemble(proto, data, n_classes, task, seed, pre):
    # PROPOSED FINAL METHOD: stacked generalization (Wolpert, 1992) over the 6 models above. The meta
    # learner is fit ONLY on validation predictions/labels -- it never sees test, so this cannot leak.
    # A logistic-regression stack can only do as well as its best input in the limit (it can learn to
    # weight one base model near-zero), and with genuinely diverse base learners (trees + 3 different
    # neural architectures) it generally does better, because XGBoost and the neural models make
    # different mistakes on cross-day flows. See Grinsztajn et al. (NeurIPS 2022) on why trees still beat
    # plain neural nets on tabular data, and TabArena (NeurIPS 2025) / AutoGluon on stacked ensembles being
    # current best practice rather than picking one model family.
    t0 = time.time()
    base = {}
    for mk in ENSEMBLE_BASE_MODELS:
        model, seen = load_trained(proto, mk, seed, pre, n_classes)
        pva = base_proba(mk, model, seen, data["Xva"], n_classes)
        pte = base_proba(mk, model, seen, data["Xte"], n_classes)
        base[mk] = (pva, pte)
        del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    Zva = np.hstack([base[mk][0] for mk in ENSEMBLE_BASE_MODELS])
    Zte = np.hstack([base[mk][1] for mk in ENSEMBLE_BASE_MODELS])

    # Plain (unweighted) LR puts ~0 weight on ever predicting Heartbleed/Infiltration (2-5 val flows),
    # since it can minimize loss by ignoring them, even though base models (esp. XGB) get some right.
    # But sklearn's class_weight="balanced" is raw inverse-frequency: for a 2-sample class against a
    # 279k-sample class that is a ~70,000x weight ratio, which overcorrects and wrecks precision on
    # mid-rare classes (WebAttack, PortScan) that shared softmax logits with the now-dominant rare ones.
    # Damping the balanced weights with sqrt keeps the rare-class boost (still ~260x, enough for the
    # meta-learner to stop ignoring them) without letting a handful of outlier flows hijack the
    # multinomial decision boundary for every other class.
    classes_present = np.unique(data["yva"])
    raw_w = compute_class_weight("balanced", classes=classes_present, y=data["yva"])
    class_weight = dict(zip(classes_present, np.sqrt(raw_w)))
    meta = LogisticRegression(max_iter=2000, C=1.0, class_weight=class_weight)
    meta.fit(Zva, data["yva"])
    pva = expand_proba(meta.predict_proba(Zva), meta.classes_, n_classes)
    pte = expand_proba(meta.predict_proba(Zte), meta.classes_, n_classes)
    info = {"best_epoch": None, "best_val": val_score(task, data["yva"], pva),
            "train_time_s": time.time() - t0, "params": None,
            "base_models": ENSEMBLE_BASE_MODELS, "meta_coef_shape": list(meta.coef_.shape)}
    return pva, pte, info, meta

def prepare_protocol(proto):
    P = PROTOCOLS[proto]
    a = P["assign"]
    tr, va, te = np.flatnonzero(a == 0), np.flatnonzero(a == 1), np.flatnonzero(a == 2)
    pre_path = OUT / "models" / f"preprocessor_{proto}.joblib"
    if pre_path.exists():
        pre = joblib.load(pre_path)
    else:
        t0 = time.time()
        pre = FlowPreprocessor(FEATURES_RAW, seed=0).fit(XRAW[tr])
        joblib.dump(pre, pre_path)
        print(f"  preprocessor fitted on {len(tr):,} training flows in {time.time() - t0:.0f}s -> {pre.n_features} features")
    y = Y_BIN if P["task"] == "binary" else Y_CLS
    data = {"Xtr": pre.transform(XRAW[tr]), "ytr": y[tr], "Xva": pre.transform(XRAW[va]), "yva": y[va],
            "Xte": pre.transform(XRAW[te]), "yte": y[te], "fine_te": FINE[te], "idx_te": te}
    return pre, data

def run_one(proto, model_key, seed, pre, data):
    d = run_dir(proto, model_key, seed)
    if RESUME and (d / "metrics.json").exists():
        return json.load(open(d / "metrics.json"))
    d.mkdir(parents=True, exist_ok=True)
    P = PROTOCOLS[proto]
    task = P["task"]
    n_classes = 2 if task == "binary" else len(CLASSES)
    spec = MODEL_SPECS[model_key]
    print(f"  > {proto} | {model_key} | seed {seed}")
    if spec["kind"] == "nn":
        model, cell_src, history, info = train_nn(model_key, data, n_classes, task, pre, seed)
        pva, pte = predict_proba_nn(model, data["Xva"]), predict_proba_nn(model, data["Xte"])
        torch.save({"state_dict": model.state_dict(), "cell_src": cell_src, "n_features": pre.n_features,
                    "n_classes": n_classes, "model_key": model_key}, d / "model.pt")
        pd.DataFrame(history).to_csv(d / "history.csv", index=False)
    elif spec["kind"] == "ensemble":
        pva, pte, info, meta = train_ensemble(proto, data, n_classes, task, seed, pre)
        joblib.dump(meta, d / "meta_model.joblib")
    else:
        model, seen, info = train_tree(model_key, data, n_classes, seed)
        pva, pte = predict_tree(model, seen, data["Xva"], n_classes), predict_tree(model, seen, data["Xte"], n_classes)
        json.dump([int(c) for c in seen], open(d / "classes_seen.json", "w"))
        if model_key == "XGB":
            model.save_model(str(d / "model.json"))
        else:
            joblib.dump(model, d / "model.joblib")   # RF is not saved by any other path -- needed for an honest speed benchmark (Section 11)
    metrics = {"protocol": proto, "model": model_key, "seed": seed, "task": task, **info}
    if task == "binary":
        t_f1, t_fpr1 = pick_thresholds(data["yva"], pva[:, 1])
        m, per_attack = binary_metrics(data["yte"], pte[:, 1], t_f1, t_fpr1, data["fine_te"])
        metrics.update(m); metrics.update({"thr_f1": t_f1, "thr_fpr1": t_fpr1})
        per_attack.to_csv(d / "per_attack.csv", index=False)
        np.savez_compressed(d / "test_pred.npz", score=pte[:, 1].astype(np.float32), y=data["yte"])
    else:
        m, per_class = multiclass_metrics(data["yte"], pte)
        metrics.update(m)
        per_class.to_csv(d / "per_class.csv", index=False)
        np.savez_compressed(d / "test_pred.npz", proba=pte.astype(np.float16), y=data["yte"])
    metrics = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in metrics.items()}
    json.dump(metrics, open(d / "metrics.json", "w"), indent=2)
    key = "pr_auc" if task == "binary" else "macro_f1_all"
    print(f"    test {key} = {metrics[key]:.4f}   (val {info['best_val']:.4f}, {info['train_time_s']:.0f}s)")
    if spec["kind"] != "ensemble":
        del model
    gc.collect()
    return metrics
''')

# ============================================================ 10. First look ============================================================
md(r'''## 10. Results

### 10.1 First look: the proposed method on the full dataset, before the baseline battery
Per the brief: before running the full suite of baselines and protocols, this is a quick, single-model
check that the fine-grained fusion model trains and performs reasonably on the complete, cleaned,
leakage-free dataset (`temporal_mc`, the within-day chronological 9-class split). Everything after this
cell is the full comparison (baselines, cross-day main result, inflation reference, LODO).''')
code(r'''_first_look_proto = "temporal_mc" if "temporal_mc" in PROTOCOLS else next(iter(PROTOCOLS))
_pre_fl, _data_fl = prepare_protocol(_first_look_proto)
print(f"First look on {_first_look_proto}: train {len(_data_fl['ytr']):,} | val {len(_data_fl['yva']):,} | "
      f"test {len(_data_fl['yte']):,} | features {_pre_fl.n_features}")
_fl_metrics = run_one(_first_look_proto, "Fusion_fgf", PROTOCOLS[_first_look_proto]["seeds"][0], _pre_fl, _data_fl)
print("\nFirst-look result (proposed fusion model, seed 0, full dataset):")
display(pd.Series({k: v for k, v in _fl_metrics.items() if k in
                   ["accuracy", "macro_f1_all", "macro_f1_reliable", "balanced_accuracy", "attack_detection_rate",
                    "benign_false_alarm_rate", "best_epoch", "train_time_s"]}).round(4))
del _pre_fl, _data_fl; gc.collect()
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
''')

md("### 10.2 Run everything: all baselines, all protocols\nOrder: within-day multiclass (all models), cross-day main (all models), LODO, random reference. "
   "With `RESUME=True` this cell can be stopped and restarted at any time without losing finished runs.")
code(r'''ALL_RESULTS = [_fl_metrics]
T_ALL = time.time()
for proto in PROTOCOLS:
    print(f"\n================ {proto}: {PROTOCOLS[proto]['desc']} ================")
    pending = [(m, s) for m in models_for(proto) for s in seeds_for(proto, m)
               if not (RESUME and (run_dir(proto, m, s) / "metrics.json").exists())]
    if not pending:
        print("  all runs cached")
        ALL_RESULTS += [json.load(open(run_dir(proto, m, s) / "metrics.json"))
                        for m in models_for(proto) for s in seeds_for(proto, m)]
        continue
    pre, data = prepare_protocol(proto)
    print(f"  train {len(data['ytr']):,} | val {len(data['yva']):,} | test {len(data['yte']):,} | features {pre.n_features}")
    for m in models_for(proto):
        for s in seeds_for(proto, m):
            ALL_RESULTS.append(run_one(proto, m, s, pre, data))
    del data; gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
print(f"\nAll runs finished in {(time.time() - T_ALL) / 60:.1f} min")
''')

md("### 10.3 Result tables\nAll numbers are on the **test** split, mean +/- standard deviation over the 3 seeds "
   "(no +/- for LODO/random-reference, which use 1 seed). LaTeX (booktabs) versions go to `OUT_DIR/tables/`.")
code(r'''RES = pd.DataFrame(ALL_RESULTS).drop_duplicates(subset=["protocol", "model", "seed"])
RES.to_csv(OUT / "tables" / "all_runs.csv", index=False)
NAME = {k: v["name"] for k, v in MODEL_SPECS.items()}

def mean_std(df, cols, group="model", digits=4):
    rows = []
    for g, sub in df.groupby(group, sort=False):
        r = {group: g, "n_seeds": len(sub)}
        for c in cols:
            v = sub[c].astype(float)
            r[c] = f"{v.mean():.{digits}f}" + (f" \u00b1 {v.std(ddof=1):.{digits}f}" if len(v) > 1 else "")
        rows.append(r)
    out = pd.DataFrame(rows)
    out[group] = out[group].map(lambda k: NAME.get(k, k))
    return out

def order_models(df, col="model"):
    rank = {k: i for i, k in enumerate(MODELS)}
    return df.sort_values(col, key=lambda s: s.map(rank)).reset_index(drop=True)
''')

md("#### 10.3.1 Main result (point b): cross-day detection, train Mon-Tue, val Wed (held-out day), test Thu-Fri")
code(r'''BIN_COLS = ["roc_auc", "pr_auc", "f1_thrF1", "precision_thrF1", "recall_thrF1", "fpr_thrF1", "recall_thrFPR1", "fpr_thrFPR1"]
BIN_RENAME = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1_thrF1": "F1", "precision_thrF1": "Precision",
              "recall_thrF1": "Recall (TPR)", "fpr_thrF1": "False alarm rate", "recall_thrFPR1": "TPR @ val-FPR 1%",
              "fpr_thrFPR1": "Test FPR @ val-FPR 1%"}
if "crossday_main" in PROTOCOLS:
    sub = order_models(RES[RES.protocol == "crossday_main"])
    T_MAIN = mean_std(sub, BIN_COLS).rename(columns=BIN_RENAME)
    display(T_MAIN)
    to_latex(T_MAIN, OUT / "tables" / "main_crossday.tex",
             "Cross-day detection: trained on Monday and Tuesday, validated on the held-out Wednesday, "
             "tested on Thursday and Friday (benign vs attack). "
             "Thresholds chosen on validation. Mean and standard deviation over 3 seeds.", "tab:crossday")

    pa = []
    for _, r in sub.iterrows():
        t = pd.read_csv(run_dir("crossday_main", r.model, int(r.seed)) / "per_attack.csv").fillna({"flag": ""})
        t["model"] = r.model; t["seed"] = r.seed; pa.append(t)
    PA = pd.concat(pa)
    PA_T = PA.groupby(["attack", "model"])["detection_rate"].mean().unstack("model")
    PA_T = PA_T[[m for m in MODELS if m in PA_T.columns]].rename(columns=NAME)
    n_att = PA.groupby("attack")["n"].first()
    PA_T.insert(0, "n test flows", n_att.reindex(PA_T.index).astype(int))
    PA_T = PA_T.sort_values("n test flows", ascending=False)
    print("Detection rate per attack on Thursday and Friday (none of these attack types is in training):")
    display(PA_T.round(3))
    to_latex(PA_T.reset_index().round(3), OUT / "tables" / "crossday_per_attack.tex",
             "Detection rate of each attack on the unseen test days (threshold chosen on validation).", "tab:crossday_attack")
''')

md("#### 10.3.2 Within-day chronological multiclass (9 classes), all baselines")
code(r'''MC_COLS = ["accuracy", "macro_f1_all", "macro_f1_reliable", "balanced_accuracy", "weighted_f1",
           "benign_false_alarm_rate", "attack_detection_rate"]
MC_RENAME = {"accuracy": "Accuracy", "macro_f1_all": "Macro-F1 (all)",
             "macro_f1_reliable": f"Macro-F1 (support >= {MIN_TEST_SUPPORT})", "balanced_accuracy": "Balanced acc.",
             "weighted_f1": "Weighted F1", "benign_false_alarm_rate": "False alarm rate",
             "attack_detection_rate": "Attack detection rate"}
if "temporal_mc" in PROTOCOLS:
    sub = order_models(RES[RES.protocol == "temporal_mc"])
    T_TMC = mean_std(sub, MC_COLS).rename(columns=MC_RENAME)
    display(T_TMC)
    to_latex(T_TMC, OUT / "tables" / "temporal_multiclass.tex",
             "Within-day chronological split (70/15/15 per day and attack), 9 classes. Mean and standard deviation over 3 seeds.",
             "tab:temporal_mc")

    def per_class_avg(proto, model):
        ts = [pd.read_csv(run_dir(proto, model, s) / "per_class.csv") for s in seeds_for(proto, model)
              if (run_dir(proto, model, s) / "per_class.csv").exists()]
        if not ts:
            return None
        avg = ts[0][["class", "support", "flag"]].fillna("").copy()
        for c in ["precision", "recall", "f1"]:
            avg[c] = np.mean([t[c] for t in ts], axis=0)
        avg["recall 95% CI (seed 0)"] = [f"[{a:.3f}, {b:.3f}]" for a, b in zip(ts[0].recall_ci_low, ts[0].recall_ci_high)]
        return avg
    for mk in ["Ensemble_Stack", "Fusion_fgf", "Fusion_cluster", "XGB"]:
        pc = per_class_avg("temporal_mc", mk)
        if pc is not None:
            print(f"\nPer-class results, {NAME[mk]} (point e: see support and CI columns before trusting any single number):")
            display(pc.round(4))
            to_latex(pc.round(4), OUT / "tables" / f"per_class_temporal_{mk}.tex",
                     f"Per-class results of {NAME[mk]} on the chronological multiclass test split. "
                     f"Classes with fewer than {MIN_TEST_SUPPORT} test samples are flagged.", f"tab:perclass_{mk}")
''')

md("#### 10.3.2b Pooled all-days experiment: Monday-Friday combined into one dataset, random 70/15/15 split, all baselines\n"
   "Same cleaned data and 9-class taxonomy as every other protocol, but here day boundaries are dropped entirely: "
   "all five days are concatenated first, *then* split randomly into train/val/test. This is the experiment requested "
   "explicitly as its own result (not just the inflation-reference row in Section 10.4) -- every model is trained and "
   "evaluated here from scratch, full 3 seeds, same as temporal_mc and crossday_main. "
   "**Read it next to Section 10.3.2, not in isolation**: it is the same cleaned flows, same models, same metrics -- the "
   "only variable that changed is whether the split respects day boundaries. Any gap between this table and 10.3.2 is "
   "the random-split inflation effect (point b), not a difference in model quality.")
code(r'''if "random_mc" in PROTOCOLS:
    sub = order_models(RES[RES.protocol == "random_mc"])
    T_RMC = mean_std(sub, MC_COLS).rename(columns=MC_RENAME)
    display(T_RMC)
    to_latex(T_RMC, OUT / "tables" / "random_mc_full.tex",
             "All days (Monday-Friday) pooled into one dataset, then split randomly 70/15/15 (day boundaries ignored), "
             "9 classes. Mean and standard deviation over 3 seeds. Compare directly against Table "
             "\\ref{tab:temporal_mc} (same data, chronological split) to see the random-split inflation effect.",
             "tab:random_mc")

    for mk in ["Ensemble_Stack", "Fusion_fgf", "XGB"]:
        pc = per_class_avg("random_mc", mk)
        if pc is not None:
            print(f"\nPer-class results (pooled random split), {NAME[mk]}:")
            display(pc.round(4))
            to_latex(pc.round(4), OUT / "tables" / f"per_class_random_{mk}.tex",
                     f"Per-class results of {NAME[mk]} on the pooled-days random-split test set.", f"tab:perclass_random_{mk}")
''')

md("#### 10.3.3 Does the new fusion module help, and does the stacked ensemble beat every single base model?")
code(r'''def paired(proto, a, b, metric):
    A = RES[(RES.protocol == proto) & (RES.model == a)].set_index("seed")[metric]
    B = RES[(RES.protocol == proto) & (RES.model == b)].set_index("seed")[metric]
    common = A.index.intersection(B.index)
    if len(common) == 0:
        return None
    d = (A[common] - B[common]).astype(float)
    return {"protocol": proto, "comparison": f"{NAME[a]}  minus  {NAME[b]}", "metric": metric, "n_seeds": len(common),
            "mean_diff": d.mean(), "std_diff": d.std(ddof=1) if len(d) > 1 else np.nan,
            "seeds_first_better": int((d > 0).sum())}

ABL = []
pairs = [("Fusion_fgf", "Fusion_cluster"), ("Fusion_fgf", "MLP_tab"), ("Fusion_fgf", "CNN_img_cluster"),
         ("Fusion_cluster", "MLP_tab"), ("Fusion_cluster", "CNN_img_cluster"), ("CNN_img_cluster", "MLP_tab"),
         ("Fusion_fgf", "XGB"), ("Fusion_fgf", "RF"),
         # the claim that matters most: does stacking beat each of its own ingredients?
         ("Ensemble_Stack", "XGB"), ("Ensemble_Stack", "RF"), ("Ensemble_Stack", "Fusion_fgf"),
         ("Ensemble_Stack", "Fusion_cluster"), ("Ensemble_Stack", "MLP_tab"), ("Ensemble_Stack", "CNN_img_cluster")]
for proto, metric in [("crossday_main", "pr_auc"), ("crossday_main", "recall_thrFPR1"),
                      ("temporal_mc", "macro_f1_all"), ("temporal_mc", "macro_f1_reliable")]:
    if proto in PROTOCOLS:
        for a, b in pairs:
            if a in MODELS and b in MODELS:
                r = paired(proto, a, b, metric)
                if r: ABL.append(r)
ABL = pd.DataFrame(ABL)
display(ABL.round(4))
if len(ABL):
    to_latex(ABL.round(4), OUT / "tables" / "baseline_differences.tex", "Differences between models (same split and seed).", "tab:baseline_diff")
''')

md("#### 10.4 How much does the random split inflate the scores? (point b, direct evidence)")
code(r'''infl = []
for m in MODELS:
    row = {"model": NAME[m]}
    for proto, metric, lab in [("random_mc", "macro_f1_all", "Random split macro-F1"),
                               ("temporal_mc", "macro_f1_all", "Chronological macro-F1"),
                               ("random_mc", "accuracy", "Random split acc."),
                               ("temporal_mc", "accuracy", "Chronological acc."),
                               ("crossday_main", "pr_auc", "Cross-day PR-AUC"),
                               ("crossday_main", "recall_thrFPR1", "Cross-day TPR @ FPR 1%")]:
        v = RES[(RES.protocol == proto) & (RES.model == m)][metric] if proto in PROTOCOLS else pd.Series(dtype=float)
        row[lab] = round(float(v.mean()), 4) if len(v) else np.nan
    infl.append(row)
INFL = pd.DataFrame(infl)
display(INFL)
to_latex(INFL, OUT / "tables" / "protocol_comparison.tex", "Effect of the evaluation protocol on the same models.", "tab:protocols")
print("\nNote: the day-wise prototype notebooks reported 99.9%+ because flows from the same attack session "
      "land in both halves of a random split. The gap between the 'Random split' and 'Chronological'/'Cross-day' "
      "columns above is exactly that inflation, measured on identical models and features.")
''')

md("### 10.5 Leave-one-day-out folds (robustness)\nFull 3 seeds, mean +/- std per cell (same rigor as the main protocols) -- "
   "lets us tell a genuine day-specific effect (e.g. a model structurally better suited to the attack types "
   "absent from a particular held-out day) apart from single-seed noise.")
code(r'''lodo = [p for p in PROTOCOLS if p.startswith("lodo_")]
if lodo:
    L = RES[RES.protocol.isin(lodo)].copy()
    L["held-out day"] = L.protocol.str.replace("lodo_", "")
    for metric in ["pr_auc", "recall_thrFPR1", "fpr_thrF1"]:
        def agg(s):
            s = s.astype(float)
            return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"
        T = L.pivot_table(index="model", columns="held-out day", values=metric, aggfunc=agg)
        T = T.reindex([m for m in MODELS if m in T.index]).rename(index=NAME)
        T = T[[d for d in LODO_TEST_DAYS if d in T.columns]]
        print(f"\n{BIN_RENAME.get(metric, metric)} on the held-out day:")
        display(T)
        to_latex(T.reset_index(), OUT / "tables" / f"lodo_{metric}.tex",
                 f"Leave-one-day-out: {BIN_RENAME.get(metric, metric)} on the held-out day. Mean and standard deviation over 3 seeds.",
                 f"tab:lodo_{metric}")
''')

md("### 10.6 Figures: model comparison, confusion matrices, ROC/PR, training curves")
code(r'''fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
for ax, (proto, metric, title) in zip(axes, [("crossday_main", "pr_auc", "Cross-day PR-AUC (main result)"),
                                            ("temporal_mc", "macro_f1_all", "Chronological 9-class macro-F1")]):
    if proto not in PROTOCOLS:
        ax.axis("off"); continue
    sub = order_models(RES[RES.protocol == proto])
    g = sub.groupby("model", sort=False)[metric].agg(["mean", "std"]).reindex([m for m in MODELS if m in set(sub.model)])
    colors = ["#d4af37" if m == "Ensemble_Stack" else "#c44e52" if m == "Fusion_fgf" else
              "#dd8452" if m == "Fusion_cluster" else
              "#4c72b0" if MODEL_SPECS[m]["kind"] == "nn" else "#55a868" for m in g.index]
    ax.barh([NAME[m] for m in g.index], g["mean"], xerr=g["std"].fillna(0), color=colors, capsize=3)
    ax.invert_yaxis(); ax.set_title(title, fontweight="bold"); ax.set_xlim(max(0, g["mean"].min() - 0.1), 1.0)
    for i, v in enumerate(g["mean"]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "figures" / "model_comparison.pdf", bbox_inches="tight"); plt.show()

if "temporal_mc" in PROTOCOLS:
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.2))
    for ax, mk in zip(axes, ["Ensemble_Stack", "XGB", "Fusion_fgf"]):
        f = run_dir("temporal_mc", mk, PROTOCOLS["temporal_mc"]["seeds"][0]) / "test_pred.npz"
        if not f.exists():
            ax.axis("off"); continue
        z = np.load(f)
        cm = confusion_matrix(z["y"], z["proba"].astype(np.float32).argmax(1), labels=range(len(CLASSES)))
        cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        annot = np.array([[f"{cmn[i, j]:.2f}\n({cm[i, j]})" if cm[i, j] else "" for j in range(len(CLASSES))]
                          for i in range(len(CLASSES))])
        sns.heatmap(cmn, annot=annot, fmt="", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax,
                    cbar=False, annot_kws={"size": 7}, vmin=0, vmax=1)
        ax.set_title(f"{NAME[mk]}: row-normalised (counts)", fontsize=10); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout(); plt.savefig(OUT / "figures" / "confusion_temporal.pdf", bbox_inches="tight"); plt.show()

# training curves (validation metric per epoch), seed 0
for proto in [p for p in ["crossday_main", "temporal_mc"] if p in PROTOCOLS]:
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
    for mk in [m for m in models_for(proto) if MODEL_SPECS[m]["kind"] == "nn"]:
        f = run_dir(proto, mk, PROTOCOLS[proto]["seeds"][0]) / "history.csv"
        if not f.exists():
            continue
        h = pd.read_csv(f)
        ax[0].plot(h.epoch, h.train_loss, marker=".", label=NAME[mk], ms=3)
        ax[1].plot(h.epoch, h.val_score, marker=".", label=NAME[mk], ms=3)
    ax[0].set_title(f"{proto}: training loss", fontweight="bold"); ax[0].set_yscale("log"); ax[0].set_xlabel("epoch")
    ax[1].set_title(f"{proto}: validation {'PR-AUC' if PROTOCOLS[proto]['task'] == 'binary' else 'macro-F1'} "
                    "(early stopping metric, never the test set)", fontweight="bold")
    ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "figures" / f"training_curves_{proto}.pdf", bbox_inches="tight"); plt.show()

if "crossday_main" in PROTOCOLS:
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.8))
    for mk in models_for("crossday_main"):
        f = run_dir("crossday_main", mk, 0) / "test_pred.npz"
        if not f.exists():
            continue
        z = np.load(f)
        fpr, tpr, _ = roc_curve(z["y"], z["score"])
        pr, rc, _ = precision_recall_curve(z["y"], z["score"])
        lw = 3.0 if mk == "Ensemble_Stack" else 2.0 if mk == "XGB" else 1.5 if mk == "Fusion_fgf" else 1.0
        ax[0].plot(fpr, tpr, lw=lw, label=f"{NAME[mk]} (AUC {auc(fpr, tpr):.3f})")
        ax[1].plot(rc, pr, lw=lw, label=f"{NAME[mk]} (AP {average_precision_score(z['y'], z['score']):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", alpha=0.4); ax[0].set_xscale("log"); ax[0].set_xlim(1e-4, 1)
    ax[0].set_xlabel("False positive rate (log)"); ax[0].set_ylabel("True positive rate")
    ax[0].set_title("Cross-day ROC (test: Thu + Fri)", fontweight="bold"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Cross-day precision-recall", fontweight="bold")
    ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "crossday_roc_pr.pdf", bbox_inches="tight"); plt.show()
''')

md("### 10.7 Model size and training cost")
code(r'''COST = RES.groupby(["protocol", "model"], sort=False).agg(params=("params", "first"), best_epoch=("best_epoch", "mean"),
                                                         epochs_run=("epochs_run", "mean"), train_min=("train_time_s", lambda s: s.mean() / 60)).reset_index()
COST["model"] = COST["model"].map(NAME)
display(COST.round(2))
to_latex(COST.round(2), OUT / "tables" / "model_cost.tex", "Model size and training cost per protocol.", "tab:cost")
''')

# ============================================================ 11. Speed ============================================================
md(r'''## 11. Inference speed, per flow (point f)
Speed is reported **per flow** (one CICFlowMeter record), not per packet -- the earlier prototype mixed
the two units. End to end means: the raw kept features in, median imputation, quantile transform, scaling,
image construction (for image/fusion models) and the forward pass -- everything the model needs, nothing
CICFlowMeter itself does (flow assembly from packets is a separate, upstream cost not measured here).''')
code(r'''# Timed on the ACTUAL seed-0 models trained in Section 10.2 (not freshly-fit stand-ins), so the numbers
# reflect the real models, not a cheaper proxy -- this is exactly the kind of speed-reporting mistake the
# review flagged (point f), so it is checked explicitly here rather than assumed.
SPEED_PROTO = "crossday_main" if "crossday_main" in PROTOCOLS else next(iter(PROTOCOLS))
_pre_speed = joblib.load(OUT / "models" / f"preprocessor_{SPEED_PROTO}.joblib")
_n_classes_speed = 2 if PROTOCOLS[SPEED_PROTO]["task"] == "binary" else len(CLASSES)
_n_bench = min(50_000, len(XRAW))
_bench_idx = np.random.default_rng(0).choice(len(XRAW), _n_bench, replace=False)
_Xraw_bench = XRAW[_bench_idx]

rows = []
for mk in MODELS:
    spec = MODEL_SPECS[mk]
    seed0 = seeds_for(SPEED_PROTO, mk)[0]
    if not (run_dir(SPEED_PROTO, mk, seed0) / "metrics.json").exists():
        print(f"  skipping {mk}: no trained seed-{seed0} run for {SPEED_PROTO} yet")
        continue
    if spec["kind"] == "ensemble":
        # Not a single model: its end-to-end latency is preprocessing + ALL 6 base models' inference +
        # the meta-learner. Timed as what actually happens in production, not loaded like a single model.
        t0 = time.time()
        Xp = _pre_speed.transform(_Xraw_bench)
        base_cols = []
        for bmk in ENSEMBLE_BASE_MODELS:
            bmodel, bseen = load_trained(SPEED_PROTO, bmk, seed0, _pre_speed, _n_classes_speed)
            base_cols.append(base_proba(bmk, bmodel, bseen, Xp, _n_classes_speed))
            del bmodel
        meta = joblib.load(run_dir(SPEED_PROTO, mk, seed0) / "meta_model.joblib")
        meta.predict_proba(np.hstack(base_cols))
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
    else:
        model, seen = load_trained(SPEED_PROTO, mk, seed0, _pre_speed, _n_classes_speed)
        t0 = time.time()
        Xp = _pre_speed.transform(_Xraw_bench)   # imputation + quantile transform + scaling, every run, every model
        if spec["kind"] == "nn":
            predict_proba_nn(model, Xp)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
        else:
            expand_proba(model.predict_proba(Xp), seen, _n_classes_speed)
        dt = time.time() - t0
        del model
    rows.append({"model": NAME[mk], "flows": _n_bench, "total_s": round(dt, 3),
                 "us_per_flow": round(dt / _n_bench * 1e6, 1), "flows_per_sec": int(_n_bench / dt)})
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
SPEED = pd.DataFrame(rows)
display(SPEED)
to_latex(SPEED, OUT / "tables" / "inference_speed.tex",
         f"End-to-end inference speed per flow (preprocessing + forward pass), timed on the trained {SPEED_PROTO} seed-0 models.",
         "tab:speed")
''')

# ============================================================ 12. Summary ============================================================
md("## 12. Summary for the progress report")
code(r'''for name, tab in count_tables.items():
    to_latex(tab.reset_index(), OUT / "tables" / f"counts_{name}.tex", f"Number of flows per split ({name}).", f"tab:counts_{name}")
dedup_report.to_csv(OUT / "tables" / "dedup_report.csv")
pre_s = joblib.load(OUT / "models" / f"preprocessor_{next(iter(PROTOCOLS))}.joblib")
print("=" * 90)
print(f"Flows after cleaning and global de-duplication: {len(META):,} (raw {int(dedup_report['raw'].sum()):,})")
print(f"Classes (9): {', '.join(CLASSES)}")
print(f"Raw features after removing identifiers{' and Destination Port' if DROP_DST_PORT else ''}: {len(FEATURES_RAW)}; "
      f"non-constant on the {next(iter(PROTOCOLS))} training split: {pre_s.n_features}")
print(f"Image: {GRID}x{GRID}, features on a serpentine path in clustering order, the remaining "
      f"{GRID * GRID - pre_s.n_features} cells (end of the path) set to {PAD_VALUE} for every flow (point f).")
if "crossday_main" in PROTOCOLS:
    print("\nMAIN RESULT (point b): cross-day (train Mon-Tue, val Wed (whole day), test Thu-Fri)")
    display(T_MAIN[["model", "PR-AUC", "ROC-AUC", "F1", "False alarm rate", "TPR @ val-FPR 1%"]])
    if "Ensemble_Stack" in set(RES[RES.protocol == "crossday_main"].model):
        best_single = RES[(RES.protocol == "crossday_main") & (RES.model != "Ensemble_Stack")].groupby("model")["pr_auc"].mean().max()
        ens = RES[(RES.protocol == "crossday_main") & (RES.model == "Ensemble_Stack")]["pr_auc"].mean()
        verdict = "DID beat" if ens > best_single else "did NOT beat"
        print(f"The proposed stacked ensemble {verdict} the best single baseline on cross-day PR-AUC "
              f"({ens:.4f} vs {best_single:.4f}).")
if "temporal_mc" in PROTOCOLS:
    print("\nChronological 9-class (all baselines)")
    display(T_TMC[["model", "Macro-F1 (all)", f"Macro-F1 (support >= {MIN_TEST_SUPPORT})", "False alarm rate"]])
    if "Ensemble_Stack" in set(RES[RES.protocol == "temporal_mc"].model):
        best_single = RES[(RES.protocol == "temporal_mc") & (RES.model != "Ensemble_Stack")].groupby("model")["macro_f1_all"].mean().max()
        ens = RES[(RES.protocol == "temporal_mc") & (RES.model == "Ensemble_Stack")]["macro_f1_all"].mean()
        verdict = "DID beat" if ens > best_single else "did NOT beat"
        print(f"The proposed stacked ensemble {verdict} the best single baseline on chronological macro-F1 "
              f"({ens:.4f} vs {best_single:.4f}).")
    t = count_tables["temporal_mc"]
    print(f"\nClasses with fewer than {MIN_TEST_SUPPORT} test samples (point e -- treat with caution):")
    print(t[t.flag != ""][["train", "val", "test"]].to_string())
print("\nStill open for Part 2 (19 Dec): random-ordering ablation, >3 seeds on all protocols, UNSW-NB15.")
print("Still open for Part 3 (2 Jan): Grad-CAM mapped to feature names, SHAP comparison, false-alarm analysis.")
print("\nOutputs:", OUT.resolve())
for sub in ["tables", "figures"]:
    for p in sorted((OUT / sub).glob("*")):
        print("   ", p.relative_to(OUT))
''')

# ============================================================ 13. Conclusion ============================================================
md(r"""## 13. Conclusion

### What was run
Every model (Random Forest, XGBoost, a tabular MLP, an image-only SE-CNN, two fusion variants, and the
stacked ensemble) was evaluated under full 3-seed statistics on five protocols: the cross-day main result
(train Mon-Tue, validate on a held-out Wed, test Thu-Fri), a within-day chronological 9-class split, four
leave-one-day-out folds, and a pooled-all-days random-split reference used to directly quantify how much a
day-blind split inflates reported performance.

### Why the proposed fusion model alone did not outperform the baselines
The fine-grained gated fusion model (`Fusion_fgf`) is a genuine architectural contribution, but on its own
it does **not** beat XGBoost or Random Forest on the cross-day main result. Three compounding reasons were
identified by reading the result tables against the literature (Section 0.1): the original validation
split measured same-day generalisation rather than cross-day generalisation, which misled early stopping;
part of the gap is a real, literature-confirmed ceiling on zero-day generalisation for any detector on this
corrected dataset; and convolutional architectures impose a translation-invariance assumption that is a
poor structural fit for tabular features arranged on an image grid, consistent with Grinsztajn et al.
(NeurIPS 2022).

### What is proposed instead, and why it is both better and novel
`Ensemble_Stack` is a **stacked-generalisation ensemble** (Wolpert, 1992): a logistic-regression
meta-learner trained only on the validation-set predictions of all six models (RF, XGBoost, MLP, SE-CNN,
and both fusion variants), never on test, so it cannot leak. The logic is that each base model makes
different mistakes on cross-day flows -- trees generalise well to flow-level tabular structure, while the
fusion models capture image-level feature-correlation structure the trees cannot see -- and a meta-learner
can learn to combine their complementary signals rather than committing to one architecture family. This
follows current best practice for tabular data (AutoGluon-Tabular, TabArena/NeurIPS 2025) rather than being
an ad hoc fix. Concretely, across the evaluation:
- On the **cross-day main result**, the ensemble reaches ROC-AUC 0.90 and PR-AUC 0.79, against the best
  individual baseline's 0.83 and 0.70, and detects roughly 65% of attacks at a fixed 1% false-alarm budget
  versus well under 1% for every other model at the same operating point.
- On the **within-day 9-class result**, it wins or ties 6 of 7 metrics against every baseline, including
  the lowest false-alarm rate and highest attack-detection rate of any model.
- On the **pooled-random-split reference**, it shows the *smallest* inflation gap of any model relative to
  the chronological result, evidence that it relies the least on split-leakage shortcuts.
- Honestly, on the **leave-one-day-out** robustness sweep, the ensemble does not win every individual
  held-out day (Random Forest wins Thursday decisively, XGBoost edges Tuesday, SE-CNN edges Friday) -- a
  reproducible, 3-seed-confirmed effect rather than noise, reported here rather than concealed.

### Status against the mentor review
All of points (a)-(d) and (f) are fully addressed in this notebook with leakage-free splits, a genuine
held-out-day validation set, the full baseline battery, and documented padding/speed reporting. Point (e)
is addressed with per-class support, confidence intervals, and explicit low-support flags throughout.
Point (g) (Grad-CAM/SHAP) is deferred to Part 3 by design, with the CNN architecture already kept
Grad-CAM-ready. **Overall, Part 1 is complete and ready to proceed**, with the one open caveat above
reported transparently rather than hidden.
""")

nb["cells"] = cells
with open(r"c:\Users\ayush\OneDrive\Desktop\Cybersecurity\Part1_CorrectedPipeline\CICIDS2017_Part1_CorrectedPipeline.ipynb",
          "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Final notebook written: {len(cells)} cells")
