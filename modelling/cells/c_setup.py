# ============ SETUP: data, labels, folds, metrics ============
import os, gc, time, warnings, textwrap
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import (precision_recall_fscore_support, average_precision_score,
                             roc_auc_score, precision_recall_curve, confusion_matrix)

QUICK = os.environ.get("QUICK") == "1"
SEED = 7
THREADS = 10                      # fixed thread count (reproducible results, leaves 2 threads free on a 12-thread laptop)
import random, zlib
rng = np.random.default_rng(SEED)
def reseed(*key):
    """Re-seed EVERY random source from a stable key, so each model/fold/feature-set run gives the same result
    regardless of what ran before it (no dependence on a shared random stream)."""
    global rng
    s = (SEED * 1_000_003 + zlib.crc32("|".join(map(str, key)).encode())) % (2 ** 31)
    rng = np.random.default_rng(s); random.seed(s); np.random.seed(s)
    try:
        import torch; torch.manual_seed(s)
    except ImportError: pass
os.makedirs("figures", exist_ok=True)

CSV = "research_dataset_2min.csv"
# Channel selection uses ONLY the Anomaly events that happened before the 2007 holdout (labels.csv):
# events id_1, id_2, id_5 -> channels 43/44/45 and id_8 -> channels 31/32/33. The 2007 event (channels 19/20/21)
# is NOT used, so the holdout year plays no part in choosing the channels.
CHANNELS = ["channel_45", "channel_43", "channel_44", "channel_33", "channel_31", "channel_32"]
LEAKY = ["channel_44", "channel_32"]               # on only during Anomalies (found in the leakage test)
FEATURE_SETS = {"all_6": CHANNELS, "without_44_32": [c for c in CHANNELS if c not in LEAKY]}
FS_NAMES = list(FEATURE_SETS)

df = pd.read_csv(CSV, parse_dates=["timestamp"])
assert len(df) == 2_106_000 and df[CHANNELS].isin([0, 1]).all().all() and not df.isna().any().any()
y_sub = df["anomaly_class"].to_numpy()
y_abn = np.isin(y_sub, [1, 3]).astype(np.int8)
TS = df["timestamp"].to_numpy()
DAY = 720

# events: contiguous runs and day-merged episodes
chg = np.flatnonzero(np.diff(y_sub, prepend=-1) != 0)
ends = np.append(chg[1:], len(y_sub))
runs = pd.DataFrame({"start": chg, "end": ends, "cls": y_sub[chg]})
runs = runs[runs.cls != 0].reset_index(drop=True)
ep_id = (runs.start - runs.end.shift(fill_value=-10 * DAY) > DAY).cumsum()
episodes = runs.groupby(ep_id).agg(start=("start", "min"), end=("end", "max"), has_anomaly=("cls", lambda c: (c == 1).any()))

# forward-chaining folds with a 1-day purge gap
FOLD_DEFS = [("Fold 1 (dev)", "2001-01-15", "2001-01-16", "2004-12-20"),
             ("Fold 2 (dev)", "2004-12-20", "2004-12-21", "2007-01-01"),
             ("Fold 3 (HOLDOUT)", "2006-12-31", "2007-01-01", None)]
def _idx(ts): return int(np.searchsorted(TS, np.datetime64(ts))) if ts else len(TS)
# Each fold's training period is split in time: the first 85% is used to FIT the model, then a 1-day gap,
# then the last stretch is a VALIDATION period used only to choose the alarm threshold (never the test data).
FOLDS = []
for name, tr_cut, te_start, te_stop in FOLD_DEFS:
    a, b, c = _idx(tr_cut), _idx(te_start), _idx(te_stop)
    test = np.arange(b, c)
    if QUICK: test = test[::20]
    assert (y_sub[a:b] == 0).all()
    fit_end = int(a * 0.85)
    FOLDS.append({"name": name, "train": np.arange(0, fit_end), "val": np.arange(fit_end + DAY, a), "test": test})
def count_in(rows, which):
    r = runs[(runs.start >= rows[0]) & (runs.start <= rows[-1])]
    return int((r.cls == which).sum())

CFG = dict(
    window=20, threshold=0.5,
    bilstm_units=(32, 16), bilstm_epochs=1 if QUICK else 15, bilstm_batch=512, bilstm_normal=20_000 if QUICK else 150_000,
    xgb_trees=30 if QUICK else 50, xgb_depth=1, xgb_lr=0.1, xgb_mcw=500,   # shallow + regularised: chosen on dev folds 1-2 only (depth 6 / 300 trees overfit)
     xgb_normal=50_000 if QUICK else 400_000,
    ae_dims=(64, 32, 16), ae_epochs=1 if QUICK else 8, ae_normal=50_000 if QUICK else 300_000,
    rf_trees=30 if QUICK else 150, rf_depth=4, rf_leaf=200, rf_normal=50_000 if QUICK else 150_000,
)

RESULTS, PREDICTIONS, EXTRA, THR = {}, {}, {}, {}
def thr_of(model, fold_name, fs): return THR.get((model, fold_name, fs), CFG["threshold"])
def pick_threshold(y_val, s_val):
    """Alarm threshold is fixed at 0.5. (A threshold chosen on a validation period was tried and rejected: the validation
    scores are saturated, so it gave thresholds near 0 or 1 and collapsed recall. Threshold-free metrics (PR-AUC, ROC-AUC)
    are therefore the headline; F1 at 0.5 and the best possible F1 ('f1_oracle', an upper bound) are reported as well.)"""
    return CFG["threshold"], "fixed 0.5"
def evaluate_fold(model, fold_name, fs, rows, score, val_score=None):
    """Score one model on one fold. Metrics that cannot be computed are NaN, never 0."""
    y, s = y_abn[rows], y_sub[rows]
    score = np.asarray(score, dtype=np.float32)
    vrows = next(f_["val"] for f_ in FOLDS if f_["name"] == fold_name)
    thr, thr_src = pick_threshold(y_abn[vrows], np.asarray(val_score, dtype=np.float32)) if val_score is not None else (CFG["threshold"], "default 0.5")
    THR[(model, fold_name, fs)] = thr
    pred = (score >= thr).astype(int)
    pred05 = (score >= CFG["threshold"]).astype(int)
    f1_05 = precision_recall_fscore_support(y, pred05, average="binary", zero_division=0)[2]
    keep = s != 3                                   # Anomaly vs Normal only: Communication Gap rows removed
    anom_ok = (s[keep] == 1).any() and (s[keep] == 0).any()
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    both = 0 < y.sum() < len(y)
    if both:
        pc, rc, _ = precision_recall_curve(y, score)
        f_oracle = float(np.max(2 * pc * rc / np.maximum(pc + rc, 1e-12)))
    out = dict(model=model, fold=fold_name, features=fs, precision=p, recall=r, f1=f,
               pr_auc=average_precision_score(y, score) if both else np.nan,
               roc_auc=roc_auc_score(y, score) if both else np.nan,
               f1_oracle=f_oracle if both else np.nan, threshold=thr, threshold_source=thr_src, f1_at_0_5=f1_05,
               pr_auc_anomaly_only=average_precision_score(y[keep], score[keep]) if anom_ok else np.nan,
               roc_auc_anomaly_only=roc_auc_score(y[keep], score[keep]) if anom_ok else np.nan,
               recall_anomaly=pred[s == 1].mean() if (s == 1).any() else np.nan,
               recall_commgap=pred[s == 3].mean() if (s == 3).any() else np.nan,
               false_alarm_rate=pred[s == 0].mean(),
               n_anomaly_events=count_in(rows, 1), n_commgap_events=count_in(rows, 3))
    RESULTS[(model, fold_name, fs)] = out
    PREDICTIONS[(model, fold_name, fs)] = (rows, score)
    return out

print("rows %d | abnormal %.2f%% | runs %d | QUICK=%s" % (len(df), 100 * y_abn.mean(), len(runs), QUICK))
for f in FOLDS:
    print("%-17s train %8d rows | test %8d rows | abnormal in test %.2f%%" % (f["name"], len(f["train"]), len(f["test"]), 100 * y_abn[f["test"]].mean()))
