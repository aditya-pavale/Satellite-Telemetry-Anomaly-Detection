# Re-runs Models 2-5 of the corrected six-channel run from the cell sources in running_codes/fixed_run.
# Put research_dataset_2min.csv (or a link to it) in the working directory, then: MPLBACKEND=Agg python3 01_rerun_corrected_models.py
# Writes rerun.pkl with RESULTS, PREDICTIONS (scores per row) and EXTRA. Compare RESULTS with fixed_run/model_results.csv.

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
# ============ HELPERS: features, samplers, autoencoder, plots, pipeline diagrams ============
import torch, torch.nn as nn
torch.set_num_threads(THREADS); torch.manual_seed(SEED)
try: torch.use_deterministic_algorithms(True, warn_only=True)
except Exception: pass

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREY, GREEN = "#2a78d6", "#eb6834", "#a8a7a2", "#0e8a5f"
FS_COLOR = {"all_6": INK, "without_44_32": GREEN}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

# ---------- engineered features (all causal: only past rows are used) ----------
FEAT = {}
def get_feats(fs):
    if fs in FEAT: return FEAT[fs]
    cols = FEATURE_SETS[fs]
    A = df[cols].to_numpy(np.float32); n, m = A.shape
    D = pd.DataFrame(A)
    blocks, names = [A], [f"{c}|raw" for c in cols]
    for k in (1, 2, 5, 10):
        L = np.zeros_like(A); L[k:] = A[:-k]; blocks.append(L); names += [f"{c}|lag{k}" for c in cols]
    for w in (5, 30, 180):
        blocks.append(D.rolling(w, min_periods=1).mean().to_numpy(np.float32)); names += [f"{c}|mean{w}" for c in cols]
    for w in (30, 180):
        blocks.append(D.rolling(w, min_periods=1).max().to_numpy(np.float32)); names += [f"{c}|max{w}" for c in cols]
    R = np.zeros_like(A)
    for j in range(m):                                   # time spent in the current state
        a = A[:, j]; ch = np.r_[True, a[1:] != a[:-1]]
        gid = np.cumsum(ch) - 1; first = np.flatnonzero(ch)
        R[:, j] = np.log1p(np.arange(n) - first[gid])
    blocks.append(R); names += [f"{c}|runlen" for c in cols]
    blocks.append(A.sum(1, keepdims=True)); names.append("cross|sum")
    blocks.append(blocks[6].sum(1, keepdims=True)); names.append("cross|sum_mean30")
    X = np.hstack(blocks).astype(np.float32)
    FEAT[fs] = (X, names); return FEAT[fs]

# ---------- Markov-chain forecast residuals (fitted on fit rows only, then applied causally) ----------
# ARIMA assumes continuous data, but every channel here is a 0/1 flag. The binary equivalent of "forecast, then look at the
# error" is a first-order Markov chain: P(next flag | current flag) is estimated from the fit period, the forecast is that
# probability, and the residual / surprise measures how unexpected the real next value was.
RES_CACHE = {}
def markov_features(fs, fi):
    cols, train_end, out, names = FEATURE_SETS[fs], len(FOLDS[fi]["train"]), [], []
    for c in cols:
        key = (c, fi)
        if key not in RES_CACHE:
            y = df[c].to_numpy(np.int8); yt = y[:train_end]
            prev, cur = yt[:-1], yt[1:]
            p1 = np.array([(cur[prev == a].sum() + 1) / ((prev == a).sum() + 2) for a in (0, 1)])   # Laplace-smoothed P(next=1 | current=a)
            f = np.r_[p1[0], p1[y[:-1]]]                                      # forecast for each row from the previous row
            e = y - f; surprise = -np.log(np.where(y == 1, f, 1 - f))
            ae_ = pd.Series(np.abs(e)); sp = pd.Series(surprise)
            RES_CACHE[key] = np.column_stack([e, surprise, ae_.rolling(30, min_periods=1).mean(), sp.rolling(30, min_periods=1).max()]).astype(np.float32)
        out.append(RES_CACHE[key]); names += [f"{c}|{s_}" for s_ in ("resid", "surprise", "absresid_mean30", "surprise_max30")]
    return np.hstack(out), names

# ---------- samplers / weights ----------
def balanced_sample(train_rows, n_norm):
    reseed("balanced_sample", len(train_rows), int(train_rows[0]), n_norm)
    ab = train_rows[y_abn[train_rows] == 1]
    nm = rng.choice(train_rows[y_abn[train_rows] == 0], min(n_norm, (y_abn[train_rows] == 0).sum()), replace=False)
    return np.sort(np.r_[ab, nm])
def balanced_w(y): return np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0).astype(np.float32)
def channel_importance(names, imp):
    agg = {}
    for nme, v in zip(names, imp): agg[nme.split("|")[0]] = agg.get(nme.split("|")[0], 0) + float(v)
    tot = sum(agg.values()) or 1.0
    return {k: v / tot for k, v in agg.items()}

# ---------- autoencoder (trained on Normal rows only), cached per fold and feature set ----------
class AENet(nn.Module):
    def __init__(s, d, h1, h2, z):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(d, h1), nn.BatchNorm1d(h1), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, z))
        s.dec = nn.Sequential(nn.Linear(z, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d))
    def forward(s, x): z = s.enc(x); return s.dec(z), z

AE_CACHE = {}
def get_ae(fi, fs):
    key = (fi, fs)
    if key in AE_CACHE: return AE_CACHE[key]
    reseed("ae", fi, fs)
    X, names = get_feats(fs); tr = FOLDS[fi]["train"]
    normal = tr[y_sub[tr] == 0]
    keep = X[tr[::5]].var(0) > 1e-4                                    # variance threshold on train rows
    ref = X[normal[::10]][:, keep]
    mu, sd = ref.mean(0), np.maximum(ref.std(0), 0.05)
    Z = lambda idx: np.clip((X[idx][:, keep] - mu) / sd, -10, 10).astype(np.float32)
    samp = np.sort(rng.choice(normal, min(CFG["ae_normal"], len(normal)), replace=False))
    nv = max(len(samp) // 10, 1); val_idx, fit_idx = samp[:nv], samp[nv:]
    Zf, Zv = torch.from_numpy(Z(fit_idx)), torch.from_numpy(Z(val_idx))
    h1, h2, z = CFG["ae_dims"]; net = AENet(Zf.shape[1], h1, h2, z)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); lossf = nn.MSELoss(); curve = {"train": [], "monitor": []}
    for ep in range(CFG["ae_epochs"]):
        net.train(); perm = torch.randperm(len(Zf)); tot = 0.0
        for i in range(0, len(Zf), 2048):
            b = Zf[perm[i:i + 2048]]
            if len(b) < 2: continue
            opt.zero_grad(); rec, _ = net(b); loss = lossf(rec, b); loss.backward(); opt.step(); tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad(): v = lossf(net(Zv)[0], Zv).item()
        curve["train"].append(tot / len(Zf)); curve["monitor"].append(v)
    net.eval(); n = len(X); lat = np.zeros((n, z), np.float32); err = np.zeros(n, np.float32)
    with torch.no_grad():
        for i in range(0, n, 100_000):
            zb = torch.from_numpy(Z(np.arange(i, min(i + 100_000, n))))
            rec, l = net(zb); lat[i:i + len(zb)] = l.numpy(); err[i:i + len(zb)] = ((rec - zb) ** 2).mean(1).numpy()
    AE_CACHE[key] = (lat, err, curve); return AE_CACHE[key]

# ---------- report card: the same figure for every model ----------
def report_card(model, fi, kind):
    fold = FOLDS[fi]; rows = fold["test"]; y, s = y_abn[rows], y_sub[rows]
    fig = plt.figure(figsize=(17, 10.6), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 6, hspace=0.8, wspace=0.7, left=0.05, right=0.98, top=0.87, bottom=0.14)
    axA, axB = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4])
    axC = [fig.add_subplot(gs[0, 4]), fig.add_subplot(gs[0, 5])]
    axD, axE = fig.add_subplot(gs[1, 0:4]), fig.add_subplot(gs[1, 4:6])
    for a in (axA, axB, axD, axE):
        a.set_facecolor(SURFACE)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
        a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    lines = []
    # A: precision-recall
    axA.axhline(y.mean(), color=GREY, lw=1.5, ls=":", label="predict-all baseline (%.3f)" % y.mean())
    for fs in FS_NAMES:
        r_ = RESULTS[(model, fold["name"], fs)]; sc = PREDICTIONS[(model, fold["name"], fs)][1]
        if 0 < y.sum() < len(y):
            p, r, _ = precision_recall_curve(y, sc); st = max(len(p) // 2000, 1)
            axA.plot(r[::st], p[::st], color=FS_COLOR[fs], lw=2, ls="-" if fs == "all_6" else "--", label="%s (PR-AUC %.2f)" % (fs, r_["pr_auc"]))
        lines.append("%-17s precision %.2f  recall %.2f  F1 %.2f  PR-AUC %s  |  Anomaly recall %s  Comm.Gap recall %s  |  false alarms %.1f%%" % (
            fs, r_["precision"], r_["recall"], r_["f1"], "n/a" if np.isnan(r_["pr_auc"]) else "%.2f" % r_["pr_auc"],
            "n/a" if np.isnan(r_["recall_anomaly"]) else "%.2f" % r_["recall_anomaly"],
            "n/a" if np.isnan(r_["recall_commgap"]) else "%.2f" % r_["recall_commgap"], 100 * r_["false_alarm_rate"]))
    axA.set_xlim(0, 1); axA.set_ylim(0, 1.02); axA.set_xlabel("recall"); axA.set_ylabel("precision")
    axA.set_title("A. Precision-recall", loc="left", fontweight="bold"); axA.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.2))
    # B: recall by subtype
    for k, fs in enumerate(FS_NAMES):
        r_ = RESULTS[(model, fold["name"], fs)]
        for j, (key, col) in enumerate((("recall_anomaly", BLUE), ("recall_commgap", ORANGE))):
            v = r_[key]; x = k + (j - 0.5) * 0.38
            if np.isnan(v): axB.text(x, 0.03, "n/a", ha="center", fontsize=9, color=INK2)
            else:
                axB.bar(x, v, width=0.34, color=col, edgecolor=SURFACE); axB.text(x, v + 0.02, "%.2f" % v, ha="center", fontsize=9, color=INK2)
    axB.set_xticks(range(len(FS_NAMES))); axB.set_xticklabels(FS_NAMES, fontsize=9); axB.set_ylim(0, 1.4)
    from matplotlib.patches import Patch
    axB.legend(handles=[Patch(color=BLUE, label="Anomaly (%d events)" % count_in(rows, 1)), Patch(color=ORANGE, label="Comm. Gap (%d events)" % count_in(rows, 3))], frameon=False, fontsize=8.5, loc="upper center", ncol=2); axB.set_title("B. Recall by subtype (thr 0.5)", loc="left", fontweight="bold")
    # C: row-normalised confusion matrices
    for a, fs in zip(axC, FS_NAMES):
        sc = PREDICTIONS[(model, fold["name"], fs)][1]; cm = confusion_matrix(y, (sc >= thr_of(model, fold["name"], fs)).astype(int), labels=[0, 1], normalize="true")
        a.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        for i in range(2):
            for j in range(2): a.text(j, i, "%.2f" % cm[i, j], ha="center", va="center", color="white" if cm[i, j] > 0.5 else INK, fontsize=11)
        a.set_xticks([0, 1]); a.set_xticklabels(["Normal", "Abn."], fontsize=8); a.set_yticks([0, 1]); a.set_yticklabels(["Normal", "Abn."], fontsize=8)
        a.set_title(fs.replace("without_44_32", "w/o 44,32"), fontsize=9); a.set_xlabel("predicted", fontsize=8)
    axC[0].set_ylabel("true"); fig.text(0.665, 0.905, "C. Confusion matrix (rows sum to 1)", fontweight="bold", fontsize=11)
    # D: detection timeline (one marker per day)
    day = pd.to_datetime(TS[rows]).floor("D")
    g = pd.DataFrame({"day": day, "an": s == 1, "gap": s == 3})
    for fs in FS_NAMES: g[fs] = PREDICTIONS[(model, fold["name"], fs)][1] >= thr_of(model, fold["name"], fs)
    g = g.groupby("day").max()
    lanes = [("Truth", 3), ("Alarm: all_6", 2), ("Alarm: w/o 44,32", 1)]
    axD.scatter(g.index[g.gap], [3] * int(g.gap.sum()), marker="|", s=260, color=ORANGE, lw=1.5)
    axD.scatter(g.index[g.an], [3] * int(g.an.sum()), marker="|", s=260, color=BLUE, lw=2.5)
    axD.scatter(g.index[g["all_6"]], [2] * int(g["all_6"].sum()), marker="|", s=200, color=FS_COLOR["all_6"], lw=1)
    axD.scatter(g.index[g["without_44_32"]], [1] * int(g["without_44_32"].sum()), marker="|", s=200, color=GREEN, lw=1)
    axD.set_yticks([3, 2, 1]); axD.set_yticklabels([l for l, _ in lanes]); axD.set_ylim(0.4, 3.6); axD.grid(axis="y", visible=False)
    axD.set_title("D. Detection timeline (blue = Anomaly, orange = Comm. Gap)", loc="left", fontweight="bold")
    # E: model-specific
    ex = EXTRA.get((model, fold["name"], "all_6"), {})
    if kind == "loss" and "loss" in ex:
        axE.plot(ex["loss"]["train"], color=INK, lw=2, label="train"); axE.plot(ex["loss"]["monitor"], color=BLUE, lw=2, ls="--", label="monitor (10% held out)")
        axE.set_xlabel("epoch"); axE.set_ylabel("loss"); axE.legend(frameon=False, fontsize=9); axE.set_title("E. Training loss", loc="left", fontweight="bold")
    elif kind == "importance" and "imp" in ex:
        items = sorted(ex["imp"].items(), key=lambda kv: kv[1])[-9:]
        axE.barh([k for k, _ in items], [v for _, v in items], color=[ORANGE if k in LEAKY else GREY for k, _ in items])
        axE.set_xlabel("share of model importance (all_6)"); axE.grid(axis="x", color=GRID); axE.grid(axis="y", visible=False)
        axE.set_title("E. Importance by channel (orange = 44/32)", loc="left", fontweight="bold", fontsize=10)
    else: axE.axis("off")
    fig.suptitle("%s | %s | test %s -> %s" % (model, fold["name"], str(TS[rows[0]])[:10], str(TS[rows[-1]])[:10]), x=0.05, ha="left", fontsize=15, fontweight="bold", y=0.97)
    fig.text(0.05, 0.035, "\n".join(lines), family="monospace", fontsize=9, color=INK2, va="bottom")
    fname = "figures/report_%s_%s.png" % (model.replace("+", "_").replace(" ", ""), fold["name"].split()[0] + fold["name"].split()[1])
    plt.savefig(fname, dpi=130, bbox_inches="tight", facecolor=SURFACE); plt.show()

# ---------- pipeline diagram: the same style for every model ----------
PANEL_COLORS = ["#2a78d6", "#52514e", "#eda100", "#1baf7a", "#4a3aa7"]
def draw_pipeline(title, panels, fname):
    n = len(panels); maxb = max(len(p[1]) for p in panels)
    W, H = 3.7 * n + 0.6, 1.5 * maxb + 2.4
    fig, ax = plt.subplots(figsize=(W, H), facecolor=SURFACE); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    bw, bh, gap = 3.1, 1.0, 0.5; first_mid = []
    for i, (ptitle, boxes) in enumerate(panels):
        col = PANEL_COLORS[i % len(PANEL_COLORS)]; x0 = 0.4 + i * 3.7; top = H - 1.5
        ph = len(boxes) * bh + (len(boxes) - 1) * gap + 0.5
        ax.add_patch(FancyBboxPatch((x0 - 0.12, top - ph + 0.05), bw + 0.24, ph + 0.3, boxstyle="round,pad=0.02,rounding_size=0.15", fc=col, ec=col, alpha=0.14, lw=0))
        ax.text(x0 + bw / 2, top + 0.45, ptitle, ha="center", fontsize=13, fontweight="bold", color=col)
        for j, b in enumerate(boxes):
            yb = top - 0.2 - j * (bh + gap) - bh
            ax.add_patch(FancyBboxPatch((x0, yb), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.1", fc=SURFACE, ec=col, lw=1.8))
            ax.text(x0 + bw / 2, yb + bh / 2, "\n".join(textwrap.fill(l, 30) for l in b.split("\n")), ha="center", va="center", fontsize=10.5, color=INK)
            if j: ax.annotate("", xy=(x0 + bw / 2, yb + bh), xytext=(x0 + bw / 2, yb + bh + gap), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4))
        first_mid.append((x0, x0 + bw, top - 0.2 - bh / 2))
    for i in range(n - 1):
        ax.annotate("", xy=(first_mid[i + 1][0] - 0.12, first_mid[i + 1][2]), xytext=(first_mid[i][1] + 0.12, first_mid[i][2]), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=2))
    ax.text(0.3, H - 0.45, title, fontsize=17, fontweight="bold")
    plt.savefig("figures/" + fname, dpi=160, bbox_inches="tight", facecolor=SURFACE); plt.show()

def common_panels(feature_lines):
    f3 = FOLDS[2]
    data = ("1. Data", [f"research_dataset_2min.csv\n{len(df):,} rows x 6 binary flags", "Label map: 0 -> Normal\n{1 Anomaly, 3 Comm. Gap} -> Abnormal", "7 integrity checks\n(all pass)"])
    split = ("2. Time folds", ["3 forward-chaining folds", "1-day purge gap (720 rows)\nbetween train and test", f"Holdout: train {len(f3['train']):,} rows\ntest {len(f3['test']):,} rows (2007)", "Feature sets:\nall_6 and without 44/32"])
    return data, split
def eval_panel():
    return ("5. Evaluation", ["Class-balanced training\nthreshold fixed at 0.5", "PR-AUC, precision, recall, F1\nrecall by subtype", "Detection timeline\nreport card per fold"])
print("helpers ready | torch", torch.__version__, "| threads", torch.get_num_threads())

def draw_pipeline(*a,**k): pass
def report_card(*a,**k): pass
# ============ MODEL 2: XGBoost on engineered flag features ============
import xgboost as xgb
MODEL = "XGBoost"
def make_xgb(): return xgb.XGBClassifier(n_estimators=CFG["xgb_trees"], max_depth=CFG["xgb_depth"], learning_rate=CFG["xgb_lr"], min_child_weight=CFG["xgb_mcw"], subsample=0.8,
                                         colsample_bytree=0.8, tree_method="hist", n_jobs=THREADS, random_state=SEED, importance_type="gain", verbosity=0)
t0 = time.time()
for fi, fold in enumerate(FOLDS):
    for fs in FS_NAMES:
        X, names = get_feats(fs); idx = balanced_sample(fold["train"], CFG["xgb_normal"]); ytr = y_abn[idx]
        clf = make_xgb().fit(X[idx], ytr, sample_weight=balanced_w(ytr))
        sc = clf.predict_proba(X[fold["test"]])[:, 1]; scv = clf.predict_proba(X[fold["val"]])[:, 1]
        r = evaluate_fold(MODEL, fold["name"], fs, fold["test"], sc, scv)
        EXTRA[(MODEL, fold["name"], fs)] = {"imp": channel_importance(names, clf.feature_importances_)}
        print("%-17s %-17s PR-AUC %s F1 %.3f recall %.3f  (%.0fs)" % (fold["name"], fs, "%.3f" % r["pr_auc"] if not np.isnan(r["pr_auc"]) else "n/a", r["f1"], r["recall"], time.time() - t0))

d, sp = common_panels(None)
draw_pipeline("XGBoost pipeline", [d, sp,
    ("3. Features", ["Raw flags", "Lags: 1, 2, 5, 10 steps", "Rolling mean (5, 30, 180)\nRolling max (30, 180)", "Time in current state\nCross-channel sums"]),
    ("4. XGBoost", [f"{CFG['xgb_trees']} trees, depth {CFG['xgb_depth']}\nlearning rate {CFG['xgb_lr']}", "Balanced sample weights\n(all Abnormal + Normal sample)", "Probability of Abnormal"]),
    eval_panel()], "pipeline_XGBoost.png")
for fi in range(3): report_card(MODEL, fi, "importance")
# ============ MODEL 3: Markov-chain forecast residuals + XGBoost ============
MODEL = "Markov+XGBoost"
t0 = time.time()
for fi, fold in enumerate(FOLDS):
    for fs in FS_NAMES:
        X, names = get_feats(fs); Rz, rnames = markov_features(fs, fi)
        idx = balanced_sample(fold["train"], CFG["xgb_normal"]); ytr = y_abn[idx]
        clf = make_xgb().fit(np.hstack([X[idx], Rz[idx]]), ytr, sample_weight=balanced_w(ytr))
        sc = clf.predict_proba(np.hstack([X[fold["test"]], Rz[fold["test"]]]))[:, 1]; scv = clf.predict_proba(np.hstack([X[fold["val"]], Rz[fold["val"]]]))[:, 1]
        r = evaluate_fold(MODEL, fold["name"], fs, fold["test"], sc, scv)
        EXTRA[(MODEL, fold["name"], fs)] = {"imp": channel_importance(names + rnames, clf.feature_importances_)}
        print("%-17s %-17s PR-AUC %s F1 %.3f recall %.3f  (%.0fs)" % (fold["name"], fs, "%.3f" % r["pr_auc"] if not np.isnan(r["pr_auc"]) else "n/a", r["f1"], r["recall"], time.time() - t0))

d, sp = common_panels(None)
draw_pipeline("Markov + XGBoost pipeline", [d, sp,
    ("3. Markov forecast + features", ["First-order Markov chain per channel\nfitted on train rows only", "Residual features: residual, surprise,\nrolling mean/max", "Plus lags, rolling stats,\ntime in state (as XGBoost)"]),
    ("4. XGBoost", [f"{CFG['xgb_trees']} trees, depth {CFG['xgb_depth']}\nlearning rate {CFG['xgb_lr']}", "Balanced sample weights", "Probability of Abnormal"]),
    eval_panel()], "pipeline_Markov_XGBoost.png")
for fi in range(3): report_card(MODEL, fi, "importance")
# ============ MODEL 4: Autoencoder (Normal-only) + Random Forest ============
from sklearn.ensemble import RandomForestClassifier
MODEL = "AE+RandomForest"
t0 = time.time()
for fi, fold in enumerate(FOLDS):
    for fs in FS_NAMES:
        lat, err, curve = get_ae(fi, fs); F = np.column_stack([lat, err])
        idx = balanced_sample(fold["train"], CFG["rf_normal"])
        rf = RandomForestClassifier(n_estimators=CFG["rf_trees"], max_depth=CFG["rf_depth"], min_samples_leaf=CFG["rf_leaf"], class_weight="balanced_subsample", n_jobs=THREADS, random_state=SEED).fit(F[idx], y_abn[idx])
        sc = rf.predict_proba(F[fold["test"]])[:, 1]; scv = rf.predict_proba(F[fold["val"]])[:, 1]
        r = evaluate_fold(MODEL, fold["name"], fs, fold["test"], sc, scv); EXTRA[(MODEL, fold["name"], fs)] = {"loss": curve}
        print("%-17s %-17s PR-AUC %s F1 %.3f recall %.3f  (%.0fs)" % (fold["name"], fs, "%.3f" % r["pr_auc"] if not np.isnan(r["pr_auc"]) else "n/a", r["f1"], r["recall"], time.time() - t0))

d, sp = common_panels(None)
draw_pipeline("Autoencoder + Random Forest pipeline", [d, sp,
    ("3. Autoencoder", ["Engineered features,\nvariance threshold, scaling", "Trained on Normal rows only", f"Dense {CFG['ae_dims'][0]} -> {CFG['ae_dims'][1]} -> latent {CFG['ae_dims'][2]}\n-> {CFG['ae_dims'][1]} -> {CFG['ae_dims'][0]} -> output", "Latent vector + reconstruction error"]),
    ("4. Random Forest", [f"{CFG['rf_trees']} trees, depth {CFG['rf_depth']},\nmin leaf {CFG['rf_leaf']}", "Balanced class weights", "Probability of Abnormal"]),
    eval_panel()], "pipeline_AE_RandomForest.png")
for fi in range(3): report_card(MODEL, fi, "loss")
# ============ MODEL 5: Autoencoder features + engineered features + XGBoost ============
MODEL = "AE+XGBoost"
t0 = time.time()
for fi, fold in enumerate(FOLDS):
    for fs in FS_NAMES:
        X, names = get_feats(fs); lat, err, curve = get_ae(fi, fs)
        idx = balanced_sample(fold["train"], CFG["xgb_normal"]); ytr = y_abn[idx]
        build = lambda rows: np.hstack([X[rows], lat[rows], err[rows, None]])
        clf = make_xgb().fit(build(idx), ytr, sample_weight=balanced_w(ytr))
        sc = clf.predict_proba(build(fold["test"]))[:, 1]; scv = clf.predict_proba(build(fold["val"]))[:, 1]
        r = evaluate_fold(MODEL, fold["name"], fs, fold["test"], sc, scv)
        EXTRA[(MODEL, fold["name"], fs)] = {"loss": curve, "imp": channel_importance(names + [f"latent|{i}" for i in range(lat.shape[1])] + ["recon_error|err"], clf.feature_importances_)}
        print("%-17s %-17s PR-AUC %s F1 %.3f recall %.3f  (%.0fs)" % (fold["name"], fs, "%.3f" % r["pr_auc"] if not np.isnan(r["pr_auc"]) else "n/a", r["f1"], r["recall"], time.time() - t0))

d, sp = common_panels(None)
draw_pipeline("Autoencoder + XGBoost pipeline", [d, sp,
    ("3. Autoencoder + features", ["Autoencoder trained on\nNormal rows only", "Latent vector + reconstruction error", "Concatenate with the\nengineered flag features"]),
    ("4. XGBoost", [f"{CFG['xgb_trees']} trees, depth {CFG['xgb_depth']}\nlearning rate {CFG['xgb_lr']}", "Balanced sample weights", "Probability of Abnormal"]),
    eval_panel()], "pipeline_AE_XGBoost.png")
for fi in range(3): report_card(MODEL, fi, "loss")

import pickle
pickle.dump(dict(RESULTS=RESULTS, PREDICTIONS=PREDICTIONS, EXTRA=EXTRA, FOLDS=FOLDS, runs=runs, y_sub=y_sub, y_abn=y_abn, TS=TS), open("rerun.pkl","wb"))
print("DONE")
