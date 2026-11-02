
# ================= Stage 2 and availability experiments =================
import xgboost as xgb, pickle, json
SP = "./"          # av_*.npy from 03a_availability_features.py are expected in the working directory (modelling/)
VARIANTS = []          # every variant we try is logged here
def make_xgb1():
    return xgb.XGBClassifier(n_estimators=50, max_depth=1, learning_rate=0.1, min_child_weight=500, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", n_jobs=THREADS, random_state=SEED, importance_type="gain", verbosity=0)
def make_xgb2():
    return xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.1, min_child_weight=50, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", n_jobs=THREADS, random_state=SEED, verbosity=0)
def run_so_far(mask):
    idx = np.arange(len(mask)); st = np.where(mask & ~np.r_[False, mask[:-1]], idx, 0); st = np.maximum.accumulate(st)
    return np.where(mask, idx - st + 1, 0)
def roll(a, w): return pd.Series(a).rolling(w, min_periods=1).mean().to_numpy(np.float32)

# ---------- availability features (trailing window only; channels 45 and 33 are in the six-channel set) ----------
age45, age33 = np.load(SP + "av_channel_45_age.npy"), np.load(SP + "av_channel_33_age.npy")
cnt45, cnt33 = np.load(SP + "av_channel_45_cnt.npy"), np.load(SP + "av_channel_33_cnt.npy")
AV = np.column_stack([np.log1p(age45), np.log1p(age33), cnt45, cnt33] + [roll((c == 0).astype(np.float32), w) for c in (cnt45, cnt33) for w in (5, 30, 180)]).astype(np.float32)
AVN = ["age45", "age33", "cnt45", "cnt33"] + ["zero%s_%d" % (c, w) for c in (45, 33) for w in (5, 30, 180)]

H = "Fold 3 (HOLDOUT)"; FSn = "without_44_32"
def metrics_basic(y, s, thr):
    p = s >= thr; tp = (p & (y == 1)).sum(); pre = tp / max(p.sum(), 1); rec = tp / max((y == 1).sum(), 1)
    return dict(precision=float(pre), recall=float(rec), f1=float(2 * pre * rec / max(pre + rec, 1e-12)), far=float((p & (y == 0)).sum() / max((y == 0).sum(), 1)))

# ================= Stage 1: availability features =================
S1 = {}      # (model, fold) -> (rows, score)
X0, n0 = get_feats(FSn)
for fi, fold in enumerate(FOLDS):
    for name, X in (("XGBoost", X0), ("XGBoost+Avail", np.hstack([X0, AV]))):
        idx = balanced_sample(fold["train"], CFG["xgb_normal"]); ytr = y_abn[idx]
        clf = make_xgb1().fit(X[idx], ytr, sample_weight=balanced_w(ytr))
        sc = clf.predict_proba(X[fold["test"]])[:, 1]
        S1[(name, fold["name"])] = (fold["test"], sc)
        r = evaluate_fold(name, fold["name"], FSn, fold["test"], sc)
        print("%-14s %-17s PR-AUC %.3f ROC %.3f F1@.5 %.3f" % (name, fold["name"], r["pr_auc"], r["roc_auc"], r["f1"]), flush=True)
VARIANTS.append("Stage 1 + availability features (8+4 features), same XGBoost settings")

# ---------- threshold chosen on development folds only ----------
GRID = np.round(np.arange(0.1, 0.95, 0.05), 2)
THR = {}
for name in ("XGBoost", "XGBoost+Avail"):
    best = None
    for t in GRID:
        f1s = []
        for fn in ("Fold 1 (dev)", "Fold 2 (dev)"):
            rows, sc = S1[(name, fn)]; f1s.append(metrics_basic(y_abn[rows], sc, t)["f1"])
        m = float(np.mean(f1s))
        if best is None or m > best[1]: best = (float(t), m)
    THR[name] = best; print(name, "dev-chosen threshold", best, flush=True)
VARIANTS.append("Threshold chosen as the grid value (0.10..0.90, step 0.05) with the best mean F1 on dev folds 1 and 2")
S1RES = []
for name in ("XGBoost", "XGBoost+Avail"):
    for fn in ("Fold 1 (dev)", "Fold 2 (dev)", H):
        rows, sc = S1[(name, fn)]; yy = y_abn[rows]
        for thr_name, thr in (("0.5", 0.5), ("dev-chosen", THR[name][0])):
            m = metrics_basic(yy, sc, thr); m.update(model=name, fold=fn, thr_name=thr_name, thr=thr, pr_auc=float(average_precision_score(yy, sc)), roc_auc=float(roc_auc_score(yy, sc)))
            S1RES.append(m)

# ================= Stage 2: Anomaly (1) versus Communication Gap (3) =================
def roles(cols_by_role):
    return {r: np.max(df[c].to_numpy(np.float32), axis=1) for r, c in cols_by_role.items()}
ROLES6 = roles({"g1": ["channel_45", "channel_33"], "g7": ["channel_43", "channel_31"], "g8": ["channel_44", "channel_32"]})
ROLES9 = roles({"g1": ["channel_45", "channel_21", "channel_33"], "g7": ["channel_43", "channel_19", "channel_31"], "g8": ["channel_44", "channel_20", "channel_32"]})
def s2_features(R, abn_mask, use_g8, extra=None):
    cols = []
    for k in (["g1", "g7", "g8"] if use_g8 else ["g1", "g7"]):
        a = R[k]; cols += [a, roll(a, 30), roll(a, 180)]
        ch = np.r_[True, a[1:] != a[:-1]]; gid = np.cumsum(ch) - 1; first = np.flatnonzero(ch)
        cols.append(np.log1p(np.arange(len(a)) - first[gid]).astype(np.float32))
    cols.append(np.log1p(run_so_far(abn_mask)).astype(np.float32))
    if extra is not None: cols += [extra]
    return np.column_stack(cols).astype(np.float32)
# truth-mask features for training and for the isolated (given-abnormal) evaluation
ABT = (y_abn == 1)
def s2_eval(name, F, fold, mask_test, thr=0.5, S2cache={}):
    tr = fold["train"]; trr = tr[ABT[tr]]; ytr = (y_sub[trr] == 1).astype(int)
    if ytr.sum() == 0: return None
    w = np.where(ytr == 1, (ytr == 0).sum() / max(ytr.sum(), 1), 1.0).astype(np.float32)
    clf = make_xgb2().fit(F[trr], ytr, sample_weight=w)
    return clf
def s2_report(clf, F, rows, truth_sub, thr=0.5):
    sc = clf.predict_proba(F[rows])[:, 1]; yy = (truth_sub == 1).astype(int); p = sc >= thr
    out = dict(n_anom=int(yy.sum()), n_gap=int((yy == 0).sum()), anom_recall=float(p[yy == 1].mean()) if yy.sum() else None, gap_recall=float((~p[yy == 0]).mean()) if (yy == 0).sum() else None)
    if yy.sum() and (yy == 0).sum():
        out["bal_acc"] = (out["anom_recall"] + out["gap_recall"]) / 2; out["pr_auc"] = float(average_precision_score(yy, sc)); out["roc_auc"] = float(roc_auc_score(yy, sc))
    return out, sc
S2RES = []; S2PRED = {}
def events_in(fold, cls):
    rr = runs[(runs.start >= fold["test"][0]) & (runs.start <= fold["test"][-1]) & (runs.cls == cls)]
    return rr
for fi, fold in enumerate(FOLDS):
    rows_all = fold["test"]; rows = rows_all[ABT[rows_all]]; truth = y_sub[rows]
    configs = [("S2 learned, no group-8 (six-channel)", s2_features(ROLES6, ABT, False)),
               ("S2 learned, with group-8 (leaky upper bound)", s2_features(ROLES6, ABT, True)),
               ("S2 learned, no group-8, + availability", s2_features(ROLES6, ABT, False, extra=AV[:, 0])),
               ("S2 learned, no group-8 (nine-channel, caveat)", s2_features(ROLES9, ABT, False))]
    # rule baseline: group-8 on -> Anomaly
    p = ROLES6["g8"][rows] >= 0.5; yy = (truth == 1)
    S2RES.append(dict(model="Rule: group-8 flag on -> Anomaly", fold=fold["name"], n_anom=int(yy.sum()), n_gap=int((~yy).sum()),
                      anom_recall=float(p[yy].mean()) if yy.sum() else None, gap_recall=float((~p[~yy]).mean()), bal_acc=(float(p[yy].mean()) + float((~p[~yy]).mean())) / 2 if yy.sum() else None))
    for name, F in configs:
        clf = s2_eval(name, F, fold, None)
        if clf is None: S2RES.append(dict(model=name, fold=fold["name"], note="no Anomaly in training")); continue
        out, sc = s2_report(clf, F, rows, truth); out.update(model=name, fold=fold["name"])
        # event level: majority vote of rows inside each event
        ev = []
        for _, r in events_in(fold, 1).iterrows():
            inside = (rows >= r.start) & (rows < r.end); ev.append(float((sc[inside] >= 0.5).mean()) if inside.any() else np.nan)
        evg = []
        for _, r in events_in(fold, 3).iterrows():
            inside = (rows >= r.start) & (rows < r.end); evg.append(float((sc[inside] < 0.5).mean()) if inside.any() else np.nan)
        out["anom_events_correct"] = int(np.sum(np.array(ev) > 0.5)) if len(ev) else None; out["anom_events"] = len(ev)
        out["gap_events_correct"] = int(np.nansum(np.array(evg) > 0.5)); out["gap_events"] = len(evg)
        S2RES.append(out); S2PRED[(name, fold["name"])] = (rows, sc)
        print("%-48s %-17s %s" % (name, fold["name"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k not in ("model", "fold")}), flush=True)
VARIANTS.append("Stage 2: rule baseline and four learned configurations (no group-8, with group-8, + availability age, nine-channel)")

# ================= End-to-end: Stage 1 alarms -> Stage 2 labels =================
E2E = []
for name in ("XGBoost",):
    for fi, fold in enumerate(FOLDS):
        rows, sc = S1[(name, fold["name"])]
        for thr_name, thr in (("0.5", 0.5), ("dev-chosen", THR[name][0])):
            alarm = np.zeros(len(y_sub), bool); alarm[rows] = sc >= thr
            F = s2_features(ROLES6, alarm, False)
            clf = s2_eval("e2e", s2_features(ROLES6, ABT, False), fold, None)
            if clf is None: continue
            arows = rows[alarm[rows]]
            pa = clf.predict_proba(F[arows])[:, 1] >= 0.5
            pred = np.zeros(len(y_sub), np.int8); pred[arows] = np.where(pa, 1, 3)
            t = y_sub[rows]; pr = pred[rows]
            cm = {(a, b): int(((t == a) & (pr == b)).sum()) for a in (0, 1, 3) for b in (0, 1, 3)}
            E2E.append(dict(fold=fold["name"], thr_name=thr_name, thr=thr, cm={"%d%d" % k: v for k, v in cm.items()}))
            print("E2E", fold["name"], thr_name, "alarms", len(arows), "pred Anomaly", int((pr == 1).sum()), "pred Gap", int((pr == 3).sum()), "true A/G", int((t == 1).sum()), int((t == 3).sum()), flush=True)
pickle.dump(dict(S1RES=S1RES, S2RES=S2RES, E2E=E2E, THR=THR, VARIANTS=VARIANTS, S1={k: v for k, v in S1.items()}, S2PRED=S2PRED, RESULTS=RESULTS), open("s2.pkl", "wb"))
print("DONE; variants tried:", len(VARIANTS))

# ================= Final pipeline chosen on the development folds =================
# Stage 1 = XGBoost + availability at the dev-chosen threshold; Stage 2 = learned, no group-8, + availability age.
FINAL = []
nm1 = "XGBoost+Avail"; thr1 = THR[nm1][0]
for fold in FOLDS:
    rows, sc = S1[(nm1, fold["name"])]
    alarm = np.zeros(len(y_sub), bool); alarm[rows] = sc >= thr1
    Ftr = s2_features(ROLES6, ABT, False, extra=AV[:, 0]); Fal = s2_features(ROLES6, alarm, False, extra=AV[:, 0])
    clf = s2_eval("final", Ftr, fold, None)
    if clf is None: FINAL.append(dict(fold=fold["name"], note="Stage 2 not trainable (no Anomaly in training)")); continue
    arows = rows[alarm[rows]]; pa = clf.predict_proba(Fal[arows])[:, 1] >= 0.5
    pred = np.zeros(len(y_sub), np.int8); pred[arows] = np.where(pa, 1, 3)
    t = y_sub[rows]; pr = pred[rows]
    cm = {"%d%d" % (a, b): int(((t == a) & (pr == b)).sum()) for a in (0, 1, 3) for b in (0, 1, 3)}
    # event level
    ev = {}
    for cls, nm in ((1, "anomaly"), (3, "gap")):
        rr = events_in(fold, cls); caught = 0; correct = 0
        for _, r in rr.iterrows():
            inside = pred[r.start:r.end]
            if (inside != 0).any(): caught += 1
            if (inside == cls).mean() > 0.5: correct += 1
        ev[nm] = dict(events=len(rr), touched=caught, majority_correct=correct)
    FINAL.append(dict(fold=fold["name"], thr=thr1, alarms=int(len(arows)), cm=cm, events=ev))
    print("FINAL", fold["name"], cm, ev, flush=True)
VARIANTS.append("Final pipeline: Stage 1 XGBoost+Avail at dev-chosen threshold, Stage 2 learned no-group-8 + availability age")
pickle.dump(dict(S1RES=S1RES, S2RES=S2RES, E2E=E2E, FINAL=FINAL, THR=THR, VARIANTS=VARIANTS, S1={k: v for k, v in S1.items()}, S2PRED=S2PRED, RESULTS=RESULTS), open("s2.pkl", "wb"))
print("DONE2; variants tried:", len(VARIANTS))
