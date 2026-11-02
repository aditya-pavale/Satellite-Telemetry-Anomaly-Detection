"""Extra analyses used in Chapters 6 and 7 of the report.
Needs: rerun.pkl from 01_rerun_corrected_models.py, research_dataset_final.csv (1-minute) and labels.csv / anomaly_types.csv.
Prints (a) label projection spot checks, (b) event-level alarm statistics, (c) threshold sensitivity on the final test fold."""
import pandas as pd, numpy as np, pickle
B = "../pipeline/"          # labels.csv and anomaly_types.csv; unzip data/research_dataset_final.csv.zip into modelling/ first
d = pd.read_csv("research_dataset_final.csv", parse_dates=["timestamp"])
lab = pd.read_csv(B + "labels.csv").merge(pd.read_csv(B + "anomaly_types.csv")[["ID", "Category"]], on="ID")
sel = ["channel_45","channel_43","channel_44","channel_21","channel_19","channel_20","channel_33","channel_31","channel_32"]
a = lab[(lab.Category == "Anomaly") & lab.Channel.isin(sel)].copy()
a["S"] = pd.to_datetime(a.StartTime).dt.tz_localize(None); a["E"] = pd.to_datetime(a.EndTime).dt.tz_localize(None)
print("== label projection spot checks")
for i, g in a.groupby("ID"):
    s, e = g.S.min(), g.E.max()
    m = d[(d.anomaly_class == 1) & (d.timestamp >= s.floor("min")) & (d.timestamp <= e.ceil("min"))]
    print(i, s, m.timestamp.min(), e, m.timestamp.max(), len(m))
P = pickle.load(open("rerun.pkl", "rb")); PR = P["PREDICTIONS"]; ys = P["y_sub"]; y = P["y_abn"]; runs = P["runs"]; TS = P["TS"]
H, FS = "Fold 3 (HOLDOUT)", "without_44_32"
print("== event-level view and threshold sensitivity (final test fold)")
for m in ["XGBoost", "Markov+XGBoost", "AE+RandomForest", "AE+XGBoost"]:
    rws, sc = PR[(m, H, FS)]; alarm = np.zeros(len(ys), bool); alarm[rws] = sc >= 0.5
    ev = runs[(runs.start >= rws[0]) & (runs.start <= rws[-1])]
    cg = ev[ev.cls == 3]; touched = sum(alarm[r.start:r.end].any() for _, r in cg.iterrows())
    ar = alarm[rws]; bursts = int(((ar[1:]) & (~ar[:-1])).sum() + ar[0])
    print(m, "gap events touched", touched, "of", len(cg), "| alarm bursts", bursts, "| alarm days", pd.Series(pd.to_datetime(TS[rws]).floor("D")[ar]).nunique())
    for t in (0.1, 0.3, 0.5, 0.7, 0.9):
        p = sc >= t; yy = y[rws]; tp = (p & (yy == 1)).sum(); pre = tp / max(p.sum(), 1); rec = tp / yy.sum()
        print("   thr", t, "precision %.3f recall %.3f F1 %.3f false-alarm %.4f" % (pre, rec, 2 * pre * rec / max(pre + rec, 1e-12), (p & (yy == 0)).sum() / (yy == 0).sum()))
