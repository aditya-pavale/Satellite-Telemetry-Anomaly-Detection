# ============ COMBINED ANALYSIS: which model is best? ============
MODELS = [m for m in ["BiLSTM", "XGBoost", "Markov+XGBoost", "AE+RandomForest", "AE+XGBoost"] if any(k[0] == m for k in RESULTS)]
R = pd.DataFrame(list(RESULTS.values()))
R.to_csv("model_results.csv", index=False)
HOLD = FOLDS[2]["name"]

AGG = dict(pr_auc=("pr_auc", "mean"), f1=("f1", "mean"), precision=("precision", "mean"), recall=("recall", "mean"),
           recall_anomaly=("recall_anomaly", "mean"), pr_auc_anomaly_only=("pr_auc_anomaly_only", "mean"), roc_auc=("roc_auc", "mean"), recall_commgap=("recall_commgap", "mean"), false_alarm=("false_alarm_rate", "mean"))
DEV = R[R.fold != HOLD]
summ = DEV.groupby(["features", "model"]).agg(**AGG).reset_index()          # model selection uses the DEV folds only
print("=== DEV folds 1-2: mean metrics (used to choose the best model) ===")
for fs in FS_NAMES:
    print("\nFeature set:", fs)
    print(summ[summ.features == fs].set_index("model").reindex(MODELS).drop(columns="features").round(3).to_string())
print("\n=== PR-AUC per dev fold (to show how noisy it is) ===")
print(DEV.pivot_table(index="model", columns=["features", "fold"], values="pr_auc").reindex(MODELS).round(3).to_string())
print("\n=== Anomaly-only PR-AUC (Communication Gap rows removed), per fold ===")
print(R.pivot_table(index="model", columns=["features", "fold"], values="pr_auc_anomaly_only").reindex(MODELS).round(3).to_string())
print("\n=== ROC-AUC per fold (below 0.5 = ranks Normal above Abnormal) ===")
print(R.pivot_table(index="model", columns=["features", "fold"], values="roc_auc").reindex(MODELS).round(3).to_string())
print("\n=== Best possible F1 per fold (oracle threshold = upper bound, not achievable in practice) ===")
print(R.pivot_table(index="model", columns=["features", "fold"], values="f1_oracle").reindex(MODELS).round(3).to_string())
print("\n=== F1 at the fixed 0.5 threshold per fold ===")
print(R.pivot_table(index="model", columns=["features", "fold"], values="f1").reindex(MODELS).round(3).to_string())
print("\n=== Holdout fold (2007): confirmation only, NOT used to choose ===")
print(R[R.fold == HOLD].pivot_table(index="model", columns="features", values=["pr_auc", "f1", "recall_anomaly", "recall_commgap"]).reindex(MODELS).round(3).to_string())

# ---- no-model baselines on the same folds (what a trivial rule scores) ----
def rule_row(name, pred_fn):
    out = []
    for f in FOLDS:
        rows = f["test"]; pr = pred_fn(rows); y = y_abn[rows]
        p, r_, f1_, _ = precision_recall_fscore_support(y, pr, average="binary", zero_division=0)
        out.append(dict(rule=name, fold=f["name"], precision=p, recall=r_, f1=f1_, false_alarm_rate=pr[y == 0].mean()))
    return out
LEAKFREE = [c for c in CHANNELS if c not in LEAKY]
BASE = pd.DataFrame(sum([rule_row("Rule: any of the 6 channels = 1", lambda rows: (df[CHANNELS].to_numpy()[rows].sum(1) > 0).astype(int)),
                         rule_row("Rule: any of the 4 non-leaky channels = 1", lambda rows: (df[LEAKFREE].to_numpy()[rows].sum(1) > 0).astype(int)),
                         rule_row("Rule: always Normal", lambda rows: np.zeros(len(rows), int))], []))
BASE.to_csv("baseline_results.csv", index=False)
print("\n=== No-model baselines (same test periods) ===\n", BASE.round(3).to_string(index=False))

# ---- which channel group fires in each Anomaly run ----
GROUPS = {"45/43/44": ["channel_45", "channel_43", "channel_44"], "21/19/20": ["channel_21", "channel_19", "channel_20"], "33/31/32": ["channel_33", "channel_31", "channel_32"]}
an_runs = runs[runs.cls == 1].copy()
an_runs["rows"] = an_runs.end - an_runs.start
an_runs["date"] = pd.to_datetime(TS[an_runs.start]).strftime("%Y-%m-%d")
an_runs["group"] = [max(GROUPS, key=lambda g: df[GROUPS[g]].iloc[a:b].to_numpy().mean()) for a, b in zip(an_runs.start, an_runs.end)]
an_runs["label"] = [d_ + (" (%d rows, sliver)" % r_ if r_ < 50 else "") for d_, r_ in zip(an_runs.date, an_runs.rows)]
print("\n=== Channel group that fires during each Anomaly run ===")
print(an_runs[["date", "rows", "group"]].to_string(index=False))

# ---- event-level detection: was each Anomaly event caught? ----
ev_rows = []
for _, ev in runs[runs.cls == 1].iterrows():
    f = next((f for f in FOLDS if f["test"][0] <= ev.start <= f["test"][-1]), None)
    for m in MODELS:
        for fs in FS_NAMES:
            if f is None: ev_rows.append((m, fs, ev.start, None, None)); continue
            rows, sc = PREDICTIONS[(m, f["name"], fs)]
            sel = (rows >= ev.start) & (rows < ev.end); hit = (sc[sel] >= thr_of(m, f["name"], fs))
            ev_rows.append((m, fs, ev.start, bool(hit.any()) if sel.any() else None, int(rows[sel][hit.argmax()] - ev.start) * 2 if hit.any() else None))
E = pd.DataFrame(ev_rows, columns=["model", "features", "event_start_row", "caught", "delay_min"])
E["event"] = E.event_start_row.map(dict(zip(an_runs.start, an_runs.label)))
print("\n=== Anomaly events caught (events only appear when they fall in a test period) ===")
print(E.dropna(subset=["caught"]).pivot_table(index="model", columns=["features", "event"], values="caught", aggfunc="first").reindex(MODELS).to_string())

# ---- verdict: chosen on dev folds only ----
prim = summ[summ.features == "without_44_32"].set_index("model").reindex(MODELS).sort_values("pr_auc", ascending=False)
best, second = prim.index[0], prim.index[1]
margin = prim.pr_auc.iloc[0] - prim.pr_auc.iloc[1]
print("\n=== VERDICT (mean PR-AUC over dev folds 1-2, without channels 44/32) ===")
for i, (m, rw) in enumerate(prim.iterrows(), 1):
    print("%d. %-16s PR-AUC %.3f | F1 %.3f | recall %.3f | Comm.Gap recall %s | false alarms %.1f%%" % (
        i, m, rw.pr_auc, rw.f1, rw.recall, "n/a" if np.isnan(rw.recall_commgap) else "%.2f" % rw.recall_commgap, 100 * rw.false_alarm))
print("\nBest on dev folds: %s (PR-AUC %.3f; runner-up %s %.3f; gap %.3f)." % (best, prim.pr_auc.iloc[0], second, prim.pr_auc.iloc[1], margin))
print("With only 2 dev folds this gap is %s." % ("within the noise - treat the top models as comparable" if margin < 0.05 else "larger than most fold-to-fold variation, but still based on 2 folds"))
hold = R[(R.fold == HOLD) & (R.features == "without_44_32")].set_index("model").reindex(MODELS).sort_values("pr_auc", ascending=False)
print("Holdout confirmation (2007, w/o 44/32): top model %s (PR-AUC %.3f, F1 %.3f); dev-chosen model %s scored %.3f -> %s." % (
    hold.index[0], hold.pr_auc.iloc[0], hold.f1.iloc[0], best, hold.pr_auc[best], "agrees" if hold.index[0] == best else "DISAGREES"))
allsets = summ[summ.features == "all_6"].set_index("model").reindex(MODELS)
print("With all 6 channels (dev folds), top model by PR-AUC: %s (%.3f)." % (allsets.pr_auc.idxmax(), allsets.pr_auc.max()))
cgd = DEV[DEV.features == "without_44_32"].groupby("model").agg(cg=("recall_commgap", "mean"), fa=("false_alarm_rate", "mean")).reindex(MODELS)
print("Communication Gap on the dev folds (w/o 44/32), recall / false-alarm rate: " + "; ".join("%s %.2f / %.1f%%" % (m, r.cg, 100 * r.fa) for m, r in cgd.iterrows()))
if (cgd.cg[cgd.fa < 0.05] < 0.2).all(): print("-> every model with a usable false-alarm rate (<5%) catches almost no Communication Gap before 2007 at the fixed 0.5 threshold.")
print("Caveats: only 5 Anomaly events (%d testable), one of them a 6-row sliver; PR-AUC is modest overall; dev and holdout scores differ a lot." % E.dropna(subset=["caught"]).event.nunique())

# ---- comparison figure: dev folds decide, holdout confirms ----
fig, axs = plt.subplots(1, 4, figsize=(23, 5.8), facecolor=SURFACE, gridspec_kw={"wspace": 0.3})
for a in axs:
    a.set_facecolor(SURFACE); [a.spines[s].set_visible(False) for s in ("top", "right")]; a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
x = np.arange(len(MODELS)); w = 0.38; XL = [m.replace("+", "+\n") for m in MODELS]
def finish(a, title, ylim=None):
    a.set_xticks(x); a.set_xticklabels(XL, fontsize=9); a.set_title(title, loc="left", fontweight="bold", fontsize=11)
    if ylim: a.set_ylim(*ylim)
for k, fs in enumerate(FS_NAMES):                                               # 1. dev PR-AUC
    sub = summ[summ.features == fs].set_index("model").reindex(MODELS)
    bars = axs[0].bar(x + (k - 0.5) * w, sub.pr_auc, width=w * 0.92, color=FS_COLOR[fs], label=fs, edgecolor=SURFACE)
    for b_, v in zip(bars, sub.pr_auc): axs[0].text(b_.get_x() + b_.get_width() / 2, v + 0.01, "%.2f" % v, ha="center", fontsize=8.5, color=INK2)
    for j, m in enumerate(MODELS):
        v = DEV[(DEV.model == m) & (DEV.features == fs)].pr_auc
        axs[0].scatter([x[j] + (k - 0.5) * w] * len(v), v, s=16, color="white", edgecolor=INK2, zorder=5)
finish(axs[0], "1. Dev folds: mean PR-AUC (dots = folds)", (0, 1.0)); axs[0].legend(frameon=False, fontsize=9)
for k, fs in enumerate(FS_NAMES):                                               # 2. holdout PR-AUC
    v = R[(R.fold == HOLD) & (R.features == fs)].set_index("model").reindex(MODELS).pr_auc
    bars = axs[1].bar(x + (k - 0.5) * w, v, width=w * 0.92, color=FS_COLOR[fs], edgecolor=SURFACE)
    for b_, vv in zip(bars, v): axs[1].text(b_.get_x() + b_.get_width() / 2, vv + 0.01, "%.2f" % vv, ha="center", fontsize=8.5, color=INK2)
finish(axs[1], "2. Holdout 2007: PR-AUC (confirmation only)", (0, 1.0))
for k, (key, col, lab) in enumerate((("recall_anomaly", BLUE, "Anomaly"), ("recall_commgap", ORANGE, "Comm. Gap"))):   # 3. recall by subtype, dev
    sub = summ[summ.features == "without_44_32"].set_index("model").reindex(MODELS)
    bars = axs[2].bar(x + (k - 0.5) * w, sub[key].fillna(0), width=w * 0.92, color=col, label=lab, edgecolor=SURFACE)
    for b_, v in zip(bars, sub[key]): axs[2].text(b_.get_x() + b_.get_width() / 2, (0 if np.isnan(v) else v) + 0.01, "n/a" if np.isnan(v) else "%.2f" % v, ha="center", fontsize=8.5, color=INK2)
finish(axs[2], "3. Dev folds: recall by subtype (w/o 44/32)", (0, 1.15)); axs[2].legend(frameon=False, fontsize=9)
for k, fs in enumerate(FS_NAMES):                                               # 4. false alarms, dev
    sub = summ[summ.features == fs].set_index("model").reindex(MODELS)
    bars = axs[3].bar(x + (k - 0.5) * w, 100 * sub.false_alarm, width=w * 0.92, color=FS_COLOR[fs], edgecolor=SURFACE)
    for b_, v in zip(bars, 100 * sub.false_alarm): axs[3].text(b_.get_x() + b_.get_width() / 2, v + 0.05, "%.1f" % v, ha="center", fontsize=8.5, color=INK2)
finish(axs[3], "4. Dev folds: false alarms (% of Normal rows)")
fig.suptitle("All models, same folds, same threshold (0.5)", x=0.07, ha="left", fontsize=15, fontweight="bold", y=1.03)
plt.savefig("figures/comparison_all_models.png", dpi=140, bbox_inches="tight", facecolor=SURFACE); plt.show()

# ---- leakage figure: how much do models lean on channels 44/32 when they can? ----
imp_rows = [(m, f["name"], sum(v for k, v in EXTRA[(m, f["name"], "all_6")]["imp"].items() if k in LEAKY))
            for m in MODELS for f in FOLDS if "imp" in EXTRA.get((m, f["name"], "all_6"), {})]
if imp_rows:
    L = pd.DataFrame(imp_rows, columns=["model", "fold", "share"]).pivot(index="model", columns="fold", values="share")
    ax = L.plot(kind="bar", figsize=(9, 4), color=[GREY, BLUE, INK], width=0.8, edgecolor=SURFACE)
    ax.set_facecolor(SURFACE); ax.figure.set_facecolor(SURFACE); ax.set_ylabel("share of model importance"); ax.set_xlabel(""); ax.set_ylim(0, 1)
    ax.set_title("Importance given to channels 44/32 (all_6 models)", loc="left", fontweight="bold"); plt.xticks(rotation=0, fontsize=9)
    [ax.spines[s].set_visible(False) for s in ("top", "right")]; ax.legend(frameon=False, fontsize=8)
    plt.savefig("figures/leakage_importance.png", dpi=140, bbox_inches="tight", facecolor=SURFACE); plt.show()
