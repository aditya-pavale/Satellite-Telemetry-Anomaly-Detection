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
