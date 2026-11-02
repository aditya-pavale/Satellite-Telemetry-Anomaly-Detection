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
