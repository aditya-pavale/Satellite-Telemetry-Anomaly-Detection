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
