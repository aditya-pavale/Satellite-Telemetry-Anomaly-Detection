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
