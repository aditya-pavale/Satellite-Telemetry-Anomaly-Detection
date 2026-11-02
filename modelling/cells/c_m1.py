# ============ MODEL 1: BiLSTM on 20-step windows of the raw flags ============
MODEL = "BiLSTM"
class BiLSTMNet(nn.Module):
    def __init__(s, m, u1, u2):
        super().__init__()
        s.l1 = nn.LSTM(m, u1, batch_first=True, bidirectional=True); s.bn1 = nn.BatchNorm1d(2 * u1)
        s.l2 = nn.LSTM(2 * u1, u2, batch_first=True, bidirectional=True); s.bn2 = nn.BatchNorm1d(2 * u2)
        s.fc = nn.Linear(2 * u2, 8); s.drop = nn.Dropout(0.3); s.out = nn.Linear(8, 1)
    def forward(s, x):
        h, _ = s.l1(x); h = s.bn1(h.transpose(1, 2)).transpose(1, 2)
        if s.training: h = h + 0.1 * torch.randn_like(h)                 # Gaussian noise
        h, _ = s.l2(h); h = s.bn2(h[:, -1]); h = s.drop(torch.relu(s.fc(h)))
        return s.out(h).squeeze(1)

OFF = torch.arange(-(CFG["window"] - 1), 1)
def windows(Xt, idx): return Xt[(idx[:, None] + OFF[None, :]).clamp(min=0)]

def run_bilstm(fi, fs):
    reseed("bilstm", fi, fs)
    cols = FEATURE_SETS[fs]; Xt = torch.from_numpy(df[cols].to_numpy(np.float32)); tr = FOLDS[fi]["train"]
    ab, nm = tr[y_abn[tr] == 1], tr[y_abn[tr] == 0]
    sel = np.sort(np.r_[ab, rng.choice(nm, min(CFG["bilstm_normal"], len(nm)), replace=False)])
    perm = rng.permutation(len(sel)); nv = len(sel) // 10
    val_idx, fit_idx = torch.from_numpy(sel[perm[:nv]]), torch.from_numpy(sel[perm[nv:]])
    yt = torch.from_numpy(y_abn.astype(np.float32)); pw = float((yt[fit_idx] == 0).sum() / max((yt[fit_idx] == 1).sum(), 1))
    net = BiLSTMNet(len(cols), *CFG["bilstm_units"]); opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw)); sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    curve = {"train": [], "monitor": []}
    for ep in range(CFG["bilstm_epochs"]):
        net.train(); p = torch.randperm(len(fit_idx)); tot = 0.0
        for i in range(0, len(p), CFG["bilstm_batch"]):
            b = fit_idx[p[i:i + CFG["bilstm_batch"]]]
            if len(b) < 2: continue
            opt.zero_grad(); loss = lossf(net(windows(Xt, b)), yt[b]); loss.backward(); opt.step(); tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad(): v = np.mean([lossf(net(windows(Xt, val_idx[i:i + 8192])), yt[val_idx[i:i + 8192]]).item() for i in range(0, len(val_idx), 8192)])
        sched.step(v); curve["train"].append(tot / len(fit_idx)); curve["monitor"].append(float(v))
    rows = torch.from_numpy(np.r_[FOLDS[fi]["val"], FOLDS[fi]["test"]]); sc = np.zeros(len(rows), np.float32)
    with torch.no_grad():
        for i in range(0, len(rows), 8192): sc[i:i + 8192] = torch.sigmoid(net(windows(Xt, rows[i:i + 8192]))).numpy()
    nv = len(FOLDS[fi]["val"]); return sc[nv:], sc[:nv], curve

t0 = time.time()
for fi, fold in enumerate(FOLDS):
    for fs in FS_NAMES:
        sc, scv, curve = run_bilstm(fi, fs)
        r = evaluate_fold(MODEL, fold["name"], fs, fold["test"], sc, scv); EXTRA[(MODEL, fold["name"], fs)] = {"loss": curve}
        print("%-17s %-17s PR-AUC %s F1 %.3f recall %.3f  (%.0fs)" % (fold["name"], fs, "%.3f" % r["pr_auc"] if not np.isnan(r["pr_auc"]) else "n/a", r["f1"], r["recall"], time.time() - t0))

d, sp = common_panels(None)
draw_pipeline("BiLSTM pipeline", [d, sp,
    ("3. Windows", [f"Raw flags (6 or 4 channels)", f"{CFG['window']}-step windows\n(= {CFG['window'] * 2} minutes)", "Balanced sample:\nall Abnormal + Normal sample"]),
    ("4. BiLSTM", [f"BiLSTM({CFG['bilstm_units'][0]}) + BatchNorm", "Gaussian noise (0.1)", f"BiLSTM({CFG['bilstm_units'][1]}) + BatchNorm", "Dense(8) + Dropout(0.3)", "Sigmoid -> Abnormal probability", f"Adam 2e-3, {CFG['bilstm_epochs']} epochs,\nbalanced pos_weight,\nReduceLROnPlateau"]),
    eval_panel()], "pipeline_BiLSTM.png")
for fi in range(3): report_card(MODEL, fi, "loss")
