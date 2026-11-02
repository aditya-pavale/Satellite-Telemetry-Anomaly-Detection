import os,time
exec(open("c_setup.py").read()); exec(open("c_help.py").read())
import xgboost as xgb
def run(depth,trees,lr,fs,mcs):
    res=[]
    for fi in (0,1):
        fold=FOLDS[fi]; X,names=get_feats(fs); idx=balanced_sample(fold["train"],CFG["xgb_normal"]); ytr=y_abn[idx]
        clf=xgb.XGBClassifier(n_estimators=trees,max_depth=depth,learning_rate=lr,subsample=0.8,colsample_bytree=0.8,min_child_weight=mcs,tree_method="hist",n_jobs=THREADS,random_state=SEED,verbosity=0).fit(X[idx],ytr,sample_weight=balanced_w(ytr))
        rows=fold["test"]; sc=clf.predict_proba(X[rows])[:,1]; y=y_abn[rows]
        res.append((average_precision_score(y,sc),roc_auc_score(y,sc)))
    return np.mean(res,0).round(3)
for fs in ("without_44_32","all_6"):
    for depth,trees,lr,mcs in [(6,300,0.1,1),(3,100,0.1,50),(2,50,0.1,200),(1,50,0.1,500)]:
        t=time.time(); print(fs,depth,trees,mcs,run(depth,trees,lr,fs,mcs),"%.0fs"%(time.time()-t),flush=True)
