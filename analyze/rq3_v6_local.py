import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, WORK_ROOT, REPO, PRED
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from scipy.stats import spearmanr, rankdata
store=get_store(); R=WORK_ROOT/'results'; y=store.y
# 1) expert response profile study-ID probe (new v6 experiment)
z=np.load(PRED/'ca_strict_oof_results.npz'); pool=z['pool']; study=store.samples['study'].astype(str).values[pool]
Xs={}
for k in z.files:
    if k.startswith('oof|'): Xs[k.split('|',1)[1]]=z[k].reshape(-1,1)
M=np.column_stack([z[k] for k in z.files if k.startswith('oof|')])
Xs['expert_profile_9']=M
Xs['expert_rank_profile_9']=np.column_stack([rankdata(M[:,j]) for j in range(M.shape[1])])
Xs['expert_dispersion_1']=M.std(1,keepdims=True)
rows=[]
for name,X in Xs.items():
    skf=StratifiedKFold(n_splits=3,shuffle=True,random_state=0); yt=[]; yp=[]
    for tri,vai in skf.split(X,study):
        clf=RandomForestClassifier(n_estimators=60,max_features='sqrt',n_jobs=4,random_state=0)
        clf.fit(X[tri],study[tri]); yt.extend(study[vai]); yp.extend(clf.predict(X[vai]))
    rows.append(dict(features=name,dim=X.shape[1],balanced_accuracy=balanced_accuracy_score(yt,yp),accuracy=accuracy_score(yt,yp),chance=1/len(np.unique(study))))
d=pd.DataFrame(rows).sort_values('balanced_accuracy'); d.to_csv(R/'rq3_expert_profile_probe.csv',index=False)
# 2) shortcut suppression summary
raw=pd.read_csv(R/'rq3_study_probe.csv')
prof=d.set_index('features')['balanced_accuracy']
rows=[]
for _,r in raw.iterrows():
    rows.append(dict(feature_block=r['features'],dim=int(r['dim']),balanced_accuracy=float(r['balanced_accuracy']),
                     reduction_x_vs_raw45=float(raw.loc[raw.features=='generic_physchem_45d','balanced_accuracy'].iloc[0]/r['balanced_accuracy'])))
for nm in ['expert_profile_9','expert_dispersion_1']:
    ba=float(prof[nm]); rows.append(dict(feature_block=nm,dim=int(d[d.features==nm]['dim'].iloc[0]),balanced_accuracy=ba,
        reduction_x_vs_raw45=float(raw.loc[raw.features=='generic_physchem_45d','balanced_accuracy'].iloc[0]/ba)))
sd=pd.DataFrame(rows); sd.to_csv(R/'rq3_shortcut_suppression_v6.csv',index=False)
# 3) regime activity signal (ANOVA eta^2 + permutation)
lab=np.load(PRED/'generic_regime_labels_k8.npy'); study_all=store.samples['study'].astype(str).values
def eta2(yy,gg):
    gm=yy.mean(); ss_tot=((yy-gm)**2).sum()
    ss_b=sum((yy[gg==g].mean()-gm)**2*(gg==g).sum() for g in np.unique(gg))
    return float(ss_b/ss_tot)
eta_all=eta2(y,lab); rng=np.random.default_rng(0)
cnt=sum(eta2(y,rng.permutation(lab))>=eta_all for _ in range(500)); pperm=(cnt+1)/501
pr=pd.DataFrame({'regime':lab,'y':y,'study':study_all,'tail':store.tail_count})
act=pr.groupby('regime').agg(n=('y','size'),mean_activity=('y','mean'),std_activity=('y','std'),n_studies=('study','nunique'),mean_tail=('tail','mean')).reset_index()
act.to_csv(R/'rq3_regime_activity_v6.csv',index=False)
# 4) AGILE v6 cross-cell prediction concordance
P=np.load(PRED/'agile_final_preds_v6.npz'); rows=[]
for si in range(5):
    task=store.task(f'agile_s{si}'); te=task['test_idx']; df=store.samples.iloc[te].reset_index(drop=True); yv=y[te]; il=store.il_id[te]
    pid=P[f'split{si}_idx']; pp=P[f'split{si}_pred']
    if not np.array_equal(pid,te):
        mp={int(v):i for i,v in enumerate(pid)}; pp=pp[[mp[int(t)] for t in te]]
    mh=df.model_type.to_numpy()=='HeLa'; mr=df.model_type.to_numpy()=='RAW264.7'
    ph=pd.Series(pp[mh],index=il[mh]); prr=pd.Series(pp[mr],index=il[mr])
    yh=pd.Series(yv[mh],index=il[mh]); yr=pd.Series(yv[mr],index=il[mr])
    common=ph.index.intersection(prr.index)
    rows.append(dict(split=f's{si}',pred_rho_HeLa_vs_RAW=float(spearmanr(ph[common],prr[common]).statistic),
                     true_rho_HeLa_vs_RAW=float(spearmanr(yh[common],yr[common]).statistic)))
ctx=pd.DataFrame(rows); ctx.to_csv(R/'rq3_agile_context_v6.csv',index=False)
json.dump({'raw_physchem_probe':float(raw.loc[raw.features=='generic_physchem_45d','balanced_accuracy'].iloc[0]),
 'regime_probe':float(raw.loc[raw.features=='regime_onehot_k8','balanced_accuracy'].iloc[0]),
 'regime_vs_raw_suppression':float(raw.loc[raw.features=='generic_physchem_45d','balanced_accuracy'].iloc[0]/raw.loc[raw.features=='regime_onehot_k8','balanced_accuracy'].iloc[0]),
 'regime_vs_pca8_suppression':float(raw.loc[raw.features=='pca8_generic_45d','balanced_accuracy'].iloc[0]/raw.loc[raw.features=='regime_onehot_k8','balanced_accuracy'].iloc[0]),
 'expert_profile_probe':float(prof['expert_profile_9']),'expert_profile_vs_raw_suppression':float(raw.loc[raw.features=='generic_physchem_45d','balanced_accuracy'].iloc[0]/prof['expert_profile_9']),
 'expert_dispersion_probe':float(prof['expert_dispersion_1']),
 'regime_activity_eta2':eta_all,'regime_activity_perm_p':pperm,'regime_mean_activity_range':[float(act.mean_activity.min()),float(act.mean_activity.max())],
 'agile_cross_cell_pred_rho_mean':float(ctx.pred_rho_HeLa_vs_RAW.mean()),'agile_cross_cell_true_rho_mean':float(ctx.true_rho_HeLa_vs_RAW.mean())},
 open(R/'rq3_summary_v6.json','w'),indent=2)
print(d.round(4).to_string(index=False)); print('eta2',round(eta_all,4),'p',pperm); print(ctx.round(3).to_string(index=False)); print(sd.round(3).to_string(index=False))
