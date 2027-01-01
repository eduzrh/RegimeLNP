import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from scipy.stats import rankdata
import xgboost as xgb
F=WORK_ROOT/'features'; store=get_store(); B=build_blocks(store); cache=store.cache
unit=np.load(F/'unit_agg.npy'); frag=np.load(F/'frag_ht_feats.npy')
oh_cols=[l.strip() for l in (cache/'rich_ctx_onehot_cols.txt').read_text().splitlines()]
assay_ctx=[i for i,c in enumerate(oh_cols) if c.split('=')[0] in {'Model_type','Model_target','Route_of_administration','Cargo','Cargo_type','readout','Model','Experiment_batching'}]
assay=np.concatenate([B['base'],B['oh'][:,assay_ctx],B['num']],1)
views={'rich':B['rich'],'rich_unit':np.concatenate([B['rich'],unit],1),'rich_frag':np.concatenate([B['rich'],frag],1),'assay':assay}
task=store.task('cross_scaffold'); tr=task['train_idx']; va=task['val_idx']; te=task['test_idx']; pool=np.concatenate([tr,va])
def fit_pred(name, view, idx, seed=0):
    X=views[view]
    if name=='et': m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=20,random_state=seed)
    elif name=='rf': m=RandomForestRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=20,random_state=seed)
    else: m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,reg_lambda=4.0,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist')
    m.fit(X[idx],store.y[idx]); return m.predict(X[te])
P={}; rows=[]; t0=time.time()
spec=[('et_rich','et','rich',3),('et_unit','et','rich_unit',3),('xgb_assay','xgb','assay',3),('xgb_frag','xgb','rich_frag',3)]
for cname,mname,view,ns in spec:
    ptr=[]; ptv=[]
    for seed in range(ns):
        ptr.append(rankdata(fit_pred(mname,view,tr,seed))/len(te))
        ptv.append(rankdata(fit_pred(mname,view,pool,seed))/len(te))
        print(cname,'seed',seed,'done',round(time.time()-t0,1),flush=True)
    P[f'{cname}|tr']=np.mean(ptr,0).astype(np.float32); P[f'{cname}|tv']=np.mean(ptv,0).astype(np.float32)
    P[f'{cname}|df']=rankdata(rankdata(P[f'{cname}|tr'])+rankdata(P[f'{cname}|tv'])).astype(np.float32)
    _,gm=eval_task(store,task,P[f'{cname}|df']); rows.append(dict(model=cname,**gm))
    print(cname,'DF',round(gm['spearman'],4),round(gm['ndcg10'],4),round(gm['hr10'],4),round(gm['rmse'],4),flush=True)
weights={'et_rich':1.0,'xgb_assay':1.0,'xgb_frag':1.0,'et_unit':0.5}
p=sum(w*rankdata(P[f'{c}|df']) for c,w in weights.items())
P['final']=p.astype(np.float32); _,gm=eval_task(store,task,p); rows.append(dict(model='RegimeLNP-chem',**gm))
print('FINAL',{k:round(gm[k],4) for k in ['spearman','ndcg10','hr10','rmse','ef10']},flush=True)
# baseline refit trainval ET/XGB rich for fairness
for name in ['et','xgb']:
    ps=[]
    for seed in range(3):
        ps.append(rankdata(fit_pred(name,'rich',pool,seed))/len(te))
    pb=np.mean(ps,0).astype(np.float32); P[f'baseline_{name}']=pb
    _,gb=eval_task(store,task,pb); rows.append(dict(model=f'baseline_{name}_trainval',**gb))
    print('baseline',name,round(gb['spearman'],4),round(gb['ndcg10'],4),round(gb['hr10'],4),round(gb['rmse'],4),flush=True)
np.savez_compressed(WORK_ROOT/'results'/'cross_scaffold_base_preds.npz',**P)
pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'cross_scaffold_final_metrics.csv',index=False)
print('saved',round(time.time()-t0,1))
