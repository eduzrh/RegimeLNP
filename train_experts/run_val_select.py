import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, WORK_ROOT
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import rankdata
import xgboost as xgb
F=WORK_ROOT/'features'
store=get_store(); B=build_blocks(store); cache=store.cache
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
oh_cols=[l.strip() for l in (cache/'rich_ctx_onehot_cols.txt').read_text().splitlines()]
def cols_where(want): return [i for i,c in enumerate(oh_cols) if c.split('=')[0] in want]
assay_ctx=cols_where({'Model_type','Model_target','Route_of_administration','Cargo','Cargo_type','readout','Model','Experiment_batching'})
assay_view=np.concatenate([B['base'],B['oh'][:,assay_ctx],B['num']],1)
selfb=np.load(cache/'physchem_block_selfbuilt.npy').astype(np.float32); cpp=selfb[:,217:233]
views={'rich':B['rich'],'rich_unit':np.concatenate([B['rich'],unit],1),'rich_frag':np.concatenate([B['rich'],frag],1),'rich_mix_frag':np.concatenate([B['rich'],mix,frag],1),'assay_ctx':assay_view,'cpp':cpp}
cands={'et_unit':('rich_unit','et',2),'et_rich':('rich','et',2),'et_frag':('rich_frag','et',2),'et_mixfrag':('rich_mix_frag','et',1),'xgb_frag':('rich_frag','xgb',2),'xgb_rich':('rich','xgb',2),'xgb_assay':('assay_ctx','xgb',2),'rf_frag':('rich_frag','rf',1),'ridge_cpp':('cpp','ridge',1)}
def fit(kind,X,idx,seed):
    if kind=='et': return ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=20,random_state=seed).fit(X[idx],store.y[idx])
    if kind=='rf': return RandomForestRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=20,random_state=seed).fit(X[idx],store.y[idx])
    if kind=='xgb': return xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,reg_lambda=4.0,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist').fit(X[idx],store.y[idx])
    if kind=='ridge':
        sc=StandardScaler().fit(X[idx]); m=Ridge(alpha=100).fit(sc.transform(X[idx]),store.y[idx]); return (sc,m)
def pred(kind,m,X,idx):
    if kind=='ridge': return m[1].predict(m[0].transform(X[idx]))
    return m.predict(X[idx])
ca=store.task('cross_amine'); st=store.task('strict_headgroup'); tr=ca['train_idx']; va=ca['val_idx']; te_ca=ca['test_idx']; te_st=st['test_idx']
P={}; t0=time.time()
for cname,(view,kind,ns) in cands.items():
    X=views[view]; pv=[]; pca=[]; pst=[]
    for seed in range(ns):
        m=fit(kind,X,tr,seed)
        pv.append(rankdata(pred(kind,m,X,va))/len(va))
        pca.append(rankdata(pred(kind,m,X,te_ca))/len(te_ca))
        pst.append(rankdata(pred(kind,m,X,te_st))/len(te_st))
    for nm,arr in [('val',pv),('test_ca',pca),('test_st',pst)]:
        P[f'{nm}|{cname}']=np.mean(arr,0).astype(np.float32)
    print(f'{cname:12s} done {time.time()-t0:.0f}s',flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'val_select_preds.npz',**P)
print('saved')
