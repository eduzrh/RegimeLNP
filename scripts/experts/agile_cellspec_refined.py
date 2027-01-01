import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, WORK_ROOT
from regimelnp import metrics
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.decomposition import PCA
import xgboost as xgb
from catboost import CatBoostRegressor, CatBoostClassifier
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
Xuf=np.concatenate([B['rich'],unit,frag,cb64,mf64],1)
Xmix=np.concatenate([B['rich'],unit,mix,frag,cb64,mf64],1)
tasks=[store.task(f'agile_s{i}') for i in range(5)]
def labels_head(pool,y):
    heads=store.samples.iloc[pool]['IL_head_name'].astype(str).to_numpy(); lab=np.zeros(len(pool),dtype=np.int8)
    for h in np.unique(heads):
        ii=np.where(heads==h)[0]; k=max(1,int(round(.1*len(ii)))); lab[ii[np.argsort(-y[ii])[:k]]]=1
    return lab
def rank_head(pool,y):
    heads=store.samples.iloc[pool]['IL_head_name'].astype(str).to_numpy(); r=np.zeros(len(pool),dtype=np.float32)
    for h in np.unique(heads):
        ii=np.where(heads==h)[0]; r[ii]=rankdata(y[ii])/len(ii)
    return r
P={}; rows=[]; t0=time.time()
for si,task in enumerate(tasks):
    te=task['test_idx']; pool=np.concatenate([task['train_idx'],task['val_idx']]); dfte=store.samples.iloc[te]; dfp=store.samples.iloc[pool]
    for cell in ['HeLa','RAW264.7']:
        pm=dfp['model_type'].to_numpy()==cell; tm=dfte['model_type'].to_numpy()==cell
        pidx=pool[pm]; tidx=te[tm]; p_ust=[]
        # per-head top-decile classifier
        lab=labels_head(pidx,store.y[pidx])
        m=xgb.XGBClassifier(n_estimators=500,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=0,tree_method='hist',eval_metric='logloss'); m.fit(Xuf[pidx],lab); p=m.predict_proba(Xuf[tidx])[:,1]; P[f's{si}|{cell}|xgb_clf_head']=p.astype(np.float32)
        m=CatBoostClassifier(iterations=600,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=0,verbose=0,thread_count=20,task_type='GPU',devices='0:0'); m.fit(Xuf[pidx],lab); p=m.predict_proba(Xuf[tidx])[:,1]; P[f's{si}|{cell}|cat_clf_head']=p.astype(np.float32)
        # per-head rank target
        rt=rank_head(pidx,store.y[pidx])
        m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=0,tree_method='hist'); m.fit(Xuf[pidx],rt); p=m.predict(Xuf[tidx]); P[f's{si}|{cell}|xgb_rankhead']=p.astype(np.float32)
        # multi-seed ET/XGB/Cat seeds1-2
        for seed in [1,2]:
            m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=seed); m.fit(Xuf[pidx],store.y[pidx]); P[f's{si}|{cell}|et_uf|s{seed}']=m.predict(Xuf[tidx]).astype(np.float32)
            m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(Xuf[pidx],store.y[pidx]); P[f's{si}|{cell}|xgb_reg_uf|s{seed}']=m.predict(Xuf[tidx]).astype(np.float32)
            m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(Xmix[pidx],store.y[pidx]); P[f's{si}|{cell}|xgb_reg_mix|s{seed}']=m.predict(Xmix[tidx]).astype(np.float32)
        np.savez_compressed(WORK_ROOT/'results'/'agile_cellspec2_preds.npz',**P)
        print('split',si,cell,'done',round(time.time()-t0,0),flush=True)
print('saved')
