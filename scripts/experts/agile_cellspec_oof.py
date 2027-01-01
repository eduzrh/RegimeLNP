import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, WORK_ROOT
from sklearn.model_selection import GroupKFold
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.decomposition import PCA
import xgboost as xgb
from catboost import CatBoostRegressor, CatBoostClassifier
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
views={
 'rich_unit_frag_emb':np.concatenate([B['rich'],unit,frag,cb64,mf64],1),
 'rich_unit_mix_frag_emb':np.concatenate([B['rich'],unit,mix,frag,cb64,mf64],1),
}
specs=[('et_uf','rich_unit_frag_emb','et_reg'),('cat_clf_uf','rich_unit_frag_emb','cat_clf'),('xgb_clf_uf','rich_unit_frag_emb','xgb_clf'),('xgb_reg_mix','rich_unit_mix_frag_emb','xgb_reg'),('cat_reg_mix','rich_unit_mix_frag_emb','cat_reg'),('cat_uf','rich_unit_frag_emb','cat_reg')]
tasks=[store.task(f'agile_s{i}') for i in range(5)]
def fit_pred(kind,X,train_idx,val_idx,seed=0):
    y=store.y[train_idx]
    if kind=='xgb_reg':
        m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(X[train_idx],y); return m.predict(X[val_idx])
    if kind=='xgb_clf':
        lab=np.zeros(len(train_idx),dtype=np.int8); k=max(1,int(round(.1*len(train_idx)))); lab[np.argsort(-y)[:k]]=1
        m=xgb.XGBClassifier(n_estimators=500,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist',eval_metric='logloss'); m.fit(X[train_idx],lab); return m.predict_proba(X[val_idx])[:,1]
    if kind=='et_reg':
        m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=seed); m.fit(X[train_idx],y); return m.predict(X[val_idx])
    if kind=='cat_reg':
        m=CatBoostRegressor(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=20,task_type='GPU',devices='0:0'); m.fit(X[train_idx],y); return m.predict(X[val_idx])
    if kind=='cat_clf':
        lab=np.zeros(len(train_idx),dtype=np.int8); k=max(1,int(round(.1*len(train_idx)))); lab[np.argsort(-y)[:k]]=1
        m=CatBoostClassifier(iterations=600,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=20,task_type='GPU',devices='0:0'); m.fit(X[train_idx],lab); return m.predict_proba(X[val_idx])[:,1]
P={}; t0=time.time()
for si,task in enumerate(tasks):
    pool=np.concatenate([task['train_idx'],task['val_idx']]); dfp=store.samples.iloc[pool]
    for cell in ['HeLa','RAW264.7']:
        pm=(dfp['model_type'].to_numpy()==cell); pidx=pool[pm]
        P[f'pool|{si}|{cell}']=pidx
        heads=store.samples.iloc[pidx]['IL_head_name'].astype(str).to_numpy()
        codes,_=pd.factorize(heads); folds=list(GroupKFold(n_splits=4).split(pidx,groups=codes))
        for name,view,kind in specs:
            X=views[view]; oof=np.zeros(len(pidx),dtype=np.float32)
            for tri,vai in folds:
                oof[vai]=fit_pred(kind,X,pidx[tri],pidx[vai],seed=0)
            P[f'oof|{si}|{cell}|{name}']=oof.astype(np.float32)
        np.savez_compressed(WORK_ROOT/'results'/'agile_cellspec_oof.npz',**P)
        print('split',si,cell,'done',round(time.time()-t0,0),'s',flush=True)
print('saved')
