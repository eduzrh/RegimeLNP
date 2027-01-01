import sys, os, time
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
maccs=B['maccs']; fp=B['il_fp'].astype(np.float32)
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
views={
 'rich_unit_frag_emb':np.concatenate([B['rich'],unit,frag,cb64,mf64],1),
 'rich_unit_mix_frag_emb':np.concatenate([B['rich'],unit,mix,frag,cb64,mf64],1),
 'rich_fp':np.concatenate([B['rich'],maccs,fp],1),
}
tasks=[store.task(f'agile_s{i}') for i in range(5)]
def fit_pred(kind,X,pool,te,cell,seed=0):
    y=store.y[pool]; df=store.samples.iloc[pool]; heads=df['IL_head_name'].astype(str).to_numpy()
    if kind=='xgb_reg':
        m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(X[pool],y); return m.predict(X[te])
    if kind=='xgb_rank':
        r=rankdata(y)/len(y); m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(X[pool],r); return m.predict(X[te])
    if kind=='xgb_cent':
        yc=y.copy()
        for h in np.unique(heads):
            mm=heads==h; 
            if mm.sum()>0: yc[mm]=y[mm]-y[mm].mean()
        m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(X[pool],yc); return m.predict(X[te])
    if kind=='xgb_clf':
        lab=np.zeros(len(pool),dtype=np.int8); k=max(1,int(round(.1*len(pool)))); lab[np.argsort(-y)[:k]]=1
        m=xgb.XGBClassifier(n_estimators=500,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist',eval_metric='logloss'); m.fit(X[pool],lab); return m.predict_proba(X[te])[:,1]
    if kind=='et_reg':
        m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=seed); m.fit(X[pool],y); return m.predict(X[te])
    if kind=='cat_reg':
        m=CatBoostRegressor(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=20,task_type='GPU',devices='0:0'); m.fit(X[pool],y); return m.predict(X[te])
    if kind=='cat_clf':
        lab=np.zeros(len(pool),dtype=np.int8); k=max(1,int(round(.1*len(pool)))); lab[np.argsort(-y)[:k]]=1
        m=CatBoostClassifier(iterations=600,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=20,task_type='GPU',devices='0:0'); m.fit(X[pool],lab); return m.predict_proba(X[te])[:,1]
specs=[('xgb_reg_uf','rich_unit_frag_emb','xgb_reg'),('xgb_rank_uf','rich_unit_frag_emb','xgb_rank'),('xgb_cent_uf','rich_unit_frag_emb','xgb_cent'),('xgb_clf_uf','rich_unit_frag_emb','xgb_clf'),('et_uf','rich_unit_frag_emb','et_reg'),('cat_uf','rich_unit_frag_emb','cat_reg'),('cat_clf_uf','rich_unit_frag_emb','cat_clf'),('xgb_reg_mix','rich_unit_mix_frag_emb','xgb_reg'),('cat_reg_mix','rich_unit_mix_frag_emb','cat_reg'),('xgb_reg_fp','rich_fp','xgb_reg')]
P={}; rows=[]; t0=time.time()
for si,task in enumerate(tasks):
    te=task['test_idx']; pool=np.concatenate([task['train_idx'],task['val_idx']])
    dfte=store.samples.iloc[te]; dfp=store.samples.iloc[pool]
    for cell in ['HeLa','RAW264.7']:
        pm=(dfp['model_type'].to_numpy()==cell); tm=(dfte['model_type'].to_numpy()==cell)
        pidx=pool[pm]; tidx=te[tm]
        for name,view,kind in specs:
            X=views[view]; p=fit_pred(kind,X,pidx,tidx,cell).astype(np.float32)
            P[f's{si}|{cell}|{name}']=p
            gm=metrics.evaluate_group(store.y[tidx],p,store.group_id[tidx],min_size=10)
            rows.append(dict(split=si,cell=cell,name=name,**gm))
        np.savez_compressed(WORK_ROOT/'results'/'agile_cellspec_preds.npz',**P)
        pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'agile_cellspec_metrics.csv',index=False)
    print('split',si,'done',round(time.time()-t0,0),'s',flush=True)
print('saved')
