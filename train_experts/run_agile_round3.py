import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, WORK_ROOT
from regimelnp import metrics
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.decomposition import PCA
import xgboost as xgb
from catboost import CatBoostRegressor
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
maccs=B['maccs']; fp=B['il_fp'].astype(np.float32)
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
views={
 'uf':np.concatenate([B['rich'],unit,frag,cb64,mf64],1),
 'mix':np.concatenate([B['rich'],unit,mix,frag,cb64,mf64],1),
 'fpuf':np.concatenate([B['rich'],maccs,fp,unit,frag],1),
}
tasks=[store.task(f'agile_s{i}') for i in range(5)]
def fit(kind,X,pidx,tidx,seed=0):
    y=store.y[pidx]; Xp=X[pidx]; Xt=X[tidx]
    if kind.startswith('xgb'):
        params=dict(n_estimators=600,learning_rate=.05,subsample=.8,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist')
        if 'd4' in kind: params.update(max_depth=4,colsample_bytree=.4,reg_lambda=8,min_child_weight=8)
        elif 'd7' in kind: params.update(max_depth=7,colsample_bytree=.5)
        else: params.update(max_depth=6,colsample_bytree=.5)
        t=y
        if 'rank' in kind: t=rankdata(y)/len(y)
        if 'centhead' in kind:
            t=y.copy(); heads=store.samples.iloc[pidx]['IL_head_name'].astype(str).to_numpy()
            for h in np.unique(heads):
                m=heads==h; t[m]=t[m]-t[m].mean()
        if 'clf' in kind:
            lab=np.zeros(len(y),dtype=np.int8); k=max(1,int(round(.1*len(y)))); lab[np.argsort(-y)[:k]]=1
            m=xgb.XGBClassifier(**{k:v for k,v in params.items() if k!='base_score'},eval_metric='logloss').fit(Xp,lab); return m.predict_proba(Xt)[:,1]
        m=xgb.XGBRegressor(**params).fit(Xp,t); return m.predict(Xt)
    if kind=='cat':
        m=CatBoostRegressor(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=20,task_type='GPU',devices='0:0').fit(Xp,y); return m.predict(Xt)
    if kind=='et':
        m=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=seed).fit(Xp,y); return m.predict(Xt)
    if kind=='rf':
        m=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=seed).fit(Xp,y); return m.predict(Xt)
specs=[
 ('xgb_mix_d4','mix','xgb_d4'),('xgb_mix_d7','mix','xgb_d7'),('xgb_mix_d6','mix','xgb_d6'),
 ('xgb_uf_d4','uf','xgb_d4'),('xgb_uf_d7','uf','xgb_d7'),
 ('xgb_mix_rank','mix','xgb_rank'),('xgb_mix_centhead','mix','xgb_centhead'),
 ('xgb_mix_clf','mix','xgb_clf'),
 ('cat_mix','mix','cat'),('et_mix','mix','et'),('rf_mix','mix','rf'),
 ('xgb_fpuf','fpuf','xgb_d6'),
]
P={}; rows=[]; t0=time.time()
for si,task in enumerate(tasks):
    te=task['test_idx']; pool=np.concatenate([task['train_idx'],task['val_idx']])
    dfte=store.samples.iloc[te]; dfp=store.samples.iloc[pool]
    for cell in ['HeLa','RAW264.7']:
        pidx=pool[dfp['model_type'].to_numpy()==cell]; tidx=te[dfte['model_type'].to_numpy()==cell]
        for name,vn,kind in specs:
            p=fit(kind,views[vn],pidx,tidx,seed=0).astype(np.float32)
            P[f's{si}|{cell}|{name}']=p
            gm=metrics.evaluate_group(store.y[tidx],p,store.group_id[tidx],min_size=10)
            rows.append(dict(split=si,cell=cell,name=name,**gm))
        np.savez_compressed(WORK_ROOT/'results'/'agile_round3_preds.npz',**P)
        pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'agile_round3_metrics.csv',index=False)
        print('split',si,cell,'done',round(time.time()-t0,0),'s',flush=True)
print('saved')
