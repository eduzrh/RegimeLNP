import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, WORK_ROOT
from regimelnp import metrics
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier, RandomForestRegressor
from sklearn.decomposition import PCA
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
maccs=B['maccs']; fp=B['il_fp'].astype(np.float32)
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
views={
 'rich':B['rich'],
 'rich_fp':np.concatenate([B['rich'],maccs,fp],1),
 'rich_fp_frag':np.concatenate([B['rich'],maccs,fp,frag],1),
 'rich_unit_frag_emb':np.concatenate([B['rich'],unit,frag,cb64,mf64],1),
 'rich_unit_mix_frag_emb':np.concatenate([B['rich'],unit,mix,frag,cb64,mf64],1),
}
tasks=[store.task(f'agile_s{i}') for i in range(5)]
def labels_top_cell(pool):
    df=store.samples.iloc[pool]; cells=df['model_type'].to_numpy(); yy=store.y[pool]
    lab=np.zeros(len(pool),dtype=np.int8)
    for cell in ['HeLa','RAW264.7']:
        idx=np.where(cells==cell)[0]; k=max(1,int(round(0.1*len(idx)))); order=idx[np.argsort(-yy[idx])]; lab[order[:k]]=1
    return lab
def fit_pred(kind, X, pool, te, seed=0):
    if kind=='lgb_reg':
        m=lgb.LGBMRegressor(n_estimators=600,learning_rate=.05,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=4,n_jobs=10,random_state=seed,verbose=-1); m.fit(X[pool],store.y[pool]); return m.predict(X[te])
    if kind=='lgb_clf':
        lab=labels_top_cell(pool); m=lgb.LGBMClassifier(n_estimators=500,learning_rate=.05,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=4,n_jobs=10,random_state=seed,verbose=-1); m.fit(X[pool],lab); return m.predict_proba(X[te])[:,1]
    if kind=='lgb_rank':
        df=store.samples.iloc[pool]; cellv=(df['model_type'].to_numpy()=='HeLa').astype(int); order=np.argsort(cellv,kind='stable'); inv=np.argsort(order)
        Xs=X[pool][order]; ys=store.y[pool][order]; cells=cellv[order]; yy=np.zeros(len(ys),dtype=int)
        for c in [0,1]:
            mm=cells==c; r=rankdata(ys[mm]); yy[mm]=np.minimum(4,(r/len(r)*5).astype(int))
        gs=pd.Series(cells).value_counts().sort_index().values
        m=lgb.LGBMRanker(objective='lambdarank',n_estimators=600,learning_rate=.05,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=4,n_jobs=10,random_state=seed,verbose=-1,label_gain=[0,1,2,3,4]); m.fit(Xs,yy,group=gs); return m.predict(X[te])
    if kind=='xgb_reg':
        m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=10,random_state=seed,tree_method='hist'); m.fit(X[pool],store.y[pool]); return m.predict(X[te])
    if kind=='xgb_clf':
        lab=labels_top_cell(pool); m=xgb.XGBClassifier(n_estimators=500,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=10,random_state=seed,tree_method='hist',eval_metric='logloss'); m.fit(X[pool],lab); return m.predict_proba(X[te])[:,1]
    if kind=='et_reg':
        m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=.3,n_jobs=10,random_state=seed); m.fit(X[pool],store.y[pool]); return m.predict(X[te])
    if kind=='et_clf':
        lab=labels_top_cell(pool); m=ExtraTreesClassifier(n_estimators=250,min_samples_leaf=2,max_features=.3,n_jobs=10,random_state=seed); m.fit(X[pool],lab); return m.predict_proba(X[te])[:,1]
    if kind=='cat_reg':
        m=CatBoostRegressor(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=10,task_type='GPU',devices='0:0'); m.fit(X[pool],store.y[pool]); return m.predict(X[te])
    if kind=='cat_clf':
        lab=labels_top_cell(pool); m=CatBoostClassifier(iterations=600,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=10,task_type='GPU',devices='0:0'); m.fit(X[pool],lab); return m.predict_proba(X[te])[:,1]
specs=[
 ('lgb_rich_fp','rich_fp','lgb_reg'),('lgb_clf_rich_fp','rich_fp','lgb_clf'),('lgb_rank_rich_fp','rich_fp','lgb_rank'),
 ('xgb_rich_fp','rich_fp','xgb_reg'),('xgb_clf_rich_fp','rich_fp','xgb_clf'),('et_rich_fp','rich_fp','et_reg'),('et_clf_rich_fp','rich_fp','et_clf'),
 ('cat_rich_fp','rich_fp','cat_reg'),('cat_clf_rich_fp','rich_fp','cat_clf'),
 ('lgb_uf_mf_frag_emb','rich_unit_mix_frag_emb','lgb_reg'),('xgb_uf_mf_frag_emb','rich_unit_mix_frag_emb','xgb_reg'),
 ('xgb_clf_uf_mf','rich_unit_mix_frag_emb','xgb_clf'),('lgb_rank_uf_mf','rich_unit_mix_frag_emb','lgb_rank'),
]
def avg_metrics(si,pred):
    te=tasks[si]['test_idx']; df=store.samples.iloc[te]; y=store.y[te]; g=store.group_id[te]
    vals={}
    for cell in ['HeLa','RAW264.7']:
        m=df['model_type'].to_numpy()==cell; vals[cell]=metrics.evaluate_group(y[m],pred[m],g[m],min_size=10)
    return {k:float(np.mean([vals[c][k] for c in vals])) for k in ['spearman','ndcg10','hr10','rmse','ef10']}
P={}; rows=[]; t0=time.time()
for si,task in enumerate(tasks):
    pool=np.concatenate([task['train_idx'],task['val_idx']]); te=task['test_idx']
    for name,view,kind in specs:
        X=views[view]
        p=fit_pred(kind,X,pool,te,seed=0).astype(np.float32)
        P[f's{si}|{name}']=p
        gm=avg_metrics(si,p); rows.append(dict(split=si,name=name,**gm))
    np.savez_compressed(WORK_ROOT/'results'/'agile_extra_mix_preds.npz',**P)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'agile_extra_mix_metrics.csv',index=False)
    print('split',si,'done',round(time.time()-t0,0),'s',flush=True)
    # print top 5 so far summary
    dd=pd.DataFrame(rows).groupby('name')[['spearman','ndcg10','hr10']].mean().sort_values('spearman',ascending=False).head(5)
    print(dd.round(4).to_string(),flush=True)
print('saved')
