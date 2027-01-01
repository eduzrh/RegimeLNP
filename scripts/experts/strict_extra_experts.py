import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, ExtraTreesClassifier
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
 'rich_frag':np.concatenate([B['rich'],frag],1),
 'rich_frag_emb':np.concatenate([B['rich'],frag,cb64,mf64],1),
 'rich_unit_frag':np.concatenate([B['rich'],unit,frag],1),
 'rich_unit_frag_emb':np.concatenate([B['rich'],unit,frag,cb64,mf64],1),
 'rich_unit_mix_frag':np.concatenate([B['rich'],unit,mix,frag],1),
 'rich_fp_unit_frag':np.concatenate([B['rich'],maccs,fp,unit,frag],1),
}
ca=store.task('cross_amine'); st=store.task('strict_headgroup'); tr=ca['train_idx']; va=ca['val_idx']; pool=np.concatenate([tr,va]); te=st['test_idx']; te_ca=ca['test_idx']; y=store.y
g_pool=store.group_id[pool]; g_tr=store.group_id[tr]
def make_labels(idx,g):
    lab=np.zeros(len(idx),dtype=np.int8); gs=g
    for gg in np.unique(gs):
        m=np.where(gs==gg)[0]
        if len(m)<5: continue
        k=max(1,int(round(.1*len(m)))); order=m[np.argsort(-y[idx][m])]; lab[order[:k]]=1
    return lab
def make_rank_target(idx,g):
    r=np.zeros(len(idx),dtype=np.float32)
    for gg in np.unique(g):
        m=np.where(g==gg)[0]
        if len(m)==0: continue
        r[m]=rankdata(y[idx][m])/len(m)
    return r
def make_cent_target(idx,g):
    t=y[idx].copy()
    for gg in np.unique(g):
        m=g==gg; t[m]=t[m]-t[m].mean()
    return t
def fit_pred(kind,X,idx,g,seed=0):
    if kind=='cat_reg':
        m=CatBoostRegressor(iterations=800,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=20,task_type='GPU',devices='0:0'); m.fit(X[idx],y[idx]); pf=lambda Z:m.predict(Z)
    elif kind=='cat_clf':
        lab=make_labels(idx,g); m=CatBoostClassifier(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=20,task_type='GPU',devices='0:0'); m.fit(X[idx],lab); pf=lambda Z:m.predict_proba(Z)[:,1]
    elif kind=='xgb_reg':
        m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.6,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(X[idx],y[idx]); pf=lambda Z:m.predict(Z)
    elif kind=='xgb_ranky':
        t=make_rank_target(idx,g); m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.6,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(X[idx],t); pf=lambda Z:m.predict(Z)
    elif kind=='xgb_cent':
        t=make_cent_target(idx,g); m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.6,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(X[idx],t); pf=lambda Z:m.predict(Z)
    elif kind in ('xgb_pair','xgb_ndcg'):
        objective='rank:pairwise' if kind=='xgb_pair' else 'rank:ndcg'
        codes,_=pd.factorize(g); order=np.argsort(codes,kind='stable'); qid=codes[order]
        m=xgb.XGBRanker(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.6,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist',objective=objective)
        m.fit(X[idx][order],y[idx][order],qid=qid); pf=lambda Z:m.predict(Z)
    elif kind=='lgb_rank':
        codes,_=pd.factorize(g); order=np.argsort(codes,kind='stable'); gs=pd.Series(codes[order]).value_counts().sort_index().values
        lab=make_labels(idx,g)[order]  # binary top-decile relevance
        m=lgb.LGBMRanker(objective='lambdarank',n_estimators=700,learning_rate=.05,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=4,n_jobs=20,random_state=seed,verbose=-1,label_gain=[0,1]); m.fit(X[idx][order],lab,group=gs); pf=lambda Z:m.predict(Z)
    elif kind=='et_reg':
        m=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=seed); m.fit(X[idx],y[idx]); pf=lambda Z:m.predict(Z)
    elif kind=='et_clf':
        lab=make_labels(idx,g); m=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=seed); m.fit(X[idx],lab); pf=lambda Z:m.predict_proba(Z)[:,1]
    return pf(X[te]), pf(X[te_ca])
specs=[
 ('cat_frag','rich_frag','cat_reg'),('cat_uf','rich_unit_frag','cat_reg'),('cat_umf','rich_unit_mix_frag','cat_reg'),('cat_clf_frag','rich_frag','cat_clf'),
 ('xgb_frag_emb','rich_frag_emb','xgb_reg'),('xgb_uf_emb','rich_unit_frag_emb','xgb_reg'),('et_frag_emb','rich_frag_emb','et_reg'),
 ('xgb_fpuf','rich_fp_unit_frag','xgb_reg'),('cat_fpuf','rich_fp_unit_frag','cat_reg'),
 ('xgb_pair_frag','rich_frag','xgb_pair'),('xgb_ndcg_frag','rich_frag','xgb_ndcg'),('lgb_rank_frag','rich_frag','lgb_rank'),
 ('xgb_ranky_frag','rich_frag','xgb_ranky'),('xgb_cent_frag','rich_frag','xgb_cent'),
 ('xgb_pair_uf','rich_unit_frag','xgb_pair'),('lgb_rank_uf','rich_unit_frag','lgb_rank'),
]
P={}; rows=[]; t0=time.time()
for name,view,kind in specs:
    X=views[view]
    for fitname,idx,g in [('tv',pool,g_pool),('tr',tr,g_tr)]:
        try:
            pst,pca=fit_pred(kind,X,idx,g)
        except Exception as e:
            print(name,fitname,'ERR',repr(e),flush=True); continue
        P[f'st|{name}|{fitname}']=rankdata(pst).astype(np.float32); P[f'ca|{name}|{fitname}']=rankdata(pca).astype(np.float32)
    if f'st|{name}|tv' in P and f'st|{name}|tr' in P:
        for fn in ['tv','tr','df']:
            p=(rankdata(P[f'st|{name}|tr'])+rankdata(P[f'st|{name}|tv'])) if fn=='df' else P[f'st|{name}|{fn}']
            _,gm=eval_task(store,st,p); rows.append(dict(name=name,fit=fn,**gm))
        print(f'{name:15s} {kind:10s} df rho={rows[-1]["spearman"]:.4f} ndcg={rows[-1]["ndcg10"]:.4f} hr={rows[-1]["hr10"]:.4f} rmse={rows[-1]["rmse"]:.4f} ({time.time()-t0:.0f}s)',flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'strict_frag_embed_preds.npz',**P)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'strict_frag_embed_metrics.csv',index=False)
print('saved')
