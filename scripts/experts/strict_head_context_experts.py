import sys, os, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy'); fext=np.load(F/'frag_ext_feats.npy')
meta=json.load(open(F/'frag_ext_meta.json')); names=meta['names']
maccs=B['maccs']; fp=B['il_fp'].astype(np.float32)
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
tail_idx=[i for i,n in enumerate(names) if n.startswith('tail')]
head_idx=[i for i,n in enumerate(names) if n.startswith('head')]
link_idx=[i for i,n in enumerate(names) if n.startswith('linker')]
print('idx',len(tail_idx),len(head_idx),len(link_idx),flush=True)
views={
 'rich_fext':np.concatenate([B['rich'],fext],1),
 'rich_ufext':np.concatenate([B['rich'],unit,fext],1),
 'rich_fext_emb':np.concatenate([B['rich'],fext,cb64,mf64],1),
 'tail_ctx':np.concatenate([B['rich_ctx'],fext[:,tail_idx]],1),
 'head_ctx':np.concatenate([B['rich_ctx'],fext[:,head_idx]],1),
}
ca=store.task('cross_amine'); st=store.task('strict_headgroup'); tr=ca['train_idx']; va=ca['val_idx']; pool=np.concatenate([tr,va]); te=st['test_idx']; te_ca=ca['test_idx']; y=store.y
g_pool=store.group_id[pool]
def rank_target(idx,g):
    r=np.zeros(len(idx),dtype=np.float32)
    for gg in np.unique(g):
        m=np.where(g==gg)[0]; r[m]=rankdata(y[idx][m])/len(m)
    return r
def cent_target(idx,g):
    t=y[idx].copy()
    for gg in np.unique(g):
        m=g==gg; t[m]=t[m]-t[m].mean()
    return t
P={}; rows=[]; t0=time.time()
def save(name,pst,pca):
    P[f'st|{name}']=rankdata(pst).astype(np.float32); P[f'ca|{name}']=rankdata(pca).astype(np.float32)
    _,gs=eval_task(store,st,P[f'st|{name}']); _,gc=eval_task(store,ca,P[f'ca|{name}'])
    rows.append(dict(name=name,st_rho=gs['spearman'],st_ndcg=gs['ndcg10'],st_hr=gs['hr10'],st_rmse=gs['rmse'],ca_rho=gc['spearman'],ca_ndcg=gc['ndcg10'],ca_hr=gc['hr10'],ca_rmse=gc['rmse']))
    print(f'{name:26s} ST {gs["spearman"]:.4f}/{gs["ndcg10"]:.4f}/{gs["hr10"]:.4f}/{gs["rmse"]:.4f} | CA {gc["spearman"]:.4f}/{gc["ndcg10"]:.4f}/{gc["hr10"]:.4f} ({time.time()-t0:.0f}s)',flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'strict_head_ctx_preds.npz',**P)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'strict_head_ctx_metrics.csv',index=False)
def run_xgb(X,name,target='raw',depth=6,n=800):
    t=y[pool]
    if target=='ranky': t=rank_target(pool,g_pool)
    elif target=='cent': t=cent_target(pool,g_pool)
    m=xgb.XGBRegressor(n_estimators=n,max_depth=depth,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=1,tree_method='hist')
    m.fit(X[pool],t); save(name,m.predict(X[te]),m.predict(X[te_ca]))
# main new views
X=views['rich_fext']
for t in ['raw','ranky','cent']: run_xgb(X,f'xgb_fext_{t}',t)
run_xgb(views['rich_ufext'],'xgb_ufext_raw','raw')
run_xgb(views['rich_ufext'],'xgb_ufext_ranky','ranky')
run_xgb(views['rich_fext_emb'],'xgb_fextemb_raw','raw')
# lgbm
for t in ['raw','ranky']:
    tt=y[pool] if t=='raw' else rank_target(pool,g_pool)
    m=lgb.LGBMRegressor(n_estimators=800,learning_rate=.04,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=5,n_jobs=20,random_state=1,verbose=-1).fit(X[pool],tt)
    save(f'lgb_fext_{t}',m.predict(X[te]),m.predict(X[te_ca]))
# catboost gpu
for vn in ['rich_fext','tail_ctx']:
    for t in ['raw','ranky']:
        tt=y[pool] if t=='raw' else rank_target(pool,g_pool)
        m=CatBoostRegressor(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=1,verbose=0,thread_count=20,task_type='GPU',devices='0:0').fit(views[vn][pool],tt)
        save(f'cat_{vn}_{t}',m.predict(views[vn][te]),m.predict(views[vn][te_ca]))
# ET/RF
for vn in ['rich_fext','tail_ctx']:
    for kind in ['et','rf']:
        M=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=1) if kind=='et' else RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=1)
        M.fit(views[vn][pool],y[pool]); save(f'{kind}_{vn}',M.predict(views[vn][te]),M.predict(views[vn][te_ca]))
# tail-only / head-only XGB
for vn in ['tail_ctx','head_ctx']:
    for t in ['raw','ranky']:
        tt=y[pool] if t=='raw' else rank_target(pool,g_pool)
        m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=6,min_child_weight=6,n_jobs=20,random_state=1,tree_method='hist').fit(views[vn][pool],tt)
        save(f'xgb_{vn}_{t}',m.predict(views[vn][te]),m.predict(views[vn][te_ca]))
# kNN Tanimoto on Morgan FP and cosine on unit_agg
fp32=fp.astype(np.float32); fp_pool=fp32[pool]; fp_te=fp32[te]; fp_ca=fp32[te_ca]
sump=fp_pool.sum(1); s=np.asarray(fp_te @ fp_pool.T); inter=s; union=fp_te.sum(1)[:,None]+sump[None,:]-s; sim=inter/np.maximum(union,1)
print('fp sim done',sim.shape,round(time.time()-t0,0),flush=True)
for k in [5,15,50]:
    idx=np.argpartition(-sim,k,axis=1)[:,:k]; vals=np.take_along_axis(sim,idx,1); yv=y[pool][idx]
    p=(vals*yv).sum(1)/(vals.sum(1)+1e-9)
    # ca similarity separate
    s2=None
    sca=None
    # compute ca separately to avoid huge memory? reuse
    fp_ca32=fp32[te_ca]; s2=np.asarray(fp_ca32 @ fp_pool.T); union2=fp_ca32.sum(1)[:,None]+sump[None,:]-s2; sim2=s2/np.maximum(union2,1)
    idx2=np.argpartition(-sim2,k,axis=1)[:,:k]; vals2=np.take_along_axis(sim2,idx2,1); yv2=y[pool][idx2]; pca=(vals2*yv2).sum(1)/(vals2.sum(1)+1e-9)
    save(f'knn_fp_k{k}',p,pca)
    del sim2
# cosine knn on unit
U=unit.astype(np.float32); Un=U/np.linalg.norm(U,axis=1,keepdims=True)
Up=Un[pool]; Ut=Un[te]; Uc=Un[te_ca]
for k in [15,50]:
    sim=Ut@Up.T; idx=np.argpartition(-sim,k,axis=1)[:,:k]; vals=np.take_along_axis(sim,idx,1); yv=y[pool][idx]; p=(vals*yv).sum(1)/(vals.sum(1)+1e-9)
    sim2=Uc@Up.T; idx2=np.argpartition(-sim2,k,axis=1)[:,:k]; vals2=np.take_along_axis(sim2,idx2,1); yv2=y[pool][idx2]; pca=(vals2*yv2).sum(1)/(vals2.sum(1)+1e-9)
    save(f'knn_unit_k{k}',p,pca)
print('done')
