import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, ExtraTreesClassifier
from sklearn.decomposition import PCA
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
maccs=B['maccs']; fp=B['il_fp'].astype(np.float32)
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
rich_frag=np.concatenate([B['rich'],frag],1)
rich_frag_emb=np.concatenate([B['rich'],frag,cb64,mf64],1)
rich_uf=np.concatenate([B['rich'],unit,frag],1)
rich_umf=np.concatenate([B['rich'],unit,mix,frag],1)
rich_umfe=np.concatenate([B['rich'],unit,mix,frag,cb64,mf64],1)
rich_fpuf=np.concatenate([B['rich'],maccs,fp,unit,frag],1)
views={'rich_frag':rich_frag,'rich_frag_emb':rich_frag_emb,'rich_uf':rich_uf,'rich_umf':rich_umf,'rich_umfe':rich_umfe,'rich_fpuf':rich_fpuf}
ca=store.task('cross_amine'); st=store.task('strict_headgroup'); tr=ca['train_idx']; va=ca['val_idx']; pool=np.concatenate([tr,va]); te=st['test_idx']; te_ca=ca['test_idx']; y=store.y
g_pool=store.group_id[pool]; g_tr=store.group_id[tr]
# group-balanced weights
cnt=pd.Series(g_pool).map(pd.Series(g_pool).value_counts()).to_numpy(float)
w_is=(1/np.sqrt(cnt)); w_is=w_is/w_is.mean(); w_inv=(1/cnt); w_inv=w_inv/w_inv.mean()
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
def top_label(idx,g):
    lab=np.zeros(len(idx),dtype=np.int8)
    for gg in np.unique(g):
        m=np.where(g==gg)[0]
        if len(m)<5: continue
        k=max(1,int(round(.1*len(m)))); ordm=m[np.argsort(-y[idx][m])]; lab[ordm[:k]]=1
    return lab
P={}; rows=[]; t0=time.time()
def save(name,pst,pca):
    P[f'st|{name}']=rankdata(pst).astype(np.float32); P[f'ca|{name}']=rankdata(pca).astype(np.float32)
    _,gs=eval_task(store,st,P[f'st|{name}']); _,gc=eval_task(store,ca,P[f'ca|{name}'])
    rows.append(dict(name=name,st_rho=gs['spearman'],st_ndcg=gs['ndcg10'],st_hr=gs['hr10'],st_rmse=gs['rmse'],ca_rho=gc['spearman'],ca_ndcg=gc['ndcg10'],ca_hr=gc['hr10']))
    print(f'{name:28s} ST rho={gs["spearman"]:.4f} ndcg={gs["ndcg10"]:.4f} hr={gs["hr10"]:.4f} rmse={gs["rmse"]:.4f} | CA rho={gc["spearman"]:.4f} ndcg={gc["ndcg10"]:.4f} ({time.time()-t0:.0f}s)',flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'strict_forest_preds.npz',**P)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'strict_forest_metrics.csv',index=False)
# 1 linear ridge
for vn in ['rich_frag','rich_uf','rich_frag_emb','rich_umfe']:
    for a in [100.0,1000.0]:
        sc=StandardScaler(); X=views[vn]
        A=sc.fit_transform(X[pool]); Bt=sc.transform(X[te]); Bc=sc.transform(X[te_ca])
        m=Ridge(alpha=a).fit(A,y[pool]); save(f'ridge_{vn}_a{int(a)}',m.predict(Bt),m.predict(Bc))
# 2 XGB group weights & targets on rich_frag
for tname,tt in [('raw',y[pool]),('ranky',rank_target(pool,g_pool)),('cent',cent_target(pool,g_pool)),('clf',top_label(pool,g_pool))]:
    for wname,w in [('w',None),('w_is',w_is),('w_inv',w_inv)]:
        if tname=='clf':
            m=xgb.XGBClassifier(n_estimators=600,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.6,reg_lambda=6,min_child_weight=6,n_jobs=20,random_state=1,tree_method='hist',eval_metric='logloss')
            m.fit(rich_frag[pool],tt,sample_weight=w); pst=m.predict_proba(rich_frag[te])[:,1]; pca=m.predict_proba(rich_frag[te_ca])[:,1]
        else:
            m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.6,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=1,tree_method='hist')
            m.fit(rich_frag[pool],tt,sample_weight=w); pst=m.predict(rich_frag[te]); pca=m.predict(rich_frag[te_ca])
        save(f'xgb_rf_{tname}_{wname}',pst,pca)
# 3 LGBM rich_frag and rich_umfe raw/ranky
for vn in ['rich_frag','rich_umfe']:
    for tname,tt in [('raw',y[pool]),('ranky',rank_target(pool,g_pool))]:
        m=lgb.LGBMRegressor(n_estimators=900,learning_rate=.04,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=5,n_jobs=20,random_state=1,verbose=-1)
        m.fit(views[vn][pool],tt,sample_weight=w_is); save(f'lgb_{vn}_{tname}',m.predict(views[vn][te]),m.predict(views[vn][te_ca]))
# 4 CatBoost GPU rich_frag_emb / rich_umfe raw + ranky
for vn in ['rich_frag_emb','rich_umfe']:
    for tname,tt in [('raw',y[pool]),('ranky',rank_target(pool,g_pool))]:
        m=CatBoostRegressor(iterations=800,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=1,verbose=0,thread_count=20,task_type='GPU',devices='0:0')
        m.fit(views[vn][pool],tt); save(f'cat_{vn}_{tname}',m.predict(views[vn][te]),m.predict(views[vn][te_ca]))
# 5 ET/RF on rich_uf / rich_umf
for vn in ['rich_uf','rich_umf']:
    m=ExtraTreesRegressor(n_estimators=350,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=1).fit(views[vn][pool],y[pool])
    save(f'et_{vn}',m.predict(views[vn][te]),m.predict(views[vn][te_ca]))
    m=RandomForestRegressor(n_estimators=350,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=1).fit(views[vn][pool],y[pool])
    save(f'rf_{vn}',m.predict(views[vn][te]),m.predict(views[vn][te_ca]))
print('done')
