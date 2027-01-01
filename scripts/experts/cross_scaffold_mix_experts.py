import sys, os, time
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
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
views={
 'rich_frag':np.concatenate([B['rich'],frag],1),
 'rich_frag_emb':np.concatenate([B['rich'],frag,cb64,mf64],1),
 'rich_unit':np.concatenate([B['rich'],unit],1),
 'rich_unit_mix_frag':np.concatenate([B['rich'],unit,mix,frag],1),
 'rich_unit_frag_emb':np.concatenate([B['rich'],unit,frag,cb64,mf64],1),
}
cs=store.task('cross_scaffold'); tr=cs['train_idx']; va=cs['val_idx']; pool=np.concatenate([tr,va]); te=cs['test_idx']; y=store.y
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
def save(name,p):
    P[f'cs|{name}']=rankdata(p).astype(np.float32)
    _,gm=eval_task(store,cs,P[f'cs|{name}'])
    rows.append(dict(name=name,**gm))
    print(f'{name:26s} rho={gm["spearman"]:.4f} ndcg={gm["ndcg10"]:.4f} hr={gm["hr10"]:.4f} rmse={gm["rmse"]:.4f} ef={gm["ef10"]:.4f} ({time.time()-t0:.0f}s)',flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'cross_scaffold_mix_preds.npz',**P)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'cross_scaffold_mix_metrics.csv',index=False)
# XGB on rich_frag raw/ranky/cent
for tname in ['raw','ranky','cent']:
    tt=y[pool] if tname=='raw' else (rank_target(pool,store.group_id[pool]) if tname=='ranky' else cent_target(pool,store.group_id[pool]))
    for fitname,idx in [('tv',pool),('tr',tr)]:
        m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.6,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=1,tree_method='hist')
        # if tr, need target recomputed
        if fitname=='tr':
            tt2=y[tr] if tname=='raw' else (rank_target(tr,store.group_id[tr]) if tname=='ranky' else cent_target(tr,store.group_id[tr]))
        else: tt2=tt
        m.fit(views['rich_frag'][idx],tt2); p=m.predict(views['rich_frag'][te])
        if fitname=='tr': P[f'cs|xgb_frag_{tname}|tr']=rankdata(p).astype(np.float32)
        else: save(f'xgb_frag_{tname}|tv',p)
# xgb frag emb / uf emb
for vn in ['rich_frag_emb','rich_unit_frag_emb']:
    for tname in ['raw','ranky']:
        tt=y[pool] if tname=='raw' else rank_target(pool,store.group_id[pool])
        m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=1,tree_method='hist').fit(views[vn][pool],tt)
        save(f'xgb_{vn}_{tname}',m.predict(views[vn][te]))
# lgbm
for tname in ['raw','ranky']:
    tt=y[pool] if tname=='raw' else rank_target(pool,store.group_id[pool])
    m=lgb.LGBMRegressor(n_estimators=800,learning_rate=.04,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=5,n_jobs=20,random_state=1,verbose=-1).fit(views['rich_frag'][pool],tt)
    save(f'lgb_frag_{tname}',m.predict(views['rich_frag'][te]))
# catboost gpu
for tname in ['raw','ranky']:
    tt=y[pool] if tname=='raw' else rank_target(pool,store.group_id[pool])
    m=CatBoostRegressor(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=1,verbose=0,thread_count=20,task_type='GPU',devices='0:0').fit(views['rich_frag'][pool],tt)
    save(f'cat_frag_{tname}',m.predict(views['rich_frag'][te]))
# ET/RF
for vn in ['rich_unit','rich_unit_mix_frag']:
    m=ExtraTreesRegressor(n_estimators=350,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=1).fit(views[vn][pool],y[pool])
    save(f'et_{vn}',m.predict(views[vn][te]))
    m=RandomForestRegressor(n_estimators=350,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=1).fit(views[vn][pool],y[pool])
    save(f'rf_{vn}',m.predict(views[vn][te]))
print('done')
