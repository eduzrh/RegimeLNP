import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.decomposition import PCA
from scipy.stats import rankdata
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
 'rich_unit':np.concatenate([B['rich'],unit],1),
 'rich_unit_mix_frag_emb':np.concatenate([B['rich'],unit,mix,frag,cb64,mf64],1),
}
studies=['LM_2019','SL_2020','BL_2023','ZC_2023']; y=store.y
P={}; rows=[]; t0=time.time()
for study in studies:
    task=store.task(f'{study}_fold0'); pool=np.where(store.samples['study'].astype(str).values!=study)[0]; te=task['test_idx']
    print(f'\n== {study} pool={len(pool)} test={len(te)} ==',flush=True)
    g=store.group_id[pool]
    def rank_target(idx,gg):
        r=np.zeros(len(idx),dtype=np.float32)
        for gv in np.unique(gg):
            m=np.where(gg==gv)[0]; r[m]=rankdata(y[idx][m])/len(m)
        return r
    def cent_target(idx,gg):
        t=y[idx].copy()
        for gv in np.unique(gg):
            m=gg==gv; t[m]-=t[m].mean()
        return t
    yt_rank=rank_target(pool,g); yt_cent=cent_target(pool,g)
    # models specs: name, fn pred, params
    specs=[]
    for seed in [0,1]:
        specs.append((f'xgb_frag_ranky_s{seed}','rich_frag','ranky',seed))
        specs.append((f'xgb_frag_cent_s{seed}','rich_frag','cent',seed))
        specs.append((f'xgb_umf_raw_s{seed}','rich_unit_mix_frag_emb','raw',seed))
        specs.append((f'lgb_frag_raw_s{seed}','rich_frag','raw',seed))
        specs.append((f'lgb_frag_ranky_s{seed}','rich_frag','ranky',seed))
    for name,vn,target,seed in specs:
        X=views[vn]; tt=y[pool] if target=='raw' else (yt_rank if target=='ranky' else yt_cent)
        if name.startswith('xgb'):
            m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist')
        else:
            m=lgb.LGBMRegressor(n_estimators=800,learning_rate=.04,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=5,n_jobs=20,random_state=seed,verbose=-1)
        m.fit(X[pool],tt); p=m.predict(X[te]); P[f'los|{study}|{name}']=rankdata(p).astype(np.float32)
    # cat raw 1 seed
    m=CatBoostRegressor(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=0,verbose=0,thread_count=20,task_type='GPU',devices='0:0').fit(views['rich_frag'][pool],y[pool])
    P[f'los|{study}|cat_frag_raw']=rankdata(m.predict(views['rich_frag'][te])).astype(np.float32)
    # evaluate all stored for study via task folds
    for k in list(P.keys()):
        if not k.startswith(f'los|{study}|'): continue
        pm=P[k]; vals=[]
        for fi in range(5):
            tf=store.task(f'{study}_fold{fi}'); vals.append(eval_task(store,tf,pm)[1])
        d=pd.DataFrame(vals); rows.append(dict(study=study,name=k.split('|')[-1],rho=d.spearman.mean(),ndcg=d.ndcg10.mean(),hr=d.hr10.mean(),rmse=d.rmse.mean(),ef=d.ef10.mean()))
        print(f'{k.split("|")[-1]:22s} {d.spearman.mean():.4f}/{d.ndcg10.mean():.4f}/{d.hr10.mean():.4f}/{d.rmse.mean():.4f} ({time.time()-t0:.0f}s)',flush=True)
        pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'loso_refined_metrics.csv',index=False); np.savez_compressed(WORK_ROOT/'results'/'loso_refined_preds.npz',**P)
print('done')
