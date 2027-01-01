import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import rankdata
import xgboost as xgb
from catboost import CatBoostRegressor

F=WORK_ROOT/'features'
store=get_store(); B=build_blocks(store)
frag=np.load(F/'frag_ht_feats.npy')
views={'rich':B['rich'],'rich_frag':np.concatenate([B['rich'],frag],1)}
studies=['LM_2019','SL_2020','BL_2023','ZC_2023']
seeds=[0,1,2]
P={}; rows=[]
for study in studies:
    task=store.task(f'{study}_fold0')
    # full trainval pool = all rows not held-out study
    study_arr=store.samples['study'].astype(str).values
    pool=np.where(study_arr!=study)[0]
    te=task['test_idx']
    print(f'\n==== {study} pool={len(pool)} test={len(te)} ====',flush=True)
    for mname,view in [('et_rich','rich'),('et_frag','rich_frag'),('xgb_rich','rich'),('xgb_frag','rich_frag'),('cat_frag','rich_frag')]:
        X=views[view]; preds=[]
        t0=time.time()
        for seed in seeds:
            if mname.startswith('et'):
                m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=20,random_state=seed)
                m.fit(X[pool],store.y[pool]); p=m.predict(X[te])
            elif mname.startswith('xgb'):
                m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,reg_lambda=4.0,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist')
                m.fit(X[pool],store.y[pool]); p=m.predict(X[te])
            elif mname.startswith('cat'):
                m=CatBoostRegressor(iterations=700,depth=6,learning_rate=0.05,l2_leaf_reg=8.0,random_seed=seed,verbose=0,thread_count=16,task_type='GPU',devices='0:0')
                m.fit(X[pool],store.y[pool]); p=m.predict(X[te])
            preds.append(rankdata(p)/len(p))
        pm=np.mean(preds,0).astype(np.float32)
        P[f'{study}|{mname}']=pm
        # evaluate full metrics per task fold0 (same for all folds)
        gm=task
        # create fake task for all 5 folds using same test preds
        vals=[]
        for f in range(5):
            tf=store.task(f'{study}_fold{f}')
            # only valid if test_idx same (it is canonical subset)
            _,g=eval_task(store,tf,pm); vals.append(g)
        d=pd.DataFrame(vals)
        print(f'{mname:10s} rho={d.spearman.mean():.4f} ndcg={d.ndcg10.mean():.4f} hr={d.hr10.mean():.4f} rmse={d.rmse.mean():.4f} ({time.time()-t0:.0f}s)',flush=True)
        rows.append(dict(study=study,model=mname,**d.mean().to_dict()))
        pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'loso_final_scores.csv',index=False)
        np.savez_compressed(WORK_ROOT/'results'/'loso_final_preds.npz',**P)
print('done')
