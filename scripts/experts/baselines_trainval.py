import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from scipy.stats import rankdata
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

store=get_store(); B=build_blocks(store); X=B['rich']
seeds=[0,1,2]
rows=[]; P={}
def fit_pred(name, idx, te):
    acc=np.zeros(len(te),dtype=np.float64)
    for seed in seeds:
        if name=='et':
            m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=20,random_state=seed)
        elif name=='rf':
            m=RandomForestRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=20,random_state=seed)
        elif name=='xgb':
            m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,reg_lambda=4.0,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist')
        elif name=='lgbm':
            m=lgb.LGBMRegressor(n_estimators=800,num_leaves=31,learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,reg_lambda=4.0,n_jobs=20,random_state=seed,verbosity=-1)
        elif name=='cat':
            m=CatBoostRegressor(iterations=900,depth=6,learning_rate=0.05,l2_leaf_reg=8.0,random_seed=seed,verbose=0,thread_count=16,task_type='GPU',devices='0:0')
        m.fit(X[idx],store.y[idx]); p=m.predict(X[te]); acc+=rankdata(p)/len(p)
    return (acc/len(seeds)).astype(np.float32)

# cross_amine / strict
t=store.task('cross_amine'); st=store.task('strict_headgroup'); tr,va=t['train_idx'],t['val_idx']; pool=np.concatenate([tr,va]); te_ca=t['test_idx']; te_st=st['test_idx']
t0=time.time()
for name in ['et','rf','xgb','cat']:
    pca=fit_pred(name,pool,te_ca); pst=fit_pred(name,pool,te_st)
    P[f'cross_amine|{name}']=pca; P[f'strict_headgroup|{name}']=pst
    for tname,task,p in [('cross_amine',t,pca),('strict_headgroup',st,pst)]:
        _,gm=eval_task(store,task,p); rows.append(dict(protocol=tname,model=name,**gm))
        print(f'{name:5s} {tname:16s} rho={gm["spearman"]:.4f} ndcg={gm["ndcg10"]:.4f} hr={gm["hr10"]:.4f} rmse={gm["rmse"]:.4f} ({time.time()-t0:.0f}s)',flush=True)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'baselines_trainval.csv',index=False)
# AGILE
for si in range(5):
    t=store.task(f'agile_s{si}'); pool=np.concatenate([t['train_idx'],t['val_idx']]); te=t['test_idx']
    for name in ['et','rf','xgb','cat']:
        p=fit_pred(name,pool,te); P[f'agile_s{si}|{name}']=p
        _,gm=eval_task(store,t,p); rows.append(dict(protocol='agile',task=f'agile_s{si}',model=name,**gm))
        print(f'{name:5s} agile_s{si} rho={gm["spearman"]:.4f} ndcg={gm["ndcg10"]:.4f} hr={gm["hr10"]:.4f}',flush=True)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'baselines_trainval.csv',index=False)
# LOSO
for study in ['LM_2019','SL_2020','BL_2023','ZC_2023']:
    t=store.task(f'{study}_fold0'); te=t['test_idx']; pool=np.where(store.samples['study'].astype(str).values!=study)[0]
    for name in ['et','rf','xgb','cat']:
        p=fit_pred(name,pool,te); P[f'{study}|{name}']=p
        for f in range(5):
            tf=store.task(f'{study}_fold{f}'); _,gm=eval_task(store,tf,p)
            rows.append(dict(protocol='loso',task=f'{study}_fold{f}',study=study,model=name,**gm))
        print(f'{name:5s} {study} last rho={gm["spearman"]:.4f} ndcg={gm["ndcg10"]:.4f} hr={gm["hr10"]:.4f}',flush=True)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'baselines_trainval.csv',index=False)
np.savez_compressed(WORK_ROOT/'results'/'baselines_trainval_preds.npz',**P)
print('done')
