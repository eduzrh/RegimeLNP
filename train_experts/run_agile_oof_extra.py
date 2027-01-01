import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, WORK_ROOT
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import rankdata
import xgboost as xgb
from catboost import CatBoostRegressor
F=WORK_ROOT/'features'; store=get_store(); B=build_blocks(store)
X=B['rich']
tasks=[store.task(f'agile_s{i}') for i in range(5)]
def fit_pred(cand,pool,te,seeds):
    acc=np.zeros(len(te))
    for seed in seeds:
        if cand=='et_rich':
            m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=16,random_state=seed)
        elif cand=='xgb_rich':
            m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.5,reg_lambda=4.0,min_child_weight=4,n_jobs=16,random_state=seed,tree_method='hist')
        elif cand=='cat_rich':
            m=CatBoostRegressor(iterations=700,depth=6,learning_rate=0.05,l2_leaf_reg=8.0,random_seed=seed,verbose=0,thread_count=12,task_type='GPU',devices='0:0')
        m.fit(X[pool],store.y[pool]); p=m.predict(X[te]); acc+=rankdata(p)/len(p)
    return (acc/len(seeds)).astype(np.float32)
cands=['et_rich','xgb_rich','cat_rich']; all_oof={}; all_test={}; t0=time.time()
for si,task in enumerate(tasks):
    tr,va,te=task['train_idx'],task['val_idx'],task['test_idx']; pool=np.concatenate([tr,va])
    heads=store.samples.iloc[pool]['IL_head_name'].astype(str).to_numpy(); folds=list(GroupKFold(n_splits=4).split(pool,groups=heads))
    oof={c:np.zeros(len(pool),dtype=np.float32) for c in cands}
    for fi,(tri,vai) in enumerate(folds):
        for c in cands:
            oof[c][vai]=fit_pred(c,pool[tri],pool[vai],(0,))
    for c in cands:
        all_oof[f'oof|{si}|{c}']=oof[c]
        all_test[f'test|{si}|{c}']=fit_pred(c,pool,te,(0,1) if c in ['xgb_rich','cat_rich'] else (0,))
    all_oof[f'pool|{si}']=pool; all_oof[f'heads|{si}']=heads
    print('split',si,'done',round(time.time()-t0,1),flush=True)
np.savez_compressed(WORK_ROOT/'results'/'agile_oof_extra.npz',**all_oof,**all_test)
print('saved')
