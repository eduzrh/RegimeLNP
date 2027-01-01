import sys, os, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from scipy.stats import rankdata
import xgboost as xgb
from catboost import CatBoostRegressor
from concurrent.futures import ThreadPoolExecutor

F = WORK_ROOT / 'features'
store = get_store(); B = build_blocks(store)
unit = np.load(F/'unit_agg.npy'); mix = np.load(F/'mix_feat.npy'); frag = np.load(F/'frag_ht_feats.npy')
cb = np.load(F/'il_chemberta.npy')[store.il_id]; mf = np.load(F/'il_molformer.npy')[store.il_id]
from sklearn.decomposition import PCA
cb64 = PCA(n_components=64, random_state=0, svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64 = PCA(n_components=64, random_state=0, svd_solver='randomized').fit_transform(mf).astype(np.float32)
views = {
 'rich': B['rich'],
 'rich_unit': np.concatenate([B['rich'], unit],1),
 'rich_unit_mix_frag': np.concatenate([B['rich'], unit, mix, frag],1),
 'rich_unit_mix_emb': np.concatenate([B['rich'], unit, mix, cb64, mf64],1),
 'rich_unit_mix_frag_emb': np.concatenate([B['rich'], unit, mix, frag, cb64, mf64],1),
}
tasks=[store.task(f'agile_s{i}') for i in range(5)]

def fit_pred(cand, X, pool, te, seeds=(0,)):
    nn=len(te); acc=np.zeros(nn,dtype=np.float64)
    for seed in seeds:
        if cand=='ridge_rich':
            sc=StandardScaler().fit(X[pool]); m=Ridge(alpha=3000); m.fit(sc.transform(X[pool]), store.y[pool]); p=m.predict(sc.transform(X[te]))
        elif cand.startswith('xgb'):
            kw=dict(n_estimators=600,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.5,reg_lambda=4.0,min_child_weight=4,n_jobs=16,random_state=seed,tree_method='hist')
            m=xgb.XGBRegressor(**kw); m.fit(X[pool], store.y[pool]); p=m.predict(X[te])
        elif cand.startswith('cat'):
            kw=dict(iterations=700,depth=6,learning_rate=0.05,l2_leaf_reg=8.0,random_seed=seed,verbose=0,thread_count=12,task_type='GPU',devices='0:0')
            m=CatBoostRegressor(**kw); m.fit(X[pool], store.y[pool]); p=m.predict(X[te])
        elif cand.startswith('et'):
            m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=16,random_state=seed); m.fit(X[pool], store.y[pool]); p=m.predict(X[te])
        elif cand.startswith('rf'):
            m=RandomForestRegressor(n_estimators=250,min_samples_leaf=2,max_features=0.3,n_jobs=16,random_state=seed); m.fit(X[pool], store.y[pool]); p=m.predict(X[te])
        else: raise ValueError(cand)
        acc += rankdata(p)/len(p)
    return (acc/len(seeds)).astype(np.float32)

cand_view = {
 'ridge_rich': 'rich',
 'xgb_unit_emb': 'rich_unit_mix_emb',
 'xgb_unit_frag_emb': 'rich_unit_mix_frag_emb',
 'cat_unit_frag_emb': 'rich_unit_mix_frag_emb',
 'et_unit_frag_emb': 'rich_unit_mix_frag_emb',
 'rf_unit_frag': 'rich_unit_mix_frag',
}
cands=list(cand_view)
all_oof={}; all_test={}; oof_heads={}
for si, task in enumerate(tasks):
    tr,va,te = task['train_idx'], task['val_idx'], task['test_idx']
    pool=np.concatenate([tr,va])
    heads=store.samples.iloc[pool]['IL_head_name'].astype(str).to_numpy()
    gkf=GroupKFold(n_splits=4)
    folds=list(gkf.split(pool, groups=heads))
    oof={c:np.zeros(len(pool),dtype=np.float32) for c in cands}
    print(f'\n=== agile_s{si} pool={len(pool)} heads={len(set(heads))} folds={[len(f[1]) for f in folds]} ===', flush=True)
    for fi,(tri,vai) in enumerate(folds):
        t0=time.time()
        for c in cands:
            X=views[cand_view[c]]
            p=fit_pred(c, X, pool[tri], pool[vai], seeds=(0,))
            oof[c][vai]=p
        print(f' fold{fi} done {time.time()-t0:.0f}s', flush=True)
    for c in cands:
        all_oof[f'oof|{si}|{c}']=oof[c]
    # final test predictions on full pool
    for c in cands:
        X=views[cand_view[c]]
        seeds=(0,1) if c in ['xgb_unit_emb','xgb_unit_frag_emb','cat_unit_frag_emb'] else (0,)
        t0=time.time(); p=fit_pred(c, X, pool, te, seeds=seeds); all_test[f'test|{si}|{c}']=p
        print(f' final {c:22s} {time.time()-t0:.0f}s', flush=True)
    all_oof[f'pool|{si}']=pool
    all_oof[f'heads|{si}']=heads
np.savez_compressed(WORK_ROOT/'results'/'agile_oof_results.npz', **all_oof, **all_test)
print('saved agile_oof_results.npz', flush=True)
