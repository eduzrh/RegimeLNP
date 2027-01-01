import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, WORK_ROOT
from regimelnp.prepare_data import _head_keys
from sklearn.model_selection import GroupKFold
from scipy.stats import rankdata
import xgboost as xgb
F=WORK_ROOT/'features'
store=get_store(); B=build_blocks(store); frag=np.load(F/'frag_ht_feats.npy')
X=np.concatenate([B['rich'],frag],1)
ca=store.task('cross_amine'); st=store.task('strict_headgroup'); pool=np.concatenate([ca['train_idx'],ca['val_idx']]); te_ca=ca['test_idx']; te_st=st['test_idx']
keys=_head_keys(store.samples); codes,_=pd.factorize(keys.astype(str)); g=codes[pool]
folds=list(GroupKFold(n_splits=5).split(pool,groups=g))
def mk(seed):
    return xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,reg_lambda=4.0,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist')
out={}
t0=time.time()
# OOF with 80% subsample of inner-train
acc=np.zeros(len(pool),dtype=np.float64); rng=np.random.default_rng(0)
for tri,vai in folds:
    sub=rng.choice(len(tri),int(0.8*len(tri)),replace=False)
    tr_idx=pool[tri][sub]
    acc_fold=np.zeros(len(vai))
    for seed in range(2):
        m=mk(seed); m.fit(X[tr_idx],store.y[tr_idx]); p=m.predict(X[pool[vai]]); acc_fold+=rankdata(p)/len(p)
    acc[vai]=acc_fold/2
out['oof|xgb_frag_train']=acc.astype(np.float32)
print('oof done',time.time()-t0,flush=True)
# test train-only official train_idx (3 seeds)
tr=ca['train_idx']
for key,te in [('test_ca',te_ca),('test_st',te_st)]:
    aa=np.zeros(len(te)); accp=np.zeros(len(te))
    for seed in range(3):
        m=mk(seed); m.fit(X[tr],store.y[tr]); p=m.predict(X[te]); accp+=rankdata(p)/len(p)
    out[key+'|xgb_frag_train']=(accp/3).astype(np.float32)
print('test done',time.time()-t0,flush=True)
np.savez_compressed(WORK_ROOT/'results'/'ca_strict_extra.npz',**out)
print('saved')
