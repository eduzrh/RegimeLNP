import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from regimelnp.prepare_data import _head_keys
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import rankdata
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, DataStructs
import xgboost as xgb

F=WORK_ROOT/'features'
store=get_store(); B=build_blocks(store); cache=store.cache
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
oh_cols=[l.strip() for l in (cache/'rich_ctx_onehot_cols.txt').read_text().splitlines()]
def cols_where(want): return [i for i,c in enumerate(oh_cols) if c.split('=')[0] in want]
assay_ctx=cols_where({'Model_type','Model_target','Route_of_administration','Cargo','Cargo_type','readout','Model','Experiment_batching'})
assay_view=np.concatenate([B['base'],B['oh'][:,assay_ctx],B['num']],1)
selfb=np.load(cache/'physchem_block_selfbuilt.npy').astype(np.float32)
cpp_view=selfb[:,217:233]
views={
 'rich':B['rich'],
 'rich_unit':np.concatenate([B['rich'],unit],1),
 'rich_frag':np.concatenate([B['rich'],frag],1),
 'rich_mix_frag':np.concatenate([B['rich'],mix,frag],1),
 'rich_unit_mix_frag':np.concatenate([B['rich'],unit,mix,frag],1),
 'assay_ctx':assay_view,
 'cpp':cpp_view,
}
cands={
 'et_unit':('rich_unit','et',1,3,0.3),
 'et_rich':('rich','et',2,3,0.3),
 'et_frag':('rich_frag','et',1,3,0.3),
 'et_mixfrag':('rich_mix_frag','et',1,2,0.3),
 'xgb_frag':('rich_frag','xgb',2,3,None),
 'xgb_rich':('rich','xgb',2,3,None),
 'xgb_assay':('assay_ctx','xgb',2,3,None),
 'rf_frag':('rich_frag','rf',1,2,0.3),
 'ridge_cpp':('cpp','ridge',1,1,None),
}
def fit_model(kind, X, idx, y, seed, mf=0.3):
    if kind=='et':
        m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=mf,n_jobs=20,random_state=seed); m.fit(X[idx],y[idx]); return m
    if kind=='rf':
        m=RandomForestRegressor(n_estimators=250,min_samples_leaf=2,max_features=mf,n_jobs=20,random_state=seed); m.fit(X[idx],y[idx]); return m
    if kind=='xgb':
        m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,reg_lambda=4.0,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(X[idx],y[idx]); return m
    if kind=='ridge':
        sc=StandardScaler().fit(X[idx]); mm=Ridge(alpha=100).fit(sc.transform(X[idx]),y[idx]);
        class P:
            def predict(self,Z): return mm.predict(sc.transform(Z))
        return P()

ca=store.task('cross_amine'); st=store.task('strict_headgroup')
tr,va,te_ca=ca['train_idx'],ca['val_idx'],ca['test_idx']; te_st=st['test_idx']
pool=np.concatenate([tr,va])
keys=_head_keys(store.samples); codes,_=pd.factorize(keys.astype(str)); g=codes[pool]
folds=list(GroupKFold(n_splits=5).split(pool,groups=g))
print('pool',len(pool),'folds',[len(f[1]) for f in folds],flush=True)
# compute strict-like fold similarity
sims=np.zeros(len(pool),dtype=np.float32)
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
df=store.samples
for fi,(tri,vai) in enumerate(folds):
    tri_idx=pool[tri]; vai_idx=pool[vai]
    tr_smi=df.iloc[tri_idx]['il_smiles'].unique().tolist(); va_smi=df.iloc[vai_idx]['il_smiles'].unique().tolist()
    tr_fps=[gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in tr_smi]
    mp={}
    for s in va_smi:
        f=gen.GetFingerprint(Chem.MolFromSmiles(s)); mp[s]=max(DataStructs.BulkTanimotoSimilarity(f,tr_fps))
    sims[vai]=df.iloc[vai_idx]['il_smiles'].map(mp).values
print('sims computed', flush=True)
out={}
out['pool']=pool; out['sims']=sims
for cname,(view,kind,soof,sfinal,mf) in cands.items():
    X=views[view]; t0=time.time()
    oof_acc=np.zeros(len(pool),dtype=np.float64)
    for seed in range(soof):
        oof=np.zeros(len(pool),dtype=np.float32)
        for tri,vai in folds:
            m=fit_model(kind,X,pool[tri],store.y,seed,mf=mf)
            oof[vai]=m.predict(X[pool[vai]])
        oof_acc+=rankdata(oof)/len(oof)
    out[f'oof|{cname}']=(oof_acc/soof).astype(np.float32)
    ca_acc=np.zeros(len(te_ca),dtype=np.float64); st_acc=np.zeros(len(te_st),dtype=np.float64)
    for seed in range(sfinal):
        m=fit_model(kind,X,pool,store.y,seed,mf=mf)
        pca=m.predict(X[te_ca]); pst=m.predict(X[te_st])
        ca_acc+=rankdata(pca)/len(pca); st_acc+=rankdata(pst)/len(pst)
    out[f'test_ca|{cname}']=(ca_acc/sfinal).astype(np.float32)
    out[f'test_st|{cname}']=(st_acc/sfinal).astype(np.float32)
    print(f'{cname:12s} done {time.time()-t0:.0f}s',flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'ca_strict_oof_results.npz', **out)
print('saved',flush=True)
