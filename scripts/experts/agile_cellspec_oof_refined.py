import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, WORK_ROOT
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.decomposition import PCA
import xgboost as xgb
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
Xuf=np.concatenate([B['rich'],unit,frag,cb64,mf64],1); Xmix=np.concatenate([B['rich'],unit,mix,frag,cb64,mf64],1)
tasks=[store.task(f'agile_s{i}') for i in range(5)]
P={}; t0=time.time()
for si,task in enumerate(tasks):
    pool=np.concatenate([task['train_idx'],task['val_idx']]); dfp=store.samples.iloc[pool]
    for cell in ['HeLa','RAW264.7']:
        pm=dfp['model_type'].to_numpy()==cell; pidx=pool[pm]; P[f'pool|{si}|{cell}']=pidx
        heads=store.samples.iloc[pidx]['IL_head_name'].astype(str).to_numpy(); codes,_=pd.factorize(heads)
        folds=list(GroupKFold(n_splits=4).split(pidx,groups=codes))
        for nm,kind,X in [('et_uf','et',Xuf),('xgb_reg_uf','xgb',Xuf),('xgb_reg_mix','xgb',Xmix)]:
            oof=np.zeros(len(pidx),dtype=np.float32)
            for tri,vai in folds:
                if kind=='et':
                    m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=0)
                else:
                    m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.5,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=0,tree_method='hist')
                m.fit(X[pidx[tri]],store.y[pidx[tri]]); oof[vai]=m.predict(X[pidx[vai]])
            P[f'oof|{si}|{cell}|{nm}']=oof.astype(np.float32)
        np.savez_compressed(WORK_ROOT/'results'/'agile_cellspec_oof2.npz',**P)
        print('split',si,cell,'done',round(time.time()-t0,0),flush=True)
print('saved')
