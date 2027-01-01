import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from scipy.stats import rankdata
import xgboost as xgb
F=WORK_ROOT/'features'; store=get_store(); B=build_blocks(store)
frag=np.load(F/'frag_ht_feats.npy')
Xfrag=np.concatenate([B['rich'],frag],1)
base=np.load(store.cache/'physchem_block_selfbuilt.npy').astype(np.float32)
desc=json.load(open(store.cache/'il_desc_names.json'))
key_names=['MolLogP','TPSA','MolWt','NumHAcceptors','NumHDonors','NumRotatableBonds','FractionCSP3','HeavyAtomCount','MolMR','qed','NumAromaticRings','RingCount']
key_idx=[desc.index(n) for n in key_names]+list(range(217,233))
Xphys=base[:,key_idx]
study_arr=store.samples['study'].astype(str).values
rows=[]; P={}; seeds=[0,1]; t0=time.time()
for study in ['LM_2019','SL_2020','BL_2023','ZC_2023']:
    pool=np.where(study_arr!=study)[0]; te=store.task(f'{study}_fold0')['test_idx']
    y=store.y; g=store.group_id
    # training labels: top-decile within group (groups with >=5 rows)
    lab=np.zeros(len(y),dtype=np.int8); mask_train=np.zeros(len(y),bool)
    for gg in np.unique(g[pool]):
        idx=pool[g[pool]==gg]
        if len(idx)<5: continue
        k=max(1,int(np.ceil(0.1*len(idx))))
        order=idx[np.argsort(-y[idx])]
        lab[order[:k]]=1; mask_train[idx]=True
    gm=np.zeros(len(y),dtype=np.float32)
    for gg in np.unique(g[pool]):
        idx=pool[g[pool]==gg]; gm[idx]=y[idx]-np.mean(y[idx])
    tr=pool[mask_train[pool]]
    for name,X in [('frag',Xfrag),('phys',Xphys)]:
        # classifier top-decile
        accp=np.zeros(len(te))
        for seed in seeds:
            m=xgb.XGBClassifier(n_estimators=600,max_depth=5,learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,reg_lambda=4.0,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist',eval_metric='logloss')
            # train only rows in groups >=5 (mask_train over pool)
            m.fit(X[tr],lab[tr]); accp+=rankdata(m.predict_proba(X[te])[:,1])/len(te)
        P[f'{study}|clf_{name}']=(accp/len(seeds)).astype(np.float32)
        # group-centered regressor
        accr=np.zeros(len(te))
        for seed in seeds:
            m=xgb.XGBRegressor(n_estimators=700,max_depth=5,learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,reg_lambda=4.0,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist')
            m.fit(X[tr],gm[tr]); accr+=rankdata(m.predict(X[te]))/len(te)
        P[f'{study}|cent_{name}']=(accr/len(seeds)).astype(np.float32)
        for mn,p in [(f'clf_{name}',P[f'{study}|clf_{name}']),(f'cent_{name}',P[f'{study}|cent_{name}'])]:
            vals=[]
            for f in range(5):
                _,gmet=eval_task(store,store.task(f'{study}_fold{f}'),p); vals.append(gmet)
            d=pd.DataFrame(vals); rows.append(dict(study=study,model=mn,**d.mean().to_dict()))
            print(f'{study} {mn:10s} rho={d.spearman.mean():.4f} ndcg={d.ndcg10.mean():.4f} hr={d.hr10.mean():.4f} rmse={d.rmse.mean():.4f} ({time.time()-t0:.0f}s)',flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'loso_hr_preds.npz',**P)
pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'loso_hr_scores.csv',index=False)
print('saved')
