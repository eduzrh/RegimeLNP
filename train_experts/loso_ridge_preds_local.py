import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT, REPO
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from regimelnp import metrics
store=get_store(); base=np.load(store.cache/'physchem_block_selfbuilt.npy').astype(np.float32)
desc=json.load(open(store.cache/'il_desc_names.json'))
cpp_idx=list(range(217,233))
key_names=['MolLogP','TPSA','MolWt','NumHAcceptors','NumHDonors','NumRotatableBonds','FractionCSP3','HeavyAtomCount','MolMR','qed','NumAromaticRings','RingCount']
key_idx=[desc.index(n) for n in key_names]
study_arr=store.samples['study'].astype(str).values
P={}; rows=[]
for study in ['LM_2019','SL_2020','BL_2023','ZC_2023']:
    pool=np.where(study_arr!=study)[0]; te=store.task(f'{study}_fold0')['test_idx']
    for name,idx,alpha in [('ridge_cpp',cpp_idx,100),('ridge_key',key_idx,100),('ridge_keycpp',key_idx+cpp_idx,100)]:
        X=base[:,idx]; sc=StandardScaler().fit(X[pool]); m=Ridge(alpha=alpha).fit(sc.transform(X[pool]),store.y[pool]); p=m.predict(sc.transform(X[te])).astype(np.float32)
        P[f'{study}|{name}']=p
        vals=[]
        for f in range(5):
            _,gm=eval_task(store,store.task(f'{study}_fold{f}'),p); vals.append(gm)
        d=pd.DataFrame(vals); rows.append(dict(study=study,model=name,**d.mean().to_dict()))
        print(study,name,round(d.spearman.mean(),4),round(d.ndcg10.mean(),4),round(d.hr10.mean(),4),round(d.rmse.mean(),4),flush=True)
np.savez_compressed(WORK_ROOT/'results'/'loso_ridge_preds.npz',**P)
pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'loso_ridge_scores.csv',index=False)
