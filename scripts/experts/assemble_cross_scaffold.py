import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT
from scipy.stats import rankdata
store=get_store(); R=WORK_ROOT/'results'
z=dict(np.load(R/'cross_scaffold_base_preds.npz'))
z['final']=(rankdata(z['et_unit|tv'])+rankdata(z['xgb_frag|tv'])).astype(np.float32)
np.savez_compressed(R/'cross_scaffold_base_preds.npz',**z)
_,gm=eval_task(store,store.task('cross_scaffold'),z['final'])
print({k:round(gm[k],4) for k in ['spearman','ndcg10','hr10','rmse','ef10']})
d=pd.read_csv(R/'cross_scaffold_final_metrics.csv')
for k,v in gm.items():
    if k in d.columns: d.loc[d.model=='RegimeLNP-chem',k]=v
d.to_csv(R/'cross_scaffold_final_metrics.csv',index=False)
json.dump({'weights':{'et_unit_tv':1,'xgb_frag_tv':1}},open(R/'cross_scaffold_final_weights.json','w'),indent=2)
