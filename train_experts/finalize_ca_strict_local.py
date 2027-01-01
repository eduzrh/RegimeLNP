import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT
from regimelnp import metrics
from scipy.stats import rankdata, spearmanr, wilcoxon
store=get_store(); ca=store.task('cross_amine'); st=store.task('strict_headgroup')
z=np.load(WORK_ROOT/'results'/'ca_strict_oof_results.npz'); vs=np.load(WORK_ROOT/'results'/'val_select_preds.npz')
weights={'et_rich':1.0,'xgb_assay':1.0,'xgb_frag':1.0,'et_unit':0.5}
P={}; rows=[]; pergrp=[]
for tname,task,key in [('cross_amine',ca,'test_ca'),('strict_headgroup',st,'test_st')]:
    p=np.zeros(len(task['test_idx']))
    for c,w in weights.items():
        r=rankdata(rankdata(z[f'{key}|{c}'])+rankdata(vs[f'{key}|{c}']))
        p+=w*rankdata(r)
    P[tname]=p.astype(np.float32)
    # save also component preds for significance/ablation
    for c in ['et_rich','xgb_assay','xgb_frag','et_unit','rf_frag']:
        P[f'{tname}|df|{c}']=rankdata(rankdata(z[f'{key}|{c}'])+rankdata(vs[f'{key}|{c}'])).astype(np.float32)
        P[f'{tname}|tv|{c}']=z[f'{key}|{c}'].astype(np.float32)
        P[f'{tname}|tr|{c}']=vs[f'{key}|{c}'].astype(np.float32)
    _,gm=eval_task(store,task,p)
    rows.append(dict(task=tname,**gm))
    te=task['test_idx']; y=store.y[te]; g=store.group_id[te]
    for gg in np.unique(g):
        m=g==gg
        if m.sum()<10: continue
        r=metrics.spearman(y[m],p[m]); pergrp.append(dict(task=tname,group=int(gg),n=int(m.sum()),spearman=r))
    print(tname,{k:round(gm[k],4) for k in ['spearman','ndcg10','hr10','rmse','ef10']})
np.savez_compressed(WORK_ROOT/'results'/'final_ca_strict_preds.npz',**P)
pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'final_ca_strict_metrics.csv',index=False)
pd.DataFrame(pergrp).to_csv(WORK_ROOT/'results'/'final_ca_strict_pergroup.csv',index=False)
json.dump({'weights':weights},open(WORK_ROOT/'results'/'final_ca_strict_weights.json','w'),indent=2)
