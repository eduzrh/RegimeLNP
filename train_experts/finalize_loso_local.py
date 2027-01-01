import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT
from regimelnp import metrics
from scipy.stats import rankdata, spearmanr, wilcoxon, ttest_rel
store=get_store(); studies=['LM_2019','SL_2020','BL_2023','ZC_2023']
zf=np.load(WORK_ROOT/'results'/'loso_final_preds.npz'); zr=np.load(WORK_ROOT/'results'/'loso_ridge_preds.npz'); zh=np.load(WORK_ROOT/'results'/'loso_hr_preds.npz')
trees=['et_rich','et_frag','xgb_rich','xgb_frag','cat_frag']; ridges=['ridge_cpp','ridge_key','ridge_keycpp']; hrs=['clf_frag','cent_frag','clf_phys','cent_phys']
def pred(s,k): return zf[f'{s}|{k}'] if k in trees else (zr[f'{s}|{k}'] if k in ridges else zh[f'{s}|{k}'])
W={'et_frag':.35,'ridge_cpp':.18,'ridge_key':.12,'ridge_keycpp':.10,'cent_phys':.20,'et_rich':.05}
def blend(w,s):
    return sum(wt*rankdata(pred(s,k)) for k,wt in w.items() if wt>0)
def ev(w):
    ds=[]; ps={}
    for s in studies:
        p=blend(w,s); ps[s]=p.astype(np.float32)
        for f in range(5):
            _,gm=eval_task(store,store.task(f'{s}_fold{f}'),p); ds.append(dict(study=s,**gm))
    return pd.DataFrame(ds), ps
d,ps=ev(W)
print('FINAL clean_c macro'); print(d[['spearman','ndcg10','hr10','rmse','ef10']].mean().round(4).to_string())
print('per-study'); print(d.groupby('study')[['spearman','ndcg10','hr10','rmse','ef10']].mean().round(4).to_string())
np.savez_compressed(WORK_ROOT/'results'/'final_loso_preds.npz',**ps)
d.to_csv(WORK_ROOT/'results'/'final_loso_task_metrics.csv',index=False)
json.dump({'weights':W},open(WORK_ROOT/'results'/'final_loso_weights.json','w'),indent=2)
# ablations
abl={
 'Full':W,
 'w/o physical Ridge branches':{k:v for k,v in W.items() if not k.startswith('ridge_')},
 'w/o centered physics XGB':{k:v for k,v in W.items() if k!='cent_phys'},
 'w/o fragment ET':{k:v for k,v in W.items() if k!='et_frag'},
 'w/o dense ET':{k:v for k,v in W.items() if k!='et_rich'},
 'w/o key descriptors (keep cpp)':{k:v for k,v in W.items() if k not in ['ridge_key','ridge_keycpp']},
 'only physics (ridges+cent)':{'ridge_cpp':.18,'ridge_key':.12,'ridge_keycpp':.10,'cent_phys':.20},
 'only trees (et_frag+et_rich)':{'et_frag':.35,'et_rich':.05},
}
rows=[]
for n,w in abl.items():
    sw=sum(w.values()); w={k:v/sw for k,v in w.items()}
    dd,_=ev(w); m=dd[['spearman','ndcg10','hr10','rmse','ef10']].mean()
    rows.append(dict(ablation=n,**m.to_dict())); print(f'{n:34s} rho={m.spearman:.4f} ndcg={m.ndcg10:.4f} hr={m.hr10:.4f} rmse={m.rmse:.4f} ef={m.ef10:.4f}')
pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'ablation_loso.csv',index=False)
