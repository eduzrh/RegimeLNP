import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, WORK_ROOT, REPO, PRED
from regimelnp import metrics
store=get_store(); R=WORK_ROOT/'results'; y=store.y
KEYS=['spearman','ndcg10','hr10','rmse','ef10']
def referenceg(proto,te):
    zz=np.load(PRED/'referenceg'/f'regimelnp_g__{proto}__s0.npz',allow_pickle=True); mp={int(v):i for i,v in enumerate(zz['idx'])}
    return np.array([zz['pred'][mp[int(t)]] for t in te])
rows=[]
# CA / strict / CS
z6=np.load(PRED/'ca_strict_final_preds.npz'); zcs=np.load(PRED/'cross_scaffold_final_preds.npz')
for proto in ['cross_amine','strict_headgroup']:
    task=store.task(proto); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]; tc=store.tail_count[te]
    ours=z6[proto]; base=referenceg(proto,te)
    for lab,m in [('tail1',tc==1),('tail2',tc==2),('tail3+',tc>=3),('all',np.ones(len(te),bool))]:
        if m.sum()<15: continue
        a=metrics.evaluate_group(yv[m],ours[m],gv[m],min_size=10); b=metrics.evaluate_group(yv[m],base[m],gv[m],min_size=10)
        d=dict(protocol=proto,stratum=lab,n=int(m.sum()),n_groups=int(a['n_groups']),weighting='equal_groups')
        for k in KEYS: d[f'ours_{k}']=a[k]; d[f'base_{k}']=b[k]; d[f'delta_{k}']=a[k]-b[k]
        rows.append(d)
# cross_scaffold
task=store.task('cross_scaffold'); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]; tc=store.tail_count[te]
ours=zcs['final']; base=referenceg('cross_scaffold',te)
for lab,m in [('tail1',tc==1),('tail2',tc==2),('tail3+',tc>=3),('all',np.ones(len(te),bool))]:
    if m.sum()<15: continue
    a=metrics.evaluate_group(yv[m],ours[m],gv[m],min_size=10); b=metrics.evaluate_group(yv[m],base[m],gv[m],min_size=10)
    d=dict(protocol='cross_scaffold',stratum=lab,n=int(m.sum()),n_groups=int(a['n_groups']),weighting='equal_groups')
    for k in KEYS: d[f'ours_{k}']=a[k]; d[f'base_{k}']=b[k]; d[f'delta_{k}']=a[k]-b[k]
    rows.append(d)
# LOSO: row-count weighted across studies, including all studies with n>=5 in stratum
zl6=np.load(PRED/'loso_final_preds.npz'); zb=np.load(PRED/'baselines_trainval_preds.npz')
studies=['LM_2019','SL_2020','BL_2023','ZC_2023']
perrows=[]
for lab,cond,minn in [('tail1',lambda t:t==1,5),('tail2',lambda t:t==2,5),('tail3+',lambda t:t>=3,5),('all',lambda t:np.ones_like(t,bool),10)]:
    aa=[]; bb=[]; acc=[]
    for s in studies:
        task=store.task(f'{s}_fold0'); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]; tc=store.tail_count[te]; m=cond(tc)
        if m.sum()<minn: continue
        a=metrics.evaluate_group(yv[m],zl6[s][m],gv[m],min_size=minn)
        b=metrics.evaluate_group(yv[m],zb[f'{s}|et'][m],gv[m],min_size=minn)
        aa.append((int(m.sum()),a)); bb.append((int(m.sum()),b))
        perrows.append(dict(stratum=lab,study=s,n=int(m.sum()),ours_rho=a['spearman'],base_rho=b['spearman'],delta_rho=a['spearman']-b['spearman'],ours_hr=a['hr10'],base_hr=b['hr10'],ours_ndcg=a['ndcg10'],base_ndcg=b['ndcg10']))
    if not aa: continue
    ws=np.array([x[0] for x in aa],float); ws/=ws.sum()
    d=dict(protocol='loso',stratum=lab,n=int(ws@np.array([x[0] for x in aa])),n_groups=len(aa),weighting='row_weighted_across_studies')
    for k in KEYS:
        oa=float(np.sum([w*x[1][k] for w,x in zip(ws,aa)])); ob=float(np.sum([w*x[1][k] for w,x in zip(ws,bb)]))
        d[f'ours_{k}']=oa; d[f'base_{k}']=ob; d[f'delta_{k}']=oa-ob
    rows.append(d)
d=pd.DataFrame(rows)
# summary positive flags for rank metrics and ef/rmse direction
for k in ['spearman','ndcg10','hr10','ef10']:
    d[f'pos_{k}']=d[f'delta_{k}']>0
d['pos_rmse']=d['delta_rmse']<0
d['all5_positive']=d[['pos_spearman','pos_ndcg10','pos_hr10','pos_rmse','pos_ef10']].all(axis=1)
d.to_csv(R/'rq5_tail_robustness.csv',index=False)
pd.DataFrame(perrows).to_csv(R/'rq5_tail_loso_per_study.csv',index=False)
print(d.round(4).to_string(index=False))
print('\nall positive rows:',int(d.all5_positive.sum()),'/',len(d))
# also compact rank-metric positive count
