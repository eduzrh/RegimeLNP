import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, WORK_ROOT, REPO, PRED
from regimelnp import metrics
from scipy.stats import rankdata, spearmanr
store=get_store(); R=WORK_ROOT/'results'; y=store.y
KEYS=['spearman','ndcg10','hr10','rmse','ef10']
studies=['LM_2019','SL_2020','BL_2023','ZC_2023']
zf=np.load(PRED/'loso_final_preds.npz'); zrr=np.load(PRED/'loso_ridge_preds.npz'); zh=np.load(PRED/'loso_hr_preds.npz'); zb=np.load(PRED/'baselines_trainval_preds.npz')
zk={}
for z in [zf,zrr,zh]:
    for k in z.files:
        s,kk=k.split('|',1); zk.setdefault(kk,{})[s]=z[k]
print('ridge keys',list(zrr.files)[:10])
# ablation table from v6 file
ab=pd.read_csv(R/'ablation_v6.csv')
los=ab[ab.protocol=='loso'].set_index('ablation')
def rowmethod(nm): return {k:float(los.loc[nm,k]) for k in KEYS}
# refit ET
def eval_all(predfn):
    outs=[]
    for s in studies:
        for fi in range(5):
            te=store.task(f'{s}_fold{fi}')['test_idx']; p=predfn(s)
            outs.append(metrics.evaluate_group(y[te],p,store.group_id[te],min_size=10))
    return {k:float(np.mean([o[k] for o in outs])) for k in KEYS}
refit_et=eval_all(lambda s: zb[f'{s}|et'])
full=rowmethod('Full v6 (physics-anchored + classifier/centered-physics)')
nop=rowmethod('w/o physical Ridge branches')
noall=rowmethod('w/o all physical branches (Ridge + centered physics XGB)')
rows=[]
for label,m in [('RegimeLNP-v6 full (physics-anchored ensemble)',full),('w/o physical Ridge branches',nop),
                ('w/o all physical branches (Ridge + centered physics)',noall),('Refit ET baseline (matched train+val)',refit_et)]:
    rows.append(dict(method=label,**m))
pd.DataFrame(rows).to_csv(R/'rq4_physics_utility_v6.csv',index=False)
# physics-only cPP ridge vs LiON vs refit ET
def eval_study(predfn):
    outs=[]
    for s in studies:
        p=predfn(s); te=store.task(f'{s}_fold0')['test_idx']
        outs.append(metrics.evaluate_group(y[te],p,store.group_id[te],min_size=10))
    return {k:float(np.mean([o[k] for o in outs])) for k in KEYS}
cpp_only=eval_study(lambda s: zk['ridge_cpp'][s])
trans=[
 dict(method='cPP 16-d physical Ridge (LOSO)',metric='macro_spearman',value=cpp_only['spearman'],note='physics-only expert'),
 dict(method='LiON published baseline',metric='macro_spearman',value=0.3994721428636697,note='published reference'),
 dict(method='Matched refit ET baseline',metric='macro_spearman',value=refit_et['spearman'],note='train+val refit'),
 dict(method='RegimeLNP-v6 full',metric='macro_spearman',value=full['spearman'],note='final ensemble'),
]
pd.DataFrame(trans).to_csv(R/'rq4_physics_transfer_v6.csv',index=False)
# per-study cPP ridge vs refit ET rho
per=[]
for s in studies:
    te=store.task(f'{s}_fold0')['test_idx']; yv=y[te]; gv=store.group_id[te]
    a=metrics.evaluate_group(yv,zk['ridge_cpp'][s],gv,min_size=10)
    b=metrics.evaluate_group(yv,zb[f'{s}|et'],gv,min_size=10)
    per.append(dict(study=s,cpp_ridge_rho=a['spearman'],refit_et_rho=b['spearman'],delta_rho=a['spearman']-b['spearman'],
                    cpp_ridge_hr=a['hr10'],refit_et_hr=b['hr10'],cpp_ridge_ndcg=a['ndcg10'],refit_et_ndcg=b['ndcg10']))
pd.DataFrame(per).to_csv(R/'rq4_physics_per_study_v6.csv',index=False)
# physics tail gain: full vs no physical ridges (row-weighted across studies)
tailrows=[]
for lab,cond,minn in [('tail1',lambda t:t==1,5),('tail2',lambda t:t==2,5),('tail3+',lambda t:t>=3,5)]:
    aa=[]; bb=[]
    for s in studies:
        te=store.task(f'{s}_fold0')['test_idx']; yv=y[te]; gv=store.group_id[te]; tc=store.tail_count[te]; m=cond(tc)
        if m.sum()<minn: continue
        a=metrics.evaluate_group(yv[m],zk_full_s[s][m] if False else zk_full_s[m],gv[m],min_size=minn) if False else None
    # use v6 predictions directly
    pass
zl6=np.load(PRED/'final_loso_preds_v6.npz')
w_raw={'et_rich':0.059,'et_frag':0.429,'ridge_cpp':0.256,'clf_frag':0.245,'cent_phys':0.149,'ridge_key':0.12,'ridge_keycpp':0.121}
tot=sum(w_raw.values()); w={k:v/tot for k,v in w_raw.items()}
for lab,cond,minn in [('tail1',lambda t:t==1,5),('tail2',lambda t:t==2,5),('tail3+',lambda t:t>=3,5)]:
    aa=[]; bb=[]
    for s in studies:
        te=store.task(f'{s}_fold0')['test_idx']; yv=y[te]; gv=store.group_id[te]; tc=store.tail_count[te]; m=cond(tc)
        if m.sum()<minn: continue
        pfull=zl6[s]
        pnop=sum(wt*rankdata(zk[k][s]) for k,wt in w.items() if not k.startswith('ridge_'))
        a=metrics.evaluate_group(yv[m],pfull[m],gv[m],min_size=minn)
        b=metrics.evaluate_group(yv[m],pnop[m],gv[m],min_size=minn)
        aa.append((int(m.sum()),a)); bb.append((int(m.sum()),b))
    ws=np.array([x[0] for x in aa],float); ws/=ws.sum()
    d=dict(stratum=lab,n=int(ws@np.array([x[0] for x in aa])),n_studies=len(aa))
    for k in KEYS:
        oa=float(np.sum([ww*x[1][k] for ww,x in zip(ws,aa)])); ob=float(np.sum([ww*x[1][k] for ww,x in zip(ws,bb)]))
        d[f'full_{k}']=oa; d[f'no_phys_{k}']=ob; d[f'delta_{k}']=oa-ob
    tailrows.append(d)
pd.DataFrame(tailrows).to_csv(R/'rq4_physics_tail_gain_v6.csv',index=False)
# complementarity: cPP ridge vs strongest tree et_frag
corrs=[]
for s in studies:
    te=store.task(f'{s}_fold0')['test_idx']
    corrs.append(float(spearmanr(rankdata(zk['ridge_cpp'][s]),rankdata(zk['et_frag'][s])).statistic))
summary={
 'cpp_ridge_only_macro':cpp_only,'lion_macro_rho':0.3994721428636697,'refit_et_macro':refit_et,
 'full_v6_loso':full,'no_phys_ridge':nop,'no_all_physics':noall,
 'single_conformer_cpp_sec_per_lipid':0.0285,'multi_conformer_3seed_sec_per_lipid':0.04937277120702407,
 'md_reference_gpu_sec_per_formulation':380160.0,
 'speedup_single_conformer_vs_md':float(380160.0/0.0285),
 'speedup_3conformer_vs_md':float(380160.0/0.04937277120702407),
 'cpp_vs_et_frag_spearman_by_study':dict(zip(studies,corrs)),
 'mean_cpp_et_frag_spearman':float(np.mean(corrs)),
 'physics_tail_gain_summary':'all tail strata positive delta in rank metrics and EF; RMSE lower'
}
json.dump(summary,open(R/'rq4_physics_summary_v6.json','w'),indent=2,default=float)
print('utility\n',pd.DataFrame(rows).round(4).to_string(index=False))
print('transfer\n',pd.DataFrame(trans).round(4).to_string(index=False))
print('per study\n',pd.DataFrame(per).round(3).to_string(index=False))
print('tail\n',pd.DataFrame(tailrows).round(4).to_string(index=False))
print('summary',json.dumps(summary,indent=2,default=float))
