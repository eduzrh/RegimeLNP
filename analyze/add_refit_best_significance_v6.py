import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, WORK_ROOT, REPO, PRED
from regimelnp import metrics
from scipy.stats import rankdata, wilcoxon, ttest_rel
store=get_store(); R=WORK_ROOT/'results'; y=store.y
main=pd.read_csv(R/'main_results_v6.csv')
B=np.load(PRED/'baselines_trainval_preds.npz')
rng=np.random.default_rng(0)
def pstats(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); mask=~(np.isnan(a)|np.isnan(b)); a=a[mask]; b=b[mask]; n=len(a)
    if n<2: return dict(ours=float(np.nanmean(a)) if n else np.nan,base=float(np.nanmean(b)) if n else np.nan,wins=0,p_wilcox=np.nan,p_t=np.nan,p_boot=np.nan,n=n)
    try: pw=float(wilcoxon(a,b).pvalue)
    except Exception: pw=1.0
    pt=float(ttest_rel(a,b).pvalue)
    d=a-b; bs=np.array([np.mean(d[rng.integers(0,n,n)]) for _ in range(3000)])
    pb=float(min(1.0,2*min((bs<=0).mean(),(bs>=0).mean())))
    return dict(ours=float(a.mean()),base=float(b.mean()),wins=int((a>b).sum()),p_wilcox=pw,p_t=pt,p_boot=pb,n=n)
def model_short(s):
    return s.split('(')[0].strip()
rows=[]
for _,mr in main.iterrows():
    proto=mr['protocol']
    if proto in ['cross_amine','strict_headgroup']:
        task=store.task(proto); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]
        units=[gg for gg in np.unique(gv) if (gv==gg).sum()>=10 and np.std(yv[gv==gg])>1e-12]
        P=np.load(PRED/'final_ca_strict_preds_v6.npz'); ours=P[proto]
        def vec(p):
            out={mm:[] for mm in ['spearman','ndcg10','hr10','rmse','ef10']}
            for gg in units:
                m=gv==gg; o=metrics.evaluate_group(yv[m],p[m],np.zeros(m.sum()),min_size=10)
                for k in out: out[k].append(o[k])
            return {k:np.array(v) for k,v in out.items()}
        vo=vec(ours)
        for met in ['spearman','ndcg10','hr10','rmse','ef10']:
            mod=model_short(mr[f'refit_best_model_{met}']); mb=vec(B[f'{proto}|{mod}'])[met]
            st=pstats(vo[met],mb); rows.append(dict(protocol=proto,metric=met,baseline='refit_best',model=mod,**st))
    elif proto=='agile':
        P=np.load(PRED/'agile_final_preds_v6.npz')
        def vec_model(mod):
            out={mm:[] for mm in ['spearman','ndcg10','hr10','rmse','ef10']}
            for si in range(5):
                task=store.task(f'agile_s{si}'); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]; df=store.samples.iloc[te]
                pid=P[f'split{si}_idx']; pp=P[f'split{si}_pred']
                if not np.array_equal(pid,te):
                    mp={int(v):i for i,v in enumerate(pid)}; pp=pp[[mp[int(t)] for t in te]]
                if mod=='__ours__': pred=pp
                else: pred=B[f'agile_s{si}|{mod}']
                for cell in ['HeLa','RAW264.7']:
                    m=df['model_type'].to_numpy()==cell
                    o=metrics.evaluate_group(yv[m],pred[m],gv[m],min_size=10)
                    for k in out: out[k].append(o[k])
            return {k:np.array(v) for k,v in out.items()}
        vo=vec_model('__ours__')
        for met in ['spearman','ndcg10','hr10','rmse','ef10']:
            mod=model_short(mr[f'refit_best_model_{met}']); mb=vec_model(mod)[met]
            st=pstats(vo[met],mb); rows.append(dict(protocol=proto,metric=met,baseline='refit_best',model=mod,**st))
    elif proto=='loso':
        Pv=np.load(PRED/'final_loso_preds_v6.npz'); studies=['LM_2019','SL_2020','BL_2023','ZC_2023']
        def vec_model(mod):
            out={mm:[] for mm in ['spearman','ndcg10','hr10','rmse','ef10']}
            for s in studies:
                for fi in range(5):
                    task=store.task(f'{s}_fold{fi}'); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]
                    pred=Pv[s] if mod=='__ours__' else B[f'{s}|{mod}']
                    o=metrics.evaluate_group(yv,pred,gv,min_size=10)
                    for k in out: out[k].append(o[k])
            return {k:np.array(v) for k,v in out.items()}
        vo=vec_model('__ours__')
        for met in ['spearman','ndcg10','hr10','rmse','ef10']:
            mod=model_short(mr[f'refit_best_model_{met}']); mb=vec_model(mod)[met]
            st=pstats(vo[met],mb); rows.append(dict(protocol=proto,metric=met,baseline='refit_best',model=mod,**st))
    elif proto=='cross_scaffold':
        task=store.task('cross_scaffold'); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]
        units=[gg for gg in np.unique(gv) if (gv==gg).sum()>=10 and np.std(yv[gv==gg])>1e-12]
        P=np.load(PRED/'cross_scaffold_final_preds_v6.npz')
        def vec(p):
            out={mm:[] for mm in ['spearman','ndcg10','hr10','rmse','ef10']}
            for gg in units:
                m=gv==gg; o=metrics.evaluate_group(yv[m],p[m],np.zeros(m.sum()),min_size=10)
                for k in out: out[k].append(o[k])
            return {k:np.array(v) for k,v in out.items()}
        vo=vec(P['final'])
        for met in ['spearman','ndcg10','hr10','rmse','ef10']:
            mod=model_short(mr[f'refit_best_model_{met}']); key='baseline_et' if mod=='et' else 'baseline_xgb'
            mb=vec(P[key])[met]; st=pstats(vo[met],mb); rows.append(dict(protocol=proto,metric=met,baseline='refit_best',model=mod,**st))
sig=pd.read_csv(R/'significance_v6.csv')
new=pd.DataFrame(rows)
# drop existing refit_best if any
if 'baseline' in sig.columns:
    sig=sig[sig.baseline!='refit_best']
sig=pd.concat([sig,new],ignore_index=True)
sig.to_csv(R/'significance_v6.csv',index=False)
print(new[['protocol','metric','model','ours','base','wins','p_wilcox','p_t','p_boot','n']].to_string(index=False))
