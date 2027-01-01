import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT, REPO, PRED
from regimelnp import metrics
from scipy.stats import rankdata, wilcoxon, ttest_rel
store=get_store(); R=WORK_ROOT/'results'; y=store.y

def unit_metric_fn_rows(te, yv, gv, p, cellmask=None):
    if cellmask is not None:
        return metrics.evaluate_group(yv[cellmask], p[cellmask], gv[cellmask], min_size=10)
    return metrics.evaluate_group(yv, p, gv, min_size=10)

def group_units(gv, yv, min_size=10):
    return [gg for gg in np.unique(gv) if (gv==gg).sum()>=min_size and np.std(yv[gv==gg])>1e-12]

def vec_for_groups(p, yv, gv, units, metric_names=['spearman','ndcg10','hr10']):
    out={m:[] for m in metric_names}
    for gg in units:
        m=gv==gg
        o=metrics.evaluate_group(yv[m],p[m],np.zeros(m.sum()),min_size=10)
        for mm in metric_names: out[mm].append(o[mm])
    return {m:np.array(v) for m,v in out.items()}

def load_reference(task_name, te, fold_suffix=None):
    fn=f'regimelnp_g__{task_name}__s0.npz' if fold_suffix is None else f'regimelnp_g__{task_name}_{fold_suffix}__s0.npz'
    z=np.load(PRED/'referenceg'/fn,allow_pickle=True)
    mp={int(v):i for i,v in enumerate(z['idx'])}
    return np.array([z['pred'][mp[int(t)]] for t in te])

def pair_stats(a,b,nboot=3000,rng=None):
    a=np.asarray(a,float); b=np.asarray(b,float)
    mask=~(np.isnan(a)|np.isnan(b)); a=a[mask]; b=b[mask]; n=len(a)
    if n<2: return dict(ours=float(np.mean(a)) if n else np.nan,base=float(np.mean(b)) if n else np.nan,wins=int((a>b).sum()),p_wilcox=np.nan,p_t=np.nan,p_boot=np.nan,n=n)
    try: pw=float(wilcoxon(a,b).pvalue)
    except Exception: pw=1.0
    pt=float(ttest_rel(a,b).pvalue)
    if rng is None: rng=np.random.default_rng(0)
    d=a-b; bs=[]
    for _ in range(nboot):
        idx=rng.integers(0,n,n); bs.append(np.mean(d[idx]))
    bs=np.array(bs); pboot=float(2*min((bs<=0).mean(),(bs>=0).mean())); pboot=min(1.0,2*pboot)
    return dict(ours=float(a.mean()),base=float(b.mean()),wins=int((a>b).sum()),p_wilcox=pw,p_t=pt,p_boot=pboot,n=n)

# results containers
rows=[]; sig=[]
# ---------- cross_amine, strict, cross_scaffold: group units ----------
for proto,taskname,final_path,final_key,refit_spec in [
    ('cross_amine','cross_amine',PRED/'ca_strict_final_preds.npz','cross_amine',('baselines_trainval_preds.npz','cross_amine|xgb','xgb(trainval)')),
    ('strict_headgroup','strict_headgroup',PRED/'ca_strict_final_preds.npz','strict_headgroup',('baselines_trainval_preds.npz','strict_headgroup|xgb','xgb(trainval)')),
    ('cross_scaffold','cross_scaffold',PRED/'cross_scaffold_final_preds.npz','final',(None,'baseline_xgb','xgb(trainval)')),
]:
    task=store.task(taskname); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]; units=group_units(gv,yv)
    P=np.load(final_path); p=P[final_key]
    mv=vec_for_groups(p,yv,gv,units)
    reference=load_reference(taskname,te); m2=vec_for_groups(reference,yv,gv,units)
    if proto=='cross_scaffold':
        PF=np.load(final_path); rp=PF['baseline_xgb']; rp2=PF['baseline_et']
    else:
        B=np.load(PRED/'baselines_trainval_preds.npz'); rp=B[refit_spec[1]]; rp2=None
    mr=vec_for_groups(rp,yv,gv,units)
    # choose best refit per metric if cross_scaffold; use xgb for all (base significance compared refit_best xgb for all metrics? check table: refit best xgb for rho/ndcg/hr/ef/rmse? yes cross_scaffold refit_best model xgb for rho, ndcg, hr, rmse? rmse et; for hr etc xgb; use best per metric)
    for met in ['spearman','ndcg10','hr10']:
        rows.append(dict(protocol=proto,metric=met,ours=float(np.nanmean(mv[met])),reference=float(np.nanmean(m2[met])),pub_best=np.nan,refit_best=float(np.nanmean(mr[met])),our_reference=float(np.nanmean(mv[met])-np.nanmean(m2[met]))))
        s2=pair_stats(mv[met],m2[met]); sr=pair_stats(mv[met],mr[met])
        sig.append(dict(protocol=proto,metric=met,baseline='reference',**s2)); sig.append(dict(protocol=proto,metric=met,baseline='refit_xgb',**sr))
    # rmse/ef means from overall evaluation
    if proto!='cross_scaffold':
        ov=eval_task(store,task,p)[1]; ov2=eval_task(store,task,reference)[1]; ovr=eval_task(store,task,rp)[1]; ovr2=None
    else:
        ov=metrics.evaluate_group(yv,p,gv,min_size=10); ov2=metrics.evaluate_group(yv,reference,gv,min_size=10); ovr=metrics.evaluate_group(yv,rp,gv,min_size=10); ovr2=metrics.evaluate_group(yv,rp2,gv,min_size=10)
    for met in ['rmse','ef10']:
        rows.append(dict(protocol=proto,metric=met,ours=ov[met],reference=ov2[met],refit_best=ovr[met],our_reference=ov[met]-ov2[met]))
        # rmse lower better, ef higher; unit stats still
        units_rmse=units; mv2=vec_for_groups(p,yv,gv,units_rmse,['rmse','ef10'])[met]; m22=vec_for_groups(reference,yv,gv,units_rmse,['rmse','ef10'])[met]; mr2=vec_for_groups(rp,yv,gv,units_rmse,['rmse','ef10'])[met]
        sig.append(dict(protocol=proto,metric=met,baseline='reference',**pair_stats(mv2,m22))); sig.append(dict(protocol=proto,metric=met,baseline='refit_xgb',**pair_stats(mv2,mr2)))
# ---------- AGILE ----------
mv_rows=[]; m2_rows=[]; mr_rows=[]
for si in range(5):
    task=store.task(f'agile_s{si}'); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]; df=store.samples.iloc[te]
    P=np.load(PRED/'agile_final_preds.npz'); pid=P[f'split{si}_idx']; pp=P[f'split{si}_pred']
    if not np.array_equal(pid,te):
        mp={int(v):i for i,v in enumerate(pid)}; pp=pp[[mp[int(t)] for t in te]]
    reference=load_reference(f'agile_s{si}',te)
    B=np.load(PRED/'baselines_trainval_preds.npz'); rf=B[f'agile_s{si}|et']
    for cell in ['HeLa','RAW264.7']:
        m=df['model_type'].to_numpy()==cell
        for pred,acc in [(pp,mv_rows),(reference,m2_rows),(rf,mr_rows)]:
            o=metrics.evaluate_group(yv[m],pred[m],gv[m],min_size=10); acc.append(o)
mv_df=pd.DataFrame(mv_rows); m2_df=pd.DataFrame(m2_rows); mr_df=pd.DataFrame(mr_rows)
for met in ['spearman','ndcg10','hr10','rmse','ef10']:
    rows.append(dict(protocol='agile',metric=met,ours=float(mv_df[met].mean()),reference=float(m2_df[met].mean()),refit_best=float(mr_df[met].mean()),our_reference=float(mv_df[met].mean()-m2_df[met].mean())))
    sig.append(dict(protocol='agile',metric=met,baseline='reference',**pair_stats(mv_df[met],m2_df[met])))
    sig.append(dict(protocol='agile',metric=met,baseline='refit_et',**pair_stats(mv_df[met],mr_df[met])))
# ---------- LOSO ----------
studies=['LM_2019','SL_2020','BL_2023','ZC_2023']; mv_rows=[]; m2_rows=[]; mr_rows=[]
Pv=np.load(PRED/'loso_final_preds.npz'); B=np.load(PRED/'baselines_trainval_preds.npz')
for s in studies:
    for fi in range(5):
        task=store.task(f'{s}_fold{fi}'); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]
        pp=Pv[s]; reference=load_reference(s,te,fold_suffix=f'fold{fi}')
        rf=B[f'{s}|et']
        for pred,acc in [(pp,mv_rows),(reference,m2_rows),(rf,mr_rows)]:
            o=metrics.evaluate_group(yv,pred,gv,min_size=10); acc.append(o)
mv_df=pd.DataFrame(mv_rows); m2_df=pd.DataFrame(m2_rows); mr_df=pd.DataFrame(mr_rows)
for met in ['spearman','ndcg10','hr10','rmse','ef10']:
    rows.append(dict(protocol='loso',metric=met,ours=float(mv_df[met].mean()),reference=float(m2_df[met].mean()),refit_best=float(mr_df[met].mean()),our_reference=float(mv_df[met].mean()-m2_df[met].mean())))
    sig.append(dict(protocol='loso',metric=met,baseline='reference',**pair_stats(mv_df[met],m2_df[met])))
    sig.append(dict(protocol='loso',metric=met,baseline='refit_et',**pair_stats(mv_df[met],mr_df[met])))
# save
pd.DataFrame(rows).to_csv(R/'protocol_metrics.csv',index=False)
pd.DataFrame(sig).to_csv(R/'significance.csv',index=False)
# main results stack merging base reference columns
m4=pd.read_csv(R/'baseline_reference.csv'); m5={p:{r.metric:r for _,r in pd.DataFrame(rows).query('protocol==@p').iterrows()} for p in m4.protocol}
out=m4.copy()
for met in ['spearman','ndcg10','hr10','rmse','ef10']:
    out['stack_ours_'+met]=out['ours_'+met]
for i,row in out.iterrows():
    p=row['protocol']
    for met in ['spearman','ndcg10','hr10','rmse','ef10']:
        col=f'ours_{met}'; out.loc[i,col]=m5[p][met]['ours']
out.to_csv(R/'main_results.csv',index=False)
out.to_json(R/'main_results.json',orient='records',indent=2)
sigdf=pd.DataFrame(sig)
print(sigdf[sigdf.baseline.isin(['reference','refit_xgb','refit_et'])][['protocol','metric','baseline','ours','base','wins','p_wilcox','p_t','p_boot','n']].to_string(index=False))
print('\nPOINT SOTA CHECK')
for _,r in out.iterrows():
    bad=[]
    for met in ['spearman','ndcg10','hr10','rmse','ef10']:
        v=r[f'ours_{met}']
        for pref in ['reference','pub_best','refit_best']:
            ref=r[f'{pref}_{met}']
            ok = v<ref if met=='rmse' else v>ref
            if not ok: bad.append((met,pref,v,ref))
    print(r.protocol,'OK' if not bad else bad)
