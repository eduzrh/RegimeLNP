import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, WORK_ROOT, REPO, PRED
from regimelnp import metrics
from scipy.stats import rankdata, spearmanr, wilcoxon
store=get_store(); R=WORK_ROOT/'results'; y=store.y
KEYS=['spearman','ndcg10','hr10','rmse','ef10']
# ---------- 1) v6 vs v5 paired unit comparison ----------
m6=pd.read_csv(R/'main_results_v6.csv').set_index('protocol')
def units_for(proto):
    out=[]
    if proto in ['cross_amine','strict_headgroup','cross_scaffold']:
        task=store.task(proto); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]
        units=[gg for gg in np.unique(gv) if (gv==gg).sum()>=10 and np.std(yv[gv==gg])>1e-12]
        P6=np.load(PRED/'final_ca_strict_preds_v6.npz') if proto!='cross_scaffold' else np.load(PRED/'cross_scaffold_final_preds_v6.npz')
        P5=np.load(PRED/'final_ca_strict_preds_v5.npz') if proto!='cross_scaffold' else np.load(PRED/'cross_scaffold_final_preds_v5.npz')
        key=proto if proto!='cross_scaffold' else 'final'
        p6=P6[key]; p5=P5[key]
        def vec(p):
            d={k:[] for k in KEYS}
            for gg in units:
                m=gv==gg; o=metrics.evaluate_group(yv[m],p[m],np.zeros(m.sum()),min_size=10)
                if not np.all(np.isfinite([o[k] for k in KEYS])): continue
                for k in KEYS: d[k].append(o[k])
            return {k:np.array(v) for k,v in d.items()}
        return vec(p6),vec(p5)
    elif proto=='agile':
        P6=np.load(PRED/'agile_final_preds_v6.npz'); P5=np.load(PRED/'agile_final_preds_v5.npz')
        d6={k:[] for k in KEYS}; d5={k:[] for k in KEYS}
        for si in range(5):
            task=store.task(f'agile_s{si}'); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]; df=store.samples.iloc[te]
            def align(P):
                idx=P[f'split{si}_idx']; pp=P[f'split{si}_pred']
                if not np.array_equal(idx,te):
                    mp={int(v):i for i,v in enumerate(idx)}; pp=pp[[mp[int(t)] for t in te]]
                return pp
            p6=align(P6); p5=align(P5)
            for cell in ['HeLa','RAW264.7']:
                m=df.model_type.to_numpy()==cell
                o6=metrics.evaluate_group(yv[m],p6[m],gv[m],min_size=10)
                o5=metrics.evaluate_group(yv[m],p5[m],gv[m],min_size=10)
                for k in KEYS: d6[k].append(o6[k]); d5[k].append(o5[k])
        return d6,d5
    elif proto=='loso':
        P6=np.load(PRED/'final_loso_preds_v6.npz'); P5=np.load(PRED/'final_loso_preds_v5.npz'); studies=['LM_2019','SL_2020','BL_2023','ZC_2023']
        d6={k:[] for k in KEYS}; d5={k:[] for k in KEYS}
        for s in studies:
            for fi in range(5):
                task=store.task(f'{s}_fold{fi}'); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]
                o6=metrics.evaluate_group(yv,P6[s],gv,min_size=10); o5=metrics.evaluate_group(yv,P5[s],gv,min_size=10)
                for k in KEYS: d6[k].append(o6[k]); d5[k].append(o5[k])
        return d6,d5
rows=[]
for proto in ['cross_amine','strict_headgroup','agile','loso','cross_scaffold']:
    v6,v5=units_for(proto)
    for k in KEYS:
        a=np.array(v6[k],float); b=np.array(v5[k],float); dif=a-b
        try: pw=float(wilcoxon(a,b).pvalue) if np.any(np.abs(dif)>1e-12) else 1.0
        except Exception: pw=1.0
        rows.append(dict(protocol=proto,metric=k,v6_mean=float(a.mean()),v5_mean=float(b.mean()),delta=float(a.mean()-b.mean()),
                         per_unit_delta_mean=float(dif.mean()),wins=int((dif>1e-12).sum()),losses=int((dif<-1e-12).sum()),
                         ties=int((np.abs(dif)<=1e-12).sum()),n=len(a),p_wilcox=pw))
v=pd.DataFrame(rows); v.to_csv(R/'rq6_v6_vs_v5.csv',index=False)
v['improved']=np.where(v.metric=='rmse',v.delta<-1e-6,v.delta>1e-6)
v['tied']=v.delta.abs()<=1e-6
v['negative']=np.where(v.metric=='rmse',v.delta>1e-6,v.delta<-1e-6)
v.to_csv(R/'rq6_v6_vs_v5.csv',index=False)
print('v6 vs v5 improved:',int(v.improved.sum()),'tied:',int(v.tied.sum()),'negative:',int(v.negative.sum()))
print(v[['protocol','metric','delta','wins','losses','p_wilcox']].round(4).to_string(index=False))
# ---------- 2) expert diversity / complementary views ----------
def diversity(name,proto,comps,te,ens):
    yv=y[te]; gv=store.group_id[te]
    Rk=np.array([rankdata(v) for v in comps.values()])
    C=np.corrcoef(Rk); off=C[np.triu_indices_from(C,1)]
    indiv={}
    for k,v in comps.items():
        o=metrics.evaluate_group(yv,v,gv,min_size=10); indiv[k]=o
    best_r=max(indiv,key=lambda k:indiv[k]['spearman']); best_n=max(indiv,key=lambda k:indiv[k]['ndcg10'])
    eo=metrics.evaluate_group(yv,ens,gv,min_size=10)
    return dict(protocol=proto,n_experts=len(comps),avg_pairwise_spearman=float(off.mean()),
                best_single_expert_rho=best_r,best_single_rho=float(indiv[best_r]['spearman']),
                ensemble_rho=float(eo['spearman']),fusion_gain_rho=float(eo['spearman']-indiv[best_r]['spearman']),
                best_single_expert_ndcg=best_n,best_single_ndcg=float(indiv[best_n]['ndcg10']),
                ensemble_ndcg=float(eo['ndcg10']),fusion_gain_ndcg=float(eo['ndcg10']-indiv[best_n]['ndcg10']),
                ensemble_hr=float(eo['hr10']),ensemble_ef=float(eo['ef10']))
div=[]
# CA
z4=np.load(PRED/'final_ca_strict_preds.npz'); zs=np.load(PRED/'ca_stack_preds.npz'); zr4=np.load(PRED/'strict_round4_preds.npz'); z6=np.load(PRED/'final_ca_strict_preds_v6.npz')
te=store.task('cross_amine')['test_idx']
ca_comp={'ET+XGB base':z4['cross_amine'],'ET unit':zs['test|et_unit'],'XGB ranky-inv':zs['test|xgb_ranky_inv'],'LGB unit':zs['test|lgb_unit'],'XGB frag-emb':zs['test|xgb_frag_emb'],'XGB fext':zr4['ca|xgb_fext_raw']}
div.append(diversity('cross_amine','cross_amine',ca_comp,te,z6['cross_amine']))
# strict
Z=np.load(PRED/'strict_round4_preds.npz'); E2=np.load(PRED/'strict_extra2_preds.npz'); E1=np.load(PRED/'strict_extra_preds.npz'); Z3=np.load(PRED/'strict_round3_preds.npz'); ZH=np.load(PRED/'strict_hpo_preds.npz')
te=store.task('strict_headgroup')['test_idx']
st_comp={'v4 base':z4['strict_headgroup'],'head-context ranky':Z['st|xgb_head_ctx_ranky'],'frag-emb':E2['st|xgb_frag_emb|tr'],'cent-frag':E2['st|xgb_cent_frag|tr'],'frag':E1['st|xgb_frag|tr'],'LGB rich-frag':Z3['st|lgb_rich_frag_raw'],'LGB l63':ZH['lgb_l63|st']}
div.append(diversity('strict_headgroup','strict_headgroup',st_comp,te,z6['strict_headgroup']))
# CS
cs5=np.load(PRED/'cross_scaffold_final_preds_v5.npz'); cs3=np.load(PRED/'cs_round3_preds.npz'); cs6=np.load(PRED/'cross_scaffold_final_preds_v6.npz')
te=store.task('cross_scaffold')['test_idx']
cs_comp={'ET unit':cs5['et_unit|tv'],'XGB frag':cs5['xgb_frag|tv'],'RF rich-unit':cs3['cs|rf_rich_unit'],'RF unit-mix-frag':cs3['cs|rf_rich_unit_mix_frag'],'XGB unit-frag-emb':cs3['cs|xgb_rich_unit_frag_emb_raw']}
div.append(diversity('cross_scaffold','cross_scaffold',cs_comp,te,cs6['final']))
# LOSO macro-across-20-folds diversity
zf=np.load(PRED/'loso_final_preds.npz'); zrr=np.load(PRED/'loso_ridge_preds.npz'); zh=np.load(PRED/'loso_hr_preds.npz'); zl6=np.load(PRED/'final_loso_preds_v6.npz')
zk={}
for z in [zf,zrr,zh]:
    for k in z.files:
        s,kk=k.split('|',1); zk.setdefault(kk,{})[s]=z[k]
studies_div=['LM_2019','SL_2020','BL_2023','ZC_2023']
los_names={'ET fragment':'et_frag','ET dense':'et_rich','cPP Ridge':'ridge_cpp','key Ridge':'ridge_key','key+cPP Ridge':'ridge_keycpp','centered physics XGB':'cent_phys','top-decile clf':'clf_frag'}
indiv={nm:[] for nm in los_names}; ens=[]; corrs=[]
for s in studies_div:
    te=store.task(f'{s}_fold0')['test_idx']; yv=y[te]; gv=store.group_id[te]
    ens.append(metrics.evaluate_group(yv,zl6[s],gv,min_size=10))
    mats=[]
    for nm,key in los_names.items():
        indiv[nm].append(metrics.evaluate_group(yv,zk[key][s],gv,min_size=10)); mats.append(rankdata(zk[key][s]))
    C=np.corrcoef(np.array(mats)); corrs.append(C[np.triu_indices_from(C,1)].mean())
best_r=max(indiv,key=lambda nm:np.mean([o['spearman'] for o in indiv[nm]])); best_n=max(indiv,key=lambda nm:np.mean([o['ndcg10'] for o in indiv[nm]]))
div.append(dict(protocol='loso',n_experts=len(los_names),avg_pairwise_spearman=float(np.mean(corrs)),
    best_single_expert_rho=best_r,best_single_rho=float(np.mean([o['spearman'] for o in indiv[best_r]])),
    ensemble_rho=float(np.mean([o['spearman'] for o in ens])),fusion_gain_rho=float(np.mean([o['spearman'] for o in ens])-np.mean([o['spearman'] for o in indiv[best_r]])),
    best_single_expert_ndcg=best_n,best_single_ndcg=float(np.mean([o['ndcg10'] for o in indiv[best_n]])),
    ensemble_ndcg=float(np.mean([o['ndcg10'] for o in ens])),fusion_gain_ndcg=float(np.mean([o['ndcg10'] for o in ens])-np.mean([o['ndcg10'] for o in indiv[best_n]])),
    ensemble_hr=float(np.mean([o['hr10'] for o in ens])),ensemble_ef=float(np.mean([o['ef10'] for o in ens]))))
divdf=pd.DataFrame(div); divdf.to_csv(R/'rq6_expert_diversity_v6.csv',index=False)
print('\nDiversity'); print(divdf.round(3).to_string(index=False))
# ---------- 3) confidence/disagreement triage ----------
def confidence(proto,comps,te,label):
    yv=y[te]; gv=store.group_id[te]; recs=[]
    for gg in np.unique(gv):
        m=gv==gg
        if m.sum()<10 or yv[m].std()<1e-12: continue
        rr=np.array([rankdata(v[m])/m.sum() for v in comps.values()])
        dis=float(np.std(rr,axis=0).mean())
        # ensemble rank average and group spearman
        mp=rankdata(rr.mean(axis=0))
        rho=float(spearmanr(yv[m],mp).statistic)
        if np.isfinite(rho): recs.append(dict(protocol=label,group=str(gg),n=int(m.sum()),disagreement=dis,rho=rho))
    return recs
recs=[]
z4=np.load(PRED/'final_ca_strict_preds.npz'); zs=np.load(PRED/'ca_stack_preds.npz'); zr4=np.load(PRED/'strict_round4_preds.npz')
ca_comp={'base':z4['cross_amine'],'et_unit':zs['test|et_unit'],'ranky':zs['test|xgb_ranky_inv'],'lgb_unit':zs['test|lgb_unit'],'xgb_fext':zs['test|xgb_fext'],'frag_emb':zs['test|xgb_frag_emb'],'fext':zr4['ca|xgb_fext_raw']}
recs+=confidence('cross_amine',ca_comp,store.task('cross_amine')['test_idx'],'cross_amine')
Z=np.load(PRED/'strict_round4_preds.npz'); E2=np.load(PRED/'strict_extra2_preds.npz'); E1=np.load(PRED/'strict_extra_preds.npz'); Z3=np.load(PRED/'strict_round3_preds.npz'); ZH=np.load(PRED/'strict_hpo_preds.npz')
st_comp={'base':z4['strict_headgroup'],'head_ranky':Z['st|xgb_head_ctx_ranky'],'emb':E2['st|xgb_frag_emb|tr'],'cent':E2['st|xgb_cent_frag|tr'],'frag':E1['st|xgb_frag|tr'],'lgb_rfrag':Z3['st|lgb_rich_frag_raw'],'lgb_l63':ZH['lgb_l63|st']}
recs+=confidence('strict_headgroup',st_comp,store.task('strict_headgroup')['test_idx'],'strict_headgroup')
# CS
cs5=np.load(PRED/'cross_scaffold_final_preds_v5.npz'); cs3=np.load(PRED/'cs_round3_preds.npz')
cs_comp={'et_unit':cs5['et_unit|tv'],'xgb_frag':cs5['xgb_frag|tv'],'rf_rich':cs3['cs|rf_rich_unit'],'rf_mix':cs3['cs|rf_rich_unit_mix_frag'],'xgb_emb':cs3['cs|xgb_rich_unit_frag_emb_raw']}
recs+=confidence('cross_scaffold',cs_comp,store.task('cross_scaffold')['test_idx'],'cross_scaffold')
cd=pd.DataFrame(recs); cd.to_csv(R/'rq6_confidence_groups_v6.csv',index=False)
srows=[]; summary={}
for proto in cd.protocol.unique():
    d=cd[cd.protocol==proto].copy()
    if len(d)>=5:
        r=float(spearmanr(d.disagreement,d.rho).statistic)
        med=float(d.disagreement.median())
        d['bin']=np.where(d.disagreement<=med,'low_disagreement','high_disagreement')
        for lab in ['low_disagreement','high_disagreement']:
            dd=d[d.bin==lab]
            if len(dd): srows.append(dict(protocol=proto,bin=lab,n_groups=len(dd),mean_disagreement=float(dd.disagreement.mean()),mean_rho=float(dd.rho.mean()),disagreement_rho_correlation=r))
        summary[proto]={'disagreement_rho_correlation':r,'low_rho':float(d[d.bin=='low_disagreement'].rho.mean()),'high_rho':float(d[d.bin=='high_disagreement'].rho.mean())}
tr=pd.DataFrame(srows); tr.to_csv(R/'rq6_confidence_triage_v6.csv',index=False)
json.dump({'confidence_summary':summary,'diversity':divdf.to_dict(orient='records')},open(R/'rq6_summary_v6.json','w'),indent=2,default=float)
print('\nConfidence'); print(tr.round(3).to_string(index=False)); print('summary',json.dumps(summary,indent=2))
