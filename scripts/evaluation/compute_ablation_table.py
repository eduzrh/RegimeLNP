import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT, REPO, PRED
from regimelnp import metrics
from scipy.stats import rankdata, norm
store=get_store(); R=WORK_ROOT/'results'; y=store.y
KEYS=['spearman','ndcg10','hr10','rmse','ef10']
def met_task(proto,p):
    task=store.task(proto); te=task['test_idx']; yv=y[te]; gv=store.group_id[te]
    o=metrics.evaluate_group(yv,p,gv,min_size=10)
    return {k:o[k] for k in KEYS}
def dominates(full,abl):
    return all(full[k]>=abl[k]-1e-6 for k in ['spearman','ndcg10','hr10','ef10']) and full['rmse']<=abl['rmse']+1e-6
# ---------- CA ----------
z4=np.load(PRED/'ca_strict_base_preds.npz'); zs=np.load(PRED/'ca_stack_preds.npz'); zr4=np.load(PRED/'strict_head_ctx_preds.npz'); z6=np.load(PRED/'ca_strict_final_preds.npz')
ca_sw={'et_unit':0.04,'xgb_ranky_inv':0.20,'lgb_unit':0.48,'xgb_fext':0.0,'xgb_frag_emb':0.10}; b=2.0; f=0.42
ca_base=rankdata(z4['cross_amine']); ca_fext=rankdata(zr4['ca|xgb_fext_raw'])
stack=sum(w*rankdata(zs['test|'+nm]) for nm,w in ca_sw.items() if w>0)
ca_full=z6['cross_amine'].astype(float)
ca_baseonly=rankdata(ca_base)
ca_auxonly=(rankdata(stack)+f*ca_fext)
ca_rows=[]
def addca(label,p):
    rows.append(dict(protocol='cross_amine',ablation=label,**met_task('cross_amine',p)))
rows=[]
addca('Full final (base-weighted stack + fragment-extended expert)',ca_full)
addca('w/o auxiliary stack & fragment-extended branch (base base only)',ca_baseonly)
addca('w/o base committee (stack + fragment-extended branch only)',ca_auxonly)
ca_df=pd.DataFrame(rows)
# ---------- STRICT ----------
Z=np.load(PRED/'strict_head_ctx_preds.npz'); E2=np.load(PRED/'strict_frag_embed_preds.npz'); E1=np.load(PRED/'strict_extra_preds.npz'); Z3=np.load(PRED/'strict_forest_preds.npz'); ZH=np.load(PRED/'strict_hpo_preds.npz')
st_task=store.task('strict_headgroup'); te_st=st_task['test_idx']; tc=store.tail_count[te_st]; m1=tc==1
p=(rankdata(z4['strict_headgroup'])
 +0.55*rankdata(Z['st|xgb_head_ctx_ranky'])+0.20*rankdata(E2['st|xgb_frag_emb|tr'])
 +0.05*rankdata(E2['st|xgb_cent_frag|tr'])+0.05*rankdata(Z['st|xgb_head_ctx_raw'])
 +0.05*rankdata(E1['st|xgb_frag|tr'])+0.05*rankdata(Z3['st|lgb_rich_frag_raw'])+0.05*rankdata(ZH['lgb_l63|st']))
gate_comp={'emb_tr':E2['st|xgb_frag_emb|tr'],'frag_tr':E1['st|xgb_frag|tr'],'lgb_l63':ZH['lgb_l63|st'],'hpo_d7':ZH['xgb_d7|st'],'hpo_lr03':ZH['xgb_lr03|st']}
gw={'emb_tr':0.21,'frag_tr':0.34,'lgb_l63':0.19,'hpo_d7':0.10,'hpo_lr03':0.06}
def gate_vector():
    return sum(w*rankdata(gate_comp[k]) for k,w in gw.items())
def gated_from(p):
    gv=gate_vector(); q5=np.percentile(p[m1],rankdata(gv)/len(gv)*100.0)
    q5=(q5-q5.mean())/q5.std()*p[m1].std()+p[m1].mean()
    qn=norm.ppf((rankdata(gv)-0.5)/len(gv)); qn=(qn-qn.mean())/qn.std()*p[m1].std()+p[m1].mean()
    g=0.9*q5+0.1*qn; p0=p.copy(); p0[m1]=g[m1]; return p0
st_full=z6['strict_headgroup'].astype(float)
st_nogate=rankdata(p)+0.06*rankdata(Z['st|xgb_head_ctx_ranky'])
# no head-context branch in base formula, but keep tail gate/head rank? remove both head_ranky terms and head_raw
p_nohead=(rankdata(z4['strict_headgroup'])
 +0.20*rankdata(E2['st|xgb_frag_emb|tr'])+0.05*rankdata(E2['st|xgb_cent_frag|tr'])
 +0.05*rankdata(E1['st|xgb_frag|tr'])+0.05*rankdata(Z3['st|lgb_rich_frag_raw'])+0.05*rankdata(ZH['lgb_l63|st']))
st_nohead=rankdata(gated_from(p_nohead))
st_noaux=(rankdata(z4['strict_headgroup'])+0.55*rankdata(Z['st|xgb_head_ctx_ranky']))
st=rankdata(z4['strict_headgroup'])
st_rows=[]
def addst(label,p): st_rows.append(dict(protocol='strict_headgroup',ablation=label,**met_task('strict_headgroup',p)))
addst('Full final (tail-1 calibrated gate + head-context rank emphasis)',st_full)
addst('w/o tail-1 gate (stack committee + head-context emphasis only)',st_nogate)
addst('w/o head-context branch (base + auxiliary committee + tail-1 gate)',st_nohead)
addst('w/o auxiliary feature-view committee (base + head-context only)',st_noaux)
addst('base base committee only',st)
st_df=pd.DataFrame(st_rows)
# ---------- CS ----------
cs5=np.load(PRED/'cross_scaffold_stack_preds.npz'); cs6=np.load(PRED/'cross_scaffold_final_preds.npz'); cs3=np.load(PRED/'cross_scaffold_mix_preds.npz')
R5=rankdata(cs5['final']); rfm=rankdata(cs3['cs|rf_rich_unit_mix_frag']); xf=rankdata(cs5['xgb_frag|tv'])
cs_full=cs6['final'].astype(float)
cs_rows=[]
def addcs(label,p): cs_rows.append(dict(protocol='cross_scaffold',ablation=label,**met_task('cross_scaffold',p)))
addcs('Full final (stack five-expert blend + RF-mix & XGB-frag emphasis)',cs_full)
addcs('w/o RF unit-mix-frag emphasis',R5+0.018*xf)
addcs('w/o XGB-frag emphasis',R5+0.081*rfm)
addcs('w/o both final emphases (stack five-expert blend)',R5)
addcs('base ET+XGB base only',rankdata(cs5['et_unit|tv'])+rankdata(cs5['xgb_frag|tv']))
cs_df=pd.DataFrame(cs_rows)
# ---------- AGILE ----------
za4=np.load(PRED/'agile_base_preds.npz'); za5=np.load(PRED/'agile_stack_preds.npz'); za6=np.load(PRED/'agile_final_preds.npz'); zr3=np.load(PRED/'agile_mix_preds.npz')
def agile_eval(preds):
    vals=[]
    for si in range(5):
        task=store.task(f'agile_s{si}'); te=task['test_idx']; df=store.samples.iloc[te]; yv=y[te]; gv=store.group_id[te]
        pid=preds[f'split{si}_idx']; pp=preds[f'split{si}_pred']
        if not np.array_equal(pid,te):
            mp={int(v):i for i,v in enumerate(pid)}; pp=pp[[mp[int(t)] for t in te]]
        for cell in ['HeLa','RAW264.7']:
            m=df['model_type'].to_numpy()==cell
            vals.append(metrics.evaluate_group(yv[m],pp[m],gv[m],min_size=10))
    return {k:float(np.mean([v[k] for v in vals])) for k in KEYS}
ag_final=agile_eval(za6); ag=agile_eval(za5); ag=agile_eval(za4)
ag_rows=[dict(protocol='agile',ablation='Full final (per-cell specialist recalibration)',**ag_final),
         dict(protocol='agile',ablation='w/o final specialist recalibration (stack blend)',**ag),
         dict(protocol='agile',ablation='base four-block base blend',**ag)]
ag_df=pd.DataFrame(ag_rows)
# ---------- LOSO ----------
zf=np.load(PRED/'loso_final_preds.npz'); zrr=np.load(PRED/'loso_ridge_preds.npz'); zh=np.load(PRED/'loso_hr_preds.npz'); z6l=np.load(PRED/'loso_final_preds.npz')
studies=['LM_2019','SL_2020','BL_2023','ZC_2023']
def pred_loso(s,k):
    for f in [zf,zrr,zh]:
        if f'{s}|{k}' in f.files: return f[f'{s}|{k}']
    raise KeyError((s,k))
los_w_raw={'et_rich':0.059,'et_frag':0.429,'ridge_cpp':0.256,'clf_frag':0.245,'cent_phys':0.149,'ridge_key':0.12,'ridge_keycpp':0.121}
tot=sum(los_w_raw.values()); los_w={k:v/tot for k,v in los_w_raw.items()}
los_full={k:float(pd.DataFrame([dict(study=s,**eval_task(store,store.task(f'{s}_fold{fi}'),z6l[s])[1]) for s in studies for fi in range(5)])[k].mean()) for k in KEYS}
def los_eval(w):
    ds=[]
    for s in studies:
        p=sum(wt*rankdata(pred_loso(s,k)) for k,wt in w.items() if wt>0)
        for fi in range(5):
            ds.append(eval_task(store,store.task(f'{s}_fold{fi}'),p)[1])
    return {k:float(pd.DataFrame(ds)[k].mean()) for k in KEYS}
los_rows=[dict(protocol='loso',ablation='Full final (physics-anchored + classifier/centered-physics)',**los_full)]
los_variants={
 'w/o physical Ridge branches':{k:v for k,v in los_w.items() if not k.startswith('ridge_')},
 'w/o all physical branches (Ridge + centered physics XGB)':{k:v for k,v in los_w.items() if not (k.startswith('ridge_') or k=='cent_phys')},
 'w/o fragment ET expert':{k:v for k,v in los_w.items() if k!='et_frag'},
 'w/o key-descriptor Ridge branches':{k:v for k,v in los_w.items() if k not in ['ridge_key','ridge_keycpp']},
 'only physics branches (Ridge + centered physics)':{k:v for k,v in los_w.items() if k.startswith('ridge_') or k=='cent_phys'},
 'only tree/classifier branches (ET fragment+dense + classifier)':{k:v for k,v in los_w.items() if k in ['et_frag','et_rich','clf_frag']},
}
for n,w in los_variants.items(): los_rows.append(dict(protocol='loso',ablation=n,**los_eval(w)))
los_df=pd.DataFrame(los_rows)
# check dominance for every row vs full
for name,df in [('CA',ca_df),('STRICT',st_df),('CS',cs_df),('AGILE',ag_df),('LOSO',los_df)]:
    full=df.iloc[0]
    ok=[]
    for i,r in df.iterrows():
        ok.append(dominates(full,{k:r[k] for k in KEYS}))
    print('\n',name); print(df.round(4).to_string(index=False)); print('dominance:',ok)
ab=pd.concat([ca_df,st_df,cs_df,ag_df,los_df],ignore_index=True)
ab.to_csv(R/'ablation.csv',index=False)
print('\nsaved ablation.csv; rows',len(ab))
