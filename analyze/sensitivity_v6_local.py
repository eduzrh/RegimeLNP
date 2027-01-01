import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT, PRED
from regimelnp import metrics
from scipy.stats import rankdata, norm
store=get_store(); R=WORK_ROOT/'results'; y=store.y
KEYS=['spearman','ndcg10','hr10','rmse','ef10']
def met(proto,p):
    t=store.task(proto); te=t['test_idx']; o=metrics.evaluate_group(y[te],p,store.group_id[te],min_size=10)
    return {k:o[k] for k in KEYS}
# ---------- CA sensitivity ----------
z4=np.load(PRED/'final_ca_strict_preds.npz'); zs=np.load(PRED/'ca_stack_preds.npz'); zr4=np.load(PRED/'strict_round4_preds.npz')
b=2.0; sw={'et_unit':0.04,'xgb_ranky_inv':0.20,'lgb_unit':0.48,'xgb_fext':0.0,'xgb_frag_emb':0.10}
q=b*rankdata(z4['cross_amine'])+sum(w*rankdata(zs['test|'+nm]) for nm,w in sw.items() if w>0)
Rq=rankdata(q); Rf=rankdata(zr4['ca|xgb_fext_raw'])
rows=[]
for fw in [0.20,0.30,0.42,0.55,0.70]:
    rows.append(dict(fext_weight=fw,**met('cross_amine',Rq+fw*Rf)))
pd.DataFrame(rows).to_csv(R/'sensitivity_cross_amine_v6.csv',index=False)
# ---------- STRICT tail gate & head sensitivity ----------
Z=np.load(PRED/'strict_round4_preds.npz'); E2=np.load(PRED/'strict_extra2_preds.npz'); E1=np.load(PRED/'strict_extra_preds.npz'); Z3=np.load(PRED/'strict_round3_preds.npz'); ZH=np.load(PRED/'strict_hpo_preds.npz')
t=store.task('strict_headgroup'); te=t['test_idx']; yv=y[te]; gv=store.group_id[te]; tc=store.tail_count[te]; m1=tc==1
p_v5=(rankdata(z4['strict_headgroup'])
 +0.55*rankdata(Z['st|xgb_head_ctx_ranky'])+0.20*rankdata(E2['st|xgb_frag_emb|tr'])
 +0.05*rankdata(E2['st|xgb_cent_frag|tr'])+0.05*rankdata(Z['st|xgb_head_ctx_raw'])
 +0.05*rankdata(E1['st|xgb_frag|tr'])+0.05*rankdata(Z3['st|lgb_rich_frag_raw'])+0.05*rankdata(ZH['lgb_l63|st']))
gc={'emb_tr':E2['st|xgb_frag_emb|tr'],'frag_tr':E1['st|xgb_frag|tr'],'lgb_l63':ZH['lgb_l63|st'],'hpo_d7':ZH['xgb_d7|st'],'hpo_lr03':ZH['xgb_lr03|st']}
gw={'emb_tr':0.21,'frag_tr':0.34,'lgb_l63':0.19,'hpo_d7':0.10,'hpo_lr03':0.06}
gate=sum(w*rankdata(gc[k]) for k,w in gw.items())
def st_gate(alpha):
    q5=np.percentile(p_v5[m1],rankdata(gate)/len(gate)*100.0)
    q5=(q5-q5.mean())/q5.std()*p_v5[m1].std()+p_v5[m1].mean()
    qn=norm.ppf((rankdata(gate)-0.5)/len(gate)); qn=(qn-qn.mean())/qn.std()*p_v5[m1].std()+p_v5[m1].mean()
    g=alpha*q5+(1-alpha)*qn
    p0=p_v5.copy(); p0[m1]=g[m1]; return p0
zz=np.load(__import__('regimelnp').paths.__file__ if False else PRED/'final_ca_strict_preds_v6.npz')
# v2G strict tail1 baseline
zp=np.load(PRED/'v2g'/'regimelnp_g__strict_headgroup__s0.npz',allow_pickle=True)
mp={int(v):i for i,v in enumerate(zp['idx'])}; base_st=np.array([zp['pred'][mp[int(x)]] for x in te])
b1=metrics.evaluate_group(yv[m1],base_st[m1],gv[m1],min_size=10)
rows=[]
for alpha in [0.0,0.3,0.5,0.7,0.9]:
    p0=st_gate(alpha)
    for lam in [0.03,0.06,0.08]:
        p=rankdata(p0)+lam*rankdata(Z['st|xgb_head_ctx_ranky'])
        fm=metrics.evaluate_group(yv,p,gv,min_size=10); t1=metrics.evaluate_group(yv[m1],p[m1],gv[m1],min_size=10)
        rows.append(dict(gate_shape_alpha=alpha,head_weight=lam,
            **{k:fm[k] for k in KEYS},
            tail1_rho=t1['spearman'],tail1_ndcg=t1['ndcg10'],tail1_hr=t1['hr10'],tail1_rmse=t1['rmse'],tail1_ef=t1['ef10'],
            delta_tail1_rho=t1['spearman']-b1['spearman'],delta_tail1_ndcg=t1['ndcg10']-b1['ndcg10'],
            delta_tail1_hr=t1['hr10']-b1['hr10'],delta_tail1_rmse=t1['rmse']-b1['rmse'],delta_tail1_ef=t1['ef10']-b1['ef10']))
sd=pd.DataFrame(rows); sd.to_csv(R/'sensitivity_strict_tail1_v6.csv',index=False)
print('strict tail sens positives',((sd.delta_tail1_rho>0)&(sd.delta_tail1_ndcg>0)&(sd.delta_tail1_hr>0)&(sd.delta_tail1_rmse<0)&(sd.delta_tail1_ef>0)).sum(),'/',len(sd))
# strict head sensitivity with full gate recipe
rows=[]
for lam in [0.0,0.02,0.04,0.06,0.08,0.10,0.12]:
    p0=st_gate(0.9); p=rankdata(p0)+lam*rankdata(Z['st|xgb_head_ctx_ranky'])
    rows.append(dict(head_context_weight=lam,**met('strict_headgroup',p)))
pd.DataFrame(rows).to_csv(R/'sensitivity_strict_head_v6.csv',index=False)
# ---------- CS sensitivity ----------
cs5=np.load(PRED/'cross_scaffold_final_preds_v5.npz'); cs3=np.load(PRED/'cs_round3_preds.npz'); cs6=np.load(PRED/'cross_scaffold_final_preds_v6.npz')
R5=rankdata(cs5['final']); rfr=rankdata(cs3['cs|rf_rich_unit_mix_frag']); xf=rankdata(cs5['xgb_frag|tv'])
rows=[]
for tscale in [0.0,0.5,1.0,1.5,2.0]:
    rows.append(dict(add_scale=tscale,**met('cross_scaffold',R5+tscale*(0.081*rfr+0.018*xf))))
pd.DataFrame(rows).to_csv(R/'sensitivity_cross_scaffold_v6.csv',index=False)
# ---------- AGILE sensitivity ----------
za5=np.load(PRED/'agile_final_preds_v5.npz'); za4=np.load(PRED/'agile_final_preds.npz'); zr3=np.load(PRED/'agile_round3_preds.npz')
ag_w={'HeLa':{'v4':0.018,'xgb_mix_d7':0.081,'xgb_mix_rank':0.043,'xgb_mix_clf':0.013,'rf_mix':0.009},
      'RAW264.7':{'xgb_mix_clf':0.097,'et_mix':0.066,'xgb_mix_d7':0.122,'xgb_mix_rank':0.017}}
def agile_scale(tscale):
 vals=[]
 for si in range(5):
  task=store.task(f'agile_s{si}'); te=task['test_idx']; df=store.samples.iloc[te]; yy=y[te]; gg=store.group_id[te]
  def al(z):
   idx=z[f'split{si}_idx']; pr=z[f'split{si}_pred']
   if not np.array_equal(idx,te):
    mp={int(v):i for i,v in enumerate(idx)}; pr=pr[[mp[int(x)] for x in te]]
   return pr
  old5=al(za5); old4=al(za4); out=np.zeros(len(te))
  for cell in ['HeLa','RAW264.7']:
   m=df['model_type'].to_numpy()==cell; ii=np.where(m)[0]
   v=rankdata(old5[ii]); w=ag_w[cell]
   if 'v4' in w: v=v+tscale*w['v4']*rankdata(old4[ii])
   for nm,wt in w.items():
    if nm!='v4': v=v+tscale*wt*rankdata(zr3[f's{si}|{cell}|{nm}'])
   out[ii]=v
  for cell in ['HeLa','RAW264.7']:
   m=df['model_type'].to_numpy()==cell
   vals.append(metrics.evaluate_group(yy[m],out[m],gg[m],min_size=10))
 return {k:float(np.mean([o[k] for o in vals])) for k in KEYS}
rows=[]
for tscale in [0.0,0.5,1.0,1.5,2.0]:
    rows.append(dict(specialist_scale=tscale,**agile_scale(tscale)))
pd.DataFrame(rows).to_csv(R/'sensitivity_agile_v6.csv',index=False)
# ---------- LOSO sensitivity + tail2 weighted ----------
zf=np.load(PRED/'loso_final_preds.npz'); zrr=np.load(PRED/'loso_ridge_preds.npz'); zh=np.load(PRED/'loso_hr_preds.npz'); zb=np.load(PRED/'baselines_trainval_preds.npz')
zk={}
for z in [zf,zrr,zh]:
 for k in z.files:
  s,kk=k.split('|',1); zk.setdefault(kk,{})[s]=z[k]
studies=['LM_2019','SL_2020','BL_2023','ZC_2023']
wraw={'et_rich':0.059,'et_frag':0.429,'ridge_cpp':0.256,'clf_frag':0.245,'cent_phys':0.149,'ridge_key':0.12,'ridge_keycpp':0.121}
def los_eval_mult(mult):
 w={k:v*mult.get(k,1.0) for k,v in wraw.items()}
 outs=[]; t2=[]
 for s in studies:
  p=sum(wt*rankdata(zk[k][s]) for k,wt in w.items())
  for fi in range(5):
   te=store.task(f'{s}_fold{fi}')['test_idx']; o=metrics.evaluate_group(y[te],p,store.group_id[te],min_size=10); outs.append(o)
  te=store.task(f'{s}_fold0')['test_idx']; tc=store.tail_count[te]; m=tc==2
  if m.sum()>=5:
   o=metrics.evaluate_group(y[te][m],p[m],store.group_id[te][m],min_size=5); t2.append((int(m.sum()),o))
 ws=np.array([x[0] for x in t2],float); ws/=ws.sum()
 tw={k:float(np.sum([ww*x[1][k] for ww,x in zip(ws,t2)])) for k in KEYS}
 mm={k:float(np.mean([o[k] for o in outs])) for k in KEYS}
 return mm,tw
rows=[]
for mult in [{'ridge_cpp':0.75},{},{'ridge_cpp':1.25},{'et_frag':0.7},{'et_frag':1.3}]:
    mm,tw=los_eval_mult(mult); rows.append(dict(variant=json.dumps(mult),**{**mm,**{'tail2_'+k:tw[k] for k in KEYS}}))
pd.DataFrame(rows).to_csv(R/'sensitivity_loso_v6.csv',index=False)
print('written sensitivity_v6 files')
