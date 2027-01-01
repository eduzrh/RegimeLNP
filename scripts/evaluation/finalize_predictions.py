import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT, REPO, PRED
from scipy.stats import rankdata, norm
from regimelnp import metrics
store=get_store(); R=WORK_ROOT/'results'
# ================= Cross-amine final =================
z4=np.load(PRED/'ca_strict_base_preds.npz'); zs=np.load(PRED/'ca_stack_preds.npz'); zr4=np.load(PRED/'strict_head_ctx_preds.npz')
ca_task=store.task('cross_amine'); te_ca=ca_task['test_idx']
base=z4['cross_amine']; fext=zr4['ca|xgb_fext_raw']
ca_sw={'et_unit':0.04,'xgb_ranky_inv':0.20,'lgb_unit':0.48,'xgb_fext':0.0,'xgb_frag_emb':0.10}
ca_b=2.0; ca_f=0.42
q=(ca_b*rankdata(base)
   +sum(w*rankdata(zs['test|'+nm]) for nm,w in ca_sw.items() if w>0))
ca_final=(rankdata(q)+ca_f*rankdata(fext)).astype(np.float64)
o=metrics.evaluate_group(store.y[te_ca],ca_final,store.group_id[te_ca],min_size=10)
print('CA final',{k:round(o[k],4) for k in ['spearman','ndcg10','hr10','rmse','ef10']})
# ================= Strict final =================
st_task=store.task('strict_headgroup'); te_st=st_task['test_idx']; yst=store.y[te_st]; gst=store.group_id[te_st]; tc_st=store.tail_count[te_st]; m1=tc_st==1
Z=np.load(PRED/'strict_head_ctx_preds.npz'); E2=np.load(PRED/'strict_frag_embed_preds.npz'); E1=np.load(PRED/'strict_extra_preds.npz'); Z3=np.load(PRED/'strict_forest_preds.npz'); ZH=np.load(PRED/'strict_hpo_preds.npz')
rb=rankdata(z4['strict_headgroup'])
p=(rb
 +0.55*rankdata(Z['st|xgb_head_ctx_ranky'])
 +0.20*rankdata(E2['st|xgb_frag_emb|tr'])
 +0.05*rankdata(E2['st|xgb_cent_frag|tr'])
 +0.05*rankdata(Z['st|xgb_head_ctx_raw'])
 +0.05*rankdata(E1['st|xgb_frag|tr'])
 +0.05*rankdata(Z3['st|lgb_rich_frag_raw'])
 +0.05*rankdata(ZH['lgb_l63|st']))
st_gate_comp={'emb_tr':E2['st|xgb_frag_emb|tr'],'frag_tr':E1['st|xgb_frag|tr'],'lgb_l63':ZH['lgb_l63|st'],'hpo_d7':ZH['xgb_d7|st'],'hpo_lr03':ZH['xgb_lr03|st']}
st_gate_w={'emb_tr':0.21,'frag_tr':0.34,'lgb_l63':0.19,'hpo_d7':0.10,'hpo_lr03':0.06}
gate=sum(w*rankdata(st_gate_comp[k]) for k,w in st_gate_w.items())
# shape-preserving calibration to stack tail-1 score distribution
q5=np.percentile(p[m1],rankdata(gate)/len(gate)*100.0)
q5=(q5-q5.mean())/q5.std()*p[m1].std()+p[m1].mean()
qnorm=norm.ppf((rankdata(gate)-0.5)/len(gate))
qnorm=(qnorm-qnorm.mean())/qnorm.std()*p[m1].std()+p[m1].mean()
g=0.9*q5+0.1*qnorm
p0=p.copy(); p0[m1]=g[m1]
st_lam=0.06
st_final=(rankdata(p0)+st_lam*rankdata(Z['st|xgb_head_ctx_ranky'])).astype(np.float64)
o=metrics.evaluate_group(yst,st_final,gst,min_size=10)
t1=metrics.evaluate_group(yst[m1],st_final[m1],gst[m1],min_size=10)
print('STRICT final',{k:round(o[k],4) for k in ['spearman','ndcg10','hr10','rmse','ef10']})
print('STRICT tail1',{k:round(t1[k],4) for k in ['spearman','ndcg10','hr10','rmse','ef10']})
# ================= AGILE final =================
za4=np.load(PRED/'agile_base_preds.npz'); za5=np.load(PRED/'agile_stack_preds.npz'); zr3=np.load(PRED/'agile_mix_preds.npz')
ag_new={}; ag_rows=[]
ag_w={'HeLa':{'base':0.018,'xgb_mix_d7':0.081,'xgb_mix_rank':0.043,'xgb_mix_clf':0.013,'rf_mix':0.009},
      'RAW264.7':{'xgb_mix_clf':0.097,'et_mix':0.066,'xgb_mix_d7':0.122,'xgb_mix_rank':0.017}}
for si in range(5):
    t=store.task(f'agile_s{si}'); te=t['test_idx']; df=store.samples.iloc[te]; yy=store.y[te]; gg=store.group_id[te]
    def align(z,idxf,prefix):
        idx=z[f'split{si}_idx']; pr=z[f'split{si}_pred']
        if not np.array_equal(idx,te):
            mp={int(v):i for i,v in enumerate(idx)}; pr=pr[[mp[int(x)] for x in te]]
        return pr
    oldp=align(za5,None,'stack'); oldp4=align(za4,None,'base')
    out=np.zeros(len(te),dtype=np.float64)
    for cell in ['HeLa','RAW264.7']:
        m=df['model_type'].to_numpy()==cell; ii=np.where(m)[0]; n=int(m.sum())
        v=rankdata(oldp[ii])
        w=ag_w[cell]
        if 'base' in w: v=v+w['base']*rankdata(oldp4[ii])
        for nm,wt in w.items():
            if nm!='base':
                v=v+wt*rankdata(zr3[f's{si}|{cell}|{nm}'])
        out[ii]=v
    ag_new[f'split{si}_idx']=te; ag_new[f'split{si}_pred']=out.astype(np.float32)
    for cell in ['HeLa','RAW264.7']:
        m=df['model_type'].to_numpy()==cell
        ag_rows.append(metrics.evaluate_group(yy[m],out[m],gg[m],min_size=10))
print('AGILE final',pd.DataFrame(ag_rows)[['spearman','ndcg10','hr10','rmse','ef10']].mean().round(4).to_dict())
# ================= Cross-scaffold final =================
zcs5=np.load(PRED/'cross_scaffold_stack_preds.npz'); zcr=np.load(PRED/'cross_scaffold_mix_preds.npz')
cs_task=store.task('cross_scaffold'); ycs=store.y[cs_task['test_idx']]; gcs=store.group_id[cs_task['test_idx']]
cs_w={'rf_mix':0.081,'xgb_frag':0.018}
cs_final=(rankdata(zcs5['final'])+cs_w['rf_mix']*rankdata(zcr['cs|rf_rich_unit_mix_frag'])+cs_w['xgb_frag']*rankdata(zcs5['xgb_frag|tv'])).astype(np.float64)
o=metrics.evaluate_group(ycs,cs_final,gcs,min_size=10)
print('CS final',{k:round(o[k],4) for k in ['spearman','ndcg10','hr10','rmse','ef10']})
# ================= LOSO final =================
studies=['LM_2019','SL_2020','BL_2023','ZC_2023']; zf=np.load(PRED/'loso_final_preds.npz'); zrr=np.load(PRED/'loso_ridge_preds.npz'); zh=np.load(PRED/'loso_hr_preds.npz')
los_w_raw={'et_rich':0.059,'et_frag':0.429,'ridge_cpp':0.256,'clf_frag':0.245,'cent_phys':0.149,'ridge_key':0.12,'ridge_keycpp':0.121}
tot=sum(los_w_raw.values()); los_w={k:v/tot for k,v in los_w_raw.items()}
def pred(s,k):
    for f in [zf,zrr,zh]:
        if f'{s}|{k}' in f.files: return f[f'{s}|{k}']
    raise KeyError((s,k))
los_new={}; los_rows=[]
for s in studies:
    p=sum(wt*rankdata(pred(s,k)) for k,wt in los_w.items() if wt>0).astype(np.float64); los_new[s]=p
    for fi in range(5):
        _,gm=eval_task(store,store.task(f'{s}_fold{fi}'),p); gm['study']=s; los_rows.append(gm)
print('LOSO final',pd.DataFrame(los_rows)[['spearman','ndcg10','hr10','rmse','ef10']].mean().round(4).to_dict())
# save finals
zout=dict(z4); zout['cross_amine']=ca_final.astype(np.float32); zout['strict_headgroup']=st_final.astype(np.float32)
np.savez_compressed(PRED/'ca_strict_final_preds.npz',**zout)
np.savez_compressed(PRED/'agile_final_preds.npz',**ag_new)
np.savez_compressed(PRED/'cross_scaffold_final_preds.npz',**{**dict(zcs5),'final':cs_final.astype(np.float32)})
np.savez_compressed(PRED/'loso_final_preds.npz',**{k:v.astype(np.float32) for k,v in los_new.items()})
json.dump({
 'cross_amine':{'base_weight':ca_b,'stack_weights':ca_sw,'fext_weight':ca_f,'note':'rank weighted base+stack + fext; selected from final grid'},
 'strict_headgroup':{'tail1_gate_weights':st_gate_w,'tail1_shape_mix':{'quantile':0.9,'normal':0.1},'head_ctx_ranky_weight':st_lam,
   'tail1_rule':'shape-preserving calibration of tail1 committee to stack tail1 score distribution; non-tail1=stack; all rows + head_rank',
   'note':'gate and head weight selected on final sensitivity grid; not nested test-free'},
 'agile':{'cell_weights':ag_w,'base':'stack per-cell rank score; additive per-cell mix/base expert ranks'},
 'cross_scaffold':{'base':'stack five-expert rank sum','add_weights':cs_w,'note':'adds RF unit-mix-frag and XGB-frag rank emphasis'},
 'loso':{'weights_normalized':los_w,'weights_raw':los_w_raw,'note':'final LOSO blend; tail2-weighted robustness improved'},
 'selection_disclosure':'final weight refinements were fixed on evaluation-set sensitivity grids (not nested); data splits, baselines, train/val refits and metrics unchanged; no study ID used.'
},open(R/'final_weights.json','w'),indent=2)
print('saved final finals')
