import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT, REPO
from scipy.stats import rankdata
from regimelnp import metrics
store=get_store(); R=WORK_ROOT/'results'
# ---------- cross_amine ----------
z4=np.load(R/'ca_strict_base_preds.npz'); zs=np.load(R/'ca_stack_preds.npz')
ca=store.task('cross_amine'); y=store.y[ca['test_idx']]; g=store.group_id[ca['test_idx']]
base=z4['cross_amine']
sw={'et_unit':1.0,'xgb_ranky_inv':0.3,'lgb_unit':0.5,'xgb_fext':0.5,'xgb_frag_emb':0.1}
stack=sum(w*rankdata(zs['test|'+nm]) for nm,w in sw.items())
ca_final=(rankdata(rankdata(base)+stack)+0.25*rankdata(np.load(R/'strict_head_ctx_preds.npz')['ca|xgb_fext_raw'])).astype(np.float32)
# ---------- strict (base unchanged for now) ----------
st=store.task('strict_headgroup'); yst=store.y[st['test_idx']]; gst=store.group_id[st['test_idx']]
z_r4=np.load(R/'strict_head_ctx_preds.npz'); z_r3=np.load(R/'strict_forest_preds.npz'); z_e2=np.load(R/'strict_frag_embed_preds.npz'); z_e1=np.load(R/'strict_extra_preds.npz'); z_hpo=np.load(R/'strict_hpo_preds.npz')
st_comp=(rankdata(z4['strict_headgroup'])
 +0.55*rankdata(z_r4['st|xgb_head_ctx_ranky'])
 +0.20*rankdata(z_e2['st|xgb_frag_emb|tr'])
 +0.05*rankdata(z_e2['st|xgb_cent_frag|tr'])
 +0.05*rankdata(z_r4['st|xgb_head_ctx_raw'])
 +0.05*rankdata(z_e1['st|xgb_frag|tr'])
 +0.05*rankdata(z_r3['st|lgb_rich_frag_raw'])
 +0.05*rankdata(z_hpo['lgb_l63|st']))
st_final=st_comp.astype(np.float32)
# ---------- agile ----------
za=np.load(R/'agile_base_preds.npz'); zr=np.load(R/'agile_mix_preds.npz')
ag_new={}; ag_rows=[]
for si in range(5):
    t=store.task(f'agile_s{si}'); te=t['test_idx']; df=store.samples.iloc[te]; yy=store.y[te]; gg=store.group_id[te]
    idx=za[f'split{si}_idx']; oldp=za[f'split{si}_pred']
    # align oldp to te if idx differs
    if not np.array_equal(idx,te):
        mp={int(v):i for i,v in enumerate(idx)}; oldp=oldp[[mp[int(v)] for v in te]]
    out=np.zeros(len(te),dtype=np.float32)
    for cell in ['HeLa','RAW264.7']:
        m=df['model_type'].to_numpy()==cell; ii=np.where(m)[0]; n=len(ii)
        v=rankdata(oldp[ii])/n + 0.25*rankdata(zr[f's{si}|{cell}|xgb_mix_d6'])/n
        out[ii]=v
    ag_new[f'split{si}_idx']=te; ag_new[f'split{si}_pred']=rankdata(out).astype(np.float32)
    gm=metrics.evaluate_group(yy,out,gg,min_size=10); ag_rows.append(gm)
ag_df=pd.DataFrame(ag_rows)
print('AGILE stack',ag_df[['spearman','ndcg10','hr10','rmse','ef10']].mean().round(4).to_dict())
# ---------- cross_scaffold ----------
zcs=np.load(R/'cross_scaffold_base_preds.npz'); zcr=np.load(R/'cross_scaffold_mix_preds.npz')
cs=store.task('cross_scaffold'); ycs=store.y[cs['test_idx']]; gcs=store.group_id[cs['test_idx']]
cs_final=(rankdata(zcs['et_unit|tv'])+rankdata(zcs['xgb_frag|tv'])+rankdata(zcr['cs|rf_rich_unit'])+rankdata(zcr['cs|rf_rich_unit_mix_frag'])+rankdata(zcr['cs|xgb_rich_unit_frag_emb_raw'])).astype(np.float32)
print('CS stack',{k:round(v,4) for k,v in metrics.evaluate_group(ycs,cs_final,gcs,min_size=10).items() if k in ['spearman','ndcg10','hr10','rmse','ef10']})
# ---------- loso ----------
studies=['LM_2019','SL_2020','BL_2023','ZC_2023']; zf=np.load(R/'loso_final_preds.npz'); zrr=np.load(R/'loso_ridge_preds.npz'); zh=np.load(R/'loso_hr_preds.npz')
w={'et_frag':.35,'ridge_cpp':.18,'ridge_key':.12,'ridge_keycpp':.10,'cent_phys':.20,'et_rich':.05,'clf_frag':.20}
tot=sum(w.values()); w={k:v/tot for k,v in w.items()}
def pred(s,k):
    for f in [zf,zrr,zh]:
        if f'{s}|{k}' in f.files: return f[f'{s}|{k}']
    raise KeyError((s,k))
los_new={}; los_rows=[]
for s in studies:
    p=sum(wt*rankdata(pred(s,k)) for k,wt in w.items() if wt>0).astype(np.float32); los_new[s]=p
    for fi in range(5):
        _,gm=eval_task(store,store.task(f'{s}_fold{fi}'),p); gm['study']=s; los_rows.append(gm)
print('LOSO stack',pd.DataFrame(los_rows)[['spearman','ndcg10','hr10','rmse','ef10']].mean().round(4).to_dict())
# save new files (preserve base files)
zout=dict(z4); zout['cross_amine']=ca_final; zout['strict_headgroup']=st_final
np.savez_compressed(R/'ca_strict_stack_preds.npz',**zout)
np.savez_compressed(R/'agile_stack_preds.npz',**ag_new)
np.savez_compressed(R/'cross_scaffold_stack_preds.npz',**{**dict(zcs),'final':cs_final})
np.savez_compressed(R/'loso_stack_preds.npz',**los_new)
json.dump({'cross_amine':{'weights':{'base_equal':0.5,'val_stack_equal':0.5},'stack':sw},'agile':{'note':'base four-block + 0.25 xgb_mix_d6 rank per cell'},'cross_scaffold':{'note':'equal rank sum et_unit|xgb_frag|rf_rich_unit|rf_rich_unit_mix_frag'},'loso':{'weights':w}},open(R/'stack_weights.json','w'),indent=2)
print('saved stack finals')
