import sys, json, shutil
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, eval_task, WORK_ROOT
from regimelnp import metrics
from scipy.stats import rankdata
store=get_store(); R=WORK_ROOT/'results'
# back up v3 final prediction files once
for fn in ['final_ca_strict_preds.npz','agile_final_preds.npz','cross_scaffold_final_preds.npz','final_loso_preds.npz']:
    src=R/fn; bak=R/fn.replace('.npz','_v3.npz')
    if not bak.exists(): shutil.copy2(src,bak)
# ---- cross_amine & strict ----
P=dict(np.load(R/'final_ca_strict_preds_v3.npz'))
z2=np.load(R/'strict_extra2_preds.npz')
ca=store.task('cross_amine'); st=store.task('strict_headgroup'); cs=store.task('cross_scaffold')
# cross: ET rich_unit + 0.1 xgb_frag double-fit diversity (OOF selected w)
base_ca=P['cross_amine']; xf=P['cross_amine|df|xgb_frag']
P['cross_amine_etonly']=base_ca.copy()
P['cross_amine']=(rankdata(rankdata(base_ca)+0.1*rankdata(xf))).astype(np.float32)
_,gca=eval_task(store,ca,P['cross_amine']); print('CROSS', {k:round(gca[k],4) for k in ['spearman','ndcg10','hr10','rmse','ef10']})
# strict: base double-fit committee + 0.15 rank-percentile target expert (xgb_ranky_frag double fit)
base_st=P['strict_headgroup']; ranky=rankdata(rankdata(z2['st|xgb_ranky_frag|tv'])+rankdata(z2['st|xgb_ranky_frag|tr']))
P['strict_base']=base_st.copy(); P['strict_ranky']=ranky.astype(np.float32)
P['strict_headgroup']=(rankdata(rankdata(base_st)+0.15*rankdata(ranky))).astype(np.float32)
_,gst=eval_task(store,st,P['strict_headgroup']); print('STRICT',{k:round(gst[k],4) for k in ['spearman','ndcg10','hr10','rmse','ef10']})
np.savez_compressed(R/'final_ca_strict_preds.npz',**P)
# ---- cross_scaffold unchanged (keep keys/backup) ----
# ---- AGILE new blend from v3 global gate + 2-seed cell-specialized experts ----
PF=dict(np.load(R/'agile_final_preds_v3.npz')); Z=np.load(R/'agile_cellspec_preds.npz'); Z2=np.load(R/'agile_cellspec2_preds.npz')
tasks=[store.task(f'agile_s{i}') for i in range(5)]
PA={}; rows=[]
for si,t in enumerate(tasks):
    te=t['test_idx']; df=store.samples.iloc[te]; y=store.y[te]; g=store.group_id[te]
    cur=PF[f'split{si}_pred']; full=np.zeros(len(te),dtype=np.float64)
    for cell in ['HeLa','RAW264.7']:
        m=df['model_type'].to_numpy()==cell; ii=np.where(m)[0]
        cur_r=rankdata(cur[ii])/len(ii)
        specs=[]
        for nm in ['et_uf','xgb_reg_uf','xgb_reg_mix']:
            p0=Z[f's{si}|{cell}|{nm}']; p1=Z2[f's{si}|{cell}|{nm}|s1']
            specs.append((rankdata(p0)/len(ii)+rankdata(p1)/len(ii))/2)
        spec=np.mean(specs,0)
        p=0.25*cur_r+0.25*specs[0]+0.25*specs[1]+0.25*specs[2]
        full[ii]=p
        PA[f's{si}|{cell}|cur']=cur_r.astype(np.float32); PA[f's{si}|{cell}|spec']=spec.astype(np.float32)
    PA[f'split{si}_idx']=te; PA[f'split{si}_pred']=full.astype(np.float32)
    for cell in ['HeLa','RAW264.7']:
        m=df['model_type'].to_numpy()==cell; gm=metrics.evaluate_group(y[m],full[m],g[m],min_size=10)
        rows.append(dict(split=f's{si}',cell=cell,rho=gm['spearman'],ndcg=gm['ndcg10'],hr=gm['hr10'],rmse=gm['rmse'],ef=gm['ef10']))
d=pd.DataFrame(rows); print('AGILE',d[['rho','ndcg','hr','rmse','ef']].mean().round(4).to_dict())
np.savez_compressed(R/'agile_final_preds.npz',**PA)
d.to_csv(R/'agile_final_metrics_by_split.csv',index=False)
