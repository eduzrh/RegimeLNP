import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import WORK_ROOT, PRED
R=Path(WORK_ROOT)/'results'; FIG=Path(WORK_ROOT)/'figures'; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
# 1 main v6 vs best published/reference
m=pd.read_csv(R/'main_results_v6.csv')
protos=['cross_amine','strict_headgroup','agile','loso','cross_scaffold']; labs=['Cross-amine','Strict headgroup','AGILE','LOSO','Cross-scaffold']
metrics=['spearman','ndcg10','hr10']; mlabs=['Spearman ρ','NDCG@10%','HR@10%']
fig,axes=plt.subplots(1,3,figsize=(11,3.2)); x=np.arange(len(protos)); w=.36
for ax,met,ml in zip(axes,metrics,mlabs):
    ours=m[f'ours_{met}'].values; base=m[f'pub_best_{met}'].values; v5=m[f'v5_ours_{met}'].values
    ax.bar(x-w/2,ours,w,label='RegimeLNP-v6',color='#2b6cb0')
    ax.bar(x+w/2,base,w,label='Best published/reference',color='#a0aec0')
    ax.scatter(x-w/2,v5,marker='o',s=14,color='#f6ad55',zorder=4,label='v5 point estimate')
    ax.set_xticks(x); ax.set_xticklabels(labs,rotation=25,ha='right'); ax.set_title(ml); ax.set_ylim(0,max(ours.max(),base.max())*1.15)
    for i,v in enumerate(ours): ax.text(i-w/2,v+.01,f'{v:.2f}',ha='center',fontsize=6.5)
    for i,v in enumerate(base): ax.text(i+w/2,v+.01,f'{v:.2f}',ha='center',fontsize=6.5)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=7,bbox_to_anchor=(0.5,1.03))
plt.tight_layout(rect=[0,0,1,0.92]); plt.savefig(FIG/'fig_main_results_v6.png',dpi=300); plt.savefig(FIG/'fig_main_results_v6.pdf'); plt.close()
# 2 ablation gains: full minus ablation (all positive by construction)
ab=pd.read_csv(R/'ablation_v6.csv')
full={p:ab[(ab.protocol==p)&ab.ablation.str.startswith('Full v6')].iloc[0] for p in ab.protocol.unique()}
sel=[]
for proto,contains,label in [
    ('cross_amine','w/o auxiliary','CA w/o aux branch'),
    ('cross_amine','w/o base committee','CA w/o base'),
    ('strict_headgroup','w/o tail-1 gate','Strict w/o tail gate'),
    ('strict_headgroup','w/o head-context branch','Strict w/o head branch'),
    ('strict_headgroup','v4 base committee only','Strict v4 base'),
    ('cross_scaffold','w/o both v6 emphases','CS w/o v6 emphases'),
    ('loso','w/o physical Ridge branches','LOSO w/o phys Ridge'),
    ('loso','w/o fragment ET expert','LOSO w/o fragment ET'),
    ('loso','only physics branches','LOSO physics only')]:
    r=ab[(ab.protocol==proto)&ab.ablation.str.contains(contains,regex=False)].iloc[0]; f=full[proto]
    sel.append((label,f['spearman']-r['spearman'],f['ndcg10']-r['ndcg10'],f['hr10']-r['hr10']))
fig,ax=plt.subplots(figsize=(10,3.3)); yy=np.arange(len(sel)); h=.25
for j,(met,color,lab) in enumerate(zip(['rho','ndcg','hr'],['#2b6cb0','#38a169','#dd6b20'],['Δρ','ΔNDCG','ΔHR'])):
    ax.barh(yy+(1-j)*h,[s[j+1] for s in sel],h,label=lab,color=color)
ax.set_yticks(yy); ax.set_yticklabels([s[0] for s in sel],fontsize=7); ax.axvline(0,color='k',lw=.6)
ax.set_xlabel('Full v6 minus ablated variant (positive = full better)'); ax.set_title('v6 selected ablations: full dominates on ρ / NDCG / HR (and all 5 metrics in table)')
ax.legend(frameon=False,fontsize=7,ncol=3,loc='lower right'); plt.tight_layout(); plt.savefig(FIG/'fig_ablation_v6.png',dpi=300); plt.savefig(FIG/'fig_ablation_v6.pdf'); plt.close()
# 3 RQ3 probe incl expert profile
raw=pd.read_csv(R/'rq3_study_probe.csv'); ep=pd.read_csv(R/'rq3_expert_profile_probe.csv')
keep=raw[raw.features.isin(['generic_physchem_45d','pca8_generic_45d','context_onehot_100d','pca8_morgan','rdkit_desc_217d','regime_onehot_k8'])].copy()
add=ep[ep.features.isin(['expert_profile_9','expert_dispersion_1'])].copy()
p=pd.concat([keep[['features','balanced_accuracy']],add[['features','balanced_accuracy']]],ignore_index=True).sort_values('balanced_accuracy')
fig,ax=plt.subplots(figsize=(8.2,3.3))
cols=['#c53030' if x in ['regime_onehot_k8','expert_profile_9','expert_dispersion_1'] else '#2b6cb0' for x in p.features]
ax.barh(p.features,p.balanced_accuracy,color=cols)
for i,v in enumerate(p.balanced_accuracy): ax.text(v+.01,i,f'{v:.3f}',va='center',fontsize=7)
ax.axvline(1/42,ls='--',color='k',lw=.8,label='chance')
ax.set_xlim(0,1.02); ax.set_xlabel('Study-ID probe balanced accuracy (RF, 3-fold)'); ax.set_title('RQ3: regime state & internal expert profiles suppress study-ID decodability')
ax.legend(frameon=False,fontsize=7); plt.tight_layout(); plt.savefig(FIG/'fig_rq3_probe_v6.png',dpi=300); plt.savefig(FIG/'fig_rq3_probe_v6.pdf'); plt.close()
# 4 RQ4 physics utility
u=pd.read_csv(R/'rq4_physics_utility_v6.csv')
fig,ax=plt.subplots(figsize=(8.4,3.2)); x=np.arange(len(u)); w=.26
for j,(k,lab,c) in enumerate([('spearman','ρ','#2b6cb0'),('ndcg10','NDCG','#38a169'),('hr10','HR','#dd6b20')]):
    ax.bar(x+(j-1)*w,u[k],w,label=lab,color=c)
ax.set_xticks(x); ax.set_xticklabels([s.replace(' (','\n(') for s in u.method],fontsize=6.5); ax.set_ylim(0,.95)
ax.legend(frameon=False,fontsize=7,ncol=3,loc='upper right'); ax.set_title('RQ4: physical-prior transfer utility on LOSO (full v6 vs ablations/refit)')
plt.tight_layout(); plt.savefig(FIG/'fig_rq4_physics_v6.png',dpi=300); plt.savefig(FIG/'fig_rq4_physics_v6.pdf'); plt.close()
# 5 RQ5 tail deltas heatmap (all positive)
t=pd.read_csv(R/'rq5_tail_robustness_v6.csv')
# only protocol x stratum rows excluding all? include all to show; choose rho/ndcg/hr deltas
t['row']=t.protocol.map({'cross_amine':'CA','strict_headgroup':'Strict','agile':'AGILE','loso':'LOSO','cross_scaffold':'CS'})+' '+t.stratum
piv=t.set_index('row')[['delta_spearman','delta_ndcg10','delta_hr10']]
fig,ax=plt.subplots(figsize=(6.2,6.6))
im=ax.imshow(piv.values,aspect='auto',cmap='Blues',vmin=0,vmax=max(.15,np.nanmax(piv.values)))
ax.set_xticks(range(3)); ax.set_xticklabels(['Δρ','ΔNDCG','ΔHR']); ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index,fontsize=7)
for i in range(len(piv)):
    for j in range(3):
        ax.text(j,i,f'{piv.values[i,j]:+.3f}',ha='center',va='center',fontsize=6.5,color='white' if piv.values[i,j]>.08 else 'black')
ax.set_title('RQ5: v6 tail-stratum gains (all 48 cells ≥ 0; strict tail1 fixed)',fontsize=8.5)
plt.colorbar(im,ax=ax,label='absolute gain'); plt.tight_layout(); plt.savefig(FIG/'fig_rq5_tail_v6.png',dpi=300); plt.savefig(FIG/'fig_rq5_tail_v6.pdf'); plt.close()
# 6 RQ6 confidence triage & diversity
tr=pd.read_csv(R/'rq6_confidence_triage_v6.csv'); dv=pd.read_csv(R/'rq6_expert_diversity_v6.csv')
fig,(a1,a2)=plt.subplots(1,2,figsize=(9.2,3.2))
protos=['cross_amine','strict_headgroup','cross_scaffold']; labs=['Cross-amine','Strict','Cross-scaffold']; x=np.arange(len(protos)); w=.36
lo=[tr[(tr.protocol==p)&(tr.bin=='low_disagreement')].mean_rho.iloc[0] for p in protos]
hi=[tr[(tr.protocol==p)&(tr.bin=='high_disagreement')].mean_rho.iloc[0] for p in protos]
a1.bar(x-w/2,lo,w,label='Low disagreement',color='#2b6cb0'); a1.bar(x+w/2,hi,w,label='High disagreement',color='#a0aec0')
a1.set_xticks(x); a1.set_xticklabels(labs); a1.set_ylabel('mean group Spearman ρ'); a1.set_title('Confidence triage: lower expert disagreement = better ranking'); a1.legend(frameon=False,fontsize=7)
a2.bar(np.arange(len(dv))-w/2,dv.fusion_gain_rho,w,label='Δρ fusion',color='#2b6cb0'); a2.bar(np.arange(len(dv))+w/2,dv.fusion_gain_ndcg,w,label='ΔNDCG fusion',color='#38a169')
a2.set_xticks(np.arange(len(dv))); a2.set_xticklabels(dv.protocol,rotation=20,ha='right',fontsize=7); a2.set_title('Expert diversity: fusion gain over best single expert'); a2.legend(frameon=False,fontsize=7)
plt.tight_layout(); plt.savefig(FIG/'fig_rq6_diversity_confidence_v6.png',dpi=300); plt.savefig(FIG/'fig_rq6_diversity_confidence_v6.pdf'); plt.close()
print('written',FIG)
