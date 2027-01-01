import sys, os, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, ExtraTreesClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy')
maccs=B['maccs']; fp=B['il_fp'].astype(np.float32)
from sklearn.decomposition import PCA
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
views={
 'rich':B['rich'], 'rich_frag':np.concatenate([B['rich'],frag],1),
 'rich_unit_frag':np.concatenate([B['rich'],unit,frag],1),
 'rich_mix_frag':np.concatenate([B['rich'],mix,frag],1),
 'rich_unit_mix_frag':np.concatenate([B['rich'],unit,mix,frag],1),
 'rich_fp':np.concatenate([B['rich'],maccs,fp],1),
 'rich_fp_unit':np.concatenate([B['rich'],maccs,fp,unit],1),
 'rich_frag_emb':np.concatenate([B['rich'],frag,cb64,mf64],1),
}
ca=store.task('cross_amine'); st=store.task('strict_headgroup'); cs=store.task('cross_scaffold')
tr=ca['train_idx']; va=ca['val_idx']; pool=np.concatenate([tr,va]); te=st['test_idx']; te_ca=ca['test_idx']; te_cs=cs['test_idx']
y=store.y
# top-decile labels for training within group
def top_labels(idx):
    g=store.group_id[idx]; lab=np.zeros(len(idx),dtype=np.int8)
    for gg in np.unique(g):
        m=np.where(g==gg)[0]
        if len(m)<5: continue
        k=max(1,int(round(0.1*len(m))))
        order=m[np.argsort(-y[idx][m])]
        lab[order[:k]]=1
    return lab
lab_pool=top_labels(pool)
def fit_predict(kind, X, fit_idx, seeds=(0,)):
    acc_ca=[]; acc_st=[]; acc_cs=[]
    for seed in seeds:
        if kind=='xgb_reg':
            m=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.6,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist'); m.fit(X[fit_idx],y[fit_idx]); pfun=lambda Z:m.predict(Z)
        elif kind=='xgb_clf':
            lab=top_labels(fit_idx); m=xgb.XGBClassifier(n_estimators=600,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.6,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist',eval_metric='logloss'); m.fit(X[fit_idx],lab); pfun=lambda Z:m.predict_proba(Z)[:,1]
        elif kind=='lgb_reg':
            m=lgb.LGBMRegressor(n_estimators=900,learning_rate=.05,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=4,n_jobs=20,random_state=seed,verbose=-1); m.fit(X[fit_idx],y[fit_idx]); pfun=lambda Z:m.predict(Z)
        elif kind=='lgb_clf':
            lab=top_labels(fit_idx); m=lgb.LGBMClassifier(n_estimators=700,learning_rate=.05,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=4,n_jobs=20,random_state=seed,verbose=-1); m.fit(X[fit_idx],lab); pfun=lambda Z:m.predict_proba(Z)[:,1]
        elif kind=='lgb_rank':
            g=pd.factorize(store.group_id[fit_idx])[0]; order=np.argsort(g,kind='stable'); inv=np.argsort(order)
            Xs=X[fit_idx][order]; ys=y[fit_idx][order]; gs=pd.Series(g).value_counts().sort_index().values
            m=lgb.LGBMRanker(objective='lambdarank',n_estimators=800,learning_rate=.05,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=4,n_jobs=20,random_state=seed,verbose=-1,label_gain=[0,1]);
            # LGBMRanker label must be int relevance; use rank within group quantized 0..4
            yy=np.zeros(len(ys),dtype=int)
            for gg in np.unique(g):
                mm=g==gg; r=rankdata(ys[mm]); yy[mm]=np.minimum(4,(r/len(r)*5).astype(int))
            m.fit(Xs,yy,group=gs); pfun=lambda Z:m.predict(Z)
        elif kind=='et_reg':
            m=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=seed); m.fit(X[fit_idx],y[fit_idx]); pfun=lambda Z:m.predict(Z)
        elif kind=='et_clf':
            lab=top_labels(fit_idx); m=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=seed); m.fit(X[fit_idx],lab); pfun=lambda Z:m.predict_proba(Z)[:,1]
        elif kind=='cat_reg':
            m=CatBoostRegressor(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=seed,verbose=0,thread_count=20,task_type='GPU',devices='0:0'); m.fit(X[fit_idx],y[fit_idx]); pfun=lambda Z:m.predict(Z)
        acc_ca.append(pfun(X[te_ca])); acc_st.append(pfun(X[te])); acc_cs.append(pfun(X[te_cs]))
    return np.mean([rankdata(a)/len(a) for a in acc_ca],0).astype(np.float32), np.mean([rankdata(a)/len(a) for a in acc_st],0).astype(np.float32), np.mean([rankdata(a)/len(a) for a in acc_cs],0).astype(np.float32)
specs=[
 ('xgb_frag','rich_frag','xgb_reg'),
 ('xgb_uf','rich_unit_frag','xgb_reg'),
 ('et_uf','rich_unit_frag','et_reg'),
 ('lgb_uf','rich_unit_frag','lgb_reg'),
 ('xgb_fp','rich_fp','xgb_reg'),
 ('lgb_fp','rich_fp','lgb_reg'),
 ('et_fp','rich_fp','et_reg'),
 ('lgb_umf','rich_unit_mix_frag','lgb_reg'),
 ('xgb_clf_ff','rich_frag','xgb_clf'),
 ('lgb_clf_ff','rich_frag','lgb_clf'),
 ('lgb_rank_ff','rich_frag','lgb_rank'),
 ('lgb_clf_uf','rich_unit_frag','lgb_clf'),
 ('lgb_rank_uf','rich_unit_frag','lgb_rank'),
 ('xgb_clf_fp','rich_fp','xgb_clf'),
 ('lgb_clf_fp','rich_fp','lgb_clf'),
 ('lgb_rank_fp','rich_fp','lgb_rank'),
 ('et_clf_ff','rich_frag','et_clf'),
]
P={}; rows=[]; t0=time.time()
for name,view,kind in specs:
    X=views[view]
    for fitname,idx in [('tv',pool),('tr',tr)]:
        key=f'{name}|{fitname}'
        pca,pst,pcs=fit_predict(kind,X,idx,seeds=(0,))
        P[f'ca|{key}']=pca; P[f'st|{key}']=pst; P[f'cs|{key}']=pcs
    # evaluate tv and double-fit average
    for nm in ['tv','tr']:
        _,gm=eval_task(store,st,P[f'st|{name}|{nm}']); rows.append(dict(name=name,fit=nm,**{k:gm[k] for k in ['spearman','ndcg10','hr10','rmse','ef10']}))
    pca=(rankdata(P[f'st|{name}|tv'])+rankdata(P[f'st|{name}|tr'])).astype(np.float32); _,gm=eval_task(store,st,pca); rows.append(dict(name=name,fit='df',**{k:gm[k] for k in ['spearman','ndcg10','hr10','rmse','ef10']}))
    print(f'{name:15s} {kind:8s} {view:18s} df rho={gm["spearman"]:.4f} ndcg={gm["ndcg10"]:.4f} hr={gm["hr10"]:.4f} rmse={gm["rmse"]:.4f} ef={gm["ef10"]:.4f} ({time.time()-t0:.0f}s)',flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'strict_extra_preds.npz',**P)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'strict_extra_metrics.csv',index=False)
print('saved')
