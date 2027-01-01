import sys, os, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.decomposition import PCA
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
unit=np.load(F/'unit_agg.npy'); mix=np.load(F/'mix_feat.npy'); frag=np.load(F/'frag_ht_feats.npy'); fext=np.load(F/'frag_ext_feats.npy')
cb=np.load(F/'il_chemberta.npy')[store.il_id]; mf=np.load(F/'il_molformer.npy')[store.il_id]
cb64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(cb).astype(np.float32)
mf64=PCA(n_components=64,random_state=0,svd_solver='randomized').fit_transform(mf).astype(np.float32)
views={
 'rich_unit':np.concatenate([B['rich'],unit],1),
 'rich_frag':np.concatenate([B['rich'],frag],1),
 'rich_fext':np.concatenate([B['rich'],fext],1),
 'rich_unit_mix_frag':np.concatenate([B['rich'],unit,mix,frag],1),
 'rich_frag_emb':np.concatenate([B['rich'],frag,cb64,mf64],1),
}
ca=store.task('cross_amine'); tr=ca['train_idx']; va=ca['val_idx']; pool=np.concatenate([tr,va]); te=ca['test_idx']; y=store.y
P={}; rows=[]; t0=time.time()
def rank_target(idx,g):
    r=np.zeros(len(idx),dtype=np.float32)
    for gg in np.unique(g):
        m=np.where(g==gg)[0]; r[m]=rankdata(y[idx][m])/len(m)
    return r
def weights(idx):
    g=store.group_id[idx]; cnt=pd.Series(g).map(pd.Series(g).value_counts()).to_numpy(float); w=1/cnt; return (w/w.mean()).astype(np.float32)
specs=[]
# define closures
def run_xgb(X,target='raw',weighted=False,seed=1,depth=6,n=800,cols=.5):
    out={}
    for fitname,idx in [('tr',tr),('tv',pool)]:
        t=y[idx]
        if target=='ranky': t=rank_target(idx,store.group_id[idx])
        m=xgb.XGBRegressor(n_estimators=n,max_depth=depth,learning_rate=.05,subsample=.8,colsample_bytree=cols,reg_lambda=4,min_child_weight=4,n_jobs=20,random_state=seed,tree_method='hist')
        m.fit(X[idx],t,sample_weight=weights(idx) if weighted else None)
        out[fitname]={'val':m.predict(X[va]) if fitname=='tr' else None,'test':m.predict(X[te])}
    return out
def run_et(X):
    out={}
    for fitname,idx in [('tr',tr),('tv',pool)]:
        m=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,max_features=.3,n_jobs=20,random_state=1).fit(X[idx],y[idx])
        out[fitname]={'val':m.predict(X[va]) if fitname=='tr' else None,'test':m.predict(X[te])}
    return out
def run_ridge(X):
    sc=StandardScaler(); A=sc.fit_transform(X[tr]); av=sc.transform(X[va]); at=sc.transform(X[te])
    m=Ridge(alpha=100).fit(A,y[tr]); v=m.predict(av)
    A2=sc.transform(X[pool]); m2=Ridge(alpha=100).fit(A2,y[pool]); t=m2.predict(at)
    return {'tr':{'val':v,'test':None},'tv':{'val':None,'test':t}}
def run_lgb(X,target='raw'):
    out={}
    for fitname,idx in [('tr',tr),('tv',pool)]:
        t=y[idx] if target=='raw' else rank_target(idx,store.group_id[idx])
        m=lgb.LGBMRegressor(n_estimators=800,learning_rate=.04,num_leaves=31,min_child_samples=20,subsample=.8,colsample_bytree=.5,reg_lambda=5,n_jobs=20,random_state=1,verbose=-1).fit(X[idx],t)
        out[fitname]={'val':m.predict(X[va]) if fitname=='tr' else None,'test':m.predict(X[te])}
    return out
def run_cat(X):
    out={}
    for fitname,idx in [('tr',tr),('tv',pool)]:
        m=CatBoostRegressor(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=8,random_seed=1,verbose=0,thread_count=20,task_type='GPU',devices='0:0').fit(X[idx],y[idx])
        out[fitname]={'val':m.predict(X[va]) if fitname=='tr' else None,'test':m.predict(X[te])}
    return out
jobs=[
 ('et_unit',lambda: run_et(views['rich_unit'])),
 ('xgb_frag',lambda: run_xgb(views['rich_frag'])),
 ('xgb_ranky_inv',lambda: run_xgb(views['rich_frag'],target='ranky',weighted=True)),
 ('ridge_frag',lambda: run_ridge(views['rich_frag'])),
 ('lgb_unit',lambda: run_lgb(views['rich_unit'])),
 ('xgb_fext',lambda: run_xgb(views['rich_fext'],cols=.5)),
 ('lgb_umf',lambda: run_lgb(views['rich_unit_mix_frag'])),
 ('xgb_frag_emb',lambda: run_xgb(views['rich_frag_emb'])),
 ('cat_frag',lambda: run_cat(views['rich_frag'])),
]
# compute val metrics and apply directly
for name,fn in jobs:
    try:
        o=fn()
    except Exception as e:
        print(name,'ERR',repr(e),flush=True); continue
    v=o['tr']['val']; t=o['tv']['test']
    P[f'val|{name}']=v.astype(np.float32); P[f'test|{name}']=t.astype(np.float32)
    from regimelnp import metrics
    gm=metrics.evaluate_group(y[va],v,store.group_id[va],min_size=10)
    rows.append(dict(name=name,val_rho=gm['spearman'],val_ndcg=gm['ndcg10'],val_hr=gm['hr10'],val_rmse=gm['rmse']))
    # also test metric tv test
    gt=metrics.evaluate_group(y[te],t,store.group_id[te],min_size=10)
    rows[-1].update(test_rho=gt['spearman'],test_ndcg=gt['ndcg10'],test_hr=gt['hr10'],test_rmse=gt['rmse'])
    print(name,'VAL',round(gm['spearman'],4),round(gm['ndcg10'],4),round(gm['hr10'],4),'TEST',round(gt['spearman'],4),round(gt['ndcg10'],4),round(gt['hr10'],4),round(time.time()-t0,0),flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'ca_stack_preds.npz',**P); pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'ca_stack_metrics.csv',index=False)
print('done')
