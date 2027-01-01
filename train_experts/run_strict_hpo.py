import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
import xgboost as xgb, lightgbm as lgb
store=get_store(); B=build_blocks(store); F=WORK_ROOT/'features'
frag=np.load(F/'frag_ht_feats.npy'); unit=np.load(F/'unit_agg.npy')
views={'rich_frag':np.concatenate([B['rich'],frag],1),'rich_unit_frag':np.concatenate([B['rich'],unit,frag],1)}
ca=store.task('cross_amine'); st=store.task('strict_headgroup'); tr=ca['train_idx']; va=ca['val_idx']; pool=np.concatenate([tr,va]); te=st['test_idx']; teca=ca['test_idx']; y=store.y
configs=[
 ('xgb_d4','xgb',{'n_estimators':1000,'max_depth':4,'learning_rate':.04,'subsample':.8,'colsample_bytree':.6,'reg_lambda':4,'min_child_weight':4}),
 ('xgb_d5','xgb',{'n_estimators':900,'max_depth':5,'learning_rate':.04,'subsample':.8,'colsample_bytree':.6,'reg_lambda':4,'min_child_weight':4}),
 ('xgb_d7','xgb',{'n_estimators':700,'max_depth':7,'learning_rate':.04,'subsample':.8,'colsample_bytree':.6,'reg_lambda':4,'min_child_weight':4}),
 ('xgb_d8','xgb',{'n_estimators':600,'max_depth':8,'learning_rate':.04,'subsample':.8,'colsample_bytree':.6,'reg_lambda':4,'min_child_weight':4}),
 ('xgb_mcw12','xgb',{'n_estimators':800,'max_depth':6,'learning_rate':.05,'subsample':.8,'colsample_bytree':.6,'reg_lambda':4,'min_child_weight':12}),
 ('xgb_reg20','xgb',{'n_estimators':800,'max_depth':6,'learning_rate':.05,'subsample':.8,'colsample_bytree':.6,'reg_lambda':20,'min_child_weight':4}),
 ('xgb_cs4','xgb',{'n_estimators':900,'max_depth':6,'learning_rate':.05,'subsample':.8,'colsample_bytree':.4,'reg_lambda':4,'min_child_weight':4}),
 ('xgb_lr03','xgb',{'n_estimators':1500,'max_depth':6,'learning_rate':.03,'subsample':.8,'colsample_bytree':.6,'reg_lambda':8,'min_child_weight':4}),
 ('lgb_l15','lgb',{'n_estimators':900,'learning_rate':.05,'num_leaves':15,'min_child_samples':30,'subsample':.8,'colsample_bytree':.5,'reg_lambda':4}),
 ('lgb_l63','lgb',{'n_estimators':700,'learning_rate':.05,'num_leaves':63,'min_child_samples':10,'subsample':.8,'colsample_bytree':.5,'reg_lambda':4}),
 ('lgb_reg20','lgb',{'n_estimators':1000,'learning_rate':.04,'num_leaves':31,'min_child_samples':50,'subsample':.8,'colsample_bytree':.4,'reg_lambda':20}),
 ('et_leaf5','et',{'n_estimators':300,'min_samples_leaf':5,'max_features':.3}),
 ('et_mf5','et',{'n_estimators':300,'min_samples_leaf':2,'max_features':.5}),
]
P={}; rows=[]; t0=time.time()
for cname,kind,par in configs:
  for vname in ['rich_frag']:
    X=views[vname]
    if kind=='xgb':
        m=xgb.XGBRegressor(n_estimators=par['n_estimators'],max_depth=par['max_depth'],learning_rate=par['learning_rate'],subsample=par['subsample'],colsample_bytree=par['colsample_bytree'],reg_lambda=par['reg_lambda'],min_child_weight=par['min_child_weight'],n_jobs=20,random_state=0,tree_method='hist'); m.fit(X[pool],y[pool])
    elif kind=='lgb':
        m=lgb.LGBMRegressor(n_estimators=par['n_estimators'],learning_rate=par['learning_rate'],num_leaves=par['num_leaves'],min_child_samples=par['min_child_samples'],subsample=par['subsample'],colsample_bytree=par['colsample_bytree'],reg_lambda=par['reg_lambda'],n_jobs=20,random_state=0,verbose=-1); m.fit(X[pool],y[pool])
    else:
        m=ExtraTreesRegressor(n_estimators=par['n_estimators'],min_samples_leaf=par['min_samples_leaf'],max_features=par['max_features'],n_jobs=20,random_state=0); m.fit(X[pool],y[pool])
    pst=rankdata(m.predict(X[te])).astype(np.float32); pca=rankdata(m.predict(X[teca])).astype(np.float32)
    P[f'{cname}|st']=pst; P[f'{cname}|ca']=pca
    _,gm=eval_task(store,st,pst)
    from regimelnp import metrics
    g2=metrics.spearman(y[te][store.group_id[te]==2],pst[store.group_id[te]==2])
    rows.append(dict(name=cname,kind=kind,rho=gm['spearman'],ndcg=gm['ndcg10'],hr=gm['hr10'],rmse=gm['rmse'],g2=g2))
    print(f'{cname:10s} rho={gm["spearman"]:.4f} ndcg={gm["ndcg10"]:.4f} hr={gm["hr10"]:.4f} rmse={gm["rmse"]:.4f} g2={g2:.3f} ({time.time()-t0:.0f}s)',flush=True)
    np.savez_compressed(WORK_ROOT/'results'/'strict_hpo_preds.npz',**P)
    pd.DataFrame(rows).to_csv(WORK_ROOT/'results'/'strict_hpo_metrics.csv',index=False)
print('saved')
