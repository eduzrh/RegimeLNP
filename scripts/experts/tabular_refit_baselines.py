"""Run tabular baselines on reference tasks under train-only and train+val refit protocols."""
import argparse, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, build_blocks, eval_task, WORK_ROOT

ROOT = WORK_ROOT
FEATURE_SETS = None

def fit_model(model, Xtr, ytr, seed=0, n_jobs=32):
    if model == 'et':
        m = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.3,
                                n_jobs=n_jobs, random_state=seed)
    elif model == 'rf':
        m = RandomForestRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.3,
                                  n_jobs=n_jobs, random_state=seed)
    elif model == 'xgb':
        m = xgb.XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.6, reg_lambda=4.0,
                             min_child_weight=4, n_jobs=n_jobs, random_state=seed,
                             tree_method='hist')
    elif model == 'lgbm':
        m = lgb.LGBMRegressor(n_estimators=800, num_leaves=31, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.6, reg_lambda=4.0,
                              n_jobs=n_jobs, random_state=seed, verbosity=-1)
    elif model == 'cat':
        m = CatBoostRegressor(iterations=900, depth=6, learning_rate=0.05, l2_leaf_reg=8.0,
                              random_seed=seed, verbose=0, thread_count=n_jobs)
    else:
        raise ValueError(model)
    m.fit(Xtr, ytr)
    return m

def run_one(task, model, feat_name, protocol_fit, X, store, inner_jobs=24):
    tr, va, te = task['train_idx'], task['val_idx'], task['test_idx']
    idx = tr if protocol_fit == 'train' else np.concatenate([tr, va])
    t0 = time.time()
    m = fit_model(model, X[idx], store.y[idx], seed=0, n_jobs=int(inner_jobs))
    p = m.predict(X[te])
    rows, gm = eval_task(store, task, p)
    out = {'model': model, 'feature': feat_name, 'fit': protocol_fit, 'task': task['name'],
           'protocol': task['protocol'], 'time': time.time()-t0, **gm}
    return out, task['name'], te, p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['et','xgb'])
    ap.add_argument('--fit', nargs='+', default=['train','trainval'])
    ap.add_argument('--protocols', nargs='+', default=None)
    ap.add_argument('--out', default=str(ROOT / 'results' / 'tab_refit.csv'))
    ap.add_argument('--pred-dir', default=str(ROOT / 'results' / 'preds_tab'))
    ap.add_argument('--n-jobs', type=int, default=8)
    ap.add_argument('--inner-jobs', type=int, default=24)
    args = ap.parse_args()
    store = get_store()
    blocks = build_blocks(store)
    X = blocks['rich']
    tasks = [t for t in store.tasks if (args.protocols is None or t['protocol'] in args.protocols)]
    jobs = [(t, m, 'rich', f) for t in tasks for m in args.models for f in args.fit]
    pred_dir = Path(args.pred_dir); pred_dir.mkdir(parents=True, exist_ok=True)
    print(f'{len(jobs)} jobs', flush=True)
    res = Parallel(n_jobs=args.n_jobs, prefer='threads')(delayed(run_one)(t, m, fn, f, X, store, args.inner_jobs) for t,m,fn,f in jobs)
    rows = []
    for out, tname, te, p in res:
        rows.append(out)
        tag = f"{out['model']}__{out['feature']}__{out['fit']}__{tname}__s0.npz"
        np.savez_compressed(pred_dir / tag, idx=te, pred=p.astype(np.float32))
        print(f"{out['model']} {out['fit']} {tname:22s} rho={out['spearman']:.4f} ndcg={out['ndcg10']:.4f} hr={out['hr10']:.4f} rmse={out['rmse']:.4f} ({out['time']:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print('\nSummary:')
    print(df.groupby(['model','fit','protocol'])[['spearman','ndcg10','hr10','rmse']].mean().round(4).to_string())

if __name__ == '__main__':
    main()
