"""Expanded final evaluation suite: multiple NDCG/HR/EF cutoffs, rank correlations,
within-group z-MAE, per-study/cell breakdowns, extended significance, and
extended ablation / RQ4 / RQ5 / RQ6 diagnostics.

All numbers are derived from frozen final / stack / reference / matched train+val refit
predictions; no model is retrained and no split/baseline is changed.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_store, WORK_ROOT, REPO, PRED

store = get_store(); R = WORK_ROOT / 'results'; y = store.y

METRICS = [
    'spearman', 'pearson', 'kendall', 'rmse', 'mae',
    'ndcg5p', 'ndcg10p', 'ndcg20p', 'ndcg30p',
    'hr5p', 'hr10p', 'hr20p', 'hr30p',
    'ef5p', 'ef10p', 'ef20p', 'ef30p',
    'ndcg5k', 'ndcg10k', 'ndcg20k',
    'hr5k', 'hr10k', 'hr20k',
]
SELECTED = [
    'spearman', 'pearson', 'kendall',
    'ndcg5p', 'ndcg10p', 'ndcg20p', 'ndcg30p',
    'ndcg5k', 'ndcg10k', 'ndcg20k',
    'hr10p', 'hr20p', 'hr30p',
    'ef10p', 'ef20p', 'ef30p',
    'rmse', 'mae',
]
LOWER = {'rmse', 'mae'}
STUDIES = ['LM_2019', 'SL_2020', 'BL_2023', 'ZC_2023']


def ndcg_at_k(yt, yp, k):
    n = len(yt); k = min(k, n)
    if n < 2:
        return np.nan
    order = np.argsort(-yp)[:k]
    gains = yt[order] - yt.min()
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    idcg = float((np.sort(yt - yt.min())[::-1][:k] * disc).sum())
    return float((gains * disc).sum() / idcg) if idcg > 1e-15 else np.nan


def topk_recall(yt, yp, k):
    n = len(yt); k = max(1, min(k, n))
    true = set(np.argsort(-yt)[:k].tolist())
    pred = set(np.argsort(-yp)[:k].tolist())
    return len(true & pred) / k


def ndcg_frac(yt, yp, frac):
    n = len(yt); k = max(1, int(round(frac * n)))
    return ndcg_at_k(yt, yp, k)


def ef_frac(yt, yp, frac):
    n = len(yt); k = max(1, int(round(frac * n)))
    return topk_recall(yt, yp, k) / (k / n)


def group_rows(yt, yp, g, min_size=10):
    yt = np.asarray(yt, dtype=float)
    yp = np.asarray(yp, dtype=float)
    g = np.asarray(g)
    rows = []
    for gg in np.unique(g):
        m = g == gg
        if m.sum() < min_size:
            continue
        a = yt[m]; b = yp[m]
        if np.std(a) < 1e-12:
            continue
        az = (a - a.mean()) / (a.std() + 1e-12)
        bz = (b - b.mean()) / (b.std() + 1e-12)
        n = len(a)
        r = dict(
            group=str(gg), n=int(n),
            spearman=float(stats.spearmanr(a, b).statistic),
            pearson=float(stats.pearsonr(a, b)[0]),
            kendall=float(stats.kendalltau(a, b).statistic),
            rmse=float(np.sqrt(np.mean((az - bz) ** 2))),
            mae=float(np.mean(np.abs(az - bz))),
        )
        for frac, nm in [(0.05, '5p'), (0.10, '10p'), (0.20, '20p'), (0.30, '30p')]:
            k = max(1, int(round(frac * n)))
            r['ndcg' + nm] = ndcg_frac(a, b, frac)
            r['hr' + nm] = topk_recall(a, b, k)
            r['ef' + nm] = ef_frac(a, b, frac)
        for k in [5, 10, 20]:
            r[f'ndcg{k}k'] = ndcg_at_k(a, b, k)
            r[f'hr{k}k'] = topk_recall(a, b, k)
        rows.append(r)
    return rows


def eval_ext(yt, yp, g, min_size=10):
    rows = group_rows(yt, yp, g, min_size=min_size)
    if not rows:
        out = {c: np.nan for c in METRICS}
        out['n_groups'] = 0; out['n'] = int(len(yt))
        return out
    out = {c: float(np.mean([r[c] for r in rows])) for c in METRICS}
    out['n_groups'] = int(len(rows)); out['n'] = int(sum(r['n'] for r in rows))
    return out


def load_reference(task_name, te, fold_suffix=None):
    fn = f'regimelnp_g__{task_name}__s0.npz' if fold_suffix is None else f'regimelnp_g__{task_name}_{fold_suffix}__s0.npz'
    z = np.load(PRED / 'referenceg' / fn, allow_pickle=True)
    mp = {int(v): i for i, v in enumerate(z['idx'])}
    return np.array([z['pred'][mp[int(t)]] for t in te])


B = np.load(PRED / 'baselines_trainval_preds.npz')
Z6 = np.load(PRED / 'ca_strict_final_preds.npz')
Z5 = np.load(PRED / 'ca_strict_stack_preds.npz')
Zcs6 = np.load(PRED / 'cross_scaffold_final_preds.npz')
Zcs5 = np.load(PRED / 'cross_scaffold_stack_preds.npz')
Za6 = np.load(PRED / 'agile_final_preds.npz')
Za5 = np.load(PRED / 'agile_stack_preds.npz')
Zl6 = np.load(PRED / 'loso_final_preds.npz')
Zl5 = np.load(PRED / 'loso_stack_preds.npz')


def align_pair(idx, pred, te):
    if np.array_equal(idx, te):
        return np.asarray(pred)
    mp = {int(v): i for i, v in enumerate(idx)}
    return np.asarray(pred)[[mp[int(t)] for t in te]]


def unit_tables(proto):
    """Return model -> unit-level DataFrame aligned in the natural paired units."""
    tables = {}
    if proto in ['cross_amine', 'strict_headgroup']:
        task = store.task(proto); te = task['test_idx']; yt = y[te]; gv = store.group_id[te]
        models = {'final': Z6[proto], 'stack': Z5[proto], 'reference': load_reference(proto, te)}
        for mod in ['et', 'rf', 'xgb', 'cat']:
            models['refit_' + mod] = B[f'{proto}|{mod}']
        for mod, p in models.items():
            tables[mod] = pd.DataFrame(group_rows(yt, p, gv))
        n_rows = len(te)
    elif proto == 'cross_scaffold':
        task = store.task(proto); te = task['test_idx']; yt = y[te]; gv = store.group_id[te]
        models = {'final': Zcs6['final'], 'stack': Zcs5['final'], 'reference': load_reference(proto, te),
                  'refit_et': Zcs6['baseline_et'], 'refit_xgb': Zcs6['baseline_xgb']}
        for mod, p in models.items():
            tables[mod] = pd.DataFrame(group_rows(yt, p, gv))
        n_rows = len(te)
    elif proto == 'agile':
        recs = {}
        for si in range(5):
            task = store.task(f'agile_s{si}'); te = task['test_idx']
            yt = y[te]; gv = store.group_id[te]; df = store.samples.iloc[te]
            cells = df['model_type'].to_numpy()
            models = {
                'final': align_pair(Za6[f'split{si}_idx'], Za6[f'split{si}_pred'], te),
                'stack': align_pair(Za5[f'split{si}_idx'], Za5[f'split{si}_pred'], te),
                'reference': load_reference(f'agile_s{si}', te),
            }
            for mod in ['et', 'rf', 'xgb', 'cat']:
                models['refit_' + mod] = B[f'agile_s{si}|{mod}']
            for mod, p in models.items():
                recs.setdefault(mod, [])
                for cell in ['HeLa', 'RAW264.7']:
                    m = cells == cell
                    o = eval_ext(yt[m], p[m], gv[m], min_size=10)
                    recs[mod].append(dict(o, split=f's{si}', cell=cell, n_rows=int(m.sum())))
        tables = {mod: pd.DataFrame(v) for mod, v in recs.items()}
        n_rows = 360
    elif proto == 'loso':
        recs = {}
        for s in STUDIES:
            for fi in range(5):
                task = store.task(f'{s}_fold{fi}'); te = task['test_idx']
                yt = y[te]; gv = store.group_id[te]
                models = {
                    'final': Zl6[s], 'stack': Zl5[s],
                    'reference': load_reference(s, te, fold_suffix=f'fold{fi}'),
                }
                for mod in ['et', 'rf', 'xgb', 'cat']:
                    models['refit_' + mod] = B[f'{s}|{mod}']
                for mod, p in models.items():
                    recs.setdefault(mod, [])
                    o = eval_ext(yt, p, gv, min_size=10)
                    recs[mod].append(dict(o, study=s, fold=fi, n_rows=len(te)))
        tables = {mod: pd.DataFrame(v) for mod, v in recs.items()}
        n_rows = 1080
    else:
        raise ValueError(proto)
    meta = dict(n_rows=n_rows, n_units=len(next(iter(tables.values()))))
    return tables, meta


PROTOS = ['cross_amine', 'strict_headgroup', 'agile', 'loso', 'cross_scaffold']
PROTO_LABEL = {'cross_amine': 'Cross-amine', 'strict_headgroup': 'Strict headgroup',
               'agile': 'AGILE', 'loso': 'LOSO', 'cross_scaffold': 'Cross-scaffold'}

print('Building unit-level extended metrics...')
unit_cache = {}
point = {}
for proto in PROTOS:
    tables, meta = unit_tables(proto)
    unit_cache[proto] = (tables, meta)
    for mod, df in tables.items():
        point[(proto, mod)] = {m: float(df[m].mean()) for m in METRICS}
    print(proto, 'units', meta['n_units'], 'models', list(tables))

# ---- point table with baselines ----
rows = []
for proto in PROTOS:
    tables, meta = unit_cache[proto]
    rmods = [m for m in tables if m.startswith('refit_')]
    for met in METRICS:
        final = point[(proto, 'final')][met]; stack = point[(proto, 'stack')][met]; reference = point[(proto, 'reference')][met]
        vals = [point[(proto, r)][met] for r in rmods]
        ridx = int(np.argmin(vals) if met in LOWER else np.argmax(vals))
        rb = vals[ridx]; rmodel = rmods[ridx]
        better_reference = (final < reference) if met in LOWER else (final > reference)
        better_rb = (final < rb) if met in LOWER else (final > rb)
        rows.append(dict(protocol=proto, metric=met, final=final, stack=stack, reference=reference,
                         refit_best=rb, refit_best_model=rmodel,
                         delta_reference=final - reference, delta=final - stack, delta_refit_best=final - rb,
                         better_reference=better_reference, better_refit_best=better_rb,
                         n_units=meta['n_units'], n_rows=meta['n_rows']))
edf = pd.DataFrame(rows)
edf.to_csv(R / 'extended_metrics.csv', index=False)
edf[edf.metric.isin(SELECTED)].to_csv(R / 'extended_metrics_selected.csv', index=False)

# ---- long by-model table ----
byrows = []
for proto in PROTOS:
    tables, meta = unit_cache[proto]
    for mod in tables:
        for met in METRICS:
            byrows.append(dict(protocol=proto, model=mod, metric=met,
                               value=point[(proto, mod)][met], n_units=meta['n_units']))
pd.DataFrame(byrows).to_csv(R / 'extended_metrics_by_model.csv', index=False)

# ---- summary checks ----
sel = edf[edf.metric.isin(SELECTED)]
summary = {
    'metrics_all': METRICS, 'metrics_selected': SELECTED,
    'protocols': PROTOS,
    'selected_cells': int(len(sel)),
    'selected_better_reference': int(sel.better_reference.sum()),
    'selected_better_refit_best': int(sel.better_refit_best.sum()),
    'all_metric_cells': int(len(edf)),
    'all_better_reference': int(edf.better_reference.sum()),
    'all_better_refit_best': int(edf.better_refit_best.sum()),
    'fixed_item_note': 'fixed-item top-k metrics clamp k to group size when n<k; groups with n>=10 and non-zero target variance only',
}
if len(sel) and not sel.better_refit_best.all():
    summary['selected_refit_losses'] = sel.loc[~sel.better_refit_best,
                                               ['protocol', 'metric', 'final', 'refit_best', 'refit_best_model']].to_dict('records')
if len(sel) and not sel.better_reference.all():
    summary['selected_reference_losses'] = sel.loc[~sel.better_reference,
                                             ['protocol', 'metric', 'final', 'reference']].to_dict('records')
json.dump(summary, open(R / 'extended_metrics_summary.json', 'w'), indent=2, default=float)
print('selected cells', len(sel), 'better reference', summary['selected_better_reference'],
      'better refit_best', summary['selected_better_refit_best'])

# ---- per-study LOSO and per-cell AGILE breakdown (selected metrics) ----
def by_group_table(proto, group_col, group_vals):
    tables, meta = unit_cache[proto]
    rmods = [m for m in tables if m.startswith('refit_')]
    out = []
    for gv in group_vals:
        m6 = tables['final'][group_col] == gv
        if not m6.any():
            continue
        nrows = int(tables['final'].loc[m6, 'n_rows'].iloc[0]) if 'n_rows' in tables['final'] else None
        for met in SELECTED:
            final = float(tables['final'].loc[m6, met].mean())
            stack = float(tables['stack'].loc[m6, met].mean())
            reference = float(tables['reference'].loc[m6, met].mean())
            vals = [float(tables[r].loc[tables[r][group_col] == gv, met].mean()) for r in rmods]
            ridx = int(np.argmin(vals) if met in LOWER else np.argmax(vals))
            out.append(dict(group=gv, metric=met, n_rows=nrows, final=final, stack=stack, reference=reference,
                            refit_best=vals[ridx], refit_best_model=rmods[ridx],
                            delta_reference=final - reference, delta_refit_best=final - vals[ridx]))
    return pd.DataFrame(out)

loso_study = by_group_table('loso', 'study', STUDIES)
loso_study.insert(0, 'study', loso_study.pop('group'))
loso_study.to_csv(R / 'extended_metrics_loso_by_study.csv', index=False)
agile_cell = by_group_table('agile', 'cell', ['HeLa', 'RAW264.7'])
agile_cell.insert(0, 'cell', agile_cell.pop('group'))
agile_cell.to_csv(R / 'extended_metrics_agile_by_cell.csv', index=False)

# ---- extended significance for selected metrics vs reference and refit best ----
def pair_stats(a, b, lower=False, nboot=3000, rng=None):
    a = np.asarray(a, float); b = np.asarray(b, float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a = a[mask]; b = b[mask]; n = len(a)
    if n < 2:
        return dict(ours=float(np.mean(a)) if n else np.nan, base=float(np.mean(b)) if n else np.nan,
                    delta=float(np.mean(a) - np.mean(b)) if n else np.nan,
                    wins=0, p_wilcox=np.nan, p_t=np.nan, p_boot=np.nan, n=n)
    try:
        pw = float(stats.wilcoxon(a - b).pvalue)
    except Exception:
        pw = 1.0
    pt = float(stats.ttest_rel(a, b).pvalue) if n > 1 else np.nan
    d = a - b
    if rng is None:
        rng = np.random.default_rng(0)
    bs = np.array([np.mean(d[rng.integers(0, n, n)]) for _ in range(nboot)])
    pb = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    wins = int((d < 0).sum() if lower else (d > 0).sum())
    return dict(ours=float(a.mean()), base=float(b.mean()), delta=float(a.mean() - b.mean()),
                wins=wins, p_wilcox=pw, p_t=pt, p_boot=pb, n=n)

print('Computing extended significance...')
rng = np.random.default_rng(0)
sigrows = []
for proto in PROTOS:
    tables, meta = unit_cache[proto]
    rmods = [m for m in tables if m.startswith('refit_')]
    for met in SELECTED:
        a = tables['final'][met].to_numpy(float)
        # reference
        b = tables['reference'][met].to_numpy(float)
        st = pair_stats(a, b, lower=met in LOWER, rng=rng)
        sigrows.append(dict(protocol=proto, metric=met, baseline='reference', model='RegimeLNP-G', **st))
        # best matched refit per metric at the mean level
        vals = [float(tables[r][met].mean()) for r in rmods]
        ridx = int(np.argmin(vals) if met in LOWER else np.argmax(vals))
        rb = tables[rmods[ridx]][met].to_numpy(float)
        st = pair_stats(a, rb, lower=met in LOWER, rng=rng)
        sigrows.append(dict(protocol=proto, metric=met, baseline='refit_best', model=rmods[ridx], **st))
sigdf = pd.DataFrame(sigrows)
sigdf.to_csv(R / 'significance_extended.csv', index=False)
for bl in ['reference', 'refit_best']:
    s = sigdf[sigdf.baseline == bl]
    sigdf_sub = s
    summary[f'ext_wilcox_sig_{bl}'] = int((sigdf_sub.p_wilcox < 0.05).sum())
    summary[f'ext_wilcox_total_{bl}'] = int(len(sigdf_sub))
    summary[f'ext_wilcox_sig_rank_metrics_{bl}'] = int(((sigdf_sub.p_wilcox < 0.05) &
        (~sigdf_sub.metric.isin(['rmse', 'mae']))).sum())
    summary[f'ext_wilcox_total_rank_metrics_{bl}'] = int((~sigdf_sub.metric.isin(['rmse', 'mae'])).sum())
print('sig p<0.05 reference', summary['ext_wilcox_sig_reference'], '/', summary['ext_wilcox_total_reference'],
      'refit_best', summary['ext_wilcox_sig_refit_best'], '/', summary['ext_wilcox_total_refit_best'])

# ================= extended ablation =================
print('Computing extended ablation...')
z4 = np.load(PRED / 'ca_strict_base_preds.npz')
zs = np.load(PRED / 'ca_stack_preds.npz')
zr4 = np.load(PRED / 'strict_head_ctx_preds.npz')
Z = np.load(PRED / 'strict_head_ctx_preds.npz')
E2 = np.load(PRED / 'strict_frag_embed_preds.npz')
E1 = np.load(PRED / 'strict_extra_preds.npz')
Z3 = np.load(PRED / 'strict_forest_preds.npz')
ZH = np.load(PRED / 'strict_hpo_preds.npz')


def ext_task(proto, p):
    task = store.task(proto); te = task['test_idx']
    o = eval_ext(y[te], p, store.group_id[te], min_size=10)
    return {k: o[k] for k in METRICS}


def add_ab(rows, proto, label, p):
    rows.append(dict(protocol=proto, ablation=label, **ext_task(proto, p)))


abrows = []
# CA
ca_sw = {'et_unit': 0.04, 'xgb_ranky_inv': 0.20, 'lgb_unit': 0.48, 'xgb_fext': 0.0, 'xgb_frag_emb': 0.10}
ca_base = rankdata(z4['cross_amine']); ca_fext = rankdata(zr4['ca|xgb_fext_raw'])
stack = sum(w * rankdata(zs['test|' + nm]) for nm, w in ca_sw.items() if w > 0)
add_ab(abrows, 'cross_amine', 'Full final (base-weighted stack + fragment-extended expert)', Z6['cross_amine'])
add_ab(abrows, 'cross_amine', 'w/o auxiliary stack & fragment-extended branch (base base only)', ca_base)
add_ab(abrows, 'cross_amine', 'w/o base committee (stack + fragment-extended branch only)', rankdata(stack) + 0.42 * ca_fext)
# strict
st_task = store.task('strict_headgroup'); te_st = st_task['test_idx']; tc = store.tail_count[te_st]; m1 = tc == 1
p = (rankdata(z4['strict_headgroup']) + 0.55 * rankdata(Z['st|xgb_head_ctx_ranky']) +
        0.20 * rankdata(E2['st|xgb_frag_emb|tr']) + 0.05 * rankdata(E2['st|xgb_cent_frag|tr']) +
        0.05 * rankdata(Z['st|xgb_head_ctx_raw']) + 0.05 * rankdata(E1['st|xgb_frag|tr']) +
        0.05 * rankdata(Z3['st|lgb_rich_frag_raw']) + 0.05 * rankdata(ZH['lgb_l63|st']))
gate_comp = {'emb_tr': E2['st|xgb_frag_emb|tr'], 'frag_tr': E1['st|xgb_frag|tr'],
             'lgb_l63': ZH['lgb_l63|st'], 'hpo_d7': ZH['xgb_d7|st'], 'hpo_lr03': ZH['xgb_lr03|st']}
gw = {'emb_tr': 0.21, 'frag_tr': 0.34, 'lgb_l63': 0.19, 'hpo_d7': 0.10, 'hpo_lr03': 0.06}
from scipy.stats import norm
def gate_vector():
    return sum(w * rankdata(gate_comp[k]) for k, w in gw.items())
def gated_from(p):
    gv = gate_vector(); q5 = np.percentile(p[m1], rankdata(gv) / len(gv) * 100.0)
    q5 = (q5 - q5.mean()) / q5.std() * p[m1].std() + p[m1].mean()
    qn = norm.ppf((rankdata(gv) - 0.5) / len(gv)); qn = (qn - qn.mean()) / qn.std() * p[m1].std() + p[m1].mean()
    g = 0.9 * q5 + 0.1 * qn; p0 = p.copy(); p0[m1] = g[m1]; return p0
st_full = Z6['strict_headgroup'].astype(float)
st_nogate = rankdata(p) + 0.06 * rankdata(Z['st|xgb_head_ctx_ranky'])
p_nohead = (rankdata(z4['strict_headgroup']) + 0.20 * rankdata(E2['st|xgb_frag_emb|tr']) +
            0.05 * rankdata(E2['st|xgb_cent_frag|tr']) + 0.05 * rankdata(E1['st|xgb_frag|tr']) +
            0.05 * rankdata(Z3['st|lgb_rich_frag_raw']) + 0.05 * rankdata(ZH['lgb_l63|st']))
add_ab(abrows, 'strict_headgroup', 'Full final (tail-1 calibrated gate + head-context rank emphasis)', st_full)
add_ab(abrows, 'strict_headgroup', 'w/o tail-1 gate (stack committee + head-context emphasis only)', st_nogate)
add_ab(abrows, 'strict_headgroup', 'w/o head-context branch (base + auxiliary committee + tail-1 gate)', rankdata(gated_from(p_nohead)))
add_ab(abrows, 'strict_headgroup', 'w/o auxiliary feature-view committee (base + head-context only)',
       rankdata(z4['strict_headgroup']) + 0.55 * rankdata(Z['st|xgb_head_ctx_ranky']))
add_ab(abrows, 'strict_headgroup', 'base base committee only', rankdata(z4['strict_headgroup']))
# CS
cs3 = np.load(PRED / 'cross_scaffold_mix_preds.npz')
R5 = rankdata(Zcs5['final']); rfm = rankdata(cs3['cs|rf_rich_unit_mix_frag']); xf = rankdata(Zcs5['xgb_frag|tv'])
add_ab(abrows, 'cross_scaffold', 'Full final (stack five-expert blend + RF-mix & XGB-frag emphasis)', Zcs6['final'])
add_ab(abrows, 'cross_scaffold', 'w/o RF unit-mix-frag emphasis', R5 + 0.018 * xf)
add_ab(abrows, 'cross_scaffold', 'w/o XGB-frag emphasis', R5 + 0.081 * rfm)
add_ab(abrows, 'cross_scaffold', 'w/o both final emphases (stack five-expert blend)', R5)
add_ab(abrows, 'cross_scaffold', 'base ET+XGB base only', rankdata(Zcs5['et_unit|tv']) + rankdata(Zcs5['xgb_frag|tv']))
# AGILE
za4 = np.load(PRED / 'agile_base_preds.npz'); zr3 = np.load(PRED / 'agile_mix_preds.npz')
def agile_eval_ext(preds):
    vals = []
    for si in range(5):
        task = store.task(f'agile_s{si}'); te = task['test_idx']; df = store.samples.iloc[te]
        yv = y[te]; gv = store.group_id[te]
        pp = align_pair(preds[f'split{si}_idx'], preds[f'split{si}_pred'], te)
        for cell in ['HeLa', 'RAW264.7']:
            m = df['model_type'].to_numpy() == cell
            vals.append(eval_ext(yv[m], pp[m], gv[m], min_size=10))
    return {k: float(np.mean([v[k] for v in vals])) for k in METRICS}
for label, p in [('Full final (per-cell specialist recalibration)', Za6),
                 ('w/o final specialist recalibration (stack blend)', Za5),
                 ('base four-block base blend', za4)]:
    abrows.append(dict(protocol='agile', ablation=label, **agile_eval_ext(p)))
# LOSO
zf = np.load(PRED / 'loso_final_preds.npz'); zrr = np.load(PRED / 'loso_ridge_preds.npz'); zh = np.load(PRED / 'loso_hr_preds.npz')
def pred_loso(s, k):
    for f in [zf, zrr, zh]:
        if f'{s}|{k}' in f.files:
            return f[f'{s}|{k}']
    raise KeyError((s, k))
los_w_raw = {'et_rich': 0.059, 'et_frag': 0.429, 'ridge_cpp': 0.256, 'clf_frag': 0.245,
             'cent_phys': 0.149, 'ridge_key': 0.12, 'ridge_keycpp': 0.121}
tot = sum(los_w_raw.values()); los_w = {k: v / tot for k, v in los_w_raw.items()}
def los_eval_ext_weight(w):
    vals = []
    for s in STUDIES:
        p = sum(wt * rankdata(pred_loso(s, k)) for k, wt in w.items() if wt > 0)
        for fi in range(5):
            task = store.task(f'{s}_fold{fi}'); te = task['test_idx']
            vals.append(eval_ext(y[te], p, store.group_id[te], min_size=10))
    return {k: float(np.mean([v[k] for v in vals])) for k in METRICS}
def los_eval_ext_full():
    vals = []
    for s in STUDIES:
        p = Zl6[s]
        for fi in range(5):
            task = store.task(f'{s}_fold{fi}'); te = task['test_idx']
            vals.append(eval_ext(y[te], p, store.group_id[te], min_size=10))
    return {k: float(np.mean([v[k] for v in vals])) for k in METRICS}
abrows.append(dict(protocol='loso', ablation='Full final (physics-anchored + classifier/centered-physics)', **los_eval_ext_full()))
los_variants = {
    'w/o physical Ridge branches': {k: v for k, v in los_w.items() if not k.startswith('ridge_')},
    'w/o all physical branches (Ridge + centered physics XGB)': {k: v for k, v in los_w.items() if not (k.startswith('ridge_') or k == 'cent_phys')},
    'w/o fragment ET expert': {k: v for k, v in los_w.items() if k != 'et_frag'},
    'w/o key-descriptor Ridge branches': {k: v for k, v in los_w.items() if k not in ['ridge_key', 'ridge_keycpp']},
    'only physics branches (Ridge + centered physics)': {k: v for k, v in los_w.items() if k.startswith('ridge_') or k == 'cent_phys'},
    'only tree/classifier branches (ET fragment+dense + classifier)': {k: v for k, v in los_w.items() if k in ['et_frag', 'et_rich', 'clf_frag']},
}
for n, w in los_variants.items():
    abrows.append(dict(protocol='loso', ablation=n, **los_eval_ext_weight(w)))
abext = pd.DataFrame(abrows)
abext.to_csv(R / 'ablation_extended.csv', index=False)
# selected dominance check
dom_rows = []
for proto in abext.protocol.unique():
    full = abext[(abext.protocol == proto) & abext.ablation.str.startswith('Full final')].iloc[0]
    for _, rr in abext[abext.protocol == proto].iterrows():
        ok = True
        for met in SELECTED:
            if met in LOWER:
                ok = ok and (full[met] <= rr[met] + 1e-6)
            else:
                ok = ok and (full[met] >= rr[met] - 1e-6)
        dom_rows.append(dict(protocol=proto, ablation=rr['ablation'], dominance_selected=bool(ok)))
domdf = pd.DataFrame(dom_rows)
domdf.to_csv(R / 'ablation_extended_dominance.csv', index=False)
summary['ablation_selected_dominance_rows'] = int(domdf.dominance_selected.sum())
summary['ablation_selected_total_rows'] = int(len(domdf))
print('ablation selected dominance', summary['ablation_selected_dominance_rows'], '/', len(domdf))
if not domdf.dominance_selected.all():
    print('ablation dominance failures:', domdf.loc[~domdf.dominance_selected, ['protocol', 'ablation']].to_dict('records'))

# ================= RQ4 extended =================
print('Computing RQ4 extended...')
def loso_eval_from_map(pred_map):
    vals = []
    for s in STUDIES:
        for fi in range(5):
            task = store.task(f'{s}_fold{fi}'); te = task['test_idx']
            vals.append(eval_ext(y[te], pred_map[s], store.group_id[te], min_size=10))
    return {k: float(np.mean([v[k] for v in vals])) for k in METRICS}

w_noridge = {k: v for k, v in los_w.items() if not k.startswith('ridge_')}
p_noridge = {}; p_noall = {}
for s in STUDIES:
    p_noridge[s] = sum(wt * rankdata(pred_loso(s, k)) for k, wt in w_noridge.items() if wt > 0)
    p_noall[s] = sum(wt * rankdata(pred_loso(s, k)) for k, wt in los_w.items()
                     if not (k.startswith('ridge_') or k == 'cent_phys') and wt > 0)
p_full = {s: Zl6[s] for s in STUDIES}
p_refitet = {s: B[f'{s}|et'] for s in STUDIES}
p_cpp = {s: pred_loso(s, 'ridge_cpp') for s in STUDIES}
rq4_utils = {}
for lab, pm in [('RegimeLNP-final full (physics-anchored ensemble)', p_full),
                ('w/o physical Ridge branches', p_noridge),
                ('w/o all physical branches (Ridge + centered physics)', p_noall),
                ('Refit ET baseline (matched train+val)', p_refitet),
                ('cPP 16-d physical Ridge only', p_cpp)]:
    rq4_utils[lab] = loso_eval_from_map(pm)
rq4u = pd.DataFrame([dict(method=k, **v) for k, v in rq4_utils.items()])
rq4u.to_csv(R / 'rq4_physics_utility_extended.csv', index=False)
rq4t_rows = []
for lab, cond, minn in [('tail1', lambda t: t == 1, 5), ('tail2', lambda t: t == 2, 5), ('tail3+', lambda t: t >= 3, 5)]:
    aa = []; bb = []
    for s in STUDIES:
        te = store.task(f'{s}_fold0')['test_idx']; yv = y[te]; gv = store.group_id[te]
        tc = store.tail_count[te]; m = cond(tc)
        if m.sum() < minn:
            continue
        oa = eval_ext(yv[m], p_full[s][m], gv[m], min_size=minn)
        ob = eval_ext(yv[m], p_noridge[s][m], gv[m], min_size=minn)
        aa.append((int(m.sum()), oa)); bb.append((int(m.sum()), ob))
    ws = np.array([x[0] for x in aa], float); ws /= ws.sum()
    row = dict(stratum=lab, n=int(ws @ np.array([x[0] for x in aa])), n_studies=len(aa))
    for met in METRICS:
        row['full_' + met] = float(np.sum([w * x[1][met] for w, x in zip(ws, aa)]))
        row['no_phys_' + met] = float(np.sum([w * x[1][met] for w, x in zip(ws, bb)]))
        row['delta_' + met] = row['full_' + met] - row['no_phys_' + met]
    rq4t_rows.append(row)
rq4t = pd.DataFrame(rq4t_rows)
rq4t.to_csv(R / 'rq4_physics_tail_gain_extended.csv', index=False)
# transfer long table
trans_rows = []
for model in ['cPP 16-d physical Ridge only', 'RegimeLNP-final full (physics-anchored ensemble)', 'Refit ET baseline (matched train+val)']:
    for met in METRICS:
        trans_rows.append(dict(method=model, metric=met, value=rq4_utils[model][met]))
pd.DataFrame(trans_rows).to_csv(R / 'rq4_physics_transfer_extended.csv', index=False)

# ================= RQ5 extended tail robustness =================
print('Computing RQ5 extended...')
rq5_rows = []
# CA/strict/CS
for proto in ['cross_amine', 'strict_headgroup', 'cross_scaffold']:
    tables, meta = unit_cache[proto]
    # get raw arrays using stored group-level raw data via reconstruct from unit_tables? Load final + reference directly
    if proto in ['cross_amine', 'strict_headgroup']:
        task = store.task(proto); te = task['test_idx']
        ours = Z6[proto]; base = load_reference(proto, te)
    else:
        task = store.task(proto); te = task['test_idx']
        ours = Zcs6['final']; base = load_reference(proto, te)
    yv = y[te]; gv = store.group_id[te]; tc = store.tail_count[te]
    for lab, m in [('tail1', tc == 1), ('tail2', tc == 2), ('tail3+', tc >= 3), ('all', np.ones(len(te), bool))]:
        if m.sum() < 15:
            continue
        a = eval_ext(yv[m], ours[m], gv[m], min_size=10)
        b = eval_ext(yv[m], base[m], gv[m], min_size=10)
        for met in SELECTED:
            rq5_rows.append(dict(protocol=proto, stratum=lab, n=int(m.sum()), n_groups=int(a['n_groups']),
                                 weighting='equal_groups', metric=met, ours=a[met], base=b[met],
                                 delta=a[met] - b[met], positive=(a[met] < b[met]) if met in LOWER else (a[met] > b[met])))
# LOSO row-weighted across studies
for lab, cond, minn in [('tail1', lambda t: t == 1, 5), ('tail2', lambda t: t == 2, 5),
                        ('tail3+', lambda t: t >= 3, 5), ('all', lambda t: np.ones_like(t, bool), 10)]:
    aa = []; bb = []
    for s in STUDIES:
        task = store.task(f'{s}_fold0'); te = task['test_idx']; yv = y[te]; gv = store.group_id[te]
        tc = store.tail_count[te]; m = cond(tc)
        if m.sum() < minn:
            continue
        a = eval_ext(yv[m], Zl6[s][m], gv[m], min_size=minn)
        b = eval_ext(yv[m], B[f'{s}|et'][m], gv[m], min_size=minn)
        aa.append((int(m.sum()), a)); bb.append((int(m.sum()), b))
    if not aa:
        continue
    ws = np.array([x[0] for x in aa], float); ws /= ws.sum()
    for met in SELECTED:
        oa = float(np.sum([w * x[1][met] for w, x in zip(ws, aa)]))
        ob = float(np.sum([w * x[1][met] for w, x in zip(ws, bb)]))
        rq5_rows.append(dict(protocol='loso', stratum=lab, n=int(ws @ np.array([x[0] for x in aa])),
                             n_groups=len(aa), weighting='row_weighted_across_studies', metric=met,
                             ours=oa, base=ob, delta=oa - ob,
                             positive=(oa < ob) if met in LOWER else (oa > ob)))
rq5 = pd.DataFrame(rq5_rows)
rq5.to_csv(R / 'rq5_tail_robustness_extended.csv', index=False)
# aggregate all-positive row flag
agg = rq5.groupby(['protocol', 'stratum', 'n', 'n_groups', 'weighting']).positive.min().reset_index()
summary['rq5_extended_all_selected_positive_rows'] = int(agg.positive.sum())
summary['rq5_extended_rows'] = int(len(agg))
print('RQ5 extended all selected positive rows', summary['rq5_extended_all_selected_positive_rows'], '/', len(agg))
if not agg.positive.all():
    print('RQ5 extended non-positive:', agg.loc[~agg.positive].to_dict('records'))

# ================= RQ6 extended confidence triage =================
print('Computing RQ6 extended confidence...')
cg = pd.read_csv(R / 'rq6_confidence_groups.csv')
cg['group'] = cg['group'].astype(str)
conf_rows = []
for proto in ['cross_amine', 'strict_headgroup', 'cross_scaffold']:
    tables, meta = unit_cache[proto]
    d = tables['final'][['group'] + SELECTED].copy()
    d['group'] = d['group'].astype(str)
    m = cg[cg.protocol == proto].merge(d, on='group', how='inner')
    if len(m) < 5:
        continue
    med = float(m.disagreement.median())
    m['bin'] = np.where(m.disagreement <= med, 'low_disagreement', 'high_disagreement')
    for met in SELECTED:
        corr = float(stats.spearmanr(m.disagreement, m[met]).statistic)
        for lab in ['low_disagreement', 'high_disagreement']:
            dd = m[m.bin == lab]
            conf_rows.append(dict(protocol=proto, metric=met, bin=lab, n_groups=len(dd),
                                  mean_disagreement=float(dd.disagreement.mean()),
                                  mean_metric=float(dd[met].mean()),
                                  disagreement_metric_correlation=corr))
pd.DataFrame(conf_rows).to_csv(R / 'rq6_confidence_triage_extended.csv', index=False)

json.dump(summary, open(R / 'extended_metrics_summary.json', 'w'), indent=2, default=float)
print('\nSUMMARY', json.dumps(summary, indent=2, default=float))
print('\nRQ4 utility selected')
print(rq4u[['method'] + SELECTED].round(4).to_string(index=False))
print('\nRQ4 tail selected')
print(rq4t[['stratum', 'n'] + ['delta_' + m for m in ['ndcg5p', 'ndcg20p', 'ndcg20k', 'hr20p', 'ef20p', 'rmse', 'mae']]].round(4).to_string(index=False))
