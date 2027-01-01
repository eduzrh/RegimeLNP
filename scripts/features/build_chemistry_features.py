"""Build chemistry features: Mordred descriptors, ChemBERTa/MoLFormer embeddings, unit aggregates, and mixture features."""
import os, sys, json, time, warnings
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
WORK_ROOT = Path(os.environ.get('WORK_ROOT', Path(__file__).resolve().parents[2]))
REPO = Path(os.environ.get('REPO_ROOT', WORK_ROOT))
sys.path.insert(0, str(REPO / 'src'))
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

FEAT_DIR = WORK_ROOT / 'features'
FEAT_DIR.mkdir(exist_ok=True)


def canon(s):
    if not isinstance(s, str) or s.strip() in {'', 'NA', 'nan', 'None'}:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


def _mordred_chunk(smiles):
    from mordred import Calculator, descriptors
    calc = Calculator(descriptors, ignore_3D=True)
    out = np.zeros((len(smiles), len(calc.descriptors)), dtype=np.float32)
    for i, s in enumerate(smiles):
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            res = calc(mol)
            for j, v in enumerate(res):
                try:
                    f = float(v)
                    if np.isfinite(f):
                        out[i, j] = f
                except Exception:
                    pass
        except Exception:
            pass
    return out


def compute_mordred(smiles, n_workers=64):
    from mordred import Calculator, descriptors
    calc = Calculator(descriptors, ignore_3D=True)
    names = [str(d) for d in calc.descriptors]
    n = len(smiles)
    if n == 0:
        return np.zeros((0, len(names)), dtype=np.float32), names
    chunks = np.array_split(np.arange(n), max(1, min(n_workers, n // 16 + 1)))
    tasks = [[smiles[i] for i in ch] for ch in chunks if len(ch)]
    t0 = time.time()
    with Pool(processes=len(tasks)) as pool:
        parts = pool.map(_mordred_chunk, tasks)
    # map back in chunk order
    out = np.zeros((n, len(names)), dtype=np.float32)
    off = 0
    for ch, part in zip(chunks, parts):
        out[ch] = part
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    out = np.clip(out, -1e6, 1e6)
    print(f'mordred {n} mols -> {out.shape} in {time.time()-t0:.1f}s', flush=True)
    return out, names


def embed_smiles(smiles, model_name, batch_size=512, max_len=256):
    import torch
    from transformers import AutoTokenizer, AutoModel
    t0 = time.time()
    trust = model_name.startswith('ibm/MoLFormer')
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust)
    kwargs = {'trust_remote_code': trust}
    if trust:
        kwargs['deterministic_eval'] = True
    model = AutoModel.from_pretrained(model_name, **kwargs).cuda().eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(smiles), batch_size):
            batch = smiles[i:i+batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors='pt')
            enc = {k: v.cuda() for k, v in enc.items()}
            res = model(**enc)
            h = res.last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).float()
            emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            outs.append(emb.cpu().numpy().astype(np.float32))
    out = np.concatenate(outs, 0) if outs else np.zeros((0, model.config.hidden_size), dtype=np.float32)
    print(f'{model_name.split("/")[-1]} {len(smiles)} mols -> {out.shape} in {time.time()-t0:.1f}s', flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def pca_fit(X, k, seed=0):
    from sklearn.decomposition import PCA
    k = min(k, X.shape[1], X.shape[0]-1)
    p = PCA(n_components=k, random_state=seed, svd_solver='randomized')
    Z = p.fit_transform(X)
    return Z.astype(np.float32), p.explained_variance_ratio_.astype(np.float32)


def main():
    cache = REPO / 'cache_regime'
    il_smiles = json.load(open(cache / 'il_smiles.json'))
    unit_smiles = json.load(open(cache / 'unit_smiles.json'))
    # unique helper smiles from cached samples parquet (pandas only, no torch)
    df = pd.read_parquet(cache / 'samples.parquet')
    n = len(df); n_il = len(il_smiles); n_u = len(unit_smiles)
    print(f'n={n} n_il={n_il} n_unit={n_u}', flush=True)
    helper_lists = {}
    all_helpers = []
    for col in ['hl_smiles','chl_smiles','peg_smiles']:
        vals = [canon(s) for s in df[col].tolist()]
        helper_lists[col] = vals
        all_helpers.extend([v for v in vals if v])
    uniq_helpers = sorted(set(all_helpers))
    print('unique helper smiles', len(uniq_helpers), flush=True)
    # ---- rdkit descriptors for units and helpers ----
    from lnpbench import featurize
    t0 = time.time()
    rd_u = np.stack([featurize.rdkit_descriptors(s) for s in unit_smiles], 0).astype(np.float32)
    rd_h = np.stack([featurize.rdkit_descriptors(s) for s in uniq_helpers], 0).astype(np.float32)
    rd_u = np.clip(np.nan_to_num(rd_u, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    rd_h = np.clip(np.nan_to_num(rd_h, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    np.save(FEAT_DIR/'unit_rdkit.npy', rd_u)
    np.save(FEAT_DIR/'helper_rdkit.npy', rd_h)
    print('rdkit unit/helper', time.time()-t0, flush=True)

    # ---- helper protonation & cpp ----
    from regimelnp.units import whole_il_protonation
    from lnpbench.cpp import compute_cpp_features
    helpers_extra = np.zeros((len(uniq_helpers), 8), dtype=np.float32)
    for i, s in enumerate(uniq_helpers):
        try:
            q74, q55, dq = whole_il_protonation(s)
            helpers_extra[i, 0], helpers_extra[i, 1], helpers_extra[i, 2] = q74, q55, dq
        except Exception:
            pass
        try:
            cpp = compute_cpp_features(s, s, None)
            # use first 6 cpp dims
            helpers_extra[i, 3:8] = cpp[:5]
        except Exception:
            pass
    np.save(FEAT_DIR/'helper_extra.npy', helpers_extra)

    # ---- PCA on unit-level descriptors (all unique units, label-free) ----
    pca_blocks = {}
    for name, M, k in [
        ('unit_rdkit', rd_u, 48),
        ('unit_cb', cb_u, 48),
        ('unit_mf', mf_u, 48),
    ]:
        Z, evr = pca_fit(M, k)
        pca_blocks[name] = Z
        print(name, Z.shape, 'evr sum', float(evr.sum()), flush=True)
    for name, Z in pca_blocks.items():
        np.save(FEAT_DIR / f'{name}.npy', Z)
    h_rd_pca, _ = pca_fit(rd_h, 64)
    h_cb_pca, _ = pca_fit(cb_h, 32)
    h_mf_pca, _ = pca_fit(mf_h, 32)
    np.save(FEAT_DIR/'helper_rd_pca.npy', h_rd_pca)
    np.save(FEAT_DIR/'helper_cb_pca.npy', h_cb_pca)
    np.save(FEAT_DIR/'helper_mf_pca.npy', h_mf_pca)

    # ---- unit aggregation on unique ILs then map to rows ----
    # Each IL appears in multiple rows; unit_ids are per row but computed from IL SMILES decomposition.
    # Aggregate per unique IL by taking the first occurrence row for each il_id.
    from regimelnp.data import RegimeStore
    store = RegimeStore(cache_dir=cache)
    df = store.samples
    n = len(df); n_il = len(il_smiles); n_u = len(unit_smiles)

    first_row = {}
    for i, iid in enumerate(store.il_id):
        if iid not in first_row:
            first_row[iid] = i
    rep_rows = np.array([first_row[i] for i in range(n_il)], dtype=np.int64)
    u_ids = store.unit_ids[rep_rows]
    u_types = store.unit_types[rep_rows]
    u_weights = store.unit_weights[rep_rows]
    u_mask = store.unit_mask[rep_rows]
    md_il_by_row = store.il_id  # row -> il id

    from scipy import sparse
    max_nodes = u_ids.shape[1]
    valid = ~u_mask
    eye_u = np.eye(n_u, dtype=np.float32)
    blocks = []
    names = []
    # descriptor matrices to aggregate: unit desc12 + pca blocks
    agg_mats = {
        'u12': store.unit_desc.astype(np.float32),
        'u_rd': pca_blocks['unit_rdkit'],
        'u_cb': pca_blocks['unit_cb'],
        'u_mf': pca_blocks['unit_mf'],
    }
    for aname, M in agg_mats.items():
        d = M.shape[1]
        for t in range(7):
            sel = valid & (u_types == t)
            rows = np.repeat(np.arange(n_il), max_nodes)[sel.ravel()]
            cols = u_ids[sel]
            w = u_weights[sel]
            W = sparse.csr_matrix((w, (rows, cols)), shape=(n_il, n_u))
            denom = np.asarray(W.sum(1)).ravel()
            means = np.zeros((n_il, d), dtype=np.float32)
            nz = denom > 0
            means[nz] = (W[nz] @ M) / denom[nz, None]
            # map to all rows
            blocks.append(means[store.il_id]); names.append(f'{aname}_type{t}_mean')
    # type presence/weight/count
    for t in range(7):
        sel = valid & (u_types == t)
        rows = np.repeat(np.arange(n_il), max_nodes)[sel.ravel()]
        cols = u_ids[sel]; w = u_weights[sel]
        W = sparse.csr_matrix((w, (rows, cols)), shape=(n_il, n_u))
        wsum = np.asarray(W.sum(1)).ravel()[store.il_id]
        cnt = sel.sum(1).astype(np.float32)[store.il_id]
        blocks.append(wsum[:, None]); names.append(f'type{t}_wsum')
        blocks.append(cnt[:, None]); names.append(f'type{t}_count')
    # tail-specific stats for u12 and embeddings
    tail_sel = valid & (u_types == 2)
    # compute per unique IL weighted mean/std/min/max over tail units
    for aname in ['u12','u_cb','u_mf','u_rd']:
        M = agg_mats[aname]; d = M.shape[1]
        # arrays (n_il, max_nodes, d) only for tail units -> memory manageable for d<=48
        # compute moments via loops over nodes
        wsum = np.where(tail_sel, u_weights, 0).sum(1)
        wsum_safe = np.maximum(wsum, 1e-8)
        mean = np.zeros((n_il, d), dtype=np.float64)
        m2 = np.zeros((n_il, d), dtype=np.float64)
        vmax = np.full((n_il, d), -np.inf, dtype=np.float32)
        vmin = np.full((n_il, d), np.inf, dtype=np.float32)
        for j in range(max_nodes):
            sel = tail_sel[:, j]
            if not sel.any():
                continue
            ids = u_ids[sel, j]; w = u_weights[sel, j]
            vals = M[ids].astype(np.float64)
            mean[sel] += w[:, None] * vals
            m2[sel] += w[:, None] * vals**2
            vmax[sel] = np.maximum(vmax[sel], vals.astype(np.float32))
            vmin[sel] = np.minimum(vmin[sel], vals.astype(np.float32))
        mean /= wsum_safe[:, None]
        var = np.maximum(m2 / wsum_safe[:, None] - mean**2, 0.0)
        std = np.sqrt(var)
        # if only one tail, vmax/vmin valid; if none set 0
        has = (wsum > 0)[:, None]
        vmax = np.where(np.isfinite(vmax), vmax, mean.astype(np.float32))
        vmin = np.where(np.isfinite(vmin), vmin, mean.astype(np.float32))
        for arr, suffix in [(std, 'std'), (vmax, 'max'), (vmin, 'min')]:
            blocks.append(arr.astype(np.float32)[store.il_id]); names.append(f'{aname}_tail_{suffix}')
    # tail_count, il_unit_count, fallback etc from cache
    extra_meta = np.stack([
        store.tail_count.astype(np.float32),
        np.log1p(store.tail_count.astype(np.float32)),
        store.il_unit_count.astype(np.float32),
        store.fallback.astype(np.float32),
    ], 1)
    blocks.append(extra_meta); names.append('unit_meta')
    unit_agg = np.concatenate(blocks, 1).astype(np.float32)
    print('unit_agg', unit_agg.shape, flush=True)
    np.save(FEAT_DIR/'unit_agg.npy', unit_agg)

    # ---- helper/mixture features ----
    h_idx = {s: i for i, s in enumerate(uniq_helpers)}
    h_map = {}
    for col in ['hl_smiles','chl_smiles','peg_smiles']:
        idx = np.array([h_idx.get(v, -1) if v is not None else -1 for v in helper_lists[col]], dtype=np.int64)
        h_map[col] = idx
    # load helper arrays
    h_rd = np.load(FEAT_DIR/'helper_rdkit.npy')
    h_cb = np.load(FEAT_DIR/'helper_cb_pca.npy')
    h_mf = np.load(FEAT_DIR/'helper_mf_pca.npy')
    h_ex = np.load(FEAT_DIR/'helper_extra.npy')

    # curated rdkit descriptor indices
    rdk_names = featurize.descriptor_names()
    curated = ['MolWt','MolLogP','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds',
               'RingCount','NumAromaticRings','NumAliphaticRings','FractionCSP3','HeavyAtomCount',
               'NHOHCount','NOCount','NumHeteroatoms','NumAmideBonds','MolMR','LabuteASA','qed',
               'NumHeterocycles','NumAliphaticHeterocycles','NumAromaticHeterocycles','NumSaturatedRings',
               'fr_ester','fr_amide','fr_ether','fr_quatN','fr_NH0','fr_NH1','fr_NH2','fr_ketone','fr_urea','fr_imine']
    cidx = [rdk_names.index(c) for c in curated if c in rdk_names]
    cnames = [c for c in curated if c in rdk_names]
    il_rd = store.il_desc[:, cidx]  # already clipped
    h_rd_c = h_rd[:, cidx]
    w = np.stack([df['w_il'].values, df['w_hl'].values, df['w_chl'].values, df['w_peg'].values], 1).astype(np.float64)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-8)
    # component property matrices per row (n, 4, C)
    comps = np.zeros((n, 4, len(cidx)), dtype=np.float32)
    comps[:, 0] = il_rd
    for k, col in enumerate(['hl_smiles','chl_smiles','peg_smiles'], start=1):
        idx = h_map[col]
        valid = idx >= 0
        comps[valid, k] = h_rd_c[idx[valid]]
    mix_mean = (comps * w[:, :, None]).sum(1)
    mix_std = np.sqrt(np.maximum((comps**2 * w[:, :, None]).sum(1) - mix_mean**2, 0))
    il_minus_mix = comps[:, 0] - mix_mean
    hl_arr = comps[:, 1]
    il_minus_hl = comps[:, 0] - hl_arr
    w_il_col = w[:, 0:1]
    ratio_il_hl = comps[:, 0] / (np.abs(hl_arr) + 1.0)
    mix_blocks = [mix_mean, mix_std, il_minus_mix, il_minus_hl, ratio_il_hl, comps[:, 0] * w_il_col]
    mix_names = []
    for prefix in ['mix_mean','mix_std','il_minus_mix','il_minus_hl','il_over_hl','il_w']:
        mix_names += [f'{prefix}_{c}' for c in cnames]

    # compact helper embeddings: HL, CHL, PEG pca features + extra
    for col in ['hl_smiles','chl_smiles','peg_smiles']:
        idx = h_map[col]
        for arr, an in [(h_rd,'hrd'),(h_cb,'hcb'),(h_mf,'hmf'),(h_ex,'hex')]:
            mapped = np.zeros((n, arr.shape[1]), dtype=np.float32)
            valid = idx >= 0
            mapped[valid] = arr[idx[valid]]
            mix_blocks.append(mapped)
            mix_names += [f'{col}_{an}_{i}' for i in range(arr.shape[1])]

    # ratio / loading / physical summary features
    ratios = np.stack([
        df['w_il'].values, df['w_hl'].values, df['w_chl'].values, df['w_peg'].values,
        df['log_il_na_ratio'].values, df['log_dose'].values,
        np.log1p(df['w_il'].values), np.log1p(df['w_hl'].values), np.log1p(df['w_chl'].values), np.log1p(df['w_peg'].values),
        np.log((df['w_il'].values + 1e-4) / (df['w_hl'].values + 1e-4)),
        np.log((df['w_il'].values + 1e-4) / (df['w_chl'].values + 1e-4)),
        np.log((df['w_hl'].values + 1e-4) / (df['w_chl'].values + 1e-4)),
        df['w_il'].values * df['w_hl'].values, df['w_il'].values * df['w_chl'].values,
        df['w_il'].values / np.maximum(df['w_il'].values + df['w_hl'].values, 1e-6),
        df['has_ester'].values, df['has_carbonate'].values, df['has_disulfide'].values,
    ], 1).astype(np.float32)
    mix_blocks.append(ratios)
    mix_names += ['ratio_'+str(i) for i in range(ratios.shape[1])]

    # CPP / charge features: mixture & helper
    il_cpp = store.il_cpp  # (n_u_il,16) row-level by il_id? store.il_cpp is per unique IL
    il_cpp_row = il_cpp[store.il_id]
    # helper cpp from h_ex: dims
    h_cpp = np.zeros((n, 5), dtype=np.float32)
    idx = h_map['hl_smiles']
    valid = idx >= 0
    h_cpp[valid] = h_ex[idx[valid], 3:8]
    cpp_blocks = [
        il_cpp_row,
        h_cpp,
        il_cpp_row[:, [0,1,2,3]] - h_cpp[:, [0,1,2,3]],
        w[:, 0:1] * il_cpp_row[:, [0,1,2,3]] + w[:, 1:2] * h_cpp[:, [0,1,2,3]],
        il_cpp_row[:, [4,5]] ,  # delta cpp
    ]
    cpp_names = []
    for i in range(16): cpp_names.append(f'il_cpp_{i}')
    for i in range(5): cpp_names.append(f'hl_cpp_{i}')
    for i in range(4): cpp_names.append(f'il_minus_hl_cpp_{i}')
    for i in range(4): cpp_names.append(f'mix_cpp_{i}')
    for i in range(2): cpp_names.append(f'il_dcpp_{i}')
    mix_blocks += cpp_blocks
    mix_names += cpp_names

    mix_feat = np.concatenate(mix_blocks, 1).astype(np.float32)
    mix_feat = np.nan_to_num(mix_feat, nan=0.0, posinf=0.0, neginf=0.0)
    mix_feat = np.clip(mix_feat, -1e6, 1e6)
    print('mix_feat', mix_feat.shape, flush=True)
    np.save(FEAT_DIR/'mix_feat.npy', mix_feat)
    json.dump({'mix_names': mix_names, 'curated_rdkit': cnames}, open(FEAT_DIR/'mix_meta.json','w'))
    json.dump({'unit_agg_dim': int(unit_agg.shape[1]), 'mix_dim': int(mix_feat.shape[1]),
               'n_il': n_il, 'n_unit': n_u, 'n_helper': len(uniq_helpers)}, open(FEAT_DIR/'feature_manifest.json','w'), indent=2)
    print('done', flush=True)


if __name__ == '__main__':
    main()
