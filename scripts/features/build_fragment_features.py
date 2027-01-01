"""Build curated head/linker/tail fragment features from the cached SMILES."""
import os, sys, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
WORK_ROOT = Path(os.environ.get('WORK_ROOT', Path(__file__).resolve().parents[2]))
REPO = Path(os.environ.get('REPO_ROOT', WORK_ROOT))
sys.path.insert(0, str(REPO / 'src'))
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from lnpbench import featurize
from regimelnp.units import whole_il_protonation
FEAT_DIR = WORK_ROOT / 'features'
FEAT_DIR.mkdir(exist_ok=True)


def canon(s):
    if not isinstance(s, str) or s.strip() in {'', 'NA', 'nan', 'None'}:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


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
    print(f'{model_name.split("/")[-1]} {len(smiles)} -> {out.shape} in {time.time()-t0:.1f}s', flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def pca_fit(X, k, seed=0):
    from sklearn.decomposition import PCA
    k = min(k, X.shape[1], X.shape[0]-1)
    p = PCA(n_components=k, random_state=seed, svd_solver='randomized')
    return p.fit_transform(X).astype(np.float32)


def main():
    df = pd.read_parquet(REPO / 'cache_regime' / 'samples.parquet')
    raw = pd.read_csv(REPO / 'data' / 'LNPDB.csv', low_memory=False, usecols=['LNP_ID','IL_head_SMILES','IL_tail1_SMILES','IL_tail2_SMILES','IL_head_name'])
    raw = raw.drop_duplicates('LNP_ID').set_index('LNP_ID')
    raw = raw.loc[df['LNP_ID'].astype(str)]
    n = len(df)
    rdk_names = featurize.descriptor_names()
    curated = ['MolWt','MolLogP','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds',
               'RingCount','NumAromaticRings','NumAliphaticRings','FractionCSP3','HeavyAtomCount',
               'NHOHCount','NOCount','NumHeteroatoms','NumAmideBonds','MolMR','LabuteASA','qed',
               'NumHeterocycles','NumAliphaticHeterocycles','NumAromaticHeterocycles','NumSaturatedRings',
               'fr_ester','fr_amide','fr_ether','fr_quatN','fr_NH0','fr_NH1','fr_NH2','fr_ketone','fr_urea','fr_imine',
               'fr_Ar_N','fr_Ar_NH','fr_pyridine','fr_piperdine','fr_piperzine','fr_morpholine','fr_imidazole','fr_aromatic']
    cidx = [rdk_names.index(c) for c in curated if c in rdk_names]
    cnames = [c for c in curated if c in rdk_names]
    out_blocks = []; out_names = []
    for slot, col in [('head','IL_head_SMILES'), ('tail1','IL_tail1_SMILES')]:
        vals = [canon(s) for s in raw[col].tolist()]
        uniq = sorted(set(v for v in vals if v))
        mp = {s:i for i,s in enumerate(uniq)}
        idx = np.array([mp.get(v, -1) if v is not None else -1 for v in vals], dtype=np.int64)
        print(slot, 'unique', len(uniq), 'present frac', float((idx>=0).mean()), flush=True)
        rd = np.stack([featurize.rdkit_descriptors(s) for s in uniq], 0).astype(np.float32)
        rd = np.clip(np.nan_to_num(rd, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
        cb = embed_smiles(uniq, 'DeepChem/ChemBERTa-77M-MLM')
        mf = embed_smiles(uniq, 'ibm/MoLFormer-XL-both-10pct')
        q = np.zeros((len(uniq), 3), dtype=np.float32)
        for i, s in enumerate(uniq):
            try:
                q[i] = whole_il_protonation(s)
            except Exception:
                pass
        # mapped arrays with zero fill + presence flag
        def mapm(A):
            Z = np.zeros((n, A.shape[1]), dtype=np.float32)
            ok = idx >= 0
            Z[ok] = A[idx[ok]]
            return Z
        out_blocks += [mapm(rd[:, cidx]), mapm(q), mapm(pca_fit(cb, 32)), mapm(pca_fit(mf, 32)),
                       mapm(pca_fit(rd, 48))]
        out_names += [f'{slot}_rd_{c}' for c in cnames] + [f'{slot}_q74', f'{slot}_q55', f'{slot}_dq'] \
                   + [f'{slot}_cb{i}' for i in range(32)] + [f'{slot}_mf{i}' for i in range(32)] \
                   + [f'{slot}_rdpca{i}' for i in range(48)]
        out_blocks.append((idx >= 0).astype(np.float32)[:, None]); out_names.append(f'{slot}_present')
    X = np.concatenate(out_blocks, 1).astype(np.float32)
    np.save(FEAT_DIR / 'frag_ht_feats.npy', X)
    json.dump({'dim': int(X.shape[1]), 'names': out_names}, open(FEAT_DIR / 'frag_ht_meta.json', 'w'))
    print('saved', X.shape, flush=True)


if __name__ == '__main__':
    main()
