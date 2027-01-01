"""Data store, task normalization and batch construction for RegimeLNP."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

from . import paths
from .units import TYPE_CHOL, TYPE_HEAD, TYPE_HL, TYPE_IL, TYPE_LINKER, TYPE_PEG, TYPE_TAIL


class RegimeStore:
    def __init__(self, cache_dir: Path | None = None):
        self.cache = Path(cache_dir or paths.CACHE_DIR)
        self.samples = pd.read_parquet(self.cache / "samples.parquet").reset_index(drop=True)
        z = np.load(self.cache / "arrays.npz", allow_pickle=True)
        self.y = z["y"].astype(np.float32)
        self.il_id = z["il_id"].astype(np.int64)
        self.study_id = z["study_id"].astype(np.int64)
        self.fine_group_id = z["group_id"].astype(np.int64)
        self.ctx = z["ctx"].astype(np.float32)
        self.global_raw = z["global_raw"].astype(np.float32)
        self.phys_target_raw = z["phys_target_raw"].astype(np.float32)
        self.unit_ids = z["unit_ids"].astype(np.int64)
        self.unit_types = z["unit_types"].astype(np.int64)
        self.unit_weights = z["unit_weights"].astype(np.float32)
        self.unit_mask = z["unit_mask"].astype(bool)
        self.tail_count = z["tail_count"].astype(np.int64)
        self.fallback = z["fallback"].astype(np.int64)
        self.il_unit_count = z["il_unit_count"].astype(np.int64)

        self.unit_desc = np.load(self.cache / "unit_desc.npy").astype(np.float32)
        self.unit_desc_names: List[str] = json.load(open(self.cache / "unit_desc_names.json"))
        self.unit_smiles: List[str] = json.load(open(self.cache / "unit_smiles.json"))
        self.il_smiles: List[str] = json.load(open(self.cache / "il_smiles.json"))
        self.il_fp = np.load(self.cache / "il_fp.npy")
        self.il_desc = np.clip(np.load(self.cache / "il_desc.npy"), -1e6, 1e6).astype(np.float32)
        self.il_cpp = np.load(self.cache / "il_cpp.npy").astype(np.float32)
        self.il_delta_q = np.load(self.cache / "il_delta_q.npy").astype(np.float32)
        self.il_unit_desc = np.load(self.cache / "il_unit_desc.npy").astype(np.float32)
        graph_path = self.cache / "il_graphs.pkl"
        if graph_path.exists():
            with open(graph_path, "rb") as fh:
                self.il_graphs = pickle.load(fh)
        else:
            self.il_graphs = []
        self.ctx_meta = json.load(open(self.cache / "ctx_meta.json"))
        self.fine_group_keys: List[str] = json.load(open(self.cache / "groups.json"))
        self.studies: List[str] = json.load(open(self.cache / "studies.json"))
        # Comparable assay groups follow the paper: study x model_type x
        # model_target x cargo_type x readout (57 groups).
        self.group_id = self.fine_group_id.copy()
        self.group_keys: List[str] = json.load(open(self.cache / "groups.json"))
        with open(self.cache / "tasks.pkl", "rb") as fh:
            self.tasks = pickle.load(fh)
        self.md_labels = np.load(self.cache / "md_labels.npz")
        self.md_reference = json.load(open(self.cache / "md_reference.json"))
        self.manifest = json.load(open(self.cache / "manifest.json"))
        self.n_groups = len(self.group_keys)
        self.n_studies = len(self.studies)
        self.n_units = len(self.unit_smiles)

    def __len__(self):
        return len(self.samples)

    def task(self, name: str) -> Dict:
        for t in self.tasks:
            if t["name"] == name:
                return t
        raise KeyError(name)

    def tasks_for(self, protocol: str) -> List[Dict]:
        return [t for t in self.tasks if t["protocol"] == protocol]

    def il_feature_dim(self) -> int:
        return int(self.il_desc.shape[1])

    # ------------------------------------------------------------------
    def collate_graphs(self, il_ids: Sequence[int], device: torch.device) -> Dict:
        xs, eis, eas, batches = [], [], [], []
        offset = 0
        for b, gid in enumerate(il_ids):
            g = self.il_graphs[int(gid)]
            x = g["x"]
            xs.append(x)
            ei = g["edge_index"]
            if ei.shape[1]:
                eis.append(ei + offset)
                eas.append(g["edge_attr"])
            offset += x.shape[0]
            batches.append(np.full(x.shape[0], b, dtype=np.int64))
        x = torch.from_numpy(np.concatenate(xs, axis=0)).to(device)
        batch = torch.from_numpy(np.concatenate(batches, axis=0)).to(device)
        if eis:
            edge_index = torch.from_numpy(np.concatenate(eis, axis=1)).to(device)
            edge_attr = torch.from_numpy(np.concatenate(eas, axis=0)).to(device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_attr = torch.zeros((0, 30), dtype=torch.float32, device=device)
        return {
            "x": x, "edge_index": edge_index, "edge_attr": edge_attr,
            "batch": batch, "n_graphs": len(il_ids),
        }


# ---------------------------------------------------------------------------
# Task statistics (fit strictly on training rows)
# ---------------------------------------------------------------------------


def _bias_components(p: np.ndarray, w: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """4D pairwise bias for one or more formulations: [..., N, N, 4]."""
    logp = p[..., 0]
    q55 = p[..., 2]
    hbd = p[..., 4]
    hba = p[..., 5]
    ww = np.sqrt(np.clip(w[..., :, None] * w[..., None, :], 0.0, None))
    b = np.stack([
        -np.abs(logp[..., :, None] - logp[..., None, :]),
        -(q55[..., :, None] * q55[..., None, :]),
        hbd[..., :, None] * hba[..., None, :] + hba[..., :, None] * hbd[..., None, :],
        ww,
    ], axis=-1)
    return b.astype(np.float32)



def _rich_context(store: RegimeStore) -> np.ndarray:
    oh = np.load(store.cache / "rich_ctx_onehot.npy").astype(np.float32)
    num = store.samples[["w_il", "w_hl", "w_chl", "w_peg", "log_il_na_ratio",
                         "log_dose", "has_ester", "has_carbonate", "has_disulfide"]].to_numpy(np.float32)
    return np.concatenate([oh, num], axis=1)


def _rich_global(store: RegimeStore) -> np.ndarray:
    """Global physicochemical block used by the `regimelnp_rich` preset.

    If the optional block is not present in the cache (e.g. in a lightweight
    checkout), a zero placeholder is returned; the default `regimelnp` preset
    does not consume this branch.
    """
    path = store.cache / "physchem_block.npy"
    if path.exists():
        return np.load(path).astype(np.float32)
    return np.zeros((len(store), 1), dtype=np.float32)

def create_task_norm(store: RegimeStore, task: Dict, seed: int = 0, group_y_norm: bool = True) -> Dict:
    tr = np.asarray(task["train_idx"])
    rg = _rich_global(store)
    rg_mu = rg[tr].mean(0).astype(np.float32)
    rg_sd = (rg[tr].std(0) + 1e-6).astype(np.float32)
    # --- unit descriptor standardization over unique training units --------
    uids, mask = store.unit_ids[tr], ~store.unit_mask[tr]
    present = np.unique(uids[mask])
    present = present[present >= 0]
    ud = store.unit_desc[present]
    unit_mu = ud.mean(0).astype(np.float32)
    unit_sd = (ud.std(0) + 1e-6).astype(np.float32)

    # --- global branch / physical targets ----------------------------------
    g = store.global_raw[tr]
    g_mu, g_sd = g.mean(0).astype(np.float32), (g.std(0) + 1e-6).astype(np.float32)
    ph = store.phys_target_raw[tr]
    p_mu, p_sd = ph.mean(0).astype(np.float32), (ph.std(0) + 1e-6).astype(np.float32)

    # --- intact-lipid 12D descriptors (for w/ IL_whole ablation) -----------
    il_tr = np.unique(store.il_id[tr])
    iu = store.il_unit_desc[il_tr]
    iu_mu, iu_sd = iu.mean(0).astype(np.float32), (iu.std(0) + 1e-6).astype(np.float32)

    # --- RDKit intact-lipid descriptors (for Morgan/MLP ablation) ----------
    idesc = store.il_desc[il_tr]
    d_lo = np.percentile(idesc, 0.5, axis=0).astype(np.float32)
    d_hi = np.percentile(idesc, 99.5, axis=0).astype(np.float32)
    idesc = np.clip(idesc, d_lo, d_hi)
    d_mu, d_sd = idesc.mean(0).astype(np.float32), (idesc.std(0) + 1e-6).astype(np.float32)

    # --- pairwise 4D bias standardization on sampled training rows ---------
    rng = np.random.default_rng(seed)
    sample_rows = tr[rng.choice(len(tr), size=min(len(tr), 4096), replace=False)]
    bs = []
    for i in sample_rows:
        m = ~store.unit_mask[i]
        if m.sum() < 2:
            continue
        p = (store.unit_desc[store.unit_ids[i, m]] - unit_mu) / unit_sd
        b = _bias_components(p, store.unit_weights[i, m], None)
        bs.append(b.reshape(-1, 4))
    if bs:
        ball = np.concatenate(bs, axis=0)
        bias_mu = ball.mean(0).astype(np.float32)
        bias_sd = (ball.std(0) + 1e-6).astype(np.float32)
    else:
        bias_mu = np.zeros(4, dtype=np.float32)
        bias_sd = np.ones(4, dtype=np.float32)

    # --- target standardization --------------------------------------------
    # The default follows the manuscript and z-scores within each comparable
    # assay group (using training rows only).  ``group_y_norm=False`` keeps the
    # released per-study standardization, which is a useful robustness check
    # when group membership is imperfectly observed through context.
    gids = store.group_id[tr]
    y = store.y
    y_norm = y.copy()
    global_mu = float(y[tr].mean())
    global_sd = float(y[tr].std() + 1e-6)
    if group_y_norm:
        for gid in np.unique(gids):
            sel = tr[gids == gid]
            if len(sel) >= 2:
                mu = float(y[sel].mean())
                sd = float(y[sel].std())
                if sd < 1e-6:
                    sd = global_sd
            else:
                mu, sd = global_mu, global_sd
            rows = np.where(store.group_id == gid)[0]
            y_norm[rows] = (y[rows] - mu) / (sd + 1e-6)

    return {
        "unit_mu": unit_mu, "unit_sd": unit_sd,
        "global_mu": g_mu, "global_sd": g_sd,
        "phys_mu": p_mu, "phys_sd": p_sd,
        "il_unit_mu": iu_mu, "il_unit_sd": iu_sd,
        "il_desc_lo": d_lo, "il_desc_hi": d_hi,
        "il_desc_mu": d_mu, "il_desc_sd": d_sd,
        "bias_mu": bias_mu, "bias_sd": bias_sd,
        "y_norm": y_norm.astype(np.float32),
        "rich_mu": rg_mu, "rich_sd": rg_sd,
    }


def build_batch(
    store: RegimeStore,
    idx: np.ndarray,
    device: torch.device,
    norm: Dict | None = None,
    include_il_whole: bool = False,
    need_il_fp: bool = False,
    need_il_desc: bool = False,
    use_rich_global: bool = False,
    use_rich_context: bool = False,
) -> Dict[str, torch.Tensor]:
    idx = np.asarray(idx, dtype=np.int64)
    B = len(idx)
    out: Dict[str, torch.Tensor] = {}
    out["row"] = torch.from_numpy(idx).to(device)
    out["y"] = torch.from_numpy(store.y[idx] if norm is None else norm["y_norm"][idx]).to(device)
    if use_rich_context:
        out["ctx"] = torch.from_numpy(_rich_context(store)[idx]).to(device)
    else:
        out["ctx"] = torch.from_numpy(store.ctx[idx]).to(device)
    if use_rich_global:
        xr = (_rich_global(store)[idx] - norm["rich_mu"]) / norm["rich_sd"]
        xr = np.clip(xr, -10.0, 10.0)
        out["rich_global"] = torch.from_numpy(xr.astype(np.float32)).to(device)
    out["study_id"] = torch.from_numpy(store.study_id[idx]).to(device)
    out["group_id"] = torch.from_numpy(store.group_id[idx]).to(device)
    out["il_id"] = torch.from_numpy(store.il_id[idx]).to(device)

    uids = store.unit_ids[idx]
    utype = store.unit_types[idx]
    uweight = store.unit_weights[idx]
    umask = store.unit_mask[idx]
    safe_ids = np.clip(uids, 0, store.unit_desc.shape[0] - 1)
    p = store.unit_desc[safe_ids]
    if norm is not None:
        p = (p - norm["unit_mu"]) / norm["unit_sd"]
    p = np.clip(p, -8.0, 8.0)
    p = np.where(umask[..., None], 0.0, p).astype(np.float32)
    il_desc_norm = (store.il_unit_desc[store.il_id[idx]] - norm["il_unit_mu"]) / norm["il_unit_sd"]
    out["unit_p"] = torch.from_numpy(p).to(device)
    out["unit_types"] = torch.from_numpy(utype).to(device)
    out["unit_weights"] = torch.from_numpy(uweight).to(device)
    out["unit_mask"] = torch.from_numpy(umask).to(device)
    out["il_unit_p"] = torch.from_numpy(il_desc_norm.astype(np.float32)).to(device)
    out["bias_mu"] = torch.from_numpy(norm["bias_mu"]).to(device)
    out["bias_sd"] = torch.from_numpy(norm["bias_sd"]).to(device)

    gr = (store.global_raw[idx] - norm["global_mu"]) / norm["global_sd"]
    gr = np.clip(gr, -8.0, 8.0)
    pr = (store.phys_target_raw[idx] - norm["phys_mu"]) / norm["phys_sd"]
    out["global"] = torch.from_numpy(gr.astype(np.float32)).to(device)
    out["phys"] = torch.from_numpy(pr.astype(np.float32)).to(device)

    if include_il_whole:
        w_il = (uweight * (utype != TYPE_HL) * (utype != TYPE_CHOL) * (utype != TYPE_PEG)).sum(axis=1)
        out["il_unit_w"] = torch.from_numpy(w_il.astype(np.float32)).to(device)
    if need_il_fp:
        out["il_fp"] = torch.from_numpy(store.il_fp[store.il_id[idx]].astype(np.float32)).to(device)
    if need_il_desc:
        d = store.il_desc[store.il_id[idx]]
        d = np.clip(d, norm["il_desc_lo"], norm["il_desc_hi"])
        d = (d - norm["il_desc_mu"]) / norm["il_desc_sd"]
        out["il_desc"] = torch.from_numpy(d.astype(np.float32)).to(device)
    return out
