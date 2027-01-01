"""Build the RegimeLNP derived cache and evaluation tasks from public LNPDB.

This script can run in two modes
  * ``--download``  : fetch the raw LNPDB tables/splits from GitHub, then build.
  * (default)       : use local ``data/LNPDB`` files if present; otherwise fall
                      back to an already-built ``cache_regime/``.

The released cache is sufficient for every experiment; raw LNPDB data are not
redistributed with our results.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from . import paths
from .units import DESC_NAMES, TYPE_CHOL, TYPE_HEAD, TYPE_HL, TYPE_IL, TYPE_LINKER, TYPE_PEG, TYPE_TAIL, decompose_il, unit_descriptors, whole_il_protonation

RDLogger.DisableLog("rdApp.*")

DELIVERY_READOUTS = [
    "luminescence_normalized",
    "luminescence_discretized_normalized",
    "protein_adundance_normalized",
    "editing_efficiency_normalized",
    "LRP6_knockdown_normalized",
    "luminescence_relative_to_Spikevax",
]

CTX_CATEGORICAL = [
    ("model", "Model"),
    ("model_type", "Model_type"),
    ("model_target", "Model_target"),
    ("route", "Route_of_administration"),
    ("cargo_type", "Cargo_type"),
    ("mixing", "Mixing_method"),
]
CTX_NUMERIC = [
    "w_il", "w_hl", "w_chl", "w_peg", "log_il_na_ratio", "log_dose",
    "has_ester", "has_carbonate", "has_disulfide",
]


# ---------------------------------------------------------------------------
# Download helpers (raw LNPDB is not redistributed; code fetches from GitHub)
# ---------------------------------------------------------------------------


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dest}", flush=True)
    urllib.request.urlretrieve(url, dest)


def download_raw(data_dir: Path | None = None) -> None:
    data_dir = Path(data_dir or paths.DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    base = paths.LNPDB_GITHUB_RAW
    files = [
        "LNPDB_for_LiON/LNPDB.csv",
        "LNPDB_for_LiON/all_data_all.csv",
        "LNPDB_for_LiON/single_split/train_metadata.csv",
        "LNPDB_for_LiON/single_split/val_metadata.csv",
        "LNPDB_for_LiON/single_split/test_metadata.csv",
        "misc/il_atom_dict_LM_2019.csv",
    ]
    for study in paths.EXTERNAL_STUDIES:
        for fold in range(5):
            for part in ("train_metadata.csv", "test_metadata.csv"):
                files.append(
                    f"LNPDB_for_LiON/heldout/heldout_{study}/cv_splits/cv_{fold}/{part}"
                )
    for rel in files:
        dest = data_dir / rel.replace("LNPDB_for_LiON/", "").replace("misc/", "misc/")
        _download(f"{base}/{rel}", dest)
    # MD reference tables are tiny and come from the same public repository.
    for name in [
        "CPP_V_results_neutral.csv", "CPP_V_results_protonated.csv",
        "CPP_Rg_results_neutral.csv", "CPP_Rg_results_protonated.csv",
    ]:
        _download(
            f"https://raw.githubusercontent.com/evancollins1/LNPDB/main/results/{name}",
            data_dir / "results" / name,
        )


# ---------------------------------------------------------------------------
# Raw table -> filtered evaluation table
# ---------------------------------------------------------------------------


def load_filtered_samples(raw_csv: Path, all_csv: Path) -> pd.DataFrame:
    raw = pd.read_csv(raw_csv, low_memory=False)
    # LNPDB main curated formulations are the 19,528 rows with Formulation_ID;
    # keep functional nucleic-acid delivery readouts only (paper's definition).
    raw = raw[raw["Formulation_ID"].notna()].copy()
    raw = raw[raw["Experiment_method"].isin(DELIVERY_READOUTS) & raw["Experiment_value"].notna()].copy()
    ok = raw["IL_SMILES"].map(lambda s: isinstance(s, str) and Chem.MolFromSmiles(s) is not None)
    raw = raw[ok]
    raw = raw.copy()
    raw["y"] = pd.to_numeric(raw["Experiment_value"], errors="coerce")
    raw = raw[raw["y"].notna()].reset_index(drop=True)
    assert len(raw) == 18439, f"expected 18,439 delivery rows, got {len(raw)}"
    return raw


def _make_clean_table(raw: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({
        "LNP_ID": raw["LNP_ID"].astype(str),
        "study": raw["Experiment_ID"].astype(str),
        "y": raw["y"].astype(np.float32),
        "il_smiles": raw["IL_SMILES"].astype(str),
        "il_prot_smiles": raw["IL_protonated_SMILES"].astype("object").where(raw["IL_protonated_SMILES"].notna(), None),
        "hl_smiles": raw["HL_SMILES"].astype("object").where(raw["HL_SMILES"].notna(), None),
        "chl_smiles": raw["CHL_SMILES"].astype("object").where(raw["CHL_SMILES"].notna(), None),
        "peg_smiles": raw["PEG_SMILES"].astype("object").where(raw["PEG_SMILES"].notna(), None),
        "IL_head_name": raw["IL_head_name"].astype("object").where(raw["IL_head_name"].notna(), None),
        "IL_head_SMILES": raw["IL_head_SMILES"].astype("object").where(raw["IL_head_SMILES"].notna(), None),
        "w_il_raw": pd.to_numeric(raw["IL_molratio"], errors="coerce").fillna(0.0).clip(lower=0.0),
        "w_hl_raw": pd.to_numeric(raw["HL_molratio"], errors="coerce").fillna(0.0).clip(lower=0.0),
        "w_chl_raw": pd.to_numeric(raw["CHL_molratio"], errors="coerce").fillna(0.0).clip(lower=0.0),
        "w_peg_raw": pd.to_numeric(raw["PEG_molratio"], errors="coerce").fillna(0.0).clip(lower=0.0),
        "il_na_ratio": pd.to_numeric(raw["IL_to_nucleicacid_massratio"], errors="coerce"),
        "dose": pd.to_numeric(raw["Dose_ug_nucleicacid"], errors="coerce"),
        "has_ester": raw["has_ester"].astype(str).str.upper().isin({"TRUE", "1", "1.0"}).astype(np.float32),
        "has_carbonate": raw["has_carbonate"].astype(str).str.upper().isin({"TRUE", "1", "1.0"}).astype(np.float32),
        "has_disulfide": raw["has_disulfide"].astype(str).str.upper().isin({"TRUE", "1", "1.0"}).astype(np.float32),
    })
    for name, col in CTX_CATEGORICAL:
        df[name] = raw[col].astype("object").where(raw[col].notna(), "NA").astype(str)
    df["readout"] = raw["Experiment_method"].astype(str)
    # Weight normalization over the four canonical lipid classes.
    w = df[["w_il_raw", "w_hl_raw", "w_chl_raw", "w_peg_raw"]].to_numpy(dtype=np.float64)
    total = w.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0
    w = w / total
    df[["w_il", "w_hl", "w_chl", "w_peg"]] = w.astype(np.float32)
    df["log_il_na_ratio"] = np.log1p(np.clip(df["il_na_ratio"].fillna(0.0).to_numpy(), 0, None)).astype(np.float32)
    df["log_dose"] = np.log1p(np.clip(df["dose"].fillna(0.0).to_numpy(), 0, None)).astype(np.float32)
    # Comparable assay group: same study, biological model, cargo, assay readout.
    df["group_key"] = (
        df["study"] + "|" + df["model_type"] + "|" + df["model_target"] + "|"
        + df["cargo_type"] + "|" + df["readout"]
    )
    # Paper/LaTeX preprocessing: within-group z-score standardization across
    # comparable assay groups.  Keep the raw values for diagnostics.
    df["y_raw"] = df["y"].astype(np.float32)
    grp = df.groupby("group_key")["y"]
    mu = grp.transform("mean")
    sd = grp.transform("std").replace(0.0, np.nan)
    df["y"] = ((df["y"] - mu) / sd).fillna(0.0).astype(np.float32)
    studies = sorted(df["study"].unique().tolist())
    df["study_id"] = df["study"].map({s: i for i, s in enumerate(studies)}).astype(np.int64)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Unit cache
# ---------------------------------------------------------------------------


def _decompose_worker(smiles: str) -> Tuple[str, Dict]:
    return smiles, decompose_il(smiles)


def _canon(smiles: str | None) -> str | None:
    if not isinstance(smiles, str) or smiles.strip() in {"", "NA", "nan"}:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def build_unit_cache(df: pd.DataFrame, workers: int = 4) -> Dict:
    il_smiles = sorted(df["il_smiles"].unique().tolist())
    print(f"[units] decomposing {len(il_smiles)} unique ionisable lipids with {workers} workers", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = dict(ex.map(_decompose_worker, il_smiles, chunksize=32))
    else:
        results = {s: decompose_il(s) for s in il_smiles}

    unit_to_id: Dict[str, int] = {}
    unit_smiles: List[str] = []
    unit_type_for_smiles: Dict[str, int] = {}

    def add_unit(smi: str, typ: int) -> int:
        smi = _canon(smi)
        if smi is None:
            return -1
        if smi not in unit_to_id:
            unit_to_id[smi] = len(unit_smiles)
            unit_smiles.append(smi)
        unit_type_for_smiles.setdefault(smi, typ)
        return unit_to_id[smi]

    for s in il_smiles:
        for typ, frag in results[s]["units"]:
            add_unit(frag, typ)
    for col, typ in [("hl_smiles", TYPE_HL), ("chl_smiles", TYPE_CHOL), ("peg_smiles", TYPE_PEG)]:
        for smi in df[col].dropna().unique().tolist():
            add_unit(smi, typ)

    print(f"[units] {len(unit_smiles)} unique capped functional units", flush=True)
    unit_desc = np.zeros((len(unit_smiles), len(DESC_NAMES)), dtype=np.float32)
    for i, smi in enumerate(unit_smiles):
        unit_desc[i] = unit_descriptors(smi)
    return {
        "il_smiles": il_smiles,
        "decomp": results,
        "unit_smiles": unit_smiles,
        "unit_to_id": unit_to_id,
        "unit_desc": unit_desc,
    }


def _assemble_units(df: pd.DataFrame, unit_cache: Dict) -> Dict:
    il_smiles = unit_cache["il_smiles"]
    il_to_id = {s: i for i, s in enumerate(il_smiles)}
    decomp = unit_cache["decomp"]
    unit_to_id = unit_cache["unit_to_id"]

    def uid(smi):
        smi = _canon(smi)
        return unit_to_id.get(smi, -1) if smi is not None else -1

    all_rows: List[List[Tuple[int, int, float]]] = []
    tail_counts = np.zeros(len(df), dtype=np.int16)
    fallbacks = np.zeros(len(df), dtype=np.int8)
    il_counts = np.zeros(len(df), dtype=np.int16)

    for row_i, r in enumerate(df.itertuples(index=False)):
        units: List[Tuple[int, int, float]] = []
        d = decomp[r.il_smiles]
        tail_counts[row_i] = int(d["tail_count"])
        fallbacks[row_i] = int(d["fallback"])
        il_units = []
        for typ, frag in d["units"]:
            u = uid(frag)
            if u >= 0:
                il_units.append((u, int(typ)))
        il_counts[row_i] = len(il_units)
        if il_units:
            w = float(r.w_il) / len(il_units)
            for u, typ in il_units:
                units.append((u, typ, w))
        for smi, typ, w in [
            (r.hl_smiles, TYPE_HL, float(r.w_hl)),
            (r.chl_smiles, TYPE_CHOL, float(r.w_chl)),
            (r.peg_smiles, TYPE_PEG, float(r.w_peg)),
        ]:
            u = uid(smi) if isinstance(smi, str) else -1
            if u >= 0 and w > 0:
                units.append((u, typ, w))
        if not units:
            u = uid(r.il_smiles)
            units.append((u, TYPE_IL, 1.0))
            tail_counts[row_i] = 1
            il_counts[row_i] = 1
            fallbacks[row_i] = 1
        all_rows.append(units)

    max_nodes = max(len(x) for x in all_rows)
    unit_ids = np.full((len(df), max_nodes), -1, dtype=np.int32)
    unit_types = np.zeros((len(df), max_nodes), dtype=np.int8)
    unit_weights = np.zeros((len(df), max_nodes), dtype=np.float32)
    unit_mask = np.ones((len(df), max_nodes), dtype=bool)  # True = pad
    for i, units in enumerate(all_rows):
        unit_ids[i, :len(units)] = [x[0] for x in units]
        unit_types[i, :len(units)] = [x[1] for x in units]
        unit_weights[i, :len(units)] = [x[2] for x in units]
        unit_mask[i, :len(units)] = False
    return {
        "unit_ids": unit_ids,
        "unit_types": unit_types,
        "unit_weights": unit_weights,
        "unit_mask": unit_mask,
        "tail_count": tail_counts,
        "fallback": fallbacks,
        "il_unit_count": il_counts,
        "max_nodes": max_nodes,
    }


# ---------------------------------------------------------------------------
# Molecule-level cache (reuses LNPBench fingerprints/descriptors/cCPP)
# ---------------------------------------------------------------------------


def build_il_cache(il_smiles: Sequence[str], raw_df: pd.DataFrame) -> Dict:
    from lnpbench import featurize
    from lnpbench.cpp import compute_cpp_features

    old_vocab = json.load(open(paths.BASE_CACHE_DIR / "il_vocab.json"))
    old_index = {s: i for i, s in enumerate(old_vocab)}
    old_fp = np.load(paths.BASE_CACHE_DIR / "il_fp.npy", mmap_mode="r")
    old_desc = np.load(paths.BASE_CACHE_DIR / "il_desc.npy", mmap_mode="r")
    old_cpp = np.load(paths.BASE_CACHE_DIR / "il_cpp.npy", mmap_mode="r")

    prot_repr = raw_df.drop_duplicates("il_smiles").set_index("il_smiles")["il_prot_smiles"].to_dict()
    head_repr = raw_df.drop_duplicates("il_smiles").set_index("il_smiles")["IL_head_SMILES"].to_dict()

    fp = np.zeros((len(il_smiles), featurize.MORGAN_BITS), dtype=np.uint8)
    desc = np.zeros((len(il_smiles), len(featurize.descriptor_names())), dtype=np.float32)
    cpp = np.zeros((len(il_smiles), 16), dtype=np.float32)
    delta_q = np.zeros(len(il_smiles), dtype=np.float32)
    il_unit_desc = np.zeros((len(il_smiles), len(DESC_NAMES)), dtype=np.float32)
    missing = 0
    for i, smi in enumerate(il_smiles):
        j = old_index.get(smi)
        if j is not None:
            fp[i] = old_fp[j]
            desc[i] = old_desc[j]
            cpp[i] = old_cpp[j]
        else:
            missing += 1
            fp[i] = featurize.morgan_fp(smi)
            desc[i] = featurize.rdkit_descriptors(smi)
            prot = prot_repr.get(smi)
            head = head_repr.get(smi)
            cpp[i] = compute_cpp_features(smi, prot if isinstance(prot, str) else None, head if isinstance(head, str) else None)
        _, _, dq = whole_il_protonation(smi)
        delta_q[i] = dq
        il_unit_desc[i] = unit_descriptors(smi)
    desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"[il] {len(il_smiles)} unique ILs ({missing} not in LNPBench cache)", flush=True)
    return {
        "il_fp": fp,
        "il_desc": desc,
        "il_cpp": cpp,
        "il_delta_q": delta_q,
        "il_unit_desc": il_unit_desc,
        "il_graphs": [],
        "desc_names": featurize.descriptor_names(),
    }


def build_helper_cpp(raw_df: pd.DataFrame) -> Dict[str, float]:
    from lnpbench.cpp import compute_cpp_features

    out: Dict[str, float] = {}
    for smi in raw_df["hl_smiles"].dropna().unique().tolist():
        c = _canon(smi)
        if c is None:
            continue
        if c not in out:
            v = float(compute_cpp_features(c, c, None)[0])
            out[c] = v if np.isfinite(v) else 0.0
    return out


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


def build_context(df: pd.DataFrame) -> Tuple[np.ndarray, Dict]:
    cat_parts = []
    vocab: Dict[str, List[str]] = {}
    for name, _ in CTX_CATEGORICAL:
        cats = sorted(df[name].astype(str).unique().tolist())
        vocab[name] = cats
        m = {c: i for i, c in enumerate(cats)}
        onehot = np.zeros((len(df), len(cats)), dtype=np.float32)
        onehot[np.arange(len(df)), df[name].map(m).to_numpy()] = 1.0
        cat_parts.append(onehot)
    numeric = df[CTX_NUMERIC].to_numpy(dtype=np.float32)
    mu = numeric.mean(axis=0)
    sd = numeric.std(axis=0) + 1e-6
    numeric = (numeric - mu) / sd
    ctx = np.concatenate(cat_parts + [numeric], axis=1).astype(np.float32)
    meta = {
        "categorical": vocab,
        "numeric_names": CTX_NUMERIC,
        "numeric_mean": mu.tolist(),
        "numeric_std": sd.tolist(),
        "dim": int(ctx.shape[1]),
    }
    return ctx, meta


# ---------------------------------------------------------------------------
# Splits and tasks
# ---------------------------------------------------------------------------


def _read_metadata_ids(data_dir: Path, rel: str) -> set[str]:
    p = data_dir / rel
    if not p.exists():
        return set()
    d = pd.read_csv(p)
    return set(d["LNP_ID"].astype(str)) if "LNP_ID" in d.columns else set()


def _create_group_split(unique_df: pd.DataFrame, counts: Dict[str, int], key_col: str) -> Dict[str, int]:
    """Greedy 70/15/15 split of whole molecule groups.

    The largest group always goes to train; remaining groups are assigned to
    the split with the largest remaining row deficit.  This gives an exact
    70/15/15 row split while keeping every group intact.
    """
    totals = unique_df.groupby(key_col)["n_rows"].sum().sort_values(ascending=False)
    total_rows = int(totals.sum())
    targets = np.array([0.70, 0.15, 0.15]) * total_rows
    loads = np.zeros(3, dtype=np.float64)
    assign: Dict[str, int] = {}
    for i, (key, n) in enumerate(totals.items()):
        k = 0 if i == 0 else int(np.argmax(targets - loads))
        assign[key] = k
        loads[k] += float(n)
    return assign


def _scaffold(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return None


def _head_keys(df: pd.DataFrame) -> pd.Series:
    """Consistent amine identity for each unique IL.

    Priority: canonical curated head SMILES; if missing, the head name mapped
    to its most common curated head SMILES; otherwise the head name itself.
    """
    tmp = df[["il_smiles", "IL_head_name", "IL_head_SMILES"]].drop_duplicates("il_smiles").copy()
    smi_by_name: Dict[str, str] = {}
    tmp_smi = tmp.dropna(subset=["IL_head_name", "IL_head_SMILES"])
    for name, g in tmp_smi.groupby("IL_head_name"):
        vals = [(_canon(s), n) for s, n in g["IL_head_SMILES"].value_counts().items()]
        vals = [(s, n) for s, n in vals if s is not None]
        if vals:
            smi_by_name[str(name)] = max(vals, key=lambda x: x[1])[0]
    keys = {}
    for r in tmp.itertuples(index=False):
        s = _canon(r.IL_head_SMILES)
        if s is None and isinstance(r.IL_head_name, str):
            s = smi_by_name.get(r.IL_head_name)
        if s is not None:
            keys[r.il_smiles] = "smi:" + s
        elif isinstance(r.IL_head_name, str):
            keys[r.il_smiles] = "name:" + r.IL_head_name
        else:
            keys[r.il_smiles] = "missing:" + r.il_smiles
    return df["il_smiles"].map(keys)


def _max_tanimoto_to_train(test_smiles: Sequence[str], train_smiles: Sequence[str]) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    train_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in train_smiles]
    out = np.zeros(len(test_smiles), dtype=np.float32)
    for i, s in enumerate(test_smiles):
        f = gen.GetFingerprint(Chem.MolFromSmiles(s))
        out[i] = max(DataStructs.BulkTanimotoSimilarity(f, train_fps)) if train_fps else 0.0
    return out


def build_tasks(df: pd.DataFrame, data_dir: Path, cache_dir: Path, sim_tau: float = 0.8) -> List[Dict]:
    """Build LNPDB (cross-amine/scaffold, strict, LOSO) and AGILE tasks.

    LOSO follows the paper setting: hold out the whole study, use five 80/20
    train/validation folds on the remaining studies, and evaluate on the four
    canonical held-out libraries (LM_2019 HeLa 1080, SL_2020 IGROV1 91,
    BL_2023 A549 720, ZC_2023 Mouse_B6 in-vivo 31).
    """
    from sklearn.model_selection import KFold

    n = len(df)
    tasks: List[Dict] = []
    study_arr = df["study"].to_numpy()
    model_arr = df["model_type"].to_numpy()

    # --- molecule-level scaffold / amine groups ---------------------------
    unique = df.drop_duplicates("il_smiles")[["il_smiles", "IL_head_name", "IL_head_SMILES"]].copy()
    unique["n_rows"] = unique["il_smiles"].map(df["il_smiles"].value_counts()).astype(int)
    unique["scaffold"] = unique["il_smiles"].map(_scaffold)
    unique["scaffold"] = unique["scaffold"].fillna("scaf_missing:" + unique["il_smiles"])
    hk = _head_keys(df)
    hk_map = dict(zip(df["il_smiles"].tolist(), hk.tolist()))
    unique["amine_key"] = unique["il_smiles"].map(hk_map)

    for name, key_col in [("cross_scaffold", "scaffold"), ("cross_amine", "amine_key")]:
        assign = _create_group_split(unique, unique["n_rows"].to_dict(), key_col)
        il_split = unique.set_index("il_smiles")[key_col].map(assign)
        row_split = df["il_smiles"].map(il_split).to_numpy()
        tasks.append({
            "name": name, "protocol": name,
            "train_idx": np.where(row_split == 0)[0],
            "val_idx": np.where(row_split == 1)[0],
            "test_idx": np.where(row_split == 2)[0],
            "meta": {"n_train": int((row_split == 0).sum()),
                     "n_val": int((row_split == 1).sum()),
                     "n_test": int((row_split == 2).sum()), "split_key": key_col},
        })

    # --- strict headgroup / low-similarity holdout -------------------------
    amine_task = next(t for t in tasks if t["name"] == "cross_amine")
    train_smiles = df.iloc[amine_task["train_idx"]]["il_smiles"].unique().tolist()
    test_idx = amine_task["test_idx"]
    test_smiles = df.iloc[test_idx]["il_smiles"].unique().tolist()
    sims = _max_tanimoto_to_train(test_smiles, train_smiles)
    sim_map = dict(zip(test_smiles, sims.tolist()))
    row_sim = df.iloc[test_idx]["il_smiles"].map(sim_map).to_numpy()
    n04 = int((row_sim < 0.4).sum())
    eff_tau = float(sim_tau)
    if n04 == 0:
        eff_tau = max(float(sim_tau), 0.8)
    strict_idx = test_idx[row_sim < eff_tau]
    q = np.quantile(sims, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).astype(float).tolist()
    tasks.append({
        "name": "strict_headgroup", "protocol": "strict_headgroup",
        "train_idx": amine_task["train_idx"], "val_idx": amine_task["val_idx"],
        "test_idx": np.sort(strict_idx),
        "meta": {
            "n_train": len(amine_task["train_idx"]),
            "requested_tau": 0.4, "tau_sim": eff_tau,
            "n_test_rows_tau04": n04,
            "n_test_rows": int(len(strict_idx)),
            "n_test_il": int(len(np.unique(df.iloc[strict_idx]["il_smiles"]))) if len(strict_idx) else 0,
            "n_test_groups": int(df.iloc[strict_idx]["group_key"].nunique()) if len(strict_idx) else 0,
            "min_sim": float(sims.min()) if len(sims) else float("nan"),
            "max_sim_quantiles": q,
        },
    })

    # --- LOSO: whole study held out; five 80/20 rows folds -----------------
    for study in paths.EXTERNAL_STUDIES:
        sub = paths.CANONICAL_SUBGROUPS[study]
        test_mask = (study_arr == study) & (model_arr == sub["model_type"])
        test_idx = np.where(test_mask)[0]
        train_pool = np.where(study_arr != study)[0]
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        for fold, (tr_pos, va_pos) in enumerate(kf.split(train_pool)):
            tr = np.sort(train_pool[tr_pos])
            va = np.sort(train_pool[va_pos])
            tasks.append({
                "name": f"{study}_fold{fold}", "protocol": "loso",
                "train_idx": tr, "val_idx": va, "test_idx": test_idx,
                "meta": {"study": study, "fold": fold,
                         "n_train": int(len(tr)), "n_val": int(len(va)),
                         "n_test": int(len(test_idx)),
                         "canonical_subgroup": sub["model_type"]},
            })
        print(f"[loso] {study}: test canonical {sub['model_type']} n={len(test_idx)}", flush=True)

    # --- AGILE dual-cell-line benchmark -----------------------------------
    agile_mask = (df["study"].to_numpy() == paths.AGILE_STUDY)
    agile_idx = np.where(agile_mask)[0]
    agile = df.iloc[agile_idx]
    heads = sorted(agile["IL_head_name"].astype(str).unique().tolist())
    assert len(heads) == 20, f"expected 20 AGILE headgroups, got {len(heads)}"
    # 5 deterministic 14/3/3 headgroup splits; s0 is the canonical split.
    for seed in range(5):
        rng = np.random.RandomState(seed)
        perm = rng.permutation(20)
        tr_heads = set(np.array(heads)[perm[:14]].tolist())
        va_heads = set(np.array(heads)[perm[14:17]].tolist())
        te_heads = set(np.array(heads)[perm[17:]].tolist())
        head_arr = agile["IL_head_name"].astype(str).to_numpy()
        tr = agile_idx[np.isin(head_arr, list(tr_heads))]
        va = agile_idx[np.isin(head_arr, list(va_heads))]
        te = agile_idx[np.isin(head_arr, list(te_heads))]
        tasks.append({
            "name": f"agile_s{seed}", "protocol": "agile",
            "train_idx": tr, "val_idx": va, "test_idx": te,
            "meta": {"seed": seed, "n_train": int(len(tr)),
                     "n_val": int(len(va)), "n_test": int(len(te)),
                     "train_heads": sorted(tr_heads),
                     "val_heads": sorted(va_heads),
                     "test_heads": sorted(te_heads)},
        })
    print(f"[agile] {len(agile_idx)} rows, {agile['IL_SMILES'].nunique() if 'IL_SMILES' in agile else agile['il_smiles'].nunique()} unique ILs, 20 headgroups", flush=True)

    with open(cache_dir / "tasks.pkl", "wb") as fh:
        pickle.dump(tasks, fh)
    return tasks

# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------


def build_all(workers: int = 4, sim_tau: float = 0.8) -> None:
    cache_dir = paths.CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = paths.RAW_LNPDB_CSV
    all_csv = paths.RAW_ALL_DATA_CSV
    if not raw_csv.exists():
        raise FileNotFoundError(
            f"Raw LNPDB not found at {raw_csv}. Run `python -m regimelnp.prepare_data --download` first."
        )
    raw = load_filtered_samples(raw_csv, all_csv)
    df = _make_clean_table(raw)
    print(f"[data] {len(df)} formulations, {df['study'].nunique()} studies, {df['il_smiles'].nunique()} unique ILs", flush=True)

    unit_cache = build_unit_cache(df, workers=workers)
    units = _assemble_units(df, unit_cache)
    il_cache = build_il_cache(unit_cache["il_smiles"], df)
    helper_cpp = build_helper_cpp(df)
    ctx, ctx_meta = build_context(df)

    # global packing/loading branch and masked physical targets
    il_smiles = unit_cache["il_smiles"]
    il_to_id = {s: i for i, s in enumerate(il_smiles)}
    il_id = np.array([il_to_id[s] for s in df["il_smiles"]], dtype=np.int64)
    id_to_idx = {v: i for i, v in enumerate(df["LNP_ID"].tolist())}
    cpp = il_cache["il_cpp"][il_id]
    cpp_il = cpp[:, 0]
    dcpp_il = cpp[:, 4]
    hcpp = np.zeros(len(df), dtype=np.float32)
    for i, s in enumerate(df["hl_smiles"].tolist()):
        c = _canon(s) if isinstance(s, str) else None
        if c is not None:
            hcpp[i] = float(helper_cpp.get(c, 0.0))
    log_tail = np.log1p(units["tail_count"].astype(np.float32))
    r_load = df["log_il_na_ratio"].to_numpy(dtype=np.float32)
    global_raw = np.stack([cpp_il, dcpp_il, hcpp, log_tail, r_load], axis=1).astype(np.float32)
    phys_target_raw = np.stack(
        [cpp_il, dcpp_il, il_cache["il_delta_q"][il_id]], axis=1
    ).astype(np.float32)

    group_keys = sorted(df["group_key"].unique().tolist())
    group_id = df["group_key"].map({k: i for i, k in enumerate(group_keys)}).to_numpy(np.int64)
    studies = sorted(df["study"].unique().tolist())

    # save core arrays
    np.savez_compressed(
        cache_dir / "arrays.npz",
        y=df["y"].to_numpy(np.float32),
        il_id=il_id,
        study_id=df["study_id"].to_numpy(np.int64),
        group_id=group_id,
        ctx=ctx,
        global_raw=global_raw,
        phys_target_raw=phys_target_raw,
        **units,
    )
    df.to_parquet(cache_dir / "samples.parquet", index=False)
    np.save(cache_dir / "unit_desc.npy", unit_cache["unit_desc"])
    with open(cache_dir / "unit_smiles.json", "w") as fh:
        json.dump(unit_cache["unit_smiles"], fh)
    with open(cache_dir / "unit_desc_names.json", "w") as fh:
        json.dump(DESC_NAMES, fh)
    with open(cache_dir / "il_smiles.json", "w") as fh:
        json.dump(il_smiles, fh)
    np.save(cache_dir / "il_fp.npy", il_cache["il_fp"])
    np.save(cache_dir / "il_desc.npy", il_cache["il_desc"])
    np.save(cache_dir / "il_cpp.npy", il_cache["il_cpp"])
    np.save(cache_dir / "il_delta_q.npy", il_cache["il_delta_q"])
    np.save(cache_dir / "il_unit_desc.npy", il_cache["il_unit_desc"])
    with open(cache_dir / "il_desc_names.json", "w") as fh:
        json.dump(il_cache["desc_names"], fh)
    with open(cache_dir / "ctx_meta.json", "w") as fh:
        json.dump(ctx_meta, fh)
    with open(cache_dir / "groups.json", "w") as fh:
        json.dump(group_keys, fh)
    with open(cache_dir / "studies.json", "w") as fh:
        json.dump(studies, fh)

    # MD table
    md_csv = paths.MD_STABILITY_CSV
    md_ref = {
        "cppv_neutral_reference": 1.5421388969374041,
        "cppv_protonated_reference": 1.3789960987540757,
        "cpprg_neutral_reference": 1.913,
        "cpprg_protonated_reference": 1.653,
        "reported_pearson_cppv": 0.530,
        "reported_pearson_cpprg": 0.546,
        "source": "Collins et al. 2026 / LNPDB repository",
    }
    if md_csv.exists():
        md = pd.read_csv(md_csv)
        rows, stables, vals = [], [], []
        for r in md.itertuples(index=False):
            if r.LNP_ID in id_to_idx:
                i = id_to_idx[r.LNP_ID]
                rows.append(i)
                stables.append(float(r.stable))
                vals.append(float(df.iloc[i]["y"]))
        np.savez_compressed(
            cache_dir / "md_labels.npz",
            rows=np.asarray(rows, dtype=np.int64),
            stable=np.asarray(stables, dtype=np.float32),
            y=np.asarray(vals, dtype=np.float32),
        )
        print(f"[md] {len(rows)} MD formulations ({int(np.sum(np.asarray(stables) > 0))} stable)", flush=True)
    with open(cache_dir / "md_reference.json", "w") as fh:
        json.dump(md_ref, fh)

    tasks = build_tasks(df, paths.DATA_DIR, cache_dir, sim_tau=sim_tau)
    print(f"[tasks] {len(tasks)} tasks", flush=True)
    for t in tasks:
        if t["protocol"] != "loso":
            print(f"   {t['name']:18s} train={len(t['train_idx'])} val={len(t['val_idx'])} test={len(t['test_idx'])} {t['meta']}", flush=True)
    # dataset manifest
    manifest = {
        "n_formulations": int(len(df)),
        "n_studies": int(df["study"].nunique()),
        "n_unique_il": int(df["il_smiles"].nunique()),
        "n_groups": int(len(group_keys)),
        "unit_type_names": ["head", "linker", "tail", "hl", "chol", "peg", "il"],
        "max_nodes": int(units["max_nodes"]),
        "tail_count_distribution": pd.Series(units["tail_count"]).value_counts().sort_index().to_dict(),
        "fallback_fraction": float(units["fallback"].mean()),
        "sim_tau": float(sim_tau),
        "y_standardization": "within 57 comparable assay groups (study|model_type|model_target|cargo_type|readout)",
        "n_canonical_groups": int(df["group_key"].nunique()),
        "n_groups_n10": int((df["group_key"].value_counts() >= 10).sum()),
        "agile_rows": int((df["study"] == "YX_2024").sum()),
    }
    with open(cache_dir / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 4)))
    ap.add_argument("--sim-tau", type=float, default=0.8)
    args = ap.parse_args()
    if args.download:
        download_raw()
    build_all(workers=args.workers, sim_tau=args.sim_tau)


if __name__ == "__main__":
    main()
