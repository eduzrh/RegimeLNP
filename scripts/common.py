"""Shared paths and helpers for the RegimeLNP scripts.

All paths are resolved relative to the repository root, so the scripts can be
run from any working directory after cloning the repository:

    python scripts/train_regimelnp.py --task cross_amine --epochs 60
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("REGIMELNP_ROOT", Path(__file__).resolve().parents[1])).resolve()
WORK_ROOT = Path(os.environ.get("WORK_ROOT", ROOT)).resolve()
REPO = Path(os.environ.get("REPO_ROOT", ROOT)).resolve()
DATA_DIR = Path(os.environ.get("REGIMELNP_DATA_DIR", ROOT / "data")).resolve()
CACHE_DIR = Path(os.environ.get("REGIMELNP_CACHE_DIR", ROOT / "cache_regime")).resolve()
PRED_DIR = Path(os.environ.get("PRED_DIR", ROOT / "predictions")).resolve()
REFERENCE_DIR = PRED_DIR / "reference"
PRED = PRED_DIR

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from regimelnp import metrics  # noqa: E402
from regimelnp.data import RegimeStore  # noqa: E402

STORE = None


def get_store() -> RegimeStore:
    """Return a singleton RegimeStore built on the repository cache."""
    global STORE
    if STORE is None:
        STORE = RegimeStore(cache_dir=CACHE_DIR)
    return STORE


def build_blocks(store: RegimeStore | None = None) -> dict:
    """Assemble the feature blocks used by the tree/ridge expert bank.

    Requires the full derived cache blocks (physchem_block*.npy), which are not
    included in this repository.
    """
    store = store or get_store()
    c = store.cache
    block_file = c / "physchem_block.npy"
    if not block_file.exists():
        raise FileNotFoundError(
            f"Missing {block_file}. The expert-bank scripts require the full "
            "derived feature cache blocks, which are not included in this "
            "repository; see README section 'Reproducing the paper pipeline'."
        )
    base = np.load(block_file).astype(np.float32)
    legacy = np.load(c / "physchem_block_legacy.npy").astype(np.float32)
    selfb = np.load(c / "physchem_block_selfbuilt.npy").astype(np.float32)
    oh = np.load(c / "rich_ctx_onehot.npy").astype(np.float32)
    num_cols = [
        "w_il", "w_hl", "w_chl", "w_peg", "log_il_na_ratio", "log_dose",
        "has_ester", "has_carbonate", "has_disulfide",
    ]
    num = store.samples[num_cols].values.astype(np.float32)
    rich_ctx = np.concatenate([oh, num], axis=1)
    rich = np.concatenate([base, oh, num], axis=1)
    maccs = np.load(c / "il_maccs.npy").astype(np.float32)[store.il_id]
    il_fp = store.il_fp.astype(np.float32)[store.il_id]
    return dict(
        base=base, legacy=legacy, selfb=selfb, oh=oh, num=num,
        rich_ctx=rich_ctx, rich=rich, maccs=maccs, il_fp=il_fp,
    )


def eval_task(store: RegimeStore, task: dict, pred: np.ndarray):
    """Evaluate a prediction vector on one task with the paper's protocol.

    Returns (per_subgroup_rows, macro_average_dict).  For AGILE dual-cell tasks
    the two cell lines are evaluated as separate units and macro-averaged, which
    matches the paper's 10 split-cell units.
    """
    te = task["test_idx"]
    y = store.y[te]
    g = store.group_id[te]
    if task["protocol"] == "agile":
        tdf = store.samples.iloc[te]
        out = []
        for cell in ["HeLa", "RAW264.7"]:
            m = tdf["model_type"].to_numpy() == cell
            gm = metrics.evaluate_group(y[m], pred[m], g[m], min_size=10)
            pm = metrics.evaluate(y[m], pred[m])
            out.append({"subgroup": cell, **gm, "pooled_spearman": pm["spearman"]})
        avg = {
            k: float(np.nanmean([r.get(k, np.nan) for r in out]))
            for k in ["spearman", "ndcg10", "hr10", "ef10", "rmse"]
        }
        return out, avg
    gm = metrics.evaluate_group(y, pred, g, min_size=10)
    pm = metrics.evaluate(y, pred)
    return [{"subgroup": "all", **gm, "pooled_spearman": pm["spearman"]}], gm
