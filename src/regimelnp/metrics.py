"""Ranking metrics and comparable-assay-group evaluation."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(stats.spearmanr(y_true, y_pred).statistic)


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(stats.pearsonr(y_true, y_pred)[0])


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def top_k_recall(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    n = len(y_true)
    k = max(1, min(k, n))
    true_top = set(np.argsort(-y_true)[:k].tolist())
    pred_top = set(np.argsort(-y_pred)[:k].tolist())
    return len(true_top & pred_top) / k


def enrichment_factor(y_true: np.ndarray, y_pred: np.ndarray, frac: float = 0.1) -> float:
    n = len(y_true)
    k = max(1, int(round(frac * n)))
    return top_k_recall(y_true, y_pred, k) / (k / n)


def ndcg_at_frac(y_true: np.ndarray, y_pred: np.ndarray, frac: float = 0.1) -> float:
    """NDCG on the top fraction of a comparable assay group (paper/upstream convention)."""
    n = len(y_true)
    if n < 2:
        return float("nan")
    k = max(1, int(round(frac * n)))
    order = np.argsort(-y_pred)[:k]
    gains = y_true[order] - y_true.min()
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains * disc).sum())
    ideal = np.sort(y_true - y_true.min())[::-1][:k]
    idcg = float((ideal * disc).sum())
    return dcg / idcg if idcg > 0 else float("nan")


def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 10) -> float:
    n = len(y_true)
    if n < 2:
        return float("nan")
    k = min(k, n)
    order = np.argsort(-y_pred)[:k]
    gains = y_true[order] - y_true.min()
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains * disc).sum())
    ideal = np.sort(y_true - y_true.min())[::-1][:k]
    idcg = float((ideal * disc).sum())
    return dcg / idcg if idcg > 0 else float("nan")


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    k10 = max(1, int(round(0.10 * n)))
    return {
        "spearman": spearman(y_true, y_pred),
        "pearson": pearson(y_true, y_pred),
        "ndcg10": ndcg_at_frac(y_true, y_pred, 0.10),
        "ndcg10_items": ndcg_at_k(y_true, y_pred, 10),
        "hr10": top_k_recall(y_true, y_pred, k10),
        "ef10": enrichment_factor(y_true, y_pred, 0.10),
        "rmse": rmse(y_true, y_pred),
        "n": int(n),
    }


def evaluate_group(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_id: np.ndarray,
    min_size: int = 10,
) -> Dict[str, float]:
    """Macro average over comparable assay groups with at least ``min_size`` rows.

    RMSE is computed after within-group z-scoring of both target and prediction
    (paper's within-group standardized RMSE).  Ranking metrics are invariant to
    this affine transform.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    group_id = np.asarray(group_id)
    rows = []
    for g in np.unique(group_id):
        m = group_id == g
        if m.sum() < min_size:
            continue
        yt, yp = y_true[m], y_pred[m]
        if np.std(yt) < 1e-12:
            continue
        yt_z = (yt - yt.mean()) / (yt.std() + 1e-12)
        yp_z = (yp - yp.mean()) / (yp.std() + 1e-12)
        k10 = max(1, int(round(0.10 * m.sum())))
        rows.append({
            "group": str(g),
            "n": int(m.sum()),
            "spearman": spearman(yt, yp),
            "pearson": pearson(yt, yp),
            "ndcg10": ndcg_at_frac(yt, yp, 0.10),
            "ndcg10_items": ndcg_at_k(yt, yp, 10),
            "hr10": top_k_recall(yt, yp, k10),
            "ef10": enrichment_factor(yt, yp, 0.10),
            "rmse": rmse(yt_z, yp_z),
        })
    if not rows:
        return {"spearman": float("nan"), "ndcg10": float("nan"), "hr10": float("nan"),
                "pearson": float("nan"), "rmse": float("nan"), "ef10": float("nan"),
                "n_groups": 0, "n": int(len(y_true))}
    out = {
        "spearman": float(np.nanmean([r["spearman"] for r in rows])),
        "pearson": float(np.nanmean([r["pearson"] for r in rows])),
        "ndcg10": float(np.nanmean([r["ndcg10"] for r in rows])),
        "ndcg10_items": float(np.nanmean([r["ndcg10_items"] for r in rows])),
        "hr10": float(np.nanmean([r["hr10"] for r in rows])),
        "ef10": float(np.nanmean([r["ef10"] for r in rows])),
        "rmse": float(np.nanmean([r["rmse"] for r in rows])),
        "n_groups": int(len(rows)),
        "n": int(len(y_true)),
    }
    return out
