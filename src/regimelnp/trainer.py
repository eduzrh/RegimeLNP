"""Training and inference loop for RegimeLNP and its ablations."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from . import metrics
from .data import RegimeStore, build_batch, create_task_norm, _rich_context, _rich_global
from .models.regimelnp import RegimeLNPModule


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 128
    eval_batch: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    patience: int = 15
    grad_clip: float = 5.0
    seed: int = 0
    device: str = "cuda"
    verbose: bool = False
    sampling: str = "random"  # default: shuffled mini-batches (multiple groups per batch)
    group_y_norm: bool = False
    extra: dict = field(default_factory=dict)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(store: RegimeStore, cfg: TrainConfig, model_kwargs: Optional[Dict] = None) -> RegimeLNPModule:
    kw = dict(model_kwargs or {})
    use_rich_context = bool(kw.pop("use_rich_context", False))
    use_rich_global = bool(kw.pop("use_rich_global", False))
    use_rich_global_skip = bool(kw.pop("use_rich_global_skip", False))
    ctx_dim = _rich_context(store).shape[1] if use_rich_context else store.ctx.shape[1]
    rich_dim = _rich_global(store).shape[1] if use_rich_global else 0
    return RegimeLNPModule(
        fp_dim=store.il_fp.shape[1],
        desc_dim=store.il_desc.shape[1],
        ctx_dim=ctx_dim,
        rich_global_dim=rich_dim,
        use_rich_global_skip=use_rich_global_skip,
        use_rich_context=use_rich_context,
        **kw,
    )


def _batch_flags(model: RegimeLNPModule) -> Dict[str, bool]:
    return {
        "include_il_whole": bool(getattr(model, "include_il_whole", False)),
        "need_il_fp": bool(getattr(model, "encoder_type", "unit") == "morgan"),
        "need_il_desc": bool(getattr(model, "encoder_type", "unit") == "morgan"),
        "use_rich_global": bool(getattr(model, "rich_global_dim", 0) > 0),
        "use_rich_context": bool(getattr(model, "use_rich_context", False)),
    }


@torch.no_grad()
def predict(
    model: RegimeLNPModule,
    store: RegimeStore,
    idx: np.ndarray,
    norm: Dict,
    device: torch.device,
    batch_size: int = 1024,
    return_details: bool = False,
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
    model.eval()
    idx = np.asarray(idx)
    preds, zs, pis, us, bases, omegas = [], [], [], [], [], []
    flags = _batch_flags(model)
    for start in range(0, len(idx), batch_size):
        sel = idx[start:start + batch_size]
        batch = build_batch(store, sel, device, norm, **flags)
        out = model(batch, training=False)
        preds.append(out["y_hat"].detach().cpu().numpy())
        if return_details:
            zs.append(out["z"].detach().cpu().numpy())
            pis.append(out["pi"].detach().cpu().numpy())
            us.append(out["u"].detach().cpu().numpy())
            bases.append(out["s_base"].detach().cpu().numpy())
            if out.get("omega") is not None:
                omegas.append(out["omega"].detach().cpu().numpy())
    pred = np.concatenate(preds, axis=0).astype(np.float64)
    if not return_details:
        return pred, None
    details = {
        "z": np.concatenate(zs, axis=0),
        "pi": np.concatenate(pis, axis=0),
        "u": np.concatenate(us, axis=0),
        "s_base": np.concatenate(bases, axis=0),
    }
    if omegas:
        details["omega"] = np.concatenate(omegas, axis=0)
    return pred, details


def _make_epoch_batches(store: RegimeStore, tr: np.ndarray, batch_size: int, rng: np.random.Generator, sampling: str = "group"):
    if sampling == "random":
        order = tr.copy()
        rng.shuffle(order)
        starts = np.arange(0, len(order), batch_size)
        for s in starts:
            yield order[s:s + batch_size]
        return
    gids = store.group_id[tr]
    groups = np.unique(gids)
    rng.shuffle(groups)
    blocks = []
    for g in groups:
        idx = tr[gids == g]
        idx = idx.copy()
        rng.shuffle(idx)
        blocks.append(idx)
    order = np.concatenate(blocks) if blocks else tr
    starts = np.arange(0, len(order), batch_size)
    rng.shuffle(starts)
    for s in starts:
        yield order[s:s + batch_size]


def fit(
    model: RegimeLNPModule,
    store: RegimeStore,
    task: Dict,
    cfg: TrainConfig,
    verbose: bool = False,
) -> Dict:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = model.to(device)
    norm = create_task_norm(store, task, seed=cfg.seed, group_y_norm=cfg.group_y_norm)
    tr = np.asarray(task["train_idx"], dtype=np.int64)
    va = np.asarray(task["val_idx"], dtype=np.int64)
    flags = _batch_flags(model)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_lambda(epoch: int) -> float:
        if epoch < cfg.warmup_epochs:
            return float(epoch + 1) / max(1, cfg.warmup_epochs)
        prog = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(cfg.seed)
    best_val = -float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    history = []
    t0 = time.time()
    n_train_batches = max(1, int(math.ceil(len(tr) / cfg.batch_size)))

    for epoch in range(cfg.epochs):
        model.train()
        losses, logs_acc = [], []
        for sel in _make_epoch_batches(store, tr, cfg.batch_size, rng, cfg.sampling):
            if len(sel) < 2:
                continue
            batch = build_batch(store, sel, device, norm, **flags)
            opt.zero_grad(set_to_none=True)
            out = model(batch, training=True)
            loss, logs = model.compute_loss(batch, out, epoch=epoch, n_epochs=cfg.epochs)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            losses.append(float(loss.detach()))
            logs_acc.append(logs)
        sched.step()
        val_pred, _ = predict(model, store, va, norm, device, cfg.eval_batch)
        val_score = metrics.spearman(store.y[va] if len(va) else np.zeros(0), val_pred)
        if not np.isfinite(val_score):
            val_score = -1.0
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        history.append({"epoch": epoch, "loss": mean_loss, "val_spearman": val_score})
        if verbose:
            print(f"    ep {epoch:3d} loss={mean_loss:.4f} val={val_score:.4f} lr={opt.param_groups[0]['lr']:.2e}", flush=True)
        if val_score > best_val + 1e-5:
            best_val = val_score
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {
        "best_val_spearman": float(best_val),
        "epochs_run": len(history),
        "runtime_s": round(time.time() - t0, 2),
        "history": history,
        "norm": norm,
        "model": model,
    }
