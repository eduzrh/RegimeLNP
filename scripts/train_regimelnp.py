#!/usr/bin/env python3
"""Train and evaluate a RegimeLNP neural scorer on one frozen protocol task.

The five extrapolation protocols and all tasks are defined in
``cache_regime/tasks.pkl`` (28 tasks: cross_amine, strict_headgroup,
cross_scaffold, 20 LOSO study x fold tasks, 5 AGILE headgroup splits).

Examples
--------
    # Cross-amine protocol with the default RegimeLNP preset on CPU
    python scripts/train_regimelnp.py --task cross_amine --preset regimelnp --device cpu

    # A paper ablation preset (see src/regimelnp/presets.py for the full list)
    python scripts/train_regimelnp.py --task strict_headgroup --preset abl_no_gate --epochs 20

    # One AGILE split (both cell lines are scored separately and macro-averaged)
    python scripts/train_regimelnp.py --task agile_s0 --preset regimelnp
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, eval_task, get_store  # noqa: E402

from regimelnp import presets  # noqa: E402
from regimelnp.trainer import TrainConfig, fit, make_model, predict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="cross_amine", help="task name in cache_regime/tasks.pkl")
    ap.add_argument("--preset", default="regimelnp", choices=sorted(presets.PRESETS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampling", default="random", choices=["random", "group"])
    ap.add_argument("--device", default="cuda", help="torch device (use cpu if no GPU)")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--out", default=str(ROOT / "runs"), help="output directory")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    import torch

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU", flush=True)
        device = "cpu"

    store = get_store()
    try:
        task = store.task(args.task)
    except KeyError:
        available = ", ".join(t["name"] for t in store.tasks)
        raise SystemExit(f"Unknown task '{args.task}'. Available tasks: {available}")

    cfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        device=device, verbose=args.verbose, patience=args.patience, sampling=args.sampling,
    )
    model = make_model(store, cfg, presets.PRESETS[args.preset])

    t0 = time.time()
    result = fit(model, store, task, cfg, verbose=args.verbose)
    te = np.asarray(task["test_idx"], dtype=np.int64)
    pred, _ = predict(result["model"], store, te, result["norm"], torch.device(device))

    rows, avg = eval_task(store, task, pred)
    metrics_out = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in avg.items()}

    out_dir = Path(args.out) / f"{args.task}_{args.preset}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "test_predictions.npz",
        idx=te, y=store.y[te], group_id=store.group_id[te], pred=pred.astype(np.float32),
    )
    summary = {
        "task": args.task,
        "protocol": task.get("protocol", ""),
        "preset": args.preset,
        "seed": args.seed,
        "device": device,
        "n_train": int(len(task["train_idx"])),
        "n_val": int(len(task["val_idx"])),
        "n_test": int(len(te)),
        "best_val_spearman": result["best_val_spearman"],
        "epochs_run": result["epochs_run"],
        "runtime_s": result["runtime_s"],
        "total_s": round(time.time() - t0, 2),
        "test_metrics": metrics_out,
        "test_subgroups": rows,
    }
    with open(out_dir / "metrics.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"[{args.task} | {args.preset}] best_val_rho={result['best_val_spearman']:.4f} "
          f"epochs={result['epochs_run']} time={summary['total_s']}s", flush=True)
    print("  test: " + " ".join(f"{k}={metrics_out[k]:.4f}" for k in ["spearman","ndcg10","hr10","ef10","rmse"]), flush=True)
    print(f"  saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
