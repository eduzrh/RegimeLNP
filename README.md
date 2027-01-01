# Scripts

All scripts resolve the repository root relative to their own location; run them
from anywhere after cloning the repository.

## Entry points

| Script | Purpose |
|---|---|
| `train_regimelnp.py` | train and evaluate RegimeLNP (or any preset in `src/regimelnp/presets.py`) on one frozen protocol task |
| `prepare_data.py` | build `cache_regime/` from the public LNPDB tables (`--download` fetches missing LNPDB metadata) |
| `common.py` | shared path resolution (`ROOT`, `DATA_DIR`, `CACHE_DIR`, `PRED_DIR`) and evaluation helpers (`get_store`, `build_blocks`, `eval_task`) |

## `build_features/` — feature construction

Builds the derived feature arrays under `features/` from the cached SMILES
(requires `rdkit`, `mordredcommunity`, `transformers` and a GPU for the
transformer embeddings):

| Script | Features |
|---|---|
| `build_features_v3_fast.py` | Mordred descriptors, ChemBERTa/MoLFormer embeddings, unit aggregates and mixture features |
| `build_features_v4_frags.py` | curated head / linker / tail fragment descriptors |
| `build_features_frag_ext.py` | extended 2,961-d fragment descriptors and PCA embeddings |
| `build_features_mordred.py` | Mordred descriptor matrix for unique ionizable lipids |

## `train_experts/` — expert bank

These research-stage scripts produce the protocol-specific expert predictions
that are combined by rank fusion in `analyze/finalize_v6_local.py`.  They read
`features/`, `cache_regime/` and write to `predictions/` / `results/`.  The
large derived feature arrays (`features/`) are not included in the repository;
regenerate them with the scripts in `../build_features/`.

| Script(s) | Protocol / role |
|---|---|
| `run_agile_cellspec.py`, `run_agile_cellspec2.py`, `run_agile_cellspec_oof.py`, `run_agile_cellspec_oof2.py`, `run_agile_extra2.py`, `run_agile_oof.py`, `run_agile_oof_extra.py`, `run_agile_round3.py` | AGILE dual-cell expert rounds (cell-specific tree models, OOF and extra experts) |
| `run_ca_stack_val.py`, `run_ca_strict_extra.py`, `run_ca_strict_oof.py` | Cross-Amine / Strict Headgroup stack and extra experts |
| `run_strict_extra2.py`, `run_strict_extra_experts.py`, `run_strict_hpo.py`, `run_strict_round3.py`, `run_strict_round4.py` | Strict Headgroup expert rounds and headgroup-context models |
| `run_cross_scaffold_final.py`, `run_cs_round3.py` | Cross-Scaffold expert rounds |
| `run_loso_final.py`, `run_loso_hr_models.py`, `run_loso_round3.py`, `loso_ridge_preds_local.py` | LOSO tree ensembles and physical ridge branches |
| `run_baselines_trainval.py`, `run_tab_refit.py`, `run_val_select.py` | matched train+val refit baselines, tabular baselines and validation selection |
| `finalize_ca_strict_local.py`, `finalize_cross_scaffold_local.py`, `finalize_loso_local.py`, `finalize_v4_local.py`, `finalize_v5_local.py` | assemble per-protocol frozen predictions from the expert rounds |

## `analyze/` — rank fusion, tables and analyses

The exact v6 fusion weights live in `finalize_v6_local.py`.  These scripts read
frozen prediction archives from `predictions/` (produced by the expert-bank
scripts) and write tables/figures to `results/` and `figures/`:

| Script | Purpose |
|---|---|
| `finalize_v6_local.py` | apply the protocol-specific v6 rank fusion to produce the final predictions |
| `compute_v6_tables.py` | primary 5-protocol × 5-metric tables and significance tests |
| `add_refit_best_significance_v6.py` | add matched-refit-best comparisons to the significance table |
| `sensitivity_v6_local.py` | frozen weight / gate sensitivity grids |
| `update_v6_ablation_sensitivity.py` | ablation table |
| `rq3_v6_local.py` | study-shortcut probes and regime statistics |
| `rq4_v6_local.py` | physical-prior utility analyses |
| `rq5_v6_local.py` | tail-stratum robustness |
| `rq6_v6_local.py` | expert diversity, confidence and fusion diagnostics |
| `extended_metrics_v6.py` | multi-cutoff / correlation / error metrics and extended analyses |
| `make_figures_v6.py`, `make_figures_extended_v6.py` | main and extended figures |

## Environment variables

Defaults point at the repository root; override if needed:

| Variable | Default |
|---|---|
| `REGIMELNP_ROOT` / `WORK_ROOT` | repository root |
| `REGIMELNP_CACHE_DIR` | `<root>/cache_regime` |
| `REGIMELNP_DATA_DIR` | `<root>/data` |
| `PRED_DIR` | `<root>/predictions` |
