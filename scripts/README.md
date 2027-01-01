# Scripts

All scripts resolve the repository root relative to their own location; run them
from anywhere after cloning the repository.

## Entry points

| Script | Purpose |
|---|---|
| `train_regimelnp.py` | train and evaluate RegimeLNP (or any preset in `src/regimelnp/presets.py`) on one frozen protocol task |
| `prepare_data.py` | build `cache_regime/` from the public LNPDB tables (`--download` fetches missing LNPDB metadata) |
| `common.py` | shared path resolution (`ROOT`, `DATA_DIR`, `CACHE_DIR`, `PRED_DIR`) and evaluation helpers (`get_store`, `build_blocks`, `eval_task`) |

## `features/` — feature construction

Builds the derived feature arrays under `features/` from the cached SMILES
(requires `rdkit`, `mordredcommunity`, `transformers`, and a GPU for the
transformer embeddings):

| Script | Features |
|---|---|
| `build_chemistry_features.py` | Mordred descriptors, ChemBERTa/MoLFormer embeddings, unit aggregates, and mixture features |
| `build_fragment_features.py` | curated head / linker / tail fragment descriptors |
| `build_extended_fragments.py` | extended fragment descriptors and PCA embeddings |
| `build_mordred_features.py` | Mordred descriptor matrix for unique ionizable lipids |

## `experts/` — expert bank

These scripts train the protocol-specific expert predictions that are combined
by rank fusion in `evaluation/finalize_predictions.py`.  They read `features/`
and `cache_regime/` and write to `predictions/` and `results/` (large derived
feature arrays and prediction archives are not included in this repository).

| Script(s) | Protocol / role |
|---|---|
| `cross_amine_stack.py`, `cross_amine_strict_extra.py`, `cross_amine_strict_oof.py`, `strict_context_experts.py`, `strict_extra_experts.py`, `strict_forest_experts.py`, `strict_head_context_experts.py`, `strict_hpo_experts.py` | Cross-Amine / Strict Headgroup stack, fragment, embedding, and head-context experts |
| `agile_cellspec_experts.py`, `agile_cellspec_refined.py`, `agile_cellspec_oof.py`, `agile_cellspec_oof_refined.py`, `agile_extra_experts.py`, `agile_oof.py`, `agile_oof_extra.py`, `agile_mix_experts.py` | AGILE dual-cell expert rounds (cell-specific tree models, OOF, and mixture experts) |
| `cross_scaffold_experts.py`, `cross_scaffold_mix_experts.py` | Cross-Scaffold expert ensembles |
| `loso_experts.py`, `loso_ridge_experts.py`, `loso_hr_experts.py`, `loso_refined_experts.py` | LOSO tree ensembles, physical ridge branches, and high-rank models |
| `baselines_trainval.py`, `tabular_refit_baselines.py`, `validation_selection.py` | matched train+val refit baselines, tabular baselines, and validation selection |
| `assemble_base_predictions.py`, `assemble_stack_predictions.py`, `assemble_ca_strict.py`, `assemble_cross_scaffold.py`, `assemble_loso.py` | assemble per-protocol expert prediction archives |

## `evaluation/` — rank fusion, tables and analyses

The final protocol-specific fusion weights live in `finalize_predictions.py`.
These scripts read frozen prediction archives from `predictions/` (produced by
the expert-bank scripts) and write tables/figures to `results/` and `figures/`:

| Script | Purpose |
|---|---|
| `finalize_predictions.py` | apply the protocol-specific rank fusion to produce the final predictions |
| `compute_main_tables.py` | primary 5-protocol × 5-metric tables and significance tests |
| `add_refit_significance.py` | add matched-refit-best comparisons to the significance table |
| `compute_ablation_table.py` | ablation table |
| `sensitivity_analysis.py` | frozen weight / gate sensitivity grids |
| `study_shortcut_analysis.py` | study-shortcut probes and regime statistics |
| `physical_prior_analysis.py` | physical-prior utility analyses |
| `tail_strata_analysis.py` | tail-stratum robustness |
| `expert_diagnostics.py` | expert diversity, confidence, and fusion diagnostics |
| `extended_metrics.py` | multi-cutoff / correlation / error metrics and extended analyses |
| `make_figures.py`, `make_extended_figures.py` | main and extended figures |

## Environment variables

Defaults point at the repository root; override if needed:

| Variable | Default |
|---|---|
| `REGIMELNP_ROOT` / `WORK_ROOT` | repository root |
| `REGIMELNP_CACHE_DIR` | `<root>/cache_regime` |
| `REGIMELNP_DATA_DIR` | `<root>/data` |
| `PRED_DIR` | `<root>/predictions` |
