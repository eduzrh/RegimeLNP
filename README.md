<div align="center">

<h1>

✨ RegimeLNP: Lipid Nanoparticle Delivery Extrapolation Prediction via Functional-Unit and Latent Regime Modeling ✨

</h1>

</div>

<div align="center">

[![Version 1.0.0](https://img.shields.io/badge/version-1.0.0-blue)](https://github.com/eduzrh/RegimeLNP)
[![Language: Python 3](https://img.shields.io/badge/Language-Python3-blue.svg?style=flat-square)](https://www.python.org/)
[![Made with PyTorch](https://img.shields.io/badge/Made%20with-pytorch-orange.svg?style=flat-square)](https://www.pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
[![Contributions Welcome](https://img.shields.io/badge/Contributions-Welcome-brightgreen.svg?style=flat-square)](https://github.com/eduzrh/RegimeLNP/issues)

[English](README.md) | [简体中文](./README_zh_CN.md)

</div>

<p align="center">
  <a href="#-introduction"><b>📰 Introduction</b></a> |
  <a href="#architecture"><b>🏗️ Architecture</b></a> |
  <a href="#installation"><b>⚙️ Installation</b></a> |
  <a href="#-quick-start"><b>🚀 Quick Start</b></a> <br>
  <a href="#-datasets"><b>📦 Datasets</b></a> |
  <a href="#-usage"><b>📖 Usage</b></a> |
  <a href="#-reproducibility"><b>🔬 Reproducibility</b></a> |
  <a href="#-license"><b>📜 License</b></a> |
  <a href="#-contact"><b>📬 Contact</b></a> |
  <a href="#-citation"><b>📑 Citation</b></a>
</p>

---

## 📰 Latest News

| 🆕 Updates | 📅 Date | 📝 Description |
| ------------------- | ------- | ----------------------------------------- |
| 🎉 **Code Release** | -       | RegimeLNP codebase, processed datasets, and compact model-ready cache are now available |

> **Before running:** Install the dependencies with `pip install -r requirements.txt` (and `pip install -e .`). The processed datasets and compact model-ready cache are already included under `data/` and `cache_regime/`.

---

## 📰 Introduction

**RegimeLNP** addresses **LNP delivery extrapolation prediction (LNP-DEP)**: ranking candidate formulations within comparable assay groups when an amine headgroup, an ionizable lipid scaffold, or an entire study is held out from training. Existing LNP delivery prediction models mainly succeed at interpolation when candidates resemble training formulations, and become unreliable when extrapolating to unseen lipid structures or external studies. Two core challenges hinder LNP-DEP: ionizable lipids tend to cluster by source study across different reaction families, causing models built on local substructures to infer the source study rather than delivery activity; and structure-activity patterns vary across formulation families and can reverse across biological contexts, while studies report activity on different scales without mechanism labels.

To enable systematic evaluation of LNP-DEP, we establish **five extrapolation protocols** on two public benchmarks, **LNPDB** and **AGILE**, covering unseen amine headgroups, unseen lipid scaffolds, different cell lines, and held-out studies. We propose **RegimeLNP**, a three-stage framework that treats LNP-DEP as regime-aware functional-unit ranking rather than local fingerprint matching and global scoring. Across all five protocols, RegimeLNP consistently achieves state-of-the-art performance, improving top-10% hit rate by up to **80.4%** over the strongest baseline under strict headgroup holdout and **41.8%** under leave-one-study-out evaluation.

---

## 🔥 Key Features

| Feature | Icon | Description |
| --------------------------------------- | ---- | ------------------------------------------------------------------------------------------------ |
| **Functional-Unit Encoding** | 🔄 | Represents formulations with variable tail counts using shared functional units, pairwise physicochemical interactions between units, and whole-molecule packing information |
| **Context-Gated Latent Regime Modeling** | 🎛️ | Learns latent regimes from formulation chemistry and uses the experimental context to weight regime-specific adjustments to a shared score |
| **Masked Recovery Training** | 🩹 | Reconstructs regime assignments and physical properties from partially masked formulations to stabilise inference on unseen structures |
| **Protocol-Specific Multi-Expert Rank Fusion** | ⚖️ | Combines fixed expert predictions by rank within each held-out unit, with protocol-specific weights |
| **State-of-the-Art Extrapolation Performance** | 📈 | Outperforms 13 baselines across five protocols, with up to 80.4% HR@10% improvement under strict headgroup holdout |
| **Open Code and Datasets** | 🧪 | Model code, processed datasets, frozen splits, and compact cache are released; data are derived from public LNPDB and AGILE releases |

---

## 🏗️ Architecture

RegimeLNP adopts a **regime-aware functional-unit ranking** paradigm, comprising the following stages:

Stage 1: Functional-Unit Encoding 🔄

Stage 2: Context-Gated Latent Regime Scoring 🎛️

Stage 3: Masked Recovery Training 🩹

Stage 4: Protocol-Specific Multi-Expert Rank Fusion ⚖️

> 📖 For detailed architecture descriptions and theoretical foundations, refer to the accompanying paper.

---

## ⚙️ Installation

### 📋 Prerequisites

First, install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

### 📦 Main Dependencies

| Package | Version | Purpose |
| ------------------------------ | ------------ | ------------------------------------------ |
| 🐍 **Python** | >= 3.9 | Core language |
| 🔥 **PyTorch** | >= 2.1 | Deep learning framework |
| 🧪 **RDKit** | >= 2023.9 | Molecular preprocessing, descriptors, and fingerprints |
| 📊 **NumPy** | >= 1.26 | Numerical computing |
| 🐼 **Pandas** | >= 2.0 | Data manipulation |
| 🧮 **SciPy** | >= 1.11 | Scientific computing and statistical tests |
| 🤖 **scikit-learn** | >= 1.4 | Classical models, preprocessing, and feature transforms |
| 📦 **PyArrow** | >= 14.0 | Parquet cache I/O |
| 🌲 **XGBoost / LightGBM / CatBoost** | >= 2.0 / 4.0 / 1.2 | Tree-ensemble experts (optional) |
| 🧬 **Mordred / Transformers** | >= 2.0 / 4.40 | Mordred descriptors and ChemBERTa/MoLFormer embeddings (optional) |
| 📈 **Matplotlib** | >= 3.8 | Figures (optional) |

> 💡 **Note:** `pip install -e .` installs the core package (`regimelnp` and `lnpbench`). `requirements.txt` additionally includes the optional dependencies used by the feature builders, expert bank, and evaluation scripts.

---

## 📦 Datasets

For systematic evaluation of LNP-DEP, we use two public datasets: **LNPDB** and **AGILE**, and establish five extrapolation protocols.

| Dataset | Description | Scale |
| ------------- | ------------------------------------------------------------ | -------------------------------------------- |
| **LNPDB** | Public Lipid Nanoparticle Database of functional nucleic-acid delivery records | 18,439 records / 12,247 ionizable lipids / 42 studies / 57 assay groups |
| **AGILE** | Dual-cell-line benchmark of ionizable lipids profiled in HeLa and RAW 264.7 cells | 2,400 records / 1,200 ionizable lipids |

### 🔗 Download Links

<div align="center">

[![LNPDB](https://img.shields.io/badge/LNPDB-GitHub-black?style=for-the-badge&logo=github)](https://github.com/evancollins1/LNPDB)
[![AGILE](https://img.shields.io/badge/AGILE-GitHub-black?style=for-the-badge&logo=github)](https://github.com/bowang-lab/AGILE)

</div>

> 🔗 **Original dataset sources:** LNPDB — <https://github.com/evancollins1/LNPDB> (E. Collins et al., *Nature Communications* 17 (2026) 2464, <https://doi.org/10.1038/s41467-026-68818-1>); AGILE — <https://github.com/bowang-lab/AGILE> (Y. Xu et al., *Nature Communications* 15 (2024) 6305, <https://doi.org/10.1038/s41467-024-50619-z>). Please download the original data releases from these links.

### Benchmark Protocols

| Protocol | Corpus | Holdout Setting | Test Rows | Evaluation Units |
| ----------------- | ------ | ------------------------------------- | ---------: | ---------------------- |
| Cross-Amine | LNPDB | unseen amine headgroup | 2,766 | 33 assay groups |
| Strict Headgroup | LNPDB | low-similarity headgroup | 985 | 19 assay groups |
| Cross-Scaffold | LNPDB | unseen Murcko scaffold | 2,766 | 25 assay groups |
| AGILE Dual-Cell | AGILE | five dual-cell headgroup splits | 360 per split | 10 split-cells |
| LOSO | LNPDB | four held-out studies | 1,922 | 20 tasks (4 studies) |

**Dataset Format:**

The `data/` folder contains:

- `LNPDB.csv`: raw public LNPDB functional-delivery table
- `misc/`, `md_reference/`: auxiliary atom-mapping input and all-atom MD reference summaries
- `processed/cohort_lnpdb_18439.csv`: cleaned 18,439-row cohort with metadata, SMILES, `y`, `y_raw`, `tail_count`, and `group_id`/`group_key`
- `processed/agile_dual_cell_2400.csv`: AGILE HeLa + RAW 264.7 subset with the five split labels
- `processed/md_reference_54.csv`: 54-row all-atom MD reference subset
- `processed/studies.csv`, `groups.csv`: study- and assay-group-level summaries
- `processed/splits/`: train / validation / test membership for all 28 frozen tasks
- `processed/test_sets/`: 12 row-level test tables for the five protocols (labels + metadata only)
- `../cache_regime/`: compact model-ready cache (`samples.parquet`, `arrays.npz`, `tasks.pkl`, unit/lipid descriptors) used directly by `RegimeStore`

### Rebuilding the Model-Ready Cache

```bash
python scripts/prepare_data.py --download
```

This fetches the LNPDB metadata files from the public LNPDB repository (the local `data/LNPDB.csv` is reused) and rebuilds `cache_regime/` with the frozen splits and comparable assay groups.

---

## 🚀 Quick Start

### Step 1: Clone the Repository 📥

```bash
git clone https://github.com/eduzrh/RegimeLNP.git
cd RegimeLNP
```

### Step 2: Install Dependencies and Prepare Data 📦

```bash
pip install -r requirements.txt
pip install -e .
```

The processed datasets and compact model-ready cache are already provided under `data/` and `cache_regime/`. To rebuild the cache from the public LNPDB tables, run `python scripts/prepare_data.py --download`.

### Step 3: Train and Evaluate RegimeLNP ▶️

```bash
python scripts/train_regimelnp.py --task strict_headgroup --preset regimelnp --epochs 60 --device cuda
```

### Step 4: View Results 📊

Predictions (`test_predictions.npz`) and per-subgroup metrics (`metrics.json`) are written to `runs/<task>_<preset>_seed<seed>/`.

| Metric | Description |
| ------------- | ------------------------------------------------------ |
| **Spearman ρ** | Rank correlation between predicted and observed delivery activity |
| **NDCG@10%** | Normalised discounted cumulative gain over the top 10% of each assay group |
| **HR@10%** | Hit rate: fraction of top-10% candidates recovered among the top 10% predictions |
| **EF@10%** | Enrichment factor of top-10% active formulations |
| **z-RMSE** | RMSE after within-group standardisation of predictions and targets |

---

## 📖 Usage

### Basic Usage

**Train and evaluate with the default RegimeLNP preset:**

```bash
python scripts/train_regimelnp.py --task cross_amine --preset regimelnp --epochs 60 --device cuda
```

**Load data and compute protocol metrics:**

```python
import sys
sys.path.insert(0, "src")

import numpy as np
from regimelnp.data import RegimeStore
from regimelnp import metrics

store = RegimeStore()                       # defaults to ./cache_regime
task = store.task("strict_headgroup")       # cross_amine | strict_headgroup | cross_scaffold | loso | agile_s0..s4
te = task["test_idx"]

pred = np.load("runs/strict_headgroup_regimelnp_seed0/test_predictions.npz")["pred"]
res = metrics.evaluate_group(store.y[te], pred, store.group_id[te], min_size=10)
print({k: round(res[k], 4) for k in ["spearman", "ndcg10", "hr10", "ef10", "rmse"]})
```

### Advanced Options

**Configure training parameters:**

```bash
python scripts/train_regimelnp.py --task strict_headgroup \
    --preset abl_no_gate \
    --epochs 20 \
    --batch-size 256 \
    --lr 1e-3 \
    --seed 0 \
    --device cpu \
    --out runs
```

**Parameter Descriptions:**

| Parameter | Type | Default | Description |
| -------------------- | ----- | ------------- | ------------------------------------------------------------------ |
| `--task` | str | `cross_amine` | Task name in `cache_regime/tasks.pkl` (`cross_amine`, `strict_headgroup`, `cross_scaffold`, `loso`, `agile_s0`…`agile_s4`) |
| `--preset` | str | `regimelnp` | Model preset in `src/regimelnp/presets.py` (default model or paper ablation) |
| `--epochs` | int | 60 | Number of training epochs |
| `--batch-size` | int | 128 | Mini-batch size |
| `--lr` | float | 1e-3 | Learning rate |
| `--seed` | int | 0 | Random seed |
| `--sampling` | str | `random` | Batch sampling strategy (`random` or `group`) |
| `--device` | str | `cuda` | Torch device (falls back to CPU if CUDA is unavailable) |
| `--patience` | int | 15 | Early-stopping patience on validation Spearman ρ |
| `--out` | str | `runs/` | Output directory for predictions and metrics |
| `--verbose` | flag | off | Print per-epoch training logs |

### Reproducing the Paper Pipeline

The final pipeline is exposed as three script groups:

| Stage | Scripts | What they do |
| ------------- | ------------------------------------ | ----------------------------------------------------------------------------------- |
| Features | `scripts/features/` | Build Mordred descriptors, ChemBERTa/MoLFormer embeddings, unit/mixture and fragment features into `features/` |
| Experts | `scripts/experts/` | Train the protocol-specific expert bank (tree ensembles, ridge branches) and assemble frozen expert predictions |
| Evaluation | `scripts/evaluation/` | Final rank fusion (`finalize_predictions.py`), main tables, extended metrics, analyses, and figures |

```bash
python scripts/evaluation/finalize_predictions.py      # protocol-specific rank fusion
python scripts/evaluation/compute_main_tables.py        # main protocol tables and significance
```

Large derived feature arrays (`features/`) and frozen prediction archives (`predictions/`) and result tables (`results/`) are not stored in this repository; they are regenerated by the feature builders followed by the expert-bank and evaluation scripts.

---

## 🔬 Reproducibility

We are committed to ensuring full reproducibility of our results. The following resources are provided:

### 📋 Experimental Configuration

- **Hyperparameters**: All model presets and ablation configurations are documented in `src/regimelnp/presets.py` and configurable via command-line arguments
- **Random Seeds**: Seed configurations are exposed via `--seed` in `scripts/train_regimelnp.py` and embedded in the expert-bank scripts
- **Environment**: Tested on Python ≥ 3.9 with dependencies as specified in `requirements.txt`
- **Frozen Protocols**: All 28 tasks, train/validation/test splits, comparable assay groups, and evaluation rules are frozen in `cache_regime/` and `data/processed/`

### 📊 Reproducing Main Results

To reproduce the main experimental pipeline reported in the paper:

1. **Prepare datasets** following the instructions in the Datasets section, or use the processed datasets in `data/`
2. **Build features** with the scripts in `scripts/features/` (requires `mordredcommunity`, `transformers`, and a GPU for transformer embeddings)
3. **Train the neural scorer** with default settings:

```bash
python scripts/train_regimelnp.py --task strict_headgroup --preset regimelnp --epochs 60 --device cuda
```

4. **Run the expert-bank pipeline** with the scripts in `scripts/experts/` and **apply final rank fusion**:

```bash
python scripts/evaluation/finalize_predictions.py
python scripts/evaluation/compute_main_tables.py
```

### 🏗️ Code Organization

The codebase is organized into modular components for clarity:

- `src/regimelnp/`: RegimeLNP neural scorer (`models/regimelnp.py`), functional units (`units.py`), data loading and cache (`data.py`), training loop (`trainer.py`), metrics (`metrics.py`), presets (`presets.py`), and data preparation (`prepare_data.py`)
- `src/lnpbench/`: RDKit-based featurization utilities and cPP physical descriptors
- `scripts/train_regimelnp.py`: main neural training and evaluation entry point
- `scripts/prepare_data.py`: rebuild `cache_regime/` from public LNPDB tables
- `scripts/features/`: feature builders (`build_chemistry_features.py`, `build_fragment_features.py`, `build_extended_fragments.py`, `build_mordred_features.py`)
- `scripts/experts/`: protocol-specific expert-bank training scripts and prediction assemblers (`assemble_base_predictions.py`, `assemble_stack_predictions.py`, `assemble_ca_strict.py`, `assemble_cross_scaffold.py`, `assemble_loso.py`)
- `scripts/evaluation/`: final rank fusion (`finalize_predictions.py`), main tables (`compute_main_tables.py`), extended metrics (`extended_metrics.py`), ablations, sensitivity, analyses, and figures
- `scripts/common.py`: shared paths and evaluation helpers (`get_store`, `build_blocks`, `eval_task`)

### 📝 Documentation

- Comprehensive inline code comments explaining key design decisions
- Clear module structure with standardized naming conventions
- `scripts/README.md`, `data/README.md`, and `cache_regime/README.md` with step-by-step usage instructions
- This README with installation, dataset, and reproduction details

---

## 📊 Evaluation Metrics

We employ standard within-group ranking and error metrics for transparency and comparability:

- **Spearman ρ**: Rank correlation between predicted and observed delivery activity within each comparable assay group
- **NDCG@10%**: Normalised discounted cumulative gain over the top 10% of each group
- **HR@10%**: Hit rate of top-10% active formulations recovered in the top 10% predictions
- **EF@10%**: Enrichment factor at the top 10% screening budget
- **z-RMSE**: RMSE after within-group standardisation of target and prediction

All protocol scores are macro averages over eligible comparable assay groups (at least 10 test rows with non-zero target variance).

---

## 📜 License

[MIT License](LICENSE) - Copyright notices preserved.

---

## 📬 Contact

- **Email**: [runhaozhao@nudt.edu.cn](mailto:runhaozhao@nudt.edu.cn)
- **GitHub Issues**: For technical concerns, create an Issue in the [GitHub repository](https://github.com/eduzrh/RegimeLNP/issues). Labels: `bug`, `enhancement`, `question`.

Responses targeted within 2-3 business days.

---

## 📑 Citation

If you find this work helpful for your research or applications, we would appreciate it if you could cite the following paper:

```bibtex
@article{zhao2026regimelnp,
  title   = {RegimeLNP: Lipid Nanoparticle Delivery Extrapolation Prediction via
             Functional-Unit and Latent Regime Modeling},
  author  = {Zhao, Runhao and Xiong, Jinze and Zhang, Yinghan and Luo, Tianli and
             Yao, Hualiang and Wang, Xin and Zeng, Weixin and Tang, Jiuyang and Zhao, Xiang},
  journal = {Engineering},
  year    = {2026},
  note    = {Manuscript under review}
}
```

---

## 🔗 References

- [AGILE platform: a deep learning powered approach to accelerate LNP development for mRNA delivery](https://doi.org/10.1038/s41467-024-50619-z).
  Y. Xu, S. Ma, H. Cui, J. Chen, S. Xu, F. Gong, A. Golubovic, M. Zhou, K. C. Wang, A. Varley, R. X. Z. Lu, B. Wang, and B. Li.
  Nature Communications, 2024.
- [Lipid Nanoparticle Database towards structure-function modeling and data-driven design for nucleic acid delivery](https://doi.org/10.1038/s41467-026-68818-1).
  E. Collins, J. Ji, S.-G. Kim, J. Witten, S. Kim, R. Zhu, P. Park, M. Jung, A. Park, R. S. Manan, A. Rudra, G. Keum, E.-K. Bang, J.-O. Jin, W. J. Jeang, R. Langer, D. G. Anderson, and W. Im.
  Nature Communications, 2026.
- [Prediction of lipid nanoparticles for mRNA vaccines by the machine learning algorithm](https://doi.org/10.1016/j.apsb.2021.11.021).
  W. Wang, S. Feng, Z. Ye, H. Gao, J. Lin, and D. Ouyang.
  Acta Pharmaceutica Sinica B, 2022.
- [In silico prediction of siRNA ionizable-lipid nanoparticles in vivo efficacy: machine learning modeling based on formulation and molecular descriptors](https://doi.org/10.3389/fmolb.2022.1042720).
  A. A. Metwally, A. A. Nayel, and R. M. Hathout.
  Frontiers in Molecular Biosciences, 2022.
- [Uni-Mol: A universal 3D molecular representation learning framework](https://openreview.net/forum?id=6K2RM6wVqKu).
  G. Zhou, Z. Gao, Q. Ding, H. Zheng, H. Xu, Z. Wei, L. Zhang, and G. Ke.
  International Conference on Learning Representations (ICLR), 2023.
- [Accelerating ionizable lipid discovery for mRNA delivery using machine learning and combinatorial chemistry](https://doi.org/10.1038/s41563-024-01867-3).
  B. Li, I. O. Raji, A. G. R. Gordon, L. Sun, T. M. Raimondo, F. A. Oladimeji, A. Y. Jiang, A. Varley, R. S. Langer, and D. G. Anderson.
  Nature Materials, 2024.
- [GOOD: a graph out-of-distribution benchmark](https://arxiv.org/abs/2206.08452).
  S. Gui, X. Li, L. Wang, and S. Ji.
  Advances in Neural Information Processing Systems (NeurIPS), 2022.
- [Artificial intelligence-guided design of lipid nanoparticles for pulmonary gene therapy](https://doi.org/10.1038/s41587-024-02490-y).
  J. Witten, I. Raji, R. S. Manan, E. Beyer, S. Bartlett, Y. Tang, M. Ebadi, J. Lei, D. Nguyen, F. Oladimeji, A. Y. Jiang, E. MacDonald, Y. Hu, H. Mughal, A. Self, E. Collins, Z. Yan, J. F. Engelhardt, R. Langer, and D. G. Anderson.
  Nature Biotechnology, 2025.

---

## 🙏 Acknowledgement

The following open-source projects and public resources were used or referenced in this work. We sincerely appreciate their contributions:

[LNPDB](https://github.com/evancollins1/LNPDB), [AGILE](https://github.com/bowang-lab/AGILE), [PyTorch](https://github.com/pytorch/pytorch), [RDKit](https://github.com/rdkit/rdkit), [scikit-learn](https://github.com/scikit-learn/scikit-learn), [XGBoost](https://github.com/dmlc/xgboost), [LightGBM](https://github.com/microsoft/LightGBM), [CatBoost](https://github.com/catboost/catboost), [Mordred](https://github.com/mordred-descriptor/mordred), [Transformers](https://github.com/huggingface/transformers), [NumPy](https://github.com/numpy/numpy), [Pandas](https://github.com/pandas-dev/pandas), [SciPy](https://github.com/scipy/scipy), and [Matplotlib](https://github.com/matplotlib/matplotlib).

---

This repository corresponds to the paper ***RegimeLNP: Lipid Nanoparticle Delivery Extrapolation Prediction via Functional-Unit and Latent Regime Modeling*** (under review at *Engineering*).
