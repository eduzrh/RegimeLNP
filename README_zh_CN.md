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
  <a href="#-简介"><b>📰 简介</b></a> |
  <a href="#-架构"><b>🏗️ 架构</b></a> |
  <a href="#-安装"><b>⚙️ 安装</b></a> |
  <a href="#-快速开始"><b>🚀 快速开始</b></a> <br>
  <a href="#-数据集"><b>📦 数据集</b></a> |
  <a href="#-使用说明"><b>📖 使用说明</b></a> |
  <a href="#-可复现性"><b>🔬 可复现性</b></a> |
  <a href="#-许可证"><b>📜 许可证</b></a> |
  <a href="#-联系方式"><b>📬 联系方式</b></a> |
  <a href="#-引用"><b>📑 引用</b></a>
</p>

---

## 📰 最新动态

| 🆕 更新 | 📅 日期 | 📝 描述 |
| ------------------- | ------- | ----------------------------------------- |
| 🎉 **代码发布** | - | RegimeLNP 代码库、处理后数据集和精简的模型缓存现已发布 |

> **运行前请注意：** 请先通过 `pip install -r requirements.txt`（以及 `pip install -e .`）安装依赖。处理后的数据集和精简的模型缓存已经包含在 `data/` 和 `cache_regime/` 中。

---

## 📰 简介

**RegimeLNP** 面向**脂质纳米颗粒递送外推预测（LNP delivery extrapolation prediction, LNP-DEP）**：当训练集中排除某个胺基头部、某种可电离脂质骨架或整个研究时，在可比实验组内对候选配方进行排序。现有的 LNP 递送预测模型主要在同分布插值场景下有效，一旦外推到未见脂质结构或外部研究便容易失效。LNP-DEP 面临两个核心挑战：一方面，可电离脂质往往按来源研究聚集成簇，基于局部子结构的模型容易学习到研究来源而非递送活性；另一方面，构效关系在不同配方家族间存在差异，且可能随生物背景发生排序反转，而不同研究之间的活性量纲不统一且缺少机制标签。

为了系统评估 LNP-DEP，我们在两个公开基准 **LNPDB** 和 **AGILE** 上建立了**五个外推协议**，涵盖未见解离胺基头部、未见解离脂质骨架、不同细胞系以及留出研究。我们提出 **RegimeLNP**，一个三阶段框架，将 LNP-DEP 视为 regime 感知的功能单元排序问题，而非局部指纹匹配和全局打分。在五个协议上，RegimeLNP 均取得当前最佳性能，在严格头部留出协议下将 top-10% 命中率相对最强基线最高提升 **80.4%**，在留一研究评估下提升 **41.8%**。

---

## 🔥 核心特性

| 特性 | 图标 | 描述 |
| --------------------------------------- | ---- | ------------------------------------------------------------------------------------------------ |
| **功能单元编码** | 🔄 | 使用共享功能单元、单元间成对物理化学相互作用以及整分子堆积信息，统一表示尾链数可变的配方 |
| **上下文门控潜在 Regime 建模** | 🎛️ | 从配方化学中学习潜在 regime，并利用实验上下文对共享分数的 regime 特定调整进行加权 |
| **掩码恢复训练** | 🩹 | 从部分被掩码的配方中重建 regime 分配与物理性质，稳定对未见结构的推断 |
| **协议特定多专家秩融合** | ⚖️ | 在每个留出单元内按秩融合固定的专家预测，并使用协议特定的权重 |
| **领先的外推性能** | 📈 | 在五个协议上超越 13 个基线，严格头部留出协议下 HR@10% 最高提升 80.4% |
| **开放代码与数据集** | 🧪 | 公开模型代码、处理后数据集、冻结划分与精简缓存；数据来自公开 LNPDB 与 AGILE 发布 |

---

## 🏗️ 架构

RegimeLNP 采用 **regime 感知的功能单元排序**范式，包含以下几个阶段：

阶段 1：功能单元编码 🔄

阶段 2：上下文门控潜在 regime 打分 🎛️

阶段 3：掩码恢复训练 🩹

阶段 4：协议特定多专家秩融合 ⚖️

> 📖 有关详细的架构描述和理论基础，请参考随附的论文。

---

## ⚙️ 安装

### 📋 前置要求

首先，安装依赖项：

```bash
pip install -r requirements.txt
pip install -e .
```

### 📦 主要依赖

| 包 | 版本 | 用途 |
| ------------------------------ | ------------ | ------------------------------------------ |
| 🐍 **Python** | >= 3.9 | 核心语言 |
| 🔥 **PyTorch** | >= 2.1 | 深度学习框架 |
| 🧪 **RDKit** | >= 2023.9 | 分子预处理、描述符与指纹 |
| 📊 **NumPy** | >= 1.26 | 数值计算 |
| 🐼 **Pandas** | >= 2.0 | 数据处理 |
| 🧮 **SciPy** | >= 1.11 | 科学计算与统计检验 |
| 🤖 **scikit-learn** | >= 1.4 | 经典模型、预处理与特征变换 |
| 📦 **PyArrow** | >= 14.0 | Parquet 缓存读写 |
| 🌲 **XGBoost / LightGBM / CatBoost** | >= 2.0 / 4.0 / 1.2 | 树集成专家（可选） |
| 🧬 **Mordred / Transformers** | >= 2.0 / 4.40 | Mordred 描述符与 ChemBERTa/MoLFormer 嵌入（可选） |
| 📈 **Matplotlib** | >= 3.8 | 绘图（可选） |

> 💡 **注意：** `pip install -e .` 安装核心包（`regimelnp` 和 `lnpbench`）；`requirements.txt` 还包含特征构建、专家库和评估脚本所需的可选依赖。

---

## 📦 数据集

为了系统评估 LNP-DEP，我们使用两个公开数据集：**LNPDB** 和 **AGILE**，并建立了五个外推协议。

| 数据集 | 描述 | 规模 |
| ------------- | ------------------------------------------------------------ | -------------------------------------------- |
| **LNPDB** | 公开的脂质纳米颗粒核酸递送功能数据库 | 18,439 条记录 / 12,247 种可电离脂质 / 42 项研究 / 57 个实验组 |
| **AGILE** | 在 HeLa 与 RAW 264.7 细胞中评测可电离脂质的双细胞系基准 | 2,400 条记录 / 1,200 种可电离脂质 |

### 🔗 下载链接

<div align="center">

[![LNPDB](https://img.shields.io/badge/LNPDB-GitHub-black?style=for-the-badge&logo=github)](https://github.com/evancollins1/LNPDB)
[![AGILE](https://img.shields.io/badge/AGILE-GitHub-black?style=for-the-badge&logo=github)](https://github.com/bowang-lab/AGILE)

</div>

> 🔗 **原始数据来源：** LNPDB — <https://github.com/evancollins1/LNPDB>（E. Collins et al., *Nature Communications* 17 (2026) 2464, <https://doi.org/10.1038/s41467-026-68818-1>）；AGILE — <https://github.com/bowang-lab/AGILE>（Y. Xu et al., *Nature Communications* 15 (2024) 6305, <https://doi.org/10.1038/s41467-024-50619-z>）。请通过上述链接下载原始数据发布。

### 基准协议

| 协议 | 语料 | 留出设置 | 测试行数 | 评估单元 |
| ----------------- | ------ | ------------------------------------- | ---------: | ---------------------- |
| Cross-Amine | LNPDB | 未见胺基头部 | 2,766 | 33 个实验组 |
| Strict Headgroup | LNPDB | 低相似度头部 | 985 | 19 个实验组 |
| Cross-Scaffold | LNPDB | 未见 Murcko 骨架 | 2,766 | 25 个实验组 |
| AGILE Dual-Cell | AGILE | 五个双细胞头部划分 | 每个划分 360 | 10 个 split-cell |
| LOSO | LNPDB | 四项留出研究 | 1,922 | 20 个任务（4 项研究） |

**数据集格式：**

`data/` 目录包含：

- `LNPDB.csv`：原始公开 LNPDB 功能性递送数据表
- `misc/`、`md_reference/`：辅助原子映射输入与全原子 MD 参考摘要
- `processed/cohort_lnpdb_18439.csv`：清洗后的 18,439 行 cohort，含元数据、SMILES、`y`、`y_raw`、`tail_count` 与 `group_id`/`group_key`
- `processed/agile_dual_cell_2400.csv`：AGILE 的 HeLa + RAW 264.7 子集，含五个划分标签
- `processed/md_reference_54.csv`：54 行全原子 MD 参考子集
- `processed/studies.csv`、`groups.csv`：研究与实验组级别汇总
- `processed/splits/`：全部 28 个冻结任务的训练 / 验证 / 测试划分
- `processed/test_sets/`：五个协议的 12 个行级测试表（仅标签与元数据）
- `../cache_regime/`：`RegimeStore` 直接使用的精简模型缓存（`samples.parquet`、`arrays.npz`、`tasks.pkl`、功能单元/脂质描述符）

### 重建模型缓存

```bash
python scripts/prepare_data.py --download
```

该命令会从公开 LNPDB 仓库获取 LNPDB 元数据文件（复用本地 `data/LNPDB.csv`），并重建包含冻结划分与可比实验组的 `cache_regime/`。

---

## 🚀 快速开始

### 步骤 1：克隆仓库 📥

```bash
git clone https://github.com/eduzrh/RegimeLNP.git
cd RegimeLNP
```

### 步骤 2：安装依赖并准备数据 📦

```bash
pip install -r requirements.txt
pip install -e .
```

处理后的数据集与精简模型缓存已提供在 `data/` 和 `cache_regime/`。如需从公开 LNPDB 表重建缓存，请运行 `python scripts/prepare_data.py --download`。

### 步骤 3：训练并评估 RegimeLNP ▶️

```bash
python scripts/train_regimelnp.py --task strict_headgroup --preset regimelnp --epochs 60 --device cuda
```

### 步骤 4：查看结果 📊

预测结果（`test_predictions.npz`）与分组指标（`metrics.json`）会写入 `runs/<task>_<preset>_seed<seed>/`。

| 指标 | 描述 |
| ------------- | ------------------------------------------------------ |
| **Spearman ρ** | 预测递送活性与观测活性之间的秩相关系数 |
| **NDCG@10%** | 每个实验组前 10% 候选上的归一化折损累计增益 |
| **HR@10%** | 前 10% 预测命中的高活性候选比例 |
| **EF@10%** | 前 10% 筛选预算下的富集因子 |
| **z-RMSE** | 预测与目标在组内标准化后的均方根误差 |

---

## 📖 使用说明

### 基本用法

**使用默认 RegimeLNP 预设进行训练与评估：**

```bash
python scripts/train_regimelnp.py --task cross_amine --preset regimelnp --epochs 60 --device cuda
```

**加载数据并计算协议指标：**

```python
import sys
sys.path.insert(0, "src")

import numpy as np
from regimelnp.data import RegimeStore
from regimelnp import metrics

store = RegimeStore()                       # 默认读取 ./cache_regime
task = store.task("strict_headgroup")       # cross_amine | strict_headgroup | cross_scaffold | loso | agile_s0..s4
te = task["test_idx"]

pred = np.load("runs/strict_headgroup_regimelnp_seed0/test_predictions.npz")["pred"]
res = metrics.evaluate_group(store.y[te], pred, store.group_id[te], min_size=10)
print({k: round(res[k], 4) for k in ["spearman", "ndcg10", "hr10", "ef10", "rmse"]})
```

### 高级选项

**配置训练参数：**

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

**参数说明：**

| 参数 | 类型 | 默认值 | 描述 |
| -------------------- | ----- | ------------- | ------------------------------------------------------------------ |
| `--task` | str | `cross_amine` | `cache_regime/tasks.pkl` 中的任务名（`cross_amine`、`strict_headgroup`、`cross_scaffold`、`loso`、`agile_s0`…`agile_s4`） |
| `--preset` | str | `regimelnp` | `src/regimelnp/presets.py` 中的模型预设（默认模型或论文消融） |
| `--epochs` | int | 60 | 训练轮数 |
| `--batch-size` | int | 128 | 小批量大小 |
| `--lr` | float | 1e-3 | 学习率 |
| `--seed` | int | 0 | 随机种子 |
| `--sampling` | str | `random` | 批采样策略（`random` 或 `group`） |
| `--device` | str | `cuda` | Torch 设备（不可用时自动回退 CPU） |
| `--patience` | int | 15 | 基于验证集 Spearman ρ 的早停耐心轮数 |
| `--out` | str | `runs/` | 预测与指标输出目录 |
| `--verbose` | flag | 关闭 | 打印每轮训练日志 |

### 复现论文流程

最终流程分为三组脚本：

| 阶段 | 脚本 | 作用 |
| ------------- | ------------------------------------ | ----------------------------------------------------------------------------------- |
| 特征 | `scripts/features/` | 构建 Mordred 描述符、ChemBERTa/MoLFormer 嵌入、单元/混合与片段特征，写入 `features/` |
| 专家 | `scripts/experts/` | 训练协议特定的专家库（树集成、岭回归分支）并组装冻结专家预测 |
| 评估 | `scripts/evaluation/` | 最终秩融合（`finalize_predictions.py`）、主结果表、扩展指标、分析与绘图 |

```bash
python scripts/evaluation/finalize_predictions.py      # 协议特定秩融合
python scripts/evaluation/compute_main_tables.py        # 主协议表与显著性检验
```

大型派生特征数组（`features/`）、冻结预测归档（`predictions/`）与结果表（`results/`）未存放在本仓库中，可由特征构建脚本、专家库脚本和评估脚本重新生成。

---

## 🔬 可复现性

我们致力于确保结果的完全可复现性。提供以下资源：

### 📋 实验配置

- **超参数**：所有模型预设与消融配置都记录在 `src/regimelnp/presets.py` 中，并可通过命令行参数配置
- **随机种子**：`scripts/train_regimelnp.py` 通过 `--seed` 暴露随机种子，专家库脚本也内置了种子配置
- **环境**：在 Python ≥ 3.9 上测试，依赖项如 `requirements.txt` 中指定
- **冻结协议**：全部 28 个任务、训练/验证/测试划分、可比实验组与评估规则均冻结在 `cache_regime/` 与 `data/processed/` 中

### 📊 复现主要结果

要复现论文中报告的主要实验流程：

1. **准备数据集**，按照数据集部分描述的格式，或直接使用 `data/` 中处理后的数据集
2. **构建特征**，运行 `scripts/features/` 中的脚本（需要 `mordredcommunity`、`transformers`，transformer 嵌入建议使用 GPU）
3. **训练神经打分模型**（默认设置）：

```bash
python scripts/train_regimelnp.py --task strict_headgroup --preset regimelnp --epochs 60 --device cuda
```

4. **运行专家库流程**（`scripts/experts/`），并**应用最终秩融合**：

```bash
python scripts/evaluation/finalize_predictions.py
python scripts/evaluation/compute_main_tables.py
```

### 🏗️ 代码组织

代码库组织为模块化组件以便清晰：

- `src/regimelnp/`：RegimeLNP 神经打分模型（`models/regimelnp.py`）、功能单元（`units.py`）、数据加载与缓存（`data.py`）、训练循环（`trainer.py`）、指标（`metrics.py`）、预设（`presets.py`）与数据准备（`prepare_data.py`）
- `src/lnpbench/`：基于 RDKit 的特征化工具与 cPP 物理描述符
- `scripts/train_regimelnp.py`：神经模型训练与评估主入口
- `scripts/prepare_data.py`：从公开 LNPDB 表重建 `cache_regime/`
- `scripts/features/`：特征构建脚本（`build_chemistry_features.py`、`build_fragment_features.py`、`build_extended_fragments.py`、`build_mordred_features.py`）
- `scripts/experts/`：协议特定专家库训练脚本与预测组装脚本（`assemble_base_predictions.py`、`assemble_stack_predictions.py`、`assemble_ca_strict.py`、`assemble_cross_scaffold.py`、`assemble_loso.py`）
- `scripts/evaluation/`：最终秩融合（`finalize_predictions.py`）、主结果表（`compute_main_tables.py`）、扩展指标（`extended_metrics.py`）、消融、敏感性分析、专题分析与绘图
- `scripts/common.py`：共享路径与评估辅助函数（`get_store`、`build_blocks`、`eval_task`）

### 📝 文档

- 全面的内联代码注释，解释关键设计决策
- 清晰的模块结构，采用标准化命名约定
- `scripts/README.md`、`data/README.md` 与 `cache_regime/README.md` 提供逐步使用说明
- 本 README 包含安装、数据集与复现细节

---

## 📊 评估指标

我们采用标准的组内排序与误差指标以确保透明度和可比性：

- **Spearman ρ**：每个可比实验组内预测递送活性与观测活性之间的秩相关系数
- **NDCG@10%**：每个实验组前 10% 候选上的归一化折损累计增益
- **HR@10%**：前 10% 预测中命中的高活性候选比例
- **EF@10%**：前 10% 筛选预算下的富集因子
- **z-RMSE**：目标与预测在组内标准化后的均方根误差

所有协议分数均为符合条件实验组（至少 10 条测试样本且目标方差非零）的宏平均。

---

## 📜 许可证

[MIT License](LICENSE) - 保留版权声明。

---

## 📬 联系方式

- **邮箱**：[runhaozhao@nudt.edu.cn](mailto:runhaozhao@nudt.edu.cn)
- **GitHub Issues**：对于技术问题，请在 [GitHub 仓库](https://github.com/eduzrh/RegimeLNP/issues) 中创建 Issue。标签：`bug`、`enhancement`、`question`。

目标在 2-3 个工作日内回复。

---

## 📑 引用

如果本工作对您的研究或应用有所帮助，欢迎在相关工作中引用以下论文：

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

## 🔗 参考文献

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

## 🙏 致谢

以下开源项目和公共资源在本工作中被使用或参考。我们真诚地感谢他们的贡献：

[LNPDB](https://github.com/evancollins1/LNPDB)、[AGILE](https://github.com/bowang-lab/AGILE)、[PyTorch](https://github.com/pytorch/pytorch)、[RDKit](https://github.com/rdkit/rdkit)、[scikit-learn](https://github.com/scikit-learn/scikit-learn)、[XGBoost](https://github.com/dmlc/xgboost)、[LightGBM](https://github.com/microsoft/LightGBM)、[CatBoost](https://github.com/catboost/catboost)、[Mordred](https://github.com/mordred-descriptor/mordred)、[Transformers](https://github.com/huggingface/transformers)、[NumPy](https://github.com/numpy/numpy)、[Pandas](https://github.com/pandas-dev/pandas)、[SciPy](https://github.com/scipy/scipy)、[Matplotlib](https://github.com/matplotlib/matplotlib)。

---

本仓库对应论文 ***RegimeLNP: Lipid Nanoparticle Delivery Extrapolation Prediction via Functional-Unit and Latent Regime Modeling***（投稿于 *Engineering*）。
