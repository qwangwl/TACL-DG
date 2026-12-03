# TACL-DG

[English](README.md) | [简体中文](README_zh.md)

本项目提供论文 **Transferability-Aware Channel Learning for Exact-Budget Domain Generalization** 的 PyTorch 实现，用于固定通道预算下的跨被试 EEG 情绪识别。

## 方法概述

TACL-DG 研究如何在仅保留 K 个 EEG 通道的条件下，联合学习通道选择与情绪分类模型，使所选通道能够支持跨被试迁移。方法将通道的学习信号与源被试之间的迁移表现联系起来，并在稀疏分支的每次前向计算中严格保留 K 个通道。

方法包含三个部分：

- **固定预算通道选择**：为每个通道学习一个全局共享分数，通过 hard Top-K 得到恰好包含 K 个通道的掩码；反向传播使用基于 sigmoid 的直通估计器（STE）更新通道分数。
- **源域间元迁移**：每次迭代采样多个源被试，轮流在一个被试的 support 数据上更新预测网络，再在其余被试的 query 数据上计算迁移损失。通道分数由外层优化更新，同一次元迭代共享一张通道掩码。
- **迁移梯度协调**：使用多梯度下降算法（MGDA）计算各迁移目标梯度的最小范数凸组合，并将加权迁移损失与全通道 support 分类损失共同用于外层更新。

## 项目结构

```text
.
├── README.md
├── requirements.txt           # Python 依赖
├── tacl_dg.yaml               # 数据路径与默认实验配置
├── config.py                  # 命令行与 YAML 参数解析
├── cross_subject.py           # 跨被试 LOSO 实验入口
├── get_model_utils.py         # 模型、优化器和训练器构建
├── data_utils/                # 数据集分派、归一化与 DataLoader
├── datasets/                  # SEED、SEED-IV 和 DEAP 数据读取
├── models/
│   └── TACLDG.py              # 通道门控、预测网络与稀疏推理
├── trainers/
│   └── TACLDGTrainer.py       # 元迁移训练与 MGDA
└── utils/                     # 随机种子、评估与结果保存
```

## 数据集

实验采用留一被试交叉验证（Leave-One-Subject-Out，LOSO）：每折将一名被试作为目标被试，其余被试作为源域。

| 数据集 / 任务 | `--dataset_name` | 被试数 | 输入通道数 | 类别数 |
|---|---|---:|---:|---:|
| SEED | `seed_feature` | 15 | 62 | 3 |
| SEED-IV | `seediv_feature` | 15 | 62 | 4 |
| DEAP Arousal | `deap_a` | 32 | 32 | 2 |
| DEAP Valence | `deap_v` | 32 | 32 | 2 |

默认实验使用 SEED 和 SEED-IV 第 1 个 session 的 `de_LDS` 特征。DEAP 使用预处理后的 128 Hz 数据，并分别开展唤醒度（Arousal）和效价（Valence）二分类，评分大于等于 5 为高类。

## 环境与安装

需要 Python ≥ 3.10、PyTorch ≥ 2.0。其余依赖见 [requirements.txt](requirements.txt)。

根据本机 CUDA 环境安装对应的 PyTorch，然后在项目根目录执行：

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 配置数据路径

修改 [tacl_dg.yaml](tacl_dg.yaml) 中对应的数据路径：

```yaml
seed_feature_path: /path/to/SEED/ExtractedFeatures
seediv_feature_path: /path/to/SEED_IV/eeg_feature_smooth
deap_path: /path/to/DEAP
```

### 2. 运行跨被试实验

在项目根目录执行：

```bash
# SEED，默认使用 session 1
python cross_subject.py --dataset_name seed_feature

# SEED-IV，默认使用 session 1
python cross_subject.py --dataset_name seediv_feature

# DEAP 唤醒度二分类
python cross_subject.py --dataset_name deap_a

# DEAP 效价二分类
python cross_subject.py --dataset_name deap_v
```

每条命令运行对应任务的完整 LOSO 实验。

命令行参数可以覆盖 YAML 配置，例如：

```bash
# 直接指定数据路径
python cross_subject.py --dataset_name seed_feature --seed_feature_path /data/SEED/ExtractedFeatures

# 指定通道预算、随机种子和输出目录
python cross_subject.py --dataset_name seed_feature --num_selected_channels 12 --seed 21 --tmp_saved_path logs_seed21

# 查看全部参数
python cross_subject.py --help
```

