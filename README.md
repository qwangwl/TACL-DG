# TACL-DG

[English](README.md) | [简体中文](README_zh.md)


This repository provides the PyTorch implementation of **Transferability-Aware Channel Learning for Exact-Budget Domain Generalization** for cross-subject EEG emotion recognition under a fixed channel budget.

## Method Overview

TACL-DG jointly learns channel selection and an emotion classification model to support cross-subject transfer while retaining only K EEG channels. It learns channel scores from transfer performance across source subjects and retains exactly K channels in every forward pass of the sparse branch.

The method consists of three components:

- **Exact-budget channel selection**: A globally shared score is learned for each channel. Hard Top-K selection produces a mask containing exactly K channels, while a sigmoid-based straight-through estimator (STE) updates the channel scores during backpropagation.
- **Source-to-source meta-transfer**: Each iteration samples multiple source subjects. The prediction network is adapted on each subject's support data in turn, and the transfer loss is evaluated on the query data of the remaining subjects. Channel scores are updated by the outer optimization, and a single channel mask is shared throughout each meta-iteration.
- **Transfer gradient coordination**: The Multiple Gradient Descent Algorithm (MGDA) computes the minimum-norm convex combination of gradients from the transfer objectives. The weighted transfer loss and the full-channel support classification loss are then used together for the outer update.

## Project Structure

```text
.
├── README.md
├── requirements.txt           # Python dependencies
├── tacl_dg.yaml                # Data paths and default experiment settings
├── config.py                  # Command-line and YAML argument parsing
├── cross_subject.py           # Entry point for cross-subject LOSO experiments
├── get_model_utils.py         # Model, optimizer, and trainer initialization
├── data_utils/                # Dataset dispatch, normalization, and DataLoaders
├── datasets/                  # SEED, SEED-IV, and DEAP data readers
├── models/
│   └── TACLDG.py               # Channel gating, prediction network, and sparse inference
├── trainers/
│   └── TACLDGTrainer.py        # Meta-transfer training and MGDA
└── utils/                     # Random seeds, evaluation, and result saving
```

## Datasets

Experiments follow leave-one-subject-out (LOSO) cross-validation: in each fold, one subject is held out as the target subject, and the remaining subjects serve as source domains.

| Dataset / Task | `--dataset_name` | Subjects | Input Channels | Classes |
|---|---|---:|---:|---:|
| SEED | `seed_feature` | 15 | 62 | 3 |
| SEED-IV | `seediv_feature` | 15 | 62 | 4 |
| DEAP Arousal | `deap_a` | 32 | 32 | 2 |
| DEAP Valence | `deap_v` | 32 | 32 | 2 |

By default, experiments use the `de_LDS` features from session 1 of SEED and SEED-IV. For DEAP, the preprocessed 128 Hz data are used for separate binary arousal and valence classification tasks, with ratings greater than or equal to 5 assigned to the high class.

## Requirements and Installation

Python ≥ 3.10 and PyTorch ≥ 2.0 are required. See [requirements.txt](requirements.txt) for the remaining dependencies.

Install a PyTorch build compatible with your CUDA environment, then run the following command from the project root:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Configure Data Paths

Update the corresponding data paths in [tacl_dg.yaml](tacl_dg.yaml):

```yaml
seed_feature_path: /path/to/SEED/ExtractedFeatures
seediv_feature_path: /path/to/SEED_IV/eeg_feature_smooth
deap_path: /path/to/DEAP
```

### 2. Run Cross-Subject Experiments

Run the following commands from the project root:

```bash
# SEED, using session 1 by default
python cross_subject.py --dataset_name seed_feature

# SEED-IV, using session 1 by default
python cross_subject.py --dataset_name seediv_feature

# DEAP binary arousal classification
python cross_subject.py --dataset_name deap_a

# DEAP binary valence classification
python cross_subject.py --dataset_name deap_v
```

Each command runs the complete LOSO experiment for the specified task.

Command-line arguments can override the YAML configuration. For example:

```bash
# Specify the data path directly
python cross_subject.py --dataset_name seed_feature --seed_feature_path /data/SEED/ExtractedFeatures

# Specify the channel budget, random seed, and output directory
python cross_subject.py --dataset_name seed_feature --num_selected_channels 12 --seed 21 --tmp_saved_path logs_seed21

# View all available arguments
python cross_subject.py --help
```
