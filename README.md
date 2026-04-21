# PAIRMAP: A Unified Geometry-Aware Pairwise-Map Framework for Molecular Representation Learning

Official PyTorch implementation of **PAIRMAP**, a unified framework for molecular property prediction, quantum-property regression, and protein–ligand binding-affinity prediction through geometry-informed atom-pair embeddings.

## Highlights

PAIRMAP combines three synergistic innovations in a single E(3)-equivariant architecture:

1. **Geometric Pair Encoding (GPE)** — learnable radial and angular basis functions that adapt to task-specific geometric patterns during training, eliminating the need for fixed Gaussian RBFs or expensive 3D pretraining.
2. **Geometric Triangular Attention (GTA)** — a multi-head attention block that explicitly incorporates the *triangle inequality* and *cosine law* as differentiable, learnable biases, providing strong physical inductive biases for atom-triplet geometry.
3. **Hierarchical Pair Pooling (HPP)** — a chemically-motivated, multi-scale aggregation scheme that partitions atom pairs by interaction distance (`<2.0 Å` covalent / `2.0–4.0 Å` hydrogen-bond / `4.0–6.0 Å` medium-range / `≥6.0 Å` long-range) before global readout.

A single core implementation supports three task-specific variants:

| Variant            | Input                        | Geometric encoding                          | Use case                                  |
| ------------------ | ---------------------------- | ------------------------------------------- | ----------------------------------------- |
| `PAIRMAP-2D`       | 2D molecular graph (SMILES)  | Graph shortest-path distances, no angles    | Large-scale property screening            |
| `PAIRMAP-3D`       | 3D ligand conformation       | Full GPE pipeline with `d_cutoff = 8 Å`     | Quantum properties (QM7/8/9), 3D regression |
| `PAIRMAP-Complex`  | Protein–ligand complex       | Full GPE + axial-attention decomposition    | Binding-affinity prediction               |

The axial decomposition in `PAIRMAP-Complex` reduces triangular-attention complexity from `O((N_p·N_l)²)` to `O(N_p·N_l·max(N_p, N_l))` — roughly a **50× speed-up** for typical complexes (≈2000 protein atoms × ≈50 ligand atoms).

## Benchmark results

State-of-the-art on **20 benchmarks** *without* large-scale pretraining (numbers from the paper):

| Benchmark                                  | Metric             | PAIRMAP            |
| ------------------------------------------ | ------------------ | ------------------ |
| MoleculeNet — 9 classification tasks       | Mean ROC-AUC ↑     | **80.08 %**        |
| MoleculeNet — 6 regression tasks           | MAE / RMSE ↓       | SOTA on all 6      |
| QM8 (quantum)                              | MAE ↓              | **0.0110** (29.9 % improvement vs. Uni-Mol) |
| PDBBind v2016 → CASF-2016 (binding)        | RMSE / Pearson     | **1.140 kcal/mol** / **0.862** |
| ATOM3D LBA — sequence-identity ≤ 30 %      | RMSE ↓             | **1.308 kcal/mol** (lowest among all methods) |
| CASF-2016 re-docked (AutoDock Vina poses)  | RMSE / Pearson     | **1.32 kcal/mol** / **0.801** (7.1 % correlation drop vs. crystal) |

See *Tables 1–4* in the manuscript for the full per-task breakdown and baselines.

### Docking robustness

To assess robustness under realistic virtual-screening conditions where crystal structures are unavailable, PAIRMAP is evaluated on the **PDBbind-CrossDocked-Core** set — re-docked poses of the CASF-2016 core generated with AutoDock Vina. Performance degrades gracefully with docking quality:

| Pose RMSD vs. crystal | Pearson R |
| --------------------- | --------- |
| `< 1.0 Å`             | 0.839     |
| `1.0–2.0 Å`           | ~0.75     |
| `> 2.0 Å`             | 0.668     |

The 7.1 % relative drop in correlation between crystal and docked poses is comparable to OnionNet's 7.0 % degradation on its original training set, while substantially smaller than the gap between PAIRMAP and most baselines on crystal structures — confirming that learnable geometric encoding tolerates the structural noise inherent in computational docking workflows. Re-docked poses are released as the **PDBbind-CrossDocked-Core** dataset on Zenodo (https://zenodo.org/records/6859325).

---

## Repository layout

```
PAIRMAP/
├── configs/
│   └── config.yaml                # Central configuration (paths, model, training)
├── models/
│   ├── pairmap_model.py           # Top-level model (variant dispatch)
│   ├── pairmap_core.py            # Core pipeline: GPE → GTA → HPP → prediction
│   ├── equivariant_pair_layers.py # Learnable radial / angular basis functions (GPE)
│   ├── multiscale_attention.py    # Hierarchical Pair Pooling (HPP)
│   ├── axial_attention.py         # Axial attention for PAIRMAP-Complex
│   ├── isf.py                     # Interaction-aware scoring head
│   └── evoformer/                 # Triangular-attention primitives (GTA)
│       ├── triangle.py
│       ├── msa.py
│       ├── ops.py
│       ├── kernel.py
│       └── initializer.py
├── utils/
│   ├── data_fetch.py              # Dataset download & scaffold splitting
│   ├── dataset.py                 # PyTorch dataset / collate
│   ├── mol_graph_feature.py       # Atom / bond featurization
│   ├── atom_pair_typing.py        # Pair-type construction (legacy)
│   ├── new_atom_pair_typing.py    # Pair-type construction (PAIRMAP)
│   ├── nn_utils.py                # Weight init, helpers
│   ├── optim.py                   # RAdam optimizer
│   └── scaler.py                  # Target standardization
├── train.py                       # Training entry point
├── predict.py                     # Inference / evaluation
└── README.md
```

## Installation

PAIRMAP is developed and tested with Python 3.8 + PyTorch 1.12 on NVIDIA A100 GPUs.

```text
python=3.8
pytorch=1.12
rdkit
scikit-learn
xlrd
tqdm
pytorch-ignite
transformers==2.11.0
cupy-cuda113
deepchem
einops
pyyaml
wandb
apex
```

A minimal conda setup:

```bash
conda create -n pairmap python=3.8 -y
conda activate pairmap
conda install -c pytorch -c nvidia pytorch=1.12 cudatoolkit=11.3 -y
conda install -c conda-forge rdkit deepchem -y
pip install scikit-learn xlrd tqdm pytorch-ignite transformers==2.11.0 \
            cupy-cuda113 einops pyyaml wandb
# NVIDIA Apex (mixed precision)
git clone https://github.com/NVIDIA/apex && cd apex \
    && pip install -v --disable-pip-version-check --no-cache-dir ./
```

## Data preprocessing

The preprocessing pipeline performs scaffold splitting (Bemis–Murcko, 80:10:10, seed = 42) following the protocol of Uni-Mol and MOL-AE.

```bash
# Classification datasets (MoleculeNet)
python utils/data_fetch.py --dataset-type classification --task bbbp
python utils/data_fetch.py --dataset-type classification --task bace
python utils/data_fetch.py --dataset-type classification --task tox21
python utils/data_fetch.py --dataset-type classification --task sider
python utils/data_fetch.py --dataset-type classification --task hiv
python utils/data_fetch.py --dataset-type classification --task muv
python utils/data_fetch.py --dataset-type classification --task pcba
python utils/data_fetch.py --dataset-type classification --task clintox
python utils/data_fetch.py --dataset-type classification --task toxcast

# Regression datasets (MoleculeNet)
python utils/data_fetch.py --dataset-type regression --task esol
python utils/data_fetch.py --dataset-type regression --task freesolv
python utils/data_fetch.py --dataset-type regression --task lipo
python utils/data_fetch.py --dataset-type regression --task qm7
python utils/data_fetch.py --dataset-type regression --task qm8
python utils/data_fetch.py --dataset-type regression --task qm9
```

External datasets used in the paper:

* **MoleculeNet** — http://moleculenet.ai/
* **PDBBind v2016 (refined set)** — http://www.pdbbind.org.cn/
* **CASF-2016** — http://www.pdbbind.org.cn/casf.php
* **ATOM3D LBA** — https://www.atom3d.ai/
* **PDBbind-CrossDocked-Core** (re-docked CASF-2016 poses for the docking-robustness experiment) — https://zenodo.org/records/6859325

## Training

A single training command works for any task; the variant (2D / 3D / Complex) is determined by the dataset and the flags in `configs/config.yaml`.

```bash
# Single-GPU training with mixed precision (--mp)
python train.py --config configs/config.yaml --task bbbp --fold 0 --mp
python train.py --config configs/config.yaml --task esol --fold 0 --mp
python train.py --config configs/config.yaml --task qm8  --fold 0 --mp

# Distributed (multi-GPU) training
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch --nproc_per_node=2 \
    train.py --config configs/config.yaml --task esol --fold 0 --mp --distributed
```

### Switching variant / ablating components

`configs/config.yaml` exposes the three core innovations as independent toggles, which is useful for ablation studies (Table 5 of the paper):

```yaml
use_pairmap: True              # master switch (False → APAN baseline)
use_geometric_encoding: True   # innovation 1 (GPE)
use_geometric_triangular: True # innovation 2 (GTA)
use_hierarchical_pooling: True # innovation 3 (HPP)

use_3d_coords: True            # automatically enabled for QM7/8/9
use_distance: True             # use Euclidean (3D) vs. graph shortest-path (2D)
```

## Evaluation / inference

```bash
# Single-GPU evaluation
python predict.py --config configs/config.yaml --task esol --device cuda \
                  --checkpoint <path/to/ckpt.pt> --fold 0

# Distributed evaluation
python predict.py --config configs/config.yaml --task esol --device cuda \
                  --checkpoint <path/to/ckpt.pt> --fold 0 --distributed
```

Predictions are written to the directory given by `--pred-path` (default `predictions/`).

## Default hyperparameters

The defaults below reproduce the main-text results; see *Supplementary Table S1* for the complete sweep and Tree-Structured Parzen Estimator search ranges.

| Component                | Symbol           | Value     |
| ------------------------ | ---------------- | --------- |
| Atom feature dim         | `d_atom`         | 79        |
| Pair embedding dim       | `d_pair`         | 128       |
| Hidden dim               | `d_hidden`       | 300       |
| Attention heads          | `H`              | 8         |
| GTA layers               | `L`              | 3         |
| Learnable RBF centers    | `K_r`            | 32        |
| Learnable angular basis  | `K_a`            | 16        |
| HPP distance thresholds  | `D`              | {2.0, 4.0, 6.0} Å |
| Distance cutoff (3D / Complex) | `d_cutoff` | 8 Å       |
| Optimizer                | —                | RAdam     |
| Batch size               | —                | 32 (×10 grad accumulation) |
| Scheduler                | —                | Cosine annealing, 10-epoch warmup |
| Early stopping           | —                | 30 epochs without improvement (max 500) |

Mixed precision (`--mp`) is recommended on A100-class GPUs.
