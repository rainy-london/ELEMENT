<a id="top"></a>
<div align="center">
  <h1>ELEMENT: Taming Visual Dominance in Composed Image Retrieval via Explicit Entanglement Mitigation and Estimation</h1>
  <p>
    <a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"></a>
    <img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square" alt="Python">
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License"></a>
    <a href="https://github.com/rainy-london/ELEMENT"><img alt="stars" src="https://img.shields.io/github/stars/rainy-london/ELEMENT?style=social"></a>
  </p>
  <p>
    <b>Official Implementation:</b> A robust Composed Image Retrieval (CIR) framework designed to tame visual dominance under Noisy Triplet Correspondence (NTC) via explicit structural semantic priors, distribution-based metric disentanglement, and multi-objective adaptive learning.
  </p>
</div>

## 📌 Introduction
Welcome to the official repository for **ELEMENT** (*Explicit Entanglement Mitigation and Estimation Network*).

Real-world annotation uncertainty inevitably introduces **Noisy Triplet Correspondence (NTC)** in Composed Image Retrieval (CIR). Existing robust CIR approaches predominantly follow a global denoising paradigm and leave three visual-dominance challenges unresolved: **(C1)** *Modification Semantics Short-circuiting*, **(C2)** *Signal Entanglement in Metric Space* (confounding Context Hard Negatives and Modification Focus Positives), and **(C3)** *Optimization Conflict* between noise robustness and hard-sample discriminability. **ELEMENT** addresses these challenges systematically via Prior-based Structural Feature Enhancement (**PSFE**), Distribution-based Metric Disentanglement (**DMD**), and Multi-objective Adaptive Learning (**MAL**), achieving state-of-the-art performance across both noise-free and noisy benchmarks.

<div align="center">
<p align="center">
  <img src="assets/ELEMENT-Intro.png" alt="ELEMENT intro" width="900">

<strong>Figure 1.</strong> The three core challenges in CIR under Noisy Triplet Correspondence (NTC): <strong>(C1)</strong> Modification Semantics Short-circuiting, where strong visual cues bypass unstructured text instructions; <strong>(C2)</strong> Signal Entanglement in metric space induced by visual context interference; and <strong>(C3)</strong> Optimization Conflict between noise-sensitive discriminative learning and overly conservative robust learning.
</p>
</div>

[⬆ Back to top](#top)

## 📢 News
* **[2026-12]** 🚀 We release the core model modules (`PSFE`, `DMD`, `MAL`), BLIP-2 integration, dataset loaders with the NTC noise protocol, configurations, and evaluation script (`evaluate.py`) of ELEMENT!
* **[Release Note]** ⏳ The training entry script (`train.py`), pre-parsed Textual Scene Graph (TSG) caches, and pre-trained checkpoints will be publicly released upon paper acceptance.

[⬆ Back to top](#top)

## ✨ Key Features
Our framework introduces three collaborative modules built upon BLIP-2 (frozen EVA-ViT-G + trainable Q-Former) to address visual dominance under NTC:

* 🔍 **Prior-based Structural Feature Enhancement (PSFE)**: Parses unstructured modification texts into Textual Scene Graphs (TSGs), aggregates attribute and directional Active/Passive relation semantics via cascaded local/global GATs (`GAT_local` & `GAT_global`), and injects structured semantic units into the multimodal query through multi-head self-attention (`MHSA`).
* 🔗 **Distribution-based Metric Disentanglement (DMD)**: Models visual background distributions over a learnable context prototype bank (`C`), filters noisy triplets via epoch-level two-component GMM Triplet Credibility Assessment (`TCA`), and mines Context Hard Negatives (`CHNs`) and Modification Focus Positives (`MFPs`) using KL divergence over a detached similarity distribution memory (`M`). *DMD is used only during training and completely discarded at inference for zero latency overhead.*
* 🧩 **Multi-objective Adaptive Learning (MAL)**: Unifies negative-oriented Robust Contrastive Learning (`L_robust`), synthetic-negative Robust Centroid Triplet Loss (`L_hard`) on clean triplets, and MFP-gated Semantic Alignment Loss (`L_align`) via a learnable Visual Difference Projector (`Psi`).
* 🏆 **SOTA Performance**: Consistently outperforms strong robust CIR baselines (e.g., RCL, RDE, TME) on both **FashionIQ** and **CIRR** across 0%, 20%, 50%, and 80% NTC noise ratios.

[⬆ Back to top](#top)

## 🏗️ Architecture

<p align="center">
  <img src="assets/ELEMENT-Framework.png" alt="ELEMENT architecture" width="900">
  <figcaption><strong>Figure 2.</strong> Overview of the ELEMENT framework. It consists of (a) Prior-based Structural Feature Enhancement (PSFE), (b) Distribution-based Metric Disentanglement (DMD), and (c) Multi-objective Adaptive Learning (MAL).</figcaption>
</p>

[⬆ Back to top](#top)

## 📊 Experiment Results

ELEMENT consistently outperforms existing CIR and noisy-correspondence baselines across both fashion-domain (**FashionIQ**) and open-domain (**CIRR**) benchmarks under 0%, 20%, 50%, and 80% NTC noise.

### 1. FashionIQ Dataset
*(Validation split `original-split`, evaluated using Recall@10 and Recall@50, %)*

| Noise ($\sigma$) | Method | Dress R@10 | Dress R@50 | Shirt R@10 | Shirt R@50 | Toptee R@10 | Toptee R@50 | Avg R@10 | Avg R@50 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | RCL (TPAMI'23) | 48.79 | 72.68 | 55.89 | 73.90 | 56.91 | 77.41 | 53.86 | 74.66 |
| 0% | TME (CVPR'25) | 49.73 | 71.69 | 56.43 | 74.44 | 59.31 | 78.94 | 55.15 | 75.02 |
| 0% | **ELEMENT (Ours)** | **51.26** | **73.82** | **57.11** | **75.56** | **59.76** | **79.09** | **56.04** | **76.16** |
| 20% | RCL (TPAMI'23) | 47.05 | 70.65 | 53.14 | 71.74 | 55.28 | 75.62 | 51.82 | 72.67 |
| 20% | TME (CVPR'25) | 49.03 | 70.35 | 55.84 | 73.16 | 57.22 | 78.23 | 54.03 | 73.91 |
| 20% | **ELEMENT (Ours)** | **50.42** | **72.68** | **56.23** | **74.97** | **58.75** | **78.48** | **55.13** | **75.38** |
| 50% | RCL (TPAMI'23) | 43.68 | 66.44 | 50.74 | 69.19 | 52.63 | 73.84 | 49.01 | 69.82 |
| 50% | TME (CVPR'25) | 46.26 | 68.27 | 53.09 | 71.88 | 55.07 | 76.59 | 51.47 | 72.25 |
| 50% | **ELEMENT (Ours)** | **48.19** | **70.65** | **54.55** | **73.26** | **57.12** | **77.57** | **53.29** | **73.83** |
| 80% | RCL (TPAMI'23) | 38.82 | 60.54 | 45.44 | 64.38 | 47.42 | 68.38 | 43.89 | 64.43 |
| 80% | TME (CVPR'25) | 41.45 | 64.35 | 47.30 | 68.20 | 51.25 | 73.23 | 46.67 | 68.60 |
| 80% | **ELEMENT (Ours)** | **42.98** | **65.92** | **51.01** | **70.07** | **54.26** | **74.22** | **49.42** | **70.07** |

### 2. CIRR Dataset
*(Test split `test1`, evaluated using R@k, R_sub@k, and Avg = (R@5 + R_sub@1) / 2, %)*

| Noise ($\sigma$) | Method | R@1 | R@5 | R@10 | R@50 | R_sub@1 | R_sub@2 | R_sub@3 | Avg |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | RCL (TPAMI'23) | 53.16 | 82.41 | 90.12 | 98.34 | 79.57 | 92.02 | 96.87 | 80.99 |
| 0% | TME (CVPR'25) | 53.42 | 82.99 | 90.24 | 98.15 | 81.04 | 92.58 | 96.94 | 82.01 |
| 0% | **ELEMENT (Ours)** | **53.92** | **83.16** | **90.63** | **98.37** | **81.43** | **92.75** | **97.16** | **82.30** |
| 20% | RCL (TPAMI'23) | 50.43 | 81.11 | 88.82 | 96.68 | 77.52 | 90.80 | 95.71 | 79.31 |
| 20% | TME (CVPR'25) | 51.35 | 81.01 | 88.53 | 97.81 | 78.46 | 91.25 | 96.39 | 79.74 |
| 20% | **ELEMENT (Ours)** | **52.66** | **82.27** | **90.00** | **98.12** | **78.71** | **91.72** | **96.75** | **80.49** |
| 50% | RCL (TPAMI'23) | 48.58 | 77.45 | 85.93 | 94.70 | 75.60 | 89.28 | 94.80 | 76.52 |
| 50% | TME (CVPR'25) | 48.48 | 78.94 | 87.28 | 96.99 | 76.48 | 90.07 | 95.83 | 77.71 |
| 50% | **ELEMENT (Ours)** | **51.48** | **80.22** | **88.78** | **97.78** | **77.11** | **90.59** | **96.58** | **78.67** |
| 80% | RCL (TPAMI'23) | 44.94 | 74.43 | 82.99 | 92.31 | 71.93 | 86.84 | 92.96 | 73.18 |
| 80% | TME (CVPR'25) | 46.31 | 75.78 | 84.89 | 95.83 | 73.37 | 88.02 | 94.89 | 74.58 |
| 80% | **ELEMENT (Ours)** | **47.94** | **77.63** | **86.81** | **96.26** | **74.86** | **89.28** | **95.58** | **76.25** |

[⬆ Back to top](#top)


---

## 📑 Table of Contents

- [📌 Introduction](#-introduction)
- [📢 News](#-news)
- [✨ Key Features](#-key-features)
- [🏗️ Architecture](#️-architecture)
- [📊 Experiment Results](#-experiment-results)
- [📂 Repository Structure](#-repository-structure)
- [🚀 Installation](#-installation)
- [📂 Data Preparation](#-data-preparation)
  - [FashionIQ](#fashioniq)
  - [CIRR](#cirr)
  - [Textual Scene Graphs (TSGs)](#textual-scene-graphs-tsgs)
- [🏃‍♂️ Quick Start](#️-quick-start)
  - [1. Training Configuration & Protocol](#1-training-configuration--protocol)
  - [2. Evaluation on FashionIQ & CIRR](#2-evaluation-on-fashioniq--cirr)
- [🤝 Acknowledgements](#-acknowledgements)
- [✉️ Contact](#️-contact)
- [🫡 Support & Contributing](#-support--contributing)

---

## 📂 Repository Structure
Our codebase is organized modularly on top of LAVIS / BLIP-2. Here is an overview of the released files:

```text
ELEMENT/
├── assets/
│   ├── ELEMENT-Intro.png                      # Motivation & 3 challenges diagram
│   └── ELEMENT-Framework.png                  # Overall architecture diagram
├── configs/
│   ├── fashioniq.yaml                         # FashionIQ hyperparameters (Sec. IV-A.3)
│   └── cirr.yaml                              # CIRR hyperparameters (Sec. IV-A.3)
├── lavis/
│   └── models/blip2_models/
│       ├── blip2.py                           # BLIP-2 base (configurable BERT_MODEL_PATH)
│       ├── Qformer.py                         # Q-Former BERT implementation
│       ├── blip2_cir.py                       # Blip2QformerCir integrating PSFE, DMD, MAL
│       ├── psfe_module.py                     # Module 1: PSFE (GAT_local, GAT_global, MHSA)
│       ├── dmd_module.py                      # Module 2: DMD (Prototypes, Memory M, GMM, CHN/MFP)
│       ├── mal_losses.py                      # Module 3: MAL (L_robust, L_hard, L_align)
│       └── difference_projector.py            # Learnable Visual Difference Projector (Psi)
├── datasets.py                                # FashionIQ & CIRR loaders + NTC noise protocol
├── data_utils.py                              # TargetPad / SquarePad image transforms
├── evaluate.py                                # FashionIQ & CIRR validation / test1 submission
├── utils.py                                   # Logging, seeding, config & JSON utilities
├── requirements.txt                           # Python dependencies
├── LICENSE                                    # MIT License
└── README.md                                  # Documentation
```

*(Note: `train.py`, pre-parsed TSG `.pkl` caches, and trained checkpoints will be added upon paper acceptance.)*

## 🚀 Installation

**1. Clone the repository**
```bash
git clone https://github.com/rainy-london/ELEMENT.git
cd ELEMENT
```

**2. Setup Environment**
We recommend using Conda to manage your environment (tested on Single NVIDIA A40 48G, Python 3.10+, PyTorch 2.x):

```bash
conda create -n element python=3.10 -y
conda activate element

# Install PyTorch matching your CUDA version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install project dependencies
pip install -r requirements.txt
```

BLIP-2 (`pretrain`) and EVA-ViT-G weights are downloaded automatically by LAVIS on first run. For offline servers, download `bert-base-uncased` locally and set `export BERT_MODEL_PATH=/path/to/bert-base-uncased`.

## 📂 Data Preparation

ELEMENT is evaluated on **FashionIQ** and **CIRR**. Please download the datasets from their official sources and arrange them as follows.

#### FashionIQ

Download the FashionIQ dataset following the instructions in the [official repository](https://github.com/XiaoxiaoGuo/fashion-iq).

After downloading the dataset, ensure that the folder structure matches the following:

```text
├── FashionIQ
│   ├── captions
│   │   ├── cap.dress.[train | val | test].json
│   │   ├── cap.toptee.[train | val | test].json
│   │   ├── cap.shirt.[train | val | test].json
│   ├── image_splits
│   │   ├── split.dress.[train | val | test].json
│   │   ├── split.toptee.[train | val | test].json
│   │   ├── split.shirt.[train | val | test].json
│   ├── resized_image          # or dress/, shirt/, toptee/ directly under FashionIQ/
│   │   ├── dress/
│   │   │   └── [B000ALGQSY.jpg | ...]
│   │   ├── shirt/
│   │   │   └── [B00006M009.jpg | ...]
│   │   └── toptee/
│   │       └── [B0000DZQD6.jpg | ...]
```

#### CIRR

Download the CIRR dataset following the instructions in the [official repository](https://github.com/Cuberick-Orion/CIRR).

After downloading the dataset, ensure that the folder structure matches the following:

```text
├── CIRR
│   ├── train
│   │   └── [0 | 1 | 2 | ...]
│   │       └── [train-10108-0-img0.png | train-10108-0-img1.png | ...]
│   ├── dev
│   │   └── [dev-0-0-img0.png | dev-0-0-img1.png | ...]
│   ├── test1
│   │   └── [test1-0-0-img0.png | test1-0-0-img1.png | ...]
│   ├── captions
│   │   └── cap.rc2.[train | val | test1].json
│   └── image_splits
│       └── split.rc2.[train | val | test1].json
```

#### Textual Scene Graphs (TSGs)

PSFE consumes offline-parsed Textual Scene Graphs cached as a Python pickle dictionary mapping each modification text to its entities, attributes, and directed relations:

```python
{
    "<modification_text>": {
        "entities": [
            {"head": "dog", "attributes": {"small", "brown"}},
            {"head": "beach", "attributes": set()},
        ],
        "relations": [
            {"subject": 0, "relation": "on", "object": 1},
        ],
    }
}
```

Pre-parsed TSG files (`fashion_iq_scene_graphs.pkl`, `cirr_scene_graphs.pkl`) will be released upon acceptance.

## 🏃‍♂️ Quick Start

### 1. Training Configuration & Protocol

Default training hyperparameters are provided in `configs/fashioniq.yaml` and `configs/cirr.yaml`:

| Parameter | Setting |
| --- | --- |
| Backbone | BLIP-2 `pretrain` (frozen EVA-ViT-G + trainable Q-Former) |
| Input image resolution | 224 × 224 (`TargetPad`, ratio 1.25) |
| Feature dimension | 768 (Q-Former) / 256 (projection) |
| Optimizer & schedule | AdamW (`lr = 2e-5`, `weight_decay = 0.05`) + Cosine annealing |
| Batch size / Epochs | 128 / 10 |
| PSFE MHSA heads | 4 |
| Context prototypes ($Z$) / CHN top-$K$ | 64 / 8 |
| Context temperature ($\tau_{ctx}$) | 0.1 |
| GMM / MFP thresholds ($\delta_{gmm}, \delta_{mfp}$) | 0.5 / 0.5 |
| Loss weights ($\alpha, \beta$) & mixing ($\omega$) | 0.5, 0.5 & 0.3 |
| Retrieval temperature ($\tau$) & margin ($\gamma$) | 0.07 & 0.2 |
| Training noise ratios ($\sigma$) | 0%, 20%, 50%, 80% |

Following TME, synthetic NTC noise is injected strictly into the training split via `inject_ntc_noise()` in `datasets.py` by partitioning sampled noisy triplets into three disjoint groups and independently permuting reference images, modification texts, and target images. The complete training runner (`train.py`) will be released upon paper acceptance.

### 2. Evaluation on FashionIQ & CIRR

**FashionIQ Validation (`original-split`):**
```bash
python evaluate.py \
    --dataset fashioniq \
    --data_path "path/to/FashionIQ" \
    --checkpoint "path/to/best_model.pt" \
    --scene_graph_path "path/to/fashion_iq_scene_graphs.pkl"
```

**CIRR Validation & Test1 Submission:**
To evaluate on CIRR `val` or generate ranked prediction JSON files for uploading to the [CIRR Evaluation Server](https://cirr.cecs.anu.edu.au/):
```bash
# CIRR validation split
python evaluate.py \
    --dataset cirr \
    --data_path "path/to/CIRR" \
    --checkpoint "path/to/best_model.pt" \
    --scene_graph_path "path/to/cirr_scene_graphs.pkl" \
    --split val

# CIRR test1 submission export
python evaluate.py \
    --dataset cirr \
    --data_path "path/to/CIRR" \
    --checkpoint "path/to/best_model.pt" \
    --scene_graph_path "path/to/cirr_scene_graphs.pkl" \
    --split test1 \
    --output_dir ./outputs/cirr_submission
```

## 🤝 Acknowledgements

This codebase builds upon [Salesforce LAVIS / BLIP-2](https://github.com/salesforce/LAVIS), [SPRC](https://github.com/chunmeifeng/SPRC), [TME](https://openaccess.thecvf.com/content/CVPR2025/html/Li_TME_CVPR_2025_paper.html), and [FACTUAL](https://github.com/zhuang-li/FACTUAL). We express our sincere gratitude to the open-source community for their contributions.

## ✉️ Contact

If you have any questions, feel free to [open an issue](https://github.com/rainy-london/ELEMENT/issues) or reach out to us at:
`contact.yulun@gmail.com` ☺️

## 🫡 Support & Contributing

We welcome all forms of contributions! If you have any questions, ideas, or find a bug, please feel free to:

- Open an [Issue](https://github.com/rainy-london/ELEMENT/issues) for discussions or bug reports.
- Submit a [Pull Request](https://github.com/rainy-london/ELEMENT/pulls) to improve the codebase.

[⬆ Back to top](#top)

<div align="center">
  <img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="500" alt="Divider">

  <br><br>

  <a href="https://github.com/rainy-london/ELEMENT">
    <img src="https://img.shields.io/badge/⭐_Star_US-000000?style=for-the-badge&logo=github&logoColor=00D9FF" alt="Star">
  </a>
  <a href="https://github.com/rainy-london/ELEMENT/issues">
    <img src="https://img.shields.io/badge/🐛_Report_Issues-000000?style=for-the-badge&logo=github&logoColor=FF6B6B" alt="Issues">
  </a>
  <a href="https://github.com/rainy-london/ELEMENT/pulls">
    <img src="https://img.shields.io/badge/🧐_Pull_Requests-000000?style=for-the-badge&logo=github&logoColor=4ECDC4" alt="Pull Request">
  </a>

  <br><br>
  <a href="https://github.com/rainy-london/ELEMENT">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=00D9FF&center=true&vCenter=true&width=500&lines=Thank+you+for+visiting+ELEMENT!;Looking+forward+to+your+attention!" alt="Typing SVG">
  </a>
</div>
