# ELEMENT: Taming Visual Dominance in Composed Image Retrieval via Explicit Entanglement Mitigation and Estimation

This is the official repository for **ELEMENT**, a framework for Composed Image Retrieval (CIR) under Noisy Triplet Correspondence (NTC).

## Installation

### Clone the repository

```sh
git clone https://github.com/rainy-london/ELEMENT.git
cd ELEMENT
```

### Running Environment

| Component | Setting |
| --- | --- |
| GPU | Single NVIDIA A40 |
| Framework | PyTorch |
| Backbone | BLIP-2 |

## Data Preparation

### FashionIQ

Download FashionIQ following the instructions in the [official repository](https://github.com/XiaoxiaoGuo/fashion-iq).

Organize the images and annotations as follows:

```text
FashionIQ/
├── captions/
│   └── cap.{dress,shirt,toptee}.{train,val,test}.json
├── image_splits/
│   └── split.{dress,shirt,toptee}.{train,val,test}.json
├── dress/
│   └── <image_id>.jpg
├── shirt/
│   └── <image_id>.jpg
└── toptee/
    └── <image_id>.jpg
```

The braces denote separate category and split files. The three categories are trained jointly.

### CIRR

Download CIRR following the instructions in the [official repository](https://github.com/Cuberick-Orion/CIRR).

Organize the images and annotations as follows:

```text
CIRR/
├── captions/
│   └── cap.rc2.{train,val,test1}.json
├── image_splits/
│   └── split.rc2.{train,val,test1}.json
├── train/
│   ├── 0/
│   ├── 1/
│   └── ...
├── dev/
│   └── dev-<id>-img<index>.png
└── test1/
    └── test1-<id>-img<index>.png
```

## Training

The training settings reported in the paper are summarized below.

| Parameter | Setting |
| --- | --- |
| Input image resolution | 224 × 224 |
| Feature embedding dimension | 768 |
| Optimizer | AdamW |
| Batch size | 128 |
| Training epochs | 10 |
| Initial learning rate | 2e-5 |
| Learning rate schedule | Cosine annealing |
| Text graph attention heads | 4 |
| Context prototypes | 64 |
| Context Hard Negative (CHN) candidates | 8 |
| GMM threshold | 0.5 |
| Modification Focus Positive (MFP) threshold | 0.5 |
| Loss weights (alpha, beta) | 0.5, 0.5 |
| Robust mixing coefficient (omega) | 0.3 |
| Loss temperature | 0.07 |
| Training noise ratios | 0%, 20%, 50%, 80% |
| Main experiment seed | 1234 |

The BLIP-2 visual encoder is frozen, while the Q-Former and the proposed learnable components are optimized jointly. Textual scene graphs are parsed and cached before training.

Following TME, synthetic noise is introduced only into the training set. At each noise ratio, the selected triplets are divided into three disjoint groups of approximately equal size. Reference images, modification texts, and target images are randomly permuted within the first, second, and third groups, respectively, while the other two components remain unchanged.

Each run uses the checkpoint with the best validation score for evaluation.

## Inference Phase

### FashionIQ

Evaluate each category separately and report Recall@10 and Recall@50 for dress, shirt, and toptee. Average Recall@10 and Recall@50 across the three categories, respectively. FashionIQ Avg. is the equal-weight mean of all six category-level recall values.

### CIRR

Generate ranked gallery predictions and ranked subset predictions for each query in the test split. Submit both prediction files following the [official CIRR evaluation instructions](https://github.com/Cuberick-Orion/CIRR#test-split-evaluation).

Report Recall@1, Recall@5, Recall@10, and Recall@50 for the full gallery, together with subset Recall@1, Recall@2, and Recall@3. CIRR Avg. is the mean of Recall@5 and subset Recall@1.
