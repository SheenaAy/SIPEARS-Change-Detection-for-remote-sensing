# SIPEARS-Change-Detection-for-remote-sensing
Author: Shaheen Arif. Master of AI and Intelligent Systems - Atlas University, Turkey.
# Parameter-Efficient Vision Transformer with LoRA for Remote Sensing Building Change Detection

## Overview

Remote sensing building change detection from bi-temporal aerial imagery suffers heavily from seasonal appearance variations, illumination shifts, and phenological noise. Standard fully fine-tuned deep learning networks (such as Siamese U-Net) update millions of parameters and frequently misclassify seasonal variations (shadows, snow, crop growth) as structural building changes.

This repository implements a Parameter-Efficient Fine-Tuning (PEFT) framework that pairs a frozen Vision Transformer (ViT-Small) backbone with Low-Rank Adaptation (LoRA) adapters. By freezing over 95% of the backbone and training lightweight r=8 low-rank matrices alongside a specialized difference decoder head, our model effectively suppresses seasonal false alarms while achieving superior building change detection accuracy on benchmark satellite datasets like LEVIR-CD.

---

## Key Features & Technical Highlights

- **Parameter Efficiency**: Updates only 1.1M parameters (4.9% of total weights) compared to full fine-tuning (12.7M+ parameters), reducing memory overhead and preventing catastrophic forgetting.
- **Dynamic 256×256 Patch Extraction**: Automatically crops high-resolution 1024 \times 1024 aerial tiles into non-overlapping 256 \times 256 bi-temporal image pairs to maximize spatial training instances.
- **Geographic Spatial Block-Split**: Implements a strict 50% / 50% spatial block grid partition to eliminate data leakage between training and testing sets.
- **Hybrid BCE + Dice Loss**: Optimizes boundary alignment using a balanced loss function (lambda = 0.5 BCE + 0.5 Dice Loss) to tackle class imbalance in building changes.
- **Cosine Annealing Scheduling**: Smoothly decays learning rate from 10^{-4} down to 10^{-6} over 20 epochs for fast, stable convergence.
- **Automated Publication Visualizer**: Exports 5 publication-ready figures directly into `./plots/` for immediate inclusion in IEEE manuscripts.

---

## Methodologies & Model Architectures

This framework benchmarks three distinct architectures under identical experimental conditions:

| Architecture | Backbone | Adapter Type | Trainable Parameters | Trainable Ratio (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Siamese U-Net** | ResNet-18 | Full Fine-Tuning | 12,726,209 | 100.0% |
| **Frozen ViT (No LoRA)** | ViT-Small/16 | None (Head Only) | 516,737 | 2.3% |
| **Frozen ViT + LoRA (Proposed)** | ViT-Small/16 | LoRA (r=8, \alpha=16) | **1,106,561** | **4.9%** |

```
Bi-Temporal Input Pair (T1, T2) 
          │
          ├──> T1 ──> [ Frozen ViT-Small + LoRA Adapters ] ──> Feature Map F1 (256x256)
          └──> T2 ──> [ Frozen ViT-Small + LoRA Adapters ] ──> Feature Map F2 (256x256)
                                                                     │
                                                           Feature Absolute Difference
                                                                |F1 - F2|
                                                                     │
                                                       [ Conv Difference Head ]
                                                                     │
                                                        Binary Change Map (1x256x256)
```

---

## Repository Structure

```text
.
├── AdvAI_proj_v16.py            # Master training & visualizer pipeline script (v16)
├── checkpoints/                 # Saved model weights & experiment logs
│   ├── siamese_unet.pth         # Trained Siamese U-Net weights
│   ├── frozen_vit.pth           # Trained Frozen ViT weights
│   ├── vit_lora.pth             # Trained ViT + LoRA weights
│   └── experiment_results.json  # Comprehensive evaluation metric logs
├── plots/                       # Publication-ready figure output directory
│   ├── training_loss_curves.png # Epoch-by-epoch BCE+Dice loss & F1 curves
│   ├── qualitative_comparison_sample_1.png # 6-Panel prediction comparison maps
│   ├── pareto_efficiency.png    # Parameter count vs. Seasonal FAR Pareto curve
│   ├── spatial_block_split_grid.png # 2D spatial block-split validation map
│   └── cross_validation_boxplots.png # 10-iteration F1 and FAR boxplots
└── README.md                    # Repository documentation
```

---

## Environment Setup & Installation

### Prerequisites
- Python 3.10+
- PyTorch 2.0+ with CUDA support
- NVIDIA GPU with at least 8GB VRAM (Tested on NVIDIA T4 / P100 / A100)

### Quick Start

1. **Clone the Repository**:
   ```bash
   git clone <repository-url>
   cd vit-lora-change-detection
   ```

2. **Install Required Packages**:
   ```bash
   pip install torch torchvision timm peft pillow matplotlib tqdm pandas numpy
   ```

3. **Dataset Setup**:
   Download the **LEVIR-CD** dataset and place it under your dataset path with the following folder layout:
   ```text
   LEVIR-CD/
   ├── train/
   │   ├── A/        # Pre-change images (T1)
   │   ├── B/        # Post-change images (T2)
   │   └── label/    # Binary ground truth change masks
   ├── val/
   │   ├── A/
   │   ├── B/
   │   └── label/
   └── test/
       ├── A/
       ├── B/
       └── label/
   ```

---

## Training & Evaluation Execution

To run the complete 20-epoch training pipeline, model checkpointing, metric evaluation, and publication figure generation in a single command:

```bash
python AdvAI_proj_v16.py
```

### Key Training Parameters

Training hyperparameters can be customized inside `AdvAI_proj_v16.py` or passed via function call:

```python
results = train_and_save_pipeline(
    batch_size=16,         # Batch size per GPU step
    epochs=20,             # Number of training epochs per model
    lr=1e-4,               # Initial AdamW learning rate
    weight_decay=1e-2      # AdamW weight decay regularization
)
```

---

## Experimental Setup & Hyperparameters

- **Optimizer**: AdamW ($\beta_1 = 0.9, \beta_2 = 0.999$, weight decay $= 0.01$)
- **Learning Rate Schedule**: Cosine Annealing LR ($T_{max} = 20, \eta_{min} = 10^{-6}$)
- **Loss Function**: Combined BCE + Dice Loss ($\lambda = 0.5$)
- **Patch Resolution**: $256 \times 256$ pixels
- **LoRA Configuration**: Rank $r = 8$, Alpha $\alpha = 16$, Target Modules = `all-linear`, Dropout $= 0.1$
- **Mixed Precision**: PyTorch Automatic Mixed Precision (`torch.amp.autocast`)

---

## Metric Evaluation & Results Summary

Evaluation metrics measured on the geographically held-out test split:

| Methodology | Trainable Params | Trainable Pct (%) | General F1 ↑ | General IoU ↑ | Seasonal FAR ↓ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Siamese U-Net (ResNet18)** | 12,726,209 | 100.0% | 0.2206 | 0.1269 | 0.0708 |
| **Frozen ViT (No LoRA)** | 516,737 | 2.3% | 0.2758 | 0.1622 | **0.0579** |
| **Frozen ViT + LoRA (Proposed)** | **1,106,561** | **4.9%** | **0.4192** | **0.2667** | 0.0660 |

---

## Auto-Generated Publication Figures

Running `AdvAI_proj_v16.py` automatically produces and saves 5 figures in `./plots/`:

1. **`training_loss_curves.png`**: Dual-panel graphs showing training loss convergence (BCE + Dice) and validation F1 progression over 20 epochs.
2. **`qualitative_comparison_sample_1.png`**: Multi-panel visual comparison comparing predictions against ground-truth change masks.
3. **`pareto_efficiency.png`**: Scatter plot demonstrating parameter efficiency vs. seasonal false alarm suppression.
4. **`spatial_block_split_grid.png`**: 2D Geographic spatial block-split map proving zero train/test data leakage.
5. **`cross_validation_boxplots.png`**: Boxplots showing F1 and FAR score distributions across evaluation iterations.

---

## Citation & License

Generated for the ViT-Small LoRA Change Detection project targeting IEEE IGARSS / IEEE GRSL publication standards.
