# HuBMAP - Hacking the Human Vasculature: Microvascular Instance Segmentation via Swin-Base Transformers

**Group 16 — National Yang Ming Chiao Tung University** `314540033` Samuel Perez &nbsp;&nbsp;|&nbsp;&nbsp; `314540010` Imrose Batterywala  
`314561003` Basetti Sai Viswas &nbsp;&nbsp;|&nbsp;&nbsp; `314561005` Darius Lung  

<br>

> **📖 Comprehensive Project Report:** > For the complete architectural specifications, empirical baseline comparisons, and visual ablation studies, please refer to the [`vrdl_finalp_report.pdf`](./vrdl_finalp_report.pdf) located in the root of this repository.

## Overview
The automated delineation of micro-capillaries in histological imagery presents a complex computer vision challenge due to extreme morphological variance and dense spatial clustering. Standard multi-stage frameworks frequently suffer from bounding-box starvation and anchor-geometry mismatch when processing heterogeneous tissue matrices. 

This repository contains a High-Definition (1024x1024) instance segmentation pipeline natively built in PyTorch. By transitioning to an 88-million-parameter Swin-Base transformer, implementing zero-leakage K-Means spatial partitioning, and deploying a customized Region Proposal Network (RPN) engineered specifically for micro-geometry, this architecture successfully mitigates localized feature starvation. Evaluated on the strict mAP@0.60 threshold, the proposed methodology establishes a definitive baseline, achieving a **0.520 Private Leaderboard score**.

---

## The Primary Architecture (Native PyTorch)
The core pipeline executes an anchor-optimized Mask R-CNN paradigm powered by a hierarchical Swin-Base backbone.

### 1. Data Engineering & Spatial Rigor
* **K-Means Spatial Partitioning:** To eliminate spatial validation leakage, contiguous image tiles are clustered using a K-Means Knapsack algorithm based on physical slide coordinates, guaranteeing absolute validation purity.
* **Deterministic Ratio Sampling:** A custom RatioBatchSampler enforces a strict 3:5 batch ratio, ensuring mathematical balance between high-fidelity expert annotations (Dataset 1) and sparse, noisy regularizers (Dataset 2) during every training step.

### 2. High-Definition Segmentation
* **Micro-Anchor Geometry:** Default anchor generators suffer from box starvation on microcapillaries. The RPN was re-engineered with custom micro-scale anchors (16px, 32px, 64px) to natively bracket the biological footprint of vessels at the 1024x1024 scale.
* **Uncompressed RoI Align:** Masks are projected directly from uncompressed multi-scale feature pyramids, avoiding the interpolation artifacts standard 14x14 pooling operations cause on sub-pixel boundaries.

### 3. Density-Adaptive Inference
Standard Non-Maximum Suppression (NMS) aggressively deletes valid overlapping vessels inside dense tissue tufts. The pipeline incorporates a volumetric density scanner that dynamically shifts the suppression threshold:
* **Dense Fields (>150 predictions):** Relaxed to 0.30 IoU to preserve tangled micro-structures.
* **Moderate Fields (30–150 predictions):** Maintained at 0.40 IoU.
* **Sparse Fields (<30 predictions):** Tightened to 0.50 IoU to surgically eliminate background noise.

---

## Baseline Experiments & Ablation Studies
To isolate the representational bottlenecks of generalized frameworks in microvascular domains, three extensive experimental paradigms are preserved in the root directory. 

### `experiment1/` : YOLO26s-seg Baseline (Single-Stage)
* **Configuration:** Anchor-free single-stage architecture operating at 512x512.
* **Result:** **0.467 Private mAP**.
* **Diagnostics:** Exhibited a hard representational ceiling. While inference velocities were exceptionally high, the model indexed heavily on background tissue noise and suffered from low-resolution spatial constraints.

### `experiment2/` : Multi-Stage Hybrid Consensus
* **Configuration:** Dual-architecture offline pseudo-labeling engine at 1024x1024. A ConvNeXt-V2 UNet was trained to map glomerular topological hazards acting as a spatial prior. YOLO instance predictions were filtered via pixel-level bitwise boolean consensus. 
* **Result:** **0.419 Private mAP**.
* **Diagnostics:** While the pipeline effectively eliminated spatial hallucinations on the unannotated Dataset 3 array, confirmation bias and label smoothing outpaced the mathematical benefits of the expanded dataset, degrading generalized performance.

### `mmdet_experiment/` : Cascade Mask R-CNN (OpenMMLab)
* **Configuration:** Cascade Mask R-CNN operating at 1024x1024 leveraging sequentially stricter IoU thresholds (0.50, 0.60, 0.70).
* **Result:** **0.443 Private mAP**.
* **Diagnostics:** Failed due to severe proposal starvation. In dense biological clusters, adjacent vessels overlap. The strict thresholds misclassified these valid overlapping structures as redundant predictions, systematically suppressing accurate capillary proposals before the mask head could process them. 

---

## Leaderboard Summary

| Architecture | Spatial Resolution | Private mAP@0.60 |
| :--- | :--- | :---: |
| Hybrid Consensus (Exp 2) | 1024x1024 | 0.419 |
| Cascade Mask R-CNN (MMDet) | 1024x1024 | 0.443 |
| YOLO26s-seg Baseline (Exp 1) | 512x512 | 0.467 |
| **Proposed Swin-Base (Main)** | **1024x1024** | **0.520** |

---


## System Requirements & Execution

To prevent dependency conflicts between disparate computer vision frameworks (Ultralytics vs. OpenMMLab), the execution environments are strictly modular. 

### 1. The Primary Architecture (Swin-Base)
The main PyTorch pipeline requires a lightweight, standard environment. 

```bash
# 1. Initialize a clean environment
conda create -n hubmap_main python=3.10 -y
conda activate hubmap_main

# 2. Install core dependencies
pip install -r requirements.txt

# 3. Execute the primary training loop
python train.py --fold 0 --epochs 30 --img_size 1024 --batch_size 4 --accum_steps 2

```

### 2. Optional: MMDetection Cascade Baseline (Experiment 3)

OpenMMLab frameworks frequently suffer from PyTorch/MMCV versioning conflicts and NumPy C-ABI compilation errors. To reproduce the Cascade Mask R-CNN ablation study safely, do not install dependencies manually.

Execute the provided automated deployment script, which orchestrates a pristine Conda environment (`mmdet_prod`) with synchronous syntax patches:

```bash
# Execute the automated deployment pipeline
bash mmdet_experiment/setup_env.sh

# Activate the securely built environment
conda activate mmdet_prod

# Execute the MMDetection "Max" configuration
python mmdet_experiment/train.py \
    --config mmdet_experiment/configs/cascade_swin_base_max_fold0.py \
    --work-dir work_dirs/cascade_run_fold0_max

```

### 3. Optional: YOLO26s-seg Baseline (Experiment 1)
To safely evaluate the single-stage baseline without overriding the main pipeline's PyTorch versions:

```bash
conda create -n yolo_env python=3.10 -y
conda activate yolo_env

# Install PyTorch with explicit CUDA 12.1 support first, then Ultralytics
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
pip install ultralytics

# Execute the baseline extraction
python experiment1/train.py

```

### 4. Optional: Multi-Stage Hybrid Consensus (Experiment 2)

The offline pseudo-labeling pipeline (Experiment 2) utilizes the same `yolo_env` generated above but requires a strict, multi-phase sequential execution to prevent data leakage and guarantee consensus.

```bash
# Phase 0: Train the ConvNeXt-V2 UNet Spatial Priors (Pure FP32)
python experiment2/train_unet_phase0.py --fold 0
python experiment2/train_unet_phase0.py --fold 1

# Phase 1: Train the Base YOLO Feature Extractors (Mixed Ratio -> Expert Fine-Tuning)
python experiment2/train_yolo_stage1.py --fold 0
python experiment2/train_yolo_stage2.py --fold 0
# (Repeat for Fold 1)

# Phase 2: Generate Pseudo-Labels via the Three-Gate Subtraction Bridge
python experiment2/generate_pseudo_labels.py --fold 0
python experiment2/generate_pseudo_labels.py --fold 1

# Phase 3: Execute Bitwise Consensus and Synthesize Platinum Dataset 3
python experiment2/fuse_consensus_labels.py
python experiment2/src/build_final_dataset.py

# Terminal Execution: Train the ultimate submission model on the unified dataset
python experiment2/train_yolo_kd_300e.py

```
