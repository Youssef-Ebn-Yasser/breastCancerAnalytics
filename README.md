# Breast Cancer Ultrasound Analytics: Quality-Aware Adaptive Enhancement & Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![Modality](https://img.shields.io/badge/Modality-Breast%20Ultrasound-purple.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible, patient-leak-free, **100% mask-free** three-stage pipeline for **quality-aware adaptive breast ultrasound image enhancement and classification** across three public clinical datasets (`BUSI`, `BUS_UC`, and `BUS-BRA`).

Instead of applying a single blind filter (such as global CLAHE) to every scan, an interpretable **Decision Tree agent** inspects four no-reference image quality indicators (`speckle`, `contrast_deficit`, `blur`, `dynamic_range_deficit`) and selects the most suitable enhancement action (`A0`–`A5`). A **Quality-Guided Safety Verification** gate (`E6`) checks structural and noise preservation after enhancement (`SSIM ≥ 0.78`, `PSNR ≥ 19.0 dB`, `ΔQ ≥ 0`, `Δspeckle ≤ 0.10`) and automatically rolls back unsafe enhancements to the original scan (`A0`).

---

## Architecture Overview

```mermaid
flowchart TD
    D["Breast Ultrasound Cohorts<br>BUSI · BUS_UC · BUS-BRA<br>(70/15/15 Patient-Level Split)"] --> S1["Stage 1: DL Benchmarking<br>EfficientNetV2 · ConvNeXt · Swin-T<br>Select Best Classifier by AUC"]
    D --> S2["Stage 2: Adaptive Enhancement Agent<br>4 Mask-Free IQA Features → Evaluate A0–A5<br>Train Interpretable Decision Tree (train+val)<br>Safety PSNR Sweep (18–22 dB)"]
    S1 --> S3["Stage 3: Integration & Ablation (E1–E6)<br>Exact Stage 1 Checkpoint Reuse<br>Quality-Guided Safety Verification Gate (E6)"]
    S2 --> S3
    S3 --> EV["Evaluation & XAI Suite<br>95% Bootstrap CIs · McNemar & DeLong Tests<br>Latency (FPS) · 300-DPI Grad-CAM · External Validation"]
```

---

## Ultrasound Datasets

All experiments use **three public breast ultrasound cohorts** (`3,466` scans total) with strict **patient-level stratified splitting** (`70%` train / `15%` val / `15%` test, `seed = 42`) verified to have **zero leaked patient groups**:

| Dataset | Scans | Unique Patients | Classes | Kaggle Source |
| :--- | ---: | ---: | :--- | :--- |
| **BUSI** | 780 | 780 | 3 (`normal`: 133, `benign`: 437, `malignant`: 210) | `aryashah2k/breast-ultrasound-images-dataset` |
| **BUS_UC** | 811 | 811 | 2 (`benign`: 358, `malignant`: 453) | `orvile/bus-uc-breast-ultrasound` |
| **BUS-BRA** | 1,875 | 1,064 | 2 (`benign`: 1,268, `malignant`: 607) | `orvile/bus-bra-a-breast-ultrasound-dataset` |

> **Mask-Free Online Guarantee:** Lesion masks are **never** used as input to the Decision Tree, reward formula, safety gate, or classifiers. They are used **strictly offline** during evaluation to compute Contrast-to-Noise Ratio (CNR) and lesion ROI preservation metrics.

---

## Pipeline Stages

### Stage 1 — Deep Learning Benchmarking (`Step_1_DL_Benchmarking/`)
- Benchmarks **EfficientNetV2**, **ConvNeXt**, and **Swin Transformer** on original scans resized to `224 × 224` (grayscale replicated to 3 channels).
- Enforces **patient-level group stratification** (`extract_patient_id()` groups multi-view `BUS-BRA` scans such as `bus_0551-l/-r/-s` under `bus_0551`) and writes `split_leakage_audit.json`.
- Saves per-model random seeds inside `.pt` checkpoints so Stage 3 `E1` matches Stage 1 identically.

### Stage 2 — Adaptive Enhancement Agent (`Step_2_Adaptive_Enhancement_Agent/`)
- **4 Mask-Free IQA Features:** `speckle`, `contrast_deficit` (`local_contrast_max_ref = 0.12`), `blur`, and `dynamic_range_deficit`.
- **6 Candidate Actions (`A0`–`A5`):**
  - `A0`: No Enhancement (preserve original)
  - `A1`: Bilateral Filter (speckle reduction)
  - `A2`: CLAHE (local contrast enhancement)
  - `A3`: Adaptive Gamma Correction (dynamic range / luminance)
  - `A4`: Unsharp Masking (edge & blur sharpening)
  - `A5`: SRAD Filter (speckle-reducing anisotropic diffusion)
- Trains an interpretable **Decision Tree** on `train + val` splits and evaluates independently on held-out `test` images.
- Implements **Quality-Guided Safety Verification (`E6`)** (`safety_ssim_min = 0.78`, `safety_psnr_min = 19.0 dB`, `safety_max_speckle_increase = 0.10`, `safety_min_quality_gain = 0.0`) with automatic rollback to `A0` and exports **`safety_psnr_sweep.csv`** across `18 / 19 / 20 / 22 dB`.
- Exports clinical preservation metrics, safety rollback breakdowns, action distributions, and per-step latency (`iqa_ms`, `tree_ms`, `enhance_ms`, `safety_ms`).

### Stage 3 — Integration, Ablation, XAI & External Validation (`Step_3_Integration_Ablation/`)
- Runs the controlled **6-experiment ablation study (`E1`–`E6`)**, reusing the exact Stage 1 checkpoint for `E1`, `E3`, and `E6`:
  - `E1`: Original Train → Original Test *(baseline)*
  - `E2`: Fixed Enhancement (`A2` CLAHE) Train → Fixed Test
  - `E3`: Original Train → Agent Test *(mask-free inference)*
  - `E4`: Agent Train → Original Test
  - `E5`: Agent Train → Agent Test *(full integrated pipeline)*
  - `E6`: Original Train → Safety-Verified Agent Test *(proposed method)*
- Computes **2,000-resample stratified 95% bootstrap CIs**, **McNemar's test** (exact + continuity-corrected), **DeLong's test**, and **paired bootstrap AUC tests**.
- Generates **300-DPI qualitative enhancement grids** and **multi-backbone Grad-CAM heatmaps** (`generate_figures.py`).
- Includes **`cross_dataset_eval.py`** for external validation across compatible 2-class cohorts (`BUS_UC ↔ BUS-BRA`).

---

## Verified Results Summary (`E1`–`E6`, `seed = 42`, Zero Leakage)

### In-Domain Ablation Across 3 Public Ultrasound Cohorts

| Cohort (Backbone) | `E1` (Original) | `E2` (Fixed CLAHE) | `E3` (Agent Test) | `E5` (Agent Full) | `E6` (Safety Agent) | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **BUSI** (`Swin-T`, 117 test) | 92.31% / 0.9932 | 91.45% / 0.9754 | 93.16% / 0.9917 | 89.74% / 0.9930 | **94.87% / 0.9973** | **`E6`** wins all metrics (`+2.56%` vs `E1`; `E6 vs E2` AUC **`p = 0.014`**) |
| **BUS_UC** (`ConvNeXt`, 122 test) | 83.61% / 0.9006 | 75.41% / 0.8625 | 84.43% / 0.8935 | 77.05% / 0.8453 | **85.25% / 0.9080** | **`E6`** wins all metrics (`+1.64%` vs `E1` w/ 0 regressions; **`+9.84%` vs `E2`, `p = 0.0075`**) |
| **BUS-BRA** (`ConvNeXt`, 281 test) | 83.27% / 0.9068 | 82.92% / 0.8781 | 82.21% / 0.9081 | **86.48%** / 0.9044 | 82.92% / **0.9095** | **`E5`** wins Acc (`+3.20%` vs `E1`) & F1 (`0.7765`); **`E6`** wins AUC (`0.9095`, `p = 0.0676` vs `E2`) |

*(Format: `Accuracy / ROC-AUC`)*

**Safety Gate (`E6`, `PSNR ≥ 19.0 dB`) & Efficiency:**
- Selective acceptance rate: **`49.2%`–`59.2%`** (`BUSI`: `54.95%`, `BUS_UC`: `49.17%`, `BUS-BRA`: `59.22%`) with Lesion ROI SSIM **`0.928`–`0.955`**.
- End-to-end GPU latency: **`37.6`–`99.4 ms/img`** (`10.1`–`26.6 FPS`).

### Cross-Dataset External Validation (Zero-Shot Transfer Across 3 Cohorts)

Evaluated without retraining across **3,980** unseen external scans (`BUSI` evaluated on its 647 `benign` + `malignant` lesion scans for 2-class compatibility):

| Source → Target (`n`) | `E1` (Original) | `E3` (Agent) | `E6` (Safety Agent) | `E6` vs `E1` |
| :--- | :---: | :---: | :---: | :--- |
| **BUS-BRA → BUSI (B/M)** (`647`) | 77.74% / 0.7061 / 0.8809 | **79.91%** / 0.7186 / 0.8756 | **79.44% / 0.7188 / 0.8843** | `+1.70%` Acc, `+0.0127` F1, `+0.0034` AUC |
| **BUS-BRA → BUS_UC** (`811`) | 68.93% / 0.7212 / 0.7564 | 68.31% / 0.7056 / 0.7514 | **69.54% / 0.7265 / 0.7618** | `+0.62%` Acc, `+0.0052` F1, `+0.0054` AUC |
| **BUS_UC → BUSI (B/M)** (`647`) | 59.66% / 0.5714 / **0.7436** | **62.91% / 0.5848** / 0.7281 | **61.36% / 0.5763** / 0.7287 | `+1.70%` Acc, `+0.0048` F1 |
| **BUS_UC → BUS-BRA** (`1,875`) | 53.81% / 0.5442 / **0.6986** | **56.64% / 0.5560** / 0.6950 | **55.36% / 0.5488** / 0.6911 | `+1.55%` Acc, `+0.0046` F1 |

*(Format: `Accuracy / F1-score / ROC-AUC` — **`E6`** improves Accuracy and F1 over `E1` in **4/4** external transfers.)*

---

## Repository Structure

```text
breastCancerAnalytics/
├── .gitignore
├── LICENSE
├── README.md
├── common/
│   ├── __init__.py
│   └── iqa_metrics.py                  # Shared physical IQA metrics (SSIM, PSNR, CNR, speckle, ENL)
├── Step_1_DL_Benchmarking/
│   ├── __init__.py
│   ├── config.py                       # Stage 1 hyperparameters & paths
│   ├── dataset.py                      # Scanner, patient-level splitting, leak audit, DataLoaders
│   ├── metrics.py                      # Accuracy, Precision, Sensitivity, Specificity, F1, AUC
│   ├── models.py                       # EfficientNetV2, ConvNeXt, Swin-T factory
│   └── train_benchmark.py              # Stage 1 training & best-model selection
├── Step_2_Adaptive_Enhancement_Agent/
│   ├── __init__.py
│   ├── config.py                       # Stage 2 IQA bounds, actions, safety thresholds, DT params
│   ├── iqa_features.py                 # 4 mask-free features + offline clinical preservation metrics
│   ├── enhancements.py                 # A0–A5 enhancement operators
│   ├── generate_agent_dataset.py       # Offline oracle dataset & action distribution builder
│   ├── train_decision_tree.py          # Decision Tree training & rule export
│   ├── agent_pipeline.py               # Mask-free online inference, safety gate & latency timer
│   └── evaluate_agent.py               # Independent test evaluation, PSNR sweep & preservation reports
└── Step_3_Integration_Ablation/
    ├── __init__.py
    ├── config.py                       # E1–E6 experiment definitions & shared settings
    ├── integrated_framework.py         # End-to-end mask-free Agent + Classifier wrapper
    ├── ablation_study.py               # Controlled E1–E6 runner with Stage 1 ckpt reuse
    ├── statistical_analysis.py         # Bootstrap CIs, McNemar, DeLong & paired AUC tests
    ├── generate_figures.py             # 300-DPI qualitative enhancement & Grad-CAM XAI grids
    └── cross_dataset_eval.py           # External cross-dataset generalization evaluator
```

---

## Quickstart

```bash
git clone https://github.com/Youssef-Ebn-Yasser/breastCancerAnalytics.git
cd breastCancerAnalytics

pip install torch torchvision timm numpy pandas opencv-python scikit-learn scipy matplotlib joblib pillow
```

### Run the 3-Stage Pipeline (Single Dataset)

```bash
# Stage 1: Benchmark classifiers (creates leak-free patient-level splits)
python Step_1_DL_Benchmarking/train_benchmark.py --data-dir /path/to/dataset --seed 42

# Stage 2: Build oracle dataset, train Decision Tree, evaluate & run PSNR sweep
python Step_2_Adaptive_Enhancement_Agent/generate_agent_dataset.py --seed 42
python Step_2_Adaptive_Enhancement_Agent/train_decision_tree.py --seed 42
python Step_2_Adaptive_Enhancement_Agent/evaluate_agent.py --seed 42

# Stage 3: Run E1–E6 ablation study + bootstrap CIs + significance tests
python Step_3_Integration_Ablation/ablation_study.py --seed 42

# Optional: Generate 300-DPI Qualitative Enhancement & Grad-CAM XAI Figures
python Step_3_Integration_Ablation/generate_figures.py \
  --splits-csv Step_1_DL_Benchmarking/output/busi_splits.csv \
  --agent-model Step_2_Adaptive_Enhancement_Agent/output/decision_tree_agent.joblib \
  --model convnext \
  --orig-ckpt Step_1_DL_Benchmarking/output/checkpoints/convnext_best.pt \
  --enh-ckpt Step_3_Integration_Ablation/output/checkpoints/convnext_trained_on_agent.pt \
  --output-dir Step_3_Integration_Ablation/output/figures
```

### Cross-Dataset External Validation

```bash
python Step_3_Integration_Ablation/cross_dataset_eval.py \
  --external-data-dir /path/to/external_dataset \
  --model convnext \
  --classifier-ckpt Step_1_DL_Benchmarking/output/checkpoints/convnext_best.pt \
  --agent-model Step_2_Adaptive_Enhancement_Agent/output/decision_tree_agent.joblib
```

---

## License

This project is licensed under the [MIT License](LICENSE).
