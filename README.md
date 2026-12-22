# Breast Cancer Ultrasound Analytics: Quality-Aware Adaptive Enhancement & Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![Modality](https://img.shields.io/badge/Modality-Breast%20Ultrasound-purple.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible, patient-leak-free, **mask-free** three-stage pipeline for **adaptive breast ultrasound image enhancement and classification** across three public clinical datasets (`BUSI`, `BUS_UC`, and `BUS-BRA`).

Instead of applying a single blind filter (such as global CLAHE) to every scan, an interpretable **Decision Tree agent** inspects four no-reference image quality indicators (`speckle`, `contrast_deficit`, `blur`, `dynamic_range_deficit`) and selects the most suitable enhancement action (`A0`–`A5`). A **Quality-Guided Safety Verification** gate (`E6`) checks structural and noise preservation after enhancement and rolls back to the original scan (`A0`) if any safety constraint is violated.

---

## Architecture Overview

```mermaid
flowchart TD
    D["Breast Ultrasound Cohorts<br>BUSI · BUS_UC · BUS-BRA<br>(70/15/15 Patient-Level Split)"] --> S1["Stage 1: DL Benchmarking<br>EfficientNetV2 · ConvNeXt · Swin-T<br>Select Best Classifier by AUC"]
    D --> S2["Stage 2: Adaptive Enhancement Agent<br>4 Mask-Free IQA Features → Evaluate A0–A5<br>Train Interpretable Decision Tree (train+val)"]
    S1 --> S3["Stage 3: Integration & Ablation (E1–E6)<br>Exact Stage 1 Checkpoint Reuse<br>Optional Safety Verification Gate (E6)"]
    S2 --> S3
    S3 --> EV["Evaluation Suite<br>95% Bootstrap CIs · McNemar & DeLong Tests<br>Latency (FPS) · Cross-Dataset Validation"]
```

---

## Ultrasound Datasets

All experiments in this pipeline use **three breast ultrasound cohorts** with strict **patient-level stratified splitting** (`70%` train / `15%` val / `15%` test, `seed=42`) verified to have **zero leaked patient groups**:

| Dataset | Scans | Unique Patients | Classes | Kaggle Source |
| :--- | ---: | ---: | :--- | :--- |
| **BUSI** | 780 | 780 | 3 (`normal`: 133, `benign`: 437, `malignant`: 210) | `aryashah2k/breast-ultrasound-images-dataset` |
| **BUS_UC** | 811 | 811 | 2 (`benign`: 358, `malignant`: 453) | `orvile/bus-uc-breast-ultrasound` |
| **BUS-BRA** | 1,875 | 1,064 | 2 (`benign`: 1,268, `malignant`: 607) | `orvile/bus-bra-a-breast-ultrasound-dataset` |

> **Mask-Free Online Guarantee:** Lesion masks are **never** used as input to the Decision Tree, the reward formula, the safety gate, or the classifiers. They are used **strictly offline** during evaluation to report Contrast-to-Noise Ratio (CNR) and lesion ROI preservation metrics.

---

## Pipeline Stages

### Stage 1 — Deep Learning Benchmarking (`Step_1_DL_Benchmarking/`)
- Benchmarks **EfficientNetV2**, **ConvNeXt**, and **Swin Transformer** on original scans resized to `224 × 224` (grayscale replicated to 3 channels).
- Enforces **patient-level group stratification** (`extract_patient_id()` groups multi-view `BUS-BRA` scans such as `bus_0551-l/-r/-s` under `bus_0551`) and writes `split_leakage_audit.json`.
- Saves per-model random seeds inside `.pt` checkpoints so Stage 3 `E1` matches Stage 1 exactly.

### Stage 2 — Adaptive Enhancement Agent (`Step_2_Adaptive_Enhancement_Agent/`)
- **4 Mask-Free IQA Features:** `speckle`, `contrast_deficit`, `blur`, and `dynamic_range_deficit`.
- **6 Candidate Actions (`A0`–`A5`):**
  - `A0`: No Enhancement (preserve original)
  - `A1`: Bilateral Filter (speckle reduction)
  - `A2`: CLAHE (local contrast enhancement)
  - `A3`: Adaptive Gamma Correction (dynamic range / luminance)
  - `A4`: Unsharp Masking (edge & blur sharpening)
  - `A5`: SRAD Filter (speckle-reducing anisotropic diffusion)
- Trains an interpretable **Decision Tree** (`max_depth=5`, `criterion="gini"`) on `train + val` splits and evaluates independently on held-out `test` images.
- Implements **Quality-Guided Safety Verification (`E6`)** checking SSIM, PSNR, composite quality gain, speckle increase, blur increase, and brightness shift before accepting any enhancement (otherwise restores `A0`).
- Exports clinical preservation metrics, safety rollback breakdowns, action distributions, and per-step latency (`iqa_ms`, `tree_ms`, `enhance_ms`, `safety_ms`).

### Stage 3 — Integration, Ablation & External Validation (`Step_3_Integration_Ablation/`)
- Runs the controlled **6-experiment ablation study (`E1`–`E6`)**, reusing the exact Stage 1 checkpoint for `E1`, `E3`, and `E6`:
  - `E1`: Original Train → Original Test *(baseline)*
  - `E2`: Fixed Enhancement (`A2` CLAHE) Train → Fixed Test
  - `E3`: Original Train → Agent Test *(mask-free inference)*
  - `E4`: Agent Train → Original Test
  - `E5`: Agent Train → Agent Test *(full integrated pipeline)*
  - `E6`: Original Train → Safety-Verified Agent Test
- Optional **Domain-Specific BatchNorm** (`--use-dsbn`, disabled by default) for BatchNorm backbones such as EfficientNetV2.
- Computes **2,000-resample stratified 95% bootstrap CIs**, **McNemar's test** (exact + continuity-corrected), **DeLong's test**, and **paired bootstrap AUC tests**.
- Includes **`cross_dataset_eval.py`** for external validation across compatible 2-class cohorts (`BUS_UC ↔ BUS-BRA`).

---

## Verified `v2` Results Summary (`seed = 42`, Zero Leakage)

| Cohort (Backbone) | `E1` (Orig) | `E2` (Fixed CLAHE) | Best Adaptive Result | Key Finding |
| :--- | :--- | :--- | :--- | :--- |
| **BUSI** (`Swin-T`, 117 test) | 0.9231 Acc / 0.9932 AUC | 0.9145 Acc / 0.9754 AUC | **`E3`:** **0.9316 Acc**, **0.9243 F1** | Beats `E1` (+0.85%) and `E2` (+1.71% Acc, +1.51% AUC) |
| **BUS-BRA** (`ConvNeXt`, 281 test) | 0.8327 Acc / 0.9068 AUC | 0.8292 Acc / 0.8781 AUC | **`E5`:** **0.8505 Acc**, **0.7586 F1** / **`E6`:** **0.9087 AUC** | `E5` beats `E1` (+1.78%) & `E2` (+2.14%); `E6` AUC vs `E1` `p = 0.0519` |
| **BUS_UC** (`ConvNeXt`, 122 test) | 0.8361 Acc / 0.9006 AUC | 0.7541 Acc / 0.8625 AUC | **`E3` & `E6`:** **0.8361 Acc** (+8.20% vs `E2`) | Significant vs `E2` (McNemar `p = 0.0213` for `E3`, `p = 0.0414` for `E6`) |
| **BUS_UC → BUS-BRA** (1,875 external) | 0.5381 Acc / 0.6986 AUC | — | **`E3`:** **0.5829 Acc** (+4.48%), **0.7110 AUC** (+1.24%) | Strongest external generalization gain |
| **BUS-BRA → BUS_UC** (811 external) | 0.6893 Acc / 0.7564 AUC | — | **`E6`:** **0.6917 Acc**, **0.7241 F1**, **0.7583 AUC** | Outperforms `E1` across all metrics |

**Inference speed:** `25.4–103.2 ms/img` (`9.7–39.4 FPS` end-to-end on GPU).

**Known limitations (documented openly for future work):**
- Under the current mask-free `local_contrast_max_ref = 0.30` bound, `A2` (CLAHE) dominates Stage 2 oracle labels across all cohorts.
- The strict `safety_psnr_min = 22.0 dB` gate triggers high rollback rates in `E6`, making `E6` behave conservatively close to `E1` on some cohorts.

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
│   ├── config.py                       # Stage 1 hyperparameters & paths
│   ├── dataset.py                      # Scanner, patient-level splitting, leak audit, DataLoaders
│   ├── models.py                       # EfficientNetV2, ConvNeXt, Swin-T (+ optional DSBN)
│   ├── metrics.py                      # Accuracy, Precision, Sensitivity, Specificity, F1, AUC
│   └── train_benchmark.py              # Stage 1 training & best-model selection
├── Step_2_Adaptive_Enhancement_Agent/
│   ├── config.py                       # Stage 2 IQA bounds, actions, safety thresholds, DT params
│   ├── iqa_features.py                 # 4 mask-free features + offline clinical preservation metrics
│   ├── enhancements.py                 # A0–A5 enhancement operators
│   ├── generate_agent_dataset.py       # Offline oracle dataset & action distribution builder
│   ├── train_decision_tree.py          # Decision Tree training & rule export
│   ├── agent_pipeline.py               # Mask-free online inference, safety gate & latency timer
│   └── evaluate_agent.py               # Independent test evaluation, safety & preservation reports
└── Step_3_Integration_Ablation/
    ├── config.py                       # E1–E6 experiment definitions & shared settings
    ├── integrated_framework.py         # End-to-end mask-free Agent + Classifier wrapper
    ├── ablation_study.py               # Controlled E1–E6 runner with Stage 1 ckpt reuse
    ├── statistical_analysis.py         # Bootstrap CIs, McNemar, DeLong & paired AUC tests
    └── cross_dataset_eval.py           # External cross-dataset generalization evaluator
```

---

## Quickstart

```bash
git clone https://github.com/Youssef-Ebn-Yasser/breastCancerAnalytics.git
cd breastCancerAnalytics
git checkout v2

pip install torch torchvision timm numpy pandas opencv-python scikit-learn scipy matplotlib joblib pillow
```

### Run the 3-Stage Pipeline (Single Dataset)

```bash
# Stage 1: Benchmark classifiers (creates leak-free patient-level splits)
python Step_1_DL_Benchmarking/train_benchmark.py --data-dir /path/to/dataset --seed 42

# Stage 2: Build oracle dataset, train Decision Tree, and evaluate independently
python Step_2_Adaptive_Enhancement_Agent/generate_agent_dataset.py --seed 42
python Step_2_Adaptive_Enhancement_Agent/train_decision_tree.py --seed 42
python Step_2_Adaptive_Enhancement_Agent/evaluate_agent.py --seed 42

# Stage 3: Run E1–E6 ablation study + bootstrap CIs + significance tests
python Step_3_Integration_Ablation/ablation_study.py --seed 42
# Optional: pass --use-dsbn for Domain-Specific BatchNorm, or --model <name> to override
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
