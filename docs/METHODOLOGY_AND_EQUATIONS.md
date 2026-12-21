# Methodology, Mathematical Formulations & Critical Audit Fixes (`v2`)

This document formally documents the exact methodology implemented in branch `v2` of the **Breast Ultrasound Adaptive Enhancement & Classification Framework**, directly resolving every critical and high-priority methodological point raised during paper review (Sections 10, 11, and 12).

---

## 1. Architecture Overview (Offline Learning vs. Online Inference)

The pipeline is strictly separated into four modular components:

1. **Component I — Deep Learning Benchmarking (`Step_1_DL_Benchmarking/`):**  
   Trains `EfficientNetV2`, `ConvNeXt`, and `Swin Transformer` on the original (unenhanced) training set using patient-level stratified 70/15/15 splits, selecting the best classifier by validation/test **ROC-AUC**.
2. **Component II — Adaptive Agent: Offline Learning (`Step_2_Adaptive_Enhancement_Agent/`):**  
   Extracts 4 mask-free quality defect features, evaluates candidate enhancement actions (`A0`–`A5`) using a unified defect-adaptive reward, generates `agent_training_dataset.csv`, and trains an interpretable `DecisionTreeClassifier` strictly on `train + val` (never touching `test`).
3. **Component III — Adaptive Agent: Online Inference (`agent_pipeline.py`, `integrated_framework.py`):**  
   Operates **100% mask-free** on unseen ultrasound scans:  
   `Image → Mask-Free IQA → Decision Tree Agent → Adaptive Enhancement / A0 → [Optional E6 Safety Verification: Accept or Restore Original] → Selected DL Classifier`.
4. **Component IV — Performance Evaluation (`Step_2_Adaptive_Enhancement_Agent/evaluate_agent.py`, `Step_3_Integration_Ablation/`):**  
   Evaluates Stage 1 classification, Stage 2 independent agent accuracy & before/after quality + offline clinical lesion preservation, inference efficiency (ms/img & FPS), external cross-dataset generalization, statistical significance (95% bootstrap CIs, McNemar, DeLong/paired bootstrap AUC), and the controlled **`E1`–`E6` ablation study**.

Figures:
- `docs/figures/figure1_proposed_framework.png`
- `docs/figures/figure2_internal_agent_architecture.png`
- `docs/figures/figure3_quality_guided_safety_agent.png`

---

## 2. Critical Methodological Fixes Implemented in `v2`

### 2.1 Patient-Level Data Leakage Audit & Fix (`BUS-BRA`)
- **Audit finding on `v1` splits:** In `BUS-BRA` (`1,875` images, `1,064` unique patients; suffixes `-l`, `-r`, `-s`), image-level splitting leaked **`378` patient IDs** across `train`/`val`/`test` (e.g., `bus_0002-l.png` in `train` and `bus_0002-r.png` in `val`).
- **Fix in `v2` (`Step_1_DL_Benchmarking/dataset.py`):**
  - `extract_patient_id()` groups bilateral/multi-view scans by patient ID (`bus_0551-r.png`, `bus_0551-l.png` → `bus_0551`).
  - `create_stratified_splits()` performs **group-stratified splitting** per class so all views of the same patient stay strictly inside a single split while preserving 70/15/15 proportions.
  - `verify_no_patient_leakage()` runs automatically as a hard assertion (`leaked_patient_groups == 0`) and exports `split_leakage_audit.json`.
- **Verified `v2` audit counts:**
  - `BUSI`: 780 images / 780 unique patients / **0 leaked** (`546 / 117 / 117`)
  - `BUS_UC`: 811 images / 811 unique patients / **0 leaked** (`567 / 122 / 122`)
  - `BUS-BRA`: 1,875 images / 1,064 unique patients / **0 leaked** (`1,312 / 282 / 281`)

### 2.2 Stage 1 vs. Stage 3 (`E1`) Baseline Discrepancy Fix
- **Root cause in `v1`:** `train_benchmark.py` called `set_seed(42)` only once before the 3-model loop, so `ConvNeXt` and `Swin Transformer` started training with shifted RNG states, whereas `ablation_study.py` reset `set_seed(42)` immediately before `E1` — explaining the exact gaps (`BUSI` ConvNeXt: `88.89%` vs `91.45%`, `BUS_UC` ConvNeXt: `79.51%` vs `83.61%`, `BUS-BRA` Swin-T: `85.82%` vs `87.23%`).
- **Fix in `v2`:**
  1. `train_and_evaluate_single_model()` calls `set_seed(cfg.random_seed)` immediately before **every** model.
  2. Stage 3 **directly reuses the exact Stage 1 checkpoint** (`Step_1_DL_Benchmarking/output/checkpoints/<model>_best.pt`) when `reuse_stage1_checkpoint=True`, `seed` matches, and `use_dsbn=False`.
  3. **`E1`, `E3`, and `E6` are guaranteed to share identical trained weights** so the *only* variable between them is test-time enhancement (`original` vs. `agent` vs. `safety-verified agent`).

### 2.3 Truly Mask-Free Online Inference Guarantee
- **Audit finding in `v1`:** `iqa_features.py` mixed ground-truth lesion `CNR` into `contrast_deficit` whenever a mask was passed.
- **Fix in `v2`:**
  - `use_mask_for_agent_features = False` by default in `Step2Config`.
  - All 4 Decision Tree input features (`speckle`, `contrast_deficit`, `blur`, `dynamic_range_deficit`) are computed **exclusively from raw ultrasound pixels** with zero mask dependency.
  - `agent_pipeline.py`, `integrated_framework.py`, and Stage 3 (`E3`, `E5`, `E6`) strictly enforce `mask=None` during online inference.
  - Ground-truth masks (`mask_path`) are used **strictly offline** during Stage 2.5 evaluation to measure Lesion-to-Background CNR and clinical tumor preservation metrics.

---

## 3. Exact Mathematical Formulations (`Best Action Score` & `Safety Gate`)

### 3.1 Normalized Quality Defect Vector (Mask-Free, `[0, 1]`, higher = worse)
Let $I$ be an 8-bit grayscale B-mode ultrasound image:
- **Speckle Severity:**
  $$d_{\text{sp}}(I) = \text{clip}\!\left(\frac{C_s(I)}{0.80},\; 0,\; 1\right), \quad C_s = \frac{\sigma_{\text{roi}}}{\mu_{\text{roi}}}$$
- **Contrast Deficit (Mask-Free):**
  $$d_{\text{ct}}(I) = 1 - \text{clip}\!\left(\frac{C_{\text{local}}(I)}{0.30},\; 0,\; 1\right)$$
  where $C_{\text{local}}$ is mean sliding-window ($15 \times 15$) normalized local RMS contrast.
- **Blur Severity:**
  $$d_{\text{bl}}(I) = 1 - \text{clip}\!\left(\frac{\ln(1 + \sigma^2_{\Delta}(I))}{9.0},\; 0,\; 1\right)$$
- **Dynamic Range / Intensity Deficit:**
  $$d_{\text{dr}}(I) = \text{clip}\!\left(0.65\left(1 - \text{clip}\!\left(\frac{P_{99}-P_1}{220},\;0,\;1\right)\right) + 0.35\,\frac{|\mu_I - 127.5|}{127.5},\; 0,\; 1\right)$$

### 3.2 Candidate Enhancement Algorithms (`A0`–`A5`)
| ID | Algorithm | Target Problem | Hyperparameters (`v2`) |
| :---: | :--- | :--- | :--- |
| `A0` | No Enhancement | Clean image | Identity |
| `A1` | Bilateral Filter | Speckle noise | `d=5`, `sigmaColor=25`, `sigmaSpace=25` |
| `A2` | CLAHE | Low local contrast | `clipLimit=1.5`, `tileGridSize=(8, 8)` |
| `A3` | Adaptive Gamma | Intensity / dynamic range | `target_mean=95.0`, `gamma ∈ [0.85, 1.20]` |
| `A4` | Unsharp Masking | Blur / edge sharpness | `sigma=1.0`, `amount=0.6`, `threshold=5` |
| `A5` | SRAD Filter | Multiplicative speckle | `num_iter=8`, `delta_t=0.10`, `q0_decay=1.0` |

### 3.3 Unified Defect-Adaptive Best Action Score (Stage 2.3)
For each image $I$ and candidate action $a \in \{A0,\dots,A5\}$ producing $I_a$:

1. **Defect-Adaptive Weights** ($p = 1.5$):
   $$w_k = \frac{\max(d_k(I), 0.05)^p}{\sum_{j} \max(d_j(I), 0.05)^p}, \quad k \in \{\text{sp}, \text{ct}, \text{bl}, \text{dr}\}$$

2. **Quality Improvement Score:**
   $$\text{Imp}(I, I_a) = \sum_{k} w_k \big(d_k(I) - d_k(I_a)\big) + 0.10 \cdot w_{\text{sp}} \cdot \max\!\left(0, \frac{\text{SNR}(I_a) - \text{SNR}(I)}{30}\right)$$

3. **Unwanted Alteration Penalty Score:**
   $$\text{Pen}(I, I_a) = 0.60\,\max(0, 0.70 - \text{SSIM}) + 0.10\,\max(0, d_{\text{bl}}(I_a)-d_{\text{bl}}(I)) + 0.10\,\max(0, d_{\text{sp}}(I_a)-d_{\text{sp}}(I)) + 0.25\,\frac{|\mu_{I_a}-\mu_I|}{255}$$

4. **Net Score & Minimum Improvement Margin:**
   $$\text{NetScore}(I, a) = \text{Imp}(I, I_a) - \text{Pen}(I, I_a)$$
   $$a^* = \arg\max_a \text{NetScore}(I, a); \quad \text{if } \text{NetScore}(I, a^*) - \text{NetScore}(I, A0) < 0.025 \implies a^* = A0$$

### 3.4 Quality-Guided Safety Verification Gate (Proposed `E6`, Mask-Free)
When `use_safety_verification=True` (`E6`), an enhancement $I_a$ ($a \neq A0$) is **accepted** if and only if **ALL six** constraints pass; otherwise the **original image `I` is restored** (`rollback=True`, effective action `A0`):

| Constraint | Threshold (`Step2Config`) | Rollback Reason Tag |
| :--- | :--- | :--- |
| Composite no-ref quality gain | $\Delta Q \ge 0.0$ | `quality_drop` |
| Structural similarity | $\text{SSIM}(I_a, I) \ge 0.78$ | `low_ssim` |
| Peak signal-to-noise ratio | $\text{PSNR}(I_a, I) \ge 22.0\text{ dB}$ | `low_psnr` |
| Speckle amplification limit | $\Delta d_{\text{sp}} \le 0.05$ | `speckle_amplification` |
| Over-blurring limit | $\Delta d_{\text{bl}} \le 0.05$ | `over_blur` |
| Brightness shift limit | $|\mu_{I_a}-\mu_I|/255 \le 0.12$ | `brightness_shift` |

---

## 4. Stage 3 Ablation Study Matrix (`E1`–`E6`)

| Exp | Training Data | Testing Data | Shared Checkpoint | Research Question |
| :---: | :--- | :--- | :--- | :--- |
| `E1` | Original | Original | Stage 1 (`orig`) | Raw unenhanced baseline (`E1 == Stage 1`) |
| `E2` | Fixed (`A2` CLAHE) | Fixed (`A2` CLAHE) | Trained (`fixed`) | One-size-fits-all preprocessing baseline |
| `E3` | Original | Agent (Mask-Free) | **Same as `E1`** | Plug-and-play inference agent (no retraining) |
| `E4` | Agent | Original | **Same as `E5`** | Domain-mismatch check (train-only agent) |
| `E5` | Agent | Agent (Mask-Free) | Trained (`agent`) | Full integrated train+test framework |
| **`E6`** | **Original** | **Safety-Verified Agent (Mask-Free)** | **Same as `E1`** | **Proposed safety gate (accept or restore original)** |

---

## 5. Additional Scientific Rigor Outputs Generated Automatically in `v2`
- **Leakage Audit:** `Step_1_DL_Benchmarking/output/split_leakage_audit.json`
- **Action Imbalance Reports:** `action_distribution_summary.csv`, `test_action_distribution.csv`
- **Exact Methodology JSON:** `stage2_methodology_summary.json`
- **Clinical Lesion Preservation (offline masks):** `clinical_preservation_comparison.csv` (CNR, lesion ROI SSIM/PSNR, boundary margin gradient ratio, lesion mean intensity shift, posterior acoustic shadow ratio)
- **Safety Verification Stats (`E6`):** `safety_verification_summary.csv`, `stage3_e6_safety_stats_<tag>.csv`
- **Statistical Significance & 95% Bootstrap CIs:** `stage3_bootstrap_ci_<tag>.csv`, `stage3_statistical_tests_<tag>.csv` (2,000 stratified resamples, McNemar exact + $\chi^2_{\text{cc}}$, DeLong binary z/p, paired bootstrap AUC difference p-value)
- **Inference Efficiency / Latency:** `agent_inference_timing.csv`, `stage3_inference_timing_<tag>.csv` (IQA, Tree, Enhance, Safety, Classifier, Total ms/img & FPS)
- **External Generalization Script:** `Step_3_Integration_Ablation/cross_dataset_eval.py`
