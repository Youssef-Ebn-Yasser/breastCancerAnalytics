"""
Configuration and Hyperparameters for Stage 2:
Intelligent Adaptive Image Enhancement Agent (Decision Tree).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

if "__file__" in globals():
    STEP2_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = STEP2_DIR.parent
else:
    PROJECT_ROOT = Path.cwd()
    STEP2_DIR = PROJECT_ROOT / "Step_2_Adaptive_Enhancement_Agent"
STEP1_SPLITS_CSV = PROJECT_ROOT / "Step_1_DL_Benchmarking" / "output" / "busi_splits.csv"


# Candidate Enhancement Actions (Table 2.2 in step 2.docx)
ACTION_NAMES: Dict[str, str] = {
    "A0": "No Enhancement",
    "A1": "Bilateral Filter",
    "A2": "CLAHE",
    "A3": "Adaptive Gamma Correction",
    "A4": "Unsharp Masking",
    "A5": "SRAD Filter",
}

ACTION_IDS: Tuple[str, ...] = ("A0", "A1", "A2", "A3", "A4", "A5")

# Core quality feature columns fed into the Decision Tree (Table 2.3 in step 2.docx)
AGENT_FEATURE_COLS: List[str] = [
    "speckle",
    "contrast_deficit",
    "blur",
    "dynamic_range_deficit",
]


@dataclass
class Step2Config:
    # Paths
    splits_csv: Path = STEP1_SPLITS_CSV
    output_dir: Path = STEP2_DIR / "output"
    agent_dataset_csv: Path = STEP2_DIR / "output" / "agent_training_dataset.csv"
    agent_details_csv: Path = STEP2_DIR / "output" / "agent_action_details.csv"
    tree_model_path: Path = STEP2_DIR / "output" / "decision_tree_agent.joblib"
    rules_txt_path: Path = STEP2_DIR / "output" / "decision_rules.txt"
    tree_plot_path: Path = STEP2_DIR / "output" / "decision_tree_plot.png"
    feature_importance_csv: Path = STEP2_DIR / "output" / "feature_importance.csv"
    eval_summary_csv: Path = STEP2_DIR / "output" / "agent_independent_eval_summary.csv"
    before_after_csv: Path = STEP2_DIR / "output" / "before_after_quality_comparison.csv"

    random_seed: int = 42

    # --- 2.1 IQA Feature Normalization Bounds (v3 recalibrated for ultrasound distribution) ---
    # Used to map raw physical IQA metrics into [0, 1] defect indicators
    speckle_max_ref: float = 0.80           # Speckle Index Cs >= 0.80 -> max speckle severity (1.0)
    local_contrast_max_ref: float = 0.12    # Typical US local RMS ~0.06 -> deficit ~0.50 (v3; prevents A2 dominance)
    cnr_max_ref: float = 3.00               # Mask CNR >= 3.0 -> zero contrast deficit
    laplacian_log_max_ref: float = 9.0      # log1p(Laplacian Var) >= 9.0 -> zero blur deficit
    dynamic_range_span_ref: float = 220.0   # (P99 - P1) >= 220 -> full dynamic range

    # --- 2.2 Candidate Enhancement Algorithm Hyperparameters (Gentle, Diagnostic-Preserving) ---
    # A1: Bilateral Filter (Speckle Noise)
    bilateral_d: int = 5
    bilateral_sigma_color: float = 25.0
    bilateral_sigma_space: float = 25.0

    # A2: CLAHE (Low Contrast)
    clahe_clip_limit: float = 1.5
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)

    # A3: Adaptive Gamma Correction (Ultrasound-safe intensity & dynamic range)
    gamma_target_mean: float = 95.0
    gamma_min: float = 0.85
    gamma_max: float = 1.20

    # A4: Unsharp Masking (Blurring & Sharpness)
    unsharp_sigma: float = 1.0
    unsharp_amount: float = 0.6
    unsharp_threshold: int = 5

    # A5: SRAD Filter - Speckle Reducing Anisotropic Diffusion (Speckle Noise)
    srad_num_iter: int = 8
    srad_delta_t: float = 0.10
    srad_q0_decay: float = 1.0
    srad_eps: float = 1e-6

    # --- 2.3 Unified Defect-Adaptive Reward & Penalty Hyperparameters ---
    # Power exponent emphasizing each image's dominant quality defect (higher = more selective)
    defect_weight_power: float = 1.5
    # Bonus weight for genuine despeckling SNR gain (applied proportionally to speckle severity)
    w_snr_gain: float = 0.10

    # Penalties for unwanted alterations (over-enhancement / structural distortion)
    ssim_min_threshold: float = 0.70
    w_ssim_penalty: float = 0.60
    w_over_blur_penalty: float = 0.10
    w_noise_amplification_penalty: float = 0.10
    w_brightness_shift_penalty: float = 0.25

    # Minimum net improvement required over A0 (No Enhancement) to justify processing
    no_enhancement_margin: float = 0.025

    # --- 2.1 Mask-Free Guarantee (Online Inference & Decision Tree Features) ---
    # False => Decision Tree features (speckle, contrast_deficit, blur, dynamic_range_deficit)
    # are computed STRICTLY without lesion masks so deployed inference is 100% mask-free.
    # Masks are used ONLY offline for evaluation (Lesion CNR & clinical preservation).
    use_mask_for_agent_features: bool = False

    # --- 2.6 Quality-Guided Safety Verification Constraints (Proposed E6 / E7 Module) ---
    # Strictly mask-free post-enhancement verification; if ANY constraint fails, restore original (A0).
    # v3 tuned defaults avoid over-rolling back helpful contrast enhancements (CLAHE mean PSNR ~21.2-21.8 dB).
    safety_ssim_min: float = 0.78               # Minimum structural similarity vs. original
    safety_psnr_min: float = 19.0               # Minimum PSNR (dB) vs. original (swept over 18/19/20/22 dB)
    safety_min_quality_gain: float = 0.0        # Non-negative composite no-ref quality gain required
    safety_max_speckle_increase: float = 0.10   # Max allowed increase in normalized speckle severity
    safety_max_blur_increase: float = 0.05      # Max allowed increase in normalized blur severity
    safety_max_brightness_shift: float = 0.12   # Max allowed |mean_after - mean_before| / 255.0
    safety_psnr_sweep_values: Tuple[float, ...] = (18.0, 19.0, 20.0, 22.0)

    # Output files for v2 / v3 analyses
    action_distribution_csv: Path = STEP2_DIR / "output" / "action_distribution_summary.csv"
    methodology_json: Path = STEP2_DIR / "output" / "stage2_methodology_summary.json"
    clinical_preservation_csv: Path = STEP2_DIR / "output" / "clinical_preservation_comparison.csv"
    safety_summary_csv: Path = STEP2_DIR / "output" / "safety_verification_summary.csv"
    safety_sweep_csv: Path = STEP2_DIR / "output" / "safety_psnr_sweep.csv"
    agent_timing_csv: Path = STEP2_DIR / "output" / "agent_inference_timing.csv"

    # --- 2.4 Decision Tree Agent Hyperparameters ---
    dt_criterion: str = "gini"
    dt_max_depth: int = 5
    dt_min_samples_split: int = 10
    dt_min_samples_leaf: int = 5
    dt_ccp_alpha: float = 0.005
    dt_class_weight: str = "balanced"
    dt_use_grid_search: bool = True
    dt_cv_folds: int = 5
    dt_param_grid: Dict[str, list] = field(default_factory=lambda: {
        "criterion": ["gini", "entropy"],
        "max_depth": [3, 4, 5, 6, 8],
        "min_samples_split": [6, 10, 16],
        "min_samples_leaf": [3, 5, 8],
        "ccp_alpha": [0.0, 0.005, 0.01],
    })
