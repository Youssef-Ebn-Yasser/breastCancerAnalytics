"""
Configuration and Hyperparameters for Stage 3:
Integration of the Adaptive Enhancement Agent (Stage 2) with the Best Deep Learning
Classifier (Stage 1) and the 5-Experiment Ablation Study (E1 - E5).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

if "__file__" in globals():
    STEP3_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = STEP3_DIR.parent
else:
    PROJECT_ROOT = Path.cwd()
    STEP3_DIR = PROJECT_ROOT / "Step_3_Integration_Ablation"


# Seven Ablation Study Experiments: E1 - E5 (original) + E6 & E7 (Quality-Guided Safety Agent)
ABLATION_EXPERIMENTS: Dict[str, Dict[str, str]] = {
    "E1": {
        "name": "E1_Original_Train_Original_Test",
        "train_mode": "original",
        "test_mode": "original",
        "description": "Baseline: Trained on Original Images, Tested on Original Images",
    },
    "E2": {
        "name": "E2_Fixed_Train_Fixed_Test",
        "train_mode": "fixed",
        "test_mode": "fixed",
        "description": "Fixed Enhancement: Trained on Fixed Enhancement, Tested on Fixed Enhancement",
    },
    "E3": {
        "name": "E3_Original_Train_Agent_Test",
        "train_mode": "original",
        "test_mode": "agent",
        "description": "Inference-Only Agent (Mask-Free): Trained on Original Images, Tested on Agent-Enhanced Images",
    },
    "E4": {
        "name": "E4_Agent_Train_Original_Test",
        "train_mode": "agent",
        "test_mode": "original",
        "description": "Train-Only Agent: Trained on Agent-Enhanced Images, Tested on Original Images",
    },
    "E5": {
        "name": "E5_Agent_Train_Agent_Test",
        "train_mode": "agent",
        "test_mode": "agent",
        "description": "Full Integrated Framework (Mask-Free): Trained on Agent-Enhanced Images, Tested on Agent-Enhanced Images",
    },
    "E6": {
        "name": "E6_Original_Train_Safety_Agent_Test",
        "train_mode": "original",
        "test_mode": "agent_safe",
        "description": "Safety-Verified Agent (Mask-Free): Original Training -> Safety-Verified Agent at Testing",
    },
    "E7": {
        "name": "E7_Agent_Train_Safety_Agent_Test",
        "train_mode": "agent",
        "test_mode": "agent_safe",
        "description": "Matched-Domain Safety Agent (Mask-Free): Agent Training -> Safety-Verified Agent at Testing",
    },
}

# Optional stronger fixed-filter baselines (activated via --extra-baselines)
EXTRA_FIXED_BASELINES: Dict[str, str] = {
    "E2_A1": "A1",  # Bilateral Filter baseline
    "E2_A5": "A5",  # SRAD Filter baseline
}


@dataclass
class Step3Config:
    # Artifacts consumed from Stage 1 and Stage 2
    stage1_splits_csv: Path = PROJECT_ROOT / "Step_1_DL_Benchmarking" / "output" / "busi_splits.csv"
    stage1_best_model_json: Path = PROJECT_ROOT / "Step_1_DL_Benchmarking" / "output" / "best_model_summary.json"
    stage2_agent_model_path: Path = PROJECT_ROOT / "Step_2_Adaptive_Enhancement_Agent" / "output" / "decision_tree_agent.joblib"

    # Outputs for Stage 3
    output_dir: Path = STEP3_DIR / "output"
    checkpoint_dir: Path = STEP3_DIR / "output" / "checkpoints"
    ablation_results_csv: Path = STEP3_DIR / "output" / "stage3_ablation_results.csv"
    ablation_plot_path: Path = STEP3_DIR / "output" / "stage3_ablation_comparison.png"

    # Fixed enhancement baseline used in Experiment E2 (default: A2 = CLAHE)
    fixed_enhancement_action: str = "A2"

    # Fallback classifier if Stage 1 best_model_summary.json is overridden manually
    default_best_model: str = "convnext"

    # Reproducibility
    random_seed: int = 42

    # Stage 1 checkpoint parity (guarantees E1 == Stage 1 and E1/E3/E6 share exact weights)
    stage1_checkpoint_dir: Path = PROJECT_ROOT / "Step_1_DL_Benchmarking" / "output" / "checkpoints"
    reuse_stage1_checkpoint: bool = True

    # Statistical significance & bootstrap confidence intervals
    bootstrap_n_resamples: int = 2000

    # Training hyperparameters for ablation re-training (kept identical to Stage 1 for fair comparison)
    batch_size: int = 16
    num_workers: int = 2
    num_epochs: int = 30
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    drop_path_rate: float = 0.2
    label_smoothing: float = 0.05
    grad_clip_norm: float = 1.0
    min_lr: float = 1e-6
    use_early_stopping: bool = False
    early_stopping_patience: int = 7
    use_class_weights: bool = True
    use_amp: bool = True
    selection_metric: str = "auc"
