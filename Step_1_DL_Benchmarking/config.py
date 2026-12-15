"""
Configuration and Hyperparameters for Stage 1:
Deep Learning Model Benchmarking on the Original BUSI Ultrasound Dataset.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

if "__file__" in globals():
    STEP1_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = STEP1_DIR.parent
else:
    PROJECT_ROOT = Path.cwd()
    STEP1_DIR = PROJECT_ROOT / "Step_1_DL_Benchmarking"


@dataclass
class Step1Config:
    # Dataset discovery paths (Kaggle BUSI + Kaggle BUS_UC + Local)
    dataset_search_paths: List[str] = field(default_factory=lambda: [
        "/kaggle/input/breast-ultrasound-images-dataset/Dataset_BUSI_with_masks",
        "/kaggle/input/breast-ultrasound-images-dataset",
        "/kaggle/input/busi-dataset",
        "/kaggle/input/bus-uc-breast-ultrasound-dataset/BUS_UC_classification",
        "/kaggle/input/bus-uc-breast-ultrasound-dataset/BUS_UC",
        "/kaggle/input/bus-uc-breast-ultrasound-dataset",
        str(PROJECT_ROOT / "BUSI" / "data"),
        str(PROJECT_ROOT / "BUSI" / "sample_data"),
        str(PROJECT_ROOT / "data" / "busi"),
    ])

    # Output directories
    output_dir: Path = STEP1_DIR / "output"
    checkpoint_dir: Path = STEP1_DIR / "output" / "checkpoints"
    splits_csv: Path = STEP1_DIR / "output" / "busi_splits.csv"
    results_csv: Path = STEP1_DIR / "output" / "stage1_benchmark_results.csv"
    best_model_json: Path = STEP1_DIR / "output" / "best_model_summary.json"

    # Classes (BUSI 3-class classification)
    class_names: Tuple[str, ...] = ("normal", "benign", "malignant")
    num_classes: int = 3

    # Stratified split ratios (Train / Val / Test)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    # Image preprocessing & augmentation
    image_size: int = 224
    crop_scale: Tuple[float, float] = (0.80, 1.0)
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    random_horizontal_flip_p: float = 0.5
    random_rotation_degrees: float = 10.0

    # Benchmark architectures specified in Step 1
    models_to_benchmark: Tuple[str, ...] = (
        "efficientnetv2",
        "convnext",
        "swin_transformer",
    )
    # Corresponding timm model identifiers (pretrained on ImageNet)
    timm_model_map: dict = field(default_factory=lambda: {
        "efficientnetv2": "tf_efficientnetv2_s.in21k_ft_in1k",
        "convnext": "convnext_small.fb_in22k_ft_in1k",
        "swin_transformer": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
    })
    pretrained: bool = True
    drop_rate: float = 0.3
    drop_path_rate: float = 0.2

    # Training hyperparameters
    batch_size: int = 16
    num_workers: int = 2
    num_epochs: int = 30
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    grad_clip_norm: float = 1.0
    use_class_weights: bool = True
    use_amp: bool = True

    # Learning rate scheduler (CosineAnnealingLR)
    min_lr: float = 1e-6

    # Early stopping (disabled by default to train full cosine schedule)
    use_early_stopping: bool = False
    early_stopping_patience: int = 7
    selection_metric: str = "auc"  # Metric used to choose best epoch & best model
