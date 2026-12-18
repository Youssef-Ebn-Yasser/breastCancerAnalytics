"""
BUSI Dataset Loading, Stratified Splitting, and PyTorch Dataset/DataLoader utilities
for Stage 1 (Deep Learning Benchmarking) and reusable by Stage 3 (Ablation Study).
"""

import os
import glob
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

if "Step1Config" not in globals():
    try:
        from .config import Step1Config
    except ImportError:
        from config import Step1Config


def find_busi_dataset(search_paths=None) -> str:
    """
    Locate the ultrasound dataset directory from candidate Kaggle/local paths,
    or auto-discover any Kaggle input folder containing benign/malignant subfolders
    (supports both BUSI and BUS_UC datasets).
    """
    cfg = Step1Config()
    paths = search_paths if search_paths is not None else cfg.dataset_search_paths
    for p in paths:
        if p and os.path.exists(p):
            return str(p)

    # Auto-discover under /kaggle/input/ (handles arbitrary Kaggle dataset slugs like BUS_UC)
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        for root, dirs, _ in os.walk(kaggle_root):
            lower_dirs = {d.lower() for d in dirs}
            if "benign" in lower_dirs and "malignant" in lower_dirs:
                print(f"[INFO] Auto-discovered ultrasound dataset at: {root}")
                return str(root)

    raise FileNotFoundError(
        "Ultrasound dataset not found in any configured path or under /kaggle/input/. "
        "Pass --data-dir pointing to your dataset folder (containing benign/, malignant/, and optional normal/)."
    )


def scan_busi_directory(data_dir: str, class_names: Tuple[str, ...] = ("normal", "benign", "malignant")) -> pd.DataFrame:
    """
    Scan ultrasound directory (BUSI or BUS_UC) and pair each primary image with its optional mask.
    Excludes mask files and mask directories from primary images, and re-indexes labels
    contiguously (e.g., 0..1 for 2-class BUS_UC or 0..2 for 3-class BUSI).
    """
    image_paths = (
        glob.glob(os.path.join(data_dir, "**", "*.png"), recursive=True)
        + glob.glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)
        + glob.glob(os.path.join(data_dir, "**", "*.jpeg"), recursive=True)
    )
    primary_images = sorted(
        p for p in image_paths
        if "_mask" not in Path(p).name.lower()
        and not any("mask" in part.lower() for part in Path(p).parts[:-1])
    )

    records = []
    for path in primary_images:
        p = Path(path)
        fname = p.name
        stem = p.stem
        parent_parts = [part.lower() for part in p.parts[:-1]]

        label_name = None
        for cname in class_names:
            if cname in parent_parts or cname in fname.lower():
                label_name = cname
                break
        if label_name is None:
            continue

        # Support both BUSI (*_mask.png) and BUS_UC (../masks/<fname>) mask layouts
        mask_path = ""
        for cand in [
            p.parent / f"{stem}_mask{p.suffix}",
            p.parent / f"{stem}_mask_1{p.suffix}",
            p.parent.parent / "masks" / fname,
        ]:
            if cand.exists():
                mask_path = str(cand)
                break

        records.append({
            "image_id": fname,
            "file_path": str(p.resolve()),
            "mask_path": mask_path,
            "label_name": label_name,
        })

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No valid ultrasound images found in {data_dir}.")

    # Build contiguous class indices based on classes actually present in the dataset
    present_classes = [c for c in class_names if c in set(df["label_name"])]
    class_to_idx = {name: idx for idx, name in enumerate(present_classes)}
    df["label"] = df["label_name"].map(class_to_idx)
    print(f"[INFO] Loaded {len(df)} images across {len(present_classes)} classes: {present_classes}")
    return df


def create_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Create stratified Train / Validation / Test splits so class proportions are preserved.
    Saves split table to CSV so Stage 1, Stage 2, and Stage 3 share identical splits
    with zero data leakage.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Split ratios must sum to 1.0."

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df["label"],
        random_state=random_seed,
    )
    relative_test_size = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df["label"],
        random_state=random_seed,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        full_df.to_csv(save_path, index=False)
    return full_df


def build_transforms(cfg: Step1Config, is_train: bool = True) -> transforms.Compose:
    """Standard ImageNet-normalized transforms for 224x224 ultrasound classification."""
    if is_train:
        return transforms.Compose([
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.RandomHorizontalFlip(p=cfg.random_horizontal_flip_p),
            transforms.RandomRotation(degrees=cfg.random_rotation_degrees),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
        ])
    return transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
    ])


class BUSIClassificationDataset(Dataset):
    """
    PyTorch Dataset for BUSI ultrasound classification.
    Optionally accepts an image_preprocessor callable (gray_uint8 -> enhanced_gray_uint8)
    for Stage 3 fixed/adaptive enhancement experiments.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[Callable] = None,
        image_preprocessor: Optional[Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray]] = None,
        return_domain: bool = False,
        default_domain: int = 0,
    ):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.image_preprocessor = image_preprocessor
        self.return_domain = return_domain
        self.default_domain = int(default_domain)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_gray = cv2.imread(row["file_path"], cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            raise IOError(f"Failed to read image: {row['file_path']}")

        mask = None
        mask_path = row.get("mask_path", "")
        if isinstance(mask_path, str) and mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        domain_id = self.default_domain
        if self.image_preprocessor is not None:
            proc_out = self.image_preprocessor(img_gray, mask)
            if isinstance(proc_out, tuple):
                img_gray, domain_id = proc_out[0], int(proc_out[1])
            else:
                img_gray = proc_out

        # Replicate grayscale to 3-channel RGB for pretrained ImageNet backbones
        img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(img_rgb)

        if self.transform is not None:
            tensor_img = self.transform(pil_img)
        else:
            tensor_img = transforms.ToTensor()(pil_img)

        label = int(row["label"])
        if self.return_domain:
            return tensor_img, label, domain_id
        return tensor_img, label


def compute_class_weights(train_df: pd.DataFrame, num_classes: int = 3) -> torch.Tensor:
    """Inverse-frequency class weights to handle BUSI class imbalance (normal/benign/malignant)."""
    counts = np.bincount(train_df["label"].values, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total = counts.sum()
    weights = total / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(
    splits_df: pd.DataFrame,
    cfg: Step1Config,
    train_preprocessor: Optional[Callable] = None,
    eval_preprocessor: Optional[Callable] = None,
    return_domain: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, validation, and test PyTorch DataLoaders."""
    train_df = splits_df[splits_df["split"] == "train"]
    val_df = splits_df[splits_df["split"] == "val"]
    test_df = splits_df[splits_df["split"] == "test"]

    train_ds = BUSIClassificationDataset(
        train_df,
        transform=build_transforms(cfg, is_train=True),
        image_preprocessor=train_preprocessor,
        return_domain=return_domain,
    )
    val_ds = BUSIClassificationDataset(
        val_df,
        transform=build_transforms(cfg, is_train=False),
        image_preprocessor=eval_preprocessor,
        return_domain=return_domain,
    )
    test_ds = BUSIClassificationDataset(
        test_df,
        transform=build_transforms(cfg, is_train=False),
        image_preprocessor=eval_preprocessor,
        return_domain=return_domain,
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader
