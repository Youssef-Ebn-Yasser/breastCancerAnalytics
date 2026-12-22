"""
BUSI Dataset Loading, Stratified Splitting, and PyTorch Dataset/DataLoader utilities
for Stage 1 (Deep Learning Benchmarking) and reusable by Stage 3 (Ablation Study).
"""

import json
import os
import re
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


def extract_patient_id(image_id: str) -> str:
    """
    Extract patient/case group identifier from an ultrasound filename so bilateral
    or multi-view scans from the same patient stay strictly in the same split.

    Examples:
        - BUS-BRA: 'bus_0551-r.png', 'bus_0551-l.png', 'bus_0551-s.png' -> 'bus_0551'
        - BUSI:    'benign (129).png' -> 'benign (129)' (single image per ID)
        - BUS_UC:  '0032.png' -> '0032'
    """
    stem = Path(str(image_id)).stem.strip()
    # BUS-BRA pattern: bus_XXXX-l / bus_XXXX-r / bus_XXXX-s (or generic -left/-right/_l/_r suffixes)
    m_busbra = re.match(r"^(bus_\d+)[-_][a-zA-Z0-9]+$", stem, flags=re.IGNORECASE)
    if m_busbra:
        return m_busbra.group(1).lower()
    m_side = re.match(r"^(.+?)[-_](?:l|r|s|left|right|cc|mlo|view\d+)$", stem, flags=re.IGNORECASE)
    if m_side:
        return m_side.group(1).lower()
    return stem.lower()


def verify_no_patient_leakage(df: pd.DataFrame, raise_on_leak: bool = True) -> dict:
    """
    Verify zero patient_id overlap across train/val/test splits.
    Returns an audit dictionary summarizing group counts and overlaps.
    """
    if "patient_id" not in df.columns:
        df = df.copy()
        df["patient_id"] = df["image_id"].apply(extract_patient_id)

    split_patients = {
        sp: set(df[df["split"] == sp]["patient_id"].astype(str).tolist())
        for sp in ("train", "val", "test")
        if (df["split"] == sp).any()
    }
    overlaps = {}
    splits = list(split_patients.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            inter = sorted(split_patients[a] & split_patients[b])
            overlaps[f"{a}_vs_{b}"] = len(inter)

    total_leaked = int((df.groupby("patient_id")["split"].nunique() > 1).sum())
    audit = {
        "num_images": int(len(df)),
        "num_unique_patients": int(df["patient_id"].nunique()),
        "leaked_patient_groups": total_leaked,
        "pairwise_overlaps": overlaps,
        "leak_free": total_leaked == 0,
        "images_per_split": {k: int((df["split"] == k).sum()) for k in splits},
        "patients_per_split": {k: int(len(v)) for k, v in split_patients.items()},
    }
    if raise_on_leak and total_leaked > 0:
        raise RuntimeError(
            f"DATA LEAKAGE DETECTED! {total_leaked} patient groups appear in multiple splits: {overlaps}"
        )
    return audit


def scan_busi_directory(data_dir: str, class_names: Tuple[str, ...] = ("normal", "benign", "malignant")) -> pd.DataFrame:
    """
    Scan ultrasound directory (BUSI, BUS_UC, or prepared BUS-BRA) and pair each
    primary image with its optional offline evaluation mask.
    Excludes mask files and mask directories from primary images, extracts `patient_id`,
    and re-indexes labels contiguously.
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
            "patient_id": extract_patient_id(fname),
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
    print(
        f"[INFO] Loaded {len(df)} images ({df['patient_id'].nunique()} unique patients) "
        f"across {len(present_classes)} classes: {present_classes}"
    )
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
    Create PATIENT-LEVEL stratified Train / Validation / Test splits so that:
      1. All views/sides belonging to the same `patient_id` stay strictly in one split
         (eliminating patient-level data leakage, e.g. BUS-BRA bus_XXXX-l / bus_XXXX-r).
      2. Class proportions and target split ratios (70/15/15) are closely preserved.
    Saves split CSV and `split_leakage_audit.json` alongside it.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Split ratios must sum to 1.0."

    work_df = df.copy()
    if "patient_id" not in work_df.columns:
        work_df["patient_id"] = work_df["image_id"].apply(extract_patient_id)

    rng = np.random.default_rng(random_seed)
    has_multi_view = bool((work_df.groupby("patient_id").size() > 1).any())

    if not has_multi_view:
        # Every image is a distinct patient: use exact sklearn stratified split
        train_df, temp_df = train_test_split(
            work_df,
            test_size=(val_ratio + test_ratio),
            stratify=work_df["label"],
            random_state=random_seed,
        )
        relative_test_size = test_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=relative_test_size,
            stratify=temp_df["label"],
            random_state=random_seed,
        )
        train_df, val_df, test_df = train_df.copy(), val_df.copy(), test_df.copy()
        train_df["split"] = "train"
        val_df["split"] = "val"
        test_df["split"] = "test"
        full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    else:
        # Group-stratified split: assign whole patient groups per class (shuffled deterministically)
        # to train/val/test to match exact target image counts per class with ZERO leakage.
        target_ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
        patient_assignment = {}

        for cls_label in sorted(work_df["label"].unique()):
            cls_df = work_df[work_df["label"] == cls_label]
            # Build (patient_id, count) list; shuffle ties deterministically with rng
            grp_counts = cls_df.groupby("patient_id").size().reset_index(name="n")
            perm = rng.permutation(len(grp_counts))
            grp_counts = grp_counts.iloc[perm].sort_values(by="n", ascending=False, kind="mergesort")

            total_cls_imgs = int(len(cls_df))
            target_counts = {sp: total_cls_imgs * r for sp, r in target_ratios.items()}
            current_counts = {"train": 0, "val": 0, "test": 0}

            for _, row in grp_counts.iterrows():
                pid = row["patient_id"]
                n_img = int(row["n"])
                # Pick split with largest remaining fractional deficit relative to target
                best_sp = max(
                    ("train", "val", "test"),
                    key=lambda sp: (target_counts[sp] - current_counts[sp]) / max(target_ratios[sp], 1e-9),
                )
                patient_assignment[pid] = best_sp
                current_counts[best_sp] += n_img

        work_df["split"] = work_df["patient_id"].map(patient_assignment)
        # Sort consistently: train, val, test
        split_order = {"train": 0, "val": 1, "test": 2}
        full_df = work_df.sort_values(by=["split"], key=lambda s: s.map(split_order)).reset_index(drop=True)

    # Hard assertion: ZERO patient-level leakage permitted!
    audit = verify_no_patient_leakage(full_df, raise_on_leak=True)
    print(
        f"[SPLIT AUDIT] Leak-free={audit['leak_free']} | Images={audit['num_images']} "
        f"| Unique patients={audit['num_unique_patients']} "
        f"| Leaked groups={audit['leaked_patient_groups']} "
        f"| Splits={audit['images_per_split']}"
    )

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        full_df.to_csv(save_path, index=False)
        audit_path = Path(save_path).parent / "split_leakage_audit.json"
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
    return full_df


def create_kfold_patient_splits(
    df: pd.DataFrame,
    n_folds: int = 5,
    random_seed: int = 42,
    save_dir: Optional[Path] = None,
) -> dict:
    """
    Create leak-free PATIENT-LEVEL stratified K-fold splits (e.g., 5-fold CV).
    Every unique `patient_id` is assigned to exactly one outer fold (0..n_folds-1)
    while balancing class image counts per fold.

    For fold `k`:
      - test  = fold k
      - val   = fold (k + 1) % n_folds
      - train = remaining (n_folds - 2) folds

    Every image in the dataset is evaluated in `test` EXACTLY once across the K folds.
    Returns a dict mapping fold_idx -> DataFrame (with `fold` and `split` columns).
    """
    if n_folds < 3:
        raise ValueError("n_folds must be >= 3 so train, val, and test are all non-empty.")

    work_df = df.copy()
    if "patient_id" not in work_df.columns:
        work_df["patient_id"] = work_df["image_id"].astype(str).apply(extract_patient_id)
    work_df["patient_id"] = work_df["patient_id"].astype(str)
    work_df["image_id"] = work_df["image_id"].astype(str)

    rng = np.random.default_rng(random_seed)
    patient_to_fold = {}

    for cls_label in sorted(work_df["label"].unique()):
        cls_df = work_df[work_df["label"] == cls_label]
        grp_counts = cls_df.groupby("patient_id").size().reset_index(name="n")
        perm = rng.permutation(len(grp_counts))
        grp_counts = grp_counts.iloc[perm].sort_values(by="n", ascending=False, kind="mergesort")

        fold_counts = np.zeros(n_folds, dtype=np.int64)
        for _, row in grp_counts.iterrows():
            pid = str(row["patient_id"])
            n_img = int(row["n"])
            # Tie-break deterministically by smallest current count then rng index
            target_fold = int(np.argmin(fold_counts))
            patient_to_fold[pid] = target_fold
            fold_counts[target_fold] += n_img

    work_df["fold"] = work_df["patient_id"].map(patient_to_fold).astype(int)

    # Verify zero patient overlap across all outer folds
    n_leaked_outer = int((work_df.groupby("patient_id")["fold"].nunique() > 1).sum())
    if n_leaked_outer > 0:
        raise RuntimeError(f"K-FOLD DATA LEAKAGE DETECTED! {n_leaked_outer} patients span multiple folds.")

    folds_dict = {}
    for k in range(n_folds):
        val_k = (k + 1) % n_folds
        fdf = work_df.copy()
        fdf["split"] = np.where(
            fdf["fold"] == k, "test",
            np.where(fdf["fold"] == val_k, "val", "train")
        )
        split_order = {"train": 0, "val": 1, "test": 2}
        fdf = fdf.sort_values(by=["split"], key=lambda s: s.map(split_order)).reset_index(drop=True)
        audit = verify_no_patient_leakage(fdf, raise_on_leak=True)
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            fdf.to_csv(Path(save_dir) / f"splits_fold_{k}.csv", index=False)
            with open(Path(save_dir) / f"split_audit_fold_{k}.json", "w", encoding="utf-8") as f:
                json.dump(audit, f, indent=2)
        folds_dict[k] = fdf

    print(
        f"[KFOLD AUDIT] Leak-free=True | Folds={n_folds} | Images={len(work_df)} "
        f"| Unique patients={work_df['patient_id'].nunique()} | Leaked groups=0"
    )
    return folds_dict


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
