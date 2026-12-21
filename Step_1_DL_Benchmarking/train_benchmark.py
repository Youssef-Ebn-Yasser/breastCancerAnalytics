"""
Stage 1: Deep Learning Model Benchmarking on the Original BUSI Ultrasound Dataset.

Trains and evaluates:
1. EfficientNetV2
2. ConvNeXt
3. Swin Transformer

Computes: Accuracy, Sensitivity, Specificity, F1-score, AUC.
Saves the best checkpoint for each architecture and selects the overall best classifier
for Stage 3 integration.
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

if "Step1Config" not in globals():
    try:
        from .config import Step1Config
    except ImportError:
        from config import Step1Config

if "create_dataloaders" not in globals():
    try:
        from .dataset import (
            compute_class_weights,
            create_dataloaders,
            create_stratified_splits,
            find_busi_dataset,
            scan_busi_directory,
        )
    except ImportError:
        from dataset import (
            compute_class_weights,
            create_dataloaders,
            create_stratified_splits,
            find_busi_dataset,
            scan_busi_directory,
        )

if "compute_classification_metrics" not in globals() or "find_optimal_binary_threshold" not in globals():
    try:
        from .metrics import (
            compute_classification_metrics,
            find_optimal_binary_threshold,
            format_metrics_table,
        )
    except ImportError:
        from metrics import (
            compute_classification_metrics,
            find_optimal_binary_threshold,
            format_metrics_table,
        )

if "build_model" not in globals() or "set_dsbn_domains" not in globals():
    try:
        from .models import build_model, convert_to_dsbn, set_dsbn_domains
    except ImportError:
        from models import build_model, convert_to_dsbn, set_dsbn_domains


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer,
    device: torch.device,
    scaler,
    use_amp: bool,
    grad_clip_norm: float,
) -> float:
    model.train()
    running_loss = 0.0
    total = 0

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        if len(batch) >= 3:
            set_dsbn_domains(model, batch[2].to(device, non_blocking=True))

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        total += images.size(0)

    return running_loss / max(total, 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    threshold: float = 0.50,
    return_arrays: bool = False,
):
    model.eval()
    running_loss = 0.0
    total = 0
    all_targets, all_preds, all_probs = [], [], []

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        if len(batch) >= 3:
            set_dsbn_domains(model, batch[2].to(device, non_blocking=True))

        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        running_loss += loss.item() * images.size(0)
        total += images.size(0)
        all_targets.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    metrics = compute_classification_metrics(
        y_true, y_pred, y_prob, num_classes=num_classes, threshold=threshold
    )
    avg_loss = running_loss / max(total, 1)
    if return_arrays:
        return avg_loss, metrics, y_true, y_prob
    return avg_loss, metrics


def train_and_evaluate_single_model(
    model_name: str,
    train_loader,
    val_loader,
    test_loader,
    class_weights: torch.Tensor,
    cfg: Step1Config,
    device: torch.device,
    checkpoint_path: Path,
    use_dsbn: bool = False,
    num_domains: int = 6,
) -> Dict[str, float]:
    """Train a single architecture and evaluate best weights on test set."""
    # Reset RNG immediately before EVERY model so Stage 1 and Stage 3 E1 are 100% identical
    set_seed(cfg.random_seed)
    tag = f"{model_name} (DSBN)" if use_dsbn else model_name
    print(f"\n[STAGE 1] Training model: {tag} (seed={cfg.random_seed})")
    model = build_model(model_name, cfg)
    if use_dsbn:
        n_rep = convert_to_dsbn(model, num_domains=num_domains)
        if n_rep > 0:
            print(f"  [DSBN] Replaced {n_rep} BatchNorm layers with {num_domains}-domain DSBN.")
        else:
            print(f"  [DSBN] Note: {model_name} has no BatchNorm2d layers (uses LayerNorm); running standard.")
    model = model.to(device)

    weight = class_weights.to(device) if cfg.use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.min_lr)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.use_amp and device.type == "cuda")

    best_score = -1.0
    patience_counter = 0

    for epoch in range(1, cfg.num_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, cfg.use_amp, cfg.grad_clip_norm
        )
        val_loss, val_metrics = evaluate_model(model, val_loader, criterion, device, cfg.num_classes)
        scheduler.step()

        score = val_metrics.get(cfg.selection_metric, val_metrics["f1_score"])
        if np.isnan(score):
            score = val_metrics["f1_score"]

        print(
            f"  Epoch {epoch:02d}/{cfg.num_epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | Val F1: {val_metrics['f1_score']:.4f} | "
            f"Val AUC: {val_metrics['auc']:.4f}"
        )

        if score > best_score:
            best_score = score
            patience_counter = 0
            os.makedirs(checkpoint_path.parent, exist_ok=True)
            torch.save({
                "model_name": model_name,
                "seed": int(cfg.random_seed),
                "use_dsbn": bool(use_dsbn),
                "state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "epoch": epoch,
            }, checkpoint_path)
        else:
            patience_counter += 1
            if cfg.use_early_stopping and patience_counter >= cfg.early_stopping_patience:
                print(f"  Early stopping triggered at epoch {epoch}.")
                break

    # Load best checkpoint and evaluate on test set using standard 0.50 threshold
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    _, test_metrics = evaluate_model(
        model, test_loader, criterion, device, cfg.num_classes, threshold=0.50
    )

    result = {
        "model": model_name,
        "accuracy": test_metrics["accuracy"],
        "sensitivity": test_metrics["sensitivity"],
        "specificity": test_metrics["specificity"],
        "precision": test_metrics["precision"],
        "f1_score": test_metrics["f1_score"],
        "auc": test_metrics["auc"],
        "seed": cfg.random_seed,
        "checkpoint_path": str(checkpoint_path),
    }
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 1: Deep Learning Benchmarking on Original BUSI Dataset")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to BUSI dataset directory")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    cfg = Step1Config()
    if args.epochs is not None:
        cfg.num_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.seed is not None:
        cfg.random_seed = args.seed

    set_seed(cfg.random_seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[STAGE 1] Running on device: {device} | Random Seed: {cfg.random_seed}")

    data_dir = args.data_dir if args.data_dir else find_busi_dataset()
    raw_df = scan_busi_directory(data_dir, class_names=cfg.class_names)
    # Sync num_classes & class_names to match the loaded dataset (e.g., 2 classes for BUS_UC or 3 for BUSI)
    present_classes = tuple(
        raw_df.sort_values("label")["label_name"].drop_duplicates().tolist()
    )
    cfg.class_names = present_classes
    cfg.num_classes = len(present_classes)
    splits_df = create_stratified_splits(
        raw_df,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        random_seed=cfg.random_seed,
        save_path=cfg.splits_csv,
    )

    train_df = splits_df[splits_df["split"] == "train"]
    class_weights = compute_class_weights(train_df, num_classes=cfg.num_classes)
    train_loader, val_loader, test_loader = create_dataloaders(splits_df, cfg)

    results = []
    for model_name in cfg.models_to_benchmark:
        ckpt_path = cfg.checkpoint_dir / f"{model_name}_best.pt"
        res = train_and_evaluate_single_model(
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            class_weights=class_weights,
            cfg=cfg,
            device=device,
            checkpoint_path=ckpt_path,
        )
        results.append(res)

    results_df = pd.DataFrame(results)
    results_df.to_csv(cfg.results_csv, index=False)
    print("\n" + format_metrics_table(results))

    # Select best classifier by selection_metric (fallback to f1_score)
    metric_col = cfg.selection_metric if not results_df[cfg.selection_metric].isna().all() else "f1_score"
    best_row = results_df.sort_values(by=metric_col, ascending=False).iloc[0].to_dict()
    with open(cfg.best_model_json, "w", encoding="utf-8") as f:
        json.dump(best_row, f, indent=2)

    print(f"\n[STAGE 1] Best Classifier Selected: {best_row['model']} ({metric_col}={best_row[metric_col]:.4f})")
    print(f"[STAGE 1] Results saved to: {cfg.results_csv}")


if __name__ == "__main__":
    main()
