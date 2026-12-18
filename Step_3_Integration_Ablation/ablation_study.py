"""
Stage 3: Ablation Study (Experiments E1 - E5).

Evaluates the impact of the Intelligent Adaptive Image Enhancement Agent during
training and testing using the best Deep Learning classifier from Stage 1:

  Experiment | Training Images        | Testing Images
  -----------+------------------------+-----------------------
  E1         | Original Images        | Original Images
  E2         | Fixed Enhancement      | Fixed Enhancement
  E3         | Original Images        | Agent-Enhanced Images
  E4         | Agent-Enhanced Images  | Original Images
  E5         | Agent-Enhanced Images  | Agent-Enhanced Images

Metrics computed for every experiment:
  Accuracy, Precision, Recall (Sensitivity), Specificity, F1-score, AUC.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if "Step1Config" not in globals():
    from Step_1_DL_Benchmarking.config import Step1Config
if "create_dataloaders" not in globals() or "scan_busi_directory" not in globals():
    from Step_1_DL_Benchmarking.dataset import (
        compute_class_weights,
        create_dataloaders,
        create_stratified_splits,
        scan_busi_directory,
    )
if "build_model" not in globals() or "convert_to_dsbn" not in globals():
    from Step_1_DL_Benchmarking.models import (
        build_model,
        calibrate_dsbn_from_loader,
        convert_to_dsbn,
    )
if "train_and_evaluate_single_model" not in globals():
    from Step_1_DL_Benchmarking.train_benchmark import (
        evaluate_model,
        set_seed,
        train_and_evaluate_single_model,
    )
if "AdaptiveEnhancementAgent" not in globals():
    from Step_2_Adaptive_Enhancement_Agent.agent_pipeline import AdaptiveEnhancementAgent
if "Step2Config" not in globals() or "ACTION_NAMES" not in globals():
    from Step_2_Adaptive_Enhancement_Agent.config import ACTION_NAMES, Step2Config
if "apply_enhancement_action" not in globals():
    from Step_2_Adaptive_Enhancement_Agent.enhancements import apply_enhancement_action

if "Step3Config" not in globals() or "ABLATION_EXPERIMENTS" not in globals():
    try:
        from .config import ABLATION_EXPERIMENTS, Step3Config
    except ImportError:
        from config import ABLATION_EXPERIMENTS, Step3Config


def _action_to_domain_id(action_id: str) -> int:
    try:
        return int(action_id.strip().upper().lstrip("A"))
    except ValueError:
        return 0


def build_preprocessor(
    mode: str,
    agent: AdaptiveEnhancementAgent,
    step2_cfg: Step2Config,
    fixed_action: str,
    return_domain: bool = False,
) -> Optional[Callable]:
    """
    Create image_preprocessor(gray_uint8, mask) -> enhanced_gray_uint8
    (or (enhanced_gray_uint8, domain_id) when return_domain=True for DSBN).
    """
    if mode == "original":
        if return_domain:
            return lambda img, mask=None: (img, 0)
        return None
    if mode == "fixed":
        dom = _action_to_domain_id(fixed_action)
        if return_domain:
            return lambda img, mask=None: (apply_enhancement_action(img, fixed_action, step2_cfg), dom)
        return lambda img, mask=None: apply_enhancement_action(img, fixed_action, step2_cfg)
    if mode == "agent":
        if return_domain:
            def _agent_with_domain(img, mask=None):
                enh, meta = agent.enhance(img, mask=mask, return_metadata=True)
                return enh, _action_to_domain_id(meta["action_id"])
            return _agent_with_domain
        return lambda img, mask=None: agent.enhance(img, mask=mask, return_metadata=False)
    raise ValueError(f"Unknown preprocessing mode: {mode}")


def resolve_best_model_name(step3_cfg: Step3Config, override_model: Optional[str]) -> str:
    if override_model:
        return override_model
    if step3_cfg.stage1_best_model_json.exists():
        with open(step3_cfg.stage1_best_model_json, "r", encoding="utf-8") as f:
            summary = json.load(f)
        return summary["model"]
    return step3_cfg.default_best_model


def plot_ablation_results(results_df: pd.DataFrame, save_path: Path) -> None:
    """Generate grouped bar chart comparing Accuracy, Precision, Recall, and F1-score across E1-E5."""
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = np.arange(len(results_df))
    width = 0.18

    plt.figure(figsize=(12, 6))
    for i, (m, lbl) in enumerate(zip(metrics, labels)):
        plt.bar(x + (i - 1.5) * width, results_df[m].values, width, label=lbl)

    plt.xticks(x, results_df["experiment"].values, fontsize=11, fontweight="bold")
    plt.ylim(0.0, 1.05)
    plt.ylabel("Score")
    plt.title("Stage 3 Ablation Study (E1 - E5): Classification Performance Comparison", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 3: Run 5-Experiment Ablation Study (E1 - E5)")
    parser.add_argument("--model", type=str, default=None, help="Override best classifier name from Stage 1")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional dataset directory (if splits CSV absent)")
    parser.add_argument("--splits-csv", type=str, default=None, help="Optional path to Stage 1 busi_splits.csv")
    parser.add_argument("--fixed-action", type=str, default=None, help="Fixed enhancement action ID for E2 (default: A2)")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--use-dsbn", action="store_true", help="Enable optional Domain-Specific BatchNorm (default: False)")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    step1_cfg = Step1Config()
    step2_cfg = Step2Config()
    step3_cfg = Step3Config()

    if args.splits_csv:
        step3_cfg.stage1_splits_csv = Path(args.splits_csv)
    if args.fixed_action:
        step3_cfg.fixed_enhancement_action = args.fixed_action.upper()
    if args.epochs is not None:
        step3_cfg.num_epochs = args.epochs
    if args.batch_size is not None:
        step3_cfg.batch_size = args.batch_size
    if args.seed is not None:
        step3_cfg.random_seed = args.seed
        step1_cfg.random_seed = args.seed
    use_dsbn = bool(args.use_dsbn)

    # Sync shared training hyperparameters into step1_cfg used by trainer
    step1_cfg.num_epochs = step3_cfg.num_epochs
    step1_cfg.batch_size = step3_cfg.batch_size
    step1_cfg.learning_rate = step3_cfg.learning_rate
    step1_cfg.weight_decay = step3_cfg.weight_decay
    step1_cfg.drop_path_rate = step3_cfg.drop_path_rate
    step1_cfg.label_smoothing = step3_cfg.label_smoothing
    step1_cfg.grad_clip_norm = step3_cfg.grad_clip_norm
    step1_cfg.min_lr = step3_cfg.min_lr
    step1_cfg.use_early_stopping = step3_cfg.use_early_stopping
    step1_cfg.early_stopping_patience = step3_cfg.early_stopping_patience
    step1_cfg.selection_metric = step3_cfg.selection_metric

    os.makedirs(step3_cfg.output_dir, exist_ok=True)
    os.makedirs(step3_cfg.checkpoint_dir, exist_ok=True)

    if not step3_cfg.stage1_splits_csv.exists():
        if args.data_dir:
            raw_df = scan_busi_directory(args.data_dir, class_names=step1_cfg.class_names)
            splits_df = create_stratified_splits(
                raw_df,
                train_ratio=step1_cfg.train_ratio,
                val_ratio=step1_cfg.val_ratio,
                test_ratio=step1_cfg.test_ratio,
                random_seed=step3_cfg.random_seed,
                save_path=step3_cfg.stage1_splits_csv,
            )
        else:
            raise FileNotFoundError(
                f"Stage 1 splits not found at {step3_cfg.stage1_splits_csv}. "
                "Run Stage 1 first or pass --data-dir."
            )
    else:
        splits_df = pd.read_csv(step3_cfg.stage1_splits_csv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_model_name = resolve_best_model_name(step3_cfg, args.model)
    agent = AdaptiveEnhancementAgent(model_path=step3_cfg.stage2_agent_model_path, cfg=step2_cfg)

    present_classes = tuple(
        splits_df.sort_values("label")["label_name"].drop_duplicates().tolist()
    )
    step1_cfg.class_names = present_classes
    step1_cfg.num_classes = len(present_classes)
    train_df = splits_df[splits_df["split"] == "train"]
    class_weights = compute_class_weights(train_df, num_classes=step1_cfg.num_classes)

    suffix = "_dsbn" if use_dsbn else ""
    print(f"[STAGE 3] Classifier: {best_model_name} | DSBN: {use_dsbn} | Seed: {step3_cfg.random_seed} | "
          f"Fixed Baseline (E2): {step3_cfg.fixed_enhancement_action} ({ACTION_NAMES[step3_cfg.fixed_enhancement_action]})")

    # Cache trained checkpoints by train_mode so E1/E3 share the Original-trained model
    # and E4/E5 share the Agent-trained model (fair, controlled ablation)
    trained_ckpts = {}
    ablation_rows = []
    num_domains = len(ACTION_NAMES)

    for exp_id, exp_cfg in ABLATION_EXPERIMENTS.items():
        train_mode = exp_cfg["train_mode"]
        test_mode = exp_cfg["test_mode"]
        print(f"\n[STAGE 3] Running {exp_id}: Train={train_mode} | Test={test_mode}")

        train_prep = build_preprocessor(train_mode, agent, step2_cfg, step3_cfg.fixed_enhancement_action, return_domain=use_dsbn)
        test_prep = build_preprocessor(test_mode, agent, step2_cfg, step3_cfg.fixed_enhancement_action, return_domain=use_dsbn)

        # Validation matches training distribution during model selection
        train_loader, val_loader, _ = create_dataloaders(
            splits_df, step1_cfg, train_preprocessor=train_prep, eval_preprocessor=train_prep, return_domain=use_dsbn
        )
        _, test_domain_val_loader, test_loader = create_dataloaders(
            splits_df, step1_cfg, train_preprocessor=train_prep, eval_preprocessor=test_prep, return_domain=use_dsbn
        )

        ckpt_path = step3_cfg.checkpoint_dir / f"{best_model_name}{suffix}_trained_on_{train_mode}.pt"

        if train_mode not in trained_ckpts:
            set_seed(step3_cfg.random_seed)
            train_and_evaluate_single_model(
                model_name=best_model_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                class_weights=class_weights,
                cfg=step1_cfg,
                device=device,
                checkpoint_path=ckpt_path,
                use_dsbn=use_dsbn,
                num_domains=num_domains,
            )
            trained_ckpts[train_mode] = ckpt_path

        # Evaluate the trained model for this train_mode on this experiment's test_loader
        model = build_model(best_model_name, step1_cfg)
        if use_dsbn:
            convert_to_dsbn(model, num_domains=num_domains)
        model = model.to(device)
        ckpt = torch.load(trained_ckpts[train_mode], map_location=device)
        model.load_state_dict(ckpt["state_dict"])

        # For E3 with DSBN (trained only on Original/A0, tested on Agent), calibrate BN stats on unlabeled agent val split
        if use_dsbn and train_mode == "original" and test_mode == "agent":
            print("  [DSBN] Calibrating per-action BN stats on unlabeled agent-enhanced validation split (AdaBN)...")
            calibrate_dsbn_from_loader(model, test_domain_val_loader, device, source_domain=0)

        weight = class_weights.to(device) if step1_cfg.use_class_weights else None
        criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=step1_cfg.label_smoothing)
        _, metrics = evaluate_model(
            model, test_loader, criterion, device, step1_cfg.num_classes, threshold=0.50
        )

        ablation_rows.append({
            "seed": step3_cfg.random_seed,
            "experiment": exp_id,
            "model": best_model_name,
            "use_dsbn": use_dsbn,
            "training_data": train_mode,
            "testing_data": test_mode,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "specificity": metrics["specificity"],
            "f1_score": metrics["f1_score"],
            "auc": metrics["auc"],
        })

    results_df = pd.DataFrame(ablation_rows)
    results_df.to_csv(step3_cfg.ablation_results_csv, index=False)
    plot_ablation_results(results_df, step3_cfg.ablation_plot_path)

    # Also save model-specific copies so running all 3 models never overwrites previous results
    model_csv = step3_cfg.output_dir / f"stage3_ablation_{best_model_name}{suffix}.csv"
    model_png = step3_cfg.output_dir / f"stage3_ablation_{best_model_name}{suffix}.png"
    results_df.to_csv(model_csv, index=False)
    plot_ablation_results(results_df, model_png)

    print("\n" + "=" * 80)
    print(f"STAGE 3 ABLATION STUDY RESULTS (E1 - E5) | {best_model_name}{suffix}")
    print("=" * 80)
    print(results_df.to_string(index=False))
    print(f"\n[STAGE 3] Saved results to: {model_csv}")
    print(f"[STAGE 3] Saved comparison plot to: {model_png}")


if __name__ == "__main__":
    main()
