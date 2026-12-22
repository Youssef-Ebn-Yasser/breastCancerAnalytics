"""
Stage 3: Controlled 6-Experiment Ablation Study (E1 - E6).

Evaluates the impact of the Mask-Free Intelligent Adaptive Image Enhancement Agent
and the proposed Quality-Guided Safety Verification module (E6):

  Experiment | Training Images        | Testing Images                         | Weights Shared
  -----------+------------------------+----------------------------------------+----------------
  E1         | Original Images        | Original Images                        | Stage 1 (orig)
  E2         | Fixed Enhancement (A2) | Fixed Enhancement (A2)                 | Trained (fixed)
  E3         | Original Images        | Agent-Enhanced (Mask-Free)             | Same as E1
  E4         | Agent-Enhanced         | Original Images                        | Same as E5
  E5         | Agent-Enhanced         | Agent-Enhanced (Mask-Free)             | Trained (agent)
  E6         | Original Images        | Safety-Verified Agent (Accept/Rollback)| Same as E1

Also computes:
  - 95% Stratified Bootstrap Confidence Intervals (2,000 resamples)
  - McNemar's test & DeLong / Paired Bootstrap ROC-AUC significance tests
  - E6 Safety Verification acceptance/rollback statistics & reasons
  - End-to-end inference efficiency (ms/image & FPS)
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if "Step1Config" not in globals():
    from Step_1_DL_Benchmarking.config import Step1Config
if "create_dataloaders" not in globals() or "scan_busi_directory" not in globals():
    from Step_1_DL_Benchmarking.dataset import (
        build_transforms,
        compute_class_weights,
        create_dataloaders,
        create_stratified_splits,
        scan_busi_directory,
        verify_no_patient_leakage,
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
        from .config import ABLATION_EXPERIMENTS, EXTRA_FIXED_BASELINES, Step3Config
    except ImportError:
        from config import ABLATION_EXPERIMENTS, EXTRA_FIXED_BASELINES, Step3Config

if "run_ablation_statistical_suite" not in globals():
    try:
        from .statistical_analysis import run_ablation_statistical_suite
    except ImportError:
        from statistical_analysis import run_ablation_statistical_suite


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
    Create strictly MASK-FREE image_preprocessor(gray_uint8, mask=None)
    for 'original', 'fixed', 'agent', or 'agent_safe' (E6).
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
    if mode in ("agent", "agent_safe"):
        use_safe = (mode == "agent_safe")
        if return_domain:
            def _agent_with_domain(img, mask=None):
                # Enforce mask=None strictly for mask-free online inference
                enh, meta = agent.enhance(img, mask=None, return_metadata=True, use_safety_verification=use_safe)
                return enh, _action_to_domain_id(meta["action_id"])
            return _agent_with_domain
        return lambda img, mask=None: agent.enhance(
            img, mask=None, return_metadata=False, use_safety_verification=use_safe
        )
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
    """Generate grouped bar chart comparing Accuracy, Precision, Recall, and F1-score across E1-E6."""
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = np.arange(len(results_df))
    width = 0.19

    plt.figure(figsize=(13, 6))
    for i, (m, lbl) in enumerate(zip(metrics, labels)):
        plt.bar(x + (i - 1.5) * width, results_df[m].values, width, label=lbl)

    plt.xticks(x, results_df["experiment"].values, fontsize=11, fontweight="bold")
    plt.ylim(0.0, 1.05)
    plt.ylabel("Score")
    plt.title("Stage 3 Ablation Study (E1 - E7): Classification Performance Comparison", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def benchmark_e6_safety_and_timing(
    test_df: pd.DataFrame,
    agent: AdaptiveEnhancementAgent,
    model: nn.Module,
    step1_cfg: Step1Config,
    device: torch.device,
) -> tuple:
    """
    Collect exact E6 safety verification statistics (accept/rollback + reasons) and
    end-to-end per-image inference latency (IQA, Tree, Enhance, Safety, Classifier, Total).
    """
    transform = build_transforms(step1_cfg, is_train=False)
    model.eval()
    timing_rows = []
    reason_counter = Counter()
    n_non_a0 = 0
    n_accepted = 0
    n_rolled_back = 0

    for _, row in test_df.iterrows():
        img = cv2.imread(row["file_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        enh, meta = agent.enhance(img, mask=None, return_metadata=True, use_safety_verification=True)

        if meta["proposed_action_id"] != "A0":
            n_non_a0 += 1
            if meta["safety_rollback"]:
                n_rolled_back += 1
                for r in meta["rollback_reasons"]:
                    reason_counter[r] += 1
            else:
                n_accepted += 1

        t_cls = time.perf_counter()
        rgb = cv2.cvtColor(enh, cv2.COLOR_GRAY2RGB)
        t_img = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.synchronize()
            _ = model(t_img)
            if device.type == "cuda":
                torch.cuda.synchronize()
        cls_ms = (time.perf_counter() - t_cls) * 1000.0

        t_rec = dict(meta["timing_ms"])
        t_rec["classifier_ms"] = cls_ms
        t_rec["total_e2e_ms"] = t_rec["total_agent_ms"] + cls_ms
        timing_rows.append(t_rec)

    safety_rows = [
        {"metric": "total_test_images", "value": int(len(timing_rows))},
        {"metric": "proposed_enhancements_non_A0", "value": int(n_non_a0)},
        {"metric": "safety_accepted_non_A0", "value": int(n_accepted)},
        {"metric": "safety_rolled_back_to_A0", "value": int(n_rolled_back)},
        {"metric": "acceptance_rate_pct", "value": round(100.0 * n_accepted / max(n_non_a0, 1), 2)},
        {"metric": "rollback_rate_pct", "value": round(100.0 * n_rolled_back / max(n_non_a0, 1), 2)},
    ]
    for r_name, r_cnt in reason_counter.most_common():
        safety_rows.append({"metric": f"rollback_reason:{r_name}", "value": int(r_cnt)})

    t_df = pd.DataFrame(timing_rows)
    timing_summary = pd.DataFrame({
        "component": list(t_df.columns),
        "mean_ms": [float(t_df[c].mean()) for c in t_df.columns],
        "std_ms": [float(t_df[c].std()) for c in t_df.columns],
        "p95_ms": [float(np.percentile(t_df[c], 95)) for c in t_df.columns],
    })
    return pd.DataFrame(safety_rows), timing_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 3: Run 7-Experiment Ablation Study (E1 - E7)")
    parser.add_argument("--model", type=str, default=None, help="Override best classifier name from Stage 1")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional dataset directory (if splits CSV absent)")
    parser.add_argument("--splits-csv", type=str, default=None, help="Optional path to Stage 1 busi_splits.csv")
    parser.add_argument("--fixed-action", type=str, default=None, help="Fixed enhancement action ID for E2 (default: A2)")
    parser.add_argument("--extra-baselines", action="store_true", help="Also run fixed Bilateral (E2_A1) and SRAD (E2_A5) baselines")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--local-contrast-ref", type=float, default=None, help="Override Step2 local_contrast_max_ref")
    parser.add_argument("--safety-psnr-min", type=float, default=None, help="Override Step2 safety_psnr_min (dB)")
    parser.add_argument("--safety-speckle-max", type=float, default=None, help="Override Step2 safety_max_speckle_increase")
    parser.add_argument("--use-dsbn", action="store_true", help="Enable optional Domain-Specific BatchNorm (default: False)")
    parser.add_argument("--no-reuse-stage1", action="store_true", help="Force re-training E1 instead of reusing Stage 1 weights")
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
    if args.local_contrast_ref is not None:
        step2_cfg.local_contrast_max_ref = float(args.local_contrast_ref)
    if args.safety_psnr_min is not None:
        step2_cfg.safety_psnr_min = float(args.safety_psnr_min)
    if args.safety_speckle_max is not None:
        step2_cfg.safety_max_speckle_increase = float(args.safety_speckle_max)
    if args.no_reuse_stage1:
        step3_cfg.reuse_stage1_checkpoint = False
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
        splits_df = pd.read_csv(step3_cfg.stage1_splits_csv, dtype={"patient_id": str, "image_id": str})
        verify_no_patient_leakage(splits_df, raise_on_leak=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_model_name = resolve_best_model_name(step3_cfg, args.model)
    agent = AdaptiveEnhancementAgent(model_path=step3_cfg.stage2_agent_model_path, cfg=step2_cfg)

    present_classes = tuple(
        splits_df.sort_values("label")["label_name"].drop_duplicates().tolist()
    )
    step1_cfg.class_names = present_classes
    step1_cfg.num_classes = len(present_classes)
    train_df = splits_df[splits_df["split"] == "train"]
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    class_weights = compute_class_weights(train_df, num_classes=step1_cfg.num_classes)

    suffix = "_dsbn" if use_dsbn else ""
    tag = f"{best_model_name}{suffix}"
    print(
        f"[STAGE 3] Classifier: {best_model_name} | DSBN: {use_dsbn} | Seed: {step3_cfg.random_seed} | "
        f"Reuse Stage 1 ckpt: {step3_cfg.reuse_stage1_checkpoint} | "
        f"Fixed (E2): {step3_cfg.fixed_enhancement_action} ({ACTION_NAMES[step3_cfg.fixed_enhancement_action]})"
    )

    # Cache trained checkpoints by train_mode so E1/E3/E6 share the EXACT SAME Original-trained model
    # and E4/E5 share the EXACT SAME Agent-trained model (strictly controlled ablation).
    trained_ckpts = {}
    stage1_orig_ckpt = step3_cfg.stage1_checkpoint_dir / f"{best_model_name}_best.pt"
    if step3_cfg.reuse_stage1_checkpoint and (not use_dsbn) and stage1_orig_ckpt.exists():
        cand = torch.load(stage1_orig_ckpt, map_location="cpu")
        if int(cand.get("seed", step3_cfg.random_seed)) == int(step3_cfg.random_seed):
            trained_ckpts["original"] = stage1_orig_ckpt
            print(f"[STAGE 3] Reusing EXACT Stage 1 checkpoint for E1/E3/E6: {stage1_orig_ckpt}")

    ablation_rows = []
    exp_preds = {}
    exp_probs = {}
    y_true_ref = None
    num_domains = len(ACTION_NAMES)

    experiments_to_run = dict(ABLATION_EXPERIMENTS)
    if args.extra_baselines:
        for base_id, base_action in EXTRA_FIXED_BASELINES.items():
            experiments_to_run[base_id] = {
                "name": f"{base_id}_Fixed_{base_action}_Train_Test",
                "train_mode": f"fixed_{base_action}",
                "test_mode": f"fixed_{base_action}",
                "fixed_action": base_action,
                "description": f"Extra Fixed Baseline ({base_action}: {ACTION_NAMES.get(base_action, base_action)})",
            }

    for exp_id, exp_cfg in experiments_to_run.items():
        train_mode = exp_cfg["train_mode"]
        test_mode = exp_cfg["test_mode"]
        local_fixed_action = exp_cfg.get("fixed_action", step3_cfg.fixed_enhancement_action)
        eff_train_mode = "fixed" if train_mode.startswith("fixed_") else train_mode
        eff_test_mode = "fixed" if test_mode.startswith("fixed_") else test_mode
        print(f"\n[STAGE 3] Running {exp_id}: Train={train_mode} | Test={test_mode}")

        train_prep = build_preprocessor(eff_train_mode, agent, step2_cfg, local_fixed_action, return_domain=use_dsbn)
        test_prep = build_preprocessor(eff_test_mode, agent, step2_cfg, local_fixed_action, return_domain=use_dsbn)

        train_loader, val_loader, _ = create_dataloaders(
            splits_df, step1_cfg, train_preprocessor=train_prep, eval_preprocessor=train_prep, return_domain=use_dsbn
        )
        _, test_domain_val_loader, test_loader = create_dataloaders(
            splits_df, step1_cfg, train_preprocessor=train_prep, eval_preprocessor=test_prep, return_domain=use_dsbn
        )

        ckpt_path = step3_cfg.checkpoint_dir / f"{tag}_trained_on_{train_mode}.pt"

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

        # Load exact checkpoint for this train_mode and evaluate on this experiment's test_loader
        model = build_model(best_model_name, step1_cfg)
        if use_dsbn:
            convert_to_dsbn(model, num_domains=num_domains)
        model = model.to(device)
        ckpt = torch.load(trained_ckpts[train_mode], map_location=device)
        model.load_state_dict(ckpt["state_dict"])

        # For E3/E6/E7 with DSBN, calibrate per-action BN stats on unlabeled agent val split (AdaBN)
        if use_dsbn and eff_train_mode == "original" and eff_test_mode in ("agent", "agent_safe"):
            print(f"  [DSBN] Calibrating per-action BN stats on unlabeled {eff_test_mode} validation split (AdaBN)...")
            calibrate_dsbn_from_loader(model, test_domain_val_loader, device, source_domain=0)

        weight = class_weights.to(device) if step1_cfg.use_class_weights else None
        criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=step1_cfg.label_smoothing)
        _, metrics, y_true, y_prob = evaluate_model(
            model, test_loader, criterion, device, step1_cfg.num_classes,
            threshold=0.50, return_arrays=True,
        )
        y_pred = (y_prob[:, 1] >= 0.50).astype(int) if step1_cfg.num_classes == 2 else np.argmax(y_prob, axis=1)
        y_true_ref = y_true
        exp_preds[exp_id] = y_pred
        exp_probs[exp_id] = y_prob

        # For E6 / E7, collect safety rollback statistics and end-to-end latency breakdown
        if exp_id in ("E6", "E7"):
            safety_df, timing_df = benchmark_e6_safety_and_timing(
                test_df, agent, model, step1_cfg, device
            )
            tag_exp = exp_id.lower()
            safety_csv = step3_cfg.output_dir / f"stage3_{tag_exp}_safety_stats_{tag}.csv"
            safety_df.to_csv(safety_csv, index=False)
            if exp_id == "E6":
                timing_csv = step3_cfg.output_dir / f"stage3_inference_timing_{tag}.csv"
                timing_df.to_csv(timing_csv, index=False)
                e2e_ms = float(timing_df.loc[timing_df["component"] == "total_e2e_ms", "mean_ms"].iloc[0])
                print(f"  [EFFICIENCY] Mean End-to-End Latency: {e2e_ms:.2f} ms/img ({1000.0 / max(e2e_ms, 1e-6):.1f} FPS)")
            print(f"  [{exp_id} SAFETY] Stats saved to: {safety_csv}")
            print(safety_df.to_string(index=False))

        ablation_rows.append({
            "seed": step3_cfg.random_seed,
            "experiment": exp_id,
            "model": best_model_name,
            "use_dsbn": use_dsbn,
            "training_data": train_mode,
            "testing_data": test_mode,
            "checkpoint_used": Path(trained_ckpts[train_mode]).name,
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

    model_csv = step3_cfg.output_dir / f"stage3_ablation_{tag}.csv"
    model_png = step3_cfg.output_dir / f"stage3_ablation_{tag}.png"
    results_df.to_csv(model_csv, index=False)
    plot_ablation_results(results_df, model_png)

    # Save per-sample predictions & run Bootstrap CIs + McNemar + DeLong/Bootstrap AUC tests
    npz_path = step3_cfg.output_dir / f"stage3_predictions_{tag}.npz"
    np.savez(
        npz_path,
        y_true=y_true_ref,
        image_ids=np.array(test_df["image_id"].astype(str).tolist()),
        patient_ids=np.array(test_df["patient_id"].astype(str).tolist()),
        **{f"pred_{k}": v for k, v in exp_preds.items()},
        **{f"prob_{k}": v for k, v in exp_probs.items()},
    )
    ci_df, tests_df = run_ablation_statistical_suite(
        y_true_ref, exp_preds, exp_probs,
        num_classes=step1_cfg.num_classes,
        n_resamples=step3_cfg.bootstrap_n_resamples,
        random_seed=step3_cfg.random_seed,
    )
    ci_csv = step3_cfg.output_dir / f"stage3_bootstrap_ci_{tag}.csv"
    tests_csv = step3_cfg.output_dir / f"stage3_statistical_tests_{tag}.csv"
    ci_df.to_csv(ci_csv, index=False)
    tests_df.to_csv(tests_csv, index=False)

    print("\n" + "=" * 80)
    print(f"STAGE 3 ABLATION STUDY RESULTS (E1 - E7) | {tag}")
    print("=" * 80)
    print(results_df.drop(columns=["checkpoint_used"]).to_string(index=False))
    print("\n[STATISTICAL SIGNIFICANCE TESTS]")
    print(tests_df.to_string(index=False))
    print(f"\n[STAGE 3] Saved results to: {model_csv}")
    print(f"[STAGE 3] Saved 95% bootstrap CIs to: {ci_csv}")
    print(f"[STAGE 3] Saved significance tests to: {tests_csv}")


if __name__ == "__main__":
    main()
