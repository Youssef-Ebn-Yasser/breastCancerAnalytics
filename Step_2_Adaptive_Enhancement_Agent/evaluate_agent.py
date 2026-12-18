"""
Stage 2.5: Independent Evaluation of the Adaptive Enhancement Agent.

Evaluates the Decision Tree Agent independently of the deep learning classifier:
1. Decision Prediction Performance (Accuracy, Macro F1, Precision, Recall, Confusion Matrix)
   on the held-out test split against the oracle optimal actions.
2. Before-vs-After Image Quality Evaluation across all IQA metrics (Speckle Index, ENL,
   Local Contrast, CNR, Laplacian Variance, RMS Contrast, Shannon Entropy, SNR,
   Composite Quality Score) and Structural Preservation (SSIM, PSNR).
"""

import argparse
import os
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

if "Step2Config" not in globals() or "AGENT_FEATURE_COLS" not in globals():
    try:
        from .config import ACTION_NAMES, AGENT_FEATURE_COLS, Step2Config
    except ImportError:
        from config import ACTION_NAMES, AGENT_FEATURE_COLS, Step2Config

if "apply_enhancement_action" not in globals():
    try:
        from .enhancements import apply_enhancement_action
    except ImportError:
        from enhancements import apply_enhancement_action

if "extract_agent_quality_features" not in globals():
    try:
        from .iqa_features import compute_structural_preservation, extract_agent_quality_features
    except ImportError:
        from iqa_features import compute_structural_preservation, extract_agent_quality_features


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 2.5: Independent Evaluation of Decision Tree Agent")
    parser.add_argument("--dataset-csv", type=str, default=None, help="Path to agent_training_dataset.csv")
    parser.add_argument("--model-path", type=str, default=None, help="Path to decision_tree_agent.joblib")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    cfg = Step2Config()
    if args.dataset_csv:
        cfg.agent_dataset_csv = Path(args.dataset_csv)
    if args.model_path:
        cfg.tree_model_path = Path(args.model_path)
    if args.seed is not None:
        cfg.random_seed = args.seed

    os.makedirs(cfg.output_dir, exist_ok=True)
    bundle = joblib.load(cfg.tree_model_path)
    clf = bundle["model"]

    df = pd.read_csv(cfg.agent_dataset_csv)
    eval_df = df[df["split"] == "test"].copy() if "split" in df.columns and (df["split"] == "test").any() else df.copy()
    print(f"[STAGE 2.5] Evaluating Decision Tree Agent independently on {len(eval_df)} held-out images...")

    # 1. Agent Action Prediction Metrics
    X_eval = eval_df[AGENT_FEATURE_COLS].values
    y_true = eval_df["best_action"].values
    y_pred = clf.predict(X_eval)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    print(f"\n[STAGE 2.5] Agent Action Selection Accuracy : {acc:.4f}")
    print(f"[STAGE 2.5] Agent Action Selection Macro F1 : {macro_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    labels = sorted(list(set(y_true) | set(y_pred)))
    cm_df = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    cm_df.to_csv(cfg.output_dir / "agent_confusion_matrix.csv")

    # 2. Before-vs-After Image Quality Evaluation
    records = []
    for idx, (_, row) in enumerate(eval_df.iterrows()):
        img = cv2.imread(row["file_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        mask = None
        mask_path = row.get("mask_path", "")
        if isinstance(mask_path, str) and mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        pred_action = y_pred[idx]
        before = extract_agent_quality_features(img, mask=mask, cfg=cfg)
        enhanced = apply_enhancement_action(img, pred_action, cfg)
        after = extract_agent_quality_features(enhanced, mask=mask, cfg=cfg)
        pres = compute_structural_preservation(img, enhanced)

        records.append({
            "image_id": row["image_id"],
            "oracle_action": row["best_action"],
            "predicted_action": pred_action,
            "predicted_action_name": ACTION_NAMES.get(pred_action, pred_action),
            "before_speckle_index": before["speckle_index"],
            "after_speckle_index": after["speckle_index"],
            "before_enl": before["enl"],
            "after_enl": after["enl"],
            "before_local_contrast": before["local_contrast"],
            "after_local_contrast": after["local_contrast"],
            "before_cnr": before["cnr"],
            "after_cnr": after["cnr"],
            "before_laplacian_var": before["laplacian_variance"],
            "after_laplacian_var": after["laplacian_variance"],
            "before_rms_contrast": before["rms_contrast"],
            "after_rms_contrast": after["rms_contrast"],
            "before_shannon_entropy": before["shannon_entropy"],
            "after_shannon_entropy": after["shannon_entropy"],
            "before_snr_db": before["snr_db"],
            "after_snr_db": after["snr_db"],
            "before_composite_quality": before["composite_quality"],
            "after_composite_quality": after["composite_quality"],
            "delta_composite_quality": after["composite_quality"] - before["composite_quality"],
            "ssim": pres["ssim"],
            "psnr": pres["psnr"],
        })

    ba_df = pd.DataFrame(records)
    ba_df.to_csv(cfg.before_after_csv, index=False)

    # Aggregated Summary Table
    summary_rows = [
        {"metric": "Agent Action Accuracy", "before_mean": np.nan, "after_mean": acc, "delta": np.nan},
        {"metric": "Agent Action Macro F1", "before_mean": np.nan, "after_mean": macro_f1, "delta": np.nan},
        {"metric": "Structural Preservation (SSIM)", "before_mean": 1.0, "after_mean": ba_df["ssim"].mean(), "delta": ba_df["ssim"].mean() - 1.0},
        {"metric": "PSNR (dB)", "before_mean": np.nan, "after_mean": ba_df["psnr"].mean(), "delta": np.nan},
    ]
    metric_pairs = [
        ("Speckle Index (Cs)", "before_speckle_index", "after_speckle_index"),
        ("ENL", "before_enl", "after_enl"),
        ("Local Contrast", "before_local_contrast", "after_local_contrast"),
        ("Lesion-to-BG CNR", "before_cnr", "after_cnr"),
        ("Laplacian Variance", "before_laplacian_var", "after_laplacian_var"),
        ("RMS Contrast", "before_rms_contrast", "after_rms_contrast"),
        ("Shannon Entropy", "before_shannon_entropy", "after_shannon_entropy"),
        ("Blind SNR (dB)", "before_snr_db", "after_snr_db"),
        ("Composite Quality Score", "before_composite_quality", "after_composite_quality"),
    ]
    for label, b_col, a_col in metric_pairs:
        b_mean = float(ba_df[b_col].mean())
        a_mean = float(ba_df[a_col].mean())
        summary_rows.append({
            "metric": label,
            "before_mean": b_mean,
            "after_mean": a_mean,
            "delta": a_mean - b_mean,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(cfg.eval_summary_csv, index=False)
    print(f"\n[STAGE 2.5] Saved independent evaluation summary to: {cfg.eval_summary_csv}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
