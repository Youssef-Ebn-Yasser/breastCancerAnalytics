"""
Stage 2.5: Independent Evaluation of the Adaptive Enhancement Agent.

Evaluates BOTH:
  1. Standard Adaptive Enhancement Agent (Mask-Free online inference)
  2. Quality-Guided Safety-Verified Agent (Proposed E6: post-enhancement check + rollback to A0)

Reports:
  - Action selection Accuracy, Macro F1, Precision, Recall, Confusion Matrix vs. Oracle
  - Before-vs-After Image Quality Metrics (Speckle, ENL, Local Contrast, CNR, Sharpness,
    RMS Contrast, Entropy, Blind SNR, Composite Quality, SSIM, PSNR)
  - Offline Clinical Lesion Preservation Metrics (ROI SSIM/PSNR, CNR, Margin Gradient Ratio,
    Lesion Mean Intensity Shift, Posterior Acoustic Shadow Ratio)
  - Safety Verification acceptance/rollback rates and rollback reasons
  - Per-image agent inference latency breakdown (ms) and throughput (FPS)
"""

import argparse
import os
import copy
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

if "Step2Config" not in globals() or "AGENT_FEATURE_COLS" not in globals():
    try:
        from .config import ACTION_IDS, ACTION_NAMES, AGENT_FEATURE_COLS, Step2Config
    except ImportError:
        from config import ACTION_IDS, ACTION_NAMES, AGENT_FEATURE_COLS, Step2Config

if "AdaptiveEnhancementAgent" not in globals():
    try:
        from .agent_pipeline import AdaptiveEnhancementAgent
    except ImportError:
        from agent_pipeline import AdaptiveEnhancementAgent

if "extract_agent_quality_features" not in globals() or "compute_clinical_preservation_metrics" not in globals():
    try:
        from .iqa_features import (
            compute_clinical_preservation_metrics,
            compute_structural_preservation,
            extract_agent_quality_features,
        )
    except ImportError:
        from iqa_features import (
            compute_clinical_preservation_metrics,
            compute_structural_preservation,
            extract_agent_quality_features,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 2.5: Independent Evaluation of Decision Tree Agent")
    parser.add_argument("--dataset-csv", type=str, default=None, help="Path to agent_training_dataset.csv")
    parser.add_argument("--model-path", type=str, default=None, help="Path to decision_tree_agent.joblib")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--local-contrast-ref", type=float, default=None, help="Override local_contrast_max_ref bound")
    parser.add_argument("--safety-psnr-min", type=float, default=None, help="Override safety_psnr_min (dB)")
    parser.add_argument("--safety-speckle-max", type=float, default=None, help="Override safety_max_speckle_increase")
    parser.add_argument("--no-psnr-sweep", action="store_true", help="Skip PSNR threshold sweep CSV export")
    args, _ = parser.parse_known_args()
    return args


def run_safety_psnr_sweep(
    eval_df: pd.DataFrame,
    agent: AdaptiveEnhancementAgent,
    cfg: Step2Config,
    psnr_values=None,
) -> pd.DataFrame:
    """
    Ablate safety_psnr_min across multiple thresholds (e.g., 18/19/20/22 dB) on the
    held-out test split to quantify the acceptance-rate vs. clinical-preservation tradeoff.
    """
    if psnr_values is None:
        psnr_values = getattr(cfg, "safety_psnr_sweep_values", (18.0, 19.0, 20.0, 22.0))

    # Cache loaded images/masks & standard enhanced outputs once for fast sweeping
    cached = []
    for _, row in eval_df.iterrows():
        img = cv2.imread(row["file_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        mask = None
        mask_path = row.get("mask_path", "")
        if isinstance(mask_path, str) and mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        enh_std, meta_std = agent.enhance(img, mask=None, return_metadata=True, use_safety_verification=False)
        before_feats = meta_std["quality_features"]
        cached.append((img, mask, enh_std, meta_std["action_id"], before_feats))

    sweep_rows = []
    orig_psnr = cfg.safety_psnr_min
    try:
        for psnr_thr in psnr_values:
            sweep_cfg = copy.copy(cfg)
            sweep_cfg.safety_psnr_min = float(psnr_thr)
            agent.cfg = sweep_cfg

            n_non_a0 = 0
            n_accepted = 0
            n_rolled_back = 0
            ssims, q_deltas, sp_deltas, roi_ssims, cnr_deltas = [], [], [], [], []
            for img, mask, enh_std, act_id, before_feats in cached:
                if act_id == "A0":
                    enh_out = img
                else:
                    n_non_a0 += 1
                    ok, _, sm = agent.verify_enhancement_safety(img, enh_std, before_feats, act_id)
                    if ok:
                        n_accepted += 1
                        enh_out = enh_std
                    else:
                        n_rolled_back += 1
                        enh_out = img
                after_f = extract_agent_quality_features(enh_out, mask=None, cfg=sweep_cfg, use_mask_for_features=False)
                pres = compute_structural_preservation(img, enh_out)
                ssims.append(pres["ssim"])
                q_deltas.append(after_f["composite_quality"] - before_feats["composite_quality"])
                sp_deltas.append(after_f["speckle_index"] - before_feats["speckle_index"])
                if mask is not None:
                    clin = compute_clinical_preservation_metrics(img, enh_out, mask)
                    if clin["has_valid_lesion"]:
                        roi_ssims.append(clin["lesion_roi_ssim"])
                        cnr_deltas.append(clin["delta_cnr"])

            sweep_rows.append({
                "safety_psnr_min_db": float(psnr_thr),
                "safety_max_speckle_increase": float(sweep_cfg.safety_max_speckle_increase),
                "proposed_non_A0": int(n_non_a0),
                "accepted_non_A0": int(n_accepted),
                "rolled_back_to_A0": int(n_rolled_back),
                "acceptance_rate_pct": round(100.0 * n_accepted / max(n_non_a0, 1), 2),
                "rollback_rate_pct": round(100.0 * n_rolled_back / max(n_non_a0, 1), 2),
                "mean_ssim": round(float(np.mean(ssims)) if ssims else float("nan"), 4),
                "mean_lesion_roi_ssim": round(float(np.mean(roi_ssims)) if roi_ssims else float("nan"), 4),
                "mean_delta_cnr": round(float(np.mean(cnr_deltas)) if cnr_deltas else float("nan"), 4),
                "mean_delta_composite_q": round(float(np.mean(q_deltas)) if q_deltas else float("nan"), 4),
                "mean_delta_speckle_cs": round(float(np.mean(sp_deltas)) if sp_deltas else float("nan"), 4),
            })
    finally:
        cfg.safety_psnr_min = orig_psnr
        agent.cfg = cfg

    return pd.DataFrame(sweep_rows)


def main():
    args = parse_args()
    cfg = Step2Config()
    if args.dataset_csv:
        cfg.agent_dataset_csv = Path(args.dataset_csv)
    if args.model_path:
        cfg.tree_model_path = Path(args.model_path)
    if args.seed is not None:
        cfg.random_seed = args.seed
    if args.local_contrast_ref is not None:
        cfg.local_contrast_max_ref = float(args.local_contrast_ref)
    if args.safety_psnr_min is not None:
        cfg.safety_psnr_min = float(args.safety_psnr_min)
    if args.safety_speckle_max is not None:
        cfg.safety_max_speckle_increase = float(args.safety_speckle_max)

    os.makedirs(cfg.output_dir, exist_ok=True)
    agent = AdaptiveEnhancementAgent(model_path=cfg.tree_model_path, cfg=cfg)
    clf = agent.clf

    df = pd.read_csv(cfg.agent_dataset_csv, dtype={"patient_id": str, "image_id": str})
    eval_df = df[df["split"] == "test"].copy() if "split" in df.columns and (df["split"] == "test").any() else df.copy()
    print(f"[STAGE 2.5] Evaluating Decision Tree Agent independently on {len(eval_df)} held-out images (MASK-FREE)...")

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

    # Save test action distribution (predicted vs oracle)
    t_dist = []
    for aid in ACTION_IDS:
        o_cnt = int((y_true == aid).sum())
        p_cnt = int((y_pred == aid).sum())
        t_dist.append({
            "action_id": aid,
            "action_name": ACTION_NAMES[aid],
            "oracle_count": o_cnt,
            "oracle_pct": round(100.0 * o_cnt / max(len(y_true), 1), 2),
            "predicted_count": p_cnt,
            "predicted_pct": round(100.0 * p_cnt / max(len(y_pred), 1), 2),
        })
    pd.DataFrame(t_dist).to_csv(cfg.output_dir / "test_action_distribution.csv", index=False)

    # 2. Before-vs-After IQA, Safety Verification, Clinical Preservation & Latency
    records = []
    clinical_records = []
    timing_records = []
    rollback_reason_counter = Counter()
    n_non_a0 = 0
    n_accepted = 0
    n_rolled_back = 0

    for idx, (_, row) in enumerate(eval_df.iterrows()):
        img = cv2.imread(row["file_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        # Mask is loaded ONLY for offline CNR & clinical preservation evaluation
        mask = None
        mask_path = row.get("mask_path", "")
        if isinstance(mask_path, str) and mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Standard Agent (strictly mask-free online)
        enh_std, meta_std = agent.enhance(img, mask=None, return_metadata=True, use_safety_verification=False)
        pred_action = meta_std["action_id"]

        # Safety-Verified Agent (strictly mask-free online, proposed E6)
        enh_safe, meta_safe = agent.enhance(img, mask=None, return_metadata=True, use_safety_verification=True)
        timing_records.append(meta_safe["timing_ms"])

        if pred_action != "A0":
            n_non_a0 += 1
            if meta_safe["safety_rollback"]:
                n_rolled_back += 1
                for reason in meta_safe["rollback_reasons"]:
                    rollback_reason_counter[reason] += 1
            else:
                n_accepted += 1

        # Offline evaluation metrics (with mask for CNR & clinical preservation only)
        before = extract_agent_quality_features(img, mask=mask, cfg=cfg, use_mask_for_features=False)
        after = extract_agent_quality_features(enh_std, mask=mask, cfg=cfg, use_mask_for_features=False)
        after_safe = extract_agent_quality_features(enh_safe, mask=mask, cfg=cfg, use_mask_for_features=False)
        pres = compute_structural_preservation(img, enh_std)
        pres_safe = compute_structural_preservation(img, enh_safe)

        records.append({
            "image_id": row["image_id"],
            "oracle_action": row["best_action"],
            "predicted_action": pred_action,
            "predicted_action_name": ACTION_NAMES.get(pred_action, pred_action),
            "safe_effective_action": meta_safe["action_id"],
            "safety_rollback": meta_safe["safety_rollback"],
            "rollback_reasons": ";".join(meta_safe["rollback_reasons"]),
            "before_speckle_index": before["speckle_index"],
            "after_speckle_index": after["speckle_index"],
            "after_safe_speckle_index": after_safe["speckle_index"],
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
            "after_safe_composite_quality": after_safe["composite_quality"],
            "delta_composite_quality": after["composite_quality"] - before["composite_quality"],
            "delta_safe_composite_quality": after_safe["composite_quality"] - before["composite_quality"],
            "ssim": pres["ssim"],
            "psnr": pres["psnr"],
            "safe_ssim": pres_safe["ssim"],
            "safe_psnr": pres_safe["psnr"],
        })

        clin = compute_clinical_preservation_metrics(img, enh_std, mask)
        clin_safe = compute_clinical_preservation_metrics(img, enh_safe, mask)
        if clin["has_valid_lesion"]:
            clinical_records.append({
                "image_id": row["image_id"],
                "predicted_action": pred_action,
                "safety_rollback": meta_safe["safety_rollback"],
                **clin,
                "safe_delta_cnr": clin_safe["delta_cnr"],
                "safe_lesion_roi_ssim": clin_safe["lesion_roi_ssim"],
                "safe_boundary_grad_ratio": clin_safe["boundary_grad_ratio"],
                "safe_lesion_intensity_shift": clin_safe["lesion_intensity_shift"],
                "safe_shadow_ratio_delta": clin_safe["shadow_ratio_delta"],
            })

    ba_df = pd.DataFrame(records)
    ba_df.to_csv(cfg.before_after_csv, index=False)

    # Aggregated IQA Summary Table
    summary_rows = [
        {"metric": "Agent Action Accuracy", "before_mean": np.nan, "after_mean": acc, "delta": np.nan},
        {"metric": "Agent Action Macro F1", "before_mean": np.nan, "after_mean": macro_f1, "delta": np.nan},
        {"metric": "Structural Preservation (SSIM)", "before_mean": 1.0, "after_mean": ba_df["ssim"].mean(), "delta": ba_df["ssim"].mean() - 1.0},
        {"metric": "Safety-Verified SSIM (E6)", "before_mean": 1.0, "after_mean": ba_df["safe_ssim"].mean(), "delta": ba_df["safe_ssim"].mean() - 1.0},
        {"metric": "PSNR (dB)", "before_mean": np.nan, "after_mean": ba_df["psnr"].mean(), "delta": np.nan},
    ]
    metric_pairs = [
        ("Speckle Index (Cs)", "before_speckle_index", "after_speckle_index"),
        ("ENL", "before_enl", "after_enl"),
        ("Local Contrast", "before_local_contrast", "after_local_contrast"),
        ("Lesion-to-BG CNR (offline)", "before_cnr", "after_cnr"),
        ("Laplacian Variance", "before_laplacian_var", "after_laplacian_var"),
        ("RMS Contrast", "before_rms_contrast", "after_rms_contrast"),
        ("Shannon Entropy", "before_shannon_entropy", "after_shannon_entropy"),
        ("Blind SNR (dB)", "before_snr_db", "after_snr_db"),
        ("Composite Quality Score", "before_composite_quality", "after_composite_quality"),
        ("Safety-Verified Composite Score (E6)", "before_composite_quality", "after_safe_composite_quality"),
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

    # Save Clinical Lesion Preservation summary
    if clinical_records:
        clin_df = pd.DataFrame(clinical_records)
        clin_df.to_csv(cfg.clinical_preservation_csv, index=False)
        print(f"\n[STAGE 2.5] Clinical Preservation (n={len(clin_df)} lesion scans, offline masks):")
        for col in ["delta_cnr", "lesion_roi_ssim", "boundary_grad_ratio", "lesion_intensity_shift", "shadow_ratio_delta"]:
            if col in clin_df.columns:
                print(f"  {col:26s}: {clin_df[col].mean():.4f} (safe: {clin_df['safe_' + col].mean():.4f})")

    # Save Safety Verification summary
    safety_rows = [
        {"metric": "total_test_images", "value": int(len(ba_df))},
        {"metric": "proposed_enhancements_non_A0", "value": int(n_non_a0)},
        {"metric": "safety_accepted_non_A0", "value": int(n_accepted)},
        {"metric": "safety_rolled_back_to_A0", "value": int(n_rolled_back)},
        {"metric": "acceptance_rate_pct", "value": round(100.0 * n_accepted / max(n_non_a0, 1), 2)},
        {"metric": "rollback_rate_pct", "value": round(100.0 * n_rolled_back / max(n_non_a0, 1), 2)},
    ]
    for r_name, r_cnt in rollback_reason_counter.most_common():
        safety_rows.append({"metric": f"rollback_reason:{r_name}", "value": int(r_cnt)})
    pd.DataFrame(safety_rows).to_csv(cfg.safety_summary_csv, index=False)

    # Save Agent Inference Timing breakdown
    if timing_records:
        t_df = pd.DataFrame(timing_records)
        t_summary = pd.DataFrame({
            "component": list(t_df.columns),
            "mean_ms": [float(t_df[c].mean()) for c in t_df.columns],
            "std_ms": [float(t_df[c].std()) for c in t_df.columns],
            "p95_ms": [float(np.percentile(t_df[c], 95)) for c in t_df.columns],
        })
        total_mean_ms = float(t_df["total_agent_ms"].mean())
        fps = 1000.0 / max(total_mean_ms, 1e-6)
        t_summary.to_csv(cfg.agent_timing_csv, index=False)
        print(f"\n[STAGE 2.5] Agent Inference Latency: {total_mean_ms:.2f} ms/img ({fps:.1f} FPS)")

    print(f"\n[STAGE 2.5] Saved independent evaluation summary to: {cfg.eval_summary_csv}")
    print(summary_df.to_string(index=False))

    # Optional PSNR safety-threshold sweep (ablation table for Q1 reviewers)
    if not args.no_psnr_sweep:
        sweep_df = run_safety_psnr_sweep(eval_df, agent, cfg)
        sweep_df.to_csv(cfg.safety_sweep_csv, index=False)
        print(f"\n[STAGE 2.5] Safety PSNR Threshold Sweep (saved to {cfg.safety_sweep_csv}):")
        print(sweep_df.to_string(index=False))


if __name__ == "__main__":
    main()
