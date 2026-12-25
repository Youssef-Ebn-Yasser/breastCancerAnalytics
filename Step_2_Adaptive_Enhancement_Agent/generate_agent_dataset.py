"""
Stage 2.3: Agent Learning Dataset Generation.

For every ultrasound image in the agent development split:
1. Extract initial quality feature vector (speckle, contrast_deficit, blur, dynamic_range_deficit).
2. Apply all 6 candidate enhancement algorithms (A0 - A5).
3. Measure post-enhancement quality improvement AND unwanted alterations (SSIM drop,
   over-smoothing, noise amplification).
4. Select the optimal action (Best Action) via a unified evaluation score.
5. Export `agent_training_dataset.csv` (Quality Features + Optimal Action Label).
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if "Step2Config" not in globals() or "ACTION_IDS" not in globals():
    try:
        from .config import ACTION_IDS, ACTION_NAMES, Step2Config
    except ImportError:
        from config import ACTION_IDS, ACTION_NAMES, Step2Config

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


def compute_unified_action_score(
    before: Dict[str, float],
    after: Dict[str, float],
    preservation: Dict[str, float],
    cfg: Step2Config,
) -> Tuple[float, Dict[str, float]]:
    """
    Defect-adaptive quality improvement score balancing targeted gains against unwanted alterations:
      1. Weights each defect reduction proportionally to the image's initial defect severity
         (speckle, contrast_deficit, blur, dynamic_range_deficit)^defect_weight_power.
      2. Adds a positive-only SNR bonus weighted by initial speckle severity so despeckling
         (A1/A5) is rewarded without unfairly penalizing contrast/edge enhancement (A2/A4).
      3. Subtracts structural distortion (SSIM), over-blur, noise amplification, and
         excessive brightness-shift penalties.
    """
    defect_vec = np.array([
        before["speckle"],
        before["contrast_deficit"],
        before["blur"],
        before["dynamic_range_deficit"],
    ], dtype=np.float64)
    powered = np.power(np.maximum(defect_vec, 0.05), cfg.defect_weight_power)
    weights = powered / np.sum(powered)
    w_sp, w_ct, w_bl, w_dr = (float(weights[0]), float(weights[1]), float(weights[2]), float(weights[3]))

    # Defect reductions (positive = improvement)
    d_speckle = before["speckle"] - after["speckle"]
    d_contrast = before["contrast_deficit"] - after["contrast_deficit"]
    d_sharpness = before["blur"] - after["blur"]
    d_dynamic_range = before["dynamic_range_deficit"] - after["dynamic_range_deficit"]
    d_snr_pos = max(0.0, (after["snr_db"] - before["snr_db"]) / 30.0)

    improvement = (
        w_sp * d_speckle
        + w_ct * d_contrast
        + w_bl * d_sharpness
        + w_dr * d_dynamic_range
        + cfg.w_snr_gain * w_sp * d_snr_pos
    )

    # Unwanted alteration penalties
    ssim_val = preservation["ssim"]
    ssim_penalty = cfg.w_ssim_penalty * max(0.0, cfg.ssim_min_threshold - ssim_val)
    over_blur_penalty = cfg.w_over_blur_penalty * max(0.0, after["blur"] - before["blur"])
    noise_amp_penalty = cfg.w_noise_amplification_penalty * max(0.0, after["speckle"] - before["speckle"])
    brightness_shift_penalty = cfg.w_brightness_shift_penalty * (
        abs(after["mean_intensity"] - before["mean_intensity"]) / 255.0
    )

    total_penalty = ssim_penalty + over_blur_penalty + noise_amp_penalty + brightness_shift_penalty
    net_score = float(improvement - total_penalty)

    breakdown = {
        "improvement_score": float(improvement),
        "ssim": float(ssim_val),
        "psnr": float(preservation["psnr"]),
        "penalty_score": float(total_penalty),
        "net_score": net_score,
    }
    return net_score, breakdown


def evaluate_all_actions_for_image(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    cfg: Step2Config,
) -> Tuple[Dict[str, float], str, list]:
    """
    Run A0..A5 on one image and determine the optimal action.
    Uses `cfg.use_mask_for_agent_features` (False by default) so the Decision Tree
    input features remain 100% mask-free; masks are recorded offline for CNR only.
    """
    use_mask_feat = bool(getattr(cfg, "use_mask_for_agent_features", False))
    before_feats = extract_agent_quality_features(
        image, mask=mask, cfg=cfg, use_mask_for_features=use_mask_feat
    )

    action_scores = {}
    action_records = []

    for action_id in ACTION_IDS:
        enhanced = apply_enhancement_action(image, action_id, cfg)
        after_feats = extract_agent_quality_features(
            enhanced, mask=mask, cfg=cfg, use_mask_for_features=use_mask_feat
        )
        preservation = compute_structural_preservation(image, enhanced)
        net_score, breakdown = compute_unified_action_score(before_feats, after_feats, preservation, cfg)

        action_scores[action_id] = net_score
        action_records.append({
            "action_id": action_id,
            "action_name": ACTION_NAMES[action_id],
            "before_composite": before_feats["composite_quality"],
            "after_composite": after_feats["composite_quality"],
            "before_speckle_index": before_feats["speckle_index"],
            "after_speckle_index": after_feats["speckle_index"],
            "before_local_contrast": before_feats["local_contrast"],
            "after_local_contrast": after_feats["local_contrast"],
            "before_laplacian_var": before_feats["laplacian_variance"],
            "after_laplacian_var": after_feats["laplacian_variance"],
            "before_snr_db": before_feats["snr_db"],
            "after_snr_db": after_feats["snr_db"],
            **breakdown,
        })

    # Choose best action, preferring A0 if no enhancement exceeds the safety margin
    best_action = max(action_scores, key=action_scores.get)
    if best_action != "A0" and (action_scores[best_action] - action_scores["A0"]) < cfg.no_enhancement_margin:
        best_action = "A0"

    return before_feats, best_action, action_records


def load_image_table(splits_csv: Path, data_dir: Optional[str] = None, random_seed: int = 42) -> pd.DataFrame:
    """Load split table from Stage 1, or scan BUSI directory directly if standalone."""
    if splits_csv.exists():
        return pd.read_csv(splits_csv, dtype={"patient_id": str, "image_id": str})

    from Step_1_DL_Benchmarking.dataset import create_stratified_splits, find_busi_dataset, scan_busi_directory

    resolved_dir = data_dir if data_dir else find_busi_dataset()
    raw_df = scan_busi_directory(resolved_dir)
    return create_stratified_splits(raw_df, random_seed=random_seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 2.3: Generate Decision Tree Agent Learning Dataset")
    parser.add_argument("--splits-csv", type=str, default=None, help="Path to Stage 1 busi_splits.csv")
    parser.add_argument("--data-dir", type=str, default=None, help="Fallback BUSI directory if splits CSV not found")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--local-contrast-ref", type=float, default=None, help="Override local_contrast_max_ref bound")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    cfg = Step2Config()
    if args.splits_csv:
        cfg.splits_csv = Path(args.splits_csv)
    if args.seed is not None:
        cfg.random_seed = args.seed
    if args.local_contrast_ref is not None:
        cfg.local_contrast_max_ref = float(args.local_contrast_ref)

    np.random.seed(cfg.random_seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    df = load_image_table(cfg.splits_csv, data_dir=args.data_dir, random_seed=cfg.random_seed)
    print(
        f"[STAGE 2.3] Generating agent learning dataset for {len(df)} ultrasound images "
        f"(seed={cfg.random_seed}, local_contrast_max_ref={cfg.local_contrast_max_ref:.3f})..."
    )

    dataset_rows = []
    detail_rows = []

    for _, row in df.iterrows():
        img = cv2.imread(row["file_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        mask = None
        mask_path = row.get("mask_path", "")
        if isinstance(mask_path, str) and mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        before_feats, best_action, action_records = evaluate_all_actions_for_image(img, mask, cfg)

        dataset_rows.append({
            "image_id": row["image_id"],
            "file_path": row["file_path"],
            "mask_path": mask_path if isinstance(mask_path, str) else "",
            "split": row.get("split", "train"),
            "label_name": row.get("label_name", ""),
            "speckle": before_feats["speckle"],
            "contrast_deficit": before_feats["contrast_deficit"],
            "blur": before_feats["blur"],
            "dynamic_range_deficit": before_feats["dynamic_range_deficit"],
            "speckle_index": before_feats["speckle_index"],
            "local_contrast": before_feats["local_contrast"],
            "cnr": before_feats["cnr"],
            "laplacian_variance": before_feats["laplacian_variance"],
            "snr_db": before_feats["snr_db"],
            "composite_quality": before_feats["composite_quality"],
            "best_action": best_action,
            "best_action_name": ACTION_NAMES[best_action],
        })

        for rec in action_records:
            rec["image_id"] = row["image_id"]
            rec["split"] = row.get("split", "train")
            detail_rows.append(rec)

    agent_df = pd.DataFrame(dataset_rows)
    details_df = pd.DataFrame(detail_rows)

    agent_df.to_csv(cfg.agent_dataset_csv, index=False)
    details_df.to_csv(cfg.agent_details_csv, index=False)

    # Action imbalance distribution report across all splits
    dist_rows = []
    for sp in ("all", "train", "val", "test"):
        sub = agent_df if sp == "all" else agent_df[agent_df["split"] == sp]
        if sub.empty:
            continue
        vc = sub["best_action"].value_counts()
        total_sp = len(sub)
        for aid in ACTION_IDS:
            cnt = int(vc.get(aid, 0))
            dist_rows.append({
                "split": sp,
                "action_id": aid,
                "action_name": ACTION_NAMES[aid],
                "count": cnt,
                "percentage": round(100.0 * cnt / max(total_sp, 1), 2),
            })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(cfg.action_distribution_csv, index=False)

    # Document exact Best Action Score formula, weights, penalties, and mask-free status
    methodology = {
        "mask_free_agent_features": not bool(getattr(cfg, "use_mask_for_agent_features", False)),
        "mask_usage_note": (
            "Decision Tree input features (speckle, contrast_deficit, blur, dynamic_range_deficit) "
            "are computed STRICTLY without masks. Ground-truth masks are used ONLY offline "
            "to log Lesion-to-Background CNR and clinical preservation metrics."
        ),
        "best_action_score_formula": (
            "NetScore(a) = [sum_i w_i * (defect_before_i - defect_after_i) "
            "+ w_snr_gain * w_speckle * max(0, (SNR_after - SNR_before)/30)] "
            "- [w_ssim * max(0, ssim_min - SSIM) "
            "+ w_over_blur * max(0, blur_after - blur_before) "
            "+ w_noise_amp * max(0, speckle_after - speckle_before) "
            "+ w_brightness * |mean_after - mean_before| / 255], "
            "where w_i = max(defect_before_i, 0.05)^p / sum_j max(defect_before_j, 0.05)^p. "
            "Fallback to A0 if (NetScore(best) - NetScore(A0)) < no_enhancement_margin."
        ),
        "normalization_bounds": {
            "speckle_max_ref": cfg.speckle_max_ref,
            "local_contrast_max_ref": cfg.local_contrast_max_ref,
            "laplacian_log_max_ref": cfg.laplacian_log_max_ref,
            "dynamic_range_span_ref": cfg.dynamic_range_span_ref,
        },
        "reward_and_penalty_weights": {
            "defect_weight_power": cfg.defect_weight_power,
            "w_snr_gain": cfg.w_snr_gain,
            "ssim_min_threshold": cfg.ssim_min_threshold,
            "w_ssim_penalty": cfg.w_ssim_penalty,
            "w_over_blur_penalty": cfg.w_over_blur_penalty,
            "w_noise_amplification_penalty": cfg.w_noise_amplification_penalty,
            "w_brightness_shift_penalty": cfg.w_brightness_shift_penalty,
            "no_enhancement_margin": cfg.no_enhancement_margin,
        },
    }
    with open(cfg.methodology_json, "w", encoding="utf-8") as f:
        json.dump(methodology, f, indent=2)

    print(f"[STAGE 2.3] Saved agent dataset to: {cfg.agent_dataset_csv}")
    print(f"[STAGE 2.3] Mask-free features: {methodology['mask_free_agent_features']}")
    print(f"[STAGE 2.3] Saved action distribution report to: {cfg.action_distribution_csv}")
    print(f"[STAGE 2.3] Saved methodology/equations summary to: {cfg.methodology_json}")
    print("\nOptimal Action Distribution:")
    print(agent_df["best_action_name"].value_counts())


if __name__ == "__main__":
    main()
