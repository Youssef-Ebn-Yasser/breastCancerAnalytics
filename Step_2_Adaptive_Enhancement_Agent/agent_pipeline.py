"""
Reusable Adaptive Enhancement Agent Interface for Stage 2 & Stage 3 Integration.

Supports two STRICTLY MASK-FREE online inference modes:
  1. Standard Agent (E3 / E5):
       Ultrasound Image -> IQA (mask-free) -> Decision Tree -> Adaptive Enhancement -> Output
  2. Quality-Guided Safety-Verified Agent (Proposed E6):
       Ultrasound Image -> IQA (mask-free) -> Decision Tree -> Apply Selected Action
         -> Post-Enhancement Quality Verification (Quality Gain + Preservation Constraints)
         -> Accept Enhancement OR Restore Original (A0)

Also measures per-stage wall-clock latency (ms) for inference efficiency reporting.
"""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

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

if "extract_agent_quality_features" not in globals() or "compute_structural_preservation" not in globals():
    try:
        from .iqa_features import compute_structural_preservation, extract_agent_quality_features
    except ImportError:
        from iqa_features import compute_structural_preservation, extract_agent_quality_features


class AdaptiveEnhancementAgent:
    """
    Loads the trained Decision Tree from Stage 2 and adaptively enhances
    any ultrasound image STRICTLY without segmentation masks during online inference.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        cfg: Optional[Step2Config] = None,
    ):
        self.cfg = cfg if cfg is not None else Step2Config()
        resolved_path = Path(model_path) if model_path is not None else self.cfg.tree_model_path
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"Trained Decision Tree Agent not found at {resolved_path}. "
                "Run Stage 2 (generate_agent_dataset.py and train_decision_tree.py) first."
            )
        bundle = joblib.load(resolved_path)
        self.clf = bundle["model"]
        self.feature_cols = bundle.get("feature_cols", AGENT_FEATURE_COLS)

    def predict_action(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[str, Dict[str, float]]:
        """
        Extract strictly mask-free quality features and predict optimal enhancement action (A0..A5).
        Note: `mask` parameter is retained solely for API compatibility and is IGNORED during
        feature extraction to guarantee 100% mask-free online inference.
        """
        feats = extract_agent_quality_features(
            image, mask=None, cfg=self.cfg, use_mask_for_features=False
        )
        x = np.array([[feats[col] for col in self.feature_cols]], dtype=np.float64)
        action_id = str(self.clf.predict(x)[0])
        return action_id, feats

    def verify_enhancement_safety(
        self,
        original: np.ndarray,
        enhanced: np.ndarray,
        before_feats: Dict[str, float],
        action_id: str,
    ) -> Tuple[bool, List[str], Dict[str, float]]:
        """
        Mask-Free Post-Enhancement Quality Verification (Section 12 — Quality-Guided Safety Agent).
        Verifies both quality gain and structural/diagnostic preservation constraints.
        If ANY constraint fails, returns accepted=False so the caller restores the original image.
        """
        if action_id == "A0":
            return True, [], {
                "ssim": 1.0,
                "psnr": 100.0,
                "quality_gain": 0.0,
                "speckle_increase": 0.0,
                "blur_increase": 0.0,
                "brightness_shift": 0.0,
            }

        after_feats = extract_agent_quality_features(
            enhanced, mask=None, cfg=self.cfg, use_mask_for_features=False
        )
        pres = compute_structural_preservation(original, enhanced)

        quality_gain = float(after_feats["composite_quality"] - before_feats["composite_quality"])
        speckle_increase = float(after_feats["speckle"] - before_feats["speckle"])
        blur_increase = float(after_feats["blur"] - before_feats["blur"])
        brightness_shift = float(abs(after_feats["mean_intensity"] - before_feats["mean_intensity"]) / 255.0)
        ssim_val = float(pres["ssim"])
        psnr_val = float(pres["psnr"])

        reasons: List[str] = []
        if quality_gain < self.cfg.safety_min_quality_gain:
            reasons.append("quality_drop")
        if ssim_val < self.cfg.safety_ssim_min:
            reasons.append("low_ssim")
        if psnr_val < self.cfg.safety_psnr_min:
            reasons.append("low_psnr")
        if speckle_increase > self.cfg.safety_max_speckle_increase:
            reasons.append("speckle_amplification")
        if blur_increase > self.cfg.safety_max_blur_increase:
            reasons.append("over_blur")
        if brightness_shift > self.cfg.safety_max_brightness_shift:
            reasons.append("brightness_shift")

        accepted = len(reasons) == 0
        metrics = {
            "ssim": ssim_val,
            "psnr": psnr_val,
            "quality_gain": quality_gain,
            "speckle_increase": speckle_increase,
            "blur_increase": blur_increase,
            "brightness_shift": brightness_shift,
        }
        return accepted, reasons, metrics

    def enhance(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        return_metadata: bool = False,
        use_safety_verification: bool = False,
    ):
        """
        Strictly mask-free online enhancement pipeline with optional post-enhancement
        Quality-Guided Safety Verification (restores original image if verification fails).
        """
        t0 = time.perf_counter()
        before_feats = extract_agent_quality_features(
            image, mask=None, cfg=self.cfg, use_mask_for_features=False
        )
        t1 = time.perf_counter()

        x = np.array([[before_feats[col] for col in self.feature_cols]], dtype=np.float64)
        proposed_action = str(self.clf.predict(x)[0])
        t2 = time.perf_counter()

        enhanced = apply_enhancement_action(image, proposed_action, self.cfg)
        t3 = time.perf_counter()

        safety_accepted = True
        safety_rollback = False
        rollback_reasons: List[str] = []
        safety_metrics: Dict[str, float] = {}
        effective_action = proposed_action

        if use_safety_verification and proposed_action != "A0":
            safety_accepted, rollback_reasons, safety_metrics = self.verify_enhancement_safety(
                image, enhanced, before_feats, proposed_action
            )
            if not safety_accepted:
                enhanced = apply_enhancement_action(image, "A0", self.cfg)
                effective_action = "A0"
                safety_rollback = True
        t4 = time.perf_counter()

        if return_metadata:
            return enhanced, {
                "action_id": effective_action,
                "action_name": ACTION_NAMES.get(effective_action, effective_action),
                "proposed_action_id": proposed_action,
                "proposed_action_name": ACTION_NAMES.get(proposed_action, proposed_action),
                "mask_free": True,
                "safety_verified": bool(use_safety_verification),
                "safety_accepted": bool(safety_accepted),
                "safety_rollback": bool(safety_rollback),
                "rollback_reasons": rollback_reasons,
                "safety_metrics": safety_metrics,
                "quality_features": before_feats,
                "timing_ms": {
                    "iqa_ms": (t1 - t0) * 1000.0,
                    "tree_ms": (t2 - t1) * 1000.0,
                    "enhance_ms": (t3 - t2) * 1000.0,
                    "safety_ms": (t4 - t3) * 1000.0,
                    "total_agent_ms": (t4 - t0) * 1000.0,
                },
            }
        return enhanced
