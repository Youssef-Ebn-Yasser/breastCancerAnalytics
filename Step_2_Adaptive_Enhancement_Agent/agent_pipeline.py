"""
Reusable Adaptive Enhancement Agent Interface for Stage 2 & Stage 3 Integration.

Pipeline:
  Ultrasound Image -> Quality Assessment -> Decision Tree Agent -> Adaptive Enhancement / No Enhancement
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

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

if "extract_agent_quality_features" not in globals():
    try:
        from .iqa_features import extract_agent_quality_features
    except ImportError:
        from iqa_features import extract_agent_quality_features


class AdaptiveEnhancementAgent:
    """
    Loads the trained Decision Tree from Stage 2 and adaptively enhances
    any ultrasound image based on its extracted IQA feature vector.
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

    def predict_action(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[str, Dict[str, float]]:
        """Extract quality features and predict optimal enhancement action ID (A0..A5)."""
        feats = extract_agent_quality_features(image, mask=mask, cfg=self.cfg)
        x = np.array([[feats[col] for col in self.feature_cols]], dtype=np.float64)
        action_id = str(self.clf.predict(x)[0])
        return action_id, feats

    def enhance(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        return_metadata: bool = False,
    ):
        """
        Assess image quality, decide the optimal enhancement action, and apply it.
        Can be passed directly as `image_preprocessor` into PyTorch Datasets.
        """
        action_id, feats = self.predict_action(image, mask=mask)
        enhanced = apply_enhancement_action(image, action_id, self.cfg)
        if return_metadata:
            return enhanced, {
                "action_id": action_id,
                "action_name": ACTION_NAMES.get(action_id, action_id),
                "quality_features": feats,
            }
        return enhanced
