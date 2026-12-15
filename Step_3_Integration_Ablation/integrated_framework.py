"""
Stage 3: Integrated End-to-End Diagnostic Framework.

Pipeline (from step 2.docx):
  Ultrasound Image
    -> Quality Assessment (Stage 2.1)
    -> Decision Tree Agent (Stage 2.4)
    -> Adaptive Enhancement / No Enhancement (Stage 2.2)
    -> Deep Learning Classification (Best Model from Stage 1)

No new learning algorithms are added; this module strictly integrates the trained
Stage 2 Decision Tree Agent with the best Stage 1 Deep Learning classifier.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if "Step1Config" not in globals():
    from Step_1_DL_Benchmarking.config import Step1Config
if "build_transforms" not in globals():
    from Step_1_DL_Benchmarking.dataset import build_transforms
if "build_model" not in globals():
    from Step_1_DL_Benchmarking.models import build_model
if "AdaptiveEnhancementAgent" not in globals():
    from Step_2_Adaptive_Enhancement_Agent.agent_pipeline import AdaptiveEnhancementAgent

if "Step3Config" not in globals():
    try:
        from .config import Step3Config
    except ImportError:
        from config import Step3Config


class IntegratedBreastUltrasoundFramework:
    """End-to-end inference wrapper combining the Stage 2 Agent and Stage 1 Best Classifier."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        classifier_ckpt_path: Optional[Path] = None,
        agent_model_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
    ):
        self.step1_cfg = Step1Config()
        self.step3_cfg = Step3Config()
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Resolve best classifier name & checkpoint from Stage 1 summary if not provided
        if model_name is None or classifier_ckpt_path is None:
            if self.step3_cfg.stage1_best_model_json.exists():
                with open(self.step3_cfg.stage1_best_model_json, "r", encoding="utf-8") as f:
                    summary = json.load(f)
                model_name = model_name or summary["model"]
                classifier_ckpt_path = classifier_ckpt_path or Path(summary["checkpoint_path"])
            else:
                model_name = model_name or self.step3_cfg.default_best_model

        self.model_name = model_name
        self.agent = AdaptiveEnhancementAgent(
            model_path=agent_model_path or self.step3_cfg.stage2_agent_model_path
        )

        # Load best deep learning classifier
        self.classifier = build_model(self.model_name, self.step1_cfg).to(self.device)
        if classifier_ckpt_path is not None and Path(classifier_ckpt_path).exists():
            ckpt = torch.load(classifier_ckpt_path, map_location=self.device)
            self.classifier.load_state_dict(ckpt["state_dict"])
        self.classifier.eval()

        self.eval_transform = build_transforms(self.step1_cfg, is_train=False)

    @torch.no_grad()
    def predict_image(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """
        Run the complete integrated pipeline on a single B-mode ultrasound image.
        Returns predicted class, class probabilities, selected enhancement action, and IQA features.
        """
        enhanced_gray, agent_meta = self.agent.enhance(image, mask=mask, return_metadata=True)
        img_rgb = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
        tensor_img = self.eval_transform(Image.fromarray(img_rgb)).unsqueeze(0).to(self.device)

        logits = self.classifier(tensor_img)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_idx = int(np.argmax(probs))
        pred_label = self.step1_cfg.class_names[pred_idx]

        return {
            "predicted_class": pred_label,
            "predicted_index": pred_idx,
            "probabilities": {
                cname: float(probs[i]) for i, cname in enumerate(self.step1_cfg.class_names)
            },
            "enhancement_action_id": agent_meta["action_id"],
            "enhancement_action_name": agent_meta["action_name"],
            "quality_features": agent_meta["quality_features"],
            "enhanced_image": enhanced_gray,
        }
