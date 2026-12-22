"""
Publication-Grade Q1 Qualitative & Explainability (Grad-CAM) Figure Generator.

Generates two 300-DPI figures from held-out test images (zero masks used during inference;
lesion contours are overlaid ONLY offline as a visual clinical reference):
  1. `qualitative_enhancement_grid.png`:
       Original | Agent-Enhanced (Action, SSIM, PSNR, ΔQ) | Safety-Verified (Accept/Rollback + Reason)
  2. `gradcam_comparison_grid.png`:
       Original + Lesion Contour | Grad-CAM (E1 Original) | Agent-Enhanced | Grad-CAM (Enhanced)

Supports EfficientNetV2, ConvNeXt, and Swin Transformer (both `timm` and `torchvision`).
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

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

from Step_1_DL_Benchmarking.config import Step1Config
from Step_1_DL_Benchmarking.dataset import build_transforms
from Step_1_DL_Benchmarking.models import build_model
from Step_2_Adaptive_Enhancement_Agent.agent_pipeline import AdaptiveEnhancementAgent
from Step_2_Adaptive_Enhancement_Agent.config import Step2Config
from Step_2_Adaptive_Enhancement_Agent.iqa_features import (
    compute_structural_preservation,
    extract_agent_quality_features,
)


def _find_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Select the last spatial feature layer across EfficientNetV2, ConvNeXt, and Swin-T."""
    key = model_name.lower()
    if "swin" in key:
        if hasattr(model, "layers") and len(model.layers) > 0:
            last_stage = model.layers[-1]
            if hasattr(last_stage, "blocks") and len(last_stage.blocks) > 0:
                return last_stage.blocks[-1].norm1
            return last_stage
        if hasattr(model, "features"):
            return model.features[-1]
    if "convnext" in key:
        if hasattr(model, "stages"):
            return model.stages[-1]
        if hasattr(model, "features"):
            return model.features[-1]
    if "efficientnet" in key:
        if hasattr(model, "conv_head"):
            return model.conv_head
        if hasattr(model, "features"):
            return model.features[-1]
    # Generic fallback: last Conv2d layer
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is not None:
        return last_conv
    raise ValueError(f"Could not locate a Grad-CAM target layer for model '{model_name}'.")


def _to_bchw(tensor: torch.Tensor) -> torch.Tensor:
    """Convert NCHW, NHWC, or flattened BNC feature maps to NCHW."""
    if tensor.ndim == 4:
        # Heuristic: timm Swin returns NHWC (channel dim much larger than spatial H/W=7)
        if tensor.shape[1] == tensor.shape[2] and tensor.shape[3] > tensor.shape[1]:
            return tensor.permute(0, 3, 1, 2).contiguous()
        return tensor
    if tensor.ndim == 3:
        b, n, c = tensor.shape
        side = int(round(np.sqrt(n)))
        if side * side == n:
            return tensor.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Unsupported activation shape for Grad-CAM: {tuple(tensor.shape)}")


class SimpleGradCAM:
    """Lightweight, dependency-free Grad-CAM compatible with CNNs and Swin Transformers."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._h_fwd = target_layer.register_forward_hook(self._save_act)
        self._h_bwd = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _module, _inp, output):
        self.activations = output[0] if isinstance(output, (tuple, list)) else output

    def _save_grad(self, _module, _grad_inp, grad_out):
        self.gradients = grad_out[0] if isinstance(grad_out, (tuple, list)) else grad_out

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_cls = int(torch.argmax(probs, dim=1).item())
        cls_idx = pred_cls if target_class is None else int(target_class)
        conf = float(probs[0, pred_cls].item())

        score = logits[0, cls_idx]
        score.backward()

        acts = _to_bchw(self.activations.detach())
        grads = _to_bchw(self.gradients.detach())
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1)).squeeze(0).cpu().numpy()
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam, pred_cls, conf

    def close(self):
        self._h_fwd.remove()
        self._h_bwd.remove()


def _overlay_heatmap(gray_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h, w = gray_uint8.shape[:2]
    cam_rs = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(255 * cam_rs), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    base_rgb = cv2.cvtColor(gray_uint8, cv2.COLOR_GRAY2RGB)
    return np.uint8(np.clip((1.0 - alpha) * base_rgb + alpha * heat_rgb, 0, 255))


def _overlay_contour(gray_uint8: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    rgb = cv2.cvtColor(gray_uint8, cv2.COLOR_GRAY2RGB)
    if mask is None:
        return rgb
    if mask.shape[:2] != gray_uint8.shape[:2]:
        mask = cv2.resize(mask, (gray_uint8.shape[1], gray_uint8.shape[0]), interpolation=cv2.INTER_NEAREST)
    binary = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (0, 255, 100), 2)
    return rgb


def _select_diverse_samples(
    eval_df: pd.DataFrame,
    agent: AdaptiveEnhancementAgent,
    max_samples: int = 6,
) -> List[dict]:
    """Select diverse test images spanning distinct actions and safety accept/rollback outcomes."""
    candidates = []
    for _, row in eval_df.iterrows():
        img = cv2.imread(row["file_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        mask = None
        mp = row.get("mask_path", "")
        if isinstance(mp, str) and mp and os.path.exists(mp):
            mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        enh_std, meta_std = agent.enhance(img, mask=None, return_metadata=True, use_safety_verification=False)
        enh_safe, meta_safe = agent.enhance(img, mask=None, return_metadata=True, use_safety_verification=True)
        candidates.append({
            "row": row,
            "img": img,
            "mask": mask,
            "enh_std": enh_std,
            "meta_std": meta_std,
            "enh_safe": enh_safe,
            "meta_safe": meta_safe,
        })

    selected: List[dict] = []
    seen_ids = set()

    # 1. Pick one sample per unique proposed action
    seen_actions = set()
    for c in candidates:
        aid = c["meta_std"]["action_id"]
        if aid not in seen_actions and len(selected) < max_samples:
            selected.append(c)
            seen_actions.add(aid)
            seen_ids.add(c["row"]["image_id"])

    # 2. Ensure at least one safety-accepted non-A0 and one rolled-back non-A0 sample
    for want_rollback in (False, True):
        for c in candidates:
            if len(selected) >= max_samples:
                break
            iid = c["row"]["image_id"]
            if iid in seen_ids or c["meta_std"]["action_id"] == "A0":
                continue
            if c["meta_safe"]["safety_rollback"] == want_rollback:
                selected.append(c)
                seen_ids.add(iid)
                break

    # 3. Fill remaining slots prioritizing images with lesion masks
    for c in candidates:
        if len(selected) >= max_samples:
            break
        iid = c["row"]["image_id"]
        if iid not in seen_ids and c["mask"] is not None:
            selected.append(c)
            seen_ids.add(iid)

    for c in candidates:
        if len(selected) >= max_samples:
            break
        iid = c["row"]["image_id"]
        if iid not in seen_ids:
            selected.append(c)
            seen_ids.add(iid)

    return selected


def generate_qualitative_grid(
    samples: List[dict],
    step2_cfg: Step2Config,
    save_path: Path,
) -> None:
    if not samples:
        return
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(11.5, 3.2 * n), dpi=200)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Original (+ Lesion Contour)", "Agent-Enhanced (Mask-Free)", "Safety-Verified (E6 / E7)"]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=11, fontweight="bold", pad=10)

    for i, s in enumerate(samples):
        img, mask = s["img"], s["mask"]
        enh_std, meta_std = s["enh_std"], s["meta_std"]
        enh_safe, meta_safe = s["enh_safe"], s["meta_safe"]
        lbl = str(s["row"].get("label_name", ""))
        iid = str(s["row"].get("image_id", ""))

        before_f = extract_agent_quality_features(img, mask=None, cfg=step2_cfg, use_mask_for_features=False)
        after_f = extract_agent_quality_features(enh_std, mask=None, cfg=step2_cfg, use_mask_for_features=False)
        pres = compute_structural_preservation(img, enh_std)
        dq = after_f["composite_quality"] - before_f["composite_quality"]

        axes[i, 0].imshow(_overlay_contour(img, mask))
        axes[i, 0].set_xlabel(f"{iid} | {lbl}", fontsize=8.5)
        axes[i, 0].set_xticks([])
        axes[i, 0].set_yticks([])

        axes[i, 1].imshow(enh_std, cmap="gray", vmin=0, vmax=255)
        axes[i, 1].set_xlabel(
            f"{meta_std['action_id']} ({meta_std['action_name']}) | SSIM {pres['ssim']:.3f} | PSNR {pres['psnr']:.1f} dB | ΔQ {dq:+.3f}",
            fontsize=8,
        )
        axes[i, 1].set_xticks([])
        axes[i, 1].set_yticks([])

        axes[i, 2].imshow(enh_safe, cmap="gray", vmin=0, vmax=255)
        if meta_safe["safety_rollback"]:
            rs = ",".join(meta_safe["rollback_reasons"][:2])
            s_lbl = f"ROLLED BACK → A0 ({rs})"
            s_color = "#b91c1c"
        elif meta_std["action_id"] == "A0":
            s_lbl = "KEPT A0 (Original)"
            s_color = "#374151"
        else:
            s_lbl = f"ACCEPTED {meta_safe['action_id']}"
            s_color = "#15803d"
        axes[i, 2].set_xlabel(s_lbl, fontsize=8.5, color=s_color, fontweight="bold")
        axes[i, 2].set_xticks([])
        axes[i, 2].set_yticks([])

    plt.tight_layout(pad=1.2)
    os.makedirs(save_path.parent, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Q1 FIGURES] Saved qualitative grid: {save_path}")


def generate_gradcam_grid(
    samples: List[dict],
    model_name: str,
    orig_ckpt: Path,
    enh_ckpt: Optional[Path],
    class_names: Tuple[str, ...],
    step1_cfg: Step1Config,
    device: torch.device,
    save_path: Path,
) -> None:
    if not samples:
        return
    step1_cfg.class_names = class_names
    step1_cfg.num_classes = len(class_names)
    transform = build_transforms(step1_cfg, is_train=False)

    model_orig = build_model(model_name, step1_cfg).to(device)
    model_orig.load_state_dict(torch.load(orig_ckpt, map_location=device)["state_dict"])
    model_orig.eval()
    cam_orig = SimpleGradCAM(model_orig, _find_gradcam_target_layer(model_orig, model_name))

    if enh_ckpt is not None and enh_ckpt.exists():
        model_enh = build_model(model_name, step1_cfg).to(device)
        model_enh.load_state_dict(torch.load(enh_ckpt, map_location=device)["state_dict"])
        model_enh.eval()
        cam_enh = SimpleGradCAM(model_enh, _find_gradcam_target_layer(model_enh, model_name))
        enh_col_title = "Grad-CAM (Enhanced Model)"
    else:
        model_enh = model_orig
        cam_enh = cam_orig
        enh_col_title = "Grad-CAM (E3: Orig Model + Agent)"

    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(13.5, 3.2 * n), dpi=200)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Original + Lesion Mask", "Grad-CAM (E1: Original)", "Agent-Enhanced", enh_col_title]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=10.5, fontweight="bold", pad=10)

    try:
        for i, s in enumerate(samples):
            img, mask, enh_std, meta_std = s["img"], s["mask"], s["enh_std"], s["meta_std"]
            true_lbl = str(s["row"].get("label_name", ""))
            true_idx = int(s["row"].get("label", 0))

            t_orig = transform(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))).unsqueeze(0).to(device)
            t_enh = transform(Image.fromarray(cv2.cvtColor(enh_std, cv2.COLOR_GRAY2RGB))).unsqueeze(0).to(device)

            h_orig, p_orig, c_orig = cam_orig.generate(t_orig, target_class=true_idx)
            h_enh, p_enh, c_enh = cam_enh.generate(t_enh, target_class=true_idx)

            axes[i, 0].imshow(_overlay_contour(img, mask))
            axes[i, 0].set_xlabel(f"True: {true_lbl}", fontsize=8.5, fontweight="bold")

            axes[i, 1].imshow(_overlay_heatmap(img, h_orig))
            col1 = "#15803d" if p_orig == true_idx else "#b91c1c"
            axes[i, 1].set_xlabel(f"Pred: {class_names[p_orig]} ({c_orig*100:.1f}%)", fontsize=8.5, color=col1)

            axes[i, 2].imshow(enh_std, cmap="gray", vmin=0, vmax=255)
            axes[i, 2].set_xlabel(f"Action: {meta_std['action_id']} ({meta_std['action_name']})", fontsize=8.5)

            axes[i, 3].imshow(_overlay_heatmap(enh_std, h_enh))
            col3 = "#15803d" if p_enh == true_idx else "#b91c1c"
            axes[i, 3].set_xlabel(f"Pred: {class_names[p_enh]} ({c_enh*100:.1f}%)", fontsize=8.5, color=col3)

            for j in range(4):
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
    finally:
        cam_orig.close()
        if cam_enh is not cam_orig:
            cam_enh.close()

    plt.tight_layout(pad=1.2)
    os.makedirs(save_path.parent, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Q1 FIGURES] Saved Grad-CAM grid: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Q1 Qualitative & Grad-CAM Figures")
    parser.add_argument("--splits-csv", type=str, required=True, help="Path to busi_splits.csv")
    parser.add_argument("--agent-model", type=str, required=True, help="Path to decision_tree_agent.joblib")
    parser.add_argument("--model", type=str, required=True, help="Backbone name (efficientnetv2/convnext/swin_transformer)")
    parser.add_argument("--orig-ckpt", type=str, required=True, help="Path to Stage 1 / E1 original checkpoint (.pt)")
    parser.add_argument("--enh-ckpt", type=str, default=None, help="Optional path to E5/E7 agent-trained checkpoint (.pt)")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save 300-DPI PNG figures")
    parser.add_argument("--max-qualitative", type=int, default=6, help="Rows in qualitative enhancement grid")
    parser.add_argument("--max-gradcam", type=int, default=4, help="Rows in Grad-CAM grid")
    parser.add_argument("--local-contrast-ref", type=float, default=None, help="Override local_contrast_max_ref")
    parser.add_argument("--safety-psnr-min", type=float, default=None, help="Override safety_psnr_min (dB)")
    parser.add_argument("--safety-speckle-max", type=float, default=None, help="Override safety_max_speckle_increase")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    step1_cfg = Step1Config()
    step2_cfg = Step2Config()
    if args.local_contrast_ref is not None:
        step2_cfg.local_contrast_max_ref = float(args.local_contrast_ref)
    if args.safety_psnr_min is not None:
        step2_cfg.safety_psnr_min = float(args.safety_psnr_min)
    if args.safety_speckle_max is not None:
        step2_cfg.safety_max_speckle_increase = float(args.safety_speckle_max)

    df = pd.read_csv(args.splits_csv, dtype={"patient_id": str, "image_id": str})
    test_df = df[df["split"] == "test"].reset_index(drop=True) if "split" in df.columns else df.copy()
    class_names = tuple(df.sort_values("label")["label_name"].drop_duplicates().tolist())

    agent = AdaptiveEnhancementAgent(model_path=Path(args.agent_model), cfg=step2_cfg)
    samples_q = _select_diverse_samples(test_df, agent, max_samples=args.max_qualitative)

    out_dir = Path(args.output_dir)
    generate_qualitative_grid(samples_q, step2_cfg, out_dir / "qualitative_enhancement_grid.png")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generate_gradcam_grid(
        samples=samples_q[: args.max_gradcam],
        model_name=args.model,
        orig_ckpt=Path(args.orig_ckpt),
        enh_ckpt=Path(args.enh_ckpt) if args.enh_ckpt else None,
        class_names=class_names,
        step1_cfg=step1_cfg,
        device=device,
        save_path=out_dir / "gradcam_comparison_grid.png",
    )


if __name__ == "__main__":
    main()
