"""
Stage 2.1: Validated Image Quality Assessment (IQA) Feature Extractor.

Builds directly upon `common/iqa_metrics.py` and extracts:
1. Raw validated ultrasound IQA metrics:
   - Speckle Index (Cs) & ENL
   - Local Contrast & Lesion-to-Background CNR (when mask available)
   - Variance of Laplacian & Tenengrad Gradient
   - RMS Contrast, Michelson Contrast, Dynamic Range Span, Shannon Entropy, Blind SNR
2. Normalized Quality Deficit Feature Vector in [0, 1] for the Decision Tree Agent:
   - speckle
   - contrast_deficit
   - blur
   - dynamic_range_deficit
"""

import sys
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scipy.stats import entropy as scipy_entropy

if "compute_ultrasound_speckle_metrics" not in globals():
    try:
        from common.iqa_metrics import (
            compute_cnr,
            compute_laplacian_variance,
            compute_michelson_contrast,
            compute_psnr,
            compute_rms_contrast,
            compute_shannon_entropy,
            compute_snr_mad,
            compute_ssim,
            compute_tenengrad,
            compute_ultrasound_speckle_metrics,
            ensure_grayscale,
        )
    except ImportError:
        # Self-contained fallback (identical to common/iqa_metrics.py) for standalone Kaggle cells
        def ensure_grayscale(image: np.ndarray) -> np.ndarray:
            if image is None:
                raise ValueError("Input image cannot be None.")
            if len(image.shape) == 3:
                if image.shape[2] == 3:
                    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                if image.shape[2] == 4:
                    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
                if image.shape[2] == 1:
                    return image[:, :, 0]
            return image

        def compute_laplacian_variance(image: np.ndarray) -> float:
            gray = ensure_grayscale(image)
            if gray.dtype != np.uint8:
                gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            return float(np.var(cv2.Laplacian(gray, cv2.CV_64F, ksize=3)))

        def compute_tenengrad(image: np.ndarray, ksize: int = 3, threshold: float = 0.0) -> float:
            gray = ensure_grayscale(image)
            if gray.dtype != np.uint8:
                gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
            grad_mag_sq = gx ** 2 + gy ** 2
            if threshold > 0:
                grad_mag_sq = np.where(grad_mag_sq > (threshold ** 2), grad_mag_sq, 0.0)
            return float(np.mean(grad_mag_sq))

        def compute_rms_contrast(image: np.ndarray) -> float:
            gray = ensure_grayscale(image)
            norm = gray.astype(np.float64) / 255.0 if gray.max() > 1.0 else gray.astype(np.float64)
            return float(np.std(norm))

        def compute_michelson_contrast(image: np.ndarray, epsilon: float = 1e-6) -> float:
            gray = ensure_grayscale(image)
            i_min = float(np.percentile(gray, 1))
            i_max = float(np.percentile(gray, 99))
            return float((i_max - i_min) / (i_max + i_min + epsilon))

        def compute_shannon_entropy(image: np.ndarray, num_bins: int = 256) -> float:
            gray = ensure_grayscale(image)
            if gray.dtype != np.uint8:
                gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            hist, _ = np.histogram(gray.ravel(), bins=num_bins, range=(0, 256), density=True)
            hist = hist[hist > 0]
            return float(scipy_entropy(hist, base=2))

        def compute_snr_mad(image: np.ndarray, epsilon: float = 1e-6) -> float:
            gray = ensure_grayscale(image)
            if gray.dtype != np.uint8:
                gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            mean_signal = float(np.mean(gray))
            lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
            med = np.median(lap)
            mad = np.median(np.abs(lap - med))
            noise_sigma = float(mad / 0.6745)
            if noise_sigma < epsilon:
                return 50.0
            snr_db = 20.0 * np.log10(max(mean_signal / (noise_sigma + epsilon), epsilon))
            return float(np.clip(snr_db, -10.0, 50.0))

        def compute_cnr(image: np.ndarray, mask: np.ndarray, epsilon: float = 1e-6) -> float:
            gray = ensure_grayscale(image)
            if mask is None:
                return 0.0
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]
            if mask.shape[:2] != gray.shape[:2]:
                mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            binary_mask = (mask > 0).astype(bool)
            lesion_pixels = gray[binary_mask]
            bg_pixels = gray[~binary_mask]
            if len(lesion_pixels) < 10 or len(bg_pixels) < 10:
                return 0.0
            return float(
                abs(np.mean(lesion_pixels) - np.mean(bg_pixels))
                / np.sqrt(np.var(lesion_pixels) + np.var(bg_pixels) + epsilon)
            )

        def compute_ultrasound_speckle_metrics(image: np.ndarray) -> dict:
            gray = ensure_grayscale(image)
            h, w = gray.shape
            patch = gray[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)]
            mean_val = float(np.mean(patch))
            std_val = float(np.std(patch))
            if mean_val < 1e-4:
                return {"speckle_index": 0.0, "enl": 0.0}
            return {
                "speckle_index": float(std_val / mean_val),
                "enl": float((mean_val ** 2) / (std_val ** 2 + 1e-6)),
            }

        def compute_psnr(image: np.ndarray, ref_image: np.ndarray) -> float:
            gray = ensure_grayscale(image).astype(np.float64)
            ref = ensure_grayscale(ref_image).astype(np.float64)
            mse = np.mean((gray - ref) ** 2)
            if mse == 0:
                return 100.0
            return float(20.0 * np.log10(255.0 / np.sqrt(mse)))

        def compute_ssim(image: np.ndarray, ref_image: np.ndarray) -> float:
            gray = ensure_grayscale(image).astype(np.float64)
            ref = ensure_grayscale(ref_image).astype(np.float64)
            c1 = (0.01 * 255) ** 2
            c2 = (0.03 * 255) ** 2
            mu1 = cv2.GaussianBlur(gray, (11, 11), 1.5)
            mu2 = cv2.GaussianBlur(ref, (11, 11), 1.5)
            mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
            sigma1_sq = cv2.GaussianBlur(gray * gray, (11, 11), 1.5) - mu1_sq
            sigma2_sq = cv2.GaussianBlur(ref * ref, (11, 11), 1.5) - mu2_sq
            sigma12 = cv2.GaussianBlur(gray * ref, (11, 11), 1.5) - mu1_mu2
            ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
                (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
            )
            return float(np.mean(ssim_map))

if "Step2Config" not in globals():
    try:
        from .config import Step2Config
    except ImportError:
        from config import Step2Config


def compute_local_contrast(image: np.ndarray, window_size: int = 15) -> float:
    """
    Compute mean local RMS contrast across sliding windows (normalized to [0, 1]).
    Provides a mask-free local contrast indicator alongside CNR.
    """
    gray = ensure_grayscale(image).astype(np.float64) / 255.0
    local_mean = cv2.blur(gray, (window_size, window_size))
    local_sq_mean = cv2.blur(gray * gray, (window_size, window_size))
    local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)
    local_std = np.sqrt(local_var)
    return float(np.mean(local_std))


def compute_dynamic_range_metrics(image: np.ndarray) -> Dict[str, float]:
    """
    Compute robust intensity span (P99 - P1) and mean luminance deviation from mid-gray (127.5).
    """
    gray = ensure_grayscale(image).astype(np.float64)
    p1 = float(np.percentile(gray, 1))
    p99 = float(np.percentile(gray, 99))
    span = max(p99 - p1, 0.0)
    mean_intensity = float(np.mean(gray))
    mean_dev = abs(mean_intensity - 127.5) / 127.5
    return {
        "p1_intensity": p1,
        "p99_intensity": p99,
        "dynamic_range_span": span,
        "mean_intensity": mean_intensity,
        "mean_intensity_deviation": float(np.clip(mean_dev, 0.0, 1.0)),
    }


def extract_agent_quality_features(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    cfg: Optional[Step2Config] = None,
    use_mask_for_features: bool = False,
) -> Dict[str, float]:
    """
    Extract both raw validated IQA metrics and the 4 normalized quality defect indicators
    used as inputs to the Decision Tree Agent.

    Mask-Free Design:
        By default (`use_mask_for_features=False`), the 4 Decision Tree input features
        (`speckle`, `contrast_deficit`, `blur`, `dynamic_range_deficit`) are computed
        STRICTLY from raw ultrasound pixels with ZERO mask dependency.
        If `mask` is provided, it is used ONLY to compute the offline evaluation metric `cnr`.
    """
    cfg = cfg if cfg is not None else Step2Config()
    gray = ensure_grayscale(image)
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Raw validated IQA metrics
    us_speckle = compute_ultrasound_speckle_metrics(gray)
    speckle_index = us_speckle["speckle_index"]
    enl = us_speckle["enl"]
    lap_var = compute_laplacian_variance(gray)
    tenengrad = compute_tenengrad(gray)
    rms_contrast = compute_rms_contrast(gray)
    local_contrast = compute_local_contrast(gray)
    michelson = compute_michelson_contrast(gray)
    if mask is not None and mask.shape[:2] != gray.shape[:2]:
        mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    cnr = compute_cnr(gray, mask) if mask is not None else 0.0
    shannon_ent = compute_shannon_entropy(gray)
    snr_db = compute_snr_mad(gray)
    dr_metrics = compute_dynamic_range_metrics(gray)

    # --- Normalized Defect Indicators in [0, 1] (higher = more severe problem) ---
    # 1. Speckle severity (from Speckle Index Cs)
    speckle_score = float(np.clip(speckle_index / cfg.speckle_max_ref, 0.0, 1.0))

    # 2. Contrast deficit: strictly mask-free local contrast by default
    norm_local_c = float(np.clip(local_contrast / cfg.local_contrast_max_ref, 0.0, 1.0))
    if use_mask_for_features and mask is not None and cnr > 0.0:
        norm_cnr = float(np.clip(cnr / cfg.cnr_max_ref, 0.0, 1.0))
        effective_contrast = 0.5 * norm_local_c + 0.5 * norm_cnr
    else:
        effective_contrast = norm_local_c
    contrast_deficit = float(np.clip(1.0 - effective_contrast, 0.0, 1.0))

    # 3. Blur severity (from Variance of Laplacian)
    norm_sharpness = float(np.clip(np.log1p(lap_var) / cfg.laplacian_log_max_ref, 0.0, 1.0))
    blur_score = float(np.clip(1.0 - norm_sharpness, 0.0, 1.0))

    # 4. Dynamic Range / Intensity deficit (from intensity span & luminance balance)
    norm_span = float(np.clip(dr_metrics["dynamic_range_span"] / cfg.dynamic_range_span_ref, 0.0, 1.0))
    dr_deficit = float(
        np.clip(0.65 * (1.0 - norm_span) + 0.35 * dr_metrics["mean_intensity_deviation"], 0.0, 1.0)
    )

    # Composite quality index [0, 1] (higher = better overall quality)
    norm_snr = float(np.clip((snr_db + 10.0) / 60.0, 0.0, 1.0))
    composite_quality = float(
        0.25 * (1.0 - speckle_score)
        + 0.25 * (1.0 - contrast_deficit)
        + 0.20 * (1.0 - blur_score)
        + 0.15 * (1.0 - dr_deficit)
        + 0.15 * norm_snr
    )

    return {
        # Agent Decision Tree input features
        "speckle": speckle_score,
        "contrast_deficit": contrast_deficit,
        "blur": blur_score,
        "dynamic_range_deficit": dr_deficit,
        # Raw physical metrics for analysis & reward computation
        "speckle_index": speckle_index,
        "enl": enl,
        "local_contrast": local_contrast,
        "cnr": cnr,
        "rms_contrast": rms_contrast,
        "michelson_contrast": michelson,
        "laplacian_variance": lap_var,
        "tenengrad_gradient": tenengrad,
        "shannon_entropy": shannon_ent,
        "snr_db": snr_db,
        "dynamic_range_span": dr_metrics["dynamic_range_span"],
        "mean_intensity": dr_metrics["mean_intensity"],
        "composite_quality": composite_quality,
    }


def compute_structural_preservation(original: np.ndarray, enhanced: np.ndarray) -> Dict[str, float]:
    """Compute SSIM and PSNR between original and enhanced image to detect unwanted alterations."""
    return {
        "ssim": compute_ssim(enhanced, original),
        "psnr": compute_psnr(enhanced, original),
    }


def _gradient_magnitude(gray_uint8: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray_uint8, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_uint8, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2)


def compute_clinical_preservation_metrics(
    original: np.ndarray,
    enhanced: np.ndarray,
    mask: Optional[np.ndarray],
) -> Dict[str, float]:
    """
    STRICTLY OFFLINE evaluation of tumor/lesion clinical property preservation before vs. after enhancement.
    Requires a ground-truth lesion mask (never used during online inference).

    Metrics computed:
      - before_cnr, after_cnr, delta_cnr
      - before_lesion_mean, after_lesion_mean, lesion_intensity_shift
      - before_boundary_grad, after_boundary_grad, boundary_grad_ratio (margin sharpness)
      - lesion_roi_ssim, lesion_roi_psnr (structural preservation inside lesion bounding box)
      - before_shadow_ratio, after_shadow_ratio, shadow_ratio_delta (posterior acoustic shadowing)
    """
    nan_result = {
        "has_valid_lesion": False,
        "before_cnr": np.nan,
        "after_cnr": np.nan,
        "delta_cnr": np.nan,
        "before_lesion_mean": np.nan,
        "after_lesion_mean": np.nan,
        "lesion_intensity_shift": np.nan,
        "before_boundary_grad": np.nan,
        "after_boundary_grad": np.nan,
        "boundary_grad_ratio": np.nan,
        "lesion_roi_ssim": np.nan,
        "lesion_roi_psnr": np.nan,
        "before_shadow_ratio": np.nan,
        "after_shadow_ratio": np.nan,
        "shadow_ratio_delta": np.nan,
    }
    if mask is None:
        return nan_result

    orig_g = ensure_grayscale(original)
    enh_g = ensure_grayscale(enhanced)
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]
    if mask.shape[:2] != orig_g.shape[:2]:
        mask = cv2.resize(mask, (orig_g.shape[1], orig_g.shape[0]), interpolation=cv2.INTER_NEAREST)

    binary = (mask > 0).astype(np.uint8)
    if int(binary.sum()) < 25 or int((binary == 0).sum()) < 25:
        return nan_result

    eps = 1e-6
    before_cnr = compute_cnr(orig_g, binary)
    after_cnr = compute_cnr(enh_g, binary)

    b_lesion_mean = float(np.mean(orig_g[binary > 0]))
    a_lesion_mean = float(np.mean(enh_g[binary > 0]))

    # Lesion boundary ring (margin definition): dilate(3px) - erode(3px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated = cv2.dilate(binary, kernel)
    eroded = cv2.erode(binary, kernel)
    ring = (dilated - eroded) > 0
    if int(ring.sum()) >= 10:
        b_bgrad = float(np.mean(_gradient_magnitude(orig_g)[ring]))
        a_bgrad = float(np.mean(_gradient_magnitude(enh_g)[ring]))
        bgrad_ratio = float(a_bgrad / (b_bgrad + eps))
    else:
        b_bgrad, a_bgrad, bgrad_ratio = np.nan, np.nan, np.nan

    # Lesion ROI SSIM & PSNR (with 8px context margin)
    ys, xs = np.where(binary > 0)
    h, w = orig_g.shape[:2]
    y1, y2 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
    x1, x2 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)
    roi_orig = orig_g[y1:y2, x1:x2]
    roi_enh = enh_g[y1:y2, x1:x2]
    if roi_orig.shape[0] >= 16 and roi_orig.shape[1] >= 16:
        roi_ssim = compute_ssim(roi_enh, roi_orig)
        roi_psnr = compute_psnr(roi_enh, roi_orig)
    else:
        roi_ssim, roi_psnr = np.nan, np.nan

    # Posterior acoustic shadow ratio: mean intensity directly below lesion / adjacent flanking band
    y_bot = int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    lesion_w = max(x_max - x_min, 10)
    sh_y1, sh_y2 = min(h, y_bot + 2), min(h, y_bot + 32)
    if sh_y2 - sh_y1 >= 6:
        post_patch = (orig_g[sh_y1:sh_y2, x_min:x_max + 1], enh_g[sh_y1:sh_y2, x_min:x_max + 1])
        flank_mask = np.ones(w, dtype=bool)
        flank_mask[max(0, x_min):min(w, x_max + 1)] = False
        flank_lo = max(0, x_min - lesion_w)
        flank_hi = min(w, x_max + 1 + lesion_w)
        sel = np.zeros(w, dtype=bool)
        sel[flank_lo:flank_hi] = True
        sel &= flank_mask
        if int(sel.sum()) >= 6:
            b_sh = float(np.mean(post_patch[0]) / (np.mean(orig_g[sh_y1:sh_y2, sel]) + eps))
            a_sh = float(np.mean(post_patch[1]) / (np.mean(enh_g[sh_y1:sh_y2, sel]) + eps))
            d_sh = float(a_sh - b_sh)
        else:
            b_sh, a_sh, d_sh = np.nan, np.nan, np.nan
    else:
        b_sh, a_sh, d_sh = np.nan, np.nan, np.nan

    return {
        "has_valid_lesion": True,
        "before_cnr": float(before_cnr),
        "after_cnr": float(after_cnr),
        "delta_cnr": float(after_cnr - before_cnr),
        "before_lesion_mean": b_lesion_mean,
        "after_lesion_mean": a_lesion_mean,
        "lesion_intensity_shift": float(a_lesion_mean - b_lesion_mean),
        "before_boundary_grad": b_bgrad,
        "after_boundary_grad": a_bgrad,
        "boundary_grad_ratio": bgrad_ratio,
        "lesion_roi_ssim": float(roi_ssim),
        "lesion_roi_psnr": float(roi_psnr),
        "before_shadow_ratio": b_sh,
        "after_shadow_ratio": a_sh,
        "shadow_ratio_delta": d_sh,
    }
