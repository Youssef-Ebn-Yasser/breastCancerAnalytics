"""
Stage 2.2: Candidate Ultrasound Image Enhancement Algorithms (A0 - A5).

Action Space:
- A0: No Enhancement (Identity)
- A1: Bilateral Filter (Target: Speckle Noise)
- A2: CLAHE (Target: Low Contrast)
- A3: Adaptive Gamma Correction (Target: Intensity and Dynamic Range)
- A4: Unsharp Masking (Target: Blurring and Sharpness)
- A5: SRAD Filter - Speckle Reducing Anisotropic Diffusion (Target: Speckle Noise)
"""

from typing import Optional

import cv2
import numpy as np

if "Step2Config" not in globals() or "ACTION_IDS" not in globals():
    try:
        from .config import ACTION_IDS, Step2Config
    except ImportError:
        from config import ACTION_IDS, Step2Config


def _ensure_uint8_gray(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def apply_no_enhancement(image: np.ndarray, cfg: Step2Config) -> np.ndarray:
    """A0: Return original ultrasound image unchanged."""
    return _ensure_uint8_gray(image).copy()


def apply_bilateral_filter(image: np.ndarray, cfg: Step2Config) -> np.ndarray:
    """A1: Edge-preserving Bilateral Filter to suppress acoustic speckle noise."""
    gray = _ensure_uint8_gray(image)
    return cv2.bilateralFilter(
        gray,
        d=cfg.bilateral_d,
        sigmaColor=cfg.bilateral_sigma_color,
        sigmaSpace=cfg.bilateral_sigma_space,
    )


def apply_clahe(image: np.ndarray, cfg: Step2Config) -> np.ndarray:
    """A2: Contrast Limited Adaptive Histogram Equalization (CLAHE) for low-contrast scans."""
    gray = _ensure_uint8_gray(image)
    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=cfg.clahe_tile_grid_size,
    )
    return clahe.apply(gray)


def apply_adaptive_gamma(image: np.ndarray, cfg: Step2Config) -> np.ndarray:
    """
    A3: Adaptive Gamma Correction for poor intensity distribution & dynamic range.
    Automatically computes gamma = log(target_mean / 255) / log(mean_intensity / 255)
    clamped within [gamma_min, gamma_max].
    """
    gray = _ensure_uint8_gray(image)
    mean_val = float(np.mean(gray))
    mean_norm = np.clip(mean_val / 255.0, 0.05, 0.95)
    target_norm = np.clip(cfg.gamma_target_mean / 255.0, 0.05, 0.95)

    gamma = np.log(target_norm) / np.log(mean_norm)
    gamma = float(np.clip(gamma, cfg.gamma_min, cfg.gamma_max))

    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(gray, lut)


def apply_unsharp_masking(image: np.ndarray, cfg: Step2Config) -> np.ndarray:
    """A4: Unsharp Masking to restore blurred edges and lesion margin sharpness."""
    gray = _ensure_uint8_gray(image)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=cfg.unsharp_sigma)
    gray_f = gray.astype(np.float32)
    blurred_f = blurred.astype(np.float32)
    diff = gray_f - blurred_f

    sharpened = gray_f + cfg.unsharp_amount * diff
    if cfg.unsharp_threshold > 0:
        low_contrast_mask = np.abs(diff) < cfg.unsharp_threshold
        sharpened = np.where(low_contrast_mask, gray_f, sharpened)

    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_srad_filter(image: np.ndarray, cfg: Step2Config) -> np.ndarray:
    """
    A5: Speckle Reducing Anisotropic Diffusion (SRAD) Filter (Yu & Acton, 2002).
    PDE-based despeckling specifically designed for multiplicative ultrasound speckle
    while preserving lesion boundaries.
    """
    gray = _ensure_uint8_gray(image)
    img = gray.astype(np.float64) / 255.0
    img = np.maximum(img, cfg.srad_eps)

    eps = cfg.srad_eps
    delta_t = cfg.srad_delta_t

    # Estimate initial speckle scale q0 from central homogeneous tissue region
    h, w = img.shape
    roi = img[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)]
    q0_init = float(np.std(roi) / (np.mean(roi) + eps))
    q0_init = max(q0_init, 0.05)

    for t in range(cfg.srad_num_iter):
        # Directional differences with replicate boundary padding
        north = np.vstack([img[0:1, :], img[:-1, :]]) - img
        south = np.vstack([img[1:, :], img[-1:, :]]) - img
        west = np.hstack([img[:, 0:1], img[:, :-1]]) - img
        east = np.hstack([img[:, 1:], img[:, -1:]]) - img

        # Normalized gradient magnitude squared and Laplacian
        grad_sq = (north ** 2 + south ** 2 + west ** 2 + east ** 2) / (img ** 2 + eps)
        lap = (north + south + west + east) / (img + eps)

        # Instantaneous Coefficient of Variation (ICOV) squared: q^2
        num = 0.5 * grad_sq - (1.0 / 16.0) * (lap ** 2)
        den = (1.0 + 0.25 * lap) ** 2 + eps
        q_sq = np.maximum(num / den, 0.0)

        # Speckle scale function q0(t)
        q0_t = q0_init * np.exp(-cfg.srad_q0_decay * (t * delta_t))
        q0_sq = (q0_t ** 2) + eps

        # Diffusion coefficient c(q)
        c = 1.0 / (1.0 + (q_sq - q0_sq) / (q0_sq * (1.0 + q0_sq) + eps))
        c = np.clip(c, 0.0, 1.0)

        # Divergence of (c * grad(I))
        c_south = np.vstack([c[1:, :], c[-1:, :]])
        c_east = np.hstack([c[:, 1:], c[:, -1:]])
        div = c * north + c_south * south + c * west + c_east * east

        img = img + (delta_t / 4.0) * div
        img = np.clip(img, eps, 1.0)

    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def apply_enhancement_action(
    image: np.ndarray,
    action_id: str,
    cfg: Optional[Step2Config] = None,
) -> np.ndarray:
    """Dispatch helper to apply any candidate action A0..A5."""
    cfg = cfg if cfg is not None else Step2Config()
    action_id = action_id.strip().upper()
    if action_id not in ACTION_IDS:
        raise ValueError(f"Unknown action '{action_id}'. Expected one of {ACTION_IDS}.")

    dispatch = {
        "A0": apply_no_enhancement,
        "A1": apply_bilateral_filter,
        "A2": apply_clahe,
        "A3": apply_adaptive_gamma,
        "A4": apply_unsharp_masking,
        "A5": apply_srad_filter,
    }
    return dispatch[action_id](image, cfg)
