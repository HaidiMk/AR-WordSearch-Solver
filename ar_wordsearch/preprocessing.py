"""Classical Computer Vision preprocessing & T1 noise/blur utilities.

Directly builds on course labs:
- Lecture 1: Grayscale conversion, resizing, flipping.
- Lab 2 & 3: Gaussian, Median, Bilateral filtering, CLAHE, Morphology.
- Lab 7: Otsu vs Adaptive Thresholding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class PreprocessedFrame:
    """Holds both full-resolution (for letter reading) and downscaled (for grid detection) frames."""

    full_bgr: np.ndarray
    full_gray: np.ndarray
    small_bgr: np.ndarray
    small_gray: np.ndarray
    small_binary: np.ndarray
    scale_x: float  # full_width / small_width
    scale_y: float  # full_height / small_height
    blur_score: float


def to_grayscale(frame: np.ndarray) -> np.ndarray:
    """Convert BGR image to single-channel grayscale (pass-through if already 2D)."""
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def downscale_frame(
    frame: np.ndarray, max_width: int = 640
) -> Tuple[np.ndarray, float, float]:
    """Downscale frame proportionally if wider than max_width.

    Returns (small_frame, scale_x, scale_y) where multiplying a downscaled
    coordinate by (scale_x, scale_y) maps it back to full-resolution coordinates.
    """
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame.copy(), 1.0, 1.0
    ratio = max_width / float(w)
    new_w = max_width
    new_h = max(1, int(round(h * ratio)))
    small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    scale_x = w / float(new_w)
    scale_y = h / float(new_h)
    return small, scale_x, scale_y


# --- Denoising Filters (Lab 2 & 3) ---

def apply_gaussian(image: np.ndarray, ksize: int = 5, sigma: float = 0.0) -> np.ndarray:
    k = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(image, (k, k), sigma)


def apply_median(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    k = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.medianBlur(image, k)


def apply_bilateral(
    image: np.ndarray, d: int = 9, sigma_color: float = 75.0, sigma_space: float = 75.0
) -> np.ndarray:
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


# --- Illumination Normalization & Thresholding (Lab 2 & 3, Lab 7) ---

def apply_clahe(
    gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def apply_background_normalization(gray: np.ndarray, kernel_size: int = 51) -> np.ndarray:
    """Remove uneven lighting/shadows by dividing by a heavily blurred background estimate."""
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    normalized = cv2.divide(gray, bg, scale=255)
    return normalized


def apply_otsu_threshold(gray: np.ndarray, invert: bool = True) -> np.ndarray:
    """Global Otsu thresholding (Lab 7)."""
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
    return binary


def apply_adaptive_threshold(
    gray: np.ndarray,
    block_size: int = 21,
    c_val: int = 10,
    invert: bool = True,
) -> np.ndarray:
    """Local Adaptive Gaussian thresholding for uneven lighting & shadows (Lab 7)."""
    b = block_size if block_size % 2 == 1 else block_size + 1
    b = max(3, b)
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, b, c_val
    )


# --- Quality & Synthetic Degradation Utilities (for T1 Experiments) ---

def compute_psnr(reference: np.ndarray, target: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two uint8 images."""
    if reference.shape != target.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} vs {target.shape}")
    diff = reference.astype(np.float64) - target.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def add_gaussian_noise(
    image: np.ndarray, sigma: float = 20.0, seed: int = 42
) -> np.ndarray:
    """Add synthetic zero-mean Gaussian noise."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, image.shape)
    noisy = np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    return noisy


def add_salt_pepper_noise(
    image: np.ndarray, amount: float = 0.04, seed: int = 42
) -> np.ndarray:
    """Add synthetic salt-and-pepper impulse noise."""
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    probs = rng.random(image.shape[:2])
    noisy[probs < (amount / 2.0)] = 0
    noisy[probs > (1.0 - amount / 2.0)] = 255
    return noisy


def add_uneven_illumination(
    gray: np.ndarray, min_factor: float = 0.35, max_factor: float = 1.05
) -> np.ndarray:
    """Simulate a diagonal shadow / uneven lighting gradient across the page."""
    h, w = gray.shape[:2]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    grad = 0.65 * xx + 0.35 * yy
    mask = min_factor + (max_factor - min_factor) * grad
    lit = np.clip(gray.astype(np.float32) * mask, 0, 255).astype(np.uint8)
    return lit


def apply_synthetic_motion_blur(
    image: np.ndarray, kernel_size: int = 15, angle: float = 0.0
) -> np.ndarray:
    """Apply synthetic linear motion blur using a rotated line PSF kernel."""
    k = max(3, kernel_size if kernel_size % 2 == 1 else kernel_size + 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    if angle != 0.0:
        center = (k / 2.0 - 0.5, k / 2.0 - 0.5)
        rot = cv2.getRotationMatrix2D(center, angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(kernel.sum())
    if s > 0:
        kernel /= s
    return cv2.filter2D(image, -1, kernel)


def estimate_blur_laplacian(gray: np.ndarray) -> float:
    """Variance of Laplacian sharpness metric (lower = blurrier / motion blur)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --- Fast Real-Time Pipeline Preprocessing ---

def preprocess_frame(
    frame: np.ndarray,
    max_width: int = 640,
    use_clahe: bool = False,
) -> PreprocessedFrame:
    """Prepare full-res grayscale (for T3 reading) and downscaled binary (for T2 detection)."""
    full_gray = to_grayscale(frame)
    small_bgr, scale_x, scale_y = downscale_frame(frame, max_width=max_width)
    small_gray = to_grayscale(small_bgr)

    if use_clahe:
        small_gray = apply_clahe(small_gray)

    denoised = apply_gaussian(small_gray, ksize=5)
    small_binary = apply_adaptive_threshold(denoised, block_size=21, c_val=10, invert=True)
    blur_score = estimate_blur_laplacian(small_gray)

    return PreprocessedFrame(
        full_bgr=frame,
        full_gray=full_gray,
        small_bgr=small_bgr,
        small_gray=small_gray,
        small_binary=small_binary,
        scale_x=scale_x,
        scale_y=scale_y,
        blur_score=blur_score,
    )


def fit_frame_gray(gray: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a grayscale image to (width, height) if needed (used for real snapshots)."""
    if gray.shape[1] == width and gray.shape[0] == height:
        return gray
    return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
