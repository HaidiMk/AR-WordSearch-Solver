"""Grid Detection, Perspective Transform, and Dimension Estimation (Task T2).

Classical Computer Vision pipeline (OpenCV + NumPy only):
- Lab 2-3: Background normalization (shadows), morphological dilation (bridging broken
           frame borders under pen occlusion/blur) & opening (internal grid lines).
- Lab 4:   Frequency-based periodicity check on 1D projection profiles (kills harmonics).
- Lab 5:   Contours, approxPolyDP, convexHull, isContourConvex, warpPerspective.
- Lab 6:   cornerSubPix sub-pixel corner refinement, Homography H and H_inv.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .grid_map import GridMap, build_grid_map
from .preprocessing import (
    PreprocessedFrame,
    apply_adaptive_threshold,
    apply_background_normalization,
    apply_gaussian,
)

MIN_GRID_DIM = 8
MAX_GRID_DIM = 16


@dataclass
class GridDetectionResult:
    """Output of Task T2 passed to T3 (reading) and T5 (AR projection)."""

    corners: np.ndarray        # (4, 2) float32 in full-res coords [TL, TR, BR, BL]
    H: np.ndarray              # (3, 3) float64: full-res frame -> warped grid
    H_inv: np.ndarray          # (3, 3) float64: warped grid -> full-res frame
    rows: int
    cols: int
    cell_size: int
    warped_bgr: np.ndarray     # (rows*cell_size, cols*cell_size, 3)
    warped_gray: np.ndarray    # (rows*cell_size, cols*cell_size)
    grid_map: GridMap
    score: float
    row_score: float
    col_score: float
    valid_cell_ratio: float
    has_internal_lines: bool
    candidates_checked: int
    row_profile: np.ndarray    # 1D ink profile along rows (for debug/report plots)
    col_profile: np.ndarray    # 1D ink profile along cols (for debug/report plots)


# ------------------------------------------------------------------ Geometry

def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corners deterministically as [TL, TR, BR, BL] at any rotation angle.

    1. Sort clockwise around centroid using atan2 (guarantees non-crossing quad).
    2. Rotate cyclically so index 0 is the corner closest to top-left (handles 45 deg
       rotations deterministically via (x + y, y, x) tie-breaking).
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cw = pts[np.argsort(angles)]  # In image coords (+y down), increasing angle is CW

    min_xy = cw.min(axis=0)
    rel = cw - min_xy
    sums = rel[:, 0] + rel[:, 1]
    min_sum = float(sums.min())
    tied = [i for i in range(4) if abs(float(sums[i]) - min_sum) <= 2.0]
    start_idx = min(tied, key=lambda i: (float(cw[i, 1]), float(cw[i, 0])))

    return np.roll(cw, -start_idx, axis=0).astype(np.float32)


def _quad_geometry_valid(quad: np.ndarray, min_side: float = 30.0) -> bool:
    """Reject slivers, tiny quads, or extreme perspective distortions."""
    ordered = order_corners(quad)
    edges = [
        float(np.linalg.norm(ordered[(i + 1) % 4] - ordered[i]))
        for i in range(4)
    ]
    if min(edges) < min_side:
        return False

    avg_w = 0.5 * (edges[0] + edges[2])
    avg_h = 0.5 * (edges[1] + edges[3])
    aspect = max(avg_w, avg_h) / max(1e-6, min(avg_w, avg_h))
    if aspect > 2.6:
        return False

    for i in range(4):
        v1 = ordered[(i - 1) % 4] - ordered[i]
        v2 = ordered[(i + 1) % 4] - ordered[i]
        cos_a = float(np.dot(v1, v2)) / (
            float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        )
        angle_deg = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
        if not (35.0 <= angle_deg <= 145.0):
            return False

    return True


def _extract_quads_from_mask(
    mask: np.ndarray,
    min_area_frac: float = 0.025,
    max_area_frac: float = 0.92,
    use_hull_fallback: bool = True,
) -> List[Tuple[float, np.ndarray]]:
    """Extract convex quadrilateral candidates from a single downscaled binary mask."""
    h, w = mask.shape[:2]
    img_area = float(h * w)
    min_area = img_area * min_area_frac
    max_area = img_area * max_area_frac
    min_side = max(24.0, min(h, w) * 0.12)

    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out: List[Tuple[float, np.ndarray]] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)
        if peri < 4.0 * min_side:
            continue

        quad: Optional[np.ndarray] = None
        quad_area = area

        # Direct polygonal approximation for intact closed frames
        if min_area <= area <= max_area:
            for eps in (0.02, 0.03, 0.04):
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = approx.reshape(4, 2).astype(np.float32)
                    break

        # Convex hull fallback (Lab 5): recovers hollow frames broken by a pen,
        # mild shadow edge, or motion blur where contourArea collapses but hull stays intact.
        if quad is None and use_hull_fallback:
            hull = cv2.convexHull(cnt)
            h_area = cv2.contourArea(hull)
            if min_area <= h_area <= max_area:
                h_peri = cv2.arcLength(hull, True)
                if peri >= 0.85 * h_peri:
                    for eps in (0.02, 0.035):
                        approx = cv2.approxPolyDP(hull, eps * h_peri, True)
                        if len(approx) == 4 and cv2.isContourConvex(approx):
                            quad = approx.reshape(4, 2).astype(np.float32)
                            quad_area = h_area
                            break

        if quad is not None and _quad_geometry_valid(quad, min_side=min_side):
            out.append((float(quad_area), order_corners(quad)))

    return out


def _deduplicate_quads(
    raw_quads: List[Tuple[float, np.ndarray]],
    max_candidates: int = 8,
) -> List[np.ndarray]:
    """Deduplicate near-identical quads (e.g. outer vs inner thickness of the same frame)."""
    raw_quads.sort(key=lambda item: item[0], reverse=True)
    unique: List[np.ndarray] = []
    for area, quad in raw_quads:
        is_dup = False
        ref_scale = float(np.sqrt(max(1.0, area)))
        for existing in unique:
            max_corner_dist = float(np.linalg.norm(quad - existing, axis=1).max())
            if max_corner_dist < 0.06 * ref_scale:
                is_dup = True
                break
        if not is_dup:
            unique.append(quad)
            if len(unique) >= max_candidates:
                break
    return unique


def find_quad_candidates(
    small_binary: np.ndarray,
    small_gray: Optional[np.ndarray] = None,
    min_area_frac: float = 0.025,
    max_area_frac: float = 0.92,
    max_candidates: int = 8,
    include_fallback_masks: bool = False,
) -> List[np.ndarray]:
    """Extract unique convex quadrilateral candidates from downscaled masks."""
    raw = _extract_quads_from_mask(
        small_binary, min_area_frac=min_area_frac, max_area_frac=max_area_frac
    )

    if include_fallback_masks:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(small_binary, kernel, iterations=1)
        raw.extend(
            _extract_quads_from_mask(
                dilated, min_area_frac=min_area_frac, max_area_frac=max_area_frac
            )
        )
        if small_gray is not None:
            # Background normalization removes sharp cast shadows (Lab 2-3 / T1)
            bg_norm = apply_background_normalization(small_gray, kernel_size=31)
            bg_bin = apply_adaptive_threshold(
                apply_gaussian(bg_norm, ksize=3), block_size=15, c_val=10, invert=True
            )
            raw.extend(
                _extract_quads_from_mask(
                    bg_bin, min_area_frac=min_area_frac, max_area_frac=max_area_frac
                )
            )

    return _deduplicate_quads(raw, max_candidates=max_candidates)


def refine_corners_subpix(
    full_gray: np.ndarray,
    corners_full: np.ndarray,
    win_size: int = 7,
    max_shift_px: float = 10.0,
) -> np.ndarray:
    """Refine the 4 corner positions to sub-pixel accuracy on the full-resolution grayscale image."""
    h, w = full_gray.shape[:2]
    orig = np.asarray(corners_full, dtype=np.float32).reshape(4, 2)
    margin = float(win_size + 1)

    if (
        np.any(orig[:, 0] < margin)
        or np.any(orig[:, 0] > w - 1 - margin)
        or np.any(orig[:, 1] < margin)
        or np.any(orig[:, 1] > h - 1 - margin)
    ):
        return orig.copy()

    pts = orig.reshape(-1, 1, 2).copy()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(full_gray, pts, (win_size, win_size), (-1, -1), criteria)
    refined = pts.reshape(4, 2)

    shifts = np.linalg.norm(refined - orig, axis=1)
    out = orig.copy()
    for i in range(4):
        if shifts[i] <= max_shift_px:
            out[i] = refined[i]
    return order_corners(out)


# --------------------------------------------------- Dimension Estimation & Scoring

def _strip_outer_border(binary: np.ndarray, base_trim_frac: float = 0.02) -> np.ndarray:
    """Remove the black outer grid frame so edge rows/cols do not bias projections."""
    h, w = binary.shape[:2]
    my = max(2, int(round(h * base_trim_frac)))
    mx = max(2, int(round(w * base_trim_frac)))
    inner = binary[my : h - my, mx : w - mx]
    if inner.size == 0:
        return binary

    max_strip_y = max(1, int(round(inner.shape[0] * 0.04)))
    max_strip_x = max(1, int(round(inner.shape[1] * 0.04)))

    top, bottom = 0, inner.shape[0]
    for _ in range(max_strip_y):
        if (inner[top, :] > 0).mean() > 0.65:
            top += 1
        else:
            break
    for _ in range(max_strip_y):
        if (inner[bottom - 1, :] > 0).mean() > 0.65:
            bottom -= 1
        else:
            break

    left, right = 0, inner.shape[1]
    for _ in range(max_strip_x):
        if (inner[:, left] > 0).mean() > 0.65:
            left += 1
        else:
            break
    for _ in range(max_strip_x):
        if (inner[:, right - 1] > 0).mean() > 0.65:
            right -= 1
        else:
            break

    cropped = inner[top:bottom, left:right]
    return cropped if cropped.shape[0] >= 32 and cropped.shape[1] >= 32 else inner


def _remove_internal_grid_lines(binary: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Detect and suppress internal cell lines via morphological opening (Lab 2-3)."""
    h, w = binary.shape[:2]
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 3), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 3)))

    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    line_mask = cv2.bitwise_or(h_lines, v_lines)
    has_lines = bool((line_mask > 0).mean() > 0.015)
    if not has_lines:
        return binary, False

    dilated = cv2.dilate(
        line_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
    )
    cleaned = cv2.bitwise_and(binary, cv2.bitwise_not(dilated))
    if (cleaned > 0).mean() < 0.015:
        return binary, False
    return cleaned, True


def _score_axis_periodicity(
    profile: np.ndarray,
    min_n: int = MIN_GRID_DIM,
    max_n: int = MAX_GRID_DIM,
) -> Tuple[int, float]:
    """Estimate number of cells N in [min_n, max_n] along one 1D ink projection profile."""
    L = len(profile)
    if L < max_n * 3:
        return min_n, 0.0

    p = profile.astype(np.float64)
    p_mean = float(p.mean())
    p_std = float(p.std())
    if p_mean < 0.012 or p_std < 0.012:
        return min_n, 0.0

    p_zero = p - p_mean
    p_norm = float(np.linalg.norm(p_zero))
    if p_norm < 1e-8:
        return min_n, 0.0

    t = (np.arange(L, dtype=np.float64) + 0.5) / float(L)

    best_n = min_n
    best_score = -1.0

    for n in range(min_n, max_n + 1):
        c_wave = -np.cos(2.0 * np.pi * n * t)
        s_wave = np.sin(2.0 * np.pi * n * t)

        c_norm = float(np.linalg.norm(c_wave))
        s_norm = float(np.linalg.norm(s_wave))

        r_cos = float(np.dot(p_zero, c_wave)) / (p_norm * c_norm + 1e-12)
        r_sin = float(np.dot(p_zero, s_wave)) / (p_norm * s_norm + 1e-12)
        r_mag = float(np.hypot(r_cos, r_sin))

        step = L / float(n)
        valley_vals: List[float] = []
        center_vals: List[float] = []
        v_rad = max(1, int(round(0.08 * step)))
        for k in range(n):
            c_start = int(round((k + 0.25) * step))
            c_end = max(c_start + 1, int(round((k + 0.75) * step)))
            center_vals.append(float(p[c_start:c_end].mean()))
            if k > 0:
                b = int(round(k * step))
                v0 = max(0, b - v_rad)
                v1 = min(L, b + v_rad + 1)
                valley_vals.append(float(p[v0:v1].min()))

        mean_center = float(np.mean(center_vals)) if center_vals else 0.0
        mean_valley = float(np.mean(valley_vals)) if valley_vals else 0.0
        valley_contrast = (
            max(0.0, (mean_center - mean_valley) / (mean_center + 1e-6))
            if mean_center > 1e-6
            else 0.0
        )

        phase_bonus = max(0.0, r_cos)
        score = 0.55 * r_mag + 0.25 * phase_bonus + 0.20 * valley_contrast
        if r_cos < -0.15:
            score *= 0.5

        if score > best_score:
            best_score = score
            best_n = n

    return best_n, float(best_score)


def _cell_occupancy_ratio(binary: np.ndarray, rows: int, cols: int) -> float:
    """Fraction of (rows x cols) cells with plausible capital-letter ink density."""
    h, w = binary.shape[:2]
    ys = np.linspace(0, h, rows + 1, dtype=int)
    xs = np.linspace(0, w, cols + 1, dtype=int)

    valid = 0
    total = rows * cols
    for r in range(rows):
        for c in range(cols):
            cell = binary[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            if cell.size == 0:
                continue
            ink_frac = float((cell > 0).mean())
            if 0.025 <= ink_frac <= 0.68:
                valid += 1

    return valid / float(max(1, total))



def _trim_excess_white_margin_1d(profile: np.ndarray) -> Tuple[int, int]:
    """Trim excess empty white padding at both ends of a 1D ink profile down to 0.5 * median_gap."""
    L = len(profile)
    p = profile.astype(np.float64)
    p_max = float(p.max())
    if p_max <= 1e-6:
        return 0, L

    thresh = max(0.012, 0.08 * p_max)
    runs: List[Tuple[int, int]] = []
    in_run = False
    s = 0
    for i in range(L):
        if p[i] > thresh:
            if not in_run:
                s = i
                in_run = True
        else:
            if in_run:
                if i - s >= 2:
                    runs.append((s, i))
                in_run = False
    if in_run and (L - s) >= 2:
        runs.append((s, L))

    if len(runs) < 4:
        return 0, L

    pos_gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1) if runs[i + 1][0] > runs[i][1]]
    if not pos_gaps:
        return 0, L
    half_gap = 0.5 * float(np.median(pos_gaps))

    start = int(round(max(0.0, float(runs[0][0]) - half_gap)))
    end = int(round(min(float(L), float(runs[-1][1]) + half_gap)))
    # Guardrail: do not trim >35% of the frame (avoids collapsing sparse prose pages into fake grids)
    if (end - start) < 0.65 * L:
        return 0, L
    return start, end


def estimate_grid_dimensions(
    probe_gray: np.ndarray,
    min_n: int = MIN_GRID_DIM,
    max_n: int = MAX_GRID_DIM,
) -> Tuple[int, int, float, float, float, bool, np.ndarray, np.ndarray]:
    """Infer (rows, cols) and grid quality scores from a warped grayscale grid probe."""
    denoised = apply_gaussian(probe_gray, ksize=3)
    binary = apply_adaptive_threshold(denoised, block_size=21, c_val=10, invert=True)
    inner = _strip_outer_border(binary)
    letters_bin, has_lines = _remove_internal_grid_lines(inner)

    raw_col_p = (letters_bin > 0).mean(axis=0).astype(np.float32)
    raw_row_p = (letters_bin > 0).mean(axis=1).astype(np.float32)
    x0, x1 = _trim_excess_white_margin_1d(raw_col_p)
    y0, y1 = _trim_excess_white_margin_1d(raw_row_p)
    trimmed_bin = letters_bin[y0:y1, x0:x1]

    col_profile = (trimmed_bin > 0).mean(axis=0).astype(np.float32)
    row_profile = (trimmed_bin > 0).mean(axis=1).astype(np.float32)

    cols, col_score = _score_axis_periodicity(col_profile, min_n=min_n, max_n=max_n)
    rows, row_score = _score_axis_periodicity(row_profile, min_n=min_n, max_n=max_n)
    valid_ratio = _cell_occupancy_ratio(trimmed_bin, rows, cols)

    return (
        rows,
        cols,
        row_score,
        col_score,
        valid_ratio,
        has_lines,
        row_profile,
        col_profile,
    )


# --------------------------------------------------------------- Main Detector

def _evaluate_candidates(
    candidates_small: List[np.ndarray],
    prep: PreprocessedFrame,
    probe_size: int,
    min_axis_score: float,
    min_valid_cell_ratio: float,
    min_total_score: float,
):
    """Score a list of downscaled quad candidates and return the best passing payload."""
    scale_vec = np.array([prep.scale_x, prep.scale_y], dtype=np.float32)
    probe_dst = np.array(
        [
            [0.0, 0.0],
            [float(probe_size), 0.0],
            [float(probe_size), float(probe_size)],
            [0.0, float(probe_size)],
        ],
        dtype=np.float32,
    )

    best_payload = None
    best_score = -1.0

    for quad_small in candidates_small:
        H_probe = cv2.getPerspectiveTransform(quad_small, probe_dst)
        probe_gray = cv2.warpPerspective(
            prep.small_gray, H_probe, (probe_size, probe_size), flags=cv2.INTER_LINEAR
        )
        quad_full = order_corners(quad_small * scale_vec)

        (
            rows,
            cols,
            row_score,
            col_score,
            valid_ratio,
            has_lines,
            row_profile,
            col_profile,
        ) = estimate_grid_dimensions(probe_gray)

        if row_score < min_axis_score or col_score < min_axis_score:
            continue
        if valid_ratio < min_valid_cell_ratio:
            continue

        total_score = 0.5 * (row_score + col_score) * (0.4 + 0.6 * valid_ratio)
        if total_score < min_total_score:
            continue

        if total_score > best_score:
            best_score = total_score
            best_payload = (
                quad_full,
                rows,
                cols,
                row_score,
                col_score,
                valid_ratio,
                has_lines,
                row_profile,
                col_profile,
                float(total_score),
            )

    return best_payload



def _estimate_inner_span_1d(
    profile: np.ndarray,
    n: int,
    min_trim_frac: float = 0.022,
) -> Tuple[float, float, bool]:
    """Locate the [start, end] span of `n` equally spaced letter cells along a 1D ink profile.

    Handles printed puzzles that have generous white padding inside the black outer frame
    (where uniform division of the black frame would cut through the top/bottom/outer letters).
    """
    L = len(profile)
    if L < n * 4:
        return 0.0, float(L), False

    p = profile.astype(np.float64)
    p_max = float(p.max())
    if p_max <= 1e-6:
        return 0.0, float(L), False

    thresh = max(0.012, 0.08 * p_max)
    runs: List[Tuple[int, int]] = []
    in_run = False
    start_i = 0
    for i in range(L):
        if p[i] > thresh:
            if not in_run:
                start_i = i
                in_run = True
        else:
            if in_run:
                if i - start_i >= 2:
                    runs.append((start_i, i))
                in_run = False
    if in_run and (L - start_i) >= 2:
        runs.append((start_i, L))

    if len(runs) < max(2, n // 2):
        return 0.0, float(L), False

    first_run = runs[0]
    last_run = runs[-1]
    nom_pitch = float(L) / float(n)
    widths = [e - st for st, e in runs if (e - st) <= nom_pitch * 1.15]
    med_w = float(np.median(widths)) if widths else (0.55 * nom_pitch)

    c_first = 0.5 * (first_run[0] + first_run[1])
    c_last = 0.5 * (last_run[0] + last_run[1])
    if (first_run[1] - first_run[0]) > nom_pitch * 1.1:
        c_first = float(first_run[0]) + 0.5 * med_w
    if (last_run[1] - last_run[0]) > nom_pitch * 1.1:
        c_last = float(last_run[1]) - 0.5 * med_w

    pitch = (c_last - c_first) / float(max(1, n - 1))
    if not (0.65 * nom_pitch <= pitch <= 1.02 * nom_pitch):
        return 0.0, float(L), False

    span_start = max(0.0, c_first - 0.5 * pitch)
    span_end = min(float(L), c_last + 0.5 * pitch)
    trim_frac = max(span_start, float(L) - span_end) / float(L)
    return span_start, span_end, (trim_frac >= min_trim_frac)


def _refine_inner_padding(
    prep: PreprocessedFrame,
    H: np.ndarray,
    H_inv: np.ndarray,
    warped_bgr: np.ndarray,
    warped_gray: np.ndarray,
    rows: int,
    cols: int,
    cell_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tighten H, H_inv, and warped grid when significant white padding exists inside the black frame."""
    h, w = warped_gray.shape[:2]
    bg_k = max(21, int(round(cell_size * 0.9)) | 1)
    norm = apply_background_normalization(warped_gray, kernel_size=bg_k)
    blur = cv2.GaussianBlur(norm, (3, 3), 0)
    bsize = max(11, int(round(cell_size * 0.45)) | 1)
    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bsize, 12
    )

    # Clear continuous outer frame border (up to 24% of one cell)
    max_b = max(4, int(round(cell_size * 0.24)))
    top = 0
    for r in range(max_b):
        if (bw[r, :] > 0).mean() > 0.45:
            top = r + 1
    if top > 0:
        bw[: min(h, top + 2), :] = 0
    bot = 0
    for r in range(max_b):
        if (bw[h - 1 - r, :] > 0).mean() > 0.45:
            bot = r + 1
    if bot > 0:
        bw[max(0, h - bot - 2) :, :] = 0
    left = 0
    for c in range(max_b):
        if (bw[:, c] > 0).mean() > 0.45:
            left = c + 1
    if left > 0:
        bw[:, : min(w, left + 2)] = 0
    right = 0
    for c in range(max_b):
        if (bw[:, w - 1 - c] > 0).mean() > 0.45:
            right = c + 1
    if right > 0:
        bw[:, max(0, w - right - 2) :] = 0

    bw, _ = _remove_internal_grid_lines(bw)

    row_p = (bw > 0).mean(axis=1)
    col_p = (bw > 0).mean(axis=0)
    y0, y1, need_y = _estimate_inner_span_1d(row_p, rows)
    x0, x1, need_x = _estimate_inner_span_1d(col_p, cols)

    if not (need_x or need_y):
        return H, H_inv, warped_bgr, warped_gray

    if not need_x:
        x0, x1 = 0.0, float(w)
    if not need_y:
        y0, y1 = 0.0, float(h)

    inner_pts = np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32
    ).reshape(-1, 1, 2)
    inner_full = cv2.perspectiveTransform(inner_pts, H_inv).reshape(4, 2).astype(np.float32)

    dst = np.array(
        [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]],
        dtype=np.float32,
    )
    H_new = cv2.getPerspectiveTransform(inner_full, dst)
    try:
        H_inv_new = np.linalg.inv(H_new)
    except np.linalg.LinAlgError:
        return H, H_inv, warped_bgr, warped_gray

    warped_bgr_new = cv2.warpPerspective(prep.full_bgr, H_new, (w, h), flags=cv2.INTER_LINEAR)
    warped_gray_new = cv2.warpPerspective(prep.full_gray, H_new, (w, h), flags=cv2.INTER_LINEAR)
    return H_new, H_inv_new, warped_bgr_new, warped_gray_new


def detect_grid(
    prep: PreprocessedFrame,
    cell_size: int = 64,
    probe_size: int = 256,
    min_axis_score: float = 0.30,
    min_valid_cell_ratio: float = 0.62,
    min_total_score: float = 0.38,
) -> Optional[GridDetectionResult]:
    """Detect the word-search grid frame, warp to square cells, and build GridMap.

    Uses a fast primary pass on prep.small_binary, and only runs shadow/occlusion
    fallback masks when no confident grid was found in the primary pass.
    Returns None when no valid grid is present (Rejection requirement).
    """
    primary_cands = find_quad_candidates(
        prep.small_binary, small_gray=prep.small_gray, include_fallback_masks=False
    )
    checked = len(primary_cands)
    best_payload = _evaluate_candidates(
        primary_cands,
        prep,
        probe_size=probe_size,
        min_axis_score=min_axis_score,
        min_valid_cell_ratio=min_valid_cell_ratio,
        min_total_score=min_total_score,
    )

    # Fallback pass for cast shadows, pen occlusion, or motion blur breaking the border
    if best_payload is None or best_payload[-1] < 0.55:
        fallback_cands = find_quad_candidates(
            prep.small_binary, small_gray=prep.small_gray, include_fallback_masks=True
        )
        checked = len(fallback_cands)
        fb_payload = _evaluate_candidates(
            fallback_cands,
            prep,
            probe_size=probe_size,
            min_axis_score=min_axis_score,
            min_valid_cell_ratio=min_valid_cell_ratio,
            min_total_score=min_total_score,
        )
        if fb_payload is not None and (
            best_payload is None or fb_payload[-1] > best_payload[-1]
        ):
            best_payload = fb_payload

    if best_payload is None:
        return None

    (
        quad_full,
        rows,
        cols,
        row_score,
        col_score,
        valid_ratio,
        has_lines,
        row_profile,
        col_profile,
        best_score,
    ) = best_payload

    # Sub-pixel corner refinement on full-resolution grayscale (Lab 6)
    corners_refined = refine_corners_subpix(prep.full_gray, quad_full)

    # Final Perspective Warp with square cells (cell_size x cell_size)
    warp_w = cols * cell_size
    warp_h = rows * cell_size
    dst_corners = np.array(
        [
            [0.0, 0.0],
            [float(warp_w), 0.0],
            [float(warp_w), float(warp_h)],
            [0.0, float(warp_h)],
        ],
        dtype=np.float32,
    )

    H = cv2.getPerspectiveTransform(corners_refined, dst_corners)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None

    warped_bgr = cv2.warpPerspective(
        prep.full_bgr, H, (warp_w, warp_h), flags=cv2.INTER_LINEAR
    )
    warped_gray = cv2.warpPerspective(
        prep.full_gray, H, (warp_w, warp_h), flags=cv2.INTER_LINEAR
    )
    # Tighten H / H_inv when the printed sheet has extra white margin inside the black frame
    H, H_inv, warped_bgr, warped_gray = _refine_inner_padding(
        prep, H, H_inv, warped_bgr, warped_gray, rows, cols, cell_size
    )
    grid_map = build_grid_map(rows, cols, cell_size, H_inv)

    return GridDetectionResult(
        corners=corners_refined,
        H=H,
        H_inv=H_inv,
        rows=rows,
        cols=cols,
        cell_size=cell_size,
        warped_bgr=warped_bgr,
        warped_gray=warped_gray,
        grid_map=grid_map,
        score=float(best_score),
        row_score=float(row_score),
        col_score=float(col_score),
        valid_cell_ratio=float(valid_ratio),
        has_internal_lines=has_lines,
        candidates_checked=checked,
        row_profile=row_profile,
        col_profile=col_profile,
    )


def draw_grid_overlay(
    frame: np.ndarray,
    result: Optional[GridDetectionResult],
    show_cells: bool = False,
) -> np.ndarray:
    """Draw detected grid frame, corner numbers 1..4, and optionally inverse-projected cell centers."""
    vis = frame.copy()
    if result is None:
        return vis

    pts = result.corners.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [pts], isClosed=True, color=(0, 220, 90), thickness=3, lineType=cv2.LINE_AA)

    for idx, (x, y) in enumerate(result.corners, start=1):
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(vis, (cx, cy), 6, (0, 80, 255), -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            str(idx),
            (cx + 8, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 80, 255),
            2,
            cv2.LINE_AA,
        )

    if show_cells:
        for r in range(result.rows):
            for c in range(result.cols):
                ix, iy = result.grid_map.cell(r, c).image_center
                cv2.circle(vis, (int(round(ix)), int(round(iy))), 2, (255, 200, 0), -1)

    return vis
