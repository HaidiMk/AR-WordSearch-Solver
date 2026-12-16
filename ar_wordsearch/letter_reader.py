"""Classical Computer Vision Letter Recognition (Task T3).

Implements strictly Classical CV (OpenCV + NumPy, no ML/DL/OCR engines):
- Connected Components (cv2.connectedComponentsWithStats) to isolate each letter.
- Aspect-preserving canonical normalization (32x32 canvas, centered).
- Multi-font Template Bank (A-Z across >= 4 distinct fonts: bundled DejaVu
  TrueType fonts + system Arial/Liberation if present + OpenCV Hershey fonts).
- Normalized Cross-Correlation (NCC, mathematically equivalent to cv2.TM_CCOEFF_NORMED).
- Secondary shape features to disambiguate similar letters (O/Q/D, I/L, B/R/P, C/G):
  enclosed holes (RETR_CCOMP), aspect ratio (w/h), horizontal symmetry, left
  vertical stem coverage, left sharp corners, and bottom-right corner tail.
- Returns per-cell best letter, confidence score, and Top-3 candidates.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .preprocessing import apply_background_normalization

LETTERS: str = string.ascii_uppercase
TEMPLATE_SIZE: int = 32
INNER_SIZE: int = 24


@dataclass(frozen=True)
class CellPrediction:
    """Recognition output for a single grid cell."""

    row: int
    col: int
    letter: str
    confidence: float
    top3: Tuple[Tuple[str, float], ...]
    holes: int
    aspect_ratio: float
    valid: bool


@dataclass
class GridReadResult:
    """Recognition output for an entire grid at one specific 90-deg rotation."""

    rows: int
    cols: int
    rotation_k: int                        # 0=0deg, 1=90deg CW, 2=180deg, 3=270deg CW
    letters: List[List[str]]               # [r][c] -> top-1 predicted char (or '?')
    confidences: np.ndarray                # (rows, cols) float32
    top3: List[List[Tuple[Tuple[str, float], ...]]]
    cells: List[List[CellPrediction]]
    mean_confidence: float


# ------------------------------------------------ Normalization & Shape Features

def count_enclosed_holes(crop_bw: np.ndarray) -> int:
    """Count enclosed interior holes via RETR_CCOMP contour hierarchy (Lab 5)."""
    bh, bw = crop_bw.shape[:2]
    padded = cv2.copyMakeBorder(crop_bw, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    contours, hier = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    min_hole_area = max(3.0, 0.012 * float(bw * bh))
    holes = 0
    for idx, h_info in enumerate(hier[0]):
        if h_info[3] != -1:  # inner contour -> hole
            if cv2.contourArea(contours[idx]) >= min_hole_area:
                holes += 1
    return holes


def compute_secondary_features(
    canvas_u8: np.ndarray,
    aspect: float,
    holes: int,
) -> np.ndarray:
    """Compute classical 6D shape descriptor on a canonical binary glyph canvas.

    Features:
      0: aspect_ratio (w / h)          -> separates I from L/T/H/W/M
      1: holes (0, 1, 2)               -> separates B(2), A/D/O/P/Q/R(1), others(0)
      2: sym_lr (left-right IoU)       -> separates symmetric O/H/M/W from D/Q/C/G/L
      3: left_stem (vertical coverage) -> separates straight-left D/B/E/F/L from curved O/Q/C
      4: left_corners (TL+BL ink)      -> separates sharp-corner D/B/E/F from rounded O/Q/C
      5: br_corner (bottom-right ink)  -> separates Q/R/G tail from O/P/C
    """
    b = canvas_u8 > 0
    b_lr = b[:, ::-1]
    union_lr = int((b | b_lr).sum())
    sym_lr = float((b & b_lr).sum()) / float(max(1, union_lr))

    row_any = b.any(axis=1)
    col_any = b.any(axis=0)
    if not row_any.any() or not col_any.any():
        return np.array([aspect, float(holes), sym_lr, 0.0, 0.0, 0.0], dtype=np.float32)

    r0 = int(np.argmax(row_any))
    r1 = int(len(row_any) - np.argmax(row_any[::-1]))
    c0 = int(np.argmax(col_any))
    c1 = int(len(col_any) - np.argmax(col_any[::-1]))
    crop = b[r0:r1, c0:c1]
    ch, cw = crop.shape

    lw = max(1, int(round(cw * 0.18)))
    left_stem = float(crop[:, :lw].any(axis=1).mean())
    qh = max(1, ch // 5)
    qw = max(1, cw // 5)
    left_corners = 0.5 * (float(crop[:qh, :qw].mean()) + float(crop[ch - qh :, :qw].mean()))
    br_corner = float(crop[ch - qh :, cw - qw :].mean())

    return np.array(
        [aspect, float(holes), sym_lr, left_stem, left_corners, br_corner],
        dtype=np.float32,
    )


def normalize_glyph(
    binary_mask: np.ndarray,
    size: int = TEMPLATE_SIZE,
    inner: int = INNER_SIZE,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, int]]:
    """Crop tight bounding box, resize preserving aspect ratio, center on canvas.

    Returns (canvas_u8, smoothed_float32, aspect_ratio, holes) or None if empty.
    """
    ys, xs = np.where(binary_mask > 0)
    if ys.size == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = binary_mask[y0:y1, x0:x1]
    bh, bw = crop.shape[:2]
    aspect = float(bw) / float(max(1, bh))
    holes = count_enclosed_holes(crop)

    scale = float(inner) / float(max(bh, bw))
    nw = max(1, int(round(bw * scale)))
    nh = max(1, int(round(bh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)

    canvas = np.zeros((size, size), dtype=np.uint8)
    oy = (size - nh) // 2
    ox = (size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    blurred = cv2.GaussianBlur(canvas.astype(np.float32), (3, 3), 0.6)
    return canvas, blurred, aspect, holes


def _to_unit_zero_mean(arr_f32: np.ndarray) -> np.ndarray:
    """Flatten and zero-mean L2-normalize so dot product == cv2.TM_CCOEFF_NORMED."""
    v = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    v = v - float(v.mean())
    norm = float(np.linalg.norm(v))
    if norm <= 1e-6:
        return np.zeros_like(v)
    return v / norm


# ------------------------------------------------------------ Template Bank

def _discover_truetype_fonts() -> List[Tuple[str, Path]]:
    """Locate >= 4 distinct cross-platform TrueType fonts (bundled with Matplotlib + OS)."""
    specs: List[Tuple[str, Path]] = []
    try:
        import matplotlib

        mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for name, filename in [
            ("DejaVuSans-Bold", "DejaVuSans-Bold.ttf"),
            ("DejaVuSans", "DejaVuSans.ttf"),
            ("DejaVuSansMono-Bold", "DejaVuSansMono-Bold.ttf"),
            ("DejaVuSerif-Bold", "DejaVuSerif-Bold.ttf"),
        ]:
            p = mpl_ttf / filename
            if p.exists():
                specs.append((name, p))
    except Exception:
        pass

    for name, path_str in [
        ("Arial-Bold", "C:/Windows/Fonts/arialbd.ttf"),
        ("LiberationSans-Bold", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]:
        p = Path(path_str)
        if p.exists():
            specs.append((name, p))

    return specs


def _render_truetype_glyph(font_path: Path, ch: str, font_px: int = 54) -> Optional[np.ndarray]:
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(font_path), font_px)
    im = Image.new("L", (84, 84), 0)
    ImageDraw.Draw(im).text((12, 8), ch, fill=255, font=font)
    arr = np.array(im, dtype=np.uint8)
    _, bw = cv2.threshold(arr, 127, 255, cv2.THRESH_BINARY)
    return bw


def _render_hershey_glyph(cv_font: int, ch: str, thickness: int = 3) -> np.ndarray:
    im = np.zeros((84, 84), dtype=np.uint8)
    cv2.putText(im, ch, (12, 64), cv_font, 1.8, 255, thickness, cv2.LINE_AA)
    _, bw = cv2.threshold(im, 127, 255, cv2.THRESH_BINARY)
    return bw


# ----------------------------------------------------------- Grid Binarization

def binarize_warped_grid(warped_gray: np.ndarray, cell_size: int) -> np.ndarray:
    """Shadow-invariant binarization of the warped grid with outer/internal frame cleanup."""
    h, w = warped_gray.shape[:2]
    bg_k = max(21, int(round(cell_size * 0.9)) | 1)
    norm = apply_background_normalization(warped_gray, kernel_size=bg_k)
    blur = cv2.GaussianBlur(norm, (3, 3), 0)
    bsize = max(11, int(round(cell_size * 0.45)) | 1)
    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bsize, 12
    )

    # Suppress continuous outer black grid frame on all 4 sides (up to 24% of one cell)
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

    # Suppress internal cell separator lines via morphological opening (Lab 2-3) if present
    h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 3), 1))
    v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 3)))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_k)
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_k)
    line_mask = cv2.bitwise_or(h_lines, v_lines)
    if (line_mask > 0).mean() > 0.015:
        dilated = cv2.dilate(
            line_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
        )
        cleaned = cv2.bitwise_and(bw, cv2.bitwise_not(dilated))
        if (cleaned > 0).mean() >= 0.015:
            bw = cleaned

    return bw


def segment_letter_component(binary_cell: np.ndarray) -> Optional[np.ndarray]:
    """Isolate the main capital letter inside a binary cell via Connected Components."""
    rh, rw = binary_cell.shape[:2]
    if rh < 4 or rw < 4:
        return None

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_cell, connectivity=8
    )
    if num_labels <= 1:
        return None

    cx_roi, cy_roi = rw * 0.5, rh * 0.5
    max_dist = max(1.0, float(np.hypot(cx_roi, cy_roi)))
    min_area = max(8, int(round(0.008 * rh * rw)))

    cands: List[Tuple[float, int, int, float]] = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        touches = x == 0 or y == 0 or (x + cw) >= rw or (y + ch) >= rh
        if touches and (cw < 4 or ch < 4 or area < 0.03 * rh * rw):
            continue

        dist = float(np.hypot(centroids[i][0] - cx_roi, centroids[i][1] - cy_roi)) / max_dist
        score = float(area) * max(0.15, 1.2 - dist)
        if touches and (cw > 0.9 * rw or ch > 0.9 * rh):
            score *= 0.20  # likely pen occlusion edge or border residue
        cands.append((score, i, area, dist))

    if not cands:
        return None

    cands.sort(reverse=True)
    main_idx = cands[0][1]
    main_area = cands[0][2]
    mx0 = int(stats[main_idx, cv2.CC_STAT_LEFT])
    my0 = int(stats[main_idx, cv2.CC_STAT_TOP])
    mx1 = mx0 + int(stats[main_idx, cv2.CC_STAT_WIDTH])
    my1 = my0 + int(stats[main_idx, cv2.CC_STAT_HEIGHT])

    mask = (labels == main_idx).astype(np.uint8) * 255

    # Re-attach broken strokes belonging to the same central letter
    for _, idx, area, dist in cands[1:]:
        if area >= 0.18 * main_area and dist < 0.55:
            x0 = int(stats[idx, cv2.CC_STAT_LEFT])
            y0 = int(stats[idx, cv2.CC_STAT_TOP])
            x1 = x0 + int(stats[idx, cv2.CC_STAT_WIDTH])
            y1 = y0 + int(stats[idx, cv2.CC_STAT_HEIGHT])
            if x0 <= mx1 + 4 and x1 >= mx0 - 4 and y0 <= my1 + 4 and y1 >= my0 - 4:
                mask[labels == idx] = 255

    return mask


# --------------------------------------------------------------- LetterReader

class LetterReader:
    """Multi-font NCC Template Matching + Classical Shape Feature Letter Reader."""

    def __init__(
        self,
        template_size: int = TEMPLATE_SIZE,
        inner_size: int = INNER_SIZE,
        use_secondary_features: bool = True,
    ) -> None:
        self.template_size = template_size
        self.inner_size = inner_size
        self.use_secondary_features = use_secondary_features

        self.font_names: List[str] = []
        self._template_vecs: np.ndarray   # (M, size*size) float32
        self._template_feats: np.ndarray  # (M, 6) float32
        self._template_lidx: np.ndarray   # (M,) int32
        self._letter_cols: List[np.ndarray] = []
        self._template_imgs: Dict[str, List[np.ndarray]] = {ch: [] for ch in LETTERS}

        self._build_templates()

    def _build_templates(self) -> None:
        vecs: List[np.ndarray] = []
        feats: List[np.ndarray] = []
        lidxs: List[int] = []

        # 1) Cross-platform TrueType fonts (DejaVu Sans Bold/Reg, Mono Bold, Serif Bold, etc.)
        try:
            import PIL.ImageFont  # noqa: F401

            for fname, fpath in _discover_truetype_fonts():
                self.font_names.append(fname)
                for li, ch in enumerate(LETTERS):
                    bw = _render_truetype_glyph(fpath, ch)
                    if bw is None:
                        continue
                    norm = normalize_glyph(bw, self.template_size, self.inner_size)
                    if norm is None:
                        continue
                    canvas, blurred, asp, holes = norm
                    vecs.append(_to_unit_zero_mean(blurred))
                    feats.append(compute_secondary_features(canvas, asp, holes))
                    lidxs.append(li)
                    self._template_imgs[ch].append(blurred)
        except Exception:
            pass

        # 2) Pure OpenCV Hershey fonts (guarantees >= 4 distinct fonts even without PIL)
        hershey_specs = [
            ("Hershey-Simplex", cv2.FONT_HERSHEY_SIMPLEX, 3),
            ("Hershey-Duplex", cv2.FONT_HERSHEY_DUPLEX, 3),
        ]
        if len(self.font_names) < 2:
            hershey_specs.extend(
                [
                    ("Hershey-Complex", cv2.FONT_HERSHEY_COMPLEX, 3),
                    ("Hershey-Triplex", cv2.FONT_HERSHEY_TRIPLEX, 3),
                ]
            )

        for fname, cv_font, thick in hershey_specs:
            self.font_names.append(fname)
            for li, ch in enumerate(LETTERS):
                bw = _render_hershey_glyph(cv_font, ch, thickness=thick)
                norm = normalize_glyph(bw, self.template_size, self.inner_size)
                if norm is None:
                    continue
                canvas, blurred, asp, holes = norm
                vecs.append(_to_unit_zero_mean(blurred))
                feats.append(compute_secondary_features(canvas, asp, holes))
                lidxs.append(li)
                self._template_imgs[ch].append(blurred)

        self._template_vecs = np.stack(vecs, axis=0).astype(np.float32)
        self._template_feats = np.stack(feats, axis=0).astype(np.float32)
        self._template_lidx = np.array(lidxs, dtype=np.int32)
        self._letter_cols = [np.where(self._template_lidx == li)[0] for li in range(26)]

    def _score_batch(
        self,
        obs_vecs: np.ndarray,
        obs_feats: np.ndarray,
        use_secondary: Optional[bool] = None,
    ) -> np.ndarray:
        """Compute (N, 26) per-letter confidence matrix via NCC + optional secondary features."""
        sec = self.use_secondary_features if use_secondary is None else use_secondary
        # Exact Normalized Cross-Correlation (equivalent to cv2.TM_CCOEFF_NORMED)
        ncc = obs_vecs @ self._template_vecs.T  # (N, M)

        if sec:
            tf = self._template_feats[None, :, :]
            hole_diff = np.abs(obs_feats[:, 1:2] - tf[:, :, 1])
            hole_term = np.where(hole_diff < 0.5, 0.04, -0.07 * np.minimum(2.0, hole_diff))
            asp_term = -0.10 * np.minimum(0.8, np.abs(obs_feats[:, 0:1] - tf[:, :, 0]))
            sym_term = -0.10 * np.abs(obs_feats[:, 2:3] - tf[:, :, 2])
            stem_term = -0.10 * np.abs(obs_feats[:, 3:4] - tf[:, :, 3])
            corn_term = -0.10 * np.abs(obs_feats[:, 4:5] - tf[:, :, 4])
            br_term = -0.08 * np.abs(obs_feats[:, 5:6] - tf[:, :, 5])
            combined = ncc + hole_term + asp_term + sym_term + stem_term + corn_term + br_term
        else:
            combined = ncc

        letter_scores = np.empty((obs_vecs.shape[0], 26), dtype=np.float32)
        for li, cols in enumerate(self._letter_cols):
            letter_scores[:, li] = combined[:, cols].max(axis=1)
        return letter_scores

    def read_cell(
        self,
        cell_gray: np.ndarray,
        row: int = 0,
        col: int = 0,
        use_secondary: Optional[bool] = None,
    ) -> CellPrediction:
        """Recognize a single grayscale cell image (returns best letter, confidence, Top-3)."""
        h, w = cell_gray.shape[:2]
        pad = max(1, int(round(min(h, w) * 0.06)))
        roi = cell_gray[pad : h - pad, pad : w - pad]
        p5, p95 = np.percentile(roi, [5, 95])
        if (p95 - p5) < 18.0:
            return CellPrediction(row, col, "?", 0.0, (("?", 0.0),), 0, 0.0, False)

        blur = cv2.GaussianBlur(roi, (3, 3), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask = segment_letter_component(binary)
        if mask is None:
            return CellPrediction(row, col, "?", 0.0, (("?", 0.0),), 0, 0.0, False)

        norm = normalize_glyph(mask, self.template_size, self.inner_size)
        if norm is None:
            return CellPrediction(row, col, "?", 0.0, (("?", 0.0),), 0, 0.0, False)

        canvas, blurred, asp, holes = norm
        vec = _to_unit_zero_mean(blurred)[None, :]
        feat = compute_secondary_features(canvas, asp, holes)[None, :]
        scores = self._score_batch(vec, feat, use_secondary=use_secondary)[0]

        top3_idx = np.argsort(-scores)[:3]
        top3 = tuple(
            (LETTERS[int(i)], float(np.clip(scores[int(i)], 0.0, 1.0))) for i in top3_idx
        )
        return CellPrediction(
            row=row,
            col=col,
            letter=top3[0][0],
            confidence=top3[0][1],
            top3=top3,
            holes=holes,
            aspect_ratio=float(asp),
            valid=True,
        )

    def _extract_base_cells(
        self,
        warped_gray: np.ndarray,
        cell_size: int,
    ) -> Tuple[int, int, List[Tuple[int, int, np.ndarray, np.ndarray, float, int]]]:
        """Binarize & segment every cell ONCE (reused across all 4 rotations)."""
        bw_grid = binarize_warped_grid(warped_gray, cell_size)
        R = bw_grid.shape[0] // cell_size
        C = bw_grid.shape[1] // cell_size
        pad = max(1, int(round(cell_size * 0.05)))

        base_cells: List[Tuple[int, int, np.ndarray, np.ndarray, float, int]] = []
        for r in range(R):
            y0 = r * cell_size + pad
            y1 = (r + 1) * cell_size - pad
            for c in range(C):
                x0 = c * cell_size + pad
                x1 = (c + 1) * cell_size - pad
                mask = segment_letter_component(bw_grid[y0:y1, x0:x1])
                if mask is None:
                    continue
                norm = normalize_glyph(mask, self.template_size, self.inner_size)
                if norm is None:
                    continue
                canvas, blurred, asp, holes = norm
                base_cells.append((r, c, canvas, blurred, asp, holes))

        return R, C, base_cells

    def _read_orientation_from_base(
        self,
        R0: int,
        C0: int,
        base_cells: List[Tuple[int, int, np.ndarray, np.ndarray, float, int]],
        rotation_k: int,
        use_secondary: Optional[bool] = None,
    ) -> GridReadResult:
        """Evaluate one 90-deg CW rotation (rotation_k in {0, 1, 2, 3}) from base cells."""
        k = rotation_k % 4
        R = R0 if k % 2 == 0 else C0
        C = C0 if k % 2 == 0 else R0

        letters = [["?" for _ in range(C)] for _ in range(R)]
        confidences = np.zeros((R, C), dtype=np.float32)
        top3_grid: List[List[Tuple[Tuple[str, float], ...]]] = [
            [(("?", 0.0),) for _ in range(C)] for _ in range(R)
        ]
        cells_grid: List[List[CellPrediction]] = [
            [CellPrediction(r, c, "?", 0.0, (("?", 0.0),), 0, 0.0, False) for c in range(C)]
            for r in range(R)
        ]

        if not base_cells:
            return GridReadResult(R, C, k, letters, confidences, top3_grid, cells_grid, 0.0)

        obs_vecs: List[np.ndarray] = []
        obs_feats: List[np.ndarray] = []
        obs_meta: List[Tuple[int, int, float, int]] = []

        for r0, c0, canv, bl, asp, holes in base_cells:
            if k == 0:
                rr, cc, rc, rbl, rasp = r0, c0, canv, bl, asp
            elif k == 1:
                rr, cc = c0, R0 - 1 - r0
                rc, rbl = np.rot90(canv, -1), np.rot90(bl, -1)
                rasp = 1.0 / max(1e-3, asp)
            elif k == 2:
                rr, cc = R0 - 1 - r0, C0 - 1 - c0
                rc, rbl = np.rot90(canv, -2), np.rot90(bl, -2)
                rasp = asp
            else:
                rr, cc = C0 - 1 - c0, r0
                rc, rbl = np.rot90(canv, -3), np.rot90(bl, -3)
                rasp = 1.0 / max(1e-3, asp)

            obs_vecs.append(_to_unit_zero_mean(rbl))
            obs_feats.append(compute_secondary_features(rc, rasp, holes))
            obs_meta.append((rr, cc, rasp, holes))

        X = np.stack(obs_vecs, axis=0)
        F = np.stack(obs_feats, axis=0)
        scores = self._score_batch(X, F, use_secondary=use_secondary)
        top3_idx = np.argsort(-scores, axis=1)[:, :3]

        conf_sum = 0.0
        for i, (rr, cc, rasp, holes) in enumerate(obs_meta):
            t3 = tuple(
                (LETTERS[int(j)], float(np.clip(scores[i, int(j)], 0.0, 1.0)))
                for j in top3_idx[i]
            )
            ch, conf = t3[0]
            letters[rr][cc] = ch
            confidences[rr, cc] = conf
            top3_grid[rr][cc] = t3
            cells_grid[rr][cc] = CellPrediction(
                row=rr,
                col=cc,
                letter=ch,
                confidence=conf,
                top3=t3,
                holes=holes,
                aspect_ratio=float(rasp),
                valid=True,
            )
            conf_sum += conf

        mean_conf = conf_sum / float(max(1, R * C))
        return GridReadResult(
            rows=R,
            cols=C,
            rotation_k=k,
            letters=letters,
            confidences=confidences,
            top3=top3_grid,
            cells=cells_grid,
            mean_confidence=float(mean_conf),
        )

    def read_grid(
        self,
        warped_gray: np.ndarray,
        cell_size: int,
        rotation_k: int = 0,
        use_secondary: Optional[bool] = None,
    ) -> GridReadResult:
        """Read all cells of a warped square-cell grid at a single orientation."""
        R0, C0, base_cells = self._extract_base_cells(warped_gray, cell_size)
        return self._read_orientation_from_base(
            R0, C0, base_cells, rotation_k=rotation_k, use_secondary=use_secondary
        )

    def read_all_orientations(
        self,
        warped_gray: np.ndarray,
        cell_size: int,
        use_secondary: Optional[bool] = None,
    ) -> List[GridReadResult]:
        """Segment cells ONCE and return GridReadResult for all 4 rotations (0, 90, 180, 270 CW)."""
        R0, C0, base_cells = self._extract_base_cells(warped_gray, cell_size)
        return [
            self._read_orientation_from_base(
                R0, C0, base_cells, rotation_k=k, use_secondary=use_secondary
            )
            for k in range(4)
        ]
