"""AR Overlay Layer, Inverse Homography Projection & Hand/Pen Occlusion Masking (Task T5).

Implements strictly Classical Computer Vision (OpenCV + NumPy only):
- Cached Overlay Layer (Canvas) in warped grid coordinates (rows * cell_size, cols * cell_size)
  with thick, semi-transparent, distinct-colored strokes and rounded endcaps passing through
  cell centers from first letter to last letter. Rebuilt ONLY when search results or grid
  dimensions change (dirty-checked via deterministic cache key).
- Inverse Homography Projection via cv2.warpPerspective(H_inv) restricted to the tight
  grid ROI on the live camera frame (so strokes match perspective, tilt, and rotation at
  real-time speed).
- Classical CV Occlusion Handling (Hand / Fingers / Pen): combines white-balance-normalized
  Lab chromaticity shift, paper-normalized YCrCb skin-tone detection, and local structural
  NCC + luminance drop so colored word strokes stop cleanly at an occluding hand or pen
  instead of drawing on top of it, while ignoring shadows and dim evening lighting.
- Corner Reprojection Error utility for quantitative projection accuracy evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .grid_detector import GridDetectionResult
from .preprocessing import PreprocessedFrame
from .word_search import WORD_COLORS_BGR, PuzzleSolveResult


@dataclass
class ProjectionStats:
    """Telemetry for a single AR projection step."""

    canvas_rebuilt: bool = False
    canvas_rebuild_count: int = 0
    occluded_fraction: float = 0.0
    occlusion_applied: bool = False
    reprojection_error_px: float = 0.0


def compute_corner_reprojection_error(
    H_inv: np.ndarray,
    rows: int,
    cols: int,
    cell_size: int,
    target_inner_corners_full: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Compute mean & per-corner Euclidean reprojection error (px) at the 4 grid corners.

    Projects the 4 canonical warped grid corners through H_inv into full-resolution frame
    coordinates and compares them against target_inner_corners_full (shape (4, 2)).
    """
    w = float(cols * cell_size)
    h = float(rows * cell_size)
    src = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float32).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(src, H_inv.astype(np.float64)).reshape(4, 2)
    target = np.asarray(target_inner_corners_full, dtype=np.float32).reshape(4, 2)
    per_corner = np.linalg.norm(projected - target, axis=1).astype(np.float32)
    return float(per_corner.mean()), per_corner


def compute_roundtrip_reprojection_error(
    H: np.ndarray,
    H_inv: np.ndarray,
    corners_full: np.ndarray,
) -> float:
    """Measure forward-then-inverse homography round-trip error (px) at the 4 grid corners."""
    pts = np.asarray(corners_full, dtype=np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(pts, H.astype(np.float64))
    back = cv2.perspectiveTransform(warped, H_inv.astype(np.float64)).reshape(4, 2)
    return float(np.linalg.norm(back - corners_full.reshape(4, 2), axis=1).mean())


class _OcclusionReference:
    """Precomputed canonical reference board statistics at compact resolution for fast masking."""

    def __init__(self, ref_warped_bgr: np.ndarray, mask_size: int = 128) -> None:
        self.mask_size = mask_size
        self.ref_id = id(ref_warped_bgr)
        ref_s = cv2.resize(ref_warped_bgr, (mask_size, mask_size), interpolation=cv2.INTER_AREA)
        ref_b = cv2.GaussianBlur(ref_s, (5, 5), 0)
        self.ref_p75 = np.percentile(
            ref_b[::4, ::4].reshape(-1, 3).astype(np.float32), 75, axis=0
        )
        ref_lab = cv2.cvtColor(ref_b, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.ref_L = ref_lab[:, :, 0]
        self.ref_a = ref_lab[:, :, 1]
        self.ref_b = ref_lab[:, :, 2]

        self.k = 11
        self.mu_r = cv2.boxFilter(self.ref_L, cv2.CV_32F, (self.k, self.k))
        mu_rr = cv2.boxFilter(self.ref_L * self.ref_L, cv2.CV_32F, (self.k, self.k))
        self.var_r = np.maximum(0.0, mu_rr - self.mu_r * self.mu_r)

        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def detect_mask(
        self,
        source_bgr: np.ndarray,
        H_source_to_warp: np.ndarray,
        warp_w: int,
        warp_h: int,
    ) -> np.ndarray:
        """Return uint8 (mask_size, mask_size) occlusion mask (255 = occluded hand/pen, 0 = visible)."""
        ms = self.mask_size
        S = np.array(
            [
                [ms / float(warp_w), 0.0, 0.0],
                [0.0, ms / float(warp_h), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        H_to_ms = S @ H_source_to_warp.astype(np.float64)
        cur_s = cv2.warpPerspective(
            source_bgr,
            H_to_ms,
            (ms, ms),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        cur_b = cv2.GaussianBlur(cur_s, (5, 5), 0)
        cur_f = cur_b.astype(np.float32)

        # Global paper white-balance alignment (makes cues invariant to dim/warm lighting shifts)
        cur_p75 = np.percentile(cur_f[::4, ::4].reshape(-1, 3), 75, axis=0)
        gain = np.clip(self.ref_p75 / np.maximum(cur_p75, 10.0), 0.35, 3.0)
        cur_wb = np.clip(cur_f * gain[None, None, :], 0, 255).astype(np.uint8)

        # Cue 1: Illumination-invariant Lab chromaticity distance (catches hands, colored pens)
        cur_lab = cv2.cvtColor(cur_wb, cv2.COLOR_BGR2LAB).astype(np.float32)
        cur_L = cur_lab[:, :, 0]
        d_ab_sq = (cur_lab[:, :, 1] - self.ref_a) ** 2 + (cur_lab[:, :, 2] - self.ref_b) ** 2
        chroma_occ = d_ab_sq > (13.5 * 13.5)

        # Cue 2: Paper-normalized YCrCb skin-tone detector (catches hands even with pale/warm skin)
        wb_neutral = np.clip(
            cur_f * (200.0 / np.maximum(cur_p75, 10.0))[None, None, :], 0, 255
        ).astype(np.uint8)
        ycrcb = cv2.cvtColor(wb_neutral, cv2.COLOR_BGR2YCrCb)
        Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        skin_occ = (
            (Y > 45)
            & (Cr >= 137)
            & (Cr <= 178)
            & (Cb >= 75)
            & (Cb <= 123)
            & ((Cr.astype(np.int16) - Cb.astype(np.int16)) >= 20)
        )

        # Cue 3: Structure-destroying luminance drop (neutral black/gray pen; ignores smooth shadows!)
        k = self.k
        mu_c = cv2.boxFilter(cur_L, cv2.CV_32F, (k, k))
        var_c = np.maximum(0.0, cv2.boxFilter(cur_L * cur_L, cv2.CV_32F, (k, k)) - mu_c * mu_c)
        cov = cv2.boxFilter(self.ref_L * cur_L, cv2.CV_32F, (k, k)) - self.mu_r * mu_c
        ncc = cov / (np.sqrt(self.var_r * var_c) + 18.0)

        dark_pen_occ = ((self.ref_L - cur_L) > 34.0) & (ncc < 0.45) & (cur_L < 135.0)
        bright_occ = ((cur_L - self.ref_L) > 48.0) & (ncc < 0.35)

        raw = (chroma_occ | skin_occ | dark_pen_occ | bright_occ).astype(np.uint8) * 255
        cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, self.k_open)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self.k_close)

        # Keep only coherent occluder regions (>= 0.7% of grid area) so 1-2px letter jitter never triggers
        min_area = int(ms * ms * 0.007)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        if n_lbl <= 1:
            return np.zeros_like(cleaned)
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = areas >= min_area
        keep[0] = False
        if not np.any(keep):
            return np.zeros_like(cleaned)
        mask = (keep[labels]).astype(np.uint8) * 255
        # Slight dilation so strokes stop cleanly at the finger/pen boundary
        mask = cv2.dilate(mask, self.k_dilate, iterations=1)
        return mask


class AROverlayProjector:
    """Cached Warped-Space AR Overlay Layer + Inverse Homography Projection + Occlusion Masking."""

    def __init__(
        self,
        alpha: float = 0.42,
        enable_occlusion_mask: bool = True,
        mask_size: int = 128,
    ) -> None:
        self.alpha = float(np.clip(alpha, 0.10, 0.85))
        self.enable_occlusion_mask = enable_occlusion_mask
        self.mask_size = mask_size

        # Cached overlay layer in warped grid coordinates
        self._cache_key: Optional[Tuple] = None
        self._canvas_bgra: Optional[np.ndarray] = None  # (warp_h, warp_w, 4) uint8
        self.canvas_rebuild_count: int = 0

        # Cached occlusion reference board
        self._occ_ref: Optional[_OcclusionReference] = None
        self._last_occ_mask_small: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clear cached canvas & occlusion reference (e.g., on tracker reset / sheet swap)."""
        self._cache_key = None
        self._canvas_bgra = None
        self._occ_ref = None
        self._last_occ_mask_small = None

    @property
    def cached_canvas(self) -> Optional[np.ndarray]:
        """Return the cached BGRA overlay canvas in warped grid coordinates."""
        return self._canvas_bgra

    @property
    def last_occlusion_mask(self) -> Optional[np.ndarray]:
        """Return the most recent (mask_size, mask_size) occlusion mask (255 = occluded)."""
        return self._last_occ_mask_small

    @staticmethod
    def _make_cache_key(
        grid_result: GridDetectionResult,
        solve_result: PuzzleSolveResult,
    ) -> Tuple:
        """Deterministic key identifying grid dims & solved word occurrences."""
        occ_sig: List[Tuple] = []
        for idx, m in enumerate(solve_result.matches):
            if not m.found or not m.orig_cells:
                continue
            occs = tuple(
                (o.orig_cells[0], o.orig_cells[-1], o.match_type)
                for o in m.occurrences
                if o.orig_cells
            )
            occ_sig.append((idx, m.word, occs))
        return (
            grid_result.rows,
            grid_result.cols,
            grid_result.cell_size,
            solve_result.rotation_k,
            tuple(occ_sig),
        )

    def _build_overlay_canvas(
        self,
        rows: int,
        cols: int,
        cell_size: int,
        solve_result: PuzzleSolveResult,
    ) -> np.ndarray:
        """Render the semi-transparent rounded-cap word highlighters ONCE in warped grid space."""
        h, w = rows * cell_size, cols * cell_size
        color_layer = np.zeros((h, w, 3), dtype=np.float32)
        alpha_layer = np.zeros((h, w), dtype=np.float32)

        thickness = max(8, int(round(cell_size * 0.62)))
        radius = max(4, thickness // 2)
        base_a = self.alpha

        for idx, match in enumerate(solve_result.matches):
            if not match.found or not match.orig_cells:
                continue
            col_bgr = np.array(WORD_COLORS_BGR[idx % len(WORD_COLORS_BGR)], dtype=np.float32)

            for occ in match.occurrences:
                if not occ.orig_cells:
                    continue
                r0, c0 = occ.orig_cells[0]
                r1, c1 = occ.orig_cells[-1]
                p0 = (
                    int(round((c0 + 0.5) * cell_size)),
                    int(round((r0 + 0.5) * cell_size)),
                )
                p1 = (
                    int(round((c1 + 0.5) * cell_size)),
                    int(round((r1 + 0.5) * cell_size)),
                )

                # Rounded-cap thick stroke passing through cell centers from first to last letter
                stroke = np.zeros((h, w), dtype=np.uint8)
                cv2.line(stroke, p0, p1, 255, thickness, lineType=cv2.LINE_AA)
                cv2.circle(stroke, p0, radius, 255, -1, lineType=cv2.LINE_AA)
                cv2.circle(stroke, p1, radius, 255, -1, lineType=cv2.LINE_AA)

                a_src = (stroke.astype(np.float32) * (base_a / 255.0))
                # Porter-Duff "over" compositing so intersecting words blend cleanly
                out_a = a_src + alpha_layer * (1.0 - a_src)
                safe_a = np.maximum(out_a, 1e-6)
                color_layer = (
                    col_bgr[None, None, :] * a_src[:, :, None]
                    + color_layer * (alpha_layer * (1.0 - a_src))[:, :, None]
                ) / safe_a[:, :, None]
                alpha_layer = out_a

                if occ.match_type == "tolerant":
                    # Crisp bright yellow center line marks "found with doubt"
                    t_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.line(
                        t_mask, p0, p1, 255, max(2, cell_size // 20), lineType=cv2.LINE_AA
                    )
                    m = t_mask > 0
                    color_layer[m] = (0.0, 225.0, 255.0)
                    alpha_layer[m] = np.maximum(alpha_layer[m], 0.85)

        canvas_bgra = np.zeros((h, w, 4), dtype=np.uint8)
        canvas_bgra[:, :, :3] = np.clip(color_layer, 0, 255).astype(np.uint8)
        canvas_bgra[:, :, 3] = np.clip(alpha_layer * 255.0, 0, 255).astype(np.uint8)
        return canvas_bgra

    def ensure_canvas(
        self,
        grid_result: GridDetectionResult,
        solve_result: PuzzleSolveResult,
    ) -> bool:
        """Build or reuse cached warped-space overlay canvas. Returns True iff rebuilt."""
        key = self._make_cache_key(grid_result, solve_result)
        if key == self._cache_key and self._canvas_bgra is not None:
            return False
        self._canvas_bgra = self._build_overlay_canvas(
            grid_result.rows, grid_result.cols, grid_result.cell_size, solve_result
        )
        self._cache_key = key
        self.canvas_rebuild_count += 1
        return True

    def ensure_occlusion_reference(self, ref_warped_bgr: np.ndarray) -> None:
        """Cache reference board stats once when a puzzle locks in (for occlusion masking)."""
        if ref_warped_bgr is None or ref_warped_bgr.size == 0:
            return
        if self._occ_ref is not None and self._occ_ref.ref_id == id(ref_warped_bgr):
            return
        self._occ_ref = _OcclusionReference(ref_warped_bgr, mask_size=self.mask_size)

    def project(
        self,
        frame_bgr: np.ndarray,
        grid_result: Optional[GridDetectionResult],
        solve_result: Optional[PuzzleSolveResult],
        prep: Optional[PreprocessedFrame] = None,
    ) -> Tuple[np.ndarray, ProjectionStats]:
        """Project cached AR overlay onto live frame via H_inv, masking occluded hand/pen regions."""
        stats = ProjectionStats(canvas_rebuild_count=self.canvas_rebuild_count)
        if grid_result is None or solve_result is None or solve_result.found_count == 0:
            self._last_occ_mask_small = None
            return frame_bgr, stats

        rebuilt = self.ensure_canvas(grid_result, solve_result)
        stats.canvas_rebuilt = rebuilt
        stats.canvas_rebuild_count = self.canvas_rebuild_count
        assert self._canvas_bgra is not None

        # Update cached occlusion reference whenever grid_result holds a new clean warped board
        if self.enable_occlusion_mask and grid_result.warped_bgr.size > 0:
            self.ensure_occlusion_reference(grid_result.warped_bgr)

        fh, fw = frame_bgr.shape[:2]
        warp_h, warp_w = self._canvas_bgra.shape[:2]

        # Compute tight bounding ROI of the grid in frame coordinates (avoids full-frame warp!)
        dst_warp = np.array(
            [[0.0, 0.0], [warp_w, 0.0], [warp_w, warp_h], [0.0, warp_h]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        inner_corners = cv2.perspectiveTransform(
            dst_warp, grid_result.H_inv.astype(np.float64)
        ).reshape(4, 2)

        x0 = max(0, int(np.floor(inner_corners[:, 0].min())) - 12)
        y0 = max(0, int(np.floor(inner_corners[:, 1].min())) - 12)
        x1 = min(fw, int(np.ceil(inner_corners[:, 0].max())) + 12)
        y1 = min(fh, int(np.ceil(inner_corners[:, 1].max())) + 12)
        if x1 <= x0 or y1 <= y0:
            return frame_bgr, stats

        roi_w, roi_h = x1 - x0, y1 - y0
        T = np.array(
            [[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        H_roi = T @ grid_result.H_inv.astype(np.float64)

        # Warp cached BGRA canvas from canonical grid space into camera ROI via H_inv!
        warped_bgra = cv2.warpPerspective(
            self._canvas_bgra,
            H_roi,
            (roi_w, roi_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

        alpha_u8 = warped_bgra[:, :, 3]
        occ_mask_small: Optional[np.ndarray] = None
        if self.enable_occlusion_mask and self._occ_ref is not None:
            if prep is not None:
                # Ultra-fast: warp from 640x360 small_bgr directly into 128x128 mask space
                S_small = np.array(
                    [[prep.scale_x, 0.0, 0.0], [0.0, prep.scale_y, 0.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                H_src = grid_result.H.astype(np.float64) @ S_small
                occ_mask_small = self._occ_ref.detect_mask(
                    prep.small_bgr, H_src, warp_w, warp_h
                )
            else:
                occ_mask_small = self._occ_ref.detect_mask(
                    frame_bgr, grid_result.H, warp_w, warp_h
                )

            self._last_occ_mask_small = occ_mask_small
            occ_frac = float((occ_mask_small > 0).mean())
            stats.occluded_fraction = occ_frac
            if occ_frac > 0.0:
                ms = occ_mask_small.shape[0]
                S_inv = np.array(
                    [
                        [warp_w / float(ms), 0.0, 0.0],
                        [0.0, warp_h / float(ms), 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                occ_roi = cv2.warpPerspective(
                    occ_mask_small,
                    H_roi @ S_inv,
                    (roi_w, roi_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                # Suppress overlay alpha smoothly wherever hand/pen occludes the paper!
                alpha_u8 = (
                    (alpha_u8.astype(np.uint16) * (255 - occ_roi).astype(np.uint16)) // 255
                ).astype(np.uint8)
                stats.occlusion_applied = True
        else:
            self._last_occ_mask_small = None

        # Fast OpenCV C++ soft alpha compositing directly onto the live frame ROI
        vis = frame_bgr.copy()
        w_fg = alpha_u8.astype(np.float32) * (1.0 / 255.0)
        w_bg = 1.0 - w_fg
        roi_bg = vis[y0:y1, x0:x1]
        vis[y0:y1, x0:x1] = cv2.blendLinear(warped_bgra[:, :, :3], roi_bg, w_fg, w_bg)

        stats.reprojection_error_px = compute_roundtrip_reprojection_error(
            grid_result.H, grid_result.H_inv, grid_result.corners
        )
        return vis, stats
