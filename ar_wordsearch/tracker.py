"""5-State Machine, Lucas-Kanade Optical Flow Tracking & Robustness (Task T4).

Implements strictly Classical Computer Vision (OpenCV + NumPy only):
- 5-State Machine: SEARCH -> LOCK -> READ -> TRACK <-> LOST -> SEARCH.
- Reduces full-frame T2 grid detection to <= 20% of frames (typically < 5%) by
  tracking canonical grid features via Pyramidal Lucas-Kanade Optical Flow
  (cv2.calcOpticalFlowPyrLK) with Forward-Backward error filtering and RANSAC
  Homography directly from canonical warped coordinates (eliminating drift).
- Motion Blur Gate (Laplacian variance + Sobel directional gradient symmetry +
  corner velocity check) prevents reading letters from motion-blurred frames.
- Temporal Letter Voting (TemporalLetterVoter) aggregates Top-3 candidate scores
  across multiple sharp frames during READ to eliminate single-frame flicker.
- Adaptive Anti-Jitter Corner Smoothing (motion-adaptive EMA) eliminates visual
  jitter when stationary while staying lag-free during fast movement.
- Handles >= 25% partial occlusion via RANSAC outlier rejection & feature
  replenishment, and fast re-acquisition in LOST via ORB + BFMatcher + RANSAC
  (re-locking the same puzzle without needing to re-read letters).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .grid_detector import (
    GridDetectionResult,
    _quad_geometry_valid,
    detect_grid,
)
from .grid_map import build_grid_map
from .letter_reader import (
    LETTERS,
    CellPrediction,
    GridReadResult,
    LetterReader,
)
from .preprocessing import (
    PreprocessedFrame,
    apply_background_normalization,
    estimate_blur_laplacian,
)
from .word_search import (
    PuzzleSolveResult,
    search_words,
    solve_best_orientation,
)


class TrackingState(str, Enum):
    """Five operational states required by Task T4."""

    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


@dataclass
class TrackerConfig:
    """Tunable parameters for Task T4 tracking, voting, smoothing, and robustness."""

    # LOCK stabilization & Motion Blur Gate
    lock_confirm_frames: int = 2
    lock_max_shift_px: float = 16.0
    min_frame_blur: float = 15.0           # sanity check only; real gating uses illumination-invariant warped sharpness
    min_warped_blur: float = 72.0          # bg-normalized+3x3 LapVar: 09_motion_blur=68.3 vs sharp/dark>=89.7
    min_grad_axis_ratio: float = 0.40      # Sobel min(Ex,Ey)/max(Ex,Ey): catches 1D motion blur (0.21-0.34 vs >=0.45)
    max_read_shift_px: float = 14.0

    # READ temporal voting
    read_vote_frames: int = 3
    max_read_attempts: int = 12            # max frames spent waiting for sharp votes
    allow_tolerant: bool = True

    # TRACK Lucas-Kanade Optical Flow + RANSAC
    max_track_features: int = 140
    feature_quality: float = 0.01
    feature_min_dist: int = 7
    lk_win_size: int = 21
    lk_max_level: int = 3
    fb_error_thresh: float = 2.0           # forward-backward consistency (small_gray px)
    ransac_reproj_thresh: float = 3.0      # RANSAC threshold in small_gray px
    min_track_inliers: int = 12
    min_inlier_ratio: float = 0.25         # tolerates >=25-45% occlusion cleanly
    max_median_reproj_px: float = 3.5
    replenish_threshold: int = 55          # replenish features when inliers fall below this
    replenish_min_inlier_ratio: float = 0.45

    # Adaptive Anti-Jitter Corner Smoothing
    enable_smoothing: bool = True
    smooth_alpha_min: float = 0.22         # strong smoothing when stationary
    smooth_alpha_max: float = 0.90         # responsive tracking when moving fast
    smooth_disp_low_px: float = 1.5
    smooth_disp_high_px: float = 10.0

    # Periodic appearance check (detects sheet swap without slowing down TRACK)
    verify_every_n: int = 15
    verify_min_ncc: float = 0.22
    verify_fail_limit: int = 3

    # LOST fast re-acquisition (ORB + T2 fallback)
    lost_timeout_frames: int = 15
    lost_grace_display_frames: int = 2     # avoid ghost overlay after brief flicker
    orb_nfeatures: int = 500
    orb_ratio_thresh: float = 0.78
    orb_min_inliers: int = 14
    same_board_ncc_thresh: float = 0.42


@dataclass
class TrackerStats:
    """Cumulative runtime telemetry for proving T4 requirements (e.g., full_detect_ratio <= 20%)."""

    total_frames: int = 0
    full_detect_frames: int = 0
    track_frames: int = 0
    read_frames: int = 0
    orb_reacq_frames: int = 0
    blur_skipped_frames: int = 0
    state_counts: Dict[str, int] = field(
        default_factory=lambda: {s.value: 0 for s in TrackingState}
    )

    @property
    def full_detect_ratio(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.full_detect_frames / float(self.total_frames)

    def reset(self) -> None:
        self.total_frames = 0
        self.full_detect_frames = 0
        self.track_frames = 0
        self.read_frames = 0
        self.orb_reacq_frames = 0
        self.blur_skipped_frames = 0
        self.state_counts = {s.value: 0 for s in TrackingState}


@dataclass
class TrackerStepResult:
    """Output produced by WordSearchTracker.update() on every video frame."""

    state: TrackingState
    grid_result: Optional[GridDetectionResult]
    solve_result: Optional[PuzzleSolveResult]
    tracked_points_full: Optional[np.ndarray] = None  # (N, 2) float32 active inliers
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    did_full_detect: bool = False
    did_read: bool = False
    blur_rejected: bool = False
    warped_blur: float = 0.0
    grad_axis_ratio: float = 1.0
    corner_displacement_px: float = 0.0
    reacq_method: Optional[str] = None
    read_progress: Tuple[int, int] = (0, 0)


# ----------------------------------------------------------- Temporal Voting

class TemporalLetterVoter:
    """Confidence-weighted temporal voting across multiple sharp frames (READ state)."""

    def __init__(self, rows: int, cols: int, rotation_k: int) -> None:
        self.rows = rows
        self.cols = cols
        self.rotation_k = rotation_k
        self.votes_count: int = 0
        self._weight_sum: float = 0.0
        self._score_accum = np.zeros((rows, cols, 26), dtype=np.float64)
        self._holes_sum = np.zeros((rows, cols), dtype=np.float64)
        self._aspect_sum = np.zeros((rows, cols), dtype=np.float64)
        self._valid_votes = np.zeros((rows, cols), dtype=np.int32)

    def add_read(self, read_result: GridReadResult, frame_weight: float = 1.0) -> None:
        """Add one frame's per-cell Top-3 predictions into the voting accumulator."""
        if (read_result.rows, read_result.cols) != (self.rows, self.cols):
            return
        w = max(0.1, float(frame_weight))
        self.votes_count += 1
        self._weight_sum += w

        for r in range(self.rows):
            for c in range(self.cols):
                cp = read_result.cells[r][c]
                if not cp.valid:
                    continue
                self._valid_votes[r, c] += 1
                self._holes_sum[r, c] += float(cp.holes)
                self._aspect_sum[r, c] += float(cp.aspect_ratio)
                for ch, sc in cp.top3:
                    if ch in LETTERS:
                        self._score_accum[r, c, LETTERS.index(ch)] += w * float(sc)

    def build_consensus(self) -> GridReadResult:
        """Produce stabilized GridReadResult from all accumulated frame votes."""
        denom = max(1e-6, self._weight_sum)
        letters: List[List[str]] = [["?" for _ in range(self.cols)] for _ in range(self.rows)]
        confidences = np.zeros((self.rows, self.cols), dtype=np.float32)
        top3_grid: List[List[Tuple[Tuple[str, float], ...]]] = [
            [(("?", 0.0),) for _ in range(self.cols)] for _ in range(self.rows)
        ]
        cells_grid: List[List[CellPrediction]] = []

        conf_sum = 0.0
        for r in range(self.rows):
            row_cells: List[CellPrediction] = []
            for c in range(self.cols):
                v_cnt = int(self._valid_votes[r, c])
                if v_cnt == 0:
                    row_cells.append(
                        CellPrediction(r, c, "?", 0.0, (("?", 0.0),), 0, 0.0, False)
                    )
                    continue
                avg_scores = self._score_accum[r, c] / denom
                top3_idx = np.argsort(-avg_scores)[:3]
                t3 = tuple(
                    (LETTERS[int(i)], float(np.clip(avg_scores[int(i)], 0.0, 1.0)))
                    for i in top3_idx
                )
                ch, conf = t3[0]
                letters[r][c] = ch
                confidences[r, c] = conf
                top3_grid[r][c] = t3
                holes = int(round(self._holes_sum[r, c] / float(v_cnt)))
                asp = float(self._aspect_sum[r, c] / float(v_cnt))
                row_cells.append(
                    CellPrediction(r, c, ch, conf, t3, holes, asp, True)
                )
                conf_sum += conf
            cells_grid.append(row_cells)

        mean_conf = conf_sum / float(max(1, self.rows * self.cols))
        return GridReadResult(
            rows=self.rows,
            cols=self.cols,
            rotation_k=self.rotation_k,
            letters=letters,
            confidences=confidences,
            top3=top3_grid,
            cells=cells_grid,
            mean_confidence=float(mean_conf),
        )


# ----------------------------------------------------------- Utility Helpers

def assess_grid_sharpness(warped_gray: np.ndarray) -> Tuple[float, float]:
    """Compute illumination-invariant (laplacian_var, sobel_axis_ratio) on the warped grid.

    Normalizes local background brightness first so dim/evening lighting does NOT
    falsely drop Laplacian variance (which otherwise scales with brightness^2),
    then applies a mild 3x3 Gaussian blur to suppress amplified dark-room sensor noise.
    - laplacian_var catches defocus blur and general motion blur.
    - sobel_axis_ratio = min(E_gx, E_gy) / max(E_gx, E_gy) catches 1D directional blur.
    """
    h, w = warped_gray.shape[:2]
    my, mx = max(2, h // 25), max(2, w // 25)
    inner = warped_gray[my : h - my, mx : w - mx]
    if inner.size < 64:
        inner = warped_gray

    norm = apply_background_normalization(inner, kernel_size=41)
    smooth = cv2.GaussianBlur(norm, (3, 3), 0)

    lap = estimate_blur_laplacian(smooth)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    ex = float(np.mean(gx * gx))
    ey = float(np.mean(gy * gy))
    ratio = min(ex, ey) / max(1e-6, max(ex, ey))
    return lap, ratio


def _compute_thumb_ncc(gray_a: np.ndarray, gray_b: np.ndarray, size: int = 96) -> float:
    """Zero-mean normalized cross-correlation between two grayscale grid crops (fast appearance check)."""
    ta = cv2.resize(gray_a, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    tb = cv2.resize(gray_b, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    va = ta.reshape(-1) - float(ta.mean())
    vb = tb.reshape(-1) - float(tb.mean())
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-6:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _warp_dst_corners(rows: int, cols: int, cell_size: int) -> np.ndarray:
    w = float(cols * cell_size)
    h = float(rows * cell_size)
    return np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float32)


def _quad_area(pts: np.ndarray) -> float:
    return float(cv2.contourArea(pts.astype(np.float32).reshape(-1, 1, 2)))


def _adaptive_smooth_corners(
    prev_corners: np.ndarray,
    raw_corners: np.ndarray,
    cfg: TrackerConfig,
) -> Tuple[np.ndarray, float]:
    """Motion-adaptive EMA: strongly damps sub-pixel jitter when still, zero lag when moving."""
    disp = float(np.linalg.norm(raw_corners - prev_corners, axis=1).max())
    if not cfg.enable_smoothing:
        return raw_corners.copy(), disp

    if disp <= cfg.smooth_disp_low_px:
        alpha = cfg.smooth_alpha_min
    elif disp >= cfg.smooth_disp_high_px:
        alpha = cfg.smooth_alpha_max
    else:
        t = (disp - cfg.smooth_disp_low_px) / max(
            1e-6, cfg.smooth_disp_high_px - cfg.smooth_disp_low_px
        )
        alpha = cfg.smooth_alpha_min + t * (cfg.smooth_alpha_max - cfg.smooth_alpha_min)

    smoothed = (alpha * raw_corners + (1.0 - alpha) * prev_corners).astype(np.float32)
    return smoothed, disp


# --------------------------------------------------------- WordSearchTracker

class WordSearchTracker:
    """5-State Real-Time Tracker for AR Word Search Solver (Task T4)."""

    def __init__(
        self,
        words: List[str],
        reader: Optional[LetterReader] = None,
        config: Optional[TrackerConfig] = None,
    ) -> None:
        self.words = [w.strip().upper() for w in words if w.strip()]
        self.reader = reader if reader is not None else LetterReader(use_secondary_features=True)
        self.cfg = config if config is not None else TrackerConfig()
        self.stats = TrackerStats()

        self.state: TrackingState = TrackingState.SEARCH
        self._orb = cv2.ORB_create(nfeatures=self.cfg.orb_nfeatures)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self._reset_internal()

    def _reset_internal(self) -> None:
        self.state = TrackingState.SEARCH

        # LOCK state
        self._lock_count: int = 0
        self._lock_dims: Optional[Tuple[int, int]] = None
        self._lock_corners: Optional[np.ndarray] = None
        self._lock_last_grid: Optional[GridDetectionResult] = None

        # READ state
        self._voter: Optional[TemporalLetterVoter] = None
        self._read_attempts: int = 0
        self._read_orientation_scores: Dict[int, Tuple[int, int, float]] = {}

        # Active geometry & locked puzzle solution
        self._rows: int = 0
        self._cols: int = 0
        self._cell_size: int = 64
        self._outer_in_warp: Optional[np.ndarray] = None
        self._smooth_inner_full: Optional[np.ndarray] = None
        self._ref_area_full: float = 0.0
        self._active_grid: Optional[GridDetectionResult] = None
        self._locked_solve: Optional[PuzzleSolveResult] = None

        # Reference appearance + ORB keyframe for fast re-acquisition & drift detection
        self._ref_thumb: Optional[np.ndarray] = None
        self._ref_orb_kp_warp: Optional[np.ndarray] = None
        self._ref_orb_des: Optional[np.ndarray] = None

        # Optical Flow tracking state (small_gray coordinates)
        self._prev_small_gray: Optional[np.ndarray] = None
        self._track_pts_small: Optional[np.ndarray] = None  # (N, 1, 2) float32
        self._ref_pts_warp: Optional[np.ndarray] = None     # (N, 2) float32
        self._track_frame_counter: int = 0
        self._verify_fail_streak: int = 0

        # LOST state
        self._lost_frames: int = 0

    def reset(self, reset_stats: bool = False) -> None:
        """Reset tracker back to SEARCH (e.g., when switching to a different puzzle sheet)."""
        self._reset_internal()
        if reset_stats:
            self.stats.reset()

    def set_words(self, words: List[str]) -> None:
        """Update target words and immediately re-run search if a puzzle is already read."""
        self.words = [w.strip().upper() for w in words if w.strip()]
        if self._locked_solve is not None and self._rows > 0:
            rr = self._locked_solve.read_result
            matches = search_words(
                self.words,
                rr,
                orig_rows=self._rows,
                orig_cols=self._cols,
                allow_tolerant=self.cfg.allow_tolerant,
            )
            exact_cnt = sum(1 for m in matches if m.match_type == "exact")
            tol_cnt = sum(1 for m in matches if m.match_type == "tolerant")
            self._locked_solve = PuzzleSolveResult(
                rotation_k=rr.rotation_k,
                rotation_deg=rr.rotation_k * 90,
                read_result=rr,
                matches=matches,
                exact_count=exact_cnt,
                tolerant_count=tol_cnt,
                found_count=exact_cnt + tol_cnt,
                total_words=len(matches),
                orientation_scores=self._locked_solve.orientation_scores,
            )

    # ------------------------------------------------------- Internal Helpers

    def _build_grid_from_inner_full(
        self,
        prep: PreprocessedFrame,
        inner_full: np.ndarray,
        base_grid: Optional[GridDetectionResult] = None,
        warp_images: bool = False,
    ) -> Optional[GridDetectionResult]:
        """Build a lightweight GridDetectionResult (updated H, H_inv, corners, GridMap) from inner corners."""
        dst = _warp_dst_corners(self._rows, self._cols, self._cell_size)
        H = cv2.getPerspectiveTransform(inner_full.astype(np.float32), dst)
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None

        if self._outer_in_warp is not None:
            outer_full = cv2.perspectiveTransform(
                self._outer_in_warp.reshape(-1, 1, 2).astype(np.float32), H_inv
            ).reshape(4, 2).astype(np.float32)
        else:
            outer_full = inner_full.copy()

        warp_w = self._cols * self._cell_size
        warp_h = self._rows * self._cell_size
        if warp_images:
            warped_bgr = cv2.warpPerspective(
                prep.full_bgr, H, (warp_w, warp_h), flags=cv2.INTER_LINEAR
            )
            warped_gray = cv2.warpPerspective(
                prep.full_gray, H, (warp_w, warp_h), flags=cv2.INTER_LINEAR
            )
        elif base_grid is not None:
            warped_bgr = base_grid.warped_bgr
            warped_gray = base_grid.warped_gray
        else:
            warped_bgr = np.empty((0, 0, 3), dtype=np.uint8)
            warped_gray = np.empty((0, 0), dtype=np.uint8)

        gmap = build_grid_map(self._rows, self._cols, self._cell_size, H_inv)
        return GridDetectionResult(
            corners=outer_full,
            H=H,
            H_inv=H_inv,
            rows=self._rows,
            cols=self._cols,
            cell_size=self._cell_size,
            warped_bgr=warped_bgr,
            warped_gray=warped_gray,
            grid_map=gmap,
            score=base_grid.score if base_grid is not None else 1.0,
            row_score=base_grid.row_score if base_grid is not None else 1.0,
            col_score=base_grid.col_score if base_grid is not None else 1.0,
            valid_cell_ratio=base_grid.valid_cell_ratio if base_grid is not None else 1.0,
            has_internal_lines=base_grid.has_internal_lines if base_grid is not None else False,
            candidates_checked=0,
            row_profile=base_grid.row_profile if base_grid is not None else np.zeros(1, dtype=np.float32),
            col_profile=base_grid.col_profile if base_grid is not None else np.zeros(1, dtype=np.float32),
        )

    def _init_reference_board(self, gres: GridDetectionResult) -> None:
        """Record canonical geometry, appearance thumbnail, and ORB descriptors of the locked board."""
        self._rows = gres.rows
        self._cols = gres.cols
        self._cell_size = gres.cell_size

        dst = _warp_dst_corners(self._rows, self._cols, self._cell_size)
        inner_full = cv2.perspectiveTransform(
            dst.reshape(-1, 1, 2), gres.H_inv
        ).reshape(4, 2).astype(np.float32)
        self._smooth_inner_full = inner_full
        self._ref_area_full = _quad_area(inner_full)
        self._outer_in_warp = cv2.perspectiveTransform(
            gres.corners.reshape(-1, 1, 2).astype(np.float32), gres.H
        ).reshape(4, 2).astype(np.float32)

        self._ref_thumb = cv2.resize(
            gres.warped_gray, (96, 96), interpolation=cv2.INTER_AREA
        )

        # Build ORB reference keypoints & descriptors on a compact 320px reference warp
        wh, ww = gres.warped_gray.shape[:2]
        orb_size = 320
        orb_gray = cv2.resize(gres.warped_gray, (orb_size, orb_size), interpolation=cv2.INTER_AREA)
        kps, des = self._orb.detectAndCompute(orb_gray, None)
        if kps and des is not None and len(kps) >= 12:
            sx = float(ww) / float(orb_size)
            sy = float(wh) / float(orb_size)
            kp_warp = np.array([[kp.pt[0] * sx, kp.pt[1] * sy] for kp in kps], dtype=np.float32)
            self._ref_orb_kp_warp = kp_warp
            self._ref_orb_des = des
        else:
            self._ref_orb_kp_warp = None
            self._ref_orb_des = None

    def _sample_lk_features(
        self,
        prep: PreprocessedFrame,
        H_full_to_warp: np.ndarray,
        inner_full: np.ndarray,
        existing_small: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Detect Shi-Tomasi corners strictly inside the grid polygon and map them to warp coords."""
        sh, sw = prep.small_gray.shape[:2]
        inv_scale = np.array([1.0 / prep.scale_x, 1.0 / prep.scale_y], dtype=np.float32)
        poly_small = (inner_full * inv_scale).astype(np.int32)

        mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, poly_small.reshape(-1, 1, 2), 255)
        mask = cv2.erode(mask, np.ones((5, 5), dtype=np.uint8), iterations=1)

        if existing_small is not None and len(existing_small) > 0:
            for pt in existing_small.reshape(-1, 2):
                cv2.circle(
                    mask,
                    (int(round(pt[0])), int(round(pt[1]))),
                    max(4, self.cfg.feature_min_dist),
                    0,
                    -1,
                )

        max_new = self.cfg.max_track_features
        if existing_small is not None:
            max_new = max(0, self.cfg.max_track_features - len(existing_small))
        if max_new <= 0:
            return None, None

        pts = cv2.goodFeaturesToTrack(
            prep.small_gray,
            maxCorners=max_new,
            qualityLevel=self.cfg.feature_quality,
            minDistance=self.cfg.feature_min_dist,
            mask=mask,
            blockSize=5,
        )
        if pts is None or len(pts) == 0:
            return None, None

        pts_small = pts.reshape(-1, 1, 2).astype(np.float32)
        scale_vec = np.array([prep.scale_x, prep.scale_y], dtype=np.float32)
        pts_full = (pts_small.reshape(-1, 2) * scale_vec).reshape(-1, 1, 2)
        ref_warp = cv2.perspectiveTransform(pts_full, H_full_to_warp).reshape(-1, 2).astype(np.float32)
        return pts_small, ref_warp

    def _init_lk_tracker(
        self,
        prep: PreprocessedFrame,
        H_full_to_warp: np.ndarray,
        inner_full: np.ndarray,
    ) -> bool:
        pts_small, ref_warp = self._sample_lk_features(prep, H_full_to_warp, inner_full)
        if pts_small is None or len(pts_small) < self.cfg.min_track_inliers:
            self._track_pts_small = None
            self._ref_pts_warp = None
            return False
        self._prev_small_gray = prep.small_gray.copy()
        self._track_pts_small = pts_small
        self._ref_pts_warp = ref_warp
        self._track_frame_counter = 0
        self._verify_fail_streak = 0
        return True

    def _step_lk_optical_flow(
        self,
        prep: PreprocessedFrame,
        apply_smoothing: bool = True,
    ) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], int, float, float]:
        """Run 1 frame of Pyramidal LK + Forward-Backward filter + RANSAC canonical Homography.

        Returns (ok, inner_full_out, inlier_pts_full, inlier_count, inlier_ratio, disp_px).
        """
        if (
            self._prev_small_gray is None
            or self._track_pts_small is None
            or self._ref_pts_warp is None
            or len(self._track_pts_small) < self.cfg.min_track_inliers
        ):
            return False, None, None, 0, 0.0, 0.0

        lk_params = dict(
            winSize=(self.cfg.lk_win_size, self.cfg.lk_win_size),
            maxLevel=self.cfg.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        pts_prev = self._track_pts_small
        pts_next, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_small_gray, prep.small_gray, pts_prev, None, **lk_params
        )
        if pts_next is None or st_fwd is None:
            return False, None, None, 0, 0.0, 0.0

        pts_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            prep.small_gray, self._prev_small_gray, pts_next, None, **lk_params
        )
        if pts_back is None or st_bwd is None:
            return False, None, None, 0, 0.0, 0.0

        sh, sw = prep.small_gray.shape[:2]
        fb_err = np.linalg.norm(
            pts_prev.reshape(-1, 2) - pts_back.reshape(-1, 2), axis=1
        )
        xy_next = pts_next.reshape(-1, 2)
        in_bounds = (
            (xy_next[:, 0] >= 1.0)
            & (xy_next[:, 0] < sw - 1.0)
            & (xy_next[:, 1] >= 1.0)
            & (xy_next[:, 1] < sh - 1.0)
        )
        good_mask = (
            (st_fwd.reshape(-1) == 1)
            & (st_bwd.reshape(-1) == 1)
            & in_bounds
            & (fb_err < self.cfg.fb_error_thresh)
        )

        n_good = int(good_mask.sum())
        if n_good < self.cfg.min_track_inliers:
            return False, None, None, n_good, 0.0, 0.0

        src_warp = self._ref_pts_warp[good_mask]
        dst_small = xy_next[good_mask]

        H_w2s, ransac_mask = cv2.findHomography(
            src_warp.reshape(-1, 1, 2),
            dst_small.reshape(-1, 1, 2),
            cv2.RANSAC,
            self.cfg.ransac_reproj_thresh,
        )
        if H_w2s is None or ransac_mask is None:
            return False, None, None, 0, 0.0, 0.0

        inlier_bool = ransac_mask.reshape(-1).astype(bool)
        inlier_count = int(inlier_bool.sum())
        inlier_ratio = inlier_count / float(max(1, n_good))
        if (
            inlier_count < self.cfg.min_track_inliers
            or inlier_ratio < self.cfg.min_inlier_ratio
        ):
            return False, None, None, inlier_count, inlier_ratio, 0.0

        # Check median reprojection error on inliers (in small_gray px)
        proj_small = cv2.perspectiveTransform(
            src_warp[inlier_bool].reshape(-1, 1, 2), H_w2s
        ).reshape(-1, 2)
        reproj_errs = np.linalg.norm(proj_small - dst_small[inlier_bool], axis=1)
        med_reproj = float(np.median(reproj_errs))
        if med_reproj > self.cfg.max_median_reproj_px:
            return False, None, None, inlier_count, inlier_ratio, 0.0

        # Project canonical grid corners to full-res image coordinates
        dst_warp = _warp_dst_corners(self._rows, self._cols, self._cell_size)
        raw_inner_small = cv2.perspectiveTransform(
            dst_warp.reshape(-1, 1, 2), H_w2s
        ).reshape(4, 2).astype(np.float32)

        scale_vec = np.array([prep.scale_x, prep.scale_y], dtype=np.float32)
        raw_inner_full = raw_inner_small * scale_vec

        # Geometry & scale sanity checks
        if not cv2.isContourConvex(raw_inner_full.reshape(-1, 1, 2).astype(np.float32)):
            return False, None, None, inlier_count, inlier_ratio, 0.0
        fh, fw = prep.full_gray.shape[:2]
        min_side = max(48.0, min(fh, fw) * 0.10)
        if not _quad_geometry_valid(raw_inner_full, min_side=min_side):
            return False, None, None, inlier_count, inlier_ratio, 0.0

        area = _quad_area(raw_inner_full)
        if self._ref_area_full > 0.0:
            area_ratio = area / self._ref_area_full
            if not (0.18 <= area_ratio <= 5.0):
                return False, None, None, inlier_count, inlier_ratio, 0.0

        # Ensure corners remain within reasonable extended frame margins
        margin_x, margin_y = fw * 0.25, fh * 0.25
        if (
            np.any(raw_inner_full[:, 0] < -margin_x)
            or np.any(raw_inner_full[:, 0] > fw + margin_x)
            or np.any(raw_inner_full[:, 1] < -margin_y)
            or np.any(raw_inner_full[:, 1] > fh + margin_y)
        ):
            return False, None, None, inlier_count, inlier_ratio, 0.0

        # Adaptive anti-jitter corner smoothing
        if apply_smoothing and self._smooth_inner_full is not None:
            inner_full_out, disp = _adaptive_smooth_corners(
                self._smooth_inner_full, raw_inner_full, self.cfg
            )
        else:
            disp = (
                float(np.linalg.norm(raw_inner_full - self._smooth_inner_full, axis=1).max())
                if self._smooth_inner_full is not None
                else 0.0
            )
            inner_full_out = raw_inner_full

        self._smooth_inner_full = inner_full_out

        # Keep RANSAC inliers as active points (automatically discards points on an occluding hand!)
        kept_small = dst_small[inlier_bool].reshape(-1, 1, 2).astype(np.float32)
        kept_warp = src_warp[inlier_bool].astype(np.float32)

        # Replenish fresh features inside grid if inliers drop while tracking is clean
        if (
            inlier_count < self.cfg.replenish_threshold
            and inlier_ratio >= self.cfg.replenish_min_inlier_ratio
            and med_reproj < 2.2
        ):
            H_f2w = cv2.getPerspectiveTransform(inner_full_out.astype(np.float32), dst_warp)
            new_small, new_warp = self._sample_lk_features(
                prep, H_f2w, inner_full_out, existing_small=kept_small
            )
            if new_small is not None and new_warp is not None:
                kept_small = np.vstack([kept_small, new_small])
                kept_warp = np.vstack([kept_warp, new_warp])

        self._prev_small_gray = prep.small_gray.copy()
        self._track_pts_small = kept_small
        self._ref_pts_warp = kept_warp

        inlier_pts_full = (dst_small[inlier_bool] * scale_vec).astype(np.float32)
        return True, inner_full_out, inlier_pts_full, inlier_count, inlier_ratio, disp

    def _try_orb_reacquire(self, prep: PreprocessedFrame) -> Optional[np.ndarray]:
        """Fast ORB + BFMatcher + RANSAC re-acquisition against the locked board (no T2/T3 needed!)."""
        if self._ref_orb_des is None or self._ref_orb_kp_warp is None:
            return None

        kps_f, des_f = self._orb.detectAndCompute(prep.small_gray, None)
        if not kps_f or des_f is None or len(kps_f) < self.cfg.orb_min_inliers:
            return None

        try:
            knn = self._bf.knnMatch(self._ref_orb_des, des_f, k=2)
        except cv2.error:
            return None

        good_src: List[np.ndarray] = []
        good_dst: List[Tuple[float, float]] = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.cfg.orb_ratio_thresh * n.distance:
                good_src.append(self._ref_orb_kp_warp[m.queryIdx])
                good_dst.append(kps_f[m.trainIdx].pt)

        if len(good_src) < self.cfg.orb_min_inliers:
            return None

        src_arr = np.array(good_src, dtype=np.float32).reshape(-1, 1, 2)
        dst_arr = np.array(good_dst, dtype=np.float32).reshape(-1, 1, 2)
        H_w2s, mask = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 4.0)
        if H_w2s is None or mask is None:
            return None
        if int(mask.sum()) < self.cfg.orb_min_inliers:
            return None

        dst_warp = _warp_dst_corners(self._rows, self._cols, self._cell_size)
        raw_small = cv2.perspectiveTransform(
            dst_warp.reshape(-1, 1, 2), H_w2s
        ).reshape(4, 2).astype(np.float32)
        scale_vec = np.array([prep.scale_x, prep.scale_y], dtype=np.float32)
        inner_full = raw_small * scale_vec

        fh, fw = prep.full_gray.shape[:2]
        if not cv2.isContourConvex(inner_full.reshape(-1, 1, 2)):
            return None
        if not _quad_geometry_valid(inner_full, min_side=max(48.0, min(fh, fw) * 0.10)):
            return None

        # Verify visual similarity via lightweight 96x96 thumbnail NCC
        if self._ref_thumb is not None:
            H_f2w = cv2.getPerspectiveTransform(
                inner_full.astype(np.float32),
                np.array([[0.0, 0.0], [96.0, 0.0], [96.0, 96.0], [0.0, 96.0]], dtype=np.float32),
            )
            cand_thumb = cv2.warpPerspective(prep.full_gray, H_f2w, (96, 96))
            if _compute_thumb_ncc(cand_thumb, self._ref_thumb, size=96) < self.cfg.same_board_ncc_thresh:
                return None

        return inner_full

    def _check_appearance_health(self, prep: PreprocessedFrame, inner_full: np.ndarray) -> bool:
        """Periodic 96x96 thumbnail NCC check to catch board swaps without hurting partial occlusion."""
        if self._ref_thumb is None:
            return True
        H_thumb = cv2.getPerspectiveTransform(
            inner_full.astype(np.float32),
            np.array([[0.0, 0.0], [96.0, 0.0], [96.0, 96.0], [0.0, 96.0]], dtype=np.float32),
        )
        cand_thumb = cv2.warpPerspective(prep.full_gray, H_thumb, (96, 96))
        ncc = _compute_thumb_ncc(cand_thumb, self._ref_thumb, size=96)
        if ncc < self.cfg.verify_min_ncc:
            self._verify_fail_streak += 1
        else:
            self._verify_fail_streak = 0
        return self._verify_fail_streak < self.cfg.verify_fail_limit

    # ------------------------------------------------------------ Main Step

    def update(self, prep: PreprocessedFrame) -> TrackerStepResult:
        """Advance the 5-state machine by one frame."""
        self.stats.total_frames += 1

        if self.state == TrackingState.SEARCH:
            res = self._handle_search(prep)
        elif self.state == TrackingState.LOCK:
            res = self._handle_lock(prep)
        elif self.state == TrackingState.READ:
            res = self._handle_read(prep)
        elif self.state == TrackingState.TRACK:
            res = self._handle_track(prep)
        else:
            res = self._handle_lost(prep)

        self.stats.state_counts[res.state.value] = (
            self.stats.state_counts.get(res.state.value, 0) + 1
        )
        return res

    # ---- State 1: SEARCH ----

    def _handle_search(self, prep: PreprocessedFrame) -> TrackerStepResult:
        self.stats.full_detect_frames += 1
        gres = detect_grid(prep)
        if gres is None:
            return TrackerStepResult(
                state=TrackingState.SEARCH,
                grid_result=None,
                solve_result=None,
                did_full_detect=True,
            )

        self._lock_count = 1
        self._lock_dims = (gres.rows, gres.cols)
        self._lock_corners = gres.corners.copy()
        self._lock_last_grid = gres
        self._init_reference_board(gres)

        w_blur, axis_ratio = assess_grid_sharpness(gres.warped_gray)
        sharp_ok = (
            prep.blur_score >= self.cfg.min_frame_blur
            and w_blur >= self.cfg.min_warped_blur
            and axis_ratio >= self.cfg.min_grad_axis_ratio
        )
        if self.cfg.lock_confirm_frames <= 1 and sharp_ok:
            self._enter_read(prep, gres)
            if self.cfg.read_vote_frames <= 1:
                return self._perform_read_vote(prep, gres, did_full_detect=True)
            return TrackerStepResult(
                state=TrackingState.READ,
                grid_result=gres,
                solve_result=None,
                did_full_detect=True,
                warped_blur=w_blur,
                grad_axis_ratio=axis_ratio,
                read_progress=(0, self.cfg.read_vote_frames),
            )

        self.state = TrackingState.LOCK
        return TrackerStepResult(
            state=TrackingState.LOCK,
            grid_result=gres,
            solve_result=None,
            did_full_detect=True,
            warped_blur=w_blur,
            grad_axis_ratio=axis_ratio,
        )

    # ---- State 2: LOCK ----

    def _handle_lock(self, prep: PreprocessedFrame) -> TrackerStepResult:
        self.stats.full_detect_frames += 1
        gres = detect_grid(prep)
        if gres is None:
            self._reset_internal()
            return TrackerStepResult(
                state=TrackingState.SEARCH,
                grid_result=None,
                solve_result=None,
                did_full_detect=True,
            )

        disp = (
            float(np.linalg.norm(gres.corners - self._lock_corners, axis=1).max())
            if self._lock_corners is not None
            else 0.0
        )
        w_blur, axis_ratio = assess_grid_sharpness(gres.warped_gray)
        sharp_ok = (
            prep.blur_score >= self.cfg.min_frame_blur
            and w_blur >= self.cfg.min_warped_blur
            and axis_ratio >= self.cfg.min_grad_axis_ratio
        )

        if (gres.rows, gres.cols) == self._lock_dims and disp <= self.cfg.lock_max_shift_px:
            if sharp_ok:
                self._lock_count += 1
            else:
                self.stats.blur_skipped_frames += 1
        else:
            self._lock_count = 1
            self._lock_dims = (gres.rows, gres.cols)

        self._lock_corners = gres.corners.copy()
        self._lock_last_grid = gres

        if self._lock_count >= self.cfg.lock_confirm_frames and sharp_ok:
            self._enter_read(prep, gres)
            return self._perform_read_vote(prep, gres, did_full_detect=True)

        return TrackerStepResult(
            state=TrackingState.LOCK,
            grid_result=gres,
            solve_result=None,
            did_full_detect=True,
            blur_rejected=not sharp_ok,
            warped_blur=w_blur,
            grad_axis_ratio=axis_ratio,
            corner_displacement_px=disp,
        )

    def _enter_read(self, prep: PreprocessedFrame, gres: GridDetectionResult) -> None:
        self._init_reference_board(gres)
        assert self._smooth_inner_full is not None
        self._init_lk_tracker(prep, gres.H, self._smooth_inner_full)
        self._voter = None
        self._read_attempts = 0
        self._read_orientation_scores = {}
        self._active_grid = gres
        self.state = TrackingState.READ

    # ---- State 3: READ (Temporal Voting + Motion Blur Gate) ----

    def _perform_read_vote(
        self,
        prep: PreprocessedFrame,
        gres: GridDetectionResult,
        did_full_detect: bool = False,
        inlier_pts_full: Optional[np.ndarray] = None,
        inlier_count: int = 0,
        inlier_ratio: float = 0.0,
        disp: float = 0.0,
    ) -> TrackerStepResult:
        self._read_attempts += 1
        w_blur, axis_ratio = assess_grid_sharpness(gres.warped_gray)
        sharp_ok = (
            prep.blur_score >= self.cfg.min_frame_blur
            and w_blur >= self.cfg.min_warped_blur
            and axis_ratio >= self.cfg.min_grad_axis_ratio
            and disp <= self.cfg.max_read_shift_px
        )

        if not sharp_ok:
            self.stats.blur_skipped_frames += 1
            if self._read_attempts >= self.cfg.max_read_attempts:
                if self._voter is not None and self._voter.votes_count >= 1:
                    return self._finalize_read(
                        prep, gres, did_full_detect, inlier_pts_full, inlier_count, inlier_ratio, w_blur, axis_ratio, disp
                    )
                self._reset_internal()
                return TrackerStepResult(
                    state=TrackingState.SEARCH,
                    grid_result=None,
                    solve_result=None,
                    did_full_detect=did_full_detect,
                    blur_rejected=True,
                    warped_blur=w_blur,
                    grad_axis_ratio=axis_ratio,
                )
            votes_so_far = self._voter.votes_count if self._voter is not None else 0
            return TrackerStepResult(
                state=TrackingState.READ,
                grid_result=gres,
                solve_result=self._locked_solve,
                tracked_points_full=inlier_pts_full,
                inlier_count=inlier_count,
                inlier_ratio=inlier_ratio,
                did_full_detect=did_full_detect,
                blur_rejected=True,
                warped_blur=w_blur,
                grad_axis_ratio=axis_ratio,
                corner_displacement_px=disp,
                read_progress=(votes_so_far, self.cfg.read_vote_frames),
            )

        # Sharp frame -> run LetterReader!
        self.stats.read_frames += 1
        weight = min(2.0, max(0.5, w_blur / 150.0))

        if self._voter is None:
            sres = solve_best_orientation(
                gres, self.words, self.reader, allow_tolerant=self.cfg.allow_tolerant
            )
            rr = sres.read_result
            self._voter = TemporalLetterVoter(rr.rows, rr.cols, rr.rotation_k)
            self._voter.add_read(rr, frame_weight=weight)
            self._read_orientation_scores = sres.orientation_scores
            self._locked_solve = sres
        else:
            rr = self.reader.read_grid(
                gres.warped_gray, gres.cell_size, rotation_k=self._voter.rotation_k
            )
            self._voter.add_read(rr, frame_weight=weight)

        self._active_grid = gres

        if (
            self._voter.votes_count >= self.cfg.read_vote_frames
            or self._read_attempts >= self.cfg.max_read_attempts
        ):
            return self._finalize_read(
                prep, gres, did_full_detect, inlier_pts_full, inlier_count, inlier_ratio, w_blur, axis_ratio, disp
            )

        return TrackerStepResult(
            state=TrackingState.READ,
            grid_result=gres,
            solve_result=self._locked_solve,
            tracked_points_full=inlier_pts_full,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            did_full_detect=did_full_detect,
            did_read=True,
            warped_blur=w_blur,
            grad_axis_ratio=axis_ratio,
            corner_displacement_px=disp,
            read_progress=(self._voter.votes_count, self.cfg.read_vote_frames),
        )

    def _finalize_read(
        self,
        prep: PreprocessedFrame,
        gres: GridDetectionResult,
        did_full_detect: bool,
        inlier_pts_full: Optional[np.ndarray],
        inlier_count: int,
        inlier_ratio: float,
        w_blur: float,
        axis_ratio: float,
        disp: float,
    ) -> TrackerStepResult:
        assert self._voter is not None
        consensus_rr = self._voter.build_consensus()
        matches = search_words(
            self.words,
            consensus_rr,
            orig_rows=self._rows,
            orig_cols=self._cols,
            allow_tolerant=self.cfg.allow_tolerant,
        )
        exact_cnt = sum(1 for m in matches if m.match_type == "exact")
        tol_cnt = sum(1 for m in matches if m.match_type == "tolerant")
        self._locked_solve = PuzzleSolveResult(
            rotation_k=consensus_rr.rotation_k,
            rotation_deg=consensus_rr.rotation_k * 90,
            read_result=consensus_rr,
            matches=matches,
            exact_count=exact_cnt,
            tolerant_count=tol_cnt,
            found_count=exact_cnt + tol_cnt,
            total_words=len(matches),
            orientation_scores=self._read_orientation_scores,
        )

        self._init_reference_board(gres)
        assert self._smooth_inner_full is not None
        self._init_lk_tracker(prep, gres.H, self._smooth_inner_full)
        self._active_grid = gres
        self.state = TrackingState.TRACK

        return TrackerStepResult(
            state=TrackingState.TRACK,
            grid_result=gres,
            solve_result=self._locked_solve,
            tracked_points_full=inlier_pts_full,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            did_full_detect=did_full_detect,
            did_read=True,
            warped_blur=w_blur,
            grad_axis_ratio=axis_ratio,
            corner_displacement_px=disp,
            read_progress=(self._voter.votes_count, self.cfg.read_vote_frames),
        )

    def _handle_read(self, prep: PreprocessedFrame) -> TrackerStepResult:
        ok, inner_full, inlier_pts, inl_cnt, inl_ratio, disp = self._step_lk_optical_flow(
            prep, apply_smoothing=False
        )
        did_full_detect = False
        if ok and inner_full is not None:
            gres = self._build_grid_from_inner_full(
                prep, inner_full, base_grid=self._active_grid, warp_images=True
            )
        else:
            self.stats.full_detect_frames += 1
            did_full_detect = True
            gres = detect_grid(prep)
            if gres is not None and (gres.rows, gres.cols) == (self._rows, self._cols):
                dst = _warp_dst_corners(self._rows, self._cols, self._cell_size)
                inner_full = cv2.perspectiveTransform(
                    dst.reshape(-1, 1, 2), gres.H_inv
                ).reshape(4, 2).astype(np.float32)
                self._smooth_inner_full = inner_full
                self._init_lk_tracker(prep, gres.H, inner_full)
            else:
                self._reset_internal()
                return TrackerStepResult(
                    state=TrackingState.SEARCH,
                    grid_result=None,
                    solve_result=None,
                    did_full_detect=True,
                )

        if gres is None:
            self._reset_internal()
            return TrackerStepResult(
                state=TrackingState.SEARCH,
                grid_result=None,
                solve_result=None,
                did_full_detect=did_full_detect,
            )

        return self._perform_read_vote(
            prep,
            gres,
            did_full_detect=did_full_detect,
            inlier_pts_full=inlier_pts,
            inlier_count=inl_cnt,
            inlier_ratio=inl_ratio,
            disp=disp,
        )

    # ---- State 4: TRACK (High-Speed Optical Flow — Zero T2/T3!) ----

    def _handle_track(self, prep: PreprocessedFrame) -> TrackerStepResult:
        ok, inner_full, inlier_pts, inl_cnt, inl_ratio, disp = self._step_lk_optical_flow(
            prep, apply_smoothing=True
        )
        if not ok or inner_full is None:
            return self._enter_lost()

        self._track_frame_counter += 1
        if self._track_frame_counter % self.cfg.verify_every_n == 0:
            if not self._check_appearance_health(prep, inner_full):
                return self._enter_lost()

        gres = self._build_grid_from_inner_full(
            prep, inner_full, base_grid=self._active_grid, warp_images=False
        )
        if gres is None:
            return self._enter_lost()

        self._active_grid = gres
        self.stats.track_frames += 1
        return TrackerStepResult(
            state=TrackingState.TRACK,
            grid_result=gres,
            solve_result=self._locked_solve,
            tracked_points_full=inlier_pts,
            inlier_count=inl_cnt,
            inlier_ratio=inl_ratio,
            did_full_detect=False,
            did_read=False,
            corner_displacement_px=disp,
        )

    def _enter_lost(self) -> TrackerStepResult:
        self.state = TrackingState.LOST
        self._lost_frames = 1
        show_grace = self._lost_frames <= self.cfg.lost_grace_display_frames
        return TrackerStepResult(
            state=TrackingState.LOST,
            grid_result=self._active_grid if show_grace else None,
            solve_result=self._locked_solve if show_grace else None,
            did_full_detect=False,
        )

    # ---- State 5: LOST (Fast ORB Re-Acquisition + T2 Fallback) ----

    def _handle_lost(self, prep: PreprocessedFrame) -> TrackerStepResult:
        self._lost_frames += 1

        orb_inner = self._try_orb_reacquire(prep)
        if orb_inner is not None:
            self.stats.orb_reacq_frames += 1
            self._smooth_inner_full = orb_inner
            gres = self._build_grid_from_inner_full(
                prep, orb_inner, base_grid=self._active_grid, warp_images=False
            )
            if gres is not None and self._init_lk_tracker(prep, gres.H, orb_inner):
                self._active_grid = gres
                self.state = TrackingState.TRACK
                self._lost_frames = 0
                return TrackerStepResult(
                    state=TrackingState.TRACK,
                    grid_result=gres,
                    solve_result=self._locked_solve,
                    did_full_detect=False,
                    reacq_method="orb",
                )

        self.stats.full_detect_frames += 1
        gres = detect_grid(prep)
        if gres is not None:
            same_dims = (gres.rows, gres.cols) == (self._rows, self._cols)
            same_look = (
                same_dims
                and self._ref_thumb is not None
                and _compute_thumb_ncc(gres.warped_gray, self._ref_thumb, size=96)
                >= self.cfg.same_board_ncc_thresh
            )
            if same_look and self._locked_solve is not None:
                dst = _warp_dst_corners(self._rows, self._cols, self._cell_size)
                inner_full = cv2.perspectiveTransform(
                    dst.reshape(-1, 1, 2), gres.H_inv
                ).reshape(4, 2).astype(np.float32)
                self._smooth_inner_full = inner_full
                self._outer_in_warp = cv2.perspectiveTransform(
                    gres.corners.reshape(-1, 1, 2).astype(np.float32), gres.H
                ).reshape(4, 2).astype(np.float32)
                if self._init_lk_tracker(prep, gres.H, inner_full):
                    self._active_grid = gres
                    self.state = TrackingState.TRACK
                    self._lost_frames = 0
                    return TrackerStepResult(
                        state=TrackingState.TRACK,
                        grid_result=gres,
                        solve_result=self._locked_solve,
                        did_full_detect=True,
                        reacq_method="detect_same",
                    )

            self._reset_internal()
            self._lock_count = 1
            self._lock_dims = (gres.rows, gres.cols)
            self._lock_corners = gres.corners.copy()
            self._lock_last_grid = gres
            self._init_reference_board(gres)
            self.state = TrackingState.LOCK
            return TrackerStepResult(
                state=TrackingState.LOCK,
                grid_result=gres,
                solve_result=None,
                did_full_detect=True,
                reacq_method="detect_new",
            )

        if self._lost_frames >= self.cfg.lost_timeout_frames:
            self._reset_internal()
            return TrackerStepResult(
                state=TrackingState.SEARCH,
                grid_result=None,
                solve_result=None,
                did_full_detect=True,
            )

        show_grace = self._lost_frames <= self.cfg.lost_grace_display_frames
        return TrackerStepResult(
            state=TrackingState.LOST,
            grid_result=self._active_grid if show_grace else None,
            solve_result=self._locked_solve if show_grace else None,
            did_full_detect=True,
        )


# ------------------------------------------------ Visualization Helpers (T4)

STATE_COLORS_BGR: Dict[TrackingState, Tuple[int, int, int]] = {
    TrackingState.SEARCH: (90, 150, 255),
    TrackingState.LOCK: (0, 220, 255),
    TrackingState.READ: (255, 220, 40),
    TrackingState.TRACK: (110, 255, 140),
    TrackingState.LOST: (70, 80, 255),
}


def draw_tracking_debug_overlay(
    frame: np.ndarray,
    step: TrackerStepResult,
) -> np.ndarray:
    """Draw active Optical Flow inlier keypoints on the frame in debug mode."""
    if step.tracked_points_full is None or len(step.tracked_points_full) == 0:
        return frame
    vis = frame.copy()
    for x, y in step.tracked_points_full:
        cv2.circle(vis, (int(round(x)), int(round(y))), 3, (0, 255, 180), -1, cv2.LINE_AA)
    return vis
