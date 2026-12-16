"""Unit tests for Task T4 (5-State Machine, LK Tracking, Blur Gate, Voting, Occlusion, Jitter & Re-Acq)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from ar_wordsearch.letter_reader import CellPrediction, GridReadResult, LetterReader
from ar_wordsearch.preprocessing import (
    add_gaussian_noise,
    apply_synthetic_motion_blur,
    preprocess_frame,
)
from ar_wordsearch.tracker import (
    TemporalLetterVoter,
    TrackerConfig,
    TrackingState,
    WordSearchTracker,
    assess_grid_sharpness,
)
from ar_wordsearch.word_search import search_words


def _render_puzzle_frame(
    grid_rows: list[str],
    cell: int = 46,
    dx: float = 0.0,
    dy: float = 0.0,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    occlude_frac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a 1280x720 frame with a known puzzle board transformed by (dx, dy, angle, scale).

    Returns (frame_bgr, gt_grid_corners_full, affine_matrix_2x3).
    """
    R, C = len(grid_rows), len(grid_rows[0])
    gw, gh = C * cell, R * cell
    desk = np.full((720, 1280, 3), (115, 138, 165), dtype=np.uint8)
    pw, ph = gw + 110, gh + 140
    paper = np.full((ph, pw, 3), 242, dtype=np.uint8)
    gx0 = (pw - gw) // 2
    gy0 = (ph - gh) // 2

    cv2.rectangle(paper, (gx0, gy0), (gx0 + gw, gy0 + gh), (15, 15, 15), 4)
    fscale = cell / 38.0 * 0.76
    thick = max(2, int(round(cell / 18.0)))
    for r in range(R):
        for c in range(C):
            ch = grid_rows[r][c]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, fscale, thick)
            px = gx0 + c * cell + (cell - tw) // 2
            py = gy0 + r * cell + (cell + th) // 2
            cv2.putText(
                paper, ch, (px, py), cv2.FONT_HERSHEY_DUPLEX, fscale, (18, 18, 18), thick, cv2.LINE_AA
            )

    ox = (1280 - pw) // 2
    oy = (720 - ph) // 2
    desk[oy : oy + ph, ox : ox + pw] = paper

    base_corners = np.array(
        [
            [ox + gx0, oy + gy0],
            [ox + gx0 + gw, oy + gy0],
            [ox + gx0 + gw, oy + gy0 + gh],
            [ox + gx0, oy + gy0 + gh],
        ],
        dtype=np.float32,
    )

    M = cv2.getRotationMatrix2D((640.0, 360.0), angle_deg, scale)
    M[0, 2] += dx
    M[1, 2] += dy
    warped = cv2.warpAffine(
        desk, M, (1280, 720), flags=cv2.INTER_LINEAR, borderValue=(115, 138, 165)
    )

    ones = np.ones((4, 1), dtype=np.float32)
    gt_corners = (M @ np.hstack([base_corners, ones]).T).T.astype(np.float32)

    if occlude_frac > 0.0:
        x_min, y_min = gt_corners.min(axis=0)
        x_max, y_max = gt_corners.max(axis=0)
        occ_w = int(round((x_max - x_min) * occlude_frac))
        cv2.rectangle(
            warped,
            (int(x_min), int(y_min) - 10),
            (int(x_min) + occ_w, int(y_max) + 10),
            (35, 45, 70),
            -1,
        )

    return warped, gt_corners, M


SAMPLE_GRID = [
    "CAMERAXQ",
    "LPIXELZB",
    "KVMATRIX",
    "JEDGEWNO",
    "FILTERPQ",
    "RVISIONT",
    "CORNERYU",
    "KERNELAB",
]
SAMPLE_WORDS = ["CAMERA", "PIXEL", "MATRIX", "EDGE", "FILTER", "VISION", "CORNER", "KERNEL", "ROBOT"]


class TestT4Tracker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = LetterReader(use_secondary_features=True)

    def test_temporal_voter_recovers_single_frame_misread(self) -> None:
        voter = TemporalLetterVoter(rows=2, cols=6, rotation_k=0)
        word = "CORNER"
        frame_top3s = [
            {(0, 1): (("Q", 0.76), ("O", 0.72), ("D", 0.50))},
            {(0, 1): (("O", 0.94), ("Q", 0.62), ("D", 0.55))},
            {(0, 1): (("O", 0.92), ("Q", 0.60), ("D", 0.52))},
        ]
        for ov in frame_top3s:
            letters = [list(word), list("ABCDEF")]
            confs = np.full((2, 6), 0.92, dtype=np.float32)
            t3_grid, cells_grid = [], []
            for r in range(2):
                tr, cr = [], []
                for c in range(6):
                    ch = letters[r][c]
                    t3 = ov.get((r, c), ((ch, 0.92), ("X", 0.25), ("Z", 0.20)))
                    letters[r][c] = t3[0][0]
                    confs[r, c] = t3[0][1]
                    tr.append(t3)
                    cr.append(CellPrediction(r, c, t3[0][0], t3[0][1], t3, 0, 0.75, True))
                t3_grid.append(tr)
                cells_grid.append(cr)
            rr = GridReadResult(2, 6, 0, letters, confs, t3_grid, cells_grid, float(confs.mean()))
            voter.add_read(rr, frame_weight=1.0)

        consensus = voter.build_consensus()
        self.assertEqual("".join(consensus.letters[0]), "CORNER")
        matches = search_words(["CORNER", "ROBOT"], consensus, allow_tolerant=False)
        self.assertTrue(matches[0].found)
        self.assertEqual(matches[0].match_type, "exact")
        self.assertFalse(matches[1].found)

    def test_state_machine_reaches_track_and_full_detect_under_20pct(self) -> None:
        tracker = WordSearchTracker(
            words=SAMPLE_WORDS,
            reader=self.reader,
            config=TrackerConfig(lock_confirm_frames=2, read_vote_frames=3),
        )
        states_seen = []
        tracking_errors = []
        ref_init_corners = None

        for i in range(50):
            if i < 6:
                dx, dy, ang, sc = 0.0, 0.0, 0.0, 1.0
            else:
                t = (i - 5) / 44.0
                dx = 55.0 * np.sin(2.0 * np.pi * t)
                dy = 30.0 * np.cos(2.0 * np.pi * t) - 30.0
                ang = 12.0 * np.sin(2.0 * np.pi * t)
                sc = 1.0 + 0.08 * np.sin(np.pi * t)

            frame, _, M = _render_puzzle_frame(SAMPLE_GRID, dx=dx, dy=dy, angle_deg=ang, scale=sc)
            step = tracker.update(preprocess_frame(frame, max_width=640))
            states_seen.append(step.state)
            if step.state == TrackingState.TRACK and step.grid_result is not None:
                if ref_init_corners is None:
                    ref_init_corners = step.grid_result.corners.copy()
                else:
                    ones = np.ones((4, 1), dtype=np.float32)
                    expected = (M @ np.hstack([ref_init_corners, ones]).T).T.astype(np.float32)
                    err = float(np.linalg.norm(step.grid_result.corners - expected, axis=1).mean())
                    tracking_errors.append(err)

        self.assertIn(TrackingState.LOCK, states_seen)
        self.assertIn(TrackingState.READ, states_seen)
        self.assertIn(TrackingState.TRACK, states_seen)
        self.assertEqual(states_seen[-1], TrackingState.TRACK)

        # Core T4 requirement: full detection <= 20% of frames!
        self.assertLessEqual(tracker.stats.full_detect_ratio, 0.20)
        self.assertGreaterEqual(tracker.stats.track_frames, 40)
        self.assertLess(float(np.mean(tracking_errors)), 4.0)

        assert tracker._locked_solve is not None
        found_words = {m.word for m in tracker._locked_solve.matches if m.found}
        self.assertEqual(found_words, set(SAMPLE_WORDS) - {"ROBOT"})

    def test_blur_gate_skips_motion_blurred_frames_during_read(self) -> None:
        tracker = WordSearchTracker(
            words=SAMPLE_WORDS,
            reader=self.reader,
            config=TrackerConfig(lock_confirm_frames=2, read_vote_frames=3),
        )
        sharp_frame, _, _ = _render_puzzle_frame(SAMPLE_GRID)
        blurred_frame = apply_synthetic_motion_blur(sharp_frame, kernel_size=21, angle=0.0)

        s1 = tracker.update(preprocess_frame(sharp_frame, max_width=640))
        self.assertEqual(s1.state, TrackingState.LOCK)
        s2 = tracker.update(preprocess_frame(sharp_frame, max_width=640))
        self.assertEqual(s2.state, TrackingState.READ)
        self.assertEqual(s2.read_progress, (1, 3))

        # Directional motion blur must be caught by Sobel axis symmetry / Laplacian Blur Gate!
        s3 = tracker.update(preprocess_frame(blurred_frame, max_width=640))
        self.assertEqual(s3.state, TrackingState.READ)
        self.assertTrue(s3.blur_rejected)
        self.assertEqual(s3.read_progress, (1, 3))

        s4 = tracker.update(preprocess_frame(sharp_frame, max_width=640))
        self.assertEqual(s4.read_progress, (2, 3))
        s5 = tracker.update(preprocess_frame(sharp_frame, max_width=640))
        self.assertEqual(s5.state, TrackingState.TRACK)
        self.assertGreaterEqual(tracker.stats.blur_skipped_frames, 1)

    def test_partial_occlusion_25pct_stays_in_track_and_full_occlusion_reacquires(self) -> None:
        tracker = WordSearchTracker(
            words=SAMPLE_WORDS,
            reader=self.reader,
            config=TrackerConfig(lock_confirm_frames=2, read_vote_frames=2),
        )
        for _ in range(4):
            f, _, _ = _render_puzzle_frame(SAMPLE_GRID)
            step = tracker.update(preprocess_frame(f, max_width=640))
        self.assertEqual(step.state, TrackingState.TRACK)

        det_before = tracker.stats.full_detect_frames
        for i in range(10):
            f, _, _ = _render_puzzle_frame(
                SAMPLE_GRID, dx=2.5 * i, dy=1.5 * i, occlude_frac=0.25
            )
            step = tracker.update(preprocess_frame(f, max_width=640))
            self.assertEqual(step.state, TrackingState.TRACK)
        self.assertEqual(tracker.stats.full_detect_frames, det_before)

        blank = np.full((720, 1280, 3), 40, dtype=np.uint8)
        for _ in range(3):
            step = tracker.update(preprocess_frame(blank, max_width=640))
        self.assertEqual(step.state, TrackingState.LOST)

        reads_before = tracker.stats.read_frames
        f_ret, _, _ = _render_puzzle_frame(SAMPLE_GRID, dx=35.0, dy=-20.0, angle_deg=6.0)
        step = tracker.update(preprocess_frame(f_ret, max_width=640))
        self.assertEqual(step.state, TrackingState.TRACK)
        self.assertIn(step.reacq_method, ("orb", "detect_same"))
        self.assertEqual(tracker.stats.read_frames, reads_before)

    def test_adaptive_smoothing_reduces_static_jitter(self) -> None:
        def measure_jitter(enable_smooth: bool) -> float:
            trk = WordSearchTracker(
                words=SAMPLE_WORDS,
                reader=self.reader,
                config=TrackerConfig(
                    lock_confirm_frames=2,
                    read_vote_frames=2,
                    enable_smoothing=enable_smooth,
                ),
            )
            clean, _, _ = _render_puzzle_frame(SAMPLE_GRID)
            for _ in range(4):
                trk.update(preprocess_frame(clean, max_width=640))

            rng = np.random.default_rng(123)
            corners_seq = []
            for k in range(25):
                jx = float(rng.normal(0.0, 0.85))
                jy = float(rng.normal(0.0, 0.85))
                f, _, _ = _render_puzzle_frame(SAMPLE_GRID, dx=jx, dy=jy)
                f = add_gaussian_noise(f, sigma=8.0, seed=100 + k)
                st = trk.update(preprocess_frame(f, max_width=640))
                if st.state == TrackingState.TRACK and st.grid_result is not None:
                    corners_seq.append(st.grid_result.corners.copy())

            arr = np.stack(corners_seq, axis=0)
            diffs = np.linalg.norm(np.diff(arr, axis=0), axis=2)
            return float(np.sqrt(np.mean(diffs ** 2)))

        jit_raw = measure_jitter(enable_smooth=False)
        jit_smooth = measure_jitter(enable_smooth=True)
        self.assertLess(jit_smooth, jit_raw * 0.65)



    def test_low_light_dark_room_still_locks_reads_and_tracks(self) -> None:
        """Dim evening lighting must NOT falsely trigger the Motion Blur Gate."""
        tracker = WordSearchTracker(
            words=SAMPLE_WORDS,
            reader=self.reader,
            config=TrackerConfig(lock_confirm_frames=2, read_vote_frames=2),
        )
        bright_frame, _, _ = _render_puzzle_frame(SAMPLE_GRID)
        # Darken frame to 35% brightness (simulates dim indoor evening lighting, mean ~65)
        dark_frame = np.clip(bright_frame.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)

        step = None
        for _ in range(5):
            step = tracker.update(preprocess_frame(dark_frame, max_width=640))

        assert step is not None
        self.assertEqual(step.state, TrackingState.TRACK)
        self.assertIsNotNone(step.solve_result)
        assert step.solve_result is not None
        self.assertEqual(step.solve_result.found_count, 8)


if __name__ == "__main__":
    unittest.main()
