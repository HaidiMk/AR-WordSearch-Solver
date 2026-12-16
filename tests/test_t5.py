"""Unit tests for Task T5 (Cached AR Overlay, Inverse Homography Projection, Occlusion Masking, Mirror & Integration)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.ar_overlay import (
    AROverlayProjector,
    compute_corner_reprojection_error,
    compute_roundtrip_reprojection_error,
)
from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.letter_reader import LetterReader
from ar_wordsearch.preprocessing import add_uneven_illumination, preprocess_frame
from ar_wordsearch.tracker import TrackerConfig, TrackingState, WordSearchTracker
from ar_wordsearch.video_source import VideoSource
from ar_wordsearch.word_search import (
    draw_word_status_bar,
    solve_best_orientation,
)
from tests.test_t4 import SAMPLE_GRID, SAMPLE_WORDS, _render_puzzle_frame


class TestT5ARProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = LetterReader(use_secondary_features=True)

    def test_overlay_canvas_cached_and_only_rebuilt_when_results_change(self) -> None:
        frame, _, _ = _render_puzzle_frame(SAMPLE_GRID)
        prep = preprocess_frame(frame, max_width=640)
        gres = detect_grid(prep)
        self.assertIsNotNone(gres)
        assert gres is not None
        sres = solve_best_orientation(gres, SAMPLE_WORDS, self.reader)

        projector = AROverlayProjector(enable_occlusion_mask=False)
        vis1, st1 = projector.project(frame, gres, sres, prep=prep)
        self.assertTrue(st1.canvas_rebuilt)
        self.assertEqual(st1.canvas_rebuild_count, 1)
        self.assertIsNotNone(projector.cached_canvas)
        assert projector.cached_canvas is not None
        self.assertEqual(
            projector.cached_canvas.shape,
            (gres.rows * gres.cell_size, gres.cols * gres.cell_size, 4),
        )

        # Projecting 10 more times with the same results must NOT rebuild the canvas
        for _ in range(10):
            _, st_n = projector.project(frame, gres, sres, prep=prep)
            self.assertFalse(st_n.canvas_rebuilt)
            self.assertEqual(st_n.canvas_rebuild_count, 1)

        # Changing the word list / results MUST trigger exactly one rebuild
        sres_sub = solve_best_orientation(gres, ["CAMERA", "PIXEL"], self.reader)
        _, st_new = projector.project(frame, gres, sres_sub, prep=prep)
        self.assertTrue(st_new.canvas_rebuilt)
        self.assertEqual(st_new.canvas_rebuild_count, 2)

    def test_inverse_homography_projection_and_reprojection_error_on_tilted_board(self) -> None:
        # Render rotated & slightly scaled board
        frame, _, _ = _render_puzzle_frame(SAMPLE_GRID, dx=25.0, dy=-15.0, angle_deg=24.0, scale=0.92)
        prep = preprocess_frame(frame, max_width=640)
        gres = detect_grid(prep)
        self.assertIsNotNone(gres)
        assert gres is not None

        # Round-trip reprojection error at the 4 corners must be tiny (< 1e-3 px)
        rt_err = compute_roundtrip_reprojection_error(gres.H, gres.H_inv, gres.corners)
        self.assertLess(rt_err, 1e-3)

        # Projected inner corners must match H_inv transform with zero discrepancy
        dst_w = np.array(
            [[0, 0], [gres.cols * gres.cell_size, 0], [gres.cols * gres.cell_size, gres.rows * gres.cell_size], [0, gres.rows * gres.cell_size]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        gt_inner = cv2.perspectiveTransform(dst_w, gres.H_inv).reshape(4, 2)
        mean_err, per_c = compute_corner_reprojection_error(
            gres.H_inv, gres.rows, gres.cols, gres.cell_size, gt_inner
        )
        self.assertLess(mean_err, 1e-3)
        self.assertEqual(per_c.shape, (4,))

        # Projected overlay must visibly colorize word cells in the live frame
        sres = solve_best_orientation(gres, SAMPLE_WORDS, self.reader)
        projector = AROverlayProjector(enable_occlusion_mask=False)
        vis, _ = projector.project(frame, gres, sres, prep=prep)

        # Check center of word "CAMERA" (row 0, cols 0..5) changed color from neutral white/black paper
        cam = next(m for m in sres.matches if m.word == "CAMERA")
        self.assertTrue(cam.found)
        r0, c0 = cam.orig_cells[2]
        px, py = gres.grid_map.cell(r0, c0).image_center
        diff = np.abs(vis[int(py), int(px)].astype(np.float32) - frame[int(py), int(px)].astype(np.float32)).sum()
        self.assertGreater(diff, 25.0)

    def test_occlusion_mask_stops_lines_over_hand_and_pen_but_ignores_shadow(self) -> None:
        # 1) Lock & read clean board via T4 tracker
        tracker = WordSearchTracker(
            words=SAMPLE_WORDS,
            reader=self.reader,
            config=TrackerConfig(lock_confirm_frames=2, read_vote_frames=2),
        )
        clean_frame, gt_corners, _ = _render_puzzle_frame(SAMPLE_GRID)
        for _ in range(4):
            step = tracker.update(preprocess_frame(clean_frame, max_width=640))
        self.assertEqual(step.state, TrackingState.TRACK)
        assert step.grid_result is not None and step.solve_result is not None

        projector = AROverlayProjector(enable_occlusion_mask=True)
        # First projection caches the clean reference board
        _, st_clean = projector.project(
            clean_frame, step.grid_result, step.solve_result, prep=preprocess_frame(clean_frame, max_width=640)
        )
        self.assertLess(st_clean.occluded_fraction, 0.01)

        # 2) Add a realistic skin-colored hand covering right side of the grid (over word cells!)
        hand_frame = clean_frame.copy()
        x0, y0 = gt_corners[0]
        x1, y1 = gt_corners[2]
        cx = int(round(x0 + (x1 - x0) * 0.78))
        cy = int(round(y0 + (y1 - y0) * 0.50))
        hand_mask = np.zeros(hand_frame.shape[:2], dtype=np.uint8)
        cv2.ellipse(hand_frame, (cx, cy), (55, 115), 0, 0, 360, (132, 165, 215), -1)
        cv2.ellipse(hand_mask, (cx, cy), (55, 115), 0, 0, 360, 255, -1)

        prep_hand = preprocess_frame(hand_frame, max_width=640)
        step_hand = tracker.update(prep_hand)
        self.assertEqual(step_hand.state, TrackingState.TRACK)

        # Project WITH occlusion mask OFF vs ON
        projector.enable_occlusion_mask = False
        vis_no_occ, _ = projector.project(hand_frame, step_hand.grid_result, step_hand.solve_result, prep=prep_hand)
        projector.enable_occlusion_mask = True
        vis_with_occ, st_occ = projector.project(hand_frame, step_hand.grid_result, step_hand.solve_result, prep=prep_hand)

        self.assertTrue(st_occ.occlusion_applied)
        self.assertGreater(st_occ.occluded_fraction, 0.10)

        # Inside the hand interior, overlay tint should be strongly suppressed compared to no-occlusion mode!
        inner_hand = cv2.erode(hand_mask, np.ones((15, 15), dtype=np.uint8)) > 0
        tint_without = float(np.abs(vis_no_occ[inner_hand].astype(np.float32) - hand_frame[inner_hand].astype(np.float32)).mean())
        tint_with = float(np.abs(vis_with_occ[inner_hand].astype(np.float32) - hand_frame[inner_hand].astype(np.float32)).mean())
        self.assertGreater(tint_without, 5.0)
        self.assertLess(tint_with, tint_without * 0.15)

        # 3) Uneven diagonal shadow (no hand) must NOT falsely mask the board!
        shadow_frame = np.stack(
            [add_uneven_illumination(clean_frame[:, :, c], 0.45, 1.0) for c in range(3)], axis=2
        )
        prep_sh = preprocess_frame(shadow_frame, max_width=640)
        _, st_sh = projector.project(shadow_frame, step.grid_result, step.solve_result, prep=prep_sh)
        self.assertLess(st_sh.occluded_fraction, 0.02)

    def test_mirror_option_corrects_mirrored_webcam_and_projects_cleanly(self) -> None:
        # Simulate a mirrored webcam by horizontally flipping a normal puzzle image
        normal_frame, _, _ = _render_puzzle_frame(SAMPLE_GRID)
        mirrored_cam_frame = cv2.flip(normal_frame, 1)

        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "mirrored_cam.png"
            cv2.imwrite(str(img_path), mirrored_cam_frame)

            with VideoSource(source=img_path, width=1280, height=720, mirror=True) as src:
                ok, frame = src.read()
                self.assertTrue(ok and frame is not None)
                assert frame is not None

        prep = preprocess_frame(frame, max_width=640)
        gres = detect_grid(prep)
        self.assertIsNotNone(gres)
        assert gres is not None
        sres = solve_best_orientation(gres, SAMPLE_WORDS, self.reader)
        self.assertEqual(sres.found_count, 8)

        projector = AROverlayProjector(enable_occlusion_mask=False)
        vis, st = projector.project(frame, gres, sres, prep=prep)
        self.assertEqual(vis.shape, frame.shape)
        self.assertEqual(st.canvas_rebuild_count, 1)

    def test_status_bar_draws_directly_on_frame(self) -> None:
        frame, _, _ = _render_puzzle_frame(SAMPLE_GRID)
        prep = preprocess_frame(frame, max_width=640)
        gres = detect_grid(prep)
        assert gres is not None
        sres = solve_best_orientation(gres, SAMPLE_WORDS, self.reader)
        vis = draw_word_status_bar(frame, SAMPLE_WORDS, sres)
        self.assertEqual(vis.shape, frame.shape)
        # Bottom 56px bar must differ from original frame
        bar_diff = float(np.abs(vis[-56:].astype(np.float32) - frame[-56:].astype(np.float32)).mean())
        self.assertGreater(bar_diff, 15.0)


if __name__ == "__main__":
    unittest.main()
