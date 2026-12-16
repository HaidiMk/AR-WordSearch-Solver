"""Unit tests for Task T2 (Grid Detection, Perspective Warp, GridMap, Rejection)."""

from __future__ import annotations

import string
import unittest

import cv2
import numpy as np

from ar_wordsearch.grid_detector import detect_grid, order_corners
from ar_wordsearch.grid_map import build_grid_map
from ar_wordsearch.preprocessing import preprocess_frame


def make_synthetic_page(
    rows: int = 10,
    cols: int = 10,
    angle_deg: float = 0.0,
    with_internal_lines: bool = False,
    with_outer_paper_border: bool = True,
    seed: int = 123,
) -> np.ndarray:
    """Render a 1280x720 desk scene with a printed word-search page inside it."""
    rng = np.random.default_rng(seed)
    desk = np.full((720, 1280, 3), (95, 130, 165), dtype=np.uint8)

    pw, ph = 560, 680
    paper = np.full((ph, pw, 3), 240, dtype=np.uint8)
    if with_outer_paper_border:
        cv2.rectangle(paper, (4, 4), (pw - 5, ph - 5), (60, 60, 60), 2)

    cv2.putText(paper, "WORD SEARCH", (145, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (20, 20, 20), 3)

    cell = int(min(440 // cols, 440 // rows))
    gw, gh = cell * cols, cell * rows
    gx0 = (pw - gw) // 2
    gy0 = 85

    cv2.rectangle(paper, (gx0, gy0), (gx0 + gw, gy0 + gh), (15, 15, 15), 4)

    if with_internal_lines:
        for r in range(1, rows):
            y = gy0 + r * cell
            cv2.line(paper, (gx0, y), (gx0 + gw, y), (70, 70, 70), 1)
        for c in range(1, cols):
            x = gx0 + c * cell
            cv2.line(paper, (x, gy0), (x, gy0 + gh), (70, 70, 70), 1)

    font_scale = cell / 38.0 * 0.72
    thick = max(1, int(round(cell / 22.0)))
    for r in range(rows):
        for c in range(cols):
            ch = string.ascii_uppercase[int(rng.integers(0, 26))]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            px = gx0 + c * cell + (cell - tw) // 2
            py = gy0 + r * cell + (cell + th) // 2
            cv2.putText(paper, ch, (px, py), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 15, 15), thick, cv2.LINE_AA)

    cv2.putText(paper, "FIND THESE WORDS", (gx0, gy0 + gh + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 25, 25), 2)
    cv2.putText(paper, "CAMERA   PIXEL   KERNEL", (gx0, gy0 + gh + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)

    ox = (1280 - pw) // 2
    oy = (720 - ph) // 2
    desk[oy : oy + ph, ox : ox + pw] = paper

    if angle_deg != 0.0:
        rot_m = cv2.getRotationMatrix2D((640.0, 360.0), angle_deg, 0.85)
        desk = cv2.warpAffine(desk, rot_m, (1280, 720), borderValue=(95, 130, 165))
    return desk


class TestT2(unittest.TestCase):
    def test_order_corners_is_clockwise_and_deterministic_at_45_deg(self) -> None:
        diamond = np.array([[100, 200], [0, 100], [200, 100], [100, 0]], dtype=np.float32)
        ordered = order_corners(diamond)
        x, y = ordered[:, 0], ordered[:, 1]
        signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        self.assertGreater(signed_area, 0.0)
        perm = diamond[[2, 0, 3, 1]]
        np.testing.assert_array_equal(ordered, order_corners(perm))

    def test_grid_map_neighbors_and_inverse_projection(self) -> None:
        H = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_inv = np.linalg.inv(H)
        gmap = build_grid_map(rows=8, cols=10, cell_size=50, H_inv=H_inv)

        self.assertEqual(len(gmap.get_neighbors(0, 0)), 3)
        self.assertEqual(len(gmap.get_neighbors(0, 5)), 5)
        self.assertEqual(len(gmap.get_neighbors(4, 5)), 8)
        self.assertIn((3, 4), gmap.get_neighbors(4, 5))

        ix, iy = gmap.cell(0, 0).image_center
        self.assertAlmostEqual(ix, 50.0, places=3)
        self.assertAlmostEqual(iy, 50.0, places=3)

    def test_detect_grid_picks_grid_over_outer_paper_and_counts_dims(self) -> None:
        for rows, cols, angle, lines in [
            (10, 10, 0.0, False),
            (12, 12, 25.0, False),
            (8, 8, -35.0, True),
            (10, 12, 12.0, False),
            (16, 16, 0.0, False),
        ]:
            frame = make_synthetic_page(
                rows=rows, cols=cols, angle_deg=angle, with_internal_lines=lines
            )
            res = detect_grid(preprocess_frame(frame))
            self.assertIsNotNone(res, f"Failed to detect {rows}x{cols} at {angle} deg")
            assert res is not None
            self.assertEqual((res.rows, res.cols), (rows, cols))
            self.assertEqual(res.warped_gray.shape, (rows * res.cell_size, cols * res.cell_size))
            np.testing.assert_allclose(res.H @ res.H_inv, np.eye(3), atol=1e-5)

    def test_rejection_on_empty_desk_and_text_page(self) -> None:
        rng = np.random.default_rng(7)
        desk = rng.integers(110, 145, (720, 1280, 3), dtype=np.uint8)
        self.assertIsNone(detect_grid(preprocess_frame(desk)))

        page = np.full((720, 1280, 3), 235, dtype=np.uint8)
        cv2.rectangle(page, (300, 80), (980, 640), (20, 20, 20), 4)
        lines_txt = [
            "Computer vision studies how computers",
            "gain understanding from digital images.",
            "This is a plain paragraph of text,",
            "not a regular word search puzzle grid.",
            "Words have variable lengths and spaces.",
        ]
        for i, txt in enumerate(lines_txt):
            cv2.putText(
                page, txt, (330, 150 + i * 75), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2
            )
        self.assertIsNone(detect_grid(preprocess_frame(page)))



    def test_detect_grid_handles_large_inner_white_padding(self) -> None:
        # 11x11 grid with wide inner white margin inside the black frame (like Nature sheet)
        rng = np.random.default_rng(99)
        frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
        pad = 36
        rows, cols, cell = 11, 11, 38
        gw, gh = cols * cell + 2 * pad, rows * cell + 2 * pad
        gx0 = (1280 - gw) // 2
        gy0 = (720 - gh) // 2
        cv2.rectangle(frame, (gx0, gy0), (gx0 + gw, gy0 + gh), (20, 20, 20), 4)
        for r in range(rows):
            for c in range(cols):
                ch = string.ascii_uppercase[int(rng.integers(0, 26))]
                (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, 0.72, 2)
                px = gx0 + pad + c * cell + (cell - tw) // 2
                py = gy0 + pad + r * cell + (cell + th) // 2
                cv2.putText(frame, ch, (px, py), cv2.FONT_HERSHEY_DUPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)

        res = detect_grid(preprocess_frame(frame))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual((res.rows, res.cols), (11, 11))
        # Cell (0, 0) center must align near the actual letter center (gx0 + pad + cell/2), NOT the empty corner!
        ix, iy = res.grid_map.cell(0, 0).image_center
        expected_x = gx0 + pad + cell * 0.5
        expected_y = gy0 + pad + cell * 0.5
        self.assertLess(abs(ix - expected_x), 8.0)
        self.assertLess(abs(iy - expected_y), 8.0)


if __name__ == "__main__":
    unittest.main()
