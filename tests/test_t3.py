"""Unit tests for Task T3 (LetterReader, Secondary Features, Word Search, Tolerant Search, Orientation)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.letter_reader import (
    LETTERS,
    CellPrediction,
    GridReadResult,
    LetterReader,
    count_enclosed_holes,
)
from ar_wordsearch.preprocessing import preprocess_frame
from ar_wordsearch.word_search import (
    search_word_exact,
    search_word_tolerant,
    search_words,
    solve_best_orientation,
    unrotate_cell,
)


def _make_mock_read(
    rows_str: list[str],
    confs: np.ndarray | None = None,
    top3_override: dict[tuple[int, int], tuple[tuple[str, float], ...]] | None = None,
    rotation_k: int = 0,
) -> GridReadResult:
    """Build a deterministic GridReadResult for testing search logic directly."""
    R = len(rows_str)
    C = len(rows_str[0])
    letters = [list(r) for r in rows_str]
    if confs is None:
        confs = np.full((R, C), 0.92, dtype=np.float32)

    top3_grid = []
    cells_grid = []
    for r in range(R):
        t3_row = []
        c_row = []
        for c in range(C):
            ch = letters[r][c]
            cf = float(confs[r, c])
            if top3_override and (r, c) in top3_override:
                t3 = top3_override[(r, c)]
                ch = t3[0][0]
                cf = t3[0][1]
                letters[r][c] = ch
                confs[r, c] = cf
            else:
                alt1 = "X" if ch != "X" else "Z"
                alt2 = "Y" if ch != "Y" else "W"
                t3 = ((ch, cf), (alt1, 0.25), (alt2, 0.20))
            t3_row.append(t3)
            c_row.append(CellPrediction(r, c, ch, cf, t3, 0, 0.75, True))
        top3_grid.append(t3_row)
        cells_grid.append(c_row)

    return GridReadResult(
        rows=R,
        cols=C,
        rotation_k=rotation_k,
        letters=letters,
        confidences=confs,
        top3=top3_grid,
        cells=cells_grid,
        mean_confidence=float(confs.mean()),
    )


def _render_grid_image(grid_rows: list[str], cell: int = 44, angle_deg: float = 0.0) -> np.ndarray:
    """Render a clean 1280x720 page with a known grid of capital letters."""
    R, C = len(grid_rows), len(grid_rows[0])
    gw, gh = C * cell, R * cell
    desk = np.full((720, 1280, 3), (120, 145, 175), dtype=np.uint8)
    pw, ph = gw + 120, gh + 160
    paper = np.full((ph, pw, 3), 242, dtype=np.uint8)
    gx0 = (pw - gw) // 2
    gy0 = (ph - gh) // 2

    cv2.rectangle(paper, (gx0, gy0), (gx0 + gw, gy0 + gh), (15, 15, 15), 4)
    scale = cell / 38.0 * 0.76
    thick = max(2, int(round(cell / 18.0)))
    for r in range(R):
        for c in range(C):
            ch = grid_rows[r][c]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
            px = gx0 + c * cell + (cell - tw) // 2
            py = gy0 + r * cell + (cell + th) // 2
            cv2.putText(
                paper, ch, (px, py), cv2.FONT_HERSHEY_DUPLEX, scale, (15, 15, 15), thick, cv2.LINE_AA
            )

    ox = (1280 - pw) // 2
    oy = (720 - ph) // 2
    desk[oy : oy + ph, ox : ox + pw] = paper

    if angle_deg != 0.0:
        if angle_deg == 90.0:
            rot_m = cv2.getRotationMatrix2D((640.0, 360.0), -90.0, 0.9)
        elif angle_deg == 180.0:
            rot_m = cv2.getRotationMatrix2D((640.0, 360.0), 180.0, 0.95)
        elif angle_deg == 270.0:
            rot_m = cv2.getRotationMatrix2D((640.0, 360.0), 90.0, 0.9)
        else:
            rot_m = cv2.getRotationMatrix2D((640.0, 360.0), angle_deg, 0.9)
        desk = cv2.warpAffine(desk, rot_m, (1280, 720), borderValue=(120, 145, 175))
    return desk


class TestT3LetterReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = LetterReader(use_secondary_features=True)

    def test_template_bank_has_at_least_4_fonts_and_all_letters(self) -> None:
        self.assertGreaterEqual(len(self.reader.font_names), 4)
        self.assertEqual(len(set(self.reader.font_names)), len(self.reader.font_names))
        for ch in LETTERS:
            self.assertGreaterEqual(len(self.reader._template_imgs[ch]), 4)

    def test_ncc_vectorization_matches_cv2_match_template(self) -> None:
        v0 = self.reader._template_vecs[0]
        v5 = self.reader._template_vecs[5]
        s = self.reader.template_size
        cv_ncc = float(
            cv2.matchTemplate(v0.reshape(s, s), v5.reshape(s, s), cv2.TM_CCOEFF_NORMED)[0, 0]
        )
        dot_ncc = float(v0 @ v5)
        self.assertAlmostEqual(dot_ncc, cv_ncc, places=5)

    def test_hole_counting_separates_B_O_I(self) -> None:
        for ch, expected_holes in [("B", 2), ("O", 1), ("D", 1), ("A", 1), ("I", 0), ("L", 0)]:
            im = np.zeros((80, 80), dtype=np.uint8)
            cv2.putText(im, ch, (14, 62), cv2.FONT_HERSHEY_DUPLEX, 1.8, 255, 3, cv2.LINE_AA)
            _, bw = cv2.threshold(im, 127, 255, cv2.THRESH_BINARY)
            ys, xs = np.where(bw > 0)
            crop = bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            self.assertEqual(count_enclosed_holes(crop), expected_holes, f"Wrong holes for {ch}")

    def test_read_cell_returns_top3_and_recognizes_clean_letters(self) -> None:
        for ch in ["A", "B", "D", "I", "L", "O", "Q", "R", "W", "Z"]:
            cell = np.full((64, 64), 240, dtype=np.uint8)
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, 1.35, 3)
            cv2.putText(
                cell,
                ch,
                ((64 - tw) // 2, (64 + th) // 2),
                cv2.FONT_HERSHEY_DUPLEX,
                1.35,
                15,
                3,
                cv2.LINE_AA,
            )
            pred = self.reader.read_cell(cell)
            self.assertTrue(pred.valid)
            self.assertEqual(len(pred.top3), 3)
            self.assertGreaterEqual(pred.top3[0][1], pred.top3[1][1])
            self.assertGreaterEqual(pred.top3[1][1], pred.top3[2][1])
            self.assertEqual(pred.letter, ch, f"Misread {ch} as {pred.letter} (top3={pred.top3})")


class TestT3WordSearch(unittest.TestCase):
    def test_exact_search_8_directions_repeats_intersections_and_palindrome(self) -> None:
        # 6x6 grid containing:
        # - CAT horizontally E at row 0 (0,0)-(0,2) AND vertically S at col 0 (0,0)-(2,0) [repeated + intersecting]
        # - DOG backwards W at row 1 (1,4)-(1,2)
        # - LEVEL palindrome diagonally SE at (0,1)->(4,5) [must appear ONCE, not twice!]
        # - SUN diagonally NW at (5,5)->(3,3)
        grid = [
            "CLXXXX",
            "AEXGOD",
            "TXVXUX",
            "XXXNXS",
            "XXXXUL",
            "XXXXXS",
        ]
        # Verify LEVEL at (0,1)=L, (1,2)=E? Let's place explicitly for clean test:
        arr = [list("XXXXXX") for _ in range(6)]
        # CAT E: (0,0),(0,1),(0,2)
        for i, ch in enumerate("CAT"):
            arr[0][i] = ch
        # CAT S: (0,0),(1,0),(2,0) — intersects at (0,0) and repeats CAT
        for i, ch in enumerate("CAT"):
            arr[i][0] = ch
        # DOG W: (5,4),(5,3),(5,2)
        for i, ch in enumerate("DOG"):
            arr[5][4 - i] = ch
        # LEVEL SE: (1,1),(2,2),(3,3),(4,4),(5,5) — palindrome!
        for i, ch in enumerate("LEVEL"):
            arr[1 + i][1 + i] = ch
        # BIN NE: (4,0),(3,1),(2,2)? (2,2) is E; put BIN NE at (5,0),(4,1),(3,2)
        for i, ch in enumerate("BIN"):
            arr[5 - i][i] = ch

        rr = _make_mock_read(["".join(r) for r in arr])

        cat_occs = search_word_exact("CAT", rr, 6, 6)
        self.assertEqual(len(cat_occs), 2)
        self.assertEqual({o.direction for o in cat_occs}, {"E", "S"})

        dog_occs = search_word_exact("DOG", rr, 6, 6)
        self.assertEqual(len(dog_occs), 1)
        self.assertEqual(dog_occs[0].direction, "W")

        bin_occs = search_word_exact("BIN", rr, 6, 6)
        self.assertEqual(len(bin_occs), 1)
        self.assertEqual(bin_occs[0].direction, "NE")

        # Palindrome must be deduplicated to 1 placement (not counted both SE and NW)
        pal_occs = search_word_exact("LEVEL", rr, 6, 6)
        self.assertEqual(len(pal_occs), 1)

    def test_tolerant_search_recovers_low_conf_error_and_rejects_absent_word(self) -> None:
        # True word CORNER is at row 0, but cell (0,1) 'O' was misread as 'Q' with close Top-2 'O'
        grid = [
            "CQRNER",
            "ABCDEF",
            "GHIJKL",
            "MNOPQS",
            "TUVWXY",
            "ZABCDE",
        ]
        overrides = {
            (0, 1): (("Q", 0.74), ("O", 0.71), ("D", 0.62)),
        }
        rr = _make_mock_read(grid, top3_override=overrides)

        res = search_words(["CORNER", "ROBOT"], rr, allow_tolerant=True)
        corner_m = next(m for m in res if m.word == "CORNER")
        robot_m = next(m for m in res if m.word == "ROBOT")

        self.assertTrue(corner_m.found)
        self.assertEqual(corner_m.match_type, "tolerant")
        self.assertEqual(len(corner_m.substitutions), 1)
        self.assertEqual(corner_m.substitutions[0].read_letter, "Q")
        self.assertEqual(corner_m.substitutions[0].used_letter, "O")

        # Absent word ROBOT must NOT be falsely declared found
        self.assertFalse(robot_m.found)
        self.assertEqual(robot_m.match_type, "not_found")

    def test_tolerant_search_refuses_high_confidence_mismatch(self) -> None:
        # Even if 'O' is 2nd candidate with low score 0.30 against high-conf 0.96 'X', reject!
        grid = ["CXRNER", "ABCDEF", "GHIJKL", "MNOPQS", "TUVWXY", "ZABCDE"]
        overrides = {(0, 1): (("X", 0.96), ("O", 0.30), ("Q", 0.25))}
        rr = _make_mock_read(grid, top3_override=overrides)
        self.assertEqual(search_word_tolerant("CORNER", rr, 6, 6), [])

    def test_unrotate_cell_roundtrip_all_4_rotations(self) -> None:
        R0, C0 = 8, 10
        for k in range(4):
            for r0 in (0, 3, R0 - 1):
                for c0 in (0, 4, C0 - 1):
                    if k == 0:
                        rr, cc = r0, c0
                    elif k == 1:
                        rr, cc = c0, R0 - 1 - r0
                    elif k == 2:
                        rr, cc = R0 - 1 - r0, C0 - 1 - c0
                    else:
                        rr, cc = C0 - 1 - c0, r0
                    self.assertEqual(unrotate_cell(rr, cc, R0, C0, k), (r0, c0))

    def test_orientation_solver_picks_true_rotation_by_words_found(self) -> None:
        # 8x8 grid filled with 180-deg-symmetric background letters (N, S, Z, H, O, I)
        # plus clear target words CAMERA, PIXEL, EDGE so orientation is decided by words!
        grid = [
            "CAMERANH",
            "NOSZHPIO",
            "ZHOINIXH",
            "SHONZEXZ",
            "NIZOHLEO",
            "OZHNSLNH",
            "EDGEHOZS",
            "HNSZOIHN",
        ]
        reader = LetterReader(use_secondary_features=True)
        for angle in (0.0, 180.0):
            img = _render_grid_image(grid, cell=48, angle_deg=angle)
            gres = detect_grid(preprocess_frame(img, max_width=640))
            self.assertIsNotNone(gres, f"T2 failed at angle {angle}")
            assert gres is not None
            sres = solve_best_orientation(
                gres, ["CAMERA", "EDGE", "ROBOT"], reader, allow_tolerant=True
            )
            found_map = {m.word: m.found for m in sres.matches}
            self.assertTrue(found_map["CAMERA"], f"CAMERA not found at angle {angle}")
            self.assertTrue(found_map["EDGE"], f"EDGE not found at angle {angle}")
            self.assertFalse(found_map["ROBOT"], f"ROBOT falsely found at angle {angle}")


if __name__ == "__main__":
    unittest.main()
