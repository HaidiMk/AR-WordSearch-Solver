"""Unit tests & 16x16 performance check for B2 (Free-Path Words / Wasla Style)."""

import unittest
import numpy as np
from b2.wasla import Trie, is_bent_path, search_raw_grid


EXAMPLE_1 = [
    list("ELSBKQGBCN"), list("NGCHCERNBS"), list("DHDUUSRBSS"), list("MBHEBRMNEJ"),
    list("CAMERAROEN"), list("PERDTESIJL"), list("IRVRTFDSSS"), list("XUILGLDIRW"),
    list("EXICSBTVGP"), list("LFVRRENROC"),
]


class TestB2(unittest.TestCase):
    def test_trie_and_bent_no_reuse(self):
        grid = [["C", "A", "Z"], ["E", "M", "Z"], ["R", "A", "Z"]]
        paths, _, _, _ = search_raw_grid(grid, ["CAMERA", "CACA"])
        self.assertGreaterEqual(len(paths["CAMERA"]), 1)
        self.assertTrue(is_bent_path(paths["CAMERA"][0]))
        self.assertEqual(len(set(paths["CAMERA"][0])), 6)
        self.assertEqual(len(paths["CACA"]), 0)

    def test_example_1_multipath_and_zero_fp(self):
        paths, ms, _, _ = search_raw_grid(EXAMPLE_1, ["CAMERA", "FILTER", "VISION", "NOISE", "DREAM", "ROBOT"])
        self.assertEqual(len(paths["CAMERA"]), 2)
        self.assertTrue(is_bent_path(paths["CAMERA"][0]))
        self.assertEqual(len(paths["FILTER"]), 2)
        self.assertEqual(len(paths["VISION"]), 2)
        self.assertGreaterEqual(len(paths["DREAM"]), 3)
        self.assertEqual(len(paths["ROBOT"]), 0)
        self.assertLess(ms, 15.0)

    def test_16x16_10_words_within_one_frame(self):
        rng = np.random.default_rng(42)
        grid = rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), size=(16, 16)).tolist()
        words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "OPTICAL", "TRACKER"]
        _, ms, _, pruned = search_raw_grid(grid, words)
        self.assertLess(ms, 33.3)
        self.assertGreater(pruned, 500)


if __name__ == "__main__":
    unittest.main()
