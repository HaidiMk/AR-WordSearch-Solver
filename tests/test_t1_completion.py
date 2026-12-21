"""Tests for the T1 completion work: performance, readability, snapshot metadata, pipeline."""

from __future__ import annotations

import csv
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.perf import PerfRecorder, median_fps, median_windowed_fps, percentile, verdict, windowed_fps
from ar_wordsearch.preprocessing import add_gaussian_noise, apply_gaussian, preprocess_frame
from ar_wordsearch.readability import evaluate_readability, make_reference_sheet, stroke_and_contrast
from ar_wordsearch.timer import FPSCounter

EXP_DIR = Path(__file__).resolve().parent.parent / "experiments"


def _load_experiment(name: str):
    task = name.split("_")[0]
    for candidate in (f"experiments.{task}.{name}", f"experiments.{name}", name):
        try:
            return importlib.import_module(candidate)
        except ModuleNotFoundError:
            continue
    return importlib.import_module(name)


class TestPerf(unittest.TestCase):
    def test_median_fps_uses_median_not_mean(self) -> None:
        # intervals: 9 frames at 10 ms (100 fps) + 1 stall of 1 s (1 fps)
        intervals = [0.01] * 9 + [1.0]
        self.assertAlmostEqual(median_fps(intervals), 100.0, places=6)
        mean_fps = len(intervals) / sum(intervals)
        self.assertLess(mean_fps, 20.0)          # the mean is dominated by the stall
        self.assertGreater(median_fps(intervals), 90.0)

    def test_windowed_median_is_robust_to_bursty_cameras(self) -> None:
        # 25 fps camera delivering in bursts: 4 frames instantly (1 ms apart), then a 0.16 s wait
        burst = ([0.001] * 3 + [0.157]) * 20            # 80 frames, ~12.5 s
        per_frame = median_fps(burst)
        win = median_windowed_fps(burst)
        self.assertGreater(per_frame, 500)              # absurd for a 25 fps camera
        self.assertAlmostEqual(win, 25.0, delta=3.0)    # windowed matches real throughput
        self.assertEqual(windowed_fps([0.5]), [])       # partial window dropped
        self.assertEqual(windowed_fps([0.25] * 9), [4.0, 4.0])

    def test_fps_counter_windowed_property(self) -> None:
        import ar_wordsearch.timer as tm
        c = FPSCounter()
        times = [i * 0.1 for i in range(41)]            # 10 fps for 4 s
        it = iter(times)
        orig = tm.time.perf_counter
        tm.time.perf_counter = lambda: next(it)
        try:
            for _ in times:
                c.tick()
        finally:
            tm.time.perf_counter = orig
        self.assertAlmostEqual(c.windowed_median_fps, 10.0, delta=1.0)

    def test_median_fps_matches_fps_counter_definition(self) -> None:
        c = FPSCounter()
        t = [0.0, 0.1, 0.2, 0.4, 0.5]            # intervals .1 .1 .2 .1 -> fps 10 10 5 10
        import ar_wordsearch.timer as tm
        orig = tm.time.perf_counter
        it = iter(t)
        tm.time.perf_counter = lambda: next(it)
        try:
            for _ in t:
                c.tick()
        finally:
            tm.time.perf_counter = orig
        self.assertAlmostEqual(c.median_fps, median_fps([0.1, 0.1, 0.2, 0.1]), places=6)

    def test_recorder_discards_warmup_and_separates_capture_from_process(self) -> None:
        rec = PerfRecorder(warmup=3)
        now = 100.0
        for i in range(13):
            now += 0.05
            rec.add(capture_ms=30.0, process_ms=5.0, now=now)
        s = rec.summary()
        self.assertEqual(s["frames_measured"], 10)           # 13 - 3 warm-up
        self.assertEqual(s["capture_ms_median"], 30.0)
        self.assertEqual(s["process_ms_median"], 5.0)
        self.assertEqual(s["total_ms_median"], 35.0)
        self.assertAlmostEqual(s["median_fps"], 20.0, delta=2.0)
        self.assertAlmostEqual(s["median_fps_per_frame"], 20.0, places=1)
        self.assertAlmostEqual(s["process_only_fps_median"], 200.0, places=1)

    def test_percentile_and_verdict(self) -> None:
        self.assertEqual(percentile([1, 2, 3, 4, 5], 50), 3)
        self.assertEqual(percentile([], 50), 0.0)
        v = verdict(14.9, "camera")
        self.assertEqual(v["result_on_this_source"], "FAIL")
        self.assertEqual(v["live_camera_verified"], "YES")
        v = verdict(15.0, "video_file")
        self.assertEqual(v["result_on_this_source"], "PASS")
        self.assertEqual(v["live_camera_verified"], "NO")        # a file never verifies the live camera
        self.assertIn("UNVERIFIED", v["scope"])

    def test_performance_script_writes_csv_and_json(self) -> None:
        mod = _load_experiment("t1_performance")
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "imgs"
            folder.mkdir()
            for i in range(3):
                img = np.full((480, 640, 3), 200, np.uint8)
                cv2.putText(img, str(i), (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 0), 5)
                cv2.imwrite(str(folder / f"{i}.png"), img)
            out = Path(d) / "out"
            argv = sys.argv
            sys.argv = ["t1_performance.py", "--source", str(folder), "--frames", "20",
                        "--warmup", "2", "--loop", "--tag", "unit", "--out-dir", str(out)]
            try:
                self.assertEqual(mod.main(), 0)
            finally:
                sys.argv = argv
            data = json.loads((out / "t1_performance.json").read_text(encoding="utf-8"))
            self.assertEqual(data["latest"]["stats"]["frames_measured"], 20)
            self.assertEqual(data["latest"]["input"]["target_size"], [1280, 720])
            self.assertEqual(data["latest"]["verdict"]["live_camera_verified"], "NO")
            with (out / "t1_performance.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertIn("median_fps", rows[0])
            self.assertTrue((out / "t1_performance_frames_unit.csv").exists())

    def test_performance_script_reports_unavailable_source(self) -> None:
        mod = _load_experiment("t1_performance")
        with tempfile.TemporaryDirectory() as d:
            argv = sys.argv
            sys.argv = ["t1_performance.py", "--source", str(Path(d) / "missing.mp4"), "--out-dir", d]
            try:
                self.assertEqual(mod.main(), 2)
            finally:
                sys.argv = argv
            self.assertFalse((Path(d) / "t1_performance.json").exists())   # nothing fabricated


class TestReadability(unittest.TestCase):
    def test_reference_sheet_is_deterministic_and_known(self) -> None:
        a = make_reference_sheet(8, "simplex")
        b = make_reference_sheet(8, "simplex")
        self.assertTrue(np.array_equal(a.image, b.image))
        self.assertEqual(a.letters, b.letters)
        self.assertEqual(len(a.letters), 8)
        self.assertTrue(all(len(r) == 8 and all(c.isupper() and len(c) == 1 for c in r) for r in a.letters))

    def test_clean_image_scores_perfect(self) -> None:
        s = make_reference_sheet(8, "simplex")
        m = evaluate_readability(s, s.image)
        self.assertEqual(m["segmentation_rate"], 1.0)
        self.assertEqual(m["mean_mask_iou"], 1.0)
        self.assertEqual(m["hole_preservation_rate"], 1.0)
        self.assertEqual(m["spurious_components_per_100_cells"], 0.0)

    def test_heavy_noise_hurts_and_gaussian_filter_recovers(self) -> None:
        s = make_reference_sheet(10, "simplex", thickness=1)
        noisy = add_gaussian_noise(s.image, 40.0, seed=42)
        raw = evaluate_readability(s, noisy)
        filt = evaluate_readability(s, apply_gaussian(noisy, 5))
        self.assertLess(raw["segmentation_rate"], 0.9)
        self.assertGreater(filt["segmentation_rate"], raw["segmentation_rate"])
        self.assertGreater(raw["spurious_components_per_100_cells"], filt["spurious_components_per_100_cells"])

    def test_blank_image_is_not_readable(self) -> None:
        s = make_reference_sheet(8, "simplex")
        m = evaluate_readability(s, np.full_like(s.image, 235))
        self.assertEqual(m["segmentation_rate"], 0.0)

    def test_shape_mismatch_rejected_and_quality_description(self) -> None:
        s = make_reference_sheet(8, "simplex")
        with self.assertRaises(ValueError):
            evaluate_readability(s, s.image[:100])
        q = stroke_and_contrast(s)
        self.assertGreater(q["letter_height_px"], 10)
        self.assertGreater(q["contrast_levels"], 100)

    def test_readability_experiment_helpers_aggregate(self) -> None:
        mod = _load_experiment("t1_readability")
        rows = [
            {"noise": "n", "filter": "f", "threshold": "otsu", "psnr_db": 20.0, "median_time_ms": 1.0,
             "segmentation_rate": 0.5, "mean_mask_iou": 0.6, "hole_preservation_rate": 1.0,
             "spurious_components_per_100_cells": 2.0},
            {"noise": "n", "filter": "f", "threshold": "otsu", "psnr_db": 30.0, "median_time_ms": 3.0,
             "segmentation_rate": 1.0, "mean_mask_iou": 0.8, "hole_preservation_rate": 0.5,
             "spurious_components_per_100_cells": 0.0},
        ]
        a = mod.aggregate(rows)[0]
        self.assertEqual(a["mean_psnr_db"], 25.0)
        self.assertEqual(a["mean_segmentation_rate"], 0.75)
        self.assertEqual(a["min_segmentation_rate"], 0.5)


class TestPreprocessConsistency(unittest.TestCase):
    def test_full_frame_and_scale_factors_preserved(self) -> None:
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        original = frame.copy()
        p = preprocess_frame(frame, max_width=640)
        self.assertTrue(np.array_equal(p.full_bgr, original))              # full-res frame kept
        self.assertEqual(p.full_gray.shape, (720, 1280))                    # full-res gray for letter reading
        self.assertEqual(p.small_gray.shape, (360, 640))                    # downscaled for detection
        self.assertAlmostEqual(p.small_gray.shape[1] * p.scale_x, 1280, delta=1)
        self.assertAlmostEqual(p.small_gray.shape[0] * p.scale_y, 720, delta=1)
        self.assertTrue(set(np.unique(p.small_binary).tolist()) <= {0, 255})

    def test_preprocess_is_deterministic_and_does_not_mutate_input(self) -> None:
        frame = np.full((720, 1280, 3), 180, np.uint8)
        cv2.rectangle(frame, (300, 100), (900, 600), (10, 10, 10), 5)
        before = frame.copy()
        a = preprocess_frame(frame)
        b = preprocess_frame(frame)
        self.assertTrue(np.array_equal(frame, before))
        self.assertTrue(np.array_equal(a.small_binary, b.small_binary))
        self.assertEqual(a.full_gray.shape, (720, 1280))


if __name__ == "__main__":
    unittest.main()
