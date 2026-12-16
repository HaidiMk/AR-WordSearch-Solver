"""Unit tests for Task T1 (VideoSource, Preprocessing, StageTimer, FPSCounter)."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.preprocessing import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    add_uneven_illumination,
    apply_adaptive_threshold,
    apply_bilateral,
    apply_gaussian,
    apply_median,
    apply_otsu_threshold,
    apply_synthetic_motion_blur,
    compute_psnr,
    downscale_frame,
    estimate_blur_laplacian,
    preprocess_frame,
)
from ar_wordsearch.timer import FPSCounter, StageTimer
from ar_wordsearch.preprocessing import fit_frame_gray
from ar_wordsearch.video_source import VideoSource, fit_frame


class TestT1(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic sharp grid-like test image (720x1280)
        self.img = np.full((720, 1280, 3), 240, dtype=np.uint8)
        cv2.rectangle(self.img, (340, 100), (940, 620), (15, 15, 15), 6)
        cv2.putText(
            self.img, "CAMERA PIXEL", (400, 360), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (10, 10, 10), 4
        )
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)

    def test_downscale_preserves_mapping(self) -> None:
        small, sx, sy = downscale_frame(self.img, max_width=640)
        self.assertEqual(small.shape[1], 640)
        self.assertAlmostEqual(small.shape[1] * sx, 1280, places=3)
        self.assertAlmostEqual(small.shape[0] * sy, 720, places=3)

    def test_psnr_and_denoising_filters(self) -> None:
        self.assertTrue(np.isinf(compute_psnr(self.gray, self.gray)))
        noisy_sp = add_salt_pepper_noise(self.gray, amount=0.05, seed=7)
        psnr_noisy = compute_psnr(self.gray, noisy_sp)
        psnr_median = compute_psnr(self.gray, apply_median(noisy_sp, ksize=5))
        self.assertGreater(psnr_median, psnr_noisy)

        noisy_g = add_gaussian_noise(self.gray, sigma=20.0, seed=7)
        self.assertGreater(compute_psnr(self.gray, apply_gaussian(noisy_g, 5)), compute_psnr(self.gray, noisy_g))
        self.assertGreater(compute_psnr(self.gray, apply_bilateral(noisy_g)), compute_psnr(self.gray, noisy_g))

    def test_adaptive_beats_otsu_on_uneven_lighting(self) -> None:
        uneven = add_uneven_illumination(self.gray, min_factor=0.25, max_factor=1.0)
        ref = apply_otsu_threshold(self.gray, invert=True)
        otsu = apply_otsu_threshold(uneven, invert=True)
        adapt = apply_adaptive_threshold(uneven, block_size=21, c_val=10, invert=True)

        def iou(a: np.ndarray, b: np.ndarray) -> float:
            inter = np.logical_and(a > 0, b > 0).sum()
            union = np.logical_or(a > 0, b > 0).sum()
            return float(inter) / float(union) if union else 0.0

        self.assertGreater(iou(adapt, ref), iou(otsu, ref))

    def test_motion_blur_reduces_sharpness(self) -> None:
        sharp_var = estimate_blur_laplacian(self.gray)
        blurred = apply_synthetic_motion_blur(self.gray, kernel_size=15, angle=0.0)
        blur_var = estimate_blur_laplacian(blurred)
        self.assertLess(blur_var, sharp_var)

    def test_preprocess_frame_outputs(self) -> None:
        prep = preprocess_frame(self.img, max_width=640)
        self.assertEqual(prep.full_gray.shape, (720, 1280))
        self.assertEqual(prep.small_gray.shape[1], 640)
        self.assertEqual(prep.small_binary.shape, prep.small_gray.shape)

    def test_video_source_image_folder_and_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "01.png"
            p2 = Path(tmp) / "02.png"
            cv2.imwrite(str(p1), self.img)
            cv2.imwrite(str(p2), self.img)

            with VideoSource(tmp, mirror=True) as src:
                self.assertEqual(src.source_type, "image_folder")
                ok1, f1 = src.read()
                ok2, f2 = src.read()
                ok3, f3 = src.read()
                self.assertTrue(ok1 and ok2)
                self.assertFalse(ok3)
                self.assertIsNone(f3)
                self.assertEqual(f1.shape, self.img.shape)
                np.testing.assert_array_equal(f1, cv2.flip(self.img, 1))

    def test_frames_are_normalised_to_target_resolution(self) -> None:
        # A 1920x1080 image (like our snapshots) must come out as 1280x720 (project target).
        big = cv2.resize(self.img, (1920, 1080))
        with tempfile.TemporaryDirectory() as tmp:
            cv2.imwrite(str(Path(tmp) / "big.png"), big)
            with VideoSource(tmp, width=1280, height=720) as src:
                ok, frame = src.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape[:2], (720, 1280))

    def test_fit_frame_helpers_keep_size_when_matching(self) -> None:
        same = fit_frame(self.img, 1280, 720)
        self.assertIs(same, self.img)
        g = fit_frame_gray(self.gray, 640, 360)
        self.assertEqual(g.shape, (360, 640))

    def test_timer_and_fps(self) -> None:
        timer = StageTimer()
        timer.start("preprocess")
        time.sleep(0.005)
        ms = timer.stop("preprocess")
        self.assertGreater(ms, 0.0)
        self.assertIn("preprocess", timer.summary())

        fps = FPSCounter()
        fps.tick()
        time.sleep(0.01)
        fps.tick()
        self.assertGreater(fps.median_fps, 0.0)


if __name__ == "__main__":
    unittest.main()
