"""Interactive OpenCV Window Demos for Every T1 Requirement (for TA / Live Defense).

Each T1 requirement has its own clear command that opens a live OpenCV window:
  1) Filters comparison (Gaussian vs Median vs Bilateral + PSNR + Time):
     python experiments/t1_live_demo.py --demo filters --source snapshots
  2) Thresholding comparison (Otsu vs Adaptive under uneven lighting/shadow):
     python experiments/t1_live_demo.py --demo threshold --source snapshots
  3) Synthetic Motion Blur (with live trackbar for kernel size & angle):
     python experiments/t1_live_demo.py --demo motion_blur --source snapshots

Works seamlessly on snapshots folder, a single image, laptop webcam (0), or phone IP camera!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
    estimate_blur_laplacian,
    to_grayscale,
)
from ar_wordsearch.video_source import VideoSource


def _panel(gray_or_bgr: np.ndarray, title: str, subtitle: str, size=(480, 320), color=(0, 255, 160)) -> np.ndarray:
    if gray_or_bgr.ndim == 2:
        img = cv2.cvtColor(gray_or_bgr, cv2.COLOR_GRAY2BGR)
    else:
        img = gray_or_bgr.copy()
    img = cv2.resize(img, size)
    # Top banner
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (size[0], 56), (20, 24, 34), -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0.0, img)
    cv2.putText(img, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
    cv2.putText(img, subtitle, (10, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1)
    cv2.rectangle(img, (0, 0), (size[0] - 1, size[1] - 1), (80, 90, 110), 2)
    return img


def _window_closed(win: str) -> bool:
    try:
        return cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def _timed(fn, img: np.ndarray):
    t0 = time.perf_counter()
    out = fn(img)
    ms = (time.perf_counter() - t0) * 1000.0
    return out, ms


def run_filters_demo(src: VideoSource) -> None:
    win = "T1 Demo 1: Gaussian vs Median vs Bilateral  ([n] Switch Noise | [Space] Next | [q] Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    noise_mode = "gaussian"  # or "salt_pepper"
    is_static = src.source_type in ("image_folder", "image_file")

    ok, frame = src.read()
    if not ok or frame is None:
        return

    while True:
        if not is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

        gray = to_grayscale(frame)
        # Resize to 640px wide for smooth real-time comparison
        scale = 640.0 / max(1, gray.shape[1])
        gray_s = cv2.resize(gray, (640, max(1, int(gray.shape[0] * scale))))

        if noise_mode == "gaussian":
            noisy = add_gaussian_noise(gray_s, sigma=20.0, seed=42)
            noise_tag = "Gaussian Noise (sigma=20)"
        else:
            noisy = add_salt_pepper_noise(gray_s, amount=0.04, seed=42)
            noise_tag = "Salt & Pepper (4%)"

        g_out, g_ms = _timed(lambda x: apply_gaussian(x, 5), noisy)
        m_out, m_ms = _timed(lambda x: apply_median(x, 5), noisy)
        b_out, b_ms = _timed(lambda x: apply_bilateral(x, 9, 75, 75), noisy)

        p_n = _panel(noisy, f"Noisy: {noise_tag}", f"PSNR = {compute_psnr(gray_s, noisy):.2f} dB | Baseline", color=(100, 180, 255))
        p_g = _panel(g_out, "Gaussian Filter (5x5)", f"PSNR = {compute_psnr(gray_s, g_out):.2f} dB | {g_ms:.2f} ms", color=(100, 255, 140))
        p_m = _panel(m_out, "Median Filter (5x5)", f"PSNR = {compute_psnr(gray_s, m_out):.2f} dB | {m_ms:.2f} ms", color=(0, 230, 255))
        p_b = _panel(b_out, "Bilateral Filter (d=9)", f"PSNR = {compute_psnr(gray_s, b_out):.2f} dB | {b_ms:.2f} ms", color=(180, 140, 255))

        grid = np.vstack([np.hstack([p_n, p_g]), np.hstack([p_m, p_b])])
        cv2.imshow(win, grid)

        key = cv2.waitKey(30 if is_static else 1) & 0xFF
        if _window_closed(win):
            break
        if key in (ord("q"), 27):
            break
        elif key == ord("n"):
            noise_mode = "salt_pepper" if noise_mode == "gaussian" else "gaussian"
        elif key == ord(" ") and is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

    cv2.destroyAllWindows()


def run_threshold_demo(src: VideoSource) -> None:
    win = "T1 Demo 2: Otsu vs Adaptive Threshold  ([s] Toggle Shadow | [Space] Next | [q] Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    add_shadow = True
    is_static = src.source_type in ("image_folder", "image_file")

    ok, frame = src.read()
    if not ok or frame is None:
        return

    while True:
        if not is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

        gray = to_grayscale(frame)
        scale = 640.0 / max(1, gray.shape[1])
        gray_s = cv2.resize(gray, (640, max(1, int(gray.shape[0] * scale))))

        inp = add_uneven_illumination(gray_s, 0.30, 1.05) if add_shadow else gray_s

        otsu, o_ms = _timed(lambda x: apply_otsu_threshold(x, invert=True), inp)
        adapt, a_ms = _timed(lambda x: apply_adaptive_threshold(x, block_size=21, c_val=10, invert=True), inp)

        p_in = _panel(inp, "Input Grayscale", "Uneven Shadow: ON" if add_shadow else "Uneven Shadow: OFF", size=(420, 320), color=(255, 220, 100))
        p_ot = _panel(otsu, "Otsu Threshold (Global)", f"FG (ink share)={(otsu>0).mean()*100:.1f}% | {o_ms:.2f}ms", size=(420, 320), color=(80, 100, 255))
        p_ad = _panel(adapt, "Adaptive Gaussian (Local)", f"FG (ink share)={(adapt>0).mean()*100:.1f}% | {a_ms:.2f}ms", size=(420, 320), color=(100, 255, 140))

        cv2.imshow(win, np.hstack([p_in, p_ot, p_ad]))

        key = cv2.waitKey(30 if is_static else 1) & 0xFF
        if _window_closed(win):
            break
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            add_shadow = not add_shadow
        elif key == ord(" ") and is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

    cv2.destroyAllWindows()


def run_motion_blur_demo(src: VideoSource) -> None:
    win = "T1 Demo 3: Synthetic Motion Blur  (Drag Sliders | [Space] Next | [q] Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Kernel Size", win, 9, 25, lambda _: None)
    cv2.createTrackbar("Angle (deg)", win, 15, 180, lambda _: None)
    is_static = src.source_type in ("image_folder", "image_file")

    ok, frame = src.read()
    if not ok or frame is None:
        return

    while True:
        if not is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

        gray = to_grayscale(frame)
        scale = 640.0 / max(1, gray.shape[1])
        gray_s = cv2.resize(gray, (640, max(1, int(gray.shape[0] * scale))))

        k_raw = cv2.getTrackbarPos("Kernel Size", win)
        angle = float(cv2.getTrackbarPos("Angle (deg)", win))

        if k_raw < 3:
            blurred = gray_s.copy()
            k_used = 0
            psnr_txt = "INF (Original)"
        else:
            k_used = k_raw if k_raw % 2 == 1 else k_raw + 1
            blurred = apply_synthetic_motion_blur(gray_s, kernel_size=k_used, angle=angle)
            psnr_txt = f"{compute_psnr(gray_s, blurred):.2f} dB"

        lap_orig = estimate_blur_laplacian(gray_s)
        lap_blur = estimate_blur_laplacian(blurred)

        p1 = _panel(gray_s, "Original Sharp Frame", f"Laplacian Sharpness = {lap_orig:.1f}", size=(520, 380), color=(100, 255, 140))
        p2 = _panel(blurred, f"Motion Blur (k={k_used}, angle={int(angle)} deg)", f"PSNR = {psnr_txt} | Sharpness = {lap_blur:.1f}", size=(520, 380), color=(80, 140, 255))

        cv2.imshow(win, np.hstack([p1, p2]))

        key = cv2.waitKey(30 if is_static else 1) & 0xFF
        if _window_closed(win):
            break
        if key in (ord("q"), 27):
            break
        elif key == ord(" ") and is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

    cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive OpenCV Window Demos for T1")
    parser.add_argument(
        "--demo",
        required=True,
        choices=["filters", "threshold", "motion_blur"],
        help="Which T1 requirement to demonstrate live in an OpenCV window.",
    )
    parser.add_argument(
        "--source",
        default="snapshots",
        help="snapshots folder, image path, webcam (0), or phone IP camera URL.",
    )
    args = parser.parse_args()

    with VideoSource(args.source, loop=True) as src:
        if args.demo == "filters":
            run_filters_demo(src)
        elif args.demo == "threshold":
            run_threshold_demo(src)
        elif args.demo == "motion_blur":
            run_motion_blur_demo(src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())