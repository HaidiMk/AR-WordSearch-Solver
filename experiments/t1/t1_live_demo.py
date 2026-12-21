"""Interactive OpenCV Window Demos for Every T1 Requirement (for TA / Live Defense).

Each T1 requirement has its own clear command that opens a large, crisp OpenCV window:
  1) Live T1 Pipeline (1280x720 -> 640x360 Downscale -> Gaussian -> Adaptive + FPS + Snapshot):
     python experiments/t1_live_demo.py --demo pipeline --source snapshots
  2) Filters comparison (Gaussian vs Median vs Bilateral + PSNR + Time):
     python experiments/t1_live_demo.py --demo filters --source snapshots
  3) Thresholding comparison (Otsu vs Adaptive under uneven lighting/shadow):
     python experiments/t1_live_demo.py --demo threshold --source snapshots
  4) Synthetic Motion Blur (with live trackbar for kernel size & angle):
     python experiments/t1_live_demo.py --demo motion_blur --source snapshots

Works seamlessly on snapshots folder, a single image, laptop webcam (0), or phone IP camera!
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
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
    preprocess_frame,
    to_grayscale,
)
from ar_wordsearch.timer import FPSCounter
from ar_wordsearch.video_source import VideoSource


def _panel(
    gray_or_bgr: np.ndarray,
    title: str,
    subtitle: str,
    size: tuple[int, int] = (640, 400),
    color: tuple[int, int, int] = (100, 255, 160),
) -> np.ndarray:
    """Render a large, high-contrast panel with big readable title & metrics (PSNR, ms, etc.)."""
    if gray_or_bgr.ndim == 2:
        img = cv2.cvtColor(gray_or_bgr, cv2.COLOR_GRAY2BGR)
    else:
        img = gray_or_bgr.copy()
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    bar_h = 84
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (size[0], bar_h), (18, 22, 32), -1)
    cv2.addWeighted(overlay, 0.82, img, 0.18, 0.0, img)

    # Large, bold anti-aliased fonts so PSNR, timing, and labels are clearly readable
    cv2.putText(img, title, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.82, color, 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (size[0] - 1, size[1] - 1), (90, 105, 130), 2)
    return img


def _add_footer_bar(grid_img: np.ndarray, text: str) -> np.ndarray:
    """Attach a clear bottom control bar so keys are always visible during defense."""
    h, w = grid_img.shape[:2]
    bar = np.full((44, w, 3), (22, 26, 36), dtype=np.uint8)
    cv2.putText(bar, text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (185, 220, 255), 2, cv2.LINE_AA)
    return np.vstack([grid_img, bar])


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


def _save_snap(frame: np.ndarray, out_dir: Path, count: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = out_dir / f"t1_demo_snap_{ts}_{count:02d}.png"
    cv2.imwrite(str(p), frame)
    print(f"[Saved T1 Snapshot] -> {p}")
    return p


def run_pipeline_demo(src: VideoSource, snap_dir: Path) -> None:
    """Demo 0: Live T1 Dual-Resolution Pipeline + FPS Counter + Snapshot Capture."""
    win = "T1 Live Pipeline (1280x720 -> 640x360 -> Gaussian -> Adaptive)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    fps_counter = FPSCounter(window_size=30)
    is_static = src.source_type in ("image_folder", "image_file")
    paused = False
    snap_count = 0

    ok, frame = src.read()
    if not ok or frame is None:
        return

    while True:
        if not paused and not is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

        t0 = time.perf_counter()
        prep = preprocess_frame(frame, max_width=640)
        proc_ms = (time.perf_counter() - t0) * 1000.0
        fps_counter.tick()

        denoised = apply_gaussian(prep.small_gray, 5)
        ink_pct = float((prep.small_binary > 0).mean()) * 100.0

        p1 = _panel(
            prep.full_bgr,
            f"1. Full Input ({prep.full_gray.shape[1]}x{prep.full_gray.shape[0]})",
            f"Median FPS: {fps_counter.windowed_median_fps:.1f} | Source: {src.source_type}",
            color=(100, 255, 160),
        )
        p2 = _panel(
            prep.small_gray,
            f"2. Downscaled Gray ({prep.small_gray.shape[1]}x{prep.small_gray.shape[0]})",
            f"Laplacian Sharpness = {prep.blur_score:.1f}",
            color=(100, 220, 255),
        )
        p3 = _panel(
            denoised,
            "3. Gaussian Denoised (5x5)",
            f"Total T1 Preprocess = {proc_ms:.2f} ms",
            color=(255, 220, 100),
        )
        p4 = _panel(
            prep.small_binary,
            "4. Adaptive Binary (block=21, C=10)",
            f"Foreground Ink = {ink_pct:.2f}% | Snaps: {snap_count}",
            color=(180, 150, 255),
        )

        grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
        grid = _add_footer_bar(
            grid,
            "[s] Save Snapshot   [p] Pause/Resume   [Space] Next Image   [q] Quit",
        )
        cv2.imshow(win, grid)

        key = cv2.waitKey(30 if (is_static or paused) else 1) & 0xFF
        if _window_closed(win) or key in (ord("q"), 27):
            break
        elif key == ord("p"):
            paused = not paused
        elif key == ord(" ") and is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f
        elif key == ord("s"):
            snap_count += 1
            _save_snap(frame, snap_dir, snap_count)

    cv2.destroyAllWindows()


def run_filters_demo(src: VideoSource, snap_dir: Path) -> None:
    """Demo 1: Gaussian vs Median vs Bilateral with Big PSNR & Timing Readouts."""
    win = "T1 Demo 1: Denoising Filters Comparison (PSNR & Speed)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    noise_modes = ["gaussian", "salt_pepper", "clean"]
    mode_idx = 0
    is_static = src.source_type in ("image_folder", "image_file")
    paused = False
    snap_count = 0

    ok, frame = src.read()
    if not ok or frame is None:
        return

    while True:
        if not paused and not is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

        gray = to_grayscale(frame)
        scale = 640.0 / max(1, gray.shape[1])
        gray_s = cv2.resize(gray, (640, max(1, int(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)

        mode = noise_modes[mode_idx]
        if mode == "gaussian":
            noisy = add_gaussian_noise(gray_s, sigma=20.0, seed=42)
            noise_tag = "Gaussian Noise (sigma=20)"
            base_psnr = f"PSNR = {compute_psnr(gray_s, noisy):.2f} dB"
        elif mode == "salt_pepper":
            noisy = add_salt_pepper_noise(gray_s, amount=0.04, seed=42)
            noise_tag = "Salt & Pepper (4%)"
            base_psnr = f"PSNR = {compute_psnr(gray_s, noisy):.2f} dB"
        else:
            noisy = gray_s.copy()
            noise_tag = "Clean Live Input (No Synthetic Noise)"
            base_psnr = "PSNR = INF (Reference)"

        g_out, g_ms = _timed(lambda x: apply_gaussian(x, 5), noisy)
        m_out, m_ms = _timed(lambda x: apply_median(x, 5), noisy)
        b_out, b_ms = _timed(lambda x: apply_bilateral(x, 9, 75, 75), noisy)

        g_psnr = "INF" if mode == "clean" else f"{compute_psnr(gray_s, g_out):.2f} dB"
        m_psnr = "INF" if mode == "clean" else f"{compute_psnr(gray_s, m_out):.2f} dB"
        b_psnr = "INF" if mode == "clean" else f"{compute_psnr(gray_s, b_out):.2f} dB"

        p_n = _panel(noisy, f"Input: {noise_tag}", f"{base_psnr} | Baseline", color=(100, 190, 255))
        p_g = _panel(g_out, "Gaussian Filter (5x5) [LIVE]", f"PSNR = {g_psnr}  |  Time = {g_ms:.2f} ms", color=(100, 255, 140))
        p_m = _panel(m_out, "Median Filter (5x5)", f"PSNR = {m_psnr}  |  Time = {m_ms:.2f} ms", color=(0, 235, 255))
        p_b = _panel(b_out, "Bilateral Filter (d=9)", f"PSNR = {b_psnr}  |  Time = {b_ms:.2f} ms", color=(200, 150, 255))

        grid = np.vstack([np.hstack([p_n, p_g]), np.hstack([p_m, p_b])])
        grid = _add_footer_bar(
            grid,
            "[n] Switch Noise (Gaussian / Salt&Pepper / Clean)   [p] Pause   [s] Save Snap   [Space] Next   [q] Quit",
        )
        cv2.imshow(win, grid)

        key = cv2.waitKey(30 if (is_static or paused) else 1) & 0xFF
        if _window_closed(win) or key in (ord("q"), 27):
            break
        elif key == ord("n"):
            mode_idx = (mode_idx + 1) % len(noise_modes)
        elif key == ord("p"):
            paused = not paused
        elif key == ord(" ") and is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f
        elif key == ord("s"):
            snap_count += 1
            _save_snap(frame, snap_dir, snap_count)

    cv2.destroyAllWindows()


def run_threshold_demo(src: VideoSource, snap_dir: Path) -> None:
    """Demo 2: Otsu (Global) vs Adaptive Gaussian (Local) under Uneven Shadow."""
    win = "T1 Demo 2: Otsu vs Adaptive Threshold Under Shadow"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    add_shadow = True
    is_static = src.source_type in ("image_folder", "image_file")
    paused = False
    snap_count = 0

    ok, frame = src.read()
    if not ok or frame is None:
        return

    while True:
        if not paused and not is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

        gray = to_grayscale(frame)
        scale = 640.0 / max(1, gray.shape[1])
        gray_s = cv2.resize(gray, (640, max(1, int(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)

        inp = add_uneven_illumination(gray_s, 0.30, 1.05) if add_shadow else gray_s

        otsu, o_ms = _timed(lambda x: apply_otsu_threshold(x, invert=True), inp)
        adapt, a_ms = _timed(lambda x: apply_adaptive_threshold(x, block_size=21, c_val=10, invert=True), inp)

        p_in = _panel(
            inp,
            "1. Input Grayscale",
            "Synthetic Shadow: ON (0.30x -> 1.05x)" if add_shadow else "Natural Lighting Only (Shadow OFF)",
            size=(540, 420),
            color=(255, 220, 100),
        )
        p_ot = _panel(
            otsu,
            "2. Otsu Threshold (Global)",
            f"Ink Share = {(otsu > 0).mean() * 100:.1f}%  |  {o_ms:.2f} ms",
            size=(540, 420),
            color=(90, 120, 255),
        )
        p_ad = _panel(
            adapt,
            "3. Adaptive Gaussian (Local)",
            f"Ink Share = {(adapt > 0).mean() * 100:.1f}%  |  {a_ms:.2f} ms",
            size=(540, 420),
            color=(100, 255, 140),
        )

        grid = np.hstack([p_in, p_ot, p_ad])
        grid = _add_footer_bar(
            grid,
            "[l] Toggle Synthetic Shadow   [p] Pause   [s] Save Snap   [Space] Next   [q] Quit",
        )
        cv2.imshow(win, grid)

        key = cv2.waitKey(30 if (is_static or paused) else 1) & 0xFF
        if _window_closed(win) or key in (ord("q"), 27):
            break
        elif key in (ord("l"), ord("s")):
            add_shadow = not add_shadow
        elif key == ord("p"):
            paused = not paused
        elif key == ord(" ") and is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

    cv2.destroyAllWindows()


def run_motion_blur_demo(src: VideoSource, snap_dir: Path) -> None:
    """Demo 3: Interactive Synthetic Motion Blur with Sliders & Big PSNR/Sharpness Readouts."""
    win = "T1 Demo 3: Synthetic Motion Blur & Laplacian Sharpness"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Kernel Size", win, 9, 25, lambda _: None)
    cv2.createTrackbar("Angle (deg)", win, 15, 180, lambda _: None)
    is_static = src.source_type in ("image_folder", "image_file")
    paused = False
    snap_count = 0

    ok, frame = src.read()
    if not ok or frame is None:
        return

    while True:
        if not paused and not is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f

        gray = to_grayscale(frame)
        scale = 640.0 / max(1, gray.shape[1])
        gray_s = cv2.resize(gray, (640, max(1, int(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)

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

        p1 = _panel(
            gray_s,
            "1. Original Sharp Frame",
            f"Laplacian Sharpness = {lap_orig:.1f}",
            size=(640, 460),
            color=(100, 255, 140),
        )
        p2 = _panel(
            blurred,
            f"2. Motion Blur (k={k_used}, angle={int(angle)} deg)",
            f"PSNR = {psnr_txt}  |  Sharpness = {lap_blur:.1f}",
            size=(640, 460),
            color=(90, 150, 255),
        )

        grid = np.hstack([p1, p2])
        grid = _add_footer_bar(
            grid,
            "Drag Trackbars (Kernel Size & Angle)   [p] Pause   [s] Save Snap   [Space] Next   [q] Quit",
        )
        cv2.imshow(win, grid)

        key = cv2.waitKey(30 if (is_static or paused) else 1) & 0xFF
        if _window_closed(win) or key in (ord("q"), 27):
            break
        elif key == ord("p"):
            paused = not paused
        elif key == ord(" ") and is_static:
            ok, new_f = src.read()
            if ok and new_f is not None:
                frame = new_f
        elif key == ord("s"):
            snap_count += 1
            _save_snap(frame, snap_dir, snap_count)

    cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive OpenCV Window Demos for T1")
    parser.add_argument(
        "--demo",
        default="pipeline",
        choices=["pipeline", "filters", "threshold", "motion_blur"],
        help="Which T1 requirement to demonstrate live in an OpenCV window.",
    )
    parser.add_argument(
        "--source",
        default="snapshots",
        help="snapshots folder, image path, webcam (0), or phone IP camera URL.",
    )
    parser.add_argument(
        "--snapshots-dir",
        default="snapshots",
        help="Folder where [s] saves snapshots during live demo.",
    )
    args = parser.parse_args()

    snap_dir = Path(args.snapshots_dir)
    with VideoSource(args.source, loop=True) as src:
        if args.demo == "pipeline":
            run_pipeline_demo(src, snap_dir)
        elif args.demo == "filters":
            run_filters_demo(src, snap_dir)
        elif args.demo == "threshold":
            run_threshold_demo(src, snap_dir)
        elif args.demo == "motion_blur":
            run_motion_blur_demo(src, snap_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())