"""Main CLI entry point for Real-Time AR Word Search Solver.

Run with:
    python -m ar_wordsearch --source 0 --words words.txt
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .grid_detector import GridDetectionResult, detect_grid, draw_grid_overlay
from .letter_reader import LetterReader
from .preprocessing import preprocess_frame
from .timer import FPSCounter, StageTimer
from .video_source import VideoSource
from .word_search import (
    PuzzleSolveResult,
    draw_word_matches_overlay,
    draw_word_status_bar,
    solve_best_orientation,
)


def load_words(words_path: str | Path | None) -> List[str]:
    """Load target words (one per line) from a UTF-8 text file."""
    if not words_path:
        return []
    path = Path(words_path)
    if not path.exists():
        raise FileNotFoundError(f"Words file not found: {path}")
    words: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            w = line.strip().upper()
            if w:
                words.append(w)
    return words


def draw_hud(
    frame: np.ndarray,
    fps_counter: FPSCounter,
    timer: StageTimer,
    blur_score: float,
    grid_res: Optional[GridDetectionResult],
    solve_res: Optional[PuzzleSolveResult],
    paused: bool,
    debug: bool,
    snapshot_count: int,
    source_label: str,
) -> np.ndarray:
    """Draw compact top HUD showing grid/search status, FPS, timings, and controls."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    bar_h = 88
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0.0, vis)

    if paused:
        status = "PAUSED"
        status_color = (0, 220, 255)
    elif grid_res is not None and solve_res is not None:
        status = (
            f"GRID {grid_res.rows}x{grid_res.cols} | Rot {solve_res.rotation_deg}deg | "
            f"Words {solve_res.found_count}/{solve_res.total_words}"
        )
        if solve_res.tolerant_count > 0:
            status += f" ({solve_res.tolerant_count}?)"
        status_color = (110, 255, 160)
    elif grid_res is not None:
        status = f"GRID {grid_res.rows}x{grid_res.cols} (score={grid_res.score:.2f})"
        status_color = (110, 255, 160)
    else:
        status = "NO GRID"
        status_color = (90, 140, 255)

    line1 = (
        f"T3: {status} | FPS: {fps_counter.current_fps:5.1f} "
        f"(Median/1s: {fps_counter.windowed_median_fps:5.1f}) | Blur: {blur_score:5.1f}"
    )
    timings = timer.summary()
    timing_str = " | ".join(f"{k}: {v:.1f}ms" for k, v in timings.items())
    line2 = f"Timings -> {timing_str}" if timing_str else "Timings -> warming up..."
    line3 = (
        f"Source: {source_label} | Snapshots: {snapshot_count} | "
        "Keys: [q] Quit  [Space] Pause  [s] Snapshot  [d] Debug  [r] Reset"
    )

    cv2.putText(vis, line1, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, status_color, 2)
    cv2.putText(vis, line2, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (235, 235, 235), 1)
    cv2.putText(vis, line3, (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (180, 210, 255), 1)

    if debug:
        cv2.putText(
            vis, "DEBUG ON", (w - 135, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2
        )
    return vis


def _make_debug_side_panel(
    grid_res: Optional[GridDetectionResult],
    solve_res: Optional[PuzzleSolveResult],
    small_binary: np.ndarray,
    panel_size: tuple[int, int],
) -> np.ndarray:
    """Render rotated warped grid with recognized letters & confidences in debug mode."""
    pw, ph = panel_size
    if grid_res is None:
        panel = cv2.cvtColor(small_binary, cv2.COLOR_GRAY2BGR)
        panel = cv2.resize(panel, (pw, ph))
        cv2.putText(
            panel,
            "No Grid Detected (Adaptive Binary)",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (90, 140, 255),
            2,
        )
        return panel

    warped = grid_res.warped_bgr.copy()
    rot_k = solve_res.rotation_k if solve_res is not None else 0
    if rot_k == 1:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    elif rot_k == 2:
        warped = cv2.rotate(warped, cv2.ROTATE_180)
    elif rot_k == 3:
        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)

    cs = grid_res.cell_size
    rows = warped.shape[0] // cs
    cols = warped.shape[1] // cs

    for r in range(1, rows):
        cv2.line(warped, (0, r * cs), (warped.shape[1], r * cs), (0, 180, 255), 1)
    for c in range(1, cols):
        cv2.line(warped, (c * cs, 0), (c * cs, warped.shape[0]), (0, 180, 255), 1)

    if solve_res is not None:
        rr = solve_res.read_result
        for r in range(rr.rows):
            for c in range(rr.cols):
                ch = rr.letters[r][c]
                conf = float(rr.confidences[r, c])
                col_txt = (0, 160, 40) if conf >= 0.78 else (0, 140, 255)
                if conf < 0.55:
                    col_txt = (40, 40, 230)
                cv2.putText(
                    warped,
                    ch,
                    (c * cs + 4, r * cs + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    col_txt,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    warped,
                    f"{int(round(conf * 100))}",
                    (c * cs + cs - 26, r * cs + cs - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    col_txt,
                    1,
                    cv2.LINE_AA,
                )

    canvas = np.full((ph, pw, 3), 24, dtype=np.uint8)
    avail_h = ph - 40
    scale = min(pw / warped.shape[1], avail_h / warped.shape[0])
    nw, nh = max(1, int(warped.shape[1] * scale)), max(1, int(warped.shape[0] * scale))
    resized = cv2.resize(warped, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (pw - nw) // 2
    y0 = 36 + (avail_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized

    title = f"Warped & Read ({rows}x{cols}, rot={rot_k * 90}deg)"
    cv2.putText(
        canvas, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (110, 255, 160), 2
    )
    return canvas


def window_closed(win_name: str) -> bool:
    """True when the user closed the OpenCV window with the title-bar X button."""
    try:
        return cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ar_wordsearch",
        description="Real-Time AR Word Search Solver (Classical CV)",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (0, 1), mobile IP URL, video file, or image folder.",
    )
    parser.add_argument(
        "--words",
        default=None,
        help="Path to text file containing words to search (one per line).",
    )
    parser.add_argument(
        "--width", type=int, default=1280, help="Target capture width (default: 1280)."
    )
    parser.add_argument(
        "--height", type=int, default=720, help="Target capture height (default: 720)."
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=640,
        help="Downscaled width for fast grid detection (default: 640).",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Flip camera horizontally (useful for mirrored webcams).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Loop video file or image folder continuously.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show side-by-side warped grid with recognized letters & confidences.",
    )
    parser.add_argument(
        "--no-tolerant",
        action="store_true",
        help="Disable tolerant search fallback (exact word search only).",
    )
    parser.add_argument(
        "--snapshots-dir",
        default="snapshots",
        help="Directory where [s] saves live test snapshots.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV window (for benchmarking/CI).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    words = load_words(args.words)
    if words:
        print(f"Loaded {len(words)} target words: {', '.join(words)}")

    reader = LetterReader(use_secondary_features=True)
    print(f"LetterReader ready ({len(reader.font_names)} fonts: {', '.join(reader.font_names)})")

    snapshots_dir = Path(args.snapshots_dir)
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    snapshot_count = 0
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    fps_counter = FPSCounter(window_size=30)
    timer = StageTimer(window_size=30)
    paused = False
    debug = args.debug
    last_frame: np.ndarray | None = None
    last_prep = None
    last_grid: Optional[GridDetectionResult] = None
    last_solve: Optional[PuzzleSolveResult] = None

    win_name = "AR Word Search Solver"

    with VideoSource(
        source=args.source,
        width=args.width,
        height=args.height,
        mirror=args.mirror,
        loop=args.loop,
    ) as src:
        print(f"Opened source ({src.source_type}): {args.source}")
        w, h = src.reported_size
        if src.source_type in ("camera", "stream", "video_file"):
            if src.size_matches_target:
                print(f"Resolution: {w}x{h} (matches target {args.width}x{args.height})")
            else:
                print(
                    f"Resolution: device reports {w}x{h}, frames are resized to "
                    f"{args.width}x{args.height} (target)."
                )
        else:
            print(f"Resolution: frames resized to {args.width}x{args.height} (target).")

        while True:
            if not paused or last_frame is None:
                timer.start("capture")
                ok, frame = src.read()
                timer.stop("capture")
                if not ok or frame is None:
                    break
                last_frame = frame

                timer.start("preprocess")
                last_prep = preprocess_frame(frame, max_width=args.max_width)
                timer.stop("preprocess")

                timer.start("grid_detect")
                last_grid = detect_grid(last_prep)
                timer.stop("grid_detect")

                if last_grid is not None:
                    timer.start("read_search")
                    last_solve = solve_best_orientation(
                        last_grid,
                        words,
                        reader,
                        allow_tolerant=not args.no_tolerant,
                    )
                    timer.stop("read_search")
                else:
                    last_solve = None

                fps_counter.tick()

            assert last_frame is not None and last_prep is not None

            if not args.no_display:
                annotated = draw_grid_overlay(last_frame, last_grid, show_cells=debug)
                if last_grid is not None and last_solve is not None:
                    annotated = draw_word_matches_overlay(annotated, last_grid, last_solve)
                annotated = draw_word_status_bar(annotated, words, last_solve)
                display = draw_hud(
                    annotated,
                    fps_counter=fps_counter,
                    timer=timer,
                    blur_score=last_prep.blur_score,
                    grid_res=last_grid,
                    solve_res=last_solve,
                    paused=paused,
                    debug=debug,
                    snapshot_count=snapshot_count,
                    source_label=src.current_label,
                )

                if debug:
                    half_w = display.shape[1] // 2
                    half_h = display.shape[0] // 2
                    main_resized = cv2.resize(display, (half_w, half_h))
                    side = _make_debug_side_panel(
                        last_grid, last_solve, last_prep.small_binary, (half_w, half_h)
                    )
                    display = np.hstack([main_resized, side])

                cv2.imshow(win_name, display)
                key = cv2.waitKey(1) & 0xFF
                if window_closed(win_name):
                    break

                if key in (ord("q"), 27):
                    break
                elif key in (ord(" "), ord("p")):
                    paused = not paused
                elif key == ord("d"):
                    debug = not debug
                elif key == ord("r"):
                    fps_counter.reset()
                    timer.reset()
                elif key == ord("s"):
                    snapshot_count += 1
                    out_path = snapshots_dir / f"snap_{session_id}_{snapshot_count:03d}.png"
                    cv2.imwrite(str(out_path), last_frame)
                    print(f"Saved snapshot -> {out_path}")

    if not args.no_display:
        cv2.destroyAllWindows()

    print(
        f"Processed {src.frame_count} frames | Median FPS (1s windows): {fps_counter.windowed_median_fps:.2f} | "
        f"Avg timings (ms): { {k: round(v, 2) for k, v in timer.summary().items()} }"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
