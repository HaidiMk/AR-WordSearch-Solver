"""Main CLI entry point for Real-Time AR Word Search Solver (T1 + T2 + T3 + T4 + T5).

Single-command integrated application:
    python -m ar_wordsearch --source 0 --words words.txt
    python -m ar_wordsearch --source http://192.168.x.x:8080/video --words words.txt --debug
    python -m ar_wordsearch --source 0 --words words.txt --mirror
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .ar_overlay import AROverlayProjector, ProjectionStats
from .grid_detector import GridDetectionResult, detect_grid, draw_grid_overlay
from .letter_reader import LetterReader
from .preprocessing import preprocess_frame
from .timer import FPSCounter, StageTimer
from .tracker import (
    STATE_COLORS_BGR,
    TrackerConfig,
    TrackerStepResult,
    TrackingState,
    WordSearchTracker,
    draw_tracking_debug_overlay,
)
from .video_source import VideoSource
from .word_search import (
    PuzzleSolveResult,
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
    step_res: Optional[TrackerStepResult],
    proj_stats: Optional[ProjectionStats],
    tracker: Optional[WordSearchTracker],
    tracking_enabled: bool,
    occlusion_enabled: bool,
    paused: bool,
    debug: bool,
    snapshot_count: int,
    source_label: str,
) -> np.ndarray:
    """Draw compact top HUD showing State Badge, FPS, timings, occlusion & controls on the live frame."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    bar_h = 88
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0.0, vis)

    # Distinct vivid BGR colors for the 5 T4 tracking states
    badge_palette = {
        TrackingState.SEARCH: (210, 115, 25),   # Blue
        TrackingState.LOCK: (0, 185, 235),      # Amber / Yellow
        TrackingState.READ: (215, 165, 0),      # Cyan
        TrackingState.TRACK: (45, 175, 50),     # Green
        TrackingState.LOST: (40, 45, 225),      # Red
    }

    if tracking_enabled and step_res is not None:
        st = step_res.state
        badge_bg = badge_palette.get(st, STATE_COLORS_BGR.get(st, (110, 110, 110)))
        status_color = STATE_COLORS_BGR.get(st, (220, 220, 220))
        if st == TrackingState.READ:
            v, tgt = step_res.read_progress
            badge_label = f"STATE: {st.value} ({v}/{tgt})"
            prefix = "BLUR-SKIP" if step_res.blur_rejected else f"Voting {v}/{tgt}"
        elif st == TrackingState.LOCK:
            badge_label = f"STATE: {st.value}"
            prefix = "BLUR-SKIP" if step_res.blur_rejected else "Stabilizing"
        elif st == TrackingState.TRACK:
            det_pct = 100.0 * tracker.stats.full_detect_ratio if tracker else 0.0
            badge_label = f"STATE: {st.value}"
            prefix = f"pts={step_res.inlier_count} | det={det_pct:.1f}%"
        else:
            badge_label = f"STATE: {st.value}"
            prefix = "Searching..." if st == TrackingState.SEARCH else "Re-acquiring..."
    else:
        badge_label = "STATE: NO-TRACK"
        badge_bg = (45, 165, 85) if grid_res is not None else (50, 90, 210)
        prefix = "Per-Frame Mode"
        status_color = (110, 255, 160) if grid_res is not None else (90, 140, 255)

    if paused:
        badge_label = f"PAUSED | {badge_label}"
        badge_bg = (85, 95, 110)
        status_color = (0, 220, 255)

    # Draw prominent colored state box at top-left
    (bw, bh), _ = cv2.getTextSize(badge_label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    box_x0, box_y0 = 12, 7
    box_x1, box_y1 = box_x0 + bw + 18, box_y0 + bh + 12
    cv2.rectangle(vis, (box_x0, box_y0), (box_x1, box_y1), badge_bg, -1)
    cv2.rectangle(vis, (box_x0, box_y0), (box_x1, box_y1), (245, 245, 245), 1)
    cv2.putText(
        vis,
        badge_label,
        (box_x0 + 9, box_y1 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if grid_res is not None and solve_res is not None:
        grid_info = (
            f"{grid_res.rows}x{grid_res.cols} rot={solve_res.rotation_deg} | "
            f"Words {solve_res.found_count}/{solve_res.total_words}"
        )
        if solve_res.tolerant_count > 0:
            grid_info += f" ({solve_res.tolerant_count}?)"
    elif grid_res is not None:
        grid_info = f"{grid_res.rows}x{grid_res.cols}"
    else:
        grid_info = "NO GRID"

    occ_txt = ""
    if occlusion_enabled and proj_stats is not None and proj_stats.occluded_fraction > 0.005:
        occ_txt = f" | Occ: {100.0 * proj_stats.occluded_fraction:4.1f}%"
    elif not occlusion_enabled:
        occ_txt = " | Occ: OFF"

    line1 = (
        f"{prefix} | {grid_info} | FPS: {fps_counter.current_fps:4.1f} "
        f"(Med/1s: {fps_counter.windowed_median_fps:4.1f}) | Blur: {blur_score:5.1f}{occ_txt}"
    )
    timings = timer.summary()
    timing_str = " | ".join(f"{k}: {v:.1f}ms" for k, v in timings.items())
    line2 = f"Timings -> {timing_str}" if timing_str else "Timings -> warming up..."
    line3 = (
        f"Source: {source_label} | Snaps: {snapshot_count} | "
        "[q] Quit  [Space] Pause  [s] Snap  [d] Debug  [c] Cells Page  [r] Reset  [t] Track  [o] Occlusion"
    )

    cv2.putText(vis, line1, (box_x1 + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_color, 2, cv2.LINE_AA)
    cv2.putText(vis, line2, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(vis, line3, (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 210, 255), 1, cv2.LINE_AA)

    if debug:
        cv2.putText(
            vis, "DEBUG ON", (w - 125, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 200, 255), 2, cv2.LINE_AA
        )
    return vis


def _draw_top3_cards_strip(
    canvas: np.ndarray,
    warped_rotated: np.ndarray,
    cell_size: int,
    solve_res: PuzzleSolveResult,
    x_start: int,
    y_start: int,
    strip_w: int,
    strip_h: int,
    page_idx: int = 0,
) -> None:
    """Draw 5 cells per page (sorted by lowest confidence) with cropped patch and Top-3 candidates."""
    rr = solve_res.read_result
    cells_info = []
    for r in range(rr.rows):
        for c in range(rr.cols):
            cp = rr.cells[r][c]
            patch = warped_rotated[r * cell_size : (r + 1) * cell_size, c * cell_size : (c + 1) * cell_size]
            cells_info.append((cp.confidence, r, c, cp, patch))

    cells_info.sort(key=lambda item: item[0])
    if not cells_info:
        return

    per_page = 5
    total_pages = max(1, (len(cells_info) + per_page - 1) // per_page)
    cur_page = page_idx % total_pages
    start_i = cur_page * per_page
    page_items = cells_info[start_i : start_i + per_page]

    header_txt = (
        f"Top-3 Candidates (Lowest Confidence #{start_i + 1}-{start_i + len(page_items)} "
        f"| Page {cur_page + 1}/{total_pages}, press [c]):"
    )
    cv2.putText(
        canvas,
        header_txt,
        (x_start + 8, y_start + 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (180, 210, 255),
        1,
        cv2.LINE_AA,
    )

    gap = 6
    card_w = max(44, (strip_w - gap * (per_page + 1)) // per_page)
    card_y0 = y_start + 18
    card_y1 = y_start + strip_h - 4
    card_h = max(20, card_y1 - card_y0)

    for idx, (conf, r, c, cp, patch) in enumerate(page_items):
        cx0 = x_start + gap + idx * (card_w + gap)
        cx1 = cx0 + card_w
        is_uncertain = conf < 0.85
        top_bar_bgr = (30, 140, 240) if is_uncertain else (130, 75, 25)

        cv2.rectangle(canvas, (cx0, card_y0), (cx1, card_y1), (242, 246, 252), -1)
        cv2.rectangle(canvas, (cx0, card_y0), (cx1, card_y1), (160, 175, 195), 1)
        cv2.rectangle(canvas, (cx0, card_y0), (cx1, card_y0 + 3), top_bar_bgr, -1)

        # Cropped cell thumbnail
        thumb_sz = max(16, min(card_w - 14, int(card_h * 0.34)))
        if patch.size > 0 and thumb_sz > 8:
            thumb = cv2.resize(patch, (thumb_sz, thumb_sz), interpolation=cv2.INTER_AREA)
            tx0 = cx0 + (card_w - thumb_sz) // 2
            ty0 = card_y0 + 6
            if ty0 + thumb_sz < card_y1 and tx0 + thumb_sz <= cx1:
                canvas[ty0 : ty0 + thumb_sz, tx0 : tx0 + thumb_sz] = thumb

        # Top-3 candidates list
        text_y = card_y0 + thumb_sz + 18
        for rank, (ch, sc) in enumerate(cp.top3[:3], start=1):
            if text_y > card_y1 - 12:
                break
            txt_col = (15, 70, 160) if (rank == 1 and is_uncertain) else (20, 30, 45)
            cv2.putText(
                canvas,
                f"{rank}.{ch} {sc:.2f}",
                (cx0 + 4, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                txt_col,
                1,
                cv2.LINE_AA,
            )
            text_y += 13

        if card_h >= 85:
            cv2.putText(
                canvas,
                f"({r},{c})",
                (cx0 + 6, card_y1 - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28,
                (90, 105, 125),
                1,
                cv2.LINE_AA,
            )


def _make_debug_side_panel(
    grid_res: Optional[GridDetectionResult],
    solve_res: Optional[PuzzleSolveResult],
    occ_mask_small: Optional[np.ndarray],
    small_binary: np.ndarray,
    panel_size: tuple[int, int],
    cards_page: int = 0,
) -> np.ndarray:
    """Render rotated warped grid with recognized letters, confidences, Top-3 cards & occlusion tint in debug mode."""
    pw, ph = panel_size
    if grid_res is None or grid_res.warped_bgr.size == 0:
        panel = cv2.cvtColor(small_binary, cv2.COLOR_GRAY2BGR)
        panel = cv2.resize(panel, (pw, ph))
        cv2.putText(
            panel,
            "Searching Grid (Adaptive Binary)",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (90, 140, 255),
            2,
        )
        return panel

    warped = grid_res.warped_bgr.copy()

    # Tint occluded regions red in debug view so occlusion mask is easy to inspect
    if occ_mask_small is not None and np.any(occ_mask_small):
        occ_full = cv2.resize(
            occ_mask_small, (warped.shape[1], warped.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        m = occ_full > 0
        tint = warped.copy()
        tint[m] = (40, 40, 220)
        cv2.addWeighted(tint, 0.45, warped, 0.55, 0.0, warped)

    rot_k = solve_res.rotation_k if solve_res is not None else 0
    if rot_k == 1:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    elif rot_k == 2:
        warped = cv2.rotate(warped, cv2.ROTATE_180)
    elif rot_k == 3:
        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)

    warped_clean_rot = warped.copy()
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
    top3_strip_h = 112 if (solve_res is not None and ph >= 280) else 0
    avail_h = max(40, ph - 38 - top3_strip_h)
    scale = min(pw / warped.shape[1], avail_h / warped.shape[0])
    nw, nh = max(1, int(warped.shape[1] * scale)), max(1, int(warped.shape[0] * scale))
    resized = cv2.resize(warped, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (pw - nw) // 2
    y0 = 34 + (avail_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized

    if solve_res is not None and top3_strip_h > 0:
        _draw_top3_cards_strip(
            canvas=canvas,
            warped_rotated=warped_clean_rot,
            cell_size=cs,
            solve_res=solve_res,
            x_start=4,
            y_start=ph - top3_strip_h,
            strip_w=pw - 8,
            strip_h=top3_strip_h,
            page_idx=cards_page,
        )

    title = f"Locked Grid ({rows}x{cols}, rot={rot_k * 90}deg)"
    if occ_mask_small is not None and np.any(occ_mask_small):
        title += f" | Red=Occluded ({100.0 * (occ_mask_small > 0).mean():.0f}%)"
    cv2.putText(
        canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 255, 160), 2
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
        description="Real-Time AR Word Search Solver (Classical CV — T1 to T5)",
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
        help="Downscaled width for fast grid detection & tracking (default: 640).",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Flip camera horizontally (for webcams that mirror the image).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Loop video file or image folder continuously.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show side-by-side locked grid, recognized letters, tracked points & occlusion mask.",
    )
    parser.add_argument(
        "--no-tolerant",
        action="store_true",
        help="Disable tolerant search fallback (exact word search only).",
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="Disable T4 tracking (run T2+T3 per frame for baseline comparison).",
    )
    parser.add_argument(
        "--no-occlusion",
        action="store_true",
        help="Disable T5 hand/pen occlusion masking on the AR overlay.",
    )
    parser.add_argument(
        "--vote-frames",
        type=int,
        default=3,
        help="Number of sharp frames to vote over during READ state (default: 3).",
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
    cards_page = 0
    tracking_enabled = not args.no_tracking
    occlusion_enabled = not args.no_occlusion

    projector = AROverlayProjector(
        alpha=0.42,
        enable_occlusion_mask=occlusion_enabled,
        mask_size=128,
    )

    last_frame: np.ndarray | None = None
    last_prep = None
    last_grid: Optional[GridDetectionResult] = None
    last_solve: Optional[PuzzleSolveResult] = None
    last_step: Optional[TrackerStepResult] = None
    last_proj_stats: Optional[ProjectionStats] = None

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

        is_single_image = src.source_type == "image_file"
        cfg = TrackerConfig(
            lock_confirm_frames=1 if is_single_image else 2,
            read_vote_frames=1 if is_single_image else max(1, args.vote_frames),
            allow_tolerant=not args.no_tolerant,
        )
        tracker = WordSearchTracker(words=words, reader=reader, config=cfg)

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

                if tracking_enabled:
                    timer.start("track_step")
                    last_step = tracker.update(last_prep)
                    timer.stop("track_step")
                    last_grid = last_step.grid_result
                    last_solve = last_step.solve_result
                else:
                    last_step = None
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

                # T5: Cached AR Overlay Projection via Inverse Homography + Occlusion Masking
                projector.enable_occlusion_mask = occlusion_enabled
                timer.start("ar_project")
                projected_frame, last_proj_stats = projector.project(
                    last_frame, last_grid, last_solve, prep=last_prep
                )
                timer.stop("ar_project")

                fps_counter.tick()
            else:
                assert last_frame is not None and last_prep is not None
                projector.enable_occlusion_mask = occlusion_enabled
                projected_frame, last_proj_stats = projector.project(
                    last_frame, last_grid, last_solve, prep=last_prep
                )

            assert last_frame is not None and last_prep is not None

            if not args.no_display:
                # In clean AR mode, show only subtle border while locking/reading or full debug overlay in debug mode
                if debug:
                    annotated = draw_grid_overlay(projected_frame, last_grid, show_cells=True)
                    if tracking_enabled and last_step is not None:
                        annotated = draw_tracking_debug_overlay(annotated, last_step)
                elif last_grid is not None and last_solve is None:
                    # Subtle grid outline during LOCK / READ before words are projected
                    annotated = draw_grid_overlay(projected_frame, last_grid, show_cells=False)
                else:
                    annotated = projected_frame

                annotated = draw_word_status_bar(annotated, words, last_solve)
                display = draw_hud(
                    annotated,
                    fps_counter=fps_counter,
                    timer=timer,
                    blur_score=last_prep.blur_score,
                    grid_res=last_grid,
                    solve_res=last_solve,
                    step_res=last_step,
                    proj_stats=last_proj_stats,
                    tracker=tracker,
                    tracking_enabled=tracking_enabled,
                    occlusion_enabled=occlusion_enabled,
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
                        last_grid,
                        last_solve,
                        projector.last_occlusion_mask if occlusion_enabled else None,
                        last_prep.small_binary,
                        (half_w, half_h),
                        cards_page=cards_page,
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
                elif key == ord("c"):
                    cards_page += 1
                elif key == ord("r"):
                    tracker.reset(reset_stats=True)
                    projector.reset()
                    fps_counter.reset()
                    timer.reset()
                    cards_page = 0
                    print("Tracker, AR overlay cache & timers reset -> SEARCH")
                elif key == ord("t"):
                    tracking_enabled = not tracking_enabled
                    tracker.reset(reset_stats=True)
                    projector.reset()
                    fps_counter.reset()
                    timer.reset()
                    cards_page = 0
                    print(f"T4 Tracking {'ENABLED' if tracking_enabled else 'DISABLED (T3 per-frame)'}")
                elif key == ord("o"):
                    occlusion_enabled = not occlusion_enabled
                    projector.enable_occlusion_mask = occlusion_enabled
                    print(f"T5 Occlusion Mask {'ENABLED' if occlusion_enabled else 'DISABLED'}")
                elif key == ord("s"):
                    snapshot_count += 1
                    out_path = snapshots_dir / f"snap_{session_id}_{snapshot_count:03d}.png"
                    cv2.imwrite(str(out_path), last_frame)
                    if last_grid is not None and last_solve is not None:
                        top3_strip = np.full((125, 480, 3), 255, dtype=np.uint8)
                        warped_rot = last_grid.warped_bgr.copy()
                        if last_solve.rotation_k == 1:
                            warped_rot = cv2.rotate(warped_rot, cv2.ROTATE_90_CLOCKWISE)
                        elif last_solve.rotation_k == 2:
                            warped_rot = cv2.rotate(warped_rot, cv2.ROTATE_180)
                        elif last_solve.rotation_k == 3:
                            warped_rot = cv2.rotate(warped_rot, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        _draw_top3_cards_strip(
                            top3_strip,
                            warped_rot,
                            last_grid.cell_size,
                            last_solve,
                            4,
                            4,
                            472,
                            117,
                            page_idx=cards_page,
                        )
                        top3_path = snapshots_dir / f"snap_{session_id}_{snapshot_count:03d}_top3.png"
                        cv2.imwrite(str(top3_path), top3_strip)
                    print(f"Saved snapshot -> {out_path}")

    if not args.no_display:
        cv2.destroyAllWindows()

    print(
        f"Processed {src.frame_count} frames | Median FPS (1s windows): {fps_counter.windowed_median_fps:.2f} | "
        f"Avg timings (ms): { {k: round(v, 2) for k, v in timer.summary().items()} } | "
        f"Overlay canvas builds: {projector.canvas_rebuild_count}"
    )
    if tracking_enabled and tracker.stats.total_frames > 0:
        print(
            f"T4 Tracker Stats -> Full-Detect: {tracker.stats.full_detect_frames}/{tracker.stats.total_frames} "
            f"({100.0 * tracker.stats.full_detect_ratio:.1f}%) | Track: {tracker.stats.track_frames} | "
            f"ORB Re-acq: {tracker.stats.orb_reacq_frames} | Blur Skipped: {tracker.stats.blur_skipped_frames} | "
            f"States: {tracker.stats.state_counts}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())