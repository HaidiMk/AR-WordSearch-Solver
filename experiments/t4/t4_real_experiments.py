from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ar_wordsearch.letter_reader import LetterReader
from ar_wordsearch.preprocessing import preprocess_frame
from ar_wordsearch.tracker import WordSearchTracker, draw_tracking_debug_overlay


def load_words(path: Path) -> List[str]:
    return [w.strip().upper() for w in path.read_text(encoding="utf-8").splitlines() if w.strip()]


def save_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def annotate_tracking_frame(
    frame: np.ndarray,
    step,
    frame_idx: int,
    elapsed_ms: float,
    found_words: int,
    total_words: int,
) -> np.ndarray:
    vis = draw_tracking_debug_overlay(frame, step)

    # Draw grid boundary if available
    if step.grid_result is not None:
        corners = getattr(step.grid_result, "corners_full", None)
        if corners is None:
            corners = getattr(step.grid_result, "corners", None)
        if corners is not None and len(corners) == 4:
            pts = np.asarray(corners, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (0, 220, 0), 2, cv2.LINE_AA)

    state_str = step.state.value if hasattr(step.state, "value") else str(step.state)
    color_map = {
        "SEARCH": (0, 165, 255),
        "LOCK": (0, 255, 255),
        "READ": (255, 200, 0),
        "TRACK": (0, 230, 80),
        "LOST": (0, 0, 255),
    }
    badge_color = color_map.get(state_str, (255, 255, 255))

    cv2.rectangle(vis, (8, 8), (520, 44), (20, 20, 20), -1)
    label = (
        f"F:{frame_idx} | {state_str} | Inliers:{step.inlier_count} | "
        f"Words:{found_words}/{total_words} | {elapsed_ms:.1f}ms"
    )
    cv2.putText(vis, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, badge_color, 2, cv2.LINE_AA)
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-video evaluation for Task T4 (WordSearchTracker).")
    parser.add_argument("--video", type=str, required=True, help="Path to real recorded video (.mp4/.avi)")
    parser.add_argument("--words", type=str, default=str(ROOT / "text_files" / "text_files/words.txt"), help="Path to words.txt")
    parser.add_argument("--max-frames", type=int, default=400, help="Maximum frames to process")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return 1

    words = load_words(Path(args.words))
    out_dir = ROOT / "results" / "t4" / ".t4_real_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return 1

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_out_path = out_dir / "t4_real_tracked_video.mp4"
    writer = cv2.VideoWriter(
        str(video_out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_in,
        (width, height),
    )

    reader = LetterReader(use_secondary_features=True)
    tracker = WordSearchTracker(words=words, reader=reader)

    rows: List[Dict] = []
    keyframes: List[Tuple[str, np.ndarray]] = []
    seen_states = set()
    frame_idx = 0
    max_words_found = 0

    while frame_idx < args.max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        t0 = time.perf_counter()
        prep = preprocess_frame(frame, max_width=640)
        res = tracker.update(prep)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        found = res.solve_result.found_count if res.solve_result is not None else 0
        max_words_found = max(max_words_found, found)
        state_str = res.state.value if hasattr(res.state, "value") else str(res.state)

        vis = annotate_tracking_frame(frame, res, frame_idx, elapsed_ms, found, len(words))
        writer.write(vis)

        # Capture representative keyframes (first occurrence of key states + mid/late TRACK)
        if state_str not in seen_states and len(keyframes) < 4:
            seen_states.add(state_str)
            keyframes.append((f"Frame {frame_idx} ({state_str})", vis.copy()))
        elif frame_idx in (args.max_frames // 2, args.max_frames - 20) and len(keyframes) < 4:
            keyframes.append((f"Frame {frame_idx} ({state_str})", vis.copy()))

        rows.append({
            "frame": frame_idx,
            "data_source": f"real_video:{video_path.name}",
            "state": state_str,
            "did_full_detect": int(bool(res.did_full_detect)),
            "did_read": int(bool(res.did_read)),
            "blur_rejected": int(bool(res.blur_rejected)),
            "inlier_count": int(res.inlier_count),
            "inlier_ratio": round(float(res.inlier_ratio), 3),
            "corner_disp_px": round(float(res.corner_displacement_px), 3),
            "words_found": int(found),
            "total_ms": round(elapsed_ms, 2),
        })
        frame_idx += 1

    cap.release()
    writer.release()

    if not rows:
        print("No frames were read from the video.")
        return 1

    # Aggregate real metrics
    n = len(rows)
    times = [r["total_ms"] for r in rows]
    track_times = [r["total_ms"] for r in rows if r["state"] == "TRACK"]
    full_detect_pct = round(sum(r["did_full_detect"] for r in rows) / n * 100.0, 2)
    blur_rejected_count = sum(r["blur_rejected"] for r in rows)
    state_counts = dict(Counter(r["state"] for r in rows))
    median_ms = round(float(np.median(times)), 2)
    equiv_fps = round(1000.0 / max(median_ms, 1e-6), 2)

    summary = {
        "data_source": "real_video",
        "video_file": video_path.name,
        "frames_processed": n,
        "full_detect_pct": full_detect_pct,
        "median_frame_ms": median_ms,
        "median_track_only_ms": round(float(np.median(track_times)), 2) if track_times else None,
        "equiv_fps": equiv_fps,
        "blur_rejected_frames": blur_rejected_count,
        "max_words_found": f"{max_words_found}/{len(words)}",
        "state_counts": state_counts,
        "mean_track_inliers": round(
            float(np.mean([r["inlier_count"] for r in rows if r["state"] == "TRACK"])), 2
        ) if track_times else 0.0,
    }

    save_csv(rows, out_dir / "t4_real_frames.csv")
    (out_dir / "t4_real_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Save keyframes visual strip
    if keyframes:
        fig_k, axes_k = plt.subplots(1, len(keyframes), figsize=(5 * len(keyframes), 4.2))
        if len(keyframes) == 1:
            axes_k = [axes_k]
        for ax, (title, img) in zip(axes_k, keyframes):
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=10.5)
            ax.axis("off")
        plt.tight_layout()
        fig_k.savefig(out_dir / "t4_real_keyframes.png", dpi=140, bbox_inches="tight")
        plt.close(fig_k)

    # Plot frame time and state timeline
    frames = [r["frame"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.plot(frames, times, color="#2563eb", linewidth=1.2, label="Total frame time (ms)")
    ax1.axhline(median_ms, color="#dc2626", linestyle="--", linewidth=1.0, label=f"Median = {median_ms} ms ({equiv_fps} FPS)")
    ax1.set_ylabel("Time (ms)")
    ax1.set_title(f"T4 Real Video Evaluation — {video_path.name} (n={n} frames, Full Detect={full_detect_pct}%)")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    state_map = {"SEARCH": 0, "LOCK": 1, "READ": 2, "TRACK": 3, "LOST": 4}
    y_states = [state_map.get(r["state"], -1) for r in rows]
    ax2.step(frames, y_states, where="post", color="#059669", linewidth=1.6)
    ax2.set_yticks(list(state_map.values()))
    ax2.set_yticklabels(list(state_map.keys()))
    ax2.set_xlabel("Frame Index")
    ax2.set_ylabel("Tracker State")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_dir / "t4_real_chart.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(f"Done! Processed {n} real frames from {video_path.name}")
    print("Saved to results/t4/.t4_real_experiments/:")
    print("  - t4_real_frames.csv")
    print("  - t4_real_summary.json")
    print("  - t4_real_chart.png")
    print("  - t4_real_keyframes.png")
    print("  - t4_real_tracked_video.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())