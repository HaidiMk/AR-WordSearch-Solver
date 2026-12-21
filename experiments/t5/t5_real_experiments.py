from __future__ import annotations

import argparse
import csv
import json
import sys
import time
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

from ar_wordsearch.ar_overlay import AROverlayProjector
from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.letter_reader import LetterReader
from ar_wordsearch.preprocessing import preprocess_frame
from ar_wordsearch.tracker import WordSearchTracker
from ar_wordsearch.word_search import solve_best_orientation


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


def evaluate_real_occlusion_snapshots(snap_dir: Path, words: List[str], out_dir: Path) -> List[Dict]:
    ref_path = snap_dir / "01_ref_straight.png"
    ref_frame = cv2.imread(str(ref_path))
    if ref_frame is None:
        return []

    prep_ref = preprocess_frame(ref_frame, max_width=640)
    grid_ref = detect_grid(prep_ref)
    if grid_ref is None:
        return []

    reader = LetterReader(use_secondary_features=True)
    solve_ref = solve_best_orientation(grid_ref, words, reader, allow_tolerant=True)

    candidates = [
        ("Real Pen Occlusion", snap_dir / "06_occlusion_pen.png"),
        ("Real Object Occlusion", snap_dir / "11_occlusion_object.png.png"),
        ("Real Object Occlusion", snap_dir / "11_occlusion_object.png"),
    ]
    seen_labels = set()
    rows: List[Dict] = []
    panels = []

    for label, p in candidates:
        if label in seen_labels or not p.exists():
            continue
        frame_occ = cv2.imread(str(p))
        if frame_occ is None:
            continue

        prep_occ = preprocess_frame(frame_occ, max_width=640)
        grid_occ = detect_grid(prep_occ)
        if grid_occ is None:
            continue

        seen_labels.add(label)

        proj_off = AROverlayProjector(enable_occlusion_mask=False)
        proj_off.ensure_canvas(grid_ref, solve_ref)
        t0 = time.perf_counter()
        img_off, _ = proj_off.project(frame_occ.copy(), grid_occ, solve_ref, prep=prep_occ)
        ms_off = (time.perf_counter() - t0) * 1000.0

        proj_on = AROverlayProjector(enable_occlusion_mask=True)
        proj_on.ensure_occlusion_reference(grid_ref.warped_bgr)
        proj_on.ensure_canvas(grid_ref, solve_ref)
        t1 = time.perf_counter()
        img_on, stats_on = proj_on.project(frame_occ.copy(), grid_occ, solve_ref, prep=prep_occ)
        ms_on = (time.perf_counter() - t1) * 1000.0

        occ_mask = getattr(proj_on, "last_occlusion_mask", None)
        if occ_mask is None:
            occ_mask = getattr(stats_on, "occlusion_mask", None)
        occ_pct = float((occ_mask > 0).mean() * 100.0) if occ_mask is not None else 0.0

        rows.append({
            "case": label,
            "image": p.name,
            "data_source": "real_snapshot",
            "words_projected": f"{solve_ref.found_count}/{solve_ref.total_words}",
            "occlusion_coverage_pct": round(occ_pct, 2),
            "project_mask_off_ms": round(ms_off, 2),
            "project_mask_on_ms": round(ms_on, 2),
        })
        panels.append((label, p.name, frame_occ, img_off, occ_mask, occ_pct, img_on))

    if panels:
        fig, axes = plt.subplots(len(panels), 4, figsize=(20, 4.6 * len(panels)))
        if len(panels) == 1:
            axes = [axes]
        for row_ax, (label, name, orig, img_off, mask, pct, img_on) in zip(axes, panels):
            items = [
                (f"1. {label}\n({name})", orig),
                ("2. AR Overlay (Mask OFF)", img_off),
                (f"3. Occlusion Mask\nCoverage: {pct:.2f}%", mask if mask is not None else np.zeros((128, 128), np.uint8)),
                ("4. AR Overlay (Mask ON)", img_on),
            ]
            for ax, (title, img) in zip(row_ax, items):
                if img.ndim == 3:
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                else:
                    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                ax.set_title(title, fontsize=10)
                ax.axis("off")

        plt.tight_layout()
        fig.savefig(out_dir / "t5_real_occlusion_visual.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    return rows


def evaluate_real_video_e2e(
    video_path: Path,
    words: List[str],
    max_frames: int,
    out_dir: Path,
) -> Tuple[List[Dict], Dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_out_path = out_dir / "t5_real_ar_video.mp4"
    writer = cv2.VideoWriter(
        str(video_out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_in,
        (width, height),
    )

    reader = LetterReader(use_secondary_features=True)
    tracker = WordSearchTracker(words=words, reader=reader)
    projector = AROverlayProjector(enable_occlusion_mask=True)

    rows: List[Dict] = []
    keyframes: List[Tuple[str, np.ndarray]] = []
    frame_idx = 0
    ref_set = False

    while frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        t_total_0 = time.perf_counter()
        prep = preprocess_frame(frame, max_width=640)
        step = tracker.update(prep)

        t_ar_0 = time.perf_counter()
        projected = False
        occ_pct = 0.0
        vis = frame.copy()

        if step.grid_result is not None and step.solve_result is not None:
            if not ref_set and getattr(step.grid_result, "warped_bgr", None) is not None:
                projector.ensure_occlusion_reference(step.grid_result.warped_bgr)
                ref_set = True
            projector.ensure_canvas(step.grid_result, step.solve_result)
            vis, stats = projector.project(vis, step.grid_result, step.solve_result, prep=prep)
            projected = True
            mask = getattr(projector, "last_occlusion_mask", None)
            if mask is None:
                mask = getattr(stats, "occlusion_mask", None)
            if mask is not None:
                occ_pct = float((mask > 0).mean() * 100.0)

        ar_ms = (time.perf_counter() - t_ar_0) * 1000.0
        total_ms = (time.perf_counter() - t_total_0) * 1000.0
        state_str = step.state.value if hasattr(step.state, "value") else str(step.state)

        # HUD overlay on output AR video
        cv2.rectangle(vis, (8, 8), (560, 44), (20, 20, 20), -1)
        hud = (
            f"F:{frame_idx} | {state_str} | AR:{'ON' if projected else 'OFF'} | "
            f"Occ:{occ_pct:.1f}% | E2E:{total_ms:.1f}ms"
        )
        cv2.putText(vis, hud, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 235, 120), 2, cv2.LINE_AA)
        writer.write(vis)

        if projected and frame_idx in (20, max_frames // 3, (2 * max_frames) // 3, max_frames - 20):
            keyframes.append((f"Frame {frame_idx} (Occ {occ_pct:.1f}%)", vis.copy()))
        elif projected and len(keyframes) == 0:
            keyframes.append((f"Frame {frame_idx} (First AR)", vis.copy()))

        rows.append({
            "frame": frame_idx,
            "data_source": f"real_video:{video_path.name}",
            "state": state_str,
            "ar_projected": int(projected),
            "occlusion_coverage_pct": round(occ_pct, 2),
            "ar_overlay_ms": round(ar_ms, 2),
            "e2e_total_ms": round(total_ms, 2),
        })
        frame_idx += 1

    cap.release()
    writer.release()

    proj_rows = [r for r in rows if r["ar_projected"] == 1]
    e2e_times = [r["e2e_total_ms"] for r in rows]
    ar_times = [r["ar_overlay_ms"] for r in proj_rows]
    median_e2e_ms = round(float(np.median(e2e_times)), 2) if e2e_times else 0.0
    equiv_fps = round(1000.0 / max(median_e2e_ms, 1e-6), 2)

    # Save AR keyframes strip
    if keyframes:
        keyframes = keyframes[:4]
        fig_k, axes_k = plt.subplots(1, len(keyframes), figsize=(5 * len(keyframes), 4.2))
        if len(keyframes) == 1:
            axes_k = [axes_k]
        for ax, (title, img) in zip(axes_k, keyframes):
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=10.5)
            ax.axis("off")
        plt.tight_layout()
        fig_k.savefig(out_dir / "t5_real_ar_keyframes.png", dpi=140, bbox_inches="tight")
        plt.close(fig_k)

    # Save E2E performance chart
    if rows:
        frames = [r["frame"] for r in rows]
        fig_c, ax = plt.subplots(figsize=(12, 4.2))
        ax.plot(frames, e2e_times, color="#2563eb", linewidth=1.2, label="Total E2E time (T1+T4+T5)")
        ax.plot(frames, [r["ar_overlay_ms"] for r in rows], color="#10b981", linewidth=1.1, label="AR Overlay only (T5)")
        ax.axhline(median_e2e_ms, color="#dc2626", linestyle="--", linewidth=1.0, label=f"Median E2E = {median_e2e_ms} ms ({equiv_fps} FPS)")
        ax.set_xlabel("Frame Index")
        ax.set_ylabel("Time (ms)")
        ax.set_title(f"T5 Real Video End-to-End AR Performance — {video_path.name} (n={len(rows)} frames)")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        fig_c.savefig(out_dir / "t5_real_e2e_chart.png", dpi=140, bbox_inches="tight")
        plt.close(fig_c)

    video_summary = {
        "data_source": "real_video",
        "video_file": video_path.name,
        "frames_processed": len(rows),
        "frames_with_ar_overlay": len(proj_rows),
        "ar_coverage_pct": round(len(proj_rows) / max(len(rows), 1) * 100.0, 2),
        "median_ar_overlay_ms": round(float(np.median(ar_times)), 2) if ar_times else 0.0,
        "median_e2e_ms": median_e2e_ms,
        "e2e_equiv_fps": equiv_fps,
        "mean_occlusion_pct": round(float(np.mean([r["occlusion_coverage_pct"] for r in proj_rows])), 2) if proj_rows else 0.0,
    }
    return rows, video_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-data evaluation for Task T5 (AR Overlay & Occlusion).")
    parser.add_argument("--video", type=str, required=True, help="Path to real recorded video (.mp4/.avi)")
    parser.add_argument("--words", type=str, default=str(ROOT / "text_files" / "text_files/words.txt"), help="Path to words.txt")
    parser.add_argument("--max-frames", type=int, default=400, help="Maximum video frames to process")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return 1

    words = load_words(Path(args.words))
    out_dir = ROOT / "results" / "t5" / ".t5_real_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    occ_rows = evaluate_real_occlusion_snapshots(ROOT / "data" / "snapshots", words, out_dir)
    video_rows, video_summary = evaluate_real_video_e2e(video_path, words, args.max_frames, out_dir)

    save_csv(occ_rows, out_dir / "t5_real_occlusion.csv")
    save_csv(video_rows, out_dir / "t5_real_video_frames.csv")

    summary = {
        "real_occlusion_snapshots": occ_rows,
        "real_video_e2e": video_summary,
    }
    (out_dir / "t5_real_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Done! T5 real-data evaluation complete.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved to results/t5/.t5_real_experiments/:")
    print("  - t5_real_occlusion.csv")
    print("  - t5_real_occlusion_visual.png")
    print("  - t5_real_video_frames.csv")
    print("  - t5_real_summary.json")
    print("  - t5_real_e2e_chart.png")
    print("  - t5_real_ar_keyframes.png")
    print("  - t5_real_ar_video.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())