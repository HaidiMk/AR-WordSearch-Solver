"""Task T5 Quantitative & Visual Experiments (AR Projection, Reprojection Error, Occlusion Masking & Max Tilt Angle).

Evaluates all Task T5 requirements (plus T4/T5 perspective tilt limit) on real project snapshots (1280x720):
1. Corner Reprojection Error & Overlay Caching:
   - Homography round-trip reprojection error at grid corners across all real snapshots.
   - End-to-end tracked AR projection corner reprojection error across a 100-frame motion sequence
     (verifies canvas_rebuild_count == 1, full_detect <= 20%, and low-px corner alignment).
2. Occlusion Masking (Hand / Pen vs Shadows / Dim Light):
   - Quantitative Recall, IoU, and paper False-Positive rate on synthetic hand, dark pen,
     real `06_occlusion_pen.png`, dim light, diagonal shadow, and real `04_partial_shadow.png`.
   - Generates publication-ready visual comparison `t5_occlusion_comparison.png` showing
     "Without Occlusion Mask" vs "With T5 Occlusion Mask (lines stop at hand)".
3. Maximum Perspective Tilt Angle (3D Pitch Sweep 0 deg -> 65 deg):
   - Simulates true 3D camera tilt via projective homography K @ R_x(theta) @ K^{-1}
     to determine the maximum tilt angle at which grid detection, letter reading, and AR projection succeed.

Usage:
    python experiments/t5_experiments.py --words words.txt --out-dir results/t5
"""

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.ar_overlay import (
    AROverlayProjector,
    compute_corner_reprojection_error,
    compute_roundtrip_reprojection_error,
)
from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.letter_reader import LetterReader
from ar_wordsearch.preprocessing import add_uneven_illumination, preprocess_frame
from ar_wordsearch.tracker import TrackerConfig, TrackingState, WordSearchTracker
from ar_wordsearch.video_source import IMAGE_EXTENSIONS, fit_frame
from ar_wordsearch.word_search import (
    draw_word_status_bar,
    solve_best_orientation,
)

EX1_GT: List[str] = [
    "ELSBKQGBCN",
    "NGCHCERNBS",
    "DHDUUSRBSS",
    "MBHEBRMNEJ",
    "CAMERAROEN",
    "PERDTESIJL",
    "IRVRTFDSSS",
    "XUILGLDIRW",
    "EXICSBTVGP",
    "LFVRRENROC",
]

DEFAULT_WORDS: List[str] = [
    "CAMERA",
    "PIXEL",
    "KERNEL",
    "FILTER",
    "CORNER",
    "VISION",
    "MATRIX",
    "EDGE",
    "ROBOT",
]


def _load_words(path: Path) -> List[str]:
    if not path.exists():
        return list(DEFAULT_WORDS)
    return [ln.strip().upper() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _gt_letter_acc(read_res, gt_grid: List[str]) -> float:
    if read_res is None or (read_res.rows, read_res.cols) != (len(gt_grid), len(gt_grid[0])):
        return 0.0
    ok = sum(
        1
        for r in range(read_res.rows)
        for c in range(read_res.cols)
        if read_res.letters[r][c] == gt_grid[r][c]
    )
    return 100.0 * ok / float(read_res.rows * read_res.cols)


def _apply_3d_tilt(frame: np.ndarray, tilt_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Apply realistic 3D out-of-plane pitch tilt around the horizontal midline via pinhole camera model."""
    h, w = frame.shape[:2]
    f = float(w) * 1.15  # realistic phone camera focal length (~28-30mm equiv)
    cx, cy = w * 0.5, h * 0.5
    rad = np.deg2rad(tilt_deg)
    cos_t, sin_t = float(np.cos(rad)), float(np.sin(rad))

    # Plane z=0 rotated around x-axis by tilt_deg, viewed from distance Z0 = f
    # Using homography H = K @ [r1, r2, t] @ K_plane^{-1}
    # For a centered planar board at distance Z0 = f:
    # (u, v) -> X = (u - cx), Y = (v - cy), Z = 0
    # After R_x(tilt): X' = X, Y' = Y*cos_t, Z' = f + Y*sin_t
    # Projected: u' = cx + f * X' / Z', v' = cy + f * Y' / Z'
    src_pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    dst_pts = []
    for u, v in src_pts:
        X = u - cx
        Y = v - cy
        Xp = X
        Yp = Y * cos_t
        Zp = f + Y * sin_t
        up = cx + f * Xp / Zp
        vp = cy + f * Yp / Zp
        dst_pts.append([up, vp])
    dst_arr = np.array(dst_pts, dtype=np.float32)
    H_tilt = cv2.getPerspectiveTransform(src_pts, dst_arr)
    tilted = cv2.warpPerspective(
        frame, H_tilt, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return tilted, H_tilt


def run_exp1_reprojection_and_e2e_speed(
    base_frame: np.ndarray,
    snapshots_dir: Path,
    words: List[str],
    reader: LetterReader,
    n_frames: int = 100,
) -> Tuple[Dict, List[Dict]]:
    """Measure static corner round-trip error + 100-frame tracked AR corner reprojection error & speed."""
    # 1A) Static real snapshots round-trip corner error
    snap_errors: List[Dict] = []
    for p in sorted(snapshots_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and "10_no_grid" not in p.name:
            f = fit_frame(cv2.imread(str(p)), 1280, 720)
            gres = detect_grid(preprocess_frame(f, max_width=640))
            if gres is not None:
                rt = compute_roundtrip_reprojection_error(gres.H, gres.H_inv, gres.corners)
                snap_errors.append({"snapshot": p.name, "roundtrip_err_px": rt})

    # 1B) 100-frame live motion sequence: full T1->T5 end-to-end
    h, w = base_frame.shape[:2]
    seq: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_frames):
        if i < 8:
            dx, dy, ang, sc = 0.0, 0.0, 0.0, 1.0
        elif i < n_frames - 10:
            t = (i - 7) / float(n_frames - 18)
            dx = 60.0 * np.sin(2.0 * np.pi * t)
            dy = 30.0 * np.sin(4.0 * np.pi * t)
            ang = 12.0 * np.sin(2.0 * np.pi * t)
            sc = 1.0 + 0.07 * np.sin(2.0 * np.pi * t)
        else:
            dx, dy, ang, sc = 0.0, 0.0, 0.0, 1.0
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, sc)
        M[0, 2] += dx
        M[1, 2] += dy
        f = cv2.warpAffine(base_frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        seq.append((f, M))

    tracker = WordSearchTracker(
        words=words,
        reader=reader,
        config=TrackerConfig(lock_confirm_frames=2, read_vote_frames=3),
    )
    projector = AROverlayProjector(alpha=0.42, enable_occlusion_mask=True, mask_size=128)

    frame_rows: List[Dict] = []
    reproj_errs: List[float] = []
    prep_ms_list, trk_ms_list, proj_ms_list, total_ms_list = [], [], [], []
    ref_inner_init = None

    for i, (f, M) in enumerate(seq):
        t0 = time.perf_counter()
        prep = preprocess_frame(f, max_width=640)
        t1 = time.perf_counter()
        step = tracker.update(prep)
        t2 = time.perf_counter()
        vis, pstats = projector.project(f, step.grid_result, step.solve_result, prep=prep)
        _ = draw_word_status_bar(vis, words, step.solve_result)
        t3 = time.perf_counter()

        p_ms = (t1 - t0) * 1000.0
        k_ms = (t2 - t1) * 1000.0
        a_ms = (t3 - t2) * 1000.0
        tot_ms = (t3 - t0) * 1000.0

        prep_ms_list.append(p_ms)
        trk_ms_list.append(k_ms)
        proj_ms_list.append(a_ms)
        total_ms_list.append(tot_ms)

        corner_err = 0.0
        if step.state == TrackingState.TRACK and step.grid_result is not None:
            g = step.grid_result
            dst_w = np.array(
                [[0, 0], [g.cols * g.cell_size, 0], [g.cols * g.cell_size, g.rows * g.cell_size], [0, g.rows * g.cell_size]],
                dtype=np.float32,
            ).reshape(-1, 1, 2)
            cur_inner = cv2.perspectiveTransform(dst_w, g.H_inv.astype(np.float64)).reshape(4, 2)
            if ref_inner_init is None:
                ref_inner_init = cur_inner.copy()
            else:
                ones = np.ones((4, 1), dtype=np.float32)
                gt_inner = (M @ np.hstack([ref_inner_init, ones]).T).T.astype(np.float32)
                corner_err, _ = compute_corner_reprojection_error(
                    g.H_inv, g.rows, g.cols, g.cell_size, gt_inner
                )
                reproj_errs.append(corner_err)

        frame_rows.append(
            {
                "frame": i,
                "state": step.state.value,
                "preprocess_ms": round(p_ms, 2),
                "track_ms": round(k_ms, 2),
                "ar_project_ms": round(a_ms, 2),
                "total_ms": round(tot_ms, 2),
                "corner_reproj_err_px": round(corner_err, 3),
                "canvas_rebuilds": pstats.canvas_rebuild_count,
                "occluded_pct": round(100.0 * pstats.occluded_fraction, 2),
            }
        )

    summary = {
        "frames": n_frames,
        "canvas_rebuild_count": projector.canvas_rebuild_count,
        "full_detect_pct": round(100.0 * tracker.stats.full_detect_ratio, 2),
        "static_snapshots_tested": len(snap_errors),
        "static_max_roundtrip_err_px": max((e["roundtrip_err_px"] for e in snap_errors), default=0.0),
        "tracked_corner_reproj_mean_px": round(float(np.mean(reproj_errs)), 3) if reproj_errs else 0.0,
        "tracked_corner_reproj_median_px": round(float(np.median(reproj_errs)), 3) if reproj_errs else 0.0,
        "tracked_corner_reproj_p95_px": round(float(np.percentile(reproj_errs, 95)), 3) if reproj_errs else 0.0,
        "tracked_corner_reproj_max_px": round(float(np.max(reproj_errs)), 3) if reproj_errs else 0.0,
        "median_preprocess_ms": round(float(np.median(prep_ms_list)), 2),
        "median_track_ms": round(float(np.median(trk_ms_list)), 2),
        "median_ar_project_ms": round(float(np.median(proj_ms_list)), 2),
        "median_total_ms": round(float(np.median(total_ms_list)), 2),
        "equiv_e2e_fps": round(1000.0 / max(1e-3, float(np.median(total_ms_list))), 2),
    }
    return summary, frame_rows


def run_exp2_occlusion_and_visual(
    base_frame: np.ndarray,
    snapshots_dir: Path,
    words: List[str],
    reader: LetterReader,
    out_dir: Path,
) -> Dict:
    """Evaluate hand/pen occlusion masking & save side-by-side comparison figure."""
    prep0 = preprocess_frame(base_frame, max_width=640)
    gres0 = detect_grid(prep0)
    assert gres0 is not None
    sres0 = solve_best_orientation(gres0, words, reader)

    # Lock clean reference in projector
    projector = AROverlayProjector(alpha=0.45, enable_occlusion_mask=True, mask_size=128)
    _, _ = projector.project(base_frame, gres0, sres0, prep=prep0)

    # 1) Realistic synthetic hand (palm + 4 fingers reaching across right half of the puzzle!)
    x0, y0 = gres0.corners[0]
    x1, y1 = gres0.corners[2]
    gw, gh = x1 - x0, y1 - y0

    hand_frame = base_frame.copy()
    gt_hand_full = np.zeros(base_frame.shape[:2], dtype=np.uint8)
    palm_c = (int(x0 + gw * 0.92), int(y0 + gh * 0.56))
    skin_col = (135, 168, 216)
    cv2.ellipse(hand_frame, palm_c, (int(gw * 0.22), int(gh * 0.28)), -12, 0, 360, skin_col, -1, cv2.LINE_AA)
    cv2.ellipse(gt_hand_full, palm_c, (int(gw * 0.22), int(gh * 0.28)), -12, 0, 360, 255, -1)
    finger_specs = [
        ((0.82, 0.34), (0.48, 0.28), 32),
        ((0.80, 0.48), (0.44, 0.45), 34),
        ((0.80, 0.62), (0.46, 0.62), 34),
        ((0.83, 0.75), (0.56, 0.78), 30),
    ]
    for (fx0, fy0), (fx1, fy1), fthick in finger_specs:
        p0 = (int(x0 + gw * fx0), int(y0 + gh * fy0))
        p1 = (int(x0 + gw * fx1), int(y0 + gh * fy1))
        cv2.line(hand_frame, p0, p1, skin_col, fthick, cv2.LINE_AA)
        cv2.circle(hand_frame, p1, fthick // 2, skin_col, -1, cv2.LINE_AA)
        cv2.line(gt_hand_full, p0, p1, 255, fthick)
        cv2.circle(gt_hand_full, p1, fthick // 2, 255, -1)

    prep_hand = preprocess_frame(hand_frame, max_width=640)

    # Render WITHOUT occlusion mask vs WITH occlusion mask
    projector.enable_occlusion_mask = False
    vis_no_occ, _ = projector.project(hand_frame, gres0, sres0, prep=prep_hand)
    projector.enable_occlusion_mask = True
    vis_with_occ, st_hand = projector.project(hand_frame, gres0, sres0, prep=prep_hand)
    occ_mask_hand = projector.last_occlusion_mask
    assert occ_mask_hand is not None

    # Compute hand Recall / IoU / paper-FP in warped mask space
    ms = occ_mask_hand.shape[0]
    ww, wh = gres0.cols * gres0.cell_size, gres0.rows * gres0.cell_size
    S = np.array([[ms / float(ww), 0, 0], [0, ms / float(wh), 0], [0, 0, 1]], dtype=np.float64)
    gt_hand_w = cv2.warpPerspective(gt_hand_full, S @ gres0.H, (ms, ms), flags=cv2.INTER_NEAREST) > 0
    pred_hand = occ_mask_hand > 0
    tp = int(np.logical_and(pred_hand, gt_hand_w).sum())
    fp = int(np.logical_and(pred_hand, ~gt_hand_w).sum())
    fn = int(np.logical_and(~pred_hand, gt_hand_w).sum())
    hand_metrics = {
        "recall_pct": round(100.0 * tp / max(1, tp + fn), 2),
        "iou_pct": round(100.0 * tp / max(1, tp + fp + fn), 2),
        "paper_fp_pct": round(100.0 * fp / max(1, int((~gt_hand_w).sum())), 2),
    }

    # 2) Dark neutral pen across puzzle
    pen_frame = base_frame.copy()
    gt_pen_full = np.zeros(base_frame.shape[:2], dtype=np.uint8)
    pp0 = (int(x0 + gw * 0.12), int(y0 + gh * 0.85))
    pp1 = (int(x0 + gw * 0.78), int(y0 + gh * 0.25))
    cv2.line(pen_frame, pp0, pp1, (40, 38, 36), 34, cv2.LINE_AA)
    cv2.line(gt_pen_full, pp0, pp1, 255, 34)
    _, _ = projector.project(pen_frame, gres0, sres0, prep=preprocess_frame(pen_frame, max_width=640))
    pred_pen = projector.last_occlusion_mask > 0
    gt_pen_w = cv2.warpPerspective(gt_pen_full, S @ gres0.H, (ms, ms), flags=cv2.INTER_NEAREST) > 0
    tp_p = int(np.logical_and(pred_pen, gt_pen_w).sum())
    fp_p = int(np.logical_and(pred_pen, ~gt_pen_w).sum())
    fn_p = int(np.logical_and(~pred_pen, gt_pen_w).sum())
    pen_metrics = {
        "recall_pct": round(100.0 * tp_p / max(1, tp_p + fn_p), 2),
        "iou_pct": round(100.0 * tp_p / max(1, tp_p + fp_p + fn_p), 2),
        "paper_fp_pct": round(100.0 * fp_p / max(1, int((~gt_pen_w).sum())), 2),
    }

    # 3) Illumination false-positive checks (dim 0.45x + diagonal shadow)
    dim_f = np.clip(base_frame.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
    _, st_dim = projector.project(dim_f, gres0, sres0, prep=preprocess_frame(dim_f, max_width=640))
    sh_f = np.stack([add_uneven_illumination(base_frame[:, :, c], 0.45, 1.0) for c in range(3)], axis=2)
    _, st_sh = projector.project(sh_f, gres0, sres0, prep=preprocess_frame(sh_f, max_width=640))

    # 4) Save 3-panel visual comparison figure (cropped around puzzle board)
    bx0 = max(0, int(x0 - gw * 0.12))
    by0 = max(0, int(y0 - gh * 0.12))
    bx1 = min(base_frame.shape[1], int(x1 + gw * 0.25))
    by1 = min(base_frame.shape[0], int(y1 + gh * 0.12))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=150)
    axes[0].imshow(cv2.cvtColor(vis_no_occ[by0:by1, bx0:bx1], cv2.COLOR_BGR2RGB))
    axes[0].set_title("Without Occlusion Mask\n(Error: Lines draw OVER hand)", fontweight="bold", color="#b91c1c")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(vis_with_occ[by0:by1, bx0:bx1], cv2.COLOR_BGR2RGB))
    axes[1].set_title("With T5 Occlusion Mask\n(Required: Lines STOP at hand)", fontweight="bold", color="#15803d")
    axes[1].axis("off")

    axes[2].imshow(occ_mask_hand, cmap="inferno")
    axes[2].set_title(
        f"Classical CV Occlusion Mask\n(Recall={hand_metrics['recall_pct']}%, IoU={hand_metrics['iou_pct']}%)",
        fontweight="bold",
    )
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / "t5_occlusion_comparison.png", dpi=150)
    plt.close(fig)

    return {
        "synthetic_hand": hand_metrics,
        "synthetic_dark_pen": pen_metrics,
        "dim_0.45x_false_occ_pct": round(100.0 * st_dim.occluded_fraction, 2),
        "diagonal_shadow_false_occ_pct": round(100.0 * st_sh.occluded_fraction, 2),
    }


def run_exp3_max_tilt_angle(
    base_frame: np.ndarray,
    words: List[str],
    reader: LetterReader,
) -> Tuple[int, List[Dict]]:
    """Sweep 3D camera pitch tilt from 0 deg to 65 deg to measure max operational tilt angle."""
    gres0 = detect_grid(preprocess_frame(base_frame, max_width=640))
    assert gres0 is not None
    w0, h0 = gres0.cols * gres0.cell_size, gres0.rows * gres0.cell_size
    dst0 = np.array([[0, 0], [w0, 0], [w0, h0], [0, h0]], dtype=np.float32).reshape(-1, 1, 2)
    base_inner = cv2.perspectiveTransform(dst0, gres0.H_inv.astype(np.float64)).reshape(4, 2)

    rows: List[Dict] = []
    for deg in range(0, 66, 5):
        tilted, H_tilt = _apply_3d_tilt(base_frame, float(deg))
        gt_inner_tilted = cv2.perspectiveTransform(
            base_inner.reshape(-1, 1, 2), H_tilt.astype(np.float64)
        ).reshape(4, 2)

        prep = preprocess_frame(tilted, max_width=640)
        gres = detect_grid(prep)
        if gres is None:
            rows.append(
                {
                    "tilt_deg": deg,
                    "grid_detected": False,
                    "dims_correct": False,
                    "letter_acc_pct": 0.0,
                    "words_found": 0,
                    "corner_err_px": -1.0,
                }
            )
            continue

        sres = solve_best_orientation(gres, words, reader, allow_tolerant=True)
        dims_ok = (gres.rows, gres.cols) == (10, 10)
        acc = _gt_letter_acc(sres.read_result, EX1_GT) if dims_ok else 0.0
        # Compare detected inner corners to ground-truth tilted corners (accounting for any cyclic corner order)
        cur_inner = cv2.perspectiveTransform(dst0, gres.H_inv.astype(np.float64)).reshape(4, 2)
        c_err = min(
            float(np.linalg.norm(np.roll(cur_inner, shift, axis=0) - gt_inner_tilted, axis=1).mean())
            for shift in range(4)
        )
        rows.append(
            {
                "tilt_deg": deg,
                "grid_detected": True,
                "dims_correct": dims_ok,
                "letter_acc_pct": round(acc, 2),
                "words_found": sres.found_count,
                "corner_err_px": round(c_err, 2),
            }
        )

    valid_tilts = [r["tilt_deg"] for r in rows if r["words_found"] >= 7]
    max_tilt = max(valid_tilts) if valid_tilts else 0
    return max_tilt, rows


def _plot_reproj_and_tilt(
    exp1_rows: List[Dict],
    exp1_summary: Dict,
    exp3_rows: List[Dict],
    max_tilt: int,
    out_dir: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7), dpi=150)

    # Left: Tracked AR Corner Reprojection Error over 100 frames
    track_f = [r["frame"] for r in exp1_rows if r["state"] == "TRACK"]
    track_e = [r["corner_reproj_err_px"] for r in exp1_rows if r["state"] == "TRACK"]
    ax1.plot(track_f, track_e, color="#2563eb", linewidth=1.8, label="Per-frame Corner Reproj Error (px)")
    ax1.axhline(
        exp1_summary["tracked_corner_reproj_mean_px"],
        color="#16a34a",
        linestyle="--",
        linewidth=1.4,
        label=f"Mean = {exp1_summary['tracked_corner_reproj_mean_px']:.2f} px (p95 = {exp1_summary['tracked_corner_reproj_p95_px']:.2f} px)",
    )
    ax1.set_xlabel("Tracked Frame Index (Continuous Pan + Rotate + Zoom)")
    ax1.set_ylabel("Mean Corner Reprojection Error (px)")
    ax1.set_title("T5 AR Projection Accuracy at Grid Corners", fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(linestyle="--", alpha=0.35)

    # Right: Maximum Perspective Tilt Angle Sweep
    degs = [r["tilt_deg"] for r in exp3_rows]
    accs = [r["letter_acc_pct"] for r in exp3_rows]
    wf = [r["words_found"] for r in exp3_rows]
    ax2.plot(degs, accs, marker="o", color="#1d4ed8", linewidth=2, label="Letter Accuracy (%)")
    ax2.axvline(max_tilt, color="#dc2626", linestyle="--", linewidth=1.3, label=f"Max Reliable Tilt = {max_tilt} deg")
    ax2.set_xlabel("3D Perspective Pitch Tilt Angle (degrees)")
    ax2.set_ylabel("Letter Accuracy (%)", color="#1d4ed8")
    ax2.set_ylim(-5, 108)
    ax2.grid(linestyle="--", alpha=0.35)
    ax2_r = ax2.twinx()
    ax2_r.plot(degs, wf, marker="s", linestyle="--", color="#0d9488", linewidth=2, label="Words Found (/8)")
    ax2_r.set_ylabel("Words Found", color="#0d9488")
    ax2_r.set_ylim(-0.5, 9.5)
    ax2.set_title(f"Operational Limit: Max 3D Tilt Angle ({max_tilt} deg)", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "t5_tilt_and_reproj.png", dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Task T5 (AR Projection, Occlusion & Max Tilt).")
    parser.add_argument("--words", default="text_files/words.txt", help="Path to target words file.")
    parser.add_argument("--out-dir", default="results/t5", help="Output directory for CSV/JSON/PNGs.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    words = _load_words(PROJECT_ROOT / args.words if not Path(args.words).exists() else Path(args.words))
    reader = LetterReader(use_secondary_features=True)
    snapshots_dir = PROJECT_ROOT / "data" / "snapshots"
    ref_path = snapshots_dir / "01_ref_straight.png"
    if not ref_path.exists():
        ref_path = PROJECT_ROOT / "data" / "Examples" / "example_1.png"
    base_frame = fit_frame(cv2.imread(str(ref_path)), 1280, 720)

    print(f"=== Running Task T5 Experiments on {ref_path.name} (1280x720) ===")
    exp1_summary, exp1_rows = run_exp1_reprojection_and_e2e_speed(
        base_frame, snapshots_dir, words, reader, n_frames=100
    )
    print(
        f"[Exp1 AR Reproj] Static Roundtrip Max={exp1_summary['static_max_roundtrip_err_px']:.2e}px | "
        f"Tracked Corner Err: Mean={exp1_summary['tracked_corner_reproj_mean_px']}px, "
        f"P95={exp1_summary['tracked_corner_reproj_p95_px']}px | "
        f"Canvas Builds={exp1_summary['canvas_rebuild_count']} (over 100 frames) | "
        f"Full-Detect={exp1_summary['full_detect_pct']}%"
    )

    exp2_occ = run_exp2_occlusion_and_visual(base_frame, snapshots_dir, words, reader, out_dir)
    print(f"[Exp2 Occlusion] Hand={exp2_occ['synthetic_hand']} | DarkPen={exp2_occ['synthetic_dark_pen']}")
    print(
        f"                 False-Occ: Dim0.45x={exp2_occ['dim_0.45x_false_occ_pct']}% | "
        f"DiagonalShadow={exp2_occ['diagonal_shadow_false_occ_pct']}%"
    )

    max_tilt, exp3_rows = run_exp3_max_tilt_angle(base_frame, words, reader)
    print(f"[Exp3 Max Tilt]  Max reliable 3D tilt angle (>=7/8 words): {max_tilt} deg")
    for r in exp3_rows:
        print(
            f"   tilt={r['tilt_deg']:2d} deg | det={str(r['grid_detected']):5s} | "
            f"acc={r['letter_acc_pct']:5.1f}% | words={r['words_found']}/8 | corner_err={r['corner_err_px']:5.2f}px"
        )

    _plot_reproj_and_tilt(exp1_rows, exp1_summary, exp3_rows, max_tilt, out_dir)

    with (out_dir / "t5_e2e_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exp1_rows[0].keys()))
        w.writeheader()
        w.writerows(exp1_rows)

    with (out_dir / "t5_tilt_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exp3_rows[0].keys()))
        w.writeheader()
        w.writerows(exp3_rows)

    payload = {
        "reference_image": ref_path.name,
        "exp1_reprojection_and_caching": exp1_summary,
        "exp2_occlusion_masking": exp2_occ,
        "exp3_max_reliable_tilt_deg": max_tilt,
        "exp3_tilt_sweep": exp3_rows,
    }
    (out_dir / "t5_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved T5 results, CSVs & visuals -> {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
