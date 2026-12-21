"""Task T4 Quantitative & Visual Experiments (Tracking, Speedup, Jitter, Occlusion, Blur Gate & Min Cell Size).

Evaluates all Task T4 requirements on real project snapshots (1280x720):
1. Speedup & Full-Detect Ratio: T3 Per-Frame vs T4 5-State Tracker over a 100-frame
   realistic pan/rotate/zoom video synthesized from real snapshot `01_ref_straight.png`
   (verifies full_detect_ratio <= 20%, Median FPS speedup, and sub-pixel/low-px tracking error).
2. Anti-Jitter Stability: Adaptive EMA Smoothing OFF vs ON under micro hand-shake + noise.
3. Robustness Stress Tests:
   - Motion Blur Gate (real `09_motion_blur_real.png` + synthetic directional blur).
   - Temporal Voting (1-frame vs 3-frame consensus under heavy sensor noise sigma=28).
   - Partial Occlusion (25% & 35% solid hand/pen cover during TRACK -> 0 full detects).
   - Full Occlusion & Fast Re-Acquisition (TRACK -> LOST -> TRACK latency & ORB/T2 method, 0 re-reads).
4. Minimum Readable Cell Size (px): distance/scale sweep from ~55 px down to ~14 px per cell.

Usage:
    python experiments/t4_experiments.py --words words.txt --out-dir results/t4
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

from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.letter_reader import LetterReader
from ar_wordsearch.preprocessing import (
    add_gaussian_noise,
    apply_synthetic_motion_blur,
    preprocess_frame,
)
from ar_wordsearch.tracker import (
    TrackerConfig,
    TrackingState,
    WordSearchTracker,
    assess_grid_sharpness,
)
from ar_wordsearch.video_source import fit_frame
from ar_wordsearch.word_search import solve_best_orientation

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


def _transform_frame(
    base_frame: np.ndarray,
    dx: float = 0.0,
    dy: float = 0.0,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    occlude_rect: Tuple[int, int, int, int] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = base_frame.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, scale)
    M[0, 2] += dx
    M[1, 2] += dy
    out = cv2.warpAffine(
        base_frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    if occlude_rect is not None:
        x0, y0, x1, y1 = occlude_rect
        cv2.rectangle(out, (x0, y0), (x1, y1), (42, 52, 74), -1)
    return out, M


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


def run_exp1_speedup_and_tracking(
    base_frame: np.ndarray,
    words: List[str],
    reader: LetterReader,
    n_frames: int = 100,
) -> Tuple[Dict, List[Dict]]:
    """Compare T3 per-frame pipeline vs T4 5-state tracker on a 100-frame motion sequence."""
    # Pre-generate sequence so capture/synthesis overhead does not bias timings
    seq: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_frames):
        if i < 8:
            dx, dy, ang, sc = 0.0, 0.0, 0.0, 1.0
        elif i < n_frames - 10:
            t = (i - 7) / float(n_frames - 18)
            dx = 65.0 * np.sin(2.0 * np.pi * t)
            dy = 35.0 * np.sin(4.0 * np.pi * t)
            ang = 12.0 * np.sin(2.0 * np.pi * t)
            sc = 1.0 + 0.08 * np.sin(2.0 * np.pi * t)
        else:
            dx, dy, ang, sc = 0.0, 0.0, 0.0, 1.0
        seq.append(_transform_frame(base_frame, dx=dx, dy=dy, angle_deg=ang, scale=sc))

    # --- Baseline: T3 Per-Frame (run on first 20 frames to avoid slowness; extrapolate per-frame median) ---
    t3_times_ms: List[float] = []
    for i in range(min(20, n_frames)):
        f, _ = seq[i]
        t0 = time.perf_counter()
        prep = preprocess_frame(f, max_width=640)
        gres = detect_grid(prep)
        if gres is not None:
            solve_best_orientation(gres, words, reader, allow_tolerant=True)
        t3_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # --- T4 5-State Tracker (all n_frames) ---
    tracker = WordSearchTracker(
        words=words,
        reader=reader,
        config=TrackerConfig(lock_confirm_frames=2, read_vote_frames=3),
    )
    frame_rows: List[Dict] = []
    t4_times_ms: List[float] = []
    track_times_ms: List[float] = []
    track_errs: List[float] = []
    ref_init_corners = None

    for i, (f, M) in enumerate(seq):
        t0 = time.perf_counter()
        prep = preprocess_frame(f, max_width=640)
        step = tracker.update(prep)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        t4_times_ms.append(dt_ms)

        err_px = 0.0
        if step.state == TrackingState.TRACK and step.grid_result is not None:
            track_times_ms.append(dt_ms)
            if ref_init_corners is None:
                ref_init_corners = step.grid_result.corners.copy()
            else:
                ones = np.ones((4, 1), dtype=np.float32)
                expected = (M @ np.hstack([ref_init_corners, ones]).T).T.astype(np.float32)
                err_px = float(np.linalg.norm(step.grid_result.corners - expected, axis=1).mean())
                track_errs.append(err_px)

        frame_rows.append(
            {
                "frame": i,
                "state": step.state.value,
                "time_ms": round(dt_ms, 2),
                "did_full_detect": int(step.did_full_detect),
                "inliers": step.inlier_count,
                "track_err_px": round(err_px, 3),
            }
        )

    med_t3_ms = float(np.median(t3_times_ms))
    med_t4_ms = float(np.median(t4_times_ms))
    med_track_ms = float(np.median(track_times_ms)) if track_times_ms else med_t4_ms
    fps_t3 = 1000.0 / max(1e-3, med_t3_ms)
    fps_t4 = 1000.0 / max(1e-3, med_t4_ms)
    fps_track = 1000.0 / max(1e-3, med_track_ms)

    summary = {
        "frames": n_frames,
        "t3_median_ms": round(med_t3_ms, 2),
        "t3_equiv_fps": round(fps_t3, 2),
        "t4_overall_median_ms": round(med_t4_ms, 2),
        "t4_overall_equiv_fps": round(fps_t4, 2),
        "t4_track_median_ms": round(med_track_ms, 2),
        "t4_track_equiv_fps": round(fps_track, 2),
        "speedup_factor": round(med_t3_ms / max(1e-3, med_t4_ms), 2),
        "full_detect_frames": tracker.stats.full_detect_frames,
        "full_detect_pct": round(100.0 * tracker.stats.full_detect_ratio, 2),
        "full_detect_pass_le_20pct": tracker.stats.full_detect_ratio <= 0.20,
        "mean_track_error_px": round(float(np.mean(track_errs)), 3) if track_errs else 0.0,
        "max_track_error_px": round(float(np.max(track_errs)), 3) if track_errs else 0.0,
        "words_found": tracker._locked_solve.found_count if tracker._locked_solve else 0,
        "state_counts": dict(tracker.stats.state_counts),
    }
    return summary, frame_rows


def run_exp2_jitter(base_frame: np.ndarray, words: List[str], reader: LetterReader) -> Dict:
    """Measure RMS & Max corner jitter under micro hand-shake + noise (Smoothing OFF vs ON)."""
    rng = np.random.default_rng(77)
    jitter_frames: List[np.ndarray] = []
    for k in range(30):
        jx = float(rng.normal(0.0, 0.9))
        jy = float(rng.normal(0.0, 0.9))
        f, _ = _transform_frame(base_frame, dx=jx, dy=jy)
        f = add_gaussian_noise(f, sigma=8.0, seed=500 + k)
        jitter_frames.append(f)

    out = {}
    for label, smooth_flag in [("smoothing_off", False), ("smoothing_on", True)]:
        trk = WordSearchTracker(
            words=words,
            reader=reader,
            config=TrackerConfig(
                lock_confirm_frames=2,
                read_vote_frames=2,
                enable_smoothing=smooth_flag,
            ),
        )
        for _ in range(4):
            trk.update(preprocess_frame(base_frame, max_width=640))

        corners_list: List[np.ndarray] = []
        for f in jitter_frames:
            st = trk.update(preprocess_frame(f, max_width=640))
            if st.state == TrackingState.TRACK and st.grid_result is not None:
                corners_list.append(st.grid_result.corners.copy())

        arr = np.stack(corners_list, axis=0)
        diffs = np.linalg.norm(np.diff(arr, axis=0), axis=2)  # (T-1, 4)
        per_frame_jump = diffs.mean(axis=1)
        out[label] = {
            "rms_jitter_px": round(float(np.sqrt(np.mean(diffs ** 2))), 3),
            "max_jump_px": round(float(np.max(diffs)), 3),
            "series": [round(float(x), 3) for x in per_frame_jump],
        }

    raw_rms = out["smoothing_off"]["rms_jitter_px"]
    sm_rms = out["smoothing_on"]["rms_jitter_px"]
    out["jitter_reduction_pct"] = round(100.0 * (raw_rms - sm_rms) / max(1e-6, raw_rms), 1)
    return out


def run_exp3_robustness(
    base_frame: np.ndarray,
    blur_real_path: Path,
    words: List[str],
    reader: LetterReader,
) -> Dict:
    """Test Motion Blur Gate, Temporal Voting, 25%/35% Partial Occlusion & Full Occlusion Re-Acq."""
    res: Dict = {}

    # 3A) Motion Blur Gate on real 09_motion_blur_real.png + synthetic blur
    blur_results = {}
    if blur_real_path.exists():
        bf = fit_frame(cv2.imread(str(blur_real_path)), 1280, 720)
        gres_b = detect_grid(preprocess_frame(bf, max_width=640))
        if gres_b is not None:
            lap, ratio = assess_grid_sharpness(gres_b.warped_gray)
            cfg = TrackerConfig()
            rejected = (lap < cfg.min_warped_blur) or (ratio < cfg.min_grad_axis_ratio)
            blur_results["real_09_motion_blur"] = {
                "warped_lap": round(lap, 2),
                "sobel_axis_ratio": round(ratio, 3),
                "rejected_by_gate": bool(rejected),
            }
    syn_b = apply_synthetic_motion_blur(base_frame, kernel_size=15, angle=0.0)
    gres_sb = detect_grid(preprocess_frame(syn_b, max_width=640))
    if gres_sb is not None:
        lap, ratio = assess_grid_sharpness(gres_sb.warped_gray)
        cfg = TrackerConfig()
        rejected = (lap < cfg.min_warped_blur) or (ratio < cfg.min_grad_axis_ratio)
        blur_results["synthetic_blur_k15"] = {
            "warped_lap": round(lap, 2),
            "sobel_axis_ratio": round(ratio, 3),
            "rejected_by_gate": bool(rejected),
        }
    res["blur_gate"] = blur_results

    # 3B) Temporal Voting (1-frame vs 3-frame) under heavy sensor noise (sigma=28)
    noisy_frames = [add_gaussian_noise(base_frame, sigma=28.0, seed=800 + k) for k in range(5)]
    vote_cmp = {}
    for v_n in (1, 3):
        trk = WordSearchTracker(
            words=words,
            reader=reader,
            config=TrackerConfig(
                lock_confirm_frames=1,
                read_vote_frames=v_n,
                min_warped_blur=40.0,
                min_grad_axis_ratio=0.35,
            ),
        )
        for nf in noisy_frames:
            st = trk.update(preprocess_frame(nf, max_width=640))
            if st.state == TrackingState.TRACK:
                break
        acc = _gt_letter_acc(trk._locked_solve.read_result if trk._locked_solve else None, EX1_GT)
        wf = trk._locked_solve.found_count if trk._locked_solve else 0
        vote_cmp[f"vote_{v_n}_frames"] = {
            "letter_acc_pct": round(acc, 2),
            "words_found": wf,
        }
    res["temporal_voting_noisy_sigma28"] = vote_cmp

    # 3C) Partial Occlusion (25% & 35%) + Full Occlusion & Fast Re-Acquisition
    gres0 = detect_grid(preprocess_frame(base_frame, max_width=640))
    assert gres0 is not None
    x_min, y_min = gres0.corners.min(axis=0)
    x_max, y_max = gres0.corners.max(axis=0)
    gw = x_max - x_min

    occ_stats = {}
    for frac in (0.25, 0.35):
        trk = WordSearchTracker(
            words=words,
            reader=reader,
            config=TrackerConfig(lock_confirm_frames=2, read_vote_frames=2),
        )
        for _ in range(4):
            trk.update(preprocess_frame(base_frame, max_width=640))
        det_before = trk.stats.full_detect_frames
        stayed = 0
        min_inl = 999
        rect = (int(x_min), int(y_min) - 10, int(x_min + gw * frac), int(y_max) + 10)
        for i in range(15):
            f, _ = _transform_frame(base_frame, dx=2.0 * i, dy=1.0 * i, occlude_rect=rect)
            st = trk.update(preprocess_frame(f, max_width=640))
            if st.state == TrackingState.TRACK:
                stayed += 1
                min_inl = min(min_inl, st.inlier_count)
        occ_stats[f"occlude_{int(frac * 100)}pct"] = {
            "frames_tracked": stayed,
            "frames_tested": 15,
            "extra_full_detects": trk.stats.full_detect_frames - det_before,
            "min_inliers": min_inl if min_inl < 999 else 0,
        }
    res["partial_occlusion"] = occ_stats

    # 3D) Full Occlusion (5 blank frames) -> Re-Acquisition latency
    trk = WordSearchTracker(
        words=words,
        reader=reader,
        config=TrackerConfig(lock_confirm_frames=2, read_vote_frames=2),
    )
    for _ in range(4):
        trk.update(preprocess_frame(base_frame, max_width=640))
    reads_before = trk.stats.read_frames
    blank = np.full_like(base_frame, 35)
    entered_lost = False
    for _ in range(5):
        st = trk.update(preprocess_frame(blank, max_width=640))
        if st.state == TrackingState.LOST:
            entered_lost = True

    f_return, _ = _transform_frame(base_frame, dx=45.0, dy=-25.0, angle_deg=7.0)
    t0 = time.perf_counter()
    st_ret = trk.update(preprocess_frame(f_return, max_width=640))
    reacq_ms = (time.perf_counter() - t0) * 1000.0
    res["full_occlusion_reacq"] = {
        "entered_lost": entered_lost,
        "reacquired_in_1_frame": st_ret.state == TrackingState.TRACK,
        "reacq_method": st_ret.reacq_method,
        "reacq_ms": round(reacq_ms, 2),
        "extra_reads_needed": trk.stats.read_frames - reads_before,
    }
    return res


def run_exp4_min_cell_size(
    base_frame: np.ndarray,
    words: List[str],
    reader: LetterReader,
) -> List[Dict]:
    """Sweep camera zoom/distance to determine the minimum readable cell size (in camera px)."""
    gres0 = detect_grid(preprocess_frame(base_frame, max_width=640))
    assert gres0 is not None
    base_side = float(np.linalg.norm(gres0.corners[1] - gres0.corners[0]))
    base_cell_px = base_side / float(gres0.cols)

    rows: List[Dict] = []
    for scale in (1.00, 0.85, 0.70, 0.58, 0.48, 0.40, 0.33, 0.27):
        f, _ = _transform_frame(base_frame, scale=scale)
        prep = preprocess_frame(f, max_width=640)
        gres = detect_grid(prep)
        cell_px = base_cell_px * scale
        if gres is None:
            rows.append(
                {
                    "scale": scale,
                    "cell_px": round(cell_px, 1),
                    "grid_detected": False,
                    "dims_correct": False,
                    "letter_acc_pct": 0.0,
                    "words_found": 0,
                }
            )
            continue
        sres = solve_best_orientation(gres, words, reader, allow_tolerant=True)
        dims_ok = (gres.rows, gres.cols) == (10, 10)
        acc = _gt_letter_acc(sres.read_result, EX1_GT) if dims_ok else 0.0
        rows.append(
            {
                "scale": scale,
                "cell_px": round(cell_px, 1),
                "grid_detected": True,
                "dims_correct": dims_ok,
                "letter_acc_pct": round(acc, 2),
                "words_found": sres.found_count,
            }
        )
    return rows


def _plot_charts(
    exp1_summary: Dict,
    exp1_rows: List[Dict],
    exp2_jitter: Dict,
    exp4_rows: List[Dict],
    out_dir: Path,
) -> None:
    # Chart 1: Per-frame Latency + State timeline + T3 vs T4 Speedup
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
    frames = [r["frame"] for r in exp1_rows]
    times = [r["time_ms"] for r in exp1_rows]
    states = [r["state"] for r in exp1_rows]
    state_colors = {
        "SEARCH": "#3b82f6",
        "LOCK": "#eab308",
        "READ": "#06b6d4",
        "TRACK": "#16a34a",
        "LOST": "#dc2626",
    }
    colors = [state_colors.get(s, "#64748b") for s in states]
    ax1.bar(frames, times, color=colors, width=0.9)
    ax1.axhline(66.7, color="#dc2626", linestyle="--", linewidth=1.3, label="15 FPS budget (66.7 ms)")
    ax1.set_xlabel("Frame Index")
    ax1.set_ylabel("Processing Time (ms)")
    ax1.set_title(
        f"T4 Per-Frame Latency & States (Full Detect = {exp1_summary['full_detect_pct']}% <= 20%)",
        fontweight="bold",
    )
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Bar comparison T3 vs T4 Equivalent FPS
    labels = ["T3 Per-Frame\n(No Tracking)", "T4 Overall\n(100 frames)", "T4 TRACK State\n(LK Optical Flow)"]
    fps_vals = [
        exp1_summary["t3_equiv_fps"],
        exp1_summary["t4_overall_equiv_fps"],
        exp1_summary["t4_track_equiv_fps"],
    ]
    bars = ax2.bar(labels, fps_vals, color=["#64748b", "#2563eb", "#16a34a"], width=0.52)
    ax2.axhline(15.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Target >= 15 FPS")
    for b, val in zip(bars, fps_vals):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            val + 1.5,
            f"{val:.1f} FPS",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )
    ax2.set_ylabel("Equivalent Processing FPS")
    ax2.set_title(f"Real-Time Speedup ({exp1_summary['speedup_factor']}x Faster)", fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / "t4_performance_and_states.png", dpi=150)
    plt.close(fig)

    # Chart 2: Jitter reduction + Min Readable Cell Size
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=150)
    s_off = exp2_jitter["smoothing_off"]["series"]
    s_on = exp2_jitter["smoothing_on"]["series"]
    ax1.plot(s_off, marker="o", markersize=3.5, color="#dc2626", label=f"Raw LK (RMS={exp2_jitter['smoothing_off']['rms_jitter_px']:.2f} px)")
    ax1.plot(s_on, marker="s", markersize=3.5, color="#16a34a", label=f"Adaptive EMA (RMS={exp2_jitter['smoothing_on']['rms_jitter_px']:.2f} px)")
    ax1.set_xlabel("Frame Step (Micro Hand-Shake + Noise)")
    ax1.set_ylabel("Mean Corner Jump (px)")
    ax1.set_title(f"Anti-Jitter Smoothing (-{exp2_jitter['jitter_reduction_pct']}% RMS Jitter)", fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(linestyle="--", alpha=0.35)

    cpx = [r["cell_px"] for r in exp4_rows]
    accs = [r["letter_acc_pct"] for r in exp4_rows]
    wf = [r["words_found"] for r in exp4_rows]
    ax2.plot(cpx, accs, marker="o", color="#1d4ed8", linewidth=2, label="Letter Accuracy (%)")
    ax2.set_xlabel("Camera Cell Size (px)")
    ax2.set_ylabel("Letter Accuracy (%)", color="#1d4ed8")
    ax2.set_ylim(-5, 108)
    ax2.invert_xaxis()
    ax2.grid(linestyle="--", alpha=0.35)
    ax2_r = ax2.twinx()
    ax2_r.plot(cpx, wf, marker="s", linestyle="--", color="#0d9488", linewidth=2, label="Words Found (/8)")
    ax2_r.set_ylabel("Words Found", color="#0d9488")
    ax2_r.set_ylim(-0.5, 9.5)
    ax2.set_title("Operational Limit: Minimum Readable Cell Size (px)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "t4_jitter_and_min_cell.png", dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Task T4 (Tracking & Robustness).")
    parser.add_argument("--words", default="text_files/words.txt", help="Path to target words file.")
    parser.add_argument("--out-dir", default="results/t4", help="Output folder for CSV/JSON/PNGs.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    words = _load_words(PROJECT_ROOT / args.words if not Path(args.words).exists() else Path(args.words))
    reader = LetterReader(use_secondary_features=True)

    ref_path = PROJECT_ROOT / "data" / "snapshots" / "01_ref_straight.png"
    if not ref_path.exists():
        ref_path = PROJECT_ROOT / "data" / "Examples" / "example_1.png"
    base_frame = fit_frame(cv2.imread(str(ref_path)), 1280, 720)
    blur_real_path = PROJECT_ROOT / "data" / "snapshots" / "09_motion_blur_real.png"

    print(f"=== Running Task T4 Experiments on {ref_path.name} (1280x720) ===")
    exp1_summary, exp1_rows = run_exp1_speedup_and_tracking(base_frame, words, reader, n_frames=100)
    print(
        f"[Exp1 Speedup] T3={exp1_summary['t3_median_ms']}ms ({exp1_summary['t3_equiv_fps']} FPS) -> "
        f"T4={exp1_summary['t4_overall_median_ms']}ms ({exp1_summary['t4_overall_equiv_fps']} FPS) | "
        f"Speedup={exp1_summary['speedup_factor']}x | Full-Detect={exp1_summary['full_detect_pct']}% "
        f"(PASS<=20%: {exp1_summary['full_detect_pass_le_20pct']}) | MeanErr={exp1_summary['mean_track_error_px']}px"
    )

    exp2_jitter = run_exp2_jitter(base_frame, words, reader)
    print(
        f"[Exp2 Jitter]  Raw RMS={exp2_jitter['smoothing_off']['rms_jitter_px']}px -> "
        f"Smoothed RMS={exp2_jitter['smoothing_on']['rms_jitter_px']}px "
        f"(-{exp2_jitter['jitter_reduction_pct']}%)"
    )

    exp3_robust = run_exp3_robustness(base_frame, blur_real_path, words, reader)
    print(f"[Exp3 Robust]  BlurGate={exp3_robust['blur_gate']}")
    print(f"               Voting(sigma=28)={exp3_robust['temporal_voting_noisy_sigma28']}")
    print(f"               PartialOcclusion={exp3_robust['partial_occlusion']}")
    print(f"               FullOcclusionReAcq={exp3_robust['full_occlusion_reacq']}")

    exp4_rows = run_exp4_min_cell_size(base_frame, words, reader)
    readable_cells = [r["cell_px"] for r in exp4_rows if r["words_found"] >= 7]
    min_cell_px = min(readable_cells) if readable_cells else None
    print(f"[Exp4 MinCell] Min cell size for >=7/8 words: {min_cell_px} px")
    for r in exp4_rows:
        print(
            f"   scale={r['scale']:.2f} | cell={r['cell_px']:4.1f}px | det={str(r['grid_detected']):5s} "
            f"| acc={r['letter_acc_pct']:5.1f}% | words={r['words_found']}/8"
        )

    _plot_charts(exp1_summary, exp1_rows, exp2_jitter, exp4_rows, out_dir)

    with (out_dir / "t4_tracking_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exp1_rows[0].keys()))
        w.writeheader()
        w.writerows(exp1_rows)

    with (out_dir / "t4_min_cell_size.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exp4_rows[0].keys()))
        w.writeheader()
        w.writerows(exp4_rows)

    payload = {
        "reference_image": ref_path.name,
        "exp1_speedup_and_tracking": exp1_summary,
        "exp2_anti_jitter": exp2_jitter,
        "exp3_robustness": exp3_robust,
        "exp4_min_cell_size_px": min_cell_px,
        "exp4_sweep": exp4_rows,
    }
    (out_dir / "t4_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved T4 results, CSVs & charts -> {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
