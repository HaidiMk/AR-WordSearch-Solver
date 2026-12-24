"""T3 quantitative & visual experiments: Confusion Matrix, Error Analysis & Word Search.

Evaluates all Task T3 requirements on the project Examples and captured snapshots:
1. Baseline (Template Matching NCC only) vs Enhanced (NCC + Secondary Features:
   Holes, Aspect Ratio, Symmetry, Left Stem & Corners) across every cell.
2. Full 26x26 Confusion Matrix for both modes + Top confused letter pairs.
3. Concrete error analysis (>= 5 real errors with Top-3 candidates and shape features).
4. 4-rotation orientation selection + Exact & Tolerant 8-direction word search
   (verifying 0 false positives on absent word ROBOT).

Usage:
    python experiments/t3/t3_experiments.py --out-dir results/t3
"""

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
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.grid_detector import detect_grid, draw_grid_overlay
from ar_wordsearch.letter_reader import LETTERS, LetterReader
from ar_wordsearch.preprocessing import preprocess_frame
from ar_wordsearch.video_source import IMAGE_EXTENSIONS, fit_frame
from ar_wordsearch.word_search import (
    draw_word_matches_overlay,
    draw_word_status_bar,
    solve_best_orientation,
)

# Verified ground-truth letter grids for the project Examples & printed sheet snapshots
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

EX2_GT: List[str] = [
    "MQLEXVGIOCAH",
    "TOADICWPNOAQ",
    "UXNSCLYBGRZB",
    "SLIVFATGXNLS",
    "YOLSJVMKSECP",
    "NFWPSEZEORVU",
    "FFZFRKGVRXQL",
    "GLEXIPSDIADE",
    "CDNBSISREISN",
    "KDLJRJTYORGR",
    "IEDTZADWZPHE",
    "KREXMFILTERK",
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


def _plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 9.2), dpi=150)
    # Normalize rows for color shading while displaying raw counts
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm.astype(np.float64), np.maximum(1, row_sums))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized rate")

    ticks = np.arange(26)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(list(LETTERS), fontsize=8.5, fontweight="bold")
    ax.set_yticklabels(list(LETTERS), fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Predicted Letter", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("True Letter (Ground Truth)", fontsize=10.5, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    for r in range(26):
        for c in range(26):
            val = int(cm[r, c])
            if val > 0:
                color = "white" if norm[r, c] > 0.55 else ("#dc2626" if r != c else "#0f2744")
                ax.text(c, r, str(val), ha="center", va="center", fontsize=7.2, fontweight="bold", color=color)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_comparison_chart(
    per_image_rows: List[Dict],
    base_pairs: Counter,
    enh_pairs: Counter,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)

    # Left: Per-image Top-1 accuracy (Baseline vs Enhanced)
    imgs = [r["image"].replace(".png", "").replace(".jpg", "") for r in per_image_rows]
    b_acc = [r["baseline_top1_pct"] for r in per_image_rows]
    e_acc = [r["enhanced_top1_pct"] for r in per_image_rows]
    x = np.arange(len(imgs))
    w = 0.38
    ax1.bar(x - w / 2, b_acc, w, label="Template Only (Baseline)", color="#64748b")
    ax1.bar(x + w / 2, e_acc, w, label="Template + Secondary Features", color="#1d4ed8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(imgs, rotation=42, ha="right", fontsize=7.5)
    ax1.set_ylabel("Top-1 Letter Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Letter Accuracy: Baseline vs Secondary Features", fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Right: Top confused pairs (Baseline vs Enhanced)
    top_pairs = [p for p, _ in base_pairs.most_common(8)]
    labels = [f"{a}->{b}" for a, b in top_pairs]
    b_cnt = [base_pairs[p] for p in top_pairs]
    e_cnt = [enh_pairs[p] for p in top_pairs]
    xp = np.arange(len(top_pairs))
    ax2.bar(xp - w / 2, b_cnt, w, label="Baseline errors", color="#dc2626")
    ax2.bar(xp + w / 2, e_cnt, w, label="After Secondary Features", color="#0d9488")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Error Count")
    ax2.set_title("Most Confused Letter Pairs (Baseline vs Enhanced)", fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_solution_visual(
    frame: np.ndarray,
    gres,
    sres,
    words: List[str],
    title: str,
    out_path: Path,
) -> None:
    vis = draw_grid_overlay(frame, gres, show_cells=False)
    vis = draw_word_matches_overlay(vis, gres, sres)
    vis = draw_word_status_bar(vis, words, sres)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=130, gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax1.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    ax1.set_title(
        f"{title} | Rot={sres.rotation_deg}deg | Found {sres.found_count}/{sres.total_words} "
        f"(Exact={sres.exact_count}, Tol={sres.tolerant_count})",
        fontsize=10,
        fontweight="bold",
    )
    ax1.axis("off")

    # Right panel: Top-3 candidates for the 5 lowest-confidence cells (like project description)
    rr = sres.read_result
    flat_cells = [rr.cells[r][c] for r in range(rr.rows) for c in range(rr.cols)]
    flat_cells.sort(key=lambda cp: cp.confidence)
    lowest5 = flat_cells[:5]

    lines = ["5 Lowest-Confidence Cells (Top-3 Candidates):", "-" * 44]
    for cp in lowest5:
        cands_str = "  |  ".join(f"{i+1}.{ch} ({sc:.2f})" for i, (ch, sc) in enumerate(cp.top3))
        lines.append(f"Cell ({cp.row},{cp.col}) [holes={cp.holes}, asp={cp.aspect_ratio:.2f}]:")
        lines.append(f"   {cands_str}")
    lines.append("")
    lines.append("Word Search Results:")
    lines.append("-" * 44)
    for m in sres.matches:
        if m.found:
            tag = "EXACT" if m.match_type == "exact" else f"TOLERANT ({len(m.substitutions)} sub)"
            lines.append(f"  [OK] {m.word:8s} -> {tag:16s} @ {m.start_cell} dir={m.direction}")
        else:
            lines.append(f"  [--] {m.word:8s} -> NOT FOUND")

    ax2.axis("off")
    ax2.text(
        0.02,
        0.98,
        "\n".join(lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.3,
        color="#0f2744",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def _save_top3_cards_visual(
    gres,
    sres,
    gt_grid: List[str],
    out_path: Path,
) -> None:
    """Render visual Top-3 candidate cards for the 5 lowest-confidence cells (project spec style)."""
    rr = sres.read_result
    rot_k = (sres.rotation_deg // 90) % 4
    warped_rot = np.rot90(gres.warped_gray, k=rot_k)
    cs = gres.cell_size

    can_compare_gt = (rr.rows, rr.cols) == (len(gt_grid), len(gt_grid[0]))
    cells_info = []
    for r in range(rr.rows):
        for c in range(rr.cols):
            cp = rr.cells[r][c]
            patch = warped_rot[r * cs : (r + 1) * cs, c * cs : (c + 1) * cs]
            gt_ch = gt_grid[r][c] if can_compare_gt else cp.letter
            cells_info.append((cp.confidence, r, c, cp, patch, gt_ch))

    cells_info.sort(key=lambda x: x[0])
    lowest5 = cells_info[:5]

    card_w, card_h, gap, pad = 175, 285, 16, 24
    W = pad * 2 + 5 * card_w + 4 * gap
    H = pad * 2 + card_h

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    f_bold = ImageFont.truetype(str(mpl_ttf / "DejaVuSans-Bold.ttf"), 22)
    f_reg = ImageFont.truetype(str(mpl_ttf / "DejaVuSans.ttf"), 20)
    f_small = ImageFont.truetype(str(mpl_ttf / "DejaVuSans.ttf"), 13)

    for idx, (conf, r, c, cp, patch, gt_ch) in enumerate(lowest5):
        x0 = pad + idx * (card_w + gap)
        y0 = pad

        # Orange top bar when Top-1 prediction differs from Ground Truth (or low confidence); navy blue otherwise
        is_misread = (cp.letter != gt_ch) if can_compare_gt else (conf < 0.85)
        top_color = (234, 138, 30) if is_misread else (15, 42, 74)

        draw.rectangle([x0, y0, x0 + card_w, y0 + card_h], fill=(241, 246, 252), outline=(203, 213, 225), width=2)
        draw.rectangle([x0, y0, x0 + card_w, y0 + 7], fill=top_color)

        if patch.size > 0:
            patch_rgb = cv2.cvtColor(cv2.resize(patch, (105, 105), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
            canvas.paste(Image.fromarray(patch_rgb), (x0 + (card_w - 105) // 2, y0 + 18))

        for rank, (ch, sc) in enumerate(cp.top3[:3], start=1):
            ty = y0 + 135 + (rank - 1) * 34
            is_gt_match = can_compare_gt and (ch == gt_ch) and is_misread
            ch_color = (180, 83, 9) if is_gt_match else (15, 23, 42)
            draw.text((x0 + 18, ty), f"{rank}.", fill=(51, 65, 85), font=f_reg)
            draw.text((x0 + 52, ty - 2), ch, fill=ch_color, font=f_bold)
            draw.text((x0 + 95, ty), f"{sc:.2f}", fill=(51, 65, 85), font=f_reg)

        gt_tag = f" | GT:{gt_ch}" if can_compare_gt else ""
        draw.text((x0 + 24, y0 + 250), f"Cell ({r},{c}){gt_tag}", fill=(100, 116, 139), font=f_small)

    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Task T3 (Letter Recognition & Word Search).")
    parser.add_argument("--words", default="text_files/words.txt", help="Path to target words file.")
    parser.add_argument("--out-dir", default="results/t3", help="Output folder for CSV/JSON/PNGs.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    vis_dir = out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    words = _load_words(PROJECT_ROOT / args.words if not Path(args.words).exists() else Path(args.words))
    reader_base = LetterReader(use_secondary_features=False)
    reader_enh = LetterReader(use_secondary_features=True)

    eval_items: List[Tuple[Path, List[str]]] = [
        (PROJECT_ROOT / "data" / "Examples" / "example_1.png", EX1_GT),
        (PROJECT_ROOT / "data" / "Examples" / "example_2.jpg", EX2_GT),
    ]
    snap_dir = PROJECT_ROOT / "data" / "snapshots"
    if snap_dir.exists():
        for p in sorted(snap_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                # Skip negative desk & bent cropped edge case for clean GT matrix alignment
                if p.name in ("10_no_grid_empty_desk.png", "02_rotated_diagonal_cropped.png"):
                    continue
                eval_items.append((p, EX1_GT))

    cm_base = np.zeros((26, 26), dtype=np.int32)
    cm_enh = np.zeros((26, 26), dtype=np.int32)
    pairs_base: Counter = Counter()
    pairs_enh: Counter = Counter()
    all_errors: List[Dict] = []
    summary_rows: List[Dict] = []

    print(f"Evaluating T3 on {len(eval_items)} labeled grid images (fonts={len(reader_enh.font_names)})...\n")

    for img_path, gt_grid in eval_items:
        if not img_path.exists():
            continue
        raw = cv2.imread(str(img_path))
        if raw is None:
            continue
        frame = fit_frame(raw, 1280, 720)
        prep = preprocess_frame(frame, max_width=640)
        gres = detect_grid(prep)
        if gres is None:
            print(f"{img_path.name:30s} | NO GRID")
            continue

        # 1. Baseline & Enhanced Letter Recognition (evaluated at the true-GT-aligned orientation)
        t0 = time.perf_counter()
        sres_base = solve_best_orientation(gres, words, reader_base, allow_tolerant=True)
        ms_base = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        sres_enh = solve_best_orientation(gres, words, reader_enh, allow_tolerant=True)
        ms_enh = (time.perf_counter() - t1) * 1000.0

        # Align both to best GT rotation (in case motion blur fails word orientation)
        def eval_gt_accuracy(reader_obj: LetterReader, cm: np.ndarray, pairs: Counter, record_err: bool, mode: str):
            all4 = reader_obj.read_all_orientations(gres.warped_gray, gres.cell_size)
            best_rr = None
            best_ok = -1
            for rr in all4:
                if (rr.rows, rr.cols) != (len(gt_grid), len(gt_grid[0])):
                    continue
                ok = sum(
                    1
                    for r in range(rr.rows)
                    for c in range(rr.cols)
                    if rr.letters[r][c] == gt_grid[r][c]
                )
                if ok > best_ok:
                    best_ok = ok
                    best_rr = rr
            assert best_rr is not None
            top3_ok = 0
            total = best_rr.rows * best_rr.cols
            for r in range(best_rr.rows):
                for c in range(best_rr.cols):
                    gt_ch = gt_grid[r][c]
                    cp = best_rr.cells[r][c]
                    pred_ch = cp.letter
                    if pred_ch in LETTERS:
                        cm[LETTERS.index(gt_ch), LETTERS.index(pred_ch)] += 1
                    if any(ch == gt_ch for ch, _ in cp.top3):
                        top3_ok += 1
                    if pred_ch != gt_ch:
                        pairs[(gt_ch, pred_ch)] += 1
                        if record_err:
                            all_errors.append(
                                {
                                    "mode": mode,
                                    "image": img_path.name,
                                    "row": r,
                                    "col": c,
                                    "ground_truth": gt_ch,
                                    "predicted": pred_ch,
                                    "confidence": round(cp.confidence, 4),
                                    "gt_in_top3": any(ch == gt_ch for ch, _ in cp.top3),
                                    "top3": " | ".join(f"{ch}:{sc:.3f}" for ch, sc in cp.top3),
                                    "holes": cp.holes,
                                    "aspect_ratio": round(cp.aspect_ratio, 3),
                                }
                            )
            return best_ok, top3_ok, total, best_rr.rotation_k * 90

        b_ok, b_t3, tot, gt_deg = eval_gt_accuracy(reader_base, cm_base, pairs_base, True, "baseline")
        e_ok, e_t3, _, _ = eval_gt_accuracy(reader_enh, cm_enh, pairs_enh, True, "enhanced")

        robot_fp = any(m.word == "ROBOT" and m.found for m in sres_enh.matches)
        row = {
            "image": img_path.name,
            "grid": f"{gres.rows}x{gres.cols}",
            "gt_rot_deg": gt_deg,
            "pred_rot_deg": sres_enh.rotation_deg,
            "rot_correct": sres_enh.rotation_deg == gt_deg,
            "baseline_top1_pct": round(100.0 * b_ok / tot, 2),
            "baseline_top3_pct": round(100.0 * b_t3 / tot, 2),
            "enhanced_top1_pct": round(100.0 * e_ok / tot, 2),
            "enhanced_top3_pct": round(100.0 * e_t3 / tot, 2),
            "words_found_base": sres_base.found_count,
            "words_found_enh": sres_enh.found_count,
            "exact_enh": sres_enh.exact_count,
            "tolerant_enh": sres_enh.tolerant_count,
            "robot_false_positive": robot_fp,
            "time_ms_enh": round(ms_enh, 1),
        }
        summary_rows.append(row)
        _save_solution_visual(
            frame, gres, sres_enh, words, img_path.name, vis_dir / f"t3_{img_path.stem}.png"
        )
        _save_top3_cards_visual(
            gres, sres_enh, gt_grid, vis_dir / f"t3_top3_cards_{img_path.stem}.png"
        )
        print(
            f"{img_path.name:28s} | Base={row['baseline_top1_pct']:5.1f}% -> Enh={row['enhanced_top1_pct']:5.1f}% "
            f"(Top3={row['enhanced_top3_pct']:5.1f}%) | Words={sres_enh.found_count}/{sres_enh.total_words} "
            f"(Ex={sres_enh.exact_count},Tol={sres_enh.tolerant_count}) | ROBOT_FP={robot_fp}"
        )

    # Overall stats
    tot_cells = int(cm_base.sum())
    base_acc = 100.0 * float(np.trace(cm_base)) / max(1, tot_cells)
    enh_acc = 100.0 * float(np.trace(cm_enh)) / max(1, int(cm_enh.sum()))

    _plot_confusion_matrix(
        cm_base,
        f"T3 Confusion Matrix — Baseline Template Matching Only (Acc = {base_acc:.2f}%)",
        out_dir / "t3_confusion_baseline.png",
    )
    _plot_confusion_matrix(
        cm_enh,
        f"T3 Confusion Matrix — Template + Secondary Features (Acc = {enh_acc:.2f}%)",
        out_dir / "t3_confusion_enhanced.png",
    )
    _plot_comparison_chart(summary_rows, pairs_base, pairs_enh, out_dir / "t3_comparison.png")

    # Save CSVs & JSON
    with (out_dir / "t3_word_search_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    pair_rows = [
        {
            "true_letter": a,
            "predicted_letter": b,
            "baseline_count": pairs_base[(a, b)],
            "enhanced_count": pairs_enh[(a, b)],
            "reduction": pairs_base[(a, b)] - pairs_enh[(a, b)],
        }
        for (a, b), _ in (pairs_base + pairs_enh).most_common(20)
    ]
    with (out_dir / "t3_confusion_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_rows)

    if all_errors:
        with (out_dir / "t3_error_analysis.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_errors[0].keys()))
            w.writeheader()
            w.writerows(all_errors)

    payload = {
        "fonts_used": reader_enh.font_names,
        "total_cells_evaluated": tot_cells,
        "baseline_overall_top1_pct": round(base_acc, 2),
        "enhanced_overall_top1_pct": round(enh_acc, 2),
        "accuracy_gain_pct": round(enh_acc - base_acc, 2),
        "top_confused_pairs": pair_rows[:10],
        "sample_errors_analyzed": all_errors[:15],
        "per_image": summary_rows,
    }
    (out_dir / "t3_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\nOverall Letter Accuracy ({tot_cells} cells): "
        f"Baseline = {base_acc:.2f}%  ->  Enhanced = {enh_acc:.2f}%  (Gain: +{enh_acc - base_acc:.2f}%)"
    )
    print(f"Top baseline confused pairs: {pairs_base.most_common(6)}")
    print(f"Top enhanced confused pairs: {pairs_enh.most_common(6)}")
    print(f"Saved T3 results, confusion matrices & visuals -> {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())