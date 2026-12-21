"""T2 quantitative & visual evaluation across snapshots and example images.

Usage:
    python experiments/t2_experiments.py --sources snapshots Examples --out-dir results/t2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.grid_detector import detect_grid, draw_grid_overlay
from ar_wordsearch.preprocessing import preprocess_frame
from ar_wordsearch.video_source import IMAGE_EXTENSIONS, fit_frame


def _save_visual(
    frame_bgr: np.ndarray,
    res,
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    vis_bgr = draw_grid_overlay(frame_bgr, res, show_cells=True)
    axes[0].imshow(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title(
        f"{title}\n"
        + (f"Detected {res.rows}x{res.cols} (score={res.score:.2f})" if res else "REJECTED (No Grid)"),
        fontsize=10,
        fontweight="bold",
    )
    axes[0].axis("off")

    if res is not None:
        warped = res.warped_bgr.copy()
        cs = res.cell_size
        for r in range(1, res.rows):
            cv2.line(warped, (0, r * cs), (warped.shape[1], r * cs), (0, 180, 255), 1)
        for c in range(1, res.cols):
            cv2.line(warped, (c * cs, 0), (c * cs, warped.shape[0]), (0, 180, 255), 1)
        axes[1].imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Warped Square Cells ({res.rows}x{res.cols})", fontsize=10, fontweight="bold")
        axes[1].axis("off")

        prof = res.col_profile
        axes[2].plot(prof, color="#1d4ed8", linewidth=1.3)
        step = len(prof) / float(res.cols)
        for k in range(res.cols + 1):
            axes[2].axvline(k * step, color="#f97316", linewidth=1.0, alpha=0.85)
        axes[2].set_title(
            f"Column Projection Profile (cols={res.cols}, period=W/{res.cols})",
            fontsize=10,
            fontweight="bold",
        )
        axes[2].set_xlabel("Column pixel")
        axes[2].set_ylabel("Mean ink")
    else:
        axes[1].text(0.5, 0.5, "No Grid", ha="center", va="center", fontsize=14, color="#dc2626")
        axes[1].axis("off")
        axes[2].text(0.5, 0.5, "Rejected cleanly", ha="center", va="center", fontsize=12)
        axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Task T2 grid detection on images.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["snapshots", "Examples"],
        help="Folders or image paths to evaluate.",
    )
    parser.add_argument("--out-dir", default="results/t2", help="Output folder for CSV/JSON/PNGs.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    vis_dir = out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    image_paths: List[Path] = []
    for src in args.sources:
        p = Path(src)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if (
                    child.is_file()
                    and child.suffix.lower() in IMAGE_EXTENSIONS
                    and "solution" not in child.stem.lower()
                ):
                    image_paths.append(child)
        elif p.is_file():
            image_paths.append(p)

    rows: List[Dict] = []
    for img_path in image_paths:
        raw = cv2.imread(str(img_path))
        if raw is None:
            continue
        frame = fit_frame(raw, 1280, 720)
        prep = preprocess_frame(frame, max_width=640)

        t0 = time.perf_counter()
        res = detect_grid(prep)
        ms = (time.perf_counter() - t0) * 1000.0

        row = {
            "source": img_path.parent.name,
            "image": img_path.name,
            "detected": res is not None,
            "rows": res.rows if res else 0,
            "cols": res.cols if res else 0,
            "score": round(res.score, 3) if res else 0.0,
            "row_score": round(res.row_score, 3) if res else 0.0,
            "col_score": round(res.col_score, 3) if res else 0.0,
            "valid_cell_ratio": round(res.valid_cell_ratio, 3) if res else 0.0,
            "internal_lines": res.has_internal_lines if res else False,
            "time_ms": round(ms, 2),
        }
        rows.append(row)
        _save_visual(frame, res, img_path.name, vis_dir / f"{img_path.parent.name}_{img_path.stem}.png")

        status = f"DETECTED {row['rows']}x{row['cols']} (score={row['score']:.2f})" if res else "REJECTED"
        print(f"{img_path.name:34s} | {status:30s} | {row['time_ms']:5.2f} ms")

    if rows:
        with (out_dir / "t2_results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        (out_dir / "t2_results.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nSaved {len(rows)} evaluations -> {out_dir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
