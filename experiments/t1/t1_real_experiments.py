from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ar_wordsearch.preprocessing import (
    apply_adaptive_threshold,
    apply_bilateral,
    apply_gaussian,
    apply_median,
    apply_otsu_threshold,
    downscale_frame,
    estimate_blur_laplacian,
    to_grayscale,
)


def time_fn(fn, img: np.ndarray, repeats: int = 5):
    out = None
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(img)
        times.append((time.perf_counter() - t0) * 1000.0)
    return out, float(np.median(times))


def save_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def edge_density(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    return float((edges > 0).mean() * 100.0)


def main() -> int:
    snap_dir = ROOT / "data" / "snapshots"
    out_dir = ROOT / "results" / "t1" / ".t1_real_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in snap_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not image_paths:
        print(f"No snapshots found in {snap_dir}")
        return 1

    filter_fns = {
        "Gaussian (5x5)": lambda g: apply_gaussian(g, ksize=5),
        "Median (5x5)": lambda g: apply_median(g, ksize=5),
        "Bilateral (d=9)": lambda g: apply_bilateral(g),
    }

    sharpness_rows: List[Dict] = []
    filter_agg: Dict[str, Dict[str, List[float]]] = {
        name: {"time_ms": [], "lap_ratio": [], "edge_ratio": []}
        for name in filter_fns
    }

    for p in image_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        small = downscale_frame(bgr, max_width=640)
        if isinstance(small, tuple):
            small = small[0]
        gray = to_grayscale(small)

        base_lap = estimate_blur_laplacian(gray)
        base_edge = max(edge_density(gray), 1e-6)

        otsu = apply_otsu_threshold(gray, invert=True)
        adapt = apply_adaptive_threshold(gray)

        sharpness_rows.append({
            "image": p.name,
            "data_source": "real_snapshot",
            "laplacian_var": round(base_lap, 2),
            "edge_density_pct": round(base_edge, 2),
            "otsu_ink_pct": round(float((otsu > 0).mean() * 100.0), 2),
            "adaptive_ink_pct": round(float((adapt > 0).mean() * 100.0), 2),
        })

        for fname, fn in filter_fns.items():
            filtered, ms = time_fn(fn, gray, repeats=5)
            f_lap = estimate_blur_laplacian(filtered)
            f_edge = edge_density(filtered)
            filter_agg[fname]["time_ms"].append(ms)
            filter_agg[fname]["lap_ratio"].append(f_lap / max(base_lap, 1e-6))
            filter_agg[fname]["edge_ratio"].append(f_edge / base_edge)

    filter_rows: List[Dict] = []
    for fname, vals in filter_agg.items():
        filter_rows.append({
            "filter": fname,
            "data_source": f"real_snapshots (n={len(sharpness_rows)})",
            "median_time_ms": round(float(np.median(vals["time_ms"])), 3),
            "sharpness_retention_pct": round(float(np.mean(vals["lap_ratio"]) * 100.0), 2),
            "edge_retention_pct": round(float(np.mean(vals["edge_ratio"]) * 100.0), 2),
        })

    # Save CSVs
    save_csv(sharpness_rows, out_dir / "t1_real_sharpness.csv")
    save_csv(filter_rows, out_dir / "t1_real_filters.csv")

    # Save JSON summary
    laps = [r["laplacian_var"] for r in sharpness_rows]
    blur_row = next((r for r in sharpness_rows if "blur" in r["image"].lower()), None)
    summary = {
        "data_source": "real_snapshots",
        "n_images": len(sharpness_rows),
        "laplacian_min": min(laps),
        "laplacian_median": round(float(np.median(laps)), 2),
        "laplacian_max": max(laps),
        "real_motion_blur_snapshot": blur_row,
        "filters": filter_rows,
    }
    (out_dir / "t1_real_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Visual comparison on 3 key real snapshots
    key_names = ["04_partial_shadow.png", "05_low_light.png", "09_motion_blur_real.png"]
    key_paths = [snap_dir / k for k in key_names if (snap_dir / k).exists()]
    if key_paths:
        fig, axes = plt.subplots(len(key_paths), 3, figsize=(13, 3.8 * len(key_paths)))
        if len(key_paths) == 1:
            axes = [axes]
        for row_ax, kp in zip(axes, key_paths):
            bgr = cv2.imread(str(kp))
            small = downscale_frame(bgr, max_width=640)
            if isinstance(small, tuple):
                small = small[0]
            gray = to_grayscale(small)
            otsu = apply_otsu_threshold(gray, invert=True)
            adapt = apply_adaptive_threshold(gray)
            lap = estimate_blur_laplacian(gray)

            row_ax[0].imshow(gray, cmap="gray")
            row_ax[0].set_title(f"{kp.name}\nLaplacian={lap:.1f}", fontsize=10)
            row_ax[1].imshow(otsu, cmap="gray")
            row_ax[1].set_title(f"Otsu (ink={(otsu>0).mean()*100:.1f}%)", fontsize=10)
            row_ax[2].imshow(adapt, cmap="gray")
            row_ax[2].set_title(f"Adaptive (ink={(adapt>0).mean()*100:.1f}%)", fontsize=10)
            for ax in row_ax:
                ax.axis("off")

        plt.tight_layout()
        fig.savefig(out_dir / "t1_real_visual.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    print(f"Done! Processed {len(sharpness_rows)} real snapshots.")
    print("Saved:")
    print("  - results/t1/.t1_real_experiments/t1_real_filters.csv")
    print("  - results/t1/.t1_real_experiments/t1_real_sharpness.csv")
    print("  - results/t1/.t1_real_experiments/t1_real_summary.json")
    print("  - results/t1/.t1_real_experiments/t1_real_visual.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())