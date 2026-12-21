"""T1: effect of Gaussian / Median / Bilateral filters on letter READABILITY.

Reference images are deterministic synthetic sheets of KNOWN printed capital letters
(rendered with OpenCV). Ground truth = the clean sheet. For every combination of
sheet style, grid size, noise and filter we report PSNR, processing time and the
segmentation-based readability metrics defined in ar_wordsearch/readability.py.

IMPORTANT LIMITATION: T3 (template matching) is not implemented, so NO letter is ever
predicted here and NO recognition accuracy is claimed. The metrics only measure whether
letters can still be isolated with their shape and holes preserved.

    python experiments/t1_readability.py --out-dir results
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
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

from ar_wordsearch.preprocessing import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    apply_bilateral,
    apply_gaussian,
    apply_median,
    compute_psnr,
)
from ar_wordsearch.readability import (
    binarise,
    evaluate_readability,
    make_reference_sheet,
    stroke_and_contrast,
)

# Same filter settings as t1_experiments.py (no change of the live filter without evidence).
FILTERS = {
    "None (noisy baseline)": lambda im: im,
    "Gaussian (5x5)": lambda im: apply_gaussian(im, ksize=5),
    "Median (5x5)": lambda im: apply_median(im, ksize=5),
    "Bilateral (d=9)": lambda im: apply_bilateral(im, d=9, sigma_color=75, sigma_space=75),
}
NOISES = {
    "none": ("No noise", lambda im: im),
    "gaussian_sigma20": ("Gaussian sigma=20", lambda im: add_gaussian_noise(im, 20.0, seed=42)),
    "gaussian_sigma40": ("Gaussian sigma=40", lambda im: add_gaussian_noise(im, 40.0, seed=42)),
    "salt_pepper_4pct": ("Salt & Pepper 4%", lambda im: add_salt_pepper_noise(im, 0.04, seed=42)),
    "salt_pepper_10pct": ("Salt & Pepper 10%", lambda im: add_salt_pepper_noise(im, 0.10, seed=42)),
}
STYLES = [("simplex", 1), ("duplex", 1), ("simplex", 2), ("duplex", 2)]  # (font, thickness)
GRIDS = [8, 10, 16]
THRESHOLDS = ["otsu", "adaptive"]


def timed(fn, im, repeats=7):
    ts = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(im)
        ts.append((time.perf_counter() - t0) * 1000.0)
    return out, float(np.median(ts))


def run() -> Dict:
    rows: List[Dict] = []
    sheets_info: List[Dict] = []
    for font, thick in STYLES:
        for n in GRIDS:
            sheet = make_reference_sheet(n, font, thickness=thick)
            q = stroke_and_contrast(sheet)
            style = f"{font}_t{thick}"
            sheets_info.append({"style": style, "grid": f"{n}x{n}", "letters_known": n * n,
                                **{k: (None if v == float('inf') else v) for k, v in q.items()}})
            for nkey, (nlabel, ncall) in NOISES.items():
                noisy = ncall(sheet.image)
                for fname, fcall in FILTERS.items():
                    filtered, ms = timed(fcall, noisy)
                    psnr = compute_psnr(sheet.image, filtered)
                    for th in THRESHOLDS:
                        m = evaluate_readability(sheet, filtered, method=th)
                        rows.append({
                            "style": style, "grid": f"{n}x{n}", "letter_height_px": q["letter_height_px"],
                            "stroke_width_px": q["stroke_width_px"], "noise": nkey, "noise_label": nlabel,
                            "filter": fname, "threshold": th,
                            "psnr_db": None if psnr == float("inf") else round(psnr, 2),
                            "median_time_ms": round(ms, 3), **m,
                        })
    return {"rows": rows, "sheets": sheets_info}


def aggregate(rows: List[Dict]) -> List[Dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["noise"], r["filter"], r["threshold"])].append(r)
    out = []
    for (noise, flt, th), g in groups.items():
        def mean(k):
            vals = [x[k] for x in g if x[k] is not None]
            return round(float(np.mean(vals)), 4) if vals else None
        out.append({
            "noise": noise, "filter": flt, "threshold": th, "n_configs": len(g),
            "mean_psnr_db": mean("psnr_db"), "mean_time_ms": mean("median_time_ms"),
            "mean_segmentation_rate": mean("segmentation_rate"),
            "min_segmentation_rate": round(min(x["segmentation_rate"] for x in g), 4),
            "mean_mask_iou": mean("mean_mask_iou"),
            "mean_hole_preservation": mean("hole_preservation_rate"),
            "mean_spurious_per_100": mean("spurious_components_per_100_cells"),
        })
    return out


def visual(out_dir: Path) -> None:
    sheet = make_reference_sheet(16, "simplex", thickness=1)
    x0, y0 = sheet.origin
    c = sheet.cell
    sl = (slice(y0, y0 + 4 * c), slice(x0, x0 + 4 * c))
    noises = ["gaussian_sigma20", "salt_pepper_4pct"]
    fig, axes = plt.subplots(len(noises), 4, figsize=(13, 7))
    for i, nk in enumerate(noises):
        noisy = NOISES[nk][1](sheet.image)
        for j, (fname, fcall) in enumerate(FILTERS.items()):
            f = fcall(noisy)
            m = evaluate_readability(sheet, f)
            ax = axes[i, j]
            ax.imshow(f[sl], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{fname}\nPSNR {compute_psnr(sheet.image, f):.1f} dB | seg {m['segmentation_rate']:.2f} | holes {m['hole_preservation_rate']:.2f}",
                         fontsize=8.5, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(NOISES[nk][0], fontweight="bold")
    plt.suptitle("T1 readability: 4x4 cells of a 16x16 sheet (letter height %d px), known letters" % sheet.letter_height_px,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "t1_readability_visual.png", dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    res = run()
    rows, agg = res["rows"], aggregate(res["rows"])
    visual(out)

    with (out / "t1_letter_readability.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with (out / "t1_letter_readability_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader(); w.writerows(agg)
    payload = {
        "limitation": "Segmentation/readability only. No letter recognition is performed (T3 not implemented); "
                      "no recognition accuracy is claimed.",
        "reference_images": "synthetic, deterministic (seed=7), known letters, rendered with cv2.putText "
                            "(font variety limited to what the installed OpenCV renders)",
        "opencv_version": cv2.__version__,
        "sheets": res["sheets"], "summary": agg, "rows": rows,
    }
    (out / "t1_letter_readability.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{len(rows)} evaluations -> {out}/t1_letter_readability.csv, _summary.csv, .json, t1_readability_visual.png")
    print("Otsu threshold, mean over all styles/grids (segmentation = letters isolated correctly):")
    print(f"{'noise':20s} {'filter':24s} {'PSNR':>6s} {'ms':>7s} {'segm.':>6s} {'IoU':>6s} {'holes':>6s}")
    for a in agg:
        if a["threshold"] == "otsu":
            p_ = "inf" if a["mean_psnr_db"] is None else f"{a['mean_psnr_db']:.1f}"
            print(f"{a['noise']:20s} {a['filter']:24s} {p_:>6s} {a['mean_time_ms']:7.2f} "
                  f"{a['mean_segmentation_rate']:6.3f} {a['mean_mask_iou']:6.3f} {a['mean_hole_preservation']:6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
