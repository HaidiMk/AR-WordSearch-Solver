"""T1 letter *readability* evaluation (segmentation-based). NOT letter recognition.

T3 (template matching) is not implemented yet, so no character is ever predicted here.
Instead we ask a weaker, T1-appropriate question about a filtered image of a sheet whose
letters are known: *after this filter, can each letter still be isolated as its own
connected component with its original shape and its holes?*

Per grid cell (ground truth = the clean reference, binarised the same way):
  * segmented      exactly the same number of significant components as the clean cell and
                   bounding-box IoU >= 0.5 with the clean letter box.
  * mask_iou       pixel IoU of binarised filtered cell vs binarised clean cell (shape fidelity).
  * holes_ok       number of holes equals the clean letter's holes (A B D O P Q R have holes;
                   this matters later for O/Q/D separation).
  * spurious       significant components in the cell that are not the letter (noise blobs).

These numbers say nothing about which letter it is; they only bound how much a later
recogniser could lose because of the filter.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

FONTS = {
    "simplex": cv2.FONT_HERSHEY_SIMPLEX,
    "duplex": cv2.FONT_HERSHEY_DUPLEX,
    "complex": cv2.FONT_HERSHEY_COMPLEX,
}


@dataclass
class ReferenceSheet:
    image: np.ndarray          # uint8 gray, dark letters on light paper
    letters: List[List[str]]   # ground-truth letters [row][col]
    cell: int                  # cell size in pixels
    origin: Tuple[int, int]    # (x0, y0) of grid
    n: int
    font: str
    letter_height_px: int
    thickness: int = 1


def make_reference_sheet(n: int = 10, font: str = "simplex", width: int = 1280,
                         height: int = 720, seed: int = 7, thickness: int = 1) -> ReferenceSheet:
    """Deterministic n x n sheet of known capital letters (synthetic, printed-style)."""
    rng = np.random.default_rng(seed)
    letters = [[string.ascii_uppercase[int(rng.integers(0, 26))] for _ in range(n)] for _ in range(n)]
    # make sure every grid contains letters that stress the filters (holes / thin strokes)
    for k, ch in enumerate("OQDBARIL"):
        letters[k // n][k % n] = ch if k < n * n else letters[k // n][k % n]
    cell = int(min((height - 40) // n, (width - 40) // n))
    x0 = (width - cell * n) // 2
    y0 = (height - cell * n) // 2
    img = np.full((height, width), 235, np.uint8)  # paper, not pure white
    scale = cell / 34.0 * 0.62
    thick = max(1, int(thickness))
    for r in range(n):
        for c in range(n):
            ch = letters[r][c]
            (tw, th), base = cv2.getTextSize(ch, FONTS[font], scale, thick)
            px = x0 + c * cell + (cell - tw) // 2
            py = y0 + r * cell + (cell + th) // 2
            cv2.putText(img, ch, (px, py), FONTS[font], scale, 20, thick, cv2.LINE_AA)
    (_, th), _ = cv2.getTextSize("H", FONTS[font], scale, thick)
    return ReferenceSheet(img, letters, cell, (x0, y0), n, font, th, thick)


def binarise(gray: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Binarise (ink = 255). 'otsu' = global; 'adaptive' = the live pipeline's Gaussian
    adaptive threshold (block 21, C 10)."""
    if method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 21, 10)
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b


def _cell_analysis(binary_cell: np.ndarray, min_area: int) -> Dict:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary_cell, connectivity=8)
    comps = [i for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if comps:
        x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in comps)
        y0 = min(stats[i, cv2.CC_STAT_TOP] for i in comps)
        x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in comps)
        y1 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in comps)
        bbox = (x0, y0, x1, y1)
    else:
        bbox = None
    keep = np.isin(labels, comps).astype(np.uint8) * 255 if comps else np.zeros_like(binary_cell)
    contours, hier = cv2.findContours(keep, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hier is not None:
        for h in hier[0]:
            if h[3] != -1:  # has a parent -> inner contour
                holes += 1
    return {"n_comp": len(comps), "bbox": bbox, "holes": holes, "mask": keep}


def _bbox_iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def evaluate_readability(sheet: ReferenceSheet, test_gray: np.ndarray, min_area: int = 6,
                         method: str = "otsu") -> Dict[str, float]:
    """Compare a (noisy/filtered) image against the clean sheet cell by cell.

    Ground truth is always the clean sheet binarised with Otsu (ideal ink mask); the test
    image is binarised with ``method``."""
    if test_gray.shape != sheet.image.shape:
        raise ValueError("test image must have the same shape as the reference sheet")
    ref_bin = binarise(sheet.image)
    tst_bin = binarise(test_gray, method)
    n, cell = sheet.n, sheet.cell
    x0, y0 = sheet.origin
    seg = ious = holes_ok = holes_total = spurious = 0
    iou_sum = 0.0
    total = n * n
    for r in range(n):
        for c in range(n):
            ys, xs = slice(y0 + r * cell, y0 + (r + 1) * cell), slice(x0 + c * cell, x0 + (c + 1) * cell)
            ref = _cell_analysis(ref_bin[ys, xs], min_area)
            tst = _cell_analysis(tst_bin[ys, xs], min_area)
            if tst["n_comp"] == ref["n_comp"] and _bbox_iou(ref["bbox"], tst["bbox"]) >= 0.5:
                seg += 1
            spurious += max(0, tst["n_comp"] - ref["n_comp"])
            inter = np.logical_and(ref_bin[ys, xs] > 0, tst_bin[ys, xs] > 0).sum()
            union = np.logical_or(ref_bin[ys, xs] > 0, tst_bin[ys, xs] > 0).sum()
            iou_sum += inter / union if union else 1.0
            if ref["holes"] > 0:
                holes_total += 1
                holes_ok += int(tst["holes"] == ref["holes"])
    return {
        "segmentation_rate": round(seg / total, 4),
        "mean_mask_iou": round(float(iou_sum / total), 4),
        "hole_preservation_rate": round(holes_ok / holes_total, 4) if holes_total else 1.0,
        "spurious_components_per_100_cells": round(100.0 * spurious / total, 2),
        "cells": total,
        "cells_with_holes": holes_total,
    }


def stroke_and_contrast(sheet: ReferenceSheet) -> Dict[str, float]:
    """Describe the clean reference ("original image quality")."""
    b = binarise(sheet.image)
    dist = cv2.distanceTransform(b, cv2.DIST_L2, 3)
    ink = sheet.image[b > 0]
    paper = sheet.image[b == 0]
    return {
        "letter_height_px": int(sheet.letter_height_px),
        "cell_px": int(sheet.cell),
        "stroke_width_px": round(float(2 * dist[dist > 0].max()), 1),
        "thickness_param": int(sheet.thickness),
        "contrast_levels": round(float(paper.mean() - ink.mean()), 1),
        "noise_psnr_db": float("inf"),
    }
