"""Experiments & visual benchmark suite for Bonus B2 (Bent-Path Word Search: Trie + Backtracking).

Evaluates the B2 solver on:
1) Primary real puzzle boards in data/Examples/:
   - example_1.png      -> data/Examples/words.txt
   - example_2.jpg      -> data/Examples/words.txt
   - example 8 x 8 .jpg -> text_files/words_8x8.txt
2) The canonical B2 bent-path showcase board (9x9) demonstrating a bent word path
   (CAMERA: (1,1)->(1,2)->(2,3)->(3,3)->(4,2)->(4,1)) with numbered letter order badges (1..6)
   alongside a classic straight word (PIXEL).

Writes clean reports and solved puzzle images (with color-matched step badges on all paths) to:
- results/b2/b2_experiments_summary.json
- results/b2/b2_experiments_report.md
- results/b2/solved_*.png
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from ar_wordsearch.grid_detector import detect_grid
from ar_wordsearch.letter_reader import LetterReader
from ar_wordsearch.preprocessing import preprocess_frame
from ar_wordsearch.word_search import WORD_COLORS_BGR
from b2.wasla import is_bent_path, search_raw_grid, wasla_solve_best_orientation


@dataclass
class B2CaseResult:
    case_name: str
    source_type: str
    image_file: str
    words_file: str
    rows: int
    cols: int
    rotation_deg: int
    target_words: int
    found_words: int
    total_occurrences: int
    bent_occurrences: int
    absent_false_positives: int
    no_cell_reuse_ok: bool
    elapsed_ms: float
    per_frame_budget_ok: bool
    saved_image: str


def _extract_path_cells(obj: Any) -> List[Tuple[int, int]]:
    if obj is None:
        return []
    for attr in ("orig_cells", "cells", "path", "coords", "positions"):
        val = getattr(obj, attr, None)
        if val:
            try:
                return [(int(p[0]), int(p[1])) for p in val]
            except (TypeError, ValueError, IndexError):
                pass
    if isinstance(obj, (list, tuple)) and len(obj) > 0:
        first = obj[0]
        if isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[0], (int, np.integer)):
            return [(int(p[0]), int(p[1])) for p in obj]
    return []


def _normalize_matches(raw_out: Any, words: List[str]) -> Dict[str, List[List[Tuple[int, int]]]]:
    norm: Dict[str, List[List[Tuple[int, int]]]] = {w.upper(): [] for w in words}
    if raw_out is None:
        return norm

    if hasattr(raw_out, "matches"):
        for m in getattr(raw_out, "matches", []) or []:
            w = str(getattr(m, "word", "")).upper()
            if not w:
                continue
            norm.setdefault(w, [])
            occs = getattr(m, "occurrences", None) or []
            if occs:
                for occ in occs:
                    cells = _extract_path_cells(occ)
                    if cells:
                        norm[w].append(cells)
            else:
                cells = _extract_path_cells(m)
                if cells:
                    norm[w].append(cells)
        return norm

    if isinstance(raw_out, dict):
        for w, items in raw_out.items():
            key = str(w).upper()
            norm.setdefault(key, [])
            for item in items or []:
                cells = _extract_path_cells(item)
                if cells:
                    norm[key].append(cells)
        return norm

    if isinstance(raw_out, (list, tuple)):
        for item in raw_out:
            w = str(getattr(item, "word", "")).upper()
            if not w:
                continue
            norm.setdefault(w, [])
            occs = getattr(item, "occurrences", None) or getattr(item, "paths", None)
            if occs:
                for occ in occs:
                    cells = _extract_path_cells(occ)
                    if cells:
                        norm[w].append(cells)
            else:
                cells = _extract_path_cells(item)
                if cells:
                    norm[w].append(cells)
    return norm


def _draw_step_badges(
    canvas: np.ndarray,
    cell_centers: List[Tuple[int, int]],
    cell_px: int,
    badge_color: Tuple[int, int, int] = (45, 32, 22),
) -> None:
    """Draw numbered circular step badges (1, 2, 3...) at the top-left corner of each cell in a path."""
    r_badge = max(9, int(round(cell_px * 0.21)))
    off = int(round(cell_px * 0.27))
    font_scale = max(0.36, cell_px / 145.0)

    for step_idx, (cx, cy) in enumerate(cell_centers, start=1):
        bx = max(r_badge + 2, cx - off)
        by = max(r_badge + 2, cy - off)
        cv2.circle(canvas, (bx, by), r_badge, badge_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), r_badge, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        txt = str(step_idx)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.putText(
            canvas,
            txt,
            (bx - tw // 2, by + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def _render_solved_real_board(
    frame_bgr: np.ndarray,
    grid_res: Any,
    matches: Dict[str, List[List[Tuple[int, int]]]],
    title: str,
    elapsed_ms: float = 0.0,
) -> np.ndarray:
    """Project solved B2 paths (with color-matched numbered badges on all paths) + right metrics panel."""
    rows, cols, cs = grid_res.rows, grid_res.cols, grid_res.cell_size
    wh, ww = rows * cs, cols * cs
    ov_bgr = np.zeros((wh, ww, 3), dtype=np.uint8)
    ov_mask = np.zeros((wh, ww), dtype=np.uint8)

    thickness = max(8, int(round(cs * 0.56)))
    radius = thickness // 2

    drawn_entries: List[Tuple[str, Tuple[int, int, int], int, int]] = []
    all_paths_to_badge: List[Tuple[List[Tuple[int, int]], Tuple[int, int, int]]] = []
    total_paths = 0
    bent_paths = 0

    for idx, (word, paths) in enumerate(matches.items()):
        valid = [p for p in paths if len(p) >= 2]
        if not valid:
            continue
        col = WORD_COLORS_BGR[idx % len(WORD_COLORS_BGR)]
        w_bent = 0
        for p in valid:
            total_paths += 1
            is_bent = len(p) >= 3 and is_bent_path(p)
            pts = [(int(round((c + 0.5) * cs)), int(round((r + 0.5) * cs))) for r, c in p]
            if is_bent:
                bent_paths += 1
                w_bent += 1
            all_paths_to_badge.append((pts, col))
            for i in range(len(pts) - 1):
                cv2.line(ov_bgr, pts[i], pts[i + 1], col, thickness, lineType=cv2.LINE_AA)
                cv2.line(ov_mask, pts[i], pts[i + 1], 255, thickness, lineType=cv2.LINE_AA)
            for pt in pts:
                cv2.circle(ov_bgr, pt, radius, col, -1, lineType=cv2.LINE_AA)
                cv2.circle(ov_mask, pt, radius, 255, -1, lineType=cv2.LINE_AA)
        drawn_entries.append((word, col, len(valid), w_bent))

    # Draw numbered sequence badges (1, 2, 3...) for ALL paths in matching dark word colors
    for pts, col in all_paths_to_badge:
        dark_col = (int(col[0] * 0.45), int(col[1] * 0.45), int(col[2] * 0.45))
        _draw_step_badges(ov_bgr, pts, cs, badge_color=dark_col)
        r_badge = max(9, int(round(cs * 0.21)))
        off = int(round(cs * 0.27))
        for cx, cy in pts:
            cv2.circle(ov_mask, (max(r_badge + 2, cx - off), max(r_badge + 2, cy - off)), r_badge, 255, -1)

    fh, fw = frame_bgr.shape[:2]
    proj_bgr = cv2.warpPerspective(ov_bgr, grid_res.H_inv, (fw, fh), flags=cv2.INTER_LINEAR)
    proj_a = cv2.warpPerspective(ov_mask, grid_res.H_inv, (fw, fh), flags=cv2.INTER_LINEAR)

    vis = frame_bgr.copy()
    w_fg = (proj_a.astype(np.float32) / 255.0) * 0.48
    w_bg = 1.0 - w_fg
    vis = cv2.blendLinear(proj_bgr, vis, w_fg, w_bg)

    corners = grid_res.corners.reshape(-1, 1, 2).astype(np.int32)
    cv2.polylines(vis, [corners], True, (0, 200, 100), 2, cv2.LINE_AA)

    panel_w = 330
    panel_h = max(fh, 180 + len(drawn_entries) * 24)
    canvas = np.full((panel_h, fw + panel_w, 3), 24, dtype=np.uint8)
    canvas[:fh, :fw] = vis

    px = fw + 16
    cv2.putText(canvas, title, (px, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 170), 2, cv2.LINE_AA)
    cv2.line(canvas, (px, 44), (fw + panel_w - 16, 44), (70, 80, 95), 1)

    metrics = [
        f"Grid Size:   {rows} x {cols}",
        f"Words Found: {len(drawn_entries)} / {len(matches)}",
        f"Total Paths: {total_paths} (Bent: {bent_paths})",
        f"Solve Time:  {elapsed_ms:.2f} ms",
    ]
    y = 72
    for m_line in metrics:
        cv2.putText(canvas, m_line, (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
        y += 24

    cv2.line(canvas, (px, y + 2), (fw + panel_w - 16, y + 2), (70, 80, 95), 1)
    y += 26
    for word, col, cnt, w_bent in drawn_entries:
        cv2.rectangle(canvas, (px, y - 12), (px + 14, y + 2), col, -1)
        tag = f" (x{cnt}, {w_bent} bent)" if w_bent > 0 else (f" (x{cnt})" if cnt > 1 else "")
        cv2.putText(canvas, f"{word}{tag}", (px + 22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 225, 230), 1, cv2.LINE_AA)
        y += 23

    return canvas


def _render_bent_demo_board(
    grid: List[List[str]],
    matches: Dict[str, List[List[Tuple[int, int]]]],
    title: str,
    elapsed_ms: float,
    cell_px: int = 58,
) -> np.ndarray:
    """Render the 9x9 canonical B2 bent-path diagram (CAMERA bent 1..6 + PIXEL straight 1..5) with side panel."""
    rows, cols = len(grid), len(grid[0])
    pad = 24
    board_w, board_h = cols * cell_px, rows * cell_px
    panel_w = 330
    total_w = pad * 2 + board_w + panel_w
    total_h = max(pad * 2 + board_h, 380)

    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (pad * 2 + board_w, 0), (total_w, total_h), (24, 24, 24), -1)

    overlay = canvas.copy()
    thickness = max(14, int(round(cell_px * 0.48)))
    radius = thickness // 2

    stroke_colors = {
        "CAMERA": (130, 140, 245),
        "PIXEL": (220, 150, 90),
    }

    drawn_entries: List[Tuple[str, Tuple[int, int, int], int, int]] = []
    all_demo_centers: List[Tuple[List[Tuple[int, int]], Tuple[int, int, int]]] = []
    total_paths = 0
    bent_paths = 0

    for idx, (word, paths) in enumerate(matches.items()):
        valid = [p for p in paths if len(p) >= 2]
        if not valid:
            continue
        col = stroke_colors.get(word, WORD_COLORS_BGR[idx % len(WORD_COLORS_BGR)])
        w_bent = 0
        for p in valid:
            total_paths += 1
            is_bent = len(p) >= 3 and is_bent_path(p)
            pts = [
                (
                    pad + int(round((c + 0.5) * cell_px)),
                    pad + int(round((r + 0.5) * cell_px)),
                )
                for r, c in p
            ]
            if is_bent:
                bent_paths += 1
                w_bent += 1
            all_demo_centers.append((pts, col))
            for i in range(len(pts) - 1):
                cv2.line(overlay, pts[i], pts[i + 1], col, thickness, lineType=cv2.LINE_AA)
            for pt in pts:
                cv2.circle(overlay, pt, radius, col, -1, lineType=cv2.LINE_AA)
        drawn_entries.append((word, col, len(valid), w_bent))

    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0.0, canvas)

    for r in range(rows + 1):
        y = pad + r * cell_px
        is_border = r in (0, rows)
        cv2.line(
            canvas,
            (pad, y),
            (pad + board_w, y),
            (35, 55, 85) if is_border else (215, 224, 236),
            2 if is_border else 1,
        )
    for c in range(cols + 1):
        x = pad + c * cell_px
        is_border = c in (0, cols)
        cv2.line(
            canvas,
            (x, pad),
            (x, pad + board_h),
            (35, 55, 85) if is_border else (215, 224, 236),
            2 if is_border else 1,
        )

    font_scale = cell_px / 85.0
    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            tx = pad + c * cell_px + (cell_px - tw) // 2
            ty = pad + r * cell_px + (cell_px + th) // 2
            cv2.putText(canvas, ch, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (25, 42, 68), 2, cv2.LINE_AA)

    for pts, col in all_demo_centers:
        dark_col = (int(col[0] * 0.40), int(col[1] * 0.40), int(col[2] * 0.40))
        _draw_step_badges(canvas, pts, cell_px, badge_color=dark_col)

    px = pad * 2 + board_w + 16
    cv2.putText(canvas, title, (px, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 170), 2, cv2.LINE_AA)
    cv2.line(canvas, (px, 44), (total_w - 16, 44), (70, 80, 95), 1)

    metrics = [
        f"Grid Size:   {rows} x {cols}",
        f"Words Found: {len(drawn_entries)} / {len(matches)}",
        f"Total Paths: {total_paths} (Bent: {bent_paths})",
        f"Solve Time:  {elapsed_ms:.2f} ms",
    ]
    y = 72
    for m_line in metrics:
        cv2.putText(canvas, m_line, (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
        y += 24

    cv2.line(canvas, (px, y + 2), (total_w - 16, y + 2), (70, 80, 95), 1)
    y += 26
    for word, col, cnt, w_bent in drawn_entries:
        cv2.rectangle(canvas, (px, y - 12), (px + 14, y + 2), col, -1)
        kind = "BENT (1->6)" if w_bent > 0 else "STRAIGHT (1->5)"
        cv2.putText(canvas, f"{word} [{kind}]", (px + 22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 230), 1, cv2.LINE_AA)
        y += 24

    return canvas


def _load_words_file(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [line.strip().upper() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pick_words_file_for_image(img_path: Path, examples_dir: Path) -> Path:
    compact_name = re.sub(r"[^a-z0-9]", "", img_path.stem.lower())
    if "8x8" in compact_name:
        cand = Path("text_files/words_8x8.txt")
        if cand.exists():
            return cand
    return examples_dir / "words.txt"


def _clean_slug(stem: str) -> str:
    s = re.sub(r"\s*x\s*", "x", stem.strip().lower())
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "board"


def _run_canonical_bent_showcase(output_dir: Path) -> B2CaseResult:
    """Exact 9x9 board from the report figure: bent CAMERA (1..6) + straight PIXEL (1..5)."""
    grid_9x9 = [
        list("FNWNUJPGZ"),
        list("PCAFQQHZA"),
        list("ALSMCEZYH"),
        list("HWBEXYNTO"),
        list("BARPWDULA"),
        list("EXCDZAOFR"),
        list("XKMPEFVBP"),
        list("HCPIXELVY"),
        list("YSXCDRPRM"),
    ]
    words = ["CAMERA", "PIXEL"]
    absent_words = ["ZZZZQX", "QWRTYX"]

    t0 = time.perf_counter()
    raw = search_raw_grid(grid_9x9, words)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    matches = _normalize_matches(raw, words)
    all_paths = [p for paths in matches.values() for p in paths]
    bent_count = sum(1 for p in all_paths if len(p) >= 3 and is_bent_path(p))
    no_reuse = all(len(set(p)) == len(p) for p in all_paths)

    absent_raw = search_raw_grid(grid_9x9, absent_words)
    absent_norm = _normalize_matches(absent_raw, absent_words)
    absent_fp = sum(len(absent_norm.get(w, [])) for w in absent_words)

    out_img_name = "solved_bent_camera_9x9.png"
    vis = _render_bent_demo_board(
        grid_9x9,
        matches,
        "B2 Bent Demo (CAMERA 1..6)",
        elapsed_ms=elapsed_ms,
    )
    cv2.imwrite(str(output_dir / out_img_name), vis)

    return B2CaseResult(
        case_name="bent_camera_9x9_diagram",
        source_type="canonical_bent_demo",
        image_file="report_diagram_9x9",
        words_file="CAMERA, PIXEL",
        rows=9,
        cols=9,
        rotation_deg=0,
        target_words=len(words),
        found_words=sum(1 for w in words if len(matches.get(w, [])) > 0),
        total_occurrences=len(all_paths),
        bent_occurrences=bent_count,
        absent_false_positives=absent_fp,
        no_cell_reuse_ok=no_reuse,
        elapsed_ms=round(elapsed_ms, 3),
        per_frame_budget_ok=elapsed_ms < 66.7,
        saved_image=out_img_name,
    )


def run_b2_experiments(output_dir: Path) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    for old_png in output_dir.glob("*.png"):
        old_png.unlink()

    examples_dir = Path("data/Examples")
    reader = LetterReader(use_secondary_features=True)
    results: List[B2CaseResult] = []

    puzzle_imgs = sorted(
        p
        for p in examples_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg") and "_solution" not in p.stem.lower()
    )

    for img_path in puzzle_imgs:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        words_path = _pick_words_file_for_image(img_path, examples_dir)
        words = _load_words_file(words_path)
        if not words:
            continue

        t0 = time.perf_counter()
        prep = preprocess_frame(frame, max_width=640)
        grid_res = detect_grid(prep)
        if grid_res is None:
            continue

        solve_res = wasla_solve_best_orientation(grid_res, words, reader, allow_tolerant=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        matches = _normalize_matches(solve_res, words)
        found_words = sum(1 for w in words if len(matches.get(w, [])) > 0)
        all_paths = [p for paths in matches.values() for p in paths]
        bent_count = sum(1 for p in all_paths if len(p) >= 3 and is_bent_path(p))
        no_reuse = all(len(set(p)) == len(p) for p in all_paths)

        absent_words = ["ZZZZQX", "QWRTYX"]
        absent_res = wasla_solve_best_orientation(grid_res, absent_words, reader, allow_tolerant=False)
        absent_norm = _normalize_matches(absent_res, absent_words)
        absent_fp = sum(len(absent_norm.get(w, [])) for w in absent_words)

        slug = _clean_slug(img_path.stem)
        out_img_name = f"solved_{slug}.png"
        vis = _render_solved_real_board(
            frame,
            grid_res,
            matches,
            f"B2 Solver - {slug}",
            elapsed_ms=elapsed_ms,
        )
        cv2.imwrite(str(output_dir / out_img_name), vis)

        results.append(
            B2CaseResult(
                case_name=slug,
                source_type="real_puzzle_board",
                image_file=str(img_path.as_posix()),
                words_file=str(words_path.as_posix()),
                rows=grid_res.rows,
                cols=grid_res.cols,
                rotation_deg=int(getattr(solve_res, "rotation_deg", 0)),
                target_words=len(words),
                found_words=found_words,
                total_occurrences=len(all_paths),
                bent_occurrences=bent_count,
                absent_false_positives=absent_fp,
                no_cell_reuse_ok=no_reuse,
                elapsed_ms=round(elapsed_ms, 3),
                per_frame_budget_ok=elapsed_ms < 66.7,
                saved_image=out_img_name,
            )
        )

    results.append(_run_canonical_bent_showcase(output_dir))

    payload = {
        "suite": "B2_bent_path_word_search",
        "budget_threshold_ms_15fps": 66.7,
        "cases": [asdict(r) for r in results],
    }

    json_path = output_dir / "b2_experiments_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# B2 Experiments Results (Bent-Path Word Search)",
        "",
        "| Board | Type | Grid | Rotation | Found Words | Occurrences | Bent Paths | Absent FP | No-Reuse | Time (ms) | Solved Image |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | --- |",
    ]
    for r in results:
        md_lines.append(
            f"| {r.case_name} | {r.source_type} | {r.rows}x{r.cols} | {r.rotation_deg} deg | {r.found_words}/{r.target_words} "
            f"| {r.total_occurrences} | {r.bent_occurrences} | {r.absent_false_positives} "
            f"| {'PASS' if r.no_cell_reuse_ok else 'FAIL'} | {r.elapsed_ms:.3f} | `{r.saved_image}` |"
        )
    md_path = output_dir / "b2_experiments_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return payload


if __name__ == "__main__":
    out = Path("results/b2")
    summary = run_b2_experiments(out)
    print(f"Wrote B2 results to {out.resolve()}")
    for c in summary["cases"]:
        print(
            f" - {c['case_name']} ({c['rows']}x{c['cols']}, rot={c['rotation_deg']}°): "
            f"found={c['found_words']}/{c['target_words']}, bent={c['bent_occurrences']}, "
            f"fp={c['absent_false_positives']}, {c['elapsed_ms']} ms -> {c['saved_image']}"
        )