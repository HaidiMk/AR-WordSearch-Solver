

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .grid_detector import GridDetectionResult
from .grid_map import DIRECTIONS_8
from .letter_reader import GridReadResult, LetterReader


@dataclass(frozen=True)
class Substitution:

    row: int
    col: int
    read_letter: str
    used_letter: str
    read_confidence: float
    candidate_confidence: float


@dataclass(frozen=True)
class WordOccurrence:

    word: str
    start_cell: Tuple[int, int]                
    direction: str                            
    cells: Tuple[Tuple[int, int], ...]         
    orig_cells: Tuple[Tuple[int, int], ...]     
    match_type: str                             
    mean_confidence: float
    substitutions: Tuple[Substitution, ...] = ()


@dataclass
class WordMatchResult:

    word: str
    found: bool
    match_type: str                           
    start_cell: Optional[Tuple[int, int]] = None
    direction: Optional[str] = None
    cells: Tuple[Tuple[int, int], ...] = ()
    orig_cells: Tuple[Tuple[int, int], ...] = ()
    mean_confidence: float = 0.0
    substitutions: Tuple[Substitution, ...] = ()
    occurrences: List[WordOccurrence] = field(default_factory=list)


@dataclass
class PuzzleSolveResult:

    rotation_k: int                             
    rotation_deg: int
    read_result: GridReadResult
    matches: List[WordMatchResult]
    exact_count: int
    tolerant_count: int
    found_count: int
    total_words: int
    orientation_scores: Dict[int, Tuple[int, int, float]]  



def unrotate_cell(
    r_rot: int,
    c_rot: int,
    orig_rows: int,
    orig_cols: int,
    rotation_k: int,
) -> Tuple[int, int]:
    k = rotation_k % 4
    if k == 0:
        return r_rot, c_rot
    elif k == 1:
        return orig_rows - 1 - c_rot, r_rot
    elif k == 2:
        return orig_rows - 1 - r_rot, orig_cols - 1 - c_rot
    else:
        return c_rot, orig_cols - 1 - r_rot



def _deduplicate_occurrences(
    occurrences: List[WordOccurrence],
    is_palindrome: bool,
) -> List[WordOccurrence]:
    seen = set()
    unique: List[WordOccurrence] = []
    for occ in occurrences:
        key = occ.cells
        if is_palindrome:
            rev = occ.cells[::-1]
            canon = min(key, rev)
        else:
            canon = key
        if canon not in seen:
            seen.add(canon)
            unique.append(occ)
    return unique


def search_word_exact(
    word: str,
    read_result: GridReadResult,
    orig_rows: int,
    orig_cols: int,
) -> List[WordOccurrence]:
    w = word.strip().upper()
    L = len(w)
    if L == 0:
        return []

    R, C = read_result.rows, read_result.cols
    letters = read_result.letters
    confs = read_result.confidences
    k = read_result.rotation_k

    found: List[WordOccurrence] = []
    for r in range(R):
        for c in range(C):
            if letters[r][c] != w[0]:
                continue
            for dname, dr, dc in DIRECTIONS_8:
                end_r = r + dr * (L - 1)
                end_c = c + dc * (L - 1)
                if not (0 <= end_r < R and 0 <= end_c < C):
                    continue

                ok = True
                path: List[Tuple[int, int]] = []
                conf_sum = 0.0
                for step in range(L):
                    nr = r + dr * step
                    nc = c + dc * step
                    if letters[nr][nc] != w[step]:
                        ok = False
                        break
                    path.append((nr, nc))
                    conf_sum += float(confs[nr, nc])

                if ok:
                    cells_t = tuple(path)
                    orig_t = tuple(
                        unrotate_cell(pr, pc, orig_rows, orig_cols, k) for pr, pc in path
                    )
                    found.append(
                        WordOccurrence(
                            word=w,
                            start_cell=(r, c),
                            direction=dname,
                            cells=cells_t,
                            orig_cells=orig_t,
                            match_type="exact",
                            mean_confidence=conf_sum / float(L),
                            substitutions=(),
                        )
                    )

    return _deduplicate_occurrences(found, is_palindrome=(L > 1 and w == w[::-1]))


def search_word_tolerant(
    word: str,
    read_result: GridReadResult,
    orig_rows: int,
    orig_cols: int,
    max_subs: Optional[int] = None,
    low_conf_thresh: float = 0.78,
    max_top1_margin: float = 0.22,
    min_cand_score: float = 0.45,
    min_word_mean_conf: float = 0.65,
) -> List[WordOccurrence]:
   
    w = word.strip().upper()
    L = len(w)
    if L < 3:
        return []

    allowed_subs = (1 if L <= 4 else 2) if max_subs is None else max_subs
    R, C = read_result.rows, read_result.cols
    letters = read_result.letters
    confs = read_result.confidences
    top3_grid = read_result.top3
    k = read_result.rotation_k

    found: List[WordOccurrence] = []
    for r in range(R):
        for c in range(C):
            for dname, dr, dc in DIRECTIONS_8:
                end_r = r + dr * (L - 1)
                end_c = c + dc * (L - 1)
                if not (0 <= end_r < R and 0 <= end_c < C):
                    continue

                subs: List[Substitution] = []
                path: List[Tuple[int, int]] = []
                score_sum = 0.0
                ok = True

                for step in range(L):
                    nr = r + dr * step
                    nc = c + dc * step
                    target_ch = w[step]
                    read_ch = letters[nr][nc]
                    read_conf = float(confs[nr, nc])

                    if read_ch == target_ch:
                        path.append((nr, nc))
                        score_sum += read_conf
                        continue

                    if len(subs) >= allowed_subs:
                        ok = False
                        break

                    cand_score: Optional[float] = None
                    for cand_ch, c_sc in top3_grid[nr][nc][1:]:
                        if cand_ch == target_ch:
                            cand_score = float(c_sc)
                            break

                    if cand_score is None or cand_score < min_cand_score:
                        ok = False
                        break

                    margin = read_conf - cand_score
                    is_uncertain = (read_conf < low_conf_thresh) or (margin <= max_top1_margin)
                    if not is_uncertain or margin > 0.30:
                        ok = False
                        break

                    subs.append(
                        Substitution(
                            row=nr,
                            col=nc,
                            read_letter=read_ch,
                            used_letter=target_ch,
                            read_confidence=read_conf,
                            candidate_confidence=cand_score,
                        )
                    )
                    path.append((nr, nc))
                    score_sum += cand_score

                if ok and len(subs) > 0:
                    mean_sc = score_sum / float(L)
                    if mean_sc < min_word_mean_conf:
                        continue
                    cells_t = tuple(path)
                    orig_t = tuple(
                        unrotate_cell(pr, pc, orig_rows, orig_cols, k) for pr, pc in path
                    )
                    found.append(
                        WordOccurrence(
                            word=w,
                            start_cell=(r, c),
                            direction=dname,
                            cells=cells_t,
                            orig_cells=orig_t,
                            match_type="tolerant",
                            mean_confidence=mean_sc,
                            substitutions=tuple(subs),
                        )
                    )

    found.sort(key=lambda o: (len(o.substitutions), -o.mean_confidence))
    return _deduplicate_occurrences(found, is_palindrome=(L > 1 and w == w[::-1]))


def search_words(
    words: List[str],
    read_result: GridReadResult,
    orig_rows: Optional[int] = None,
    orig_cols: Optional[int] = None,
    allow_tolerant: bool = True,
) -> List[WordMatchResult]:
    o_rows = read_result.rows if orig_rows is None else orig_rows
    o_cols = read_result.cols if orig_cols is None else orig_cols

    results: List[WordMatchResult] = []
    for raw_w in words:
        w = raw_w.strip().upper()
        if not w:
            continue

        exact_occs = search_word_exact(w, read_result, o_rows, o_cols)
        if exact_occs:
            exact_occs.sort(key=lambda o: -o.mean_confidence)
            primary = exact_occs[0]
            results.append(
                WordMatchResult(
                    word=w,
                    found=True,
                    match_type="exact",
                    start_cell=primary.start_cell,
                    direction=primary.direction,
                    cells=primary.cells,
                    orig_cells=primary.orig_cells,
                    mean_confidence=primary.mean_confidence,
                    substitutions=(),
                    occurrences=exact_occs,
                )
            )
            continue

        if allow_tolerant:
            tol_occs = search_word_tolerant(w, read_result, o_rows, o_cols)
            if tol_occs:
                primary = tol_occs[0]
                results.append(
                    WordMatchResult(
                        word=w,
                        found=True,
                        match_type="tolerant",
                        start_cell=primary.start_cell,
                        direction=primary.direction,
                        cells=primary.cells,
                        orig_cells=primary.orig_cells,
                        mean_confidence=primary.mean_confidence,
                        substitutions=primary.substitutions,
                        occurrences=tol_occs,
                    )
                )
                continue

        results.append(WordMatchResult(word=w, found=False, match_type="not_found"))

    return results



def solve_best_orientation(
    grid_result: GridDetectionResult,
    words: List[str],
    reader: LetterReader,
    allow_tolerant: bool = True,
) -> PuzzleSolveResult:
    all_reads = reader.read_all_orientations(
        grid_result.warped_gray, grid_result.cell_size
    )

    best_key: Optional[Tuple[int, int, float, float]] = None
    best_bundle = None
    orientation_scores: Dict[int, Tuple[int, int, float]] = {}

    for rr in all_reads:
        matches = search_words(
            words,
            rr,
            orig_rows=grid_result.rows,
            orig_cols=grid_result.cols,
            allow_tolerant=allow_tolerant,
        )
        exact_cnt = sum(1 for m in matches if m.match_type == "exact")
        tol_cnt = sum(1 for m in matches if m.match_type == "tolerant")
        found_cnt = exact_cnt + tol_cnt
        matched_confs = [m.mean_confidence for m in matches if m.found]
        mean_matched = float(np.mean(matched_confs)) if matched_confs else 0.0

        deg = rr.rotation_k * 90
        orientation_scores[deg] = (exact_cnt, found_cnt, round(rr.mean_confidence, 4))

        rank_key = (found_cnt, exact_cnt, round(mean_matched, 4), round(rr.mean_confidence, 4))
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_bundle = (rr, matches, exact_cnt, tol_cnt, found_cnt)

    assert best_bundle is not None
    rr, matches, exact_cnt, tol_cnt, found_cnt = best_bundle
    return PuzzleSolveResult(
        rotation_k=rr.rotation_k,
        rotation_deg=rr.rotation_k * 90,
        read_result=rr,
        matches=matches,
        exact_count=exact_cnt,
        tolerant_count=tol_cnt,
        found_count=found_cnt,
        total_words=len(matches),
        orientation_scores=orientation_scores,
    )



WORD_COLORS_BGR: Tuple[Tuple[int, int, int], ...] = (
    (75, 85, 235),    
    (235, 145, 55),   
    (115, 195, 70),  
    (45, 175, 245), 
    (205, 95, 165),   
    (165, 185, 45),  
    (160, 85, 230),  
    (70, 145, 175),  
    (215, 130, 100),  
    (95, 120, 210),  
)


def draw_word_matches_overlay(
    frame: np.ndarray,
    grid_result: GridDetectionResult,
    solve_result: Optional[PuzzleSolveResult],
    alpha: float = 0.42,
) -> np.ndarray:
    if solve_result is None or solve_result.found_count == 0:
        return frame

    vis = frame.copy()
    overlay = frame.copy()

    edges = [
        float(np.linalg.norm(grid_result.corners[(i + 1) % 4] - grid_result.corners[i]))
        for i in range(4)
    ]
    avg_cell_px = min(edges) / float(max(grid_result.rows, grid_result.cols))
    thickness = max(8, int(round(avg_cell_px * 0.58)))

    gmap = grid_result.grid_map
    for idx, match in enumerate(solve_result.matches):
        if not match.found or not match.orig_cells:
            continue
        color = WORD_COLORS_BGR[idx % len(WORD_COLORS_BGR)]
        for occ in match.occurrences:
            if not occ.orig_cells:
                continue
            r0, c0 = occ.orig_cells[0]
            r1, c1 = occ.orig_cells[-1]
            p0 = gmap.cell(r0, c0).image_center
            p1 = gmap.cell(r1, c1).image_center
            pt0 = (int(round(p0[0])), int(round(p0[1])))
            pt1 = (int(round(p1[0])), int(round(p1[1])))
            cv2.line(overlay, pt0, pt1, color, thickness, lineType=cv2.LINE_AA)
            if occ.match_type == "tolerant":
                # Bright yellow center highlight to indicate "found with doubt"
                cv2.line(vis, pt0, pt1, (0, 220, 255), 2, lineType=cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, vis, 1.0 - alpha, 0.0, vis)
    return vis


def draw_word_status_bar(
    frame: np.ndarray,
    words: List[str],
    solve_result: Optional[PuzzleSolveResult],
) -> np.ndarray:
    if not words:
        return frame

    vis = frame.copy()
    h, w = vis.shape[:2]
    bar_h = 56
    y0 = h - bar_h

    overlay = vis.copy()
    cv2.rectangle(overlay, (0, y0), (w, h), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.80, vis, 0.20, 0.0, vis)

    match_map: Dict[str, Tuple[int, WordMatchResult]] = {}
    if solve_result is not None:
        for idx, m in enumerate(solve_result.matches):
            match_map[m.word] = (idx, m)

    found_cnt = solve_result.found_count if solve_result is not None else 0
    header_txt = f"FOUND {found_cnt}/{len(words)}"
    cv2.putText(
        vis, header_txt, (12, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 240, 255), 2, cv2.LINE_AA
    )

    x_cursor = 148
    y_pill = y0 + 13
    pill_h = 30
    for idx, word in enumerate(words):
        entry = match_map.get(word)
        if entry is not None and entry[1].found:
            c_idx, m = entry
            bg_col = WORD_COLORS_BGR[c_idx % len(WORD_COLORS_BGR)]
            label = f"{word}?" if m.match_type == "tolerant" else word
            txt_col = (255, 255, 255)
            border_col = (0, 225, 255) if m.match_type == "tolerant" else bg_col
        else:
            bg_col = (58, 62, 74)
            label = word
            txt_col = (180, 185, 198)
            border_col = (95, 95, 145)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        pill_w = tw + 16
        if x_cursor + pill_w > w - 10:
            break
        cv2.rectangle(vis, (x_cursor, y_pill), (x_cursor + pill_w, y_pill + pill_h), bg_col, -1)
        cv2.rectangle(vis, (x_cursor, y_pill), (x_cursor + pill_w, y_pill + pill_h), border_col, 1)
        cv2.putText(
            vis,
            label,
            (x_cursor + 8, y_pill + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            txt_col,
            1,
            cv2.LINE_AA,
        )
        x_cursor += pill_w + 8

    return vis
