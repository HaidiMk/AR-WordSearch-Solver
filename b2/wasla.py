"""B2 Core: Trie + 8-Neighbor Backtracking & Wasla Polyline Subclass.

Directly reuses `ar_wordsearch` without duplicating T1–T5 code:
- Uses `ar_wordsearch.word_search` dataclasses (`WordOccurrence`, `WordMatchResult`,
  `PuzzleSolveResult`, `Substitution`, `WORD_COLORS_BGR`, `unrotate_cell`).
- Subclasses `ar_wordsearch.ar_overlay.AROverlayProjector` (inherits 100% of T5
  ROI H_inv projection, cv2.blendLinear, and Lab/YCrCb/NCC occlusion masking).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

NEIGHBORS_8: Tuple[Tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


class TrieNode:
    __slots__ = ("children", "word")

    def __init__(self) -> None:
        self.children: Dict[str, TrieNode] = {}
        self.word: Optional[str] = None


class Trie:
    """Prefix Trie for early branch pruning during 8-neighbor backtracking."""

    def __init__(self, words: Sequence[str]) -> None:
        self.root = TrieNode()
        self.words: List[str] = []
        seen = set()
        for raw in words:
            w = "".join(ch for ch in raw.strip().upper() if "A" <= ch <= "Z")
            if w and w not in seen:
                seen.add(w)
                self.words.append(w)
                node = self.root
                for ch in w:
                    node = node.children.setdefault(ch, TrieNode())
                node.word = w


def is_bent_path(path: Sequence[Tuple[int, int]]) -> bool:
    """True if the path turns at least once (non-collinear)."""
    if len(path) < 3:
        return False
    dr0, dc0 = path[1][0] - path[0][0], path[1][1] - path[0][1]
    return any(
        (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]) != (dr0, dc0)
        for i in range(2, len(path))
    )


def search_raw_grid(
    grid: Sequence[Sequence[str]],
    words: Sequence[str],
    max_paths_per_word: int = 50,
) -> Tuple[Dict[str, List[List[Tuple[int, int]]]], float, int, int]:
    """Trie-pruned 8-neighbor Backtracking (no cell reuse). Returns (paths, ms, nodes, pruned)."""
    t0 = time.perf_counter()
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    norm = [[str(grid[r][c]).strip().upper()[:1] for c in range(cols)] for r in range(rows)]

    trie = Trie(words)
    found: Dict[str, List[List[Tuple[int, int]]]] = {w: [] for w in trie.words}
    seen: Dict[str, set] = {w: set() for w in trie.words}
    palindromes = {w for w in trie.words if len(w) > 1 and w == w[::-1]}

    adj = [
        [[(r + dr, c + dc) for dr, dc in NEIGHBORS_8 if 0 <= r + dr < rows and 0 <= c + dc < cols] for c in range(cols)]
        for r in range(rows)
    ]
    visited = [[False] * cols for _ in range(rows)]
    path: List[Tuple[int, int]] = []
    nodes_visited = 0
    branches_pruned = 0

    def dfs(r: int, c: int, node: TrieNode) -> None:
        nonlocal nodes_visited, branches_pruned
        nodes_visited += 1
        if node.word is not None:
            w = node.word
            if len(found[w]) < max_paths_per_word:
                sig = tuple(path)
                canon = min(sig, sig[::-1]) if w in palindromes else sig
                if canon not in seen[w]:
                    seen[w].add(canon)
                    found[w].append(list(path))
        if not node.children:
            return
        children = node.children
        for nr, nc in adj[r][c]:
            if visited[nr][nc]:
                continue
            nxt = children.get(norm[nr][nc])
            if nxt is None:
                branches_pruned += 1
                continue
            visited[nr][nc] = True
            path.append((nr, nc))
            dfs(nr, nc, nxt)
            path.pop()
            visited[nr][nc] = False

    root_ch = trie.root.children
    for r in range(rows):
        for c in range(cols):
            start = root_ch.get(norm[r][c])
            if start is None:
                branches_pruned += 1
                continue
            visited[r][c] = True
            path.append((r, c))
            dfs(r, c, start)
            path.pop()
            visited[r][c] = False

    # Put bent paths first so Wasla turns are visible immediately before pressing [n]
    for w in trie.words:
        found[w].sort(key=lambda p: (0 if is_bent_path(p) else 1, p[0][0], p[0][1]))

    return found, (time.perf_counter() - t0) * 1000.0, nodes_visited, branches_pruned


def _wasla_tolerant_word(word: str, read_result, orig_rows: int, orig_cols: int, max_paths: int = 10):
    """1-mismatch tolerant free-path fallback using T3 Top-3 candidates in uncertain cells."""
    from ar_wordsearch.word_search import Substitution, WordOccurrence, unrotate_cell

    w = word.strip().upper()
    L = len(w)
    if L < 3:
        return []

    R, C = read_result.rows, read_result.cols
    letters, confs, top3, k = read_result.letters, read_result.confidences, read_result.top3, read_result.rotation_k
    adj = [[[(r + dr, c + dc) for dr, dc in NEIGHBORS_8 if 0 <= r + dr < R and 0 <= c + dc < C] for c in range(C)] for r in range(R)]
    visited = [[False] * C for _ in range(R)]
    path: List[Tuple[int, int]] = []
    occs: List[WordOccurrence] = []
    seen = set()
    is_pal = L > 1 and w == w[::-1]

    def match_cell(r: int, c: int, target: str, used_sub: bool):
        rc = letters[r][c]
        cf = float(confs[r, c])
        if rc == target:
            return True, cf, None
        if used_sub:
            return False, 0.0, None
        for cand_ch, c_sc in top3[r][c][1:]:
            if cand_ch == target:
                c_sc = float(c_sc)
                margin = cf - c_sc
                if c_sc >= 0.45 and (cf < 0.80 or margin <= 0.24) and margin <= 0.30:
                    return True, c_sc, Substitution(r, c, rc, target, cf, c_sc)
        return False, 0.0, None

    def dfs(r: int, c: int, idx: int, score_sum: float, sub: Optional[Substitution]) -> None:
        if len(occs) >= max_paths:
            return
        if idx == L - 1:
            if sub is None or (score_sum / float(L)) < 0.65:
                return
            sig = tuple(path)
            canon = min(sig, sig[::-1]) if is_pal else sig
            if canon in seen:
                return
            seen.add(canon)
            orig_t = tuple(unrotate_cell(pr, pc, orig_rows, orig_cols, k) for pr, pc in path)
            occs.append(WordOccurrence(w, path[0], "WASLA" if is_bent_path(path) else "LINE", sig, orig_t, "tolerant", score_sum / float(L), (sub,)))
            return
        nxt_ch = w[idx + 1]
        for nr, nc in adj[r][c]:
            if visited[nr][nc]:
                continue
            ok, sc, s_new = match_cell(nr, nc, nxt_ch, sub is not None)
            if not ok:
                continue
            visited[nr][nc] = True
            path.append((nr, nc))
            dfs(nr, nc, idx + 1, score_sum + sc, sub if sub is not None else s_new)
            path.pop()
            visited[nr][nc] = False

    for r in range(R):
        for c in range(C):
            ok, sc, s0 = match_cell(r, c, w[0], False)
            if not ok:
                continue
            visited[r][c] = True
            path.append((r, c))
            dfs(r, c, 0, sc, s0)
            path.pop()
            visited[r][c] = False

    occs.sort(key=lambda o: (0 if o.direction == "WASLA" else 1, -o.mean_confidence))
    return occs


def wasla_search_words(
    words: List[str],
    read_result,
    orig_rows: Optional[int] = None,
    orig_cols: Optional[int] = None,
    allow_tolerant: bool = True,
):
    """Drop-in replacement for `ar_wordsearch.word_search.search_words` (same signature!)."""
    from ar_wordsearch.word_search import WordMatchResult, WordOccurrence, unrotate_cell

    o_rows = read_result.rows if orig_rows is None else orig_rows
    o_cols = read_result.cols if orig_cols is None else orig_cols
    k, confs = read_result.rotation_k, read_result.confidences

    clean_words = [w.strip().upper() for w in words if w.strip()]
    paths_map, _, _, _ = search_raw_grid(read_result.letters, clean_words)

    results: List[WordMatchResult] = []
    for w in clean_words:
        plist = paths_map.get(w, [])
        if plist:
            occs = [
                WordOccurrence(
                    word=w,
                    start_cell=p[0],
                    direction="WASLA" if is_bent_path(p) else "LINE",
                    cells=tuple(p),
                    orig_cells=tuple(unrotate_cell(pr, pc, o_rows, o_cols, k) for pr, pc in p),
                    match_type="exact",
                    mean_confidence=float(np.mean([float(confs[pr, pc]) for pr, pc in p])),
                    substitutions=(),
                )
                for p in plist
            ]
            occs.sort(key=lambda o: (0 if o.direction == "WASLA" else 1, -o.mean_confidence))
            p0 = occs[0]
            results.append(WordMatchResult(w, True, "exact", p0.start_cell, p0.direction, p0.cells, p0.orig_cells, p0.mean_confidence, (), occs))
            continue

        if allow_tolerant and getattr(read_result, "top3", None) is not None:
            tol = _wasla_tolerant_word(w, read_result, o_rows, o_cols)
            if tol:
                p0 = tol[0]
                results.append(WordMatchResult(w, True, "tolerant", p0.start_cell, p0.direction, p0.cells, p0.orig_cells, p0.mean_confidence, p0.substitutions, tol))
                continue

        results.append(WordMatchResult(word=w, found=False, match_type="not_found"))
    return results


def wasla_solve_best_orientation(grid_result, words: List[str], reader, allow_tolerant: bool = True):
    """Drop-in replacement for `ar_wordsearch.word_search.solve_best_orientation` (same signature!)."""
    from ar_wordsearch.word_search import PuzzleSolveResult

    all_reads = reader.read_all_orientations(grid_result.warped_gray, grid_result.cell_size)
    best_key = None
    best_bundle = None
    orientation_scores: Dict[int, Tuple[int, int, float]] = {}

    for rr in all_reads:
        matches = wasla_search_words(words, rr, orig_rows=grid_result.rows, orig_cols=grid_result.cols, allow_tolerant=allow_tolerant)
        exact_cnt = sum(1 for m in matches if m.match_type == "exact")
        tol_cnt = sum(1 for m in matches if m.match_type == "tolerant")
        found_cnt = exact_cnt + tol_cnt
        confs = [m.mean_confidence for m in matches if m.found]
        mean_m = float(np.mean(confs)) if confs else 0.0

        orientation_scores[rr.rotation_k * 90] = (exact_cnt, found_cnt, round(rr.mean_confidence, 4))
        key = (found_cnt, exact_cnt, round(mean_m, 4), round(rr.mean_confidence, 4))
        if best_key is None or key > best_key:
            best_key = key
            best_bundle = (rr, matches, exact_cnt, tol_cnt, found_cnt)

    assert best_bundle is not None
    rr, matches, exact_cnt, tol_cnt, found_cnt = best_bundle
    return PuzzleSolveResult(rr.rotation_k, rr.rotation_k * 90, rr, matches, exact_cnt, tol_cnt, found_cnt, len(matches), orientation_scores)


def make_wasla_projector_class():
    """Create WaslaProjector subclassing `ar_wordsearch.ar_overlay.AROverlayProjector`."""
    from ar_wordsearch.ar_overlay import AROverlayProjector
    from ar_wordsearch.word_search import WORD_COLORS_BGR

    class WaslaProjector(AROverlayProjector):
        """Inherits 100% of T5 AROverlayProjector; only draws numbered Polylines + [n] cycling."""

        active_instance: Optional["WaslaProjector"] = None

        def __init__(self, alpha: float = 0.42, enable_occlusion_mask: bool = True, mask_size: int = 128) -> None:
            super().__init__(alpha=alpha, enable_occlusion_mask=enable_occlusion_mask, mask_size=mask_size)
            self.active_path_indices: Dict[str, int] = {}
            self._last_solve = None
            WaslaProjector.active_instance = self

        def reset(self) -> None:
            super().reset()
            self.active_path_indices.clear()
            self._last_solve = None

        def project(self, frame_bgr, grid_result, solve_result, prep=None):
            self._last_solve = solve_result
            return super().project(frame_bgr, grid_result, solve_result, prep=prep)

        def cycle_next_path(self) -> int:
            if self._last_solve is None:
                return 0
            cycled = 0
            for m in self._last_solve.matches:
                if m.found and len(m.occurrences) > 1:
                    self.active_path_indices[m.word] = (self.active_path_indices.get(m.word, 0) + 1) % len(m.occurrences)
                    cycled += 1
            return cycled

        def _active_occ(self, m):
            if not m.found or not m.occurrences:
                return None
            return m.occurrences[self.active_path_indices.get(m.word, 0) % len(m.occurrences)]

        def _make_cache_key(self, grid_result, solve_result) -> Tuple:
            sig = tuple(
                (i, m.word, self.active_path_indices.get(m.word, 0), self._active_occ(m).orig_cells)
                for i, m in enumerate(solve_result.matches)
                if self._active_occ(m) is not None
            )
            return (grid_result.rows, grid_result.cols, grid_result.cell_size, solve_result.rotation_k, sig)

        def _build_overlay_canvas(self, rows: int, cols: int, cell_size: int, solve_result) -> np.ndarray:
            h, w = rows * cell_size, cols * cell_size
            color_layer = np.zeros((h, w, 3), dtype=np.float32)
            alpha_layer = np.zeros((h, w), dtype=np.float32)
            thick = max(8, int(round(cell_size * 0.48)))
            rad = max(4, thick // 2)
            badge_r = max(7, int(round(cell_size * 0.20)))

            def center(r: int, c: int) -> Tuple[int, int]:
                return (int(round((c + 0.5) * cell_size)), int(round((r + 0.5) * cell_size)))

            # Pass 1: Rounded semi-transparent Polylines
            for idx, m in enumerate(solve_result.matches):
                occ = self._active_occ(m)
                if occ is None or not occ.orig_cells:
                    continue
                col_bgr = np.array(WORD_COLORS_BGR[idx % len(WORD_COLORS_BGR)], dtype=np.float32)
                pts = [center(r, c) for r, c in occ.orig_cells]
                stroke = np.zeros((h, w), dtype=np.uint8)
                if len(pts) == 1:
                    cv2.circle(stroke, pts[0], rad, 255, -1, lineType=cv2.LINE_AA)
                else:
                    cv2.polylines(stroke, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, 255, thick, lineType=cv2.LINE_AA)
                    for pt in pts:
                        cv2.circle(stroke, pt, rad, 255, -1, lineType=cv2.LINE_AA)

                a_src = stroke.astype(np.float32) * (self.alpha / 255.0)
                out_a = a_src + alpha_layer * (1.0 - a_src)
                safe_a = np.maximum(out_a, 1e-6)
                color_layer = (col_bgr[None, None, :] * a_src[:, :, None] + color_layer * (alpha_layer * (1.0 - a_src))[:, :, None]) / safe_a[:, :, None]
                alpha_layer = out_a

            canvas_bgr = np.clip(color_layer, 0, 255).astype(np.uint8)

            # Pass 2: Numbered badges (1..N) + end arrow
            for idx, m in enumerate(solve_result.matches):
                occ = self._active_occ(m)
                if occ is None or not occ.orig_cells:
                    continue
                col = WORD_COLORS_BGR[idx % len(WORD_COLORS_BGR)]
                dark = (max(20, int(col[0] * 0.45)), max(20, int(col[1] * 0.45)), max(20, int(col[2] * 0.45)))
                pts = [center(r, c) for r, c in occ.orig_cells]
                if len(pts) >= 2:
                    p_prev, p_end = pts[-2], pts[-1]
                    mid = (int(round(p_prev[0] * 0.35 + p_end[0] * 0.65)), int(round(p_prev[1] * 0.35 + p_end[1] * 0.65)))
                    at = max(2, cell_size // 22)
                    cv2.arrowedLine(canvas_bgr, p_prev, mid, (255, 255, 255), at, tipLength=0.38, line_type=cv2.LINE_AA)
                    am = np.zeros((h, w), dtype=np.uint8)
                    cv2.arrowedLine(am, p_prev, mid, 255, at, tipLength=0.38, line_type=cv2.LINE_AA)
                    alpha_layer = np.maximum(alpha_layer, am.astype(np.float32) * (0.88 / 255.0))

                for step_i, (r, c) in enumerate(occ.orig_cells, start=1):
                    cx, cy = center(r, c)
                    bx, by = int(round(cx - cell_size * 0.28)), int(round(cy - cell_size * 0.28))
                    cv2.circle(canvas_bgr, (bx, by), badge_r, dark, -1, lineType=cv2.LINE_AA)
                    cv2.circle(canvas_bgr, (bx, by), badge_r, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                    bm = np.zeros((h, w), dtype=np.uint8)
                    cv2.circle(bm, (bx, by), badge_r + 1, 255, -1, lineType=cv2.LINE_AA)
                    alpha_layer = np.maximum(alpha_layer, bm.astype(np.float32) * (0.94 / 255.0))
                    lbl = str(step_i)
                    fs = max(0.32, badge_r / 22.0)
                    (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
                    cv2.putText(canvas_bgr, lbl, (bx - tw // 2, by + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)

            out = np.zeros((h, w, 4), dtype=np.uint8)
            out[:, :, :3] = canvas_bgr
            out[:, :, 3] = np.clip(alpha_layer * 255.0, 0, 255).astype(np.uint8)
            return out

    return WaslaProjector
