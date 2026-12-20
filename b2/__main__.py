"""B2 Wasla Launcher — Runs your exact `ar_wordsearch` app with B2 plugged in.

ZERO duplicated code from T1–T5 and ZERO changes to `ar_wordsearch/`!
Simply injects B2's `wasla_search_words`, `wasla_solve_best_orientation`, `WaslaProjector`,
and key `[n]` (cycle alternative paths) directly into `ar_wordsearch.__main__.main()`.

Usage:
    python -m b2 --source 0 --words words.txt --debug
    python -m b2 --source http://192.168.137.33:8080/video --words words.txt --debug
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import ar_wordsearch.__main__ as core_main
import ar_wordsearch.tracker as core_tracker
from ar_wordsearch.word_search import WORD_COLORS_BGR

from .wasla import make_wasla_projector_class, wasla_search_words, wasla_solve_best_orientation


def main() -> int:
    WaslaProjector = make_wasla_projector_class()

    # 1. Plug B2 Trie+Backtracking & Polyline Projector into your existing core modules
    core_tracker.search_words = wasla_search_words
    core_tracker.solve_best_orientation = wasla_solve_best_orientation
    core_main.solve_best_orientation = wasla_solve_best_orientation
    core_main.AROverlayProjector = WaslaProjector

    # 2. Show multi-path counts (e.g. CAMERA 1/2) on your existing bottom status bar
    _orig_status_bar = core_main.draw_word_status_bar

    def _wasla_status_bar(frame, words, solve_result):
        vis = _orig_status_bar(frame, words, solve_result)
        proj = WaslaProjector.active_instance
        if solve_result is not None and proj is not None:
            mp = [
                f"{m.word} {(proj.active_path_indices.get(m.word, 0) % len(m.occurrences)) + 1}/{len(m.occurrences)}"
                for m in solve_result.matches
                if m.found and len(m.occurrences) > 1
            ]
            if mp:
                txt = "WASLA [n] Next Path: " + " | ".join(mp)
                cv2.putText(vis, txt, (12, vis.shape[0] - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 2, cv2.LINE_AA)
        return vis

    core_main.draw_word_status_bar = _wasla_status_bar

    # 3. Intercept key [n] to cycle alternative paths without copying the main loop
    _orig_wait_key = cv2.waitKey

    def _wasla_wait_key(delay: int = 0) -> int:
        k = _orig_wait_key(delay)
        if (k & 0xFF) == ord("n"):
            proj = WaslaProjector.active_instance
            if proj is not None:
                cycled = proj.cycle_next_path()
                print(f"[B2 Wasla] Key [n] -> cycled alternative paths for {cycled} word(s)")
            return -1
        return k

    cv2.waitKey = _wasla_wait_key
    print("[B2 Wasla] Active on top of ar_wordsearch (T1-T5) | Press [n] to switch alternative paths")
    try:
        return core_main.main()
    finally:
        cv2.waitKey = _orig_wait_key


if __name__ == "__main__":
    raise SystemExit(main())
