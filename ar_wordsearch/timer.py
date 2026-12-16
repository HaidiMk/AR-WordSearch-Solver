"""Stage timing and FPS tracking utilities (T1)."""

from __future__ import annotations

import statistics
import time
from collections import deque
from typing import Dict, List


class StageTimer:
    """Measures execution time (in milliseconds) of each pipeline stage per frame."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._starts: Dict[str, float] = {}
        self._current_ms: Dict[str, float] = {}
        self._history_ms: Dict[str, deque[float]] = {}

    def start(self, stage: str) -> None:
        self._starts[stage] = time.perf_counter()

    def stop(self, stage: str) -> float:
        if stage not in self._starts:
            return 0.0
        elapsed_ms = (time.perf_counter() - self._starts.pop(stage)) * 1000.0
        self._current_ms[stage] = elapsed_ms
        if stage not in self._history_ms:
            self._history_ms[stage] = deque(maxlen=self.window_size)
        self._history_ms[stage].append(elapsed_ms)
        return elapsed_ms

    def get_last(self, stage: str) -> float:
        return self._current_ms.get(stage, 0.0)

    def get_average(self, stage: str) -> float:
        hist = self._history_ms.get(stage)
        if not hist:
            return 0.0
        return sum(hist) / len(hist)

    def summary(self) -> Dict[str, float]:
        """Return rolling average ms for every recorded stage."""
        return {stage: self.get_average(stage) for stage in self._history_ms}

    def reset(self) -> None:
        self._starts.clear()
        self._current_ms.clear()
        self._history_ms.clear()


class FPSCounter:
    """Tracks instantaneous, rolling, and overall median FPS (target >= 15 FPS median)."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._last_time: float | None = None
        self._recent_fps: deque[float] = deque(maxlen=window_size)
        self._all_fps: List[float] = []
        self._intervals: List[float] = []

    def tick(self) -> float:
        """Call once per processed frame. Returns instantaneous FPS."""
        now = time.perf_counter()
        if self._last_time is None:
            self._last_time = now
            return 0.0
        dt = now - self._last_time
        self._last_time = now
        if dt <= 1e-9:
            return 0.0
        fps = 1.0 / dt
        self._intervals.append(dt)
        self._recent_fps.append(fps)
        self._all_fps.append(fps)
        return fps

    @property
    def current_fps(self) -> float:
        if not self._recent_fps:
            return 0.0
        return sum(self._recent_fps) / len(self._recent_fps)

    @property
    def median_fps(self) -> float:
        if not self._all_fps:
            return 0.0
        return float(statistics.median(self._all_fps))

    @property
    def windowed_median_fps(self) -> float:
        """Median of FPS counted per 1-second window (not biased by bursty cameras)."""
        from .perf import median_windowed_fps
        return median_windowed_fps(self._intervals)

    def reset(self) -> None:
        self._last_time = None
        self._intervals.clear()
        self._recent_fps.clear()
        self._all_fps.clear()
