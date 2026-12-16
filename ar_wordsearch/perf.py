"""Reproducible real-time performance measurement for T1.

Definitions (kept explicit so the report cannot be misread):

* ``capture_ms``    time spent inside ``VideoSource.read()`` (camera wait / file decode /
                    resize to 1280x720). For a live camera this is dominated by waiting for
                    the next frame, so it is NOT processing cost.
* ``process_ms``    time spent in ``preprocess_frame()`` only (our algorithmic cost).
* ``total_ms``      capture_ms + process_ms (full pipeline iteration, no display / no waitKey).
* ``interval_s``    wall-clock time between two consecutive pipeline iterations.
* ``fps_i``         instantaneous FPS = 1 / interval_s for each frame (burst-biased on
                    cameras/streams, kept only as ``median_fps_per_frame``).

The project requirement ("median FPS >= 15") is evaluated on the *median of FPS counted
over 1-second windows* (``median_fps`` here and ``FPSCounter.windowed_median_fps``). The pass/fail is only a *live-camera* result when the source is a camera/stream.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

TARGET_MEDIAN_FPS = 15.0
TARGET_RESOLUTION = (1280, 720)


@dataclass
class FrameRecord:
    capture_ms: float
    process_ms: float
    interval_s: float


def median_fps(intervals_s: List[float]) -> float:
    """Median of per-frame instantaneous FPS (1/interval). Zero/negative intervals are ignored."""
    vals = [1.0 / dt for dt in intervals_s if dt > 1e-9]
    return float(statistics.median(vals)) if vals else 0.0


def windowed_fps(intervals_s: List[float], window_s: float = 1.0) -> List[float]:
    """FPS per consecutive time window (frames finished in the window / window length).

    Cameras and network streams deliver frames in bursts (buffered frames are returned
    instantly, then read() waits), which makes per-frame 1/interval wildly optimistic.
    Counting frames per second of wall-clock removes that bias. The last partial window
    is dropped."""
    out: List[float] = []
    t = 0.0
    count = 0
    edge = window_s
    for dt in intervals_s:
        t += dt
        while t > edge + 1e-9:    # a window just closed (frames ending exactly on the edge belong to it)
            out.append(count / window_s)
            count = 0
            edge += window_s
        count += 1
    return out


def median_windowed_fps(intervals_s: List[float], window_s: float = 1.0) -> float:
    w = windowed_fps(intervals_s, window_s)
    if w:
        return float(statistics.median(w))
    total = sum(intervals_s)           # run shorter than one window: fall back to overall throughput
    return len(intervals_s) / total if total > 0 else 0.0


def percentile(values: List[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100]) without needing NumPy in the hot path."""
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


@dataclass
class PerfRecorder:
    """Collects per-frame timings; the first ``warmup`` frames are discarded."""

    warmup: int = 10
    records: List[FrameRecord] = field(default_factory=list)
    _seen: int = 0
    _last_t: Optional[float] = None

    def add(self, capture_ms: float, process_ms: float, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else now
        interval = 0.0 if self._last_t is None else now - self._last_t
        self._last_t = now
        self._seen += 1
        # frame 1 has no interval; frames <= warmup are discarded (JIT/allocator/camera auto-exposure)
        if self._seen <= self.warmup or interval <= 0.0:
            return
        self.records.append(FrameRecord(capture_ms, process_ms, interval))

    def summary(self) -> Dict[str, float]:
        if not self.records:
            return {"frames_measured": 0}
        cap = [r.capture_ms for r in self.records]
        pro = [r.process_ms for r in self.records]
        tot = [r.capture_ms + r.process_ms for r in self.records]
        itv = [r.interval_s for r in self.records]
        fps_i = [1.0 / dt for dt in itv if dt > 1e-9]
        wall = sum(itv)
        return {
            "frames_measured": len(self.records),
            # official figure: median of FPS measured over 1-second windows (burst-safe)
            "median_fps": round(median_windowed_fps(itv), 2),
            "median_fps_per_frame": round(median_fps(itv), 2),  # old definition, burst-biased
            "mean_fps": round(len(itv) / wall, 2) if wall > 0 else 0.0,
            "min_fps": round(min(fps_i), 2),
            "p5_fps": round(percentile(fps_i, 5), 2),
            "capture_ms_median": round(statistics.median(cap), 3),
            "capture_ms_p95": round(percentile(cap, 95), 3),
            "process_ms_median": round(statistics.median(pro), 3),
            "process_ms_p95": round(percentile(pro, 95), 3),
            "total_ms_median": round(statistics.median(tot), 3),
            "total_ms_p95": round(percentile(tot, 95), 3),
            # FPS the preprocessing alone could sustain (excludes capture wait / decode)
            "process_only_fps_median": round(1000.0 / statistics.median(pro), 1) if statistics.median(pro) > 0 else 0.0,
        }


def verdict(median: float, source_type: str) -> Dict[str, str]:
    """PASS/FAIL for the 15 FPS rule, plus an honest statement about what was verified."""
    live = source_type in ("camera", "stream")
    result = "PASS" if median >= TARGET_MEDIAN_FPS else "FAIL"
    if live:
        scope = "LIVE source measured: this result applies to the tested camera and machine."
    else:
        scope = (
            "NOT a live camera: source is '%s'. Processing speed is measured, but the "
            "live-camera requirement remains UNVERIFIED until run with --source <camera>." % source_type
        )
    return {
        "target_median_fps": str(TARGET_MEDIAN_FPS),
        "result_on_this_source": result,
        "live_camera_verified": "YES" if live else "NO",
        "scope": scope,
    }
