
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
    vals = [1.0 / dt for dt in intervals_s if dt > 1e-9]
    return float(statistics.median(vals)) if vals else 0.0


def windowed_fps(intervals_s: List[float], window_s: float = 1.0) -> List[float]:
 
    out: List[float] = []
    t = 0.0
    count = 0
    edge = window_s
    for dt in intervals_s:
        t += dt
        while t > edge + 1e-9:   
            out.append(count / window_s)
            count = 0
            edge += window_s
        count += 1
    return out


def median_windowed_fps(intervals_s: List[float], window_s: float = 1.0) -> float:
    w = windowed_fps(intervals_s, window_s)
    if w:
        return float(statistics.median(w))
    total = sum(intervals_s)          
    return len(intervals_s) / total if total > 0 else 0.0


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


@dataclass
class PerfRecorder:

    warmup: int = 10
    records: List[FrameRecord] = field(default_factory=list)
    _seen: int = 0
    _last_t: Optional[float] = None

    def add(self, capture_ms: float, process_ms: float, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else now
        interval = 0.0 if self._last_t is None else now - self._last_t
        self._last_t = now
        self._seen += 1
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
            "median_fps": round(median_windowed_fps(itv), 2),
            "median_fps_per_frame": round(median_fps(itv), 2), 
            "mean_fps": round(len(itv) / wall, 2) if wall > 0 else 0.0,
            "min_fps": round(min(fps_i), 2),
            "p5_fps": round(percentile(fps_i, 5), 2),
            "capture_ms_median": round(statistics.median(cap), 3),
            "capture_ms_p95": round(percentile(cap, 95), 3),
            "process_ms_median": round(statistics.median(pro), 3),
            "process_ms_p95": round(percentile(pro, 95), 3),
            "total_ms_median": round(statistics.median(tot), 3),
            "total_ms_p95": round(percentile(tot, 95), 3),
            "process_only_fps_median": round(1000.0 / statistics.median(pro), 1) if statistics.median(pro) > 0 else 0.0,
        }


def verdict(median: float, source_type: str) -> Dict[str, str]:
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
