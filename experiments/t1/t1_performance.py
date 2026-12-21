"""T1 real-time performance test: Median FPS >= 15 at 1280x720.

Works with a webcam, an IP-camera URL, a video file or an image folder. The loop is
headless (no imshow / waitKey) so display latency is NOT part of the measurement, and
capture time is reported separately from processing time.

Usage:
    python experiments/t1_performance.py --source 0 --frames 300                 # webcam
    python experiments/t1_performance.py --source http://192.168.x.x:8080/video  # IP camera
    python experiments/t1_performance.py --source clip.mp4 --frames 300 --loop   # video file
    python experiments/t1_performance.py --source snapshots --frames 300 --loop  # image folder

Outputs (in --out-dir, default results/):
    t1_performance.json            full record of the latest run (+ history of all runs)
    t1_performance.csv             one summary row appended per run
    t1_performance_frames_<tag>.csv  per-frame timings of this run
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time

from ar_wordsearch.perf import PerfRecorder, TARGET_MEDIAN_FPS, TARGET_RESOLUTION, verdict
from ar_wordsearch.preprocessing import preprocess_frame
from ar_wordsearch.video_source import VideoSource


def run_benchmark(source, frames: int, warmup: int, width: int, height: int,
                  max_width: int, mirror: bool, loop: bool) -> dict:
    rec = PerfRecorder(warmup=warmup)
    with VideoSource(source, width=width, height=height, mirror=mirror, loop=loop) as src:
        info = {
            "source": str(source),
            "source_type": src.source_type,
            "device_reported_size": list(src.reported_size),
            "device_delivers_target_size": bool(src.size_matches_target) if src.cap is not None else None,
            "target_size": [width, height],
            "device_reported_fps_property": (
                round(float(src.cap.get(cv2.CAP_PROP_FPS)), 2) if src.cap is not None else None
            ),
        }
        total_wanted = frames + warmup
        got = 0
        actual_shape = None
        while got < total_wanted:
            t0 = time.perf_counter()
            ok, frame = src.read()
            t1 = time.perf_counter()
            if not ok or frame is None:
                break
            preprocess_frame(frame, max_width=max_width)
            t2 = time.perf_counter()
            rec.add((t1 - t0) * 1000.0, (t2 - t1) * 1000.0, now=t2)
            actual_shape = frame.shape
            got += 1
    info["frames_read"] = got
    info["frame_shape_processed"] = list(actual_shape) if actual_shape is not None else None
    return info, rec


def main() -> int:
    ap = argparse.ArgumentParser(description="T1 FPS / timing benchmark (headless)")
    ap.add_argument("--source", default="0", help="camera index, IP URL, video file or image folder")
    ap.add_argument("--frames", type=int, default=300, help="frames to measure (after warm-up)")
    ap.add_argument("--warmup", type=int, default=10, help="frames discarded before measuring")
    ap.add_argument("--width", type=int, default=TARGET_RESOLUTION[0])
    ap.add_argument("--height", type=int, default=TARGET_RESOLUTION[1])
    ap.add_argument("--max-width", type=int, default=640)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--loop", action="store_true", help="loop video file / image folder to reach --frames")
    ap.add_argument("--tag", default=None, help="label for this run (default: source type + timestamp)")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    try:
        info, rec = run_benchmark(source, args.frames, args.warmup, args.width, args.height,
                                  args.max_width, args.mirror, args.loop)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"SOURCE UNAVAILABLE: {exc}")
        print("Nothing was measured and nothing was written. The 15 FPS live-camera "
              "requirement remains NOT VERIFIED until this runs on a real camera.")
        return 2
    stats = rec.summary()
    if stats.get("frames_measured", 0) == 0:
        print("No frames measured (source ended during warm-up or could not be read).")
        return 1

    v = verdict(stats["median_fps"], info["source_type"])
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = args.tag or f"{info['source_type']}_{ts}"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    record = {
        "run_id": tag,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "cv2_threads": cv2.getNumThreads(),
        },
        "settings": {"frames_requested": args.frames, "warmup_discarded": args.warmup,
                     "max_width_for_detection": args.max_width, "display_in_loop": False},
        "input": info,
        "stats": stats,
        "verdict": v,
        "definitions": {
            "median_fps": "median of FPS counted over consecutive 1-second windows (burst-safe; same as FPSCounter.windowed_median_fps)",
            "median_fps_per_frame": "median of per-frame 1/interval; over-estimates on cameras/streams that deliver buffered frames in bursts",
            "capture_ms": "VideoSource.read(): camera wait or file decode + resize to target",
            "process_ms": "preprocess_frame() only",
            "total_ms": "capture_ms + process_ms (no display)",
        },
    }

    # per-frame CSV
    with (out / f"t1_performance_frames_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "capture_ms", "process_ms", "total_ms", "interval_s", "fps"])
        for i, r in enumerate(rec.records, 1):
            w.writerow([i, round(r.capture_ms, 3), round(r.process_ms, 3),
                        round(r.capture_ms + r.process_ms, 3), round(r.interval_s, 5),
                        round(1.0 / r.interval_s, 2)])

    # summary CSV (append)
    csv_path = out / "t1_performance.csv"
    row = {"run_id": tag, "timestamp": record["timestamp"], "source_type": info["source_type"],
           "source": info["source"], "resolution": f"{args.width}x{args.height}",
           **stats, "result": v["result_on_this_source"],
           "live_camera_verified": v["live_camera_verified"]}
    new = not csv_path.exists()
    if not new:
        with csv_path.open(encoding="utf-8") as f:
            old_header = next(csv.reader(f), [])
        if old_header != list(row.keys()):
            csv_path.rename(out / f"t1_performance_old_{ts}.csv")
            new = True
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)

    # JSON (latest + history)
    json_path = out / "t1_performance.json"
    history = []
    if json_path.exists():
        try:
            history = json.loads(json_path.read_text(encoding="utf-8")).get("history", [])
        except Exception:
            history = []
    history.append({k: record[k] for k in ("run_id", "timestamp", "input", "stats", "verdict")})
    json_path.write_text(json.dumps({"latest": record, "history": history}, indent=2, ensure_ascii=False),
                         encoding="utf-8")

    print(f"Source: {info['source_type']} ({info['source']}) | device size {info['device_reported_size']} -> {args.width}x{args.height}")
    print(f"Frames measured: {stats['frames_measured']} (warm-up {args.warmup} discarded)")
    print(f"Median FPS (1-second windows): {stats['median_fps']} | per-frame median (burst-biased): {stats['median_fps_per_frame']} | mean {stats['mean_fps']} | p5 {stats['p5_fps']} | min {stats['min_fps']}")
    print(f"Capture   median {stats['capture_ms_median']} ms (p95 {stats['capture_ms_p95']})")
    print(f"Process   median {stats['process_ms_median']} ms (p95 {stats['process_ms_p95']})  -> preprocessing alone could run at {stats['process_only_fps_median']} FPS")
    print(f"Total     median {stats['total_ms_median']} ms (p95 {stats['total_ms_p95']})")
    print(f"15 FPS requirement on this source: {v['result_on_this_source']} | live camera verified: {v['live_camera_verified']}")
    print(v["scope"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
