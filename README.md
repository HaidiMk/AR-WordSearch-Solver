# Real-Time AR Word Search Solver

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Classical%20CV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vectorized-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/Unit%20Tests-50%2F50%20Passing-2EA44F)
![FPS](https://img.shields.io/badge/Live%20Speed-30%20FPS%20Median-brightgreen)

A real-time **Augmented Reality (AR) Word Search Solver** built strictly with **Classical Computer Vision** (`Python`, `OpenCV`, and `NumPy` only — **zero** Machine Learning, Deep Learning, or external OCR engines).

Point a webcam or mobile IP camera at any printed English Word Search puzzle (`8×8` to `16×16`) along with a target word list. The system detects and rectifies the grid, reads all letters, solves the puzzle in all 8 directions, tracks the sheet smoothly in real time, and projects semi-transparent colored highlights directly onto the live video—automatically stopping the lines at occluding hands or pens.

---

## Key Features

- **100% Classical Computer Vision:** No neural networks, no SVM/KNN classifiers, no Tesseract/EasyOCR.
- **Dual-Resolution Real-Time Pipeline (`T1`):** Captures `1280×720` frames (webcam, mobile IP stream, video file, or image folder), runs fast detection/tracking on a `640×360` downscaled view, and reads letters at full resolution.
- **Unknown Grid Size & Perspective Rectification (`T2`):** Detects convex quadrilateral grid frames (rejecting outer paper borders and non-grid scenes), orders corners consistently via `atan2` with sub-pixel refinement, infers unknown `rows × cols` using ink `Projection Profiles`, and constructs an 8-neighbor `GridMap`.
- **Multi-Font Letter Reader & Tolerant Search (`T3`):** Extracts glyphs via `Connected Components`, matches against **7 synthetic font templates** using Normalized Cross-Correlation (`NCC`) enhanced with topological **hole count** and **aspect ratio**, resolves 4-way orientation by word-search yield, and supports exact + low-confidence **tolerant search** (with zero false positives).
- **5-State Tracker & Robustness (`T4`):** Transitions explicitly across `SEARCH → LOCK → READ → TRACK ↔ LOST → SEARCH`. Uses **Pyramidal Lucas-Kanade Optical Flow + Forward-Backward filtering + RANSAC Homography**, an illumination-invariant **Motion Blur Gate**, 3-frame **Temporal Letter Voting**, **Adaptive EMA Anti-Jitter**, and instant **ORB + RANSAC** re-acquisition.
- **Cached AR Projection & Occlusion Masking (`T5`):** Renders rounded semi-transparent highlights once onto a cached `BGRA` canvas, projects them via `Inverse Homography` (`ROI`-restricted `cv2.blendLinear`), supports `--mirror`, and masks out occluding hands/pens using illumination-robust `Lab` chroma + paper-normalized `YCrCb` skin + local `NCC` cues.

---

## System Architecture

```text
VideoSource (1280x720)
   │
   ├──► Preprocessing (640x360 small_gray + Gaussian 5x5 + Adaptive Threshold)
   │
   ▼
WordSearchTracker (5-State Machine)
   ├── [SEARCH] ──► T2 Grid Detector (Quad + atan2 + Projection Profile)
   ├── [LOCK]   ──► Stability Check + Illumination-Invariant Blur Gate
   ├── [READ]   ──► T3 LetterReader (7 Fonts NCC + Holes/AR) + 3-Frame Voting + 8-Dir Search
   ├── [TRACK]  ──► Pyramidal LK Optical Flow + FB Filter + RANSAC Homography + Adaptive EMA
   └── [LOST]   ──► Fast ORB + RANSAC Re-Acquisition (no re-reading) ──► fallback SEARCH
   │
   ▼
AROverlayProjector (T5)
   ├── Cached BGRA Canvas (rebuilt only when results change)
   ├── Classical CV Occlusion Mask (stops lines at hand/pen, ignores shadows)
   └── Inverse Homography Projection + Live Status Bar & HUD
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/HaidiMk/AR-WordSearch-Solver.git
   cd AR-WordSearch-Solver
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Requires `opencv-python`, `numpy`, and `matplotlib` for experiment plots.)*

---

## Quick Start

### Run on Laptop Webcam
```bash
python -m ar_wordsearch --source 0 --words words.txt
```

### Run on Mobile IP Camera (e.g., IP Webcam)
```bash
python -m ar_wordsearch --source http://<PHONE_IP>:8080/video --words words.txt
```

### Run with Debug Overlay or Mirrored Webcam
```bash
python -m ar_wordsearch --source 0 --words words.txt --debug --mirror
```

### Run on a Video File or Image Folder
```bash
python -m ar_wordsearch --source snapshots --words words.txt --loop
```

---

## CLI Options & Interactive Controls

### Command-Line Arguments

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--source` | `0` | Camera index (`0`, `1`), HTTP/RTSP stream URL, video file, or image/folder path |
| `--words` | `None` | Path to UTF-8 text file with target words (one per line) |
| `--width` / `--height` | `1280` / `720` | Target capture resolution |
| `--max-width` | `640` | Downscaled width for fast detection & optical flow tracking |
| `--mirror` | `False` | Horizontally flip frames (for mirrored webcams) |
| `--debug` | `False` | Side-by-side locked grid, letter confidences, tracked LK points & red occlusion mask |
| `--no-tracking` | `False` | Disable T4 tracker (run T2+T3 per frame for baseline comparison) |
| `--no-occlusion` | `False` | Disable T5 hand/pen occlusion masking |
| `--no-tolerant` | `False` | Exact word search only (disable low-confidence candidate fallback) |
| `--vote-frames` | `3` | Number of sharp frames for temporal letter voting in `READ` |
| `--loop` | `False` | Continuously loop video file or image folder |

### Live Keyboard Shortcuts

| Key | Action |
| :---: | :--- |
| `q` or `Esc` | Quit application and print runtime statistics |
| `Space` or `p` | Pause / Resume live feed |
| `s` | Save current frame snapshot to `snapshots/` |
| `d` | Toggle Debug Mode ON / OFF |
| `r` | Reset tracker back to `SEARCH` (e.g., when switching puzzle sheets) |
| `t` | Toggle T4 Tracking ON / OFF (live FPS & robustness comparison vs. T3) |
| `o` | Toggle T5 Occlusion Mask ON / OFF (live comparison on hand/pen) |

---

## Experimental Results Summary (T1 – T5)

| Metric | Target Requirement | Achieved Result |
| :--- | :---: | :---: |
| **Live Median Speed (1280×720)** | $\ge 15\text{ FPS}$ | **`30.0 FPS`** (`track_step: 3.1–4.5 ms`, `ar_project: 7.5 ms`) |
| **Full-Detection Ratio (T4)** | $\le 20\%$ of frames | **`2.0%`** (100-frame motion benchmark) / **`0.5%`** (steady live) |
| **Adaptive Anti-Jitter (RMS)** | Reduce corner jitter | **`0.362 px`** (`-80.5%` reduction vs. raw `1.853 px`) |
| **Overlay Canvas Rebuilds (T5)** | Only on result change | **`1` rebuild** across 100 tracked frames |
| **Corner Reprojection Error (T5)** | Measure accuracy | **`1.38 px`** mean (`p95 = 2.88 px`) during continuous motion |
| **Hand Occlusion Masking (T5)** | Stop lines at hand | **`100.0%` Recall**, **`89.3%` IoU** (`0.0%` false-occ on shadows/low-light) |
| **Partial Occlusion Tracking (T4)** | Survive $\ge 25\%$ occlusion | **`15/15` frames** in `TRACK` at `25%` & `35%` (`0` extra full detects) |
| **Full Occlusion Re-Acquisition** | Recover without re-reading | **`1 frame` (`20.9 ms`)** via `ORB + RANSAC` (`0` re-reads) |
| **Min Readable Cell Size** | Measure distance limit | **`18.5 px`** (`8/8` words found, `99%` letter accuracy) |
| **Max 3D Tilt Angle** | Measure perspective limit | **`65°`** (`8/8` words found, `1.34 px` corner error) |
| **False Positive Word Rate** | `0%` on absent words | **`0%`** (`ROBOT` consistently rejected across all puzzles) |

---

## Running Tests & Benchmarks

### Run All 50 Unit Tests (`T1` – `T5`)
```bash
python -m unittest discover -s tests -v
```

### Reproduce Experiment Reports & Charts
```bash
python experiments/t1_experiments.py
python experiments/t2_experiments.py
python experiments/t3_experiments.py
python experiments/t4_experiments.py --words words.txt --out-dir results/t4
python experiments/t5_experiments.py --words words.txt --out-dir results/t5
```
*(Generated JSON/CSV tables and PNG charts are saved inside `results/`.)*

---

## Project Structure

```text
ar_wordsearch_project/
├── ar_wordsearch/
│   ├── __init__.py
│   ├── __main__.py          # CLI entry point, live loop, HUD & keyboard controls
│   ├── video_source.py      # T1: Unified camera / IP stream / video / folder reader
│   ├── preprocessing.py     # T1: Dual-resolution, blur/noise filters, adaptive threshold
│   ├── timer.py             # T1: Windowed median FPS counter & per-stage profiler
│   ├── readability.py       # T1: Readability & blur metrics
│   ├── grid_detector.py     # T2: Quad detection, atan2 ordering, Projection Profile
│   ├── grid_map.py          # T2: Cell centers (H_inv) & 8-neighbor map
│   ├── letter_reader.py     # T3: Connected Components + 7-font NCC + Holes/AR + Top-3
│   ├── word_search.py       # T3: 4-orientation solver, 8-dir exact & tolerant search
│   ├── tracker.py           # T4: 5-state machine, LK Optical Flow, Blur Gate, Voting, ORB
│   └── ar_overlay.py        # T5: Cached BGRA canvas, H_inv projection, Occlusion Mask
├── experiments/             # Quantitative evaluation & plotting scripts (t1–t5)
├── tests/                   # 50 unit tests covering T1–T5
├── snapshots/               # 14 real camera evaluation snapshots
├── Examples/                # Reference puzzles & solutions
├── words.txt                # Target word list (9 words, including 1 absent word)
├── requirements.txt         # Python dependencies
├── AI_LOG.md                # AI assistance documentation
└── README.md                # Project documentation
```

---

## License & Academic Integrity

Developed for the **Computer Vision Course Project** (Faculty of Information Technology Engineering, Damascus University) under strict **Classical Computer Vision** constraints. See `AI_LOG.md` for full documentation of AI-assisted development steps.