# Real-Time AR Word Search Solver

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Classical%20CV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vectorized-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/Unit%20Tests-53%2F53%20Passing-2EA44F)
![Live Speed](https://img.shields.io/badge/Live%20Speed-29.5--30.0%20FPS-brightgreen)
![Bonus B2](https://img.shields.io/badge/Bonus%20B2-Wasla%20Free--Path-8A2BE2)
![Notebook](https://img.shields.io/badge/Documentation-Jupyter%20Notebook-F37626?logo=jupyter&logoColor=white)

A real-time **Augmented Reality (AR) Word Search Solver** built strictly with **Classical Computer Vision** (`Python`, `OpenCV`, and `NumPy` only — **zero** Machine Learning, Deep Learning, or external OCR engines).

Point a webcam or mobile IP camera at any printed English Word Search puzzle (`8×8` to `16×16`) along with a target word list. The system detects and rectifies the grid, reads all letters across multiple fonts, solves the puzzle in all 8 directions (or along **free-path bent routes** in **Bonus `B2` Wasla mode**), tracks the sheet smoothly in real time, and projects semi-transparent colored highlights directly onto the live video—automatically stopping the lines at occluding hands or pens.

---

## Table of Contents

- [Key Features (`T1` – `T5` + Bonus `B2`)](#key-features-t1--t5--bonus-b2)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Usage & CLI Commands](#usage--cli-commands)
- [CLI Options & Live Keyboard Controls](#cli-options--live-keyboard-controls)
- [Interactive Documentation Notebook](#interactive-documentation-notebook)
- [Experimental Results Summary (`T1` – `T5` + `B2`)](#experimental-results-summary-t1--t5--b2)
- [Running Tests & Benchmarks](#running-tests--benchmarks)
- [Project Structure](#project-structure)
- [License & Academic Integrity](#license--academic-integrity)

---

## Key Features (`T1` – `T5` + Bonus `B2`)

- **100% Classical Computer Vision:** No neural networks, no SVM/KNN classifiers, no Tesseract/EasyOCR.
- **Dual-Resolution Real-Time Pipeline (`T1`):** Threaded `1280×720` video capture (webcam, mobile IP stream, video file, or image folder), `640×360` downscaled detection/tracking, `GaussianBlur (5×5)` noise suppression (preserving `98.92%` of inner letter holes), `Adaptive Gaussian Thresholding (21×21, C=10)` for shadow immunity, and `Laplacian Variance` sharpness scoring.
- **Unknown Grid Size & Perspective Rectification (`T2`):** Detects convex quadrilateral grid frames (rejecting outer paper borders and empty desks with `0%` false positives), orders corners deterministically via `atan2` with sub-pixel refinement, warps to a `640×640` rectified canvas, infers unknown `rows × cols` dynamically via ink `Projection Profiles`, and constructs an 8-neighbor `GridMap`.
- **Multi-Font Letter Reader & Tolerant Search (`T3`):** Extracts glyphs via cell-level `Otsu` + `Connected Components`, matches against **7 synthetic system font templates** generated in-memory via `PIL` using Normalized Cross-Correlation (`TM_CCOEFF_NORMED`) enhanced with topological **hole count** and **aspect ratio**, resolves 4-way sheet orientation (`0°, 90°, 180°, 270°`), and solves in all **8 directions** with exact + low-confidence **1-mismatch tolerant search** (`0%` false positives).
- **5-State Real-Time Tracker & Robustness (`T4`):** Transitions explicitly across `SEARCH → LOCK → READ → TRACK ↔ LOST → SEARCH`. Uses **Pyramidal Lucas-Kanade Optical Flow** (`140` interior points) + Forward-Backward filtering + **RANSAC Homography**, an illumination-invariant **Motion Blur Gate** (`Laplacian >= 72`), 3-frame **Temporal Letter Voting**, **Adaptive EMA Anti-Jitter**, and single-frame **ORB + RANSAC** re-acquisition.
- **Cached AR Projection & Occlusion Masking (`T5`):** Renders rounded semi-transparent highlights once onto a cached `BGRA` rectified canvas (`1` rebuild per lock), projects them onto live frames via `Inverse Homography (H⁻¹)` (`ROI`-restricted `cv2.blendLinear`), supports `--mirror`, and masks out occluding hands/pens using `Lab` chroma + `YCrCb` skin + local NCC cues while remaining immune to shadows (`0.0%` false occlusion).
- **Bonus `B2` — Free-Path Words (*Wasla* Style) (`b2/`):** Self-contained plug-in that directly imports and extends `ar_wordsearch` (zero duplicated T1–T5 code, zero edits to core files). Replaces straight-line search with **`Trie` + 8-Neighbor `Backtracking`** (no cell reuse, 1-mismatch tolerant fallback, returns all alternative paths), subclasses `AROverlayProjector` to render **numbered `Polyline` paths (`1..N`) with directional arrows**, and adds live key **`n`** to cycle between alternative paths on multi-path words.

---

## System Architecture

```text
VideoSource (1280x720 — Webcam / IP Webcam / Video / Image Folder)
   │
   ├──► T1 Preprocessing (640x360 small_gray + Gaussian 5x5 + Adaptive Threshold + Laplacian)
   │
   ▼
WordSearchTracker (T4: 5-State Finite State Machine)
   ├── [SEARCH] ──► T2 Grid Detector (Morphology + Quad + atan2 + Homography + Ink Profiles)
   ├── [LOCK]   ──► Stability Check + Illumination-Invariant Blur Gate (Laplacian >= 72)
   ├── [READ]   ──► T3 LetterReader (7 Fonts NCC + Holes/AR) + 3-Frame Voting
   │                  ├── Core Mode: 8-Direction Straight-Line Solver (Exact + Tolerant)
   │                  └── B2 Mode (`b2/`): Trie + 8-Neighbor Backtracking (All Free Paths)
   ├── [TRACK]  ──► Pyramidal LK Optical Flow (140 pts) + RANSAC Homography + Adaptive EMA
   └── [LOST]   ──► Instant ORB + RANSAC Re-Acquisition (no re-reading) ──► fallback SEARCH
   │
   ▼
AROverlayProjector (T5)  /  WaslaProjector (B2 Subclass)
   ├── Cached BGRA Highlight Canvas (Straight Capsules OR Numbered Polylines + Arrows)
   ├── Classical CV Occlusion Mask (stops lines at hand/pen, ignores shadows)
   └── Inverse Homography Projection (H^-1) + Live Status Bar, [n] Path Cycling & Debug HUD
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/HaidiMk/AR-WordSearch-Solver.git
   cd AR-WordSearch-Solver
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Core runtime requires `opencv-python`, `numpy`, and `Pillow` for in-memory font template rendering; `matplotlib` and `pandas` are used for experiment plots and the documentation notebook.)*

---

## Usage & CLI Commands

### 1. Core Application (`T1` – `T5`: Straight-Line 8-Direction Solver)

- **Default laptop webcam (`source 0`):**
  ```bash
  python -m ar_wordsearch --source 0 --words words.txt
  ```

- **Mobile IP Camera (e.g., Android *IP Webcam* app over Wi-Fi):**
  ```bash
  python -m ar_wordsearch --source http://<PHONE_IP>:8080/video --words words.txt
  ```

- **Mirrored webcam (horizontal flip for front-facing cameras):**
  ```bash
  python -m ar_wordsearch --source 0 --words words.txt --mirror
  ```

### 2. Bonus `B2` Mode (Free-Path *Wasla* Solver — `b2/`)

Runs the exact same `ar_wordsearch` T1–T5 pipeline with `Trie + Backtracking`, numbered `Polyline` rendering, and live `[n]` path cycling:

- **Laptop webcam or Mobile IP Camera:**
  ```bash
  python -m b2 --source 0 --words words.txt --debug
  python -m b2 --source http://<PHONE_IP>:8080/video --words words.txt --debug
  ```
  *(Press **`n`** live—even while paused—to cycle alternative bent/straight paths for multi-path words such as `CAMERA`, `FILTER`, and `VISION`.)*

### 3. Debug & Occlusion Visualization Modes

- **Full Debug HUD (side-by-side rectified grid, letter confidences, LK tracking points & red occlusion mask):**
  ```bash
  python -m ar_wordsearch --source http://<PHONE_IP>:8080/video --words words.txt --debug
  ```

- **Testing an alternate puzzle sheet (`11×11` Nature puzzle, rotated `90°`):**
  ```bash
  python -m ar_wordsearch --source http://<PHONE_IP>:8080/video --words words_nature.txt --debug
  ```

- **Disable T5 occlusion masking at launch (or press `o` live to compare ON vs. OFF):**
  ```bash
  python -m ar_wordsearch --source http://<PHONE_IP>:8080/video --words words.txt --debug --no-occlusion
  ```

### 4. Ablation & Baseline Comparison Modes

- **Baseline mode without T4 tracking (runs full T2+T3 detection every frame — or press `t` live):**
  ```bash
  python -m ar_wordsearch --source 0 --words words.txt --no-tracking
  ```

- **Strict exact-match word search only (disable 1-mismatch tolerant fallback):**
  ```bash
  python -m ar_wordsearch --source 0 --words words.txt --no-tolerant
  ```

- **Single-frame read without temporal voting (default is `--vote-frames 3`):**
  ```bash
  python -m ar_wordsearch --source 0 --words words.txt --vote-frames 1
  ```

### 5. Offline Evaluation (Image Folder, Single Image, or Video File)

- **Loop through the `14` real camera evaluation snapshots:**
  ```bash
  python -m ar_wordsearch --source snapshots --words words.txt --loop --debug
  ```

- **Run on a single image or recorded video file:**
  ```bash
  python -m ar_wordsearch --source snapshots/01_ref_straight.png --words words.txt --debug
  python -m ar_wordsearch --source path/to/video.mp4 --words words.txt --loop
  ```

### 6. T1 Preprocessing Live Demo

- **Inspect live FPS, dual-resolution preprocessing, and Adaptive Thresholding output:**
  ```bash
  python experiments/t1_live_demo.py --source 0
  python experiments/t1_live_demo.py --source http://<PHONE_IP>:8080/video
  ```

---

## CLI Options & Live Keyboard Controls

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

### Interactive Keyboard Shortcuts (Live Window)

| Key | Action |
| :---: | :--- |
| `n` | *(Bonus `B2` Mode)* Cycle to the next alternative free-path for multi-path words (`1/2 → 2/2`) |
| `q` or `Esc` | Quit application and print runtime latency & FPS summary |
| `Space` or `p` | Pause / Resume live feed |
| `s` | Save current frame snapshot to `snapshots/` |
| `d` | Toggle Debug Mode ON / OFF |
| `r` | Reset tracker back to `SEARCH` (e.g., when switching puzzle sheets) |
| `t` | Toggle T4 Tracking ON / OFF (live speedup & stability comparison vs. T3) |
| `o` | Toggle T5 Occlusion Mask ON / OFF (live comparison on hand/pen) |

---

## Interactive Documentation Notebook

A complete, self-contained **Jupyter Notebook** documenting the architecture, algorithms, step-by-step methodology, quantitative tables, charts, live verification captures, and executable evaluation cells across all 5 stages (`T1` – `T5`) is included in the repository:

- **Notebook:** [`AR_WordSearch_Project_Notebook_v2.ipynb`](AR_WordSearch_Project_Notebook_v2.ipynb)

Open it directly on GitHub, in **VS Code**, or via **JupyterLab**:
```bash
jupyter lab AR_WordSearch_Project_Notebook_v2.ipynb
```

---

## Experimental Results Summary (`T1` – `T5` + `B2`)

| Stage | Metric | Target Requirement | Verified Achieved Result |
| :---: | :--- | :---: | :--- |
| **`T1`** | **Live Median Speed (`1280×720`)** | `≥ 15 FPS` | **`29.5 – 30.0 FPS`** (`preprocess: 3.76 ms` / `265.8 FPS`) |
| **`T1`** | **Shadow Thresholding (`Adaptive` vs `Otsu`)** | Resist uneven lighting | **`IoU = 0.8638`** vs `Otsu 0.1105` (**`7.8×`** higher); **`98.92%`** hole preservation (`Gaussian 5×5`) |
| **`T2`** | **Grid Detection & Dimension Estimation** | Unknown `R × C`, `0%` empty FP | **`15 / 15` (`100%`)** grids (`10×10`, `12×12`), empty desk rejected in **`4.03 ms`** |
| **`T3`** | **Character Recognition & False Positives** | High accuracy + `0` FP | **`99.83%`** `Top-1` / **`100%`** `Top-3` (11 clean grids), **`0 / 14`** FP on absent word `ROBOT` |
| **`T4`** | **Tracking Speedup & Full-Detect Share** | Full detect `≤ 20%` | **`2.0%`** (`2/100` frames), **`13.95×`** speedup (`7.16 ms` / `139.6 FPS` vs `99.96 ms`) |
| **`T4`** | **Adaptive EMA Anti-Jitter (RMS)** | Suppress hand shake | **`-80.4%`** reduction (`1.855 px →` **`0.363 px`**, max jump `0.841 px`) |
| **`T4`** | **Partial & Full Occlusion Survival** | Survive `≥ 25%` & recover | **`15/15`** frames at `25%` & `35%` occlusion; **`1 frame` (`35.76 ms`)** `ORB` recovery (`0` re-reads) |
| **`T4`** | **Minimum Readable Cell Size** | Distance limit | **`18.5 × 18.5 px`** (`0.33×` scale, `99.0%` acc, `8/8` words found) |
| **`T5`** | **Reprojection Error & E2E Latency** | Sub-pixel alignment + caching | Mean **`1.065 px`** (median **`0.971 px`**, `p95 = 2.12 px`), **`14.85 ms`** E2E (`67.35 FPS`), **`1`** canvas rebuild |
| **`T5`** | **Occlusion Masking & Shadow Immunity** | Stop lines at hand/pen | Hand **`100.0%` Recall / `89.32%` IoU**, Pen **`94.14%` Recall**, **`0.0%`** false-occ on shadows/dim light |
| **`T5`** | **Maximum Reliable 3D Tilt Angle** | Perspective limit | **`65°`** (`100%` letter accuracy, `8/8` words found, `1.34 px` corner error) |
| **`B2`** | **Free-Path (*Wasla*) Search (`16×16`, 10 words)** | `≤ 1 frame (66.7 ms)` | **`1.71 ms`** median (`2.50 ms` p95), `1,065.2` branches pruned by `Trie`, **`28.7 FPS`** live with `[n]` cycling |

---

## Running Tests & Benchmarks

### 1. Run All 53 Unit Tests (`T1` – `T5` + `B2`)
```bash
# Core T1–T5 unit tests (50 tests)
python -m unittest discover -s tests -v

# Bonus B2 unit tests & 16×16 single-frame latency verification (3 tests)
python -m unittest discover -s b2 -p "test_*.py" -v
```

### 2. Run All Stage Benchmarks & Regenerate Charts (`results/t1` – `results/t5`)
```bash
# T1: Filters, Adaptive vs Otsu thresholding, Motion Blur & Live FPS
python experiments/t1_experiments.py

# T2: Grid detection, corner ordering & Projection Profiles across 16 images
python experiments/t2_experiments.py

# T3: Multi-font NCC recognition (1,441 cells), confusion matrix & 8-dir solver
python experiments/t3_experiments.py

# T4: Speedup, Adaptive EMA anti-jitter, Blur Gate, Occlusion & Min Cell Size
python experiments/t4_experiments.py --words words.txt --out-dir results/t4

# T5: Reprojection error, Canvas Caching, Occlusion Masking & 3D Tilt Sweep
python experiments/t5_experiments.py --words words.txt --out-dir results/t5
```
*(All generated JSON/CSV tables and PNG evaluation charts are saved inside `results/`.)*

---

## Project Structure

```text
ar_wordsearch_project/
├── ar_wordsearch/
│   ├── __init__.py
│   ├── __main__.py                         # CLI entry point, live loop, HUD & keyboard controls
│   ├── video_source.py                     # T1: Unified camera / IP stream / video / folder reader
│   ├── preprocessing.py                    # T1: Dual-resolution, blur/noise filters, adaptive threshold
│   ├── timer.py                            # T1: Windowed median FPS counter & per-stage profiler
│   ├── readability.py                      # T1: Readability & blur metrics
│   ├── grid_detector.py                    # T2: Quad detection, atan2 ordering, Projection Profile
│   ├── grid_map.py                         # T2: Cell centers (H_inv) & 8-neighbor map
│   ├── letter_reader.py                    # T3: Connected Components + 7-font NCC + Holes/AR + Top-3
│   ├── word_search.py                      # T3: 4-orientation solver, 8-dir exact & tolerant search
│   ├── tracker.py                          # T4: 5-state machine, LK Optical Flow, Blur Gate, Voting, ORB
│   └── ar_overlay.py                       # T5: Cached BGRA canvas, H_inv projection, Occlusion Mask
├── b2/                                     # Bonus B2: Free-Path Words (Wasla Style — zero duplication)
│   ├── __init__.py
│   ├── __main__.py                         # Plugs B2 search, Polyline AR & [n] key into ar_wordsearch
│   ├── wasla.py                            # Trie + 8-neighbor Backtracking + WaslaProjector subclass
│   └── test_b2.py                          # B2 unit tests & 16×16 single-frame speed test
├── experiments/                            # Quantitative evaluation & live demo scripts (t1–t5)
├── tests/                                  # 50 core unit tests covering T1–T5
├── results/                                # Saved CSV/JSON benchmark logs & PNG evaluation charts
├── snapshots/                              # Real camera evaluation snapshots (14 scenes)
├── Examples/                               # Reference puzzles & ground-truth solutions
├── AR_WordSearch_Project_Notebook_v2.ipynb # Complete interactive documentation notebook (T1–T5)
├── words.txt                               # Primary puzzle word list (9 words, incl. absent ROBOT)
├── words_nature.txt                        # Alternate 11×11 Nature puzzle word list
├── requirements.txt                        # Python dependencies
├── AI_LOG.md                               # AI assistance documentation
└── README.md                               # Project documentation
```

---

## License & Academic Integrity

Developed for the **Computer Vision Course Project** (Faculty of Information Technology Engineering, Damascus University) under strict **Classical Computer Vision** constraints. See `AI_LOG.md` for full documentation of AI-assisted development steps.