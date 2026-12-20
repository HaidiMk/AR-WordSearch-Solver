# Real-Time AR Word Search Solver (Classical Computer Vision — T1–T5 + Bonus B2)

**Damascus University — Faculty of Information Technology Engineering — Artificial Intelligence Department**  
**Computer Vision Course Project (2026)**

A real-time Augmented Reality Word Search Solver built **strictly with Classical Computer Vision** (`Python`, `OpenCV`, `NumPy` only — zero deep learning, zero ML classifiers, zero external OCR engines). The system detects unknown-size word search grids (`8×8` to `16×16`) at `1280×720`, reads printed uppercase English letters across multiple fonts, searches words in all 8 directions, tracks the moving sheet via Optical Flow + RANSAC, and projects semi-transparent colored highlights onto the live camera feed while stopping cleanly at an occluding hand or pen.

Includes **Bonus Task B2 (`b2/`)**: Free-Path Words (*Wasla* style) using `Trie` + 8-Neighbor `Backtracking`, numbered Polylines with directional arrows, and live alternative-path cycling via key `[n]`.

---

## Key Verified Metrics

| Stage | Metric | Target | Achieved Result |
| :--- | :--- | :--- | :--- |
| **T1** | Live 720p Speed & Preprocessing | `Median FPS ≥ 15` | **`29.5 – 30.0 FPS`** (`3.76 ms` preprocess) |
| **T1** | Denoising & Hole Preservation | High PSNR + keep holes | `Gaussian (5×5)`: **`30.72 dB`** (`0.108 ms`), **`98.92%`** holes kept |
| **T1** | Shadow Thresholding | Stable under uneven light | `Adaptive Gaussian`: **`IoU = 0.8638`** vs Otsu `0.1105` (`7.8×`) |
| **T2** | Grid Detection & Blank Rejection | Accurate dims + reject desk | **`15/15 (100%)`** (`10×10` & `12×12`), `0%` false detect on empty desk |
| **T3** | Letter Recognition & Search | High accuracy + `0` FP | **`99.83%`** Top-1, **`100%`** Top-3, **`0/14`** FP on `ROBOT` |
| **T4** | Tracking Speedup & Full-Detect Ratio | `Full Detect ≤ 20%` | **`2.0%`** full detect, **`13.95×`** speedup (`7.16 ms`), **`-80.4%`** jitter |
| **T4** | Occlusion, Recovery & Min Cell Size | Survive `≥ 25%` occlusion | Survives **`35%`** occlusion, **1-frame** `ORB` recovery, min cell **`18.5 px`** |
| **T5** | AR Reprojection & Occlusion Mask | Stop lines at hand/pen | **`1.065 px`** mean error, **`100%`** Hand Recall (`0%` shadow FP), **`65°`** max tilt |
| **B2** | Free-Path (*Wasla*) Search (`16×16`) | `≤ 1 frame (66.7 ms)` | **`1.71 ms`** median (`2.50 ms` p95), **`28.7 FPS`** live with `[n]` cycling |

---

## Project Structure

```text
ar_wordsearch_project/
├── ar_wordsearch/              # Core T1–T5 package (untouched)
│   ├── __main__.py             # Integrated single-command CLI app
│   ├── video_source.py         # T1: Threaded capture (webcam / IP stream / video / images)
│   ├── preprocessing.py        # T1: Dual-res 640x360 preprocessing & blur score
│   ├── timer.py                # T1: FPSCounter & StageTimer
│   ├── grid_detector.py        # T2: Quad extraction, sub-pixel corners & Projection Profiles
│   ├── grid_map.py             # T2: 8-neighbor cell map & H_inv centers
│   ├── letter_reader.py        # T3: 7-font NCC template matching + holes & aspect ratio
│   ├── word_search.py          # T3: 8-direction exact + tolerant search & 4-orientation vote
│   ├── tracker.py              # T4: 5-state FSM, LK Optical Flow + RANSAC, EMA, ORB
│   └── ar_overlay.py           # T5: Cached BGRA canvas, ROI H_inv warp & occlusion mask
├── b2/                         # Bonus B2 plug-in (zero duplication; imports ar_wordsearch)
│   ├── __init__.py
│   ├── __main__.py             # Runs ar_wordsearch with B2 search, Polyline AR & key [n]
│   ├── wasla.py                # Trie + 8-neighbor Backtracking + WaslaProjector subclass
│   └── test_b2.py              # B2 unit tests & 16x16 single-frame speed test
├── tests/                      # 50 core unit tests (50/50 passing)
├── snapshots/                  # Live camera snapshots
├── results/                    # Benchmark JSON/CSV outputs & plots
├── words.txt                   # Target word list (one word per line)
├── requirements.txt            # Python dependencies (opencv-python, numpy, etc.)
├── AI_LOG.md                   # AI assistant usage log
└── README.md                   # Project documentation
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running the Application

### 1. Core Application (T1–T5: Straight-Line 8-Direction Word Search)

```bash
# Laptop webcam
python -m ar_wordsearch --source 0 --words words.txt

# Mobile IP Webcam (e.g. Android IP Webcam) with Debug side panel
python -m ar_wordsearch --source http://<PHONE_IP>:8080/video --words words.txt --debug

# Mirror mode for front-facing webcams
python -m ar_wordsearch --source 0 --words words.txt --mirror
```

### 2. Bonus Task B2 (Free-Path Words / *Wasla* Style)

`b2/` plugs directly into `ar_wordsearch` (reusing all T1–T5 tracking, blur gating, voting, and occlusion masking):

```bash
# Laptop webcam
python -m b2 --source 0 --words words.txt --debug

# Mobile IP Webcam
python -m b2 --source http://<PHONE_IP>:8080/video --words words.txt --debug
```

### Interactive Keyboard Controls

| Key | Action |
| :---: | :--- |
| **`n`** | *(B2 Mode)* Cycle to the next alternative free-path for multi-path words (e.g. `CAMERA 1/2 → 2/2`) |
| **`d`** | Toggle Debug view (shows locked grid, recognized letters, tracked LK points & red occlusion mask) |
| **`o`** | Toggle T5 hand/pen occlusion masking ON/OFF |
| **`r`** | Reset tracker, AR cache, and timers back to `SEARCH` |
| **`t`** | Toggle T4 tracking ON/OFF (compare tracked vs per-frame T3 baseline) |
| **`s`** | Save clean snapshot to `snapshots/` |
| **`Space` / `p`** | Pause / Resume live stream |
| **`q` / `Esc`** | Quit application |

---

## Running Unit Tests

```bash
# Core T1–T5 unit tests (50 tests)
python -m unittest discover -s tests -v

# Bonus B2 unit tests & 16x16 latency verification (3 tests)
python -m unittest discover -s b2 -p "test_*.py" -v
```