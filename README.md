<div align="center">

<img src="docs/assets/hero.jpg" alt="RallyCut — Automatic Badminton Rally Rest-Cutter" width="100%" />

# 🏸 badminton-match-splitter (`RallyCut`)

**Turn raw badminton match recordings into pure, back-to-back rally highlights — automatically, locally, in one command.**

[![CI](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml/badge.svg)](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981.svg)](LICENSE)
[![Accuracy: 100% F1](https://img.shields.io/badge/benchmark%20F1-100.0%25%20(396%2F396)-10b981.svg)](#benchmarks)
[![Speed: 7.48x](https://img.shields.io/badge/speed-7.48x%20realtime-06b6d4.svg)](#benchmarks)

**English** · [日本語](docs/README.ja.md) · [Detailed Guide](docs/rallycut.md) · [Setup (macOS)](docs/setup.md)

</div>

---

## ⚡ Live Demo: Before vs. After

Badminton recordings are **70–95% dead time** — picking up shuttles, towel breaks, court moppers, pre-serve waits, replays, and mid-game intervals. **RallyCut** removes all of it automatically and joins every active rally into a single, frame-accurate MP4 with perfect audio sync.

<p align="center">
  <img src="docs/assets/demo.gif" alt="Live side-by-side demo: Raw badminton match vs. RallyCut output skipping 50s of dead time straight into the next rally" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/timeline-comparison.svg" alt="Before vs. After Real Match Timeline: 44:15 compressed to 12:16 of pure rallies" width="100%" />
</p>

## 🎥 Works Across Real Camera Angles

From gym tripods and handheld diagonal phones to high balconies with spectators, outdoor night courts, and multi-camera BWF broadcasts — RallyCut tracks active players with 5 Hz pose estimation while automatically masking stationary officials and spectators:

<p align="center">
  <img src="docs/assets/multi-angle-showcase.jpg" alt="Real footage across 6 camera angles showing live YOLOv8n-pose skeletons on active players and auto-masked seated officials/spectators" width="100%" />
</p>

---

## ✨ Why RallyCut?

| | Feature | What it solves |
|---|---|---|
| 🎯 | **100% Accuracy Across Angles** | Works on rear tripods, high balconies, handheld diagonal phones, outdoor night courts, noisy multi-court clubs, and multi-camera BWF YouTube broadcasts. |
| 🧹 | **Smart Non-Rally Filtering** | Automatically ignores seated line judges/coaches/spectators, shuttle-pickup bows, court moppers, side-change walks, slow-mo replays, closeups, and warmups. |
| 🚀 | **Fast & Frame-Accurate** | **7.48× realtime** average end-to-end (including H.264/AAC re-encode) on Apple Silicon via CoreML, with **≤ 0.3 ms A/V sync drift** across FFmpeg 6–9. |
| 🔒 | **100% Local & Private** | Videos never leave your computer. Zero cloud uploads, zero API keys — only a SHA-256-verified ~13 MB ONNX pose model is cached locally on first run. |

---

## 🚀 Quick Start

### 1. Prerequisites
- **Python 3.11 or 3.12**
- **FFmpeg & ffprobe** with `libx264` (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu/Debian)

### 2. Install

```bash
git clone https://github.com/nematatu/badminton-match-splitter.git
cd badminton-match-splitter

# Using uv (recommended)
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
```

<details>
<summary>Using standard Python <code>venv</code> / Windows PowerShell</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

See [docs/setup.md](docs/setup.md) for detailed macOS (`mise` + `uv`) troubleshooting.

</details>

### 3. Run

```bash
rallycut match.mp4
```

That's it! RallyCut writes `match.rallies.mp4` (joined rallies) and `match.rallies.json` (detected `[start, end]` timestamps) right next to the input video, with live progress bars, speed (`x`), and ETA at every step:

```text
RallyCut 0.2.0
Input: match.mp4 (1280x720, 30.00 fps, 03:00, audio, 41.2 MB)

[1/5] Preparing pose model & analyzing video (5 fps)...
      Backend: CoreML (Apple Silicon)
      [########################] 100.0%  03:00 / 03:00  | 16.4x | elapsed 00:11 | ETA 00:00
[2/5] Analyzing audio onsets...
      [########################] 100.0%  03:00 / 03:00  | 180.0x | elapsed 00:01 | ETA 00:00
[3/5] Detecting rallies & trimming boundaries...
      Mode: Multi-camera broadcast | Found: 3 rallies / 00:27 (85.0% trimmed, 0.12s)
        #01  00:14.0 - 00:19.8  (5.8s)
        #02  01:09.4 - 01:18.2  (8.8s)
        #03  01:32.0 - 01:44.2  (12.2s)
[4/5] Encoding & joining video (H.264 / AAC)...
      [########################] 100.0%  00:27 / 00:27  |  9.6x | elapsed 00:03 | ETA 00:00
[5/5] Writing metadata JSON...

Done! Total time 00:15 (overall 11.86x)
  Video: /path/to/match.rallies.mp4 (7.8 MB)
  JSON:  /path/to/match.rallies.json
```

### Common CLI Options

```bash
rallycut match.mov -o edited.mp4              # Custom output path
rallycut match.mp4 --in-place                 # Safely overwrite input .mp4 via temp file
rallycut match.mp4 --analyze-only             # Export JSON timestamps only (skip encoding)
rallycut match.mp4 --before 1.2 --after 0.8   # Adjust pre/post rally padding (seconds)
rallycut match.mp4 --no-overwrite             # Refuse to overwrite existing files
rallycut match.mp4 --lang ja                  # Switch CLI status/progress output to Japanese
rallycut match.mp4 --quiet                    # Suppress progress bars (for scripts)
```

---

## 📊 Benchmarks

Evaluated with **zero per-video hardcoding** at strict **IoU ≥ 0.50** across **51 real-world videos (164.9 minutes, 396 rallies)** spanning gyms, balconies, outdoor courts, noisy multi-court clubs, and BWF broadcasts *(extreme net-post partial-court cameras are excluded as out of scope)*.

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="RallyCut RC16 Benchmarks: 100% F1 across 51 videos, 93.4% rest removed, 7.48x speed" width="100%" />
</p>

<details>
<summary>View detailed benchmark breakdown table (50-video suite + 44.2-min full BWF match)</summary>

| Suite | Videos | Duration | Rallies | Interval F1 | Miss / Split / Join / FP | Rest Removed | Median Error (Start / End) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Existing benchmark suite | 30 | 60.7 min | 137 | **100.0%** | 0 / 0 / 0 / 0 | 95.3% | 0.40s / 0.50s |
| Multi-angle generalization (Wave 1–3) | 20 | 60.0 min | 188 | **100.0%** | 0 / 0 / 0 / 0 | 91.5% | 0.45s / 0.50s |
| **Combined 50-video benchmark** | **50** | **120.7 min** | **325** | **100.0%** | **0 / 0 / 0 / 0** | **93.4%** | **0.45s / 0.50s** |
| Full BWF World Championships match (WD) | 1 | 44.2 min | 71 pts | **100.0%** | 0 / 0 / 0 / 0 | 72.3% cut | — |

Full version-by-version engineering log (RC01–RC16): [research/PROGRESS.md](research/PROGRESS.md).

</details>

---

## 🧠 How It Works

Instead of fragile shuttlecock tracking that breaks under low resolution, compression, or dim lighting, RallyCut combines **player biomechanics, acoustics, and scene geometry**:

```mermaid
flowchart LR
    A["🎬 Input Video<br/>.mp4 / .mov"] --> B["🏃 5 Hz Pose<br/>YOLOv8n-pose (ONNX/CoreML)"]
    A --> C["🔊 4-Band Audio<br/>Broadband Onsets"]
    A --> D["🎥 20×20 Scenes<br/>Broadcast Clustering"]
    B --> E["⚙️ Physics & Masking<br/>Static Seats · Depth Sprints<br/>Walk/Bow/Mopper Filter"]
    C --> E
    D --> E
    E --> F["✂️ Directional Trim<br/>P_start / P_end Boundaries"]
    F --> G["🎞️ Frame-Accurate FFmpeg<br/>H.264 + AAC · ≤0.3ms Sync"]
    G --> H["✅ Pure Rallies MP4<br/>+ Timestamps JSON"]
```

- **Universal Static Seat Masking (`static_seats`)**: Automatically detects and masks stationary line judges, umpires, coaches, and balcony spectators.
- **3D Depth-Sprint Recovery**: Recovers foreshortened front/back net lunges on rear cameras via monotonic 3-frame scale velocity.
- **Directional Boundary Trimming**: Snips pre-serve stillness plateaus, 90° shuttle-pickup bows, court moppers, and post-rally walking tails without clipping serves or final landings.
- **Broadcast Resilience**: 80th-percentile RGB L1 scene clustering resists LED ad board flashes and score overlays while rejecting replays, closeups, and intervals.

---

## 🧰 Also Included in This Repo

<details>
<summary><strong>MatchSplit</strong> — Split long practice recordings into individual games (<code>matchsplit</code>)</summary>

Uses the frozen **P30F** pipeline to split multi-game practice footage into separate game clips (requires `models/yolov8n.onnx` and `opencv-python-headless`):

```bash
python -m pip install -e ".[matchsplit]"
matchsplit practice.mp4 --out output/
# -> output/boundaries.json, output/clips/game01_*.mp4 ...
```

- Resumable 300s chunk cache under `.work/`; defaults to lossless stream copy (`--reencode` for frame accuracy).
- Google Colab GPU notebook: [notebooks/colab_split.ipynb](notebooks/colab_split.ipynb) | Evaluation history: [docs/evaluation.md](docs/evaluation.md).

</details>

<details>
<summary><strong>Lightweight Review Tools</strong> — ML-free thumbnail sheet &amp; CSV cutter (<code>tools/</code>)</summary>

```bash
python3 tools/make_review.py practice.mp4 --out review/
python3 tools/split_matches.py cut practice.mp4 --segments segments.csv --out clips/
```

</details>

<details>
<summary><strong>Project Structure</strong></summary>

```text
badminton-match-splitter/
├── rallycut/                  # Rally-level rest-cutter CLI (`rallycut` / `python -m rallycut`)
│   ├── __main__.py            # CLI entry point & live progress reporter (en/ja)
│   ├── audio.py               # 4-band broadband onset audio features
│   ├── boundary.py            # Directional boundary trimming & static-seat/walk/bow masks
│   ├── detect.py              # Pose + audio + 3D depth-sprint rally detection
│   ├── media.py               # FFprobe metadata & frame-accurate FFmpeg renderer
│   ├── pose.py                # YOLOv8n-pose (ONNX / CoreML) pose extraction
│   └── scenes.py              # Multi-camera main-angle clustering & replay/mopper filtering
├── matchsplit/                # Per-game match splitter CLI (`matchsplit`, P30F)
├── tools/                     # ML-free review & manual cutting utilities
├── notebooks/                 # Google Colab notebook for GPU execution
├── data/                      # Camera geometry configs & match-boundary ground truth
├── docs/                      # Visual assets, guides, Japanese README, setup & evaluation
├── research/                  # RallyCut benchmark scripts & RC01–RC16 research log
├── tests/                     # Unit & integration test suite (34 tests)
├── .github/                   # GitHub Actions CI & Issue/PR templates
├── pyproject.toml             # Package & console script metadata
└── requirements-rallycut.txt  # Minimal RallyCut dependencies
```

</details>

---

## 🧪 Testing & Contributing

```bash
python -m unittest discover -s tests -v
```

- Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md).

---

## 📄 License & Third-Party Notice

- Source code in this repository is licensed under the [MIT License](LICENSE).
- `rallycut` downloads [Xenova/yolov8n-pose (ONNX)](https://huggingface.co/Xenova/yolov8n-pose) weights at runtime (not bundled in this repo). If you redistribute the model weights, please review the Ultralytics YOLOv8 license terms (AGPL-3.0 / commercial license).
