# badminton-match-splitter

[![CI](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml/badge.svg)](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

English | [日本語](docs/README.ja.md)

Local, privacy-first CLI tools for editing badminton match footage:

- **RallyCut (`rallycut`)**: Automatically detects active rallies, cuts dead rest time / walking / shuttle pickups / replays / intervals, and joins pure rally footage into a single MP4.
- **MatchSplit (`matchsplit`)**: Automatically splits long practice recordings into individual game clips.

### Highlights
- **100% local & private**: Videos never leave your machine (only a SHA-256-verified ~13 MB YOLOv8n-pose ONNX model is downloaded once on first run).
- **Multi-angle & broadcast ready**: Works on fixed rear tripods, handheld diagonal footage, high balconies, outdoor courts, noisy multi-court gyms, and multi-camera BWF YouTube broadcasts.
- **High accuracy & fast**: **100.0% F1** across 50 benchmark videos (325/325 rallies) + a full 44.2-minute BWF World Championships match (71/71 points); **7.48× realtime** average end-to-end on Apple Silicon (CoreML) with **≤ 0.3 ms A/V sync drift**.

---

## Quick Start (RallyCut)

### 1. Prerequisites
- **Python 3.11 or 3.12**
- **FFmpeg & ffprobe** with `libx264` (macOS: `brew install ffmpeg`, Ubuntu/Debian: `sudo apt install ffmpeg`)

### 2. Install

```bash
git clone https://github.com/nematatu/badminton-match-splitter.git
cd badminton-match-splitter

# Using uv (recommended)
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .

# Or standard venv
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

> Detailed macOS (`mise` + `uv`) setup and troubleshooting: [docs/setup.md](docs/setup.md).

### 3. Run

```bash
rallycut match.mp4
# or
python -m rallycut match.mp4
```

This writes `match.rallies.mp4` (joined rallies) and `match.rallies.json` (detected `[start, end]` timestamps) next to the input video.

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

### Common Options

```bash
rallycut match.mov -o edited.mp4              # Custom output path
rallycut match.mp4 --in-place                 # Safely overwrite input .mp4 via temp file
rallycut match.mp4 --analyze-only             # Export JSON timestamps only (skip encoding)
rallycut match.mp4 --before 1.2 --after 0.8   # Adjust pre/post rally padding (seconds)
rallycut match.mp4 --no-overwrite             # Refuse to overwrite existing files
rallycut match.mp4 --lang ja                  # Switch CLI status/progress output to Japanese
rallycut match.mp4 --quiet                    # Suppress progress bars (for scripts)
```

Full CLI reference and algorithm details: [docs/rallycut.md](docs/rallycut.md) (Japanese).

---

## Benchmarks (RC16)

Evaluated with zero per-video hardcoding at IoU ≥ 0.50 across diverse camera angles and venues (fixed gyms, handheld diagonal, high balconies, outdoor night courts, noisy multi-court clubs, and multi-camera BWF broadcasts; extreme net-post partial-court angles excluded as out of scope):

| Suite | Videos | Duration | Rallies | Interval F1 | Miss / Split / Join / FP | Rest Removed | Median Boundary Error (Start / End) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Existing benchmark suite | 30 | 60.7 min | 137 | **100.0%** | 0 / 0 / 0 / 0 | 95.3% | 0.40s / 0.50s |
| Multi-angle generalization suite (Wave 1–3) | 20 | 60.0 min | 188 | **100.0%** | 0 / 0 / 0 / 0 | 91.5% | 0.45s / 0.50s |
| **Combined 50-video benchmark** | **50** | **120.7 min** | **325** | **100.0%** | **0 / 0 / 0 / 0** | **93.4%** | **0.45s / 0.50s** |
| Full BWF World Championships match (WD) | 1 | 44.2 min | 71 pts | **100.0%** | 0 / 0 / 0 / 0 | 72.3% cut | — |

- **End-to-end CLI speed** (8 diverse 3-minute videos = 24.0 min total, CoreML + 720p H.264/AAC re-encode): **7.48× realtime average** (6.06×–11.86×), **max A/V sync drift 0.0003s**.

---

## Additional Tools

### MatchSplit (Long Practice Recording → Per-Game Clips / P30F)

Splits multi-game practice recordings into separate game clips using the frozen **P30F** pipeline (requires `models/yolov8n.onnx` and `opencv-python-headless`):

```bash
python -m pip install -e ".[matchsplit]"
matchsplit practice.mp4 --out output/
# -> output/boundaries.json, output/clips/game01_*.mp4 ...
```

- Caches 300s chunks under `.work/` for resume support; defaults to lossless stream copy (`--reencode` for frame-accurate cuts).
- Google Colab GPU notebook: [notebooks/colab_split.ipynb](notebooks/colab_split.ipynb) | Design & evaluation log: [docs/evaluation.md](docs/evaluation.md).

### Lightweight Review Utilities (No ML)

Generate thumbnail review HTML and cut from `segments.csv` using only FFmpeg and NumPy:

```bash
python3 tools/make_review.py practice.mp4 --out review/
python3 tools/split_matches.py cut practice.mp4 --segments segments.csv --out clips/
```

---

## Project Structure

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
├── docs/                      # Guides, Japanese README, setup & evaluation docs
├── research/                  # RallyCut benchmark scripts & RC01–RC16 research log
├── tests/                     # Unit & integration test suite (34 tests)
├── .github/                   # GitHub Actions CI & Issue/PR templates
├── pyproject.toml             # Package & console script metadata
└── requirements-rallycut.txt  # Minimal RallyCut dependencies
```

---

## Testing

```bash
python -m unittest discover -s tests -v
```

---

## Contributing & Security

- Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before submitting issues or PRs.
- See [SECURITY.md](SECURITY.md) for local-processing details and vulnerability reporting, and [CHANGELOG.md](CHANGELOG.md) for release notes.

---

## License & Third-Party Notice

- Source code in this repository is licensed under the [MIT License](LICENSE).
- `rallycut` downloads [Xenova/yolov8n-pose (ONNX)](https://huggingface.co/Xenova/yolov8n-pose) weights at runtime (not bundled in this repo). If you redistribute the weights, please review the Ultralytics YOLOv8 license terms (AGPL-3.0 / commercial license).
