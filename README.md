<div align="center">

<img src="docs/assets/hero.svg" alt="RallyCut — Auto-cut rest time from badminton videos" width="100%" />

[![CI](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml/badge.svg)](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981.svg)](LICENSE)

**English** · [日本語](docs/README.ja.md) · [Full Guide](docs/rallycut.md) · [macOS Setup](docs/setup.md)

</div>

**RallyCut** is a local CLI tool that takes a raw badminton match recording, automatically cuts out dead time (rest, walking, shuttle pickups, court moppers, replays, and intervals), and joins every active rally into a single MP4.

- **100% local**: videos never leave your machine (only a ~13 MB SHA-256-verified ONNX pose model is cached once on first run).
- **Fast & synced**: **7.48× realtime** average end-to-end on Apple Silicon (CoreML) with **≤ 0.3 ms A/V sync**.

---

## Live Demo

<p align="center">
  <img src="docs/assets/demo.gif" alt="Original match video vs. RallyCut output skipping 50 seconds of dead time into the next rally" width="100%" />
</p>

---

## Quick Start

Requires **Python 3.11 or 3.12** and **FFmpeg / ffprobe** (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu/Debian).

```bash
git clone https://github.com/nematatu/badminton-match-splitter.git
cd badminton-match-splitter

uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .

rallycut match.mp4
```

Outputs `match.rallies.mp4` (joined rallies) and `match.rallies.json` (detected `[start, end]` timestamps) next to the input file.

### Common Options

```bash
rallycut match.mov -o edited.mp4              # Custom output path
rallycut match.mp4 --in-place                 # Safely overwrite input .mp4 via temp file
rallycut match.mp4 --analyze-only             # Export JSON timestamps only (skip encoding)
rallycut match.mp4 --before 1.2 --after 0.8   # Adjust pre/post rally padding (seconds)
rallycut match.mp4 --lang ja                  # Switch CLI progress output to Japanese
rallycut match.mp4 --quiet                    # Suppress progress bars (for scripts)
```

<details>
<summary>Using standard <code>venv</code> or previewing CLI progress output</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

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
[4/5] Encoding & joining video (H.264 / AAC)...
      [########################] 100.0%  00:27 / 00:27  |  9.6x | elapsed 00:03 | ETA 00:00
[5/5] Writing metadata JSON...

Done! Total time 00:15 (overall 11.86x)
```

</details>

---

## Works Across Camera Angles

Tracks active players with 5 Hz pose estimation + 4-band audio onsets while automatically masking stationary officials/spectators and filtering replays, moppers, and shuttle pickups *(extreme net-post partial-court angles are excluded as out of scope)*.

<p align="center">
  <img src="docs/assets/multi-angle-showcase.jpg" alt="Real footage across 6 camera angles showing tracked players and auto-masked seated officials/spectators" width="100%" />
</p>

---

## Benchmarks (RC16)

Evaluated with zero per-video hardcoding at **IoU ≥ 0.50** across **51 videos (164.9 min, 396 rallies)**:

| Suite | Videos | Rallies | Interval F1 | Miss / Split / Join / FP | Rest Removed | Median Error (Start / End) |
|---|---:|---:|---:|---:|---:|---:|
| Existing suite | 30 | 137 | **100.0%** | 0 / 0 / 0 / 0 | 95.3% | 0.40s / 0.50s |
| Multi-angle generalization (Wave 1–3) | 20 | 188 | **100.0%** | 0 / 0 / 0 / 0 | 91.5% | 0.45s / 0.50s |
| **Combined 50-video benchmark** | **50** | **325** | **100.0%** | **0 / 0 / 0 / 0** | **93.4%** | **0.45s / 0.50s** |
| Full BWF World Championships match (44.2 min) | 1 | 71 pts | **100.0%** | 0 / 0 / 0 / 0 | 72.3% cut | — |

End-to-end CLI speed across 8 diverse 3-minute videos (CoreML + 720p H.264/AAC encode): **7.48× realtime average** (6.06×–11.86×), **≤ 0.3 ms A/V sync drift**. See [research/PROGRESS.md](research/PROGRESS.md) for the full log.

---

## More Tools & Repo Layout

<details>
<summary><strong>MatchSplit</strong> (split long practice videos into games) &amp; <strong>Review Tools</strong></summary>

```bash
# Split multi-game practice footage into individual game clips (P30F)
python -m pip install -e ".[matchsplit]"
matchsplit practice.mp4 --out output/

# Lightweight ML-free review & CSV cutting utilities
python3 tools/make_review.py practice.mp4 --out review/
python3 tools/split_matches.py cut practice.mp4 --segments segments.csv --out clips/
```

See [notebooks/colab_split.ipynb](notebooks/colab_split.ipynb) and [docs/evaluation.md](docs/evaluation.md) for details.

</details>

<details>
<summary><strong>Project Structure &amp; Testing</strong></summary>

```text
rallycut/     # Rally rest-cutter CLI (`rallycut` / `python -m rallycut`)
matchsplit/   # Per-game match splitter CLI (`matchsplit`)
tools/        # ML-free review & manual cutting utilities
docs/         # Guides, visual assets, setup & evaluation docs
research/     # Benchmark scripts & RC01–RC16 research log
tests/        # Unit & integration tests (34 tests)
```

```bash
python -m unittest discover -s tests -v
```

</details>

---

## License

- Source code: [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md).
- `rallycut` downloads [Xenova/yolov8n-pose (ONNX)](https://huggingface.co/Xenova/yolov8n-pose) weights at runtime (not bundled). Check Ultralytics YOLOv8 license terms if redistributing model weights.
