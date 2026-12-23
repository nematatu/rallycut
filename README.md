<div align="center">

# 🏸 RallyCut

**Auto-cut dead time from badminton match videos and join every active rally into one MP4.**  
100% local · Zero PyTorch (`~13 MB` ONNX) · Apple Silicon CoreML & CPU

[![CI](https://github.com/nematatu/rallycut/actions/workflows/ci.yml/badge.svg)](https://github.com/nematatu/rallycut/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/rallycut.svg)](https://pypi.org/project/rallycut/)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981.svg)](https://github.com/nematatu/rallycut/blob/main/LICENSE)

**English** · [日本語](https://github.com/nematatu/rallycut/blob/main/docs/README.ja.md) · [Full Guide](https://github.com/nematatu/rallycut/blob/main/docs/guide.md) · [macOS Setup](https://github.com/nematatu/rallycut/blob/main/docs/setup.md) · [Benchmarks](#-benchmarks-rc17)

<br />

<img src="https://raw.githubusercontent.com/nematatu/rallycut/main/docs/assets/hero.gif" alt="RallyCut automatically cuts dead time between badminton rallies and ripples active rallies together" width="100%" />

</div>

---

## 🎬 Live CLI Demo

One command removes walking, shuttle pickups, court moppers, replays, and intervals — keeping only active rallies with frame-accurate audio sync:

<p align="center">
  <img src="https://raw.githubusercontent.com/nematatu/rallycut/main/docs/assets/cli-demo.gif" alt="Running rallycut match.mp4 in the terminal with live progress bars and previewing the resulting pure-rally match.rallies.mp4" width="100%" />
</p>

---

## ✨ Why RallyCut?

Most existing badminton rally cutters either lock you into paid/iOS-only apps, rely on fragile shuttlecock tracking that breaks when the shuttle blurs out, or require gigabytes of PyTorch & GPU VRAM. **RallyCut takes a completely different approach:**

- 🪶 **Tiny & Zero-PyTorch (`~13 MB`)**: Only depends on `numpy`, `onnxruntime`, and `ffmpeg`. Installs in seconds — no CUDA setup, no multi-GB video foundation models.
- 👁️ **Works Even When the Shuttle Is Invisible**: Instead of brittle frame-by-frame shuttle tracking, RallyCut reads **5 Hz player biomechanics + 4-band audio onsets + scene geometry** — so it stays accurate on compressed phone clips, bright gym ceilings, high balconies, and outdoor night courts.
- 🧹 **Built for Real-World Chaos**: Automatically masks seated line judges/coaches/spectators, filters 90° shuttle-pickup bows & court moppers, attenuates noisy adjacent courts, and strips BWF broadcast replays, closeups, and warmups.
- 🔒 **100% Local, Free & Scriptable**: Your match videos never leave your computer. Runs at **7.48× realtime** on Apple Silicon (CoreML) with **≤ 0.3 ms A/V sync**, and works on plain CPU too.

### 🆚 How RallyCut Compares

| | **🏸 RallyCut** | 📱 Commercial Apps *(SportArc, Slice, etc.)* | 🎯 Shuttle-Tracking OSS *(TrackNet-based)* | 🧠 Heavy Video-Model OSS *(PyTorch / V-JEPA)* |
|---|---|---|---|---|
| **Price & License** | ✅ Free / MIT OSS | ❌ Paid / Closed | ✅ Free / OSS | ✅ Free / OSS |
| **100% Local & Cross-Platform** | ✅ macOS / Linux / Win | ⚠️ iOS-only or Cloud upload | ✅ Local | ✅ Local |
| **Dependencies & Model Size** | ✅ **~13 MB ONNX** *(no PyTorch)* | — | ❌ PyTorch + 50–200 MB | ❌ PyTorch + 1–4 GB |
| **Runs Fast Without CUDA GPU** | ✅ **7.48× CoreML** / 2–3× CPU | ✅ Device / Cloud | ❌ Slow on CPU | ⚠️ Needs GPU / high RAM |
| **Invisible / Blurry Shuttle** | ✅ Pose + Audio *(no shuttle needed)* | ⚠️ Varies | ❌ Breaks when shuttle vanishes | ✅ Visual features |
| **Broadcast Replays & Officials** | ✅ Auto-masked & filtered | ⚠️ Fixed-cam focused | ❌ Often needs manual crop | ⚠️ Varies |
| **Batch CLI + JSON Export** | ✅ Built-in (`--analyze-only`) | ❌ GUI only | ⚠️ Scriptable | ✅ CLI |

---

## ⚡ Quick Start

Requires **Python 3.11–3.13** and **FFmpeg / ffprobe** (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu/Debian).

```bash
# Install from PyPI (uv or pip)
uv tool install --python 3.12 rallycut
# or: pip install rallycut
# or run without installing: uvx --python 3.12 rallycut match.mp4

# Run on a match video
rallycut match.mp4
```

Outputs `match.rallies.mp4` (joined rallies) and `match.rallies.json` (detected `[start, end]` timestamps) next to the input file.

### 🛠️ Common Options

```bash
rallycut match.mov -o edited.mp4              # Custom output path
rallycut match.mp4 --in-place                 # Safely overwrite input .mp4 via temp file
rallycut match.mp4 --analyze-only             # Export JSON timestamps only (skip encoding)
rallycut match.mov --encoder h264_videotoolbox # Optional macOS hardware encoding
rallycut match.mov --software-decode          # Force CPU decoding
rallycut match.mov --tracks > tracks.json    # Experimental fixed-camera player positions and side estimates
rallycut match.mov --court > court.json      # Estimate net posts and the doubles outline from keyframes
rallycut match.mov --serves > serves.json    # Experimental serving side with automatic zoom, oblique singles only
rallycut match.mov --score --serve-ml       # Use existing pose data to help resolve uncertain singles serves (experimental)
rallycut match.mov --score > score.json      # Estimate points for one singles game (last rally unknown)
rallycut match.mp4 --before 1.2 --after 0.8   # Adjust pre/post rally padding (seconds)
rallycut match.mp4 --lang ja                  # Switch CLI progress output to Japanese
rallycut match.mp4 --quiet                    # Suppress progress bars (for scripts)
```

For one uninterrupted singles game, `--score` assigns each point to the next server. It assumes a 0–0 start and no change of ends. For a partial recording use `--initial-score 5 3` (near, far). Use `--change-ends-after 12` if players switch ends after rally 12. The last winner requires `--last-winner near` or `--last-winner far`. Missing serves leave points unresolved. Check `known_score` and `unresolved` together. The full `score` stays null while points are missing. Missed rallies, lets and game boundaries can invalidate the count. To correct a server and recount without video inference, edit a copy of the `--serves` JSON and run `rallycut serves.json --score`.

For fixed oblique singles videos, `--serves` and `--score` can ignore smaller people outside the two players when at least two other rallies establish their typical image heights. Check `background_filtered` in the serve JSON to review those decisions.

In fixed oblique views, `--score` can recover an uncertain serve when player movement and the surrounding service positions agree (`service_parity`). Check `auto_skipped_rallies` for short detections excluded as a player walking into frame. To restore one, remove its `court_entry` reason in a copy of the original `--serves` JSON and recount.

To resume counting after an error, run `rallycut serves.json --score --score-at 5 4 1 --skip-rally 6`. This sets the score after detection 5 to near 4, far 1, and removes false detection 6. Both flags are repeatable. Use the original detection numbers starting at 1 and reapply all corrections to the original input.

Add `--project match.rallycut` to save pose and audio features locally. Repeat with the same source and directory to try new cut margins without rerunning inference. Use `--refresh` to rebuild the features. The optional project also seeds a manual `labels.json` file once. Labels do not affect exports. After checking the entire recording, correcting missed and extra rallies and marking each entry as reviewed, run `rallycut match.mov --project match.rallycut --evaluate` for JSON metrics and unmatched timestamps at IoU ≥ 0.50.

The default encoder is `libx264`. On supported Macs, `h264_videotoolbox` can shorten export time but may produce larger files. Both use the same rally detection and audio processing.

On Apple Silicon, RallyCut requests automatic hardware decoding from FFmpeg for supported HEVC footage (10-bit from 1920 pixels on the long edge, 8-bit from 3840 pixels). This applies to pose analysis and export and leaves your encoder settings unchanged. Use `--software-decode` if decoding is slower or fails on your system.

For compatible 1920×1080, 59.94/60 fps, 8-bit HEVC recordings with long breaks, RallyCut can skip decoding the breaks during export. It keeps the same analysis, audio timeline and libx264 settings. Dense footage stays on the sequential path, which also handles failed seeks or unexpected frame counts.

<details>
<summary>💻 Install with <code>pip</code> or clone from source</summary>

**With `pip` (Python 3.11–3.13):**

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install rallycut
rallycut match.mp4
```

**From source (for development):**

```bash
git clone https://github.com/nematatu/rallycut.git
cd rallycut
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

</details>

---

## 🎥 Works Across Camera Angles

Automatically tracks active players while masking stationary officials/spectators and filtering replays, moppers, and shuttle pickups *(extreme net-post partial-court angles are excluded as out of scope)*.

<p align="center">
  <img src="https://raw.githubusercontent.com/nematatu/rallycut/main/docs/assets/multi-angle-showcase.jpg" alt="Real footage across 6 camera angles showing tracked players and auto-masked seated officials/spectators" width="100%" />
</p>

---

## 📊 Benchmarks (RC17)

Evaluated with zero per-video hardcoding at **IoU ≥ 0.50** across **63 public videos (200.9 min, 466 rallies)** plus held-out smartphone matches:

| Suite | Videos | Rallies | Interval F1 | Miss / Split / Join / FP | Rest Removed | Median Error (Start / End) |
|---|---:|---:|---:|---:|---:|---:|
| Existing suite | 30 | 137 | **100.0%** | 0 / 0 / 0 / 0 | 95.3% | 0.40s / 0.50s |
| Multi-angle generalization (Wave 1–3) | 20 | 188 | **100.0%** | 0 / 0 / 0 / 0 | 91.5% | 0.45s / 0.50s |
| Additional BWF tournaments (incl. Court 2/3) | 12 | 70 | **100.0%** | 0 / 0 / 0 / 0 | 99.6% | 0.15s / 0.10s |
| **Combined 62-video benchmark** | **62** | **395** | **100.0%** | **0 / 0 / 0 / 0** | **95.0%** | **0.35s / 0.40s** |
| Full BWF World Championships match (44.2 min) | 1 | 71 pts | **100.0%** | 0 / 0 / 0 / 0 | 72.3% cut | — |

⚡ End-to-end CLI speed across 8 diverse 3-minute videos (CoreML + 720p H.264/AAC encode): **7.48× realtime average** (6.06×–11.86×), **≤ 0.3 ms A/V sync drift**. See [docs/guide.md](https://github.com/nematatu/rallycut/blob/main/docs/guide.md) for detailed results.

---

## 🗂️ Project Structure & Testing

<details>
<summary>View repository layout &amp; test command</summary>

```text
rallycut/
├── __main__.py    # CLI entry point & live progress reporter (en/ja)
├── audio.py       # 4-band broadband onset audio features
├── boundary.py    # Directional boundary trimming & static-seat/walk/bow masks
├── detect.py      # Pose + audio + 3D depth-sprint rally detection
├── media.py       # FFprobe metadata & frame-accurate FFmpeg renderer
├── pose.py        # YOLOv8n-pose (ONNX / CoreML) pose extraction
└── scenes.py      # Multi-camera main-angle clustering & replay/mopper filtering
docs/              # Guides, visual assets & setup docs
tests/             # Unit & integration tests
```

```bash
python -m unittest discover -s tests -v
```

</details>

---

## 📄 License

- Source code: [MIT License](https://github.com/nematatu/rallycut/blob/main/LICENSE). See [CONTRIBUTING.md](https://github.com/nematatu/rallycut/blob/main/CONTRIBUTING.md), [CODE_OF_CONDUCT.md](https://github.com/nematatu/rallycut/blob/main/CODE_OF_CONDUCT.md), [SECURITY.md](https://github.com/nematatu/rallycut/blob/main/SECURITY.md), and [CHANGELOG.md](https://github.com/nematatu/rallycut/blob/main/CHANGELOG.md).
- `rallycut` downloads [Xenova/yolov8n-pose (ONNX)](https://huggingface.co/Xenova/yolov8n-pose) weights at runtime (not bundled). Check Ultralytics YOLOv8 license terms if redistributing model weights.
