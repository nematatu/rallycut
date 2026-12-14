# Contributing to badminton-match-splitter

Thank you for your interest in contributing! Bug reports, multi-angle edge-case reports, documentation improvements, and pull requests are all welcome.

## Development Setup

1. Clone the repository and install Python 3.11 or 3.12 + FFmpeg (`ffmpeg` and `ffprobe`).
2. Create a virtual environment and install dependencies in editable mode:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
```

Or with standard `venv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Running Tests

Run the full unit and integration test suite before opening a pull request:

```bash
python -m unittest discover -s tests -v
```

## Guidelines

- **General physics over per-video hacks**: Do not add file-specific thresholds, hardcoded timestamps, or relaxed evaluation rules. Any detection change should improve general behavior without regressing existing benchmarks or tests.
- **Keep RallyCut lightweight**: `rallycut` intentionally depends only on `numpy`, `onnxruntime`, FFmpeg, and the Python standard library. Avoid adding heavy runtime dependencies.
- **Privacy & media hygiene**: **Never commit video files (`.mp4`, `.mov`, etc.), model weights (`.onnx`), personal filenames, or private cloud-storage links.**
- **Commit style**: Use clear, focused commits (e.g., `feat(cli): ...`, `fix(detect): ...`, `docs: ...`, `test: ...`).

## Pull Request Checklist

- [ ] All existing tests pass (`python -m unittest discover -s tests -v`).
- [ ] New behavior or bug fixes include unit tests in `tests/`.
- [ ] Documentation (`README.md`, `docs/`) is updated if CLI options or behavior changed.
- [ ] No videos, model weights, or private data are staged in the commit.
