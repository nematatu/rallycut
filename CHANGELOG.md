# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-14

### Added
- **Multi-angle generalization (RC16)**:
  - Automatic stationary non-player masking (`static_seats()`) for line judges, umpires, coaches, and balcony spectators.
  - Seated-pose geometry rejection and close-range baseline camera margin adaptation.
  - Post-stillness 3D depth-sprint recovery (`_post_still_depth_bursts()`) for foreshortened rear-view net/baseline rallies.
  - Empty-court straight-walk entry rejection (`_drop_court_entries()`) and broadcast court-mopper shot filtering.
  - Noisy adjacent-court audio attenuation (`imp_rate > 25%`).
- **Interactive CLI progress display**:
  - Step-by-step status (`[1/5]`–`[5/5]`), model download progress, inference backend display (CoreML / CPU), live ASCII progress bars with realtime speed (`x`), elapsed time, and ETA for pose extraction, audio analysis, and FFmpeg encoding.
  - Added `--lang {en,ja}`, `--quiet` / `-q`, and `--version` CLI flags, plus the `rallycut` console entry point in `pyproject.toml`.
- **OSS repository infrastructure**:
  - Unified repository, package, and CLI naming under `rallycut`, removed legacy `matchsplit` files from the working tree (preserved in Git history), and added MIT `LICENSE`, `CHANGELOG.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub Actions CI, and Issue/PR templates.
- **Regression test suite**: Expanded to 34 unit and integration tests covering fixed-camera and multi-camera broadcast edge cases.

### Changed
- **BWF multi-camera broadcast support (RC14–RC15)**: 80th-percentile RGB L1 scene clustering resilient to LED ad boards, tracker resets at camera cuts, 0.1s cut-boundary clamping, and Apple Silicon `CoreMLExecutionProvider` acceleration (average 7.48× realtime end-to-end).
- **Shuttle-pickup bow & walking tail cleanup**: Improved 90-degree bow detection (`pickup_bow`), leading pre-serve stillness snipping, and trailing walking/applause tail trimming.
- **Documentation**: Updated `docs/rallycut.md`, `docs/setup.md`, and `README.md` for RC16 and sanitized example paths for public release.

### Verified Accuracy
- **100.0% F1** across 50 benchmark videos (30 existing + 20 newly added multi-angle videos, 325/325 rallies, 0 missed, 0 splits, 0 joins, 0 false positives, 93.4% rest removed) plus a full 44.2-minute BWF World Championships match (71/71 points).

## [0.1.0] - 2026-12-13

### Added
- Initial public architecture organizing `rallycut` (RC01–RC13 rally-level rest cutter), `matchsplit` (P30F per-game match splitter), and `tools/` (ML-free review utilities).
- FFmpeg 7–9 filter script compatibility (`-/filter_complex`), safe in-place overwrite (`--in-place`), and directional boundary trimming (`rallycut/boundary.py`).
