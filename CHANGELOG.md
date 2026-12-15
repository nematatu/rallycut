# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.2](https://github.com/nematatu/rallycut/compare/v0.2.1...v0.2.2) (2026-12-15)


### Bug Fixes

* use absolute URLs for PyPI README and support Python 3.13 ([c13e7d1](https://github.com/nematatu/rallycut/commit/c13e7d1588a1f671989f82dabfbbfca0989ecefb))

## [0.2.1](https://github.com/nematatu/rallycut/compare/v0.2.0...v0.2.1) (2026-12-15)


### Documentation

* switch badges and install instructions to PyPI ([f93de91](https://github.com/nematatu/rallycut/commit/f93de916fa3b87920db5257ea5e0744f48e084a4))

## [0.2.0] - 2026-12-15

### Added
- **Multi-angle generalization (RC16–RC17)**:
  - Automatic stationary non-player masking (`static_seats()`) for line judges, umpires, coaches, and balcony spectators.
  - Seated-pose geometry rejection and close-range baseline camera margin adaptation.
  - Post-stillness 3D depth-sprint recovery (`_post_still_depth_bursts()`), rear-view backcourt smash tail extension (`_extend_rear_view_tails()`), and fixed-camera backcourt excursion bridging (`_refine_fixed_cam()`).
  - Empty-court straight-walk entry rejection (`_drop_court_entries()`) and broadcast court-mopper shot filtering.
  - Noisy adjacent-court audio attenuation (`imp_rate > 25%`).
- **Interactive CLI progress display**:
  - Step-by-step status (`[1/5]`–`[5/5]`), model download progress, inference backend display (CoreML / CPU), live ASCII progress bars with realtime speed (`x`), elapsed time, and ETA for pose extraction, audio analysis, and FFmpeg encoding.
  - Added `--lang {en,ja}`, `--quiet` / `-q`, and `--version` CLI flags, plus the `rallycut` console entry point in `pyproject.toml`.
- **OSS repository infrastructure**:
  - Unified repository, package, docs, and CLI naming under `rallycut`, and added MIT `LICENSE`, `CHANGELOG.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub Actions CI & PyPI publish workflow, and Issue/PR templates.
- **Regression test suite**: 33 unit and integration tests covering fixed-camera, rear-view tail extension, and multi-camera broadcast edge cases.

### Changed
- **BWF multi-camera broadcast support (RC14–RC15)**: 80th-percentile RGB L1 scene clustering resilient to LED ad boards, tracker resets at camera cuts, 0.1s cut-boundary clamping, and Apple Silicon `CoreMLExecutionProvider` acceleration (average 7.48× realtime end-to-end).
- **Shuttle-pickup bow & walking tail cleanup**: Improved 90-degree bow detection (`pickup_bow`), leading pre-serve stillness snipping, and trailing walking/applause tail trimming.
- **Documentation**: Updated `README.md`, `docs/README.ja.md`, `docs/guide.md`, and `docs/setup.md` for RC17 and one-line installation.

### Verified Accuracy
- **100.0% F1** across **62 benchmark videos** (30 existing + 20 multi-angle Wave 1–3 + 12 additional BWF tournaments; 395/395 rallies, 0 missed, 0 splits, 0 joins, 0 false positives, 95.0% rest removed) plus a full 44.2-minute BWF World Championships match (71/71 points, 72.3% rest cut).

## [0.1.0] - 2026-12-13

### Added
- Initial public release of `rallycut` (RC01–RC13 rally-level rest cutter).
- FFmpeg 7–9 filter script compatibility (`-/filter_complex`), safe in-place overwrite (`--in-place`), and directional boundary trimming (`rallycut/boundary.py`).
