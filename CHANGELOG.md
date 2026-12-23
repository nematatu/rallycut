# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.10.0](https://github.com/nematatu/rallycut/compare/v0.9.1...v0.10.0) (2026-12-23)


### Features

* シングルスのサーブ判定保留を骨格の学習モデルで補うオプションを追加 ([8f67924](https://github.com/nematatu/rallycut/commit/8f67924e2891db3759a296d08b77f2b5a852827a))


### Bug Fixes

* 別コートの人物が映るシングルスでサーブ側の判定漏れを減らす ([008b1e4](https://github.com/nematatu/rallycut/commit/008b1e4b8be8437ee6f9ee7bc465c87258cdb9c1))
* 白い支柱と隣接コートのネット判定を改善し支柱探索を高速化 ([d284486](https://github.com/nematatu/rallycut/commit/d28448665cfa8c53f156a182a960c299b207a809))

## [0.9.1](https://github.com/nematatu/rallycut/compare/v0.9.0...v0.9.1) (2026-12-21)


### Bug Fixes

* **court:** 斜め撮影のコート外周を手前の床線とサービスラインで補正する ([#20](https://github.com/nematatu/rallycut/issues/20)) ([9a65178](https://github.com/nematatu/rallycut/commit/9a6517837b10784b468971734c926d9080f212af))

## [0.9.0](https://github.com/nematatu/rallycut/compare/v0.8.0...v0.9.0) (2026-12-21)


### Features

* **score:** サーブ位置と動きから保留を補い入場動作を得点集計から除く ([#18](https://github.com/nematatu/rallycut/issues/18)) ([d8bfa18](https://github.com/nematatu/rallycut/commit/d8bfa1802af2ac2af735a3f13b3516aa15adbecb))

## [0.8.0](https://github.com/nematatu/rallycut/compare/v0.7.0...v0.8.0) (2026-12-20)


### Features

* **score:** 途中の点数補正と誤検出ラリーの除外に対応する ([#16](https://github.com/nematatu/rallycut/issues/16)) ([3398ba9](https://github.com/nematatu/rallycut/commit/3398ba9ee8192b7a7041e652925fd730359f76a9))

## [0.7.0](https://github.com/nematatu/rallycut/compare/v0.6.0...v0.7.0) (2026-12-20)


### Features

* **score:** 次のサーブ側からシングルスの得点経過を自動集計する ([#14](https://github.com/nematatu/rallycut/issues/14)) ([819bc0d](https://github.com/nematatu/rallycut/commit/819bc0d83245c9b90f97cf8f7a2e31a5f688e400))

## [0.6.0](https://github.com/nematatu/rallycut/compare/v0.5.0...v0.6.0) (2026-12-20)


### Features

* **analysis:** コート位置からサーブ前後を自動拡大し初動でサーブ側を判定する ([#12](https://github.com/nematatu/rallycut/issues/12)) ([a2deb6f](https://github.com/nematatu/rallycut/commit/a2deb6fb82ef2f9989c08d26dcc7c03d90e4521a))

## [0.5.0](https://github.com/nematatu/rallycut/compare/v0.4.0...v0.5.0) (2026-12-20)


### Features

* **analysis:** 固定カメラのコート形状とシングルスのサーブ側を推定する ([#10](https://github.com/nematatu/rallycut/issues/10)) ([84aa2ef](https://github.com/nematatu/rallycut/commit/84aa2ef9f66ded2df15dad8b994dab6be95c7a6f))

## [0.4.0](https://github.com/nematatu/rallycut/compare/v0.3.0...v0.4.0) (2026-12-20)


### Features

* **tracking:** 固定カメラのラリーで選手位置と手前・奥を推定する ([#8](https://github.com/nematatu/rallycut/issues/8)) ([163ff67](https://github.com/nematatu/rallycut/commit/163ff6764328152bdec5a00ed02bf15e591f1ffc))

## [0.3.0](https://github.com/nematatu/rallycut/compare/v0.2.3...v0.3.0) (2026-12-19)


### Features

* **cli:** 姿勢・音声解析を再利用し、確認用のラリー情報を別に保存する ([18e1b40](https://github.com/nematatu/rallycut/commit/18e1b4082df13f08ac4392c75256e07117442161))
* **cli:** 確認済みのラリーと検出結果を照合して見逃しと誤検出を集計する ([1ae9f9c](https://github.com/nematatu/rallycut/commit/1ae9f9c23704267b870d11360de287ba6244c872))


### Performance Improvements

* **media:** 休憩の長い1080p60の8ビットHEVC動画で不要な映像のデコードを省く ([7935b4e](https://github.com/nematatu/rallycut/commit/7935b4e89dc0678faae923e3f0396269dbd7e417))
* **pose:** CoreML使用時のCPU競合を抑えて姿勢解析を高速化する ([0083291](https://github.com/nematatu/rallycut/commit/0083291ca4904388c1aa327ebcc484710f19b2d0))

## [0.2.3](https://github.com/nematatu/rallycut/compare/v0.2.2...v0.2.3) (2026-12-19)


### Bug Fixes

* **detect:** 打球音と選手の動きから固定カメラ映像の短いラリーの検出漏れを減らす ([f02a6c0](https://github.com/nematatu/rallycut/commit/f02a6c0ac62b68912493cb85abe6f1c058d63d22))
* **detect:** 足の動きが小さい応酬や打球音の弱い試合でのラリー漏れを減らす ([8fdc4ed](https://github.com/nematatu/rallycut/commit/8fdc4ed4690bf3ad7b8d25a1f5aa29ad018dd8be))
* **detect:** 長尺動画の一時的な雑音で静かなラリーが除外されるのを防ぐ ([b18d715](https://github.com/nematatu/rallycut/commit/b18d715d06f7e621e307fc8c2a15b02e4f7cfaff))
* **detect:** 静かな映像で複数人の通過をラリーと誤認するのを防ぐ ([e5c3648](https://github.com/nematatu/rallycut/commit/e5c36483db68f6025b04aac0edb0cb296c12784b))
* **media:** ラリー数が多い動画でFFmpegの書き出しが失敗する問題を修正 ([a3153be](https://github.com/nematatu/rallycut/commit/a3153be9443175cea51ab4da69392488b3c6c0c8))


### Performance Improvements

* **detect:** 選手の抽出結果をラリー判定と境界補正で共有する ([95e8dc7](https://github.com/nematatu/rallycut/commit/95e8dc747b72d2f44e1058993113e1d95183417e))
* **media:** Apple Siliconで4KとフルHD以上の10ビットHEVCのデコードを高速化する ([6307530](https://github.com/nematatu/rallycut/commit/63075308bad86427a27a4721a1312ab6bdd68d81))
* **media:** 姿勢解析と動画の書き出しを高速化 ([3d334b7](https://github.com/nematatu/rallycut/commit/3d334b7f1a520ce17fddfe896f31adbc7e267605))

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
