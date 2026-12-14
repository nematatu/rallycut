# badminton-match-splitter

[![CI](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml/badge.svg)](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

バドミントンの試合動画から**ラリー中だけを自動抽出して1本の動画に結合する**ローカル CLI ツール **RallyCut**（`rallycut`）と、長尺練習動画を試合（ゲーム）単位に分割する **MatchSplit**（`matchsplit`）を収録したオープンソースプロジェクトです。

- **完全ローカル処理**：動画は外部サーバーへ一切送信しません（初回のみ SHA-256 検証済みの軽量 ONNX 姿勢モデル 約 13 MB を取得）。
- **多画角・BWF 放送対応**：スマホ背面三脚・手持ち斜め・高所バルコニー・屋外コート・公式マルチカメラ放送（リプレイ／クローズアップ／インターバル除外）まで自動対応。
- **高精度・高速**：全 51 動画（396 ラリー）で **F1 100.0%**、Apple Silicon（CoreML）環境で再エンコード込み **平均 7.48 倍速**、音声映像同期誤差 **0.3 ms 以下**。

---

## クイックスタート（RallyCut）

### 1. 前提環境
- **Python 3.11 または 3.12**
- **FFmpeg / ffprobe**（`libx264` 対応。macOS: `brew install ffmpeg` / Ubuntu: `sudo apt install ffmpeg`）

### 2. インストール

```bash
git clone https://github.com/nematatu/badminton-match-splitter.git
cd badminton-match-splitter

# uv を使う場合（推奨）
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .

# 標準 venv を使う場合
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

> macOS（`mise` + `uv`）の詳細手順とトラブルシューティングは [docs/setup.md](docs/setup.md) を参照してください。

### 3. 実行

```bash
rallycut match.mp4
# または
python -m rallycut match.mp4
```

同じフォルダに `match.rallies.mp4`（ラリー結合動画）と `match.rallies.json`（検出区間 JSON）が生成されます。

```text
RallyCut 0.2.0
入力: match.mp4 (1280x720, 30.00 fps, 03:00, 音声あり, 41.2 MB)

[1/5] 姿勢モデルを準備し、映像を解析中 (5 fps)...
      推論バックエンド: CoreML (Apple Silicon)
      [########################] 100.0%  03:00 / 03:00  | 16.4x | 経過 00:11 | 残り 00:00
[2/5] 音声の打球音を解析中...
      [########################] 100.0%  03:00 / 03:00  | 180.0x | 経過 00:01 | 残り 00:00
[3/5] ラリー区間を検出・境界トリミング中...
      モード: マルチカメラ放送 | 検出: 3 区間 / 00:27 (元動画の 85.0% をカット, 0.12 秒)
        #01  00:14.0 - 00:19.8  (5.8秒)
        #02  01:09.4 - 01:18.2  (8.8秒)
        #03  01:32.0 - 01:44.2  (12.2秒)
[4/5] 動画を結合エンコード中 (H.264 / AAC)...
      [########################] 100.0%  00:27 / 00:27  |  9.6x | 経過 00:03 | 残り 00:00
[5/5] メタデータ JSON を書き出し中...

完了! 合計処理時間 00:15 (全体 11.86x)
  動画: /path/to/match.rallies.mp4 (7.8 MB)
  JSON: /path/to/match.rallies.json
```

### 主なオプション

```bash
rallycut match.mov -o edited.mp4        # 出力ファイル名を指定
rallycut match.mp4 --in-place           # 元ファイルを一時ファイル経由で安全に上書き
rallycut match.mp4 --analyze-only       # 動画出力せず JSON のみ高速生成
rallycut match.mp4 --before 1.2 --after 0.8  # ラリー前後の余白秒数を調整
rallycut match.mp4 --no-overwrite       # 既存ファイルの上書きを禁止
rallycut match.mp4 --quiet              # 進捗表示を抑制（スクリプト向け）
```

全オプションと内部アルゴリズムの詳細は [docs/rallycut.md](docs/rallycut.md) を参照してください。

---

## ベンチマーク結果（RC16）

個別動画へのハードコードなし・採点基準 IoU ≥ 0.50 で、多様な画角・環境（体育館固定・手持ち・バルコニー・屋外・強騒音クラブ・BWF 公式放送）を検証した結果です（ネット真横の極端な部分画角は例外）。

| 評価セット | 動画数 | 合計尺 | ラリー数 | 区間 F1 | 見逃し / 分割 / 誤結合 / 誤検出 | 休憩削除率 | 境界誤差中央値 (開始 / 終了) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 既存ベンチマーク群 | 30本 | 60.7分 | 137 | **100.0%** | 0 / 0 / 0 / 0 | 95.3% | 0.40秒 / 0.50秒 |
| 新規多画角検証群（Wave 1〜3） | 20本 | 60.0分 | 188 | **100.0%** | 0 / 0 / 0 / 0 | 91.5% | 0.45秒 / 0.50秒 |
| **全 50 ベンチマーク合計** | **50本** | **120.7分** | **325** | **100.0%** | **0 / 0 / 0 / 0** | **93.4%** | **0.45秒 / 0.50秒** |
| フル尺 BWF 公式試合（2026 世界選手権 WD） | 1本 | 44.2分 | 71 pt | **100.0%** | 0 / 0 / 0 / 0 | 72.3% 削減 | — |

- **実 CLI 出力速度**（新規多画角 8 本・計 24 分・CoreML + 720p 再エンコード込み）：**平均 7.48 倍速**（6.06×〜11.86×）、**最大 A/V 同期誤差 0.0003 秒**。

---

## その他の収録ツール

### MatchSplit（長尺練習動画 → 試合ごとの自動分割 / P30F）

凍結構成 **P30F** により、長尺の練習動画から試合（ゲーム）境界を検出してクリップを切り出します（`models/yolov8n.onnx` と `opencv-python-headless` が必要）。

```bash
python -m pip install -e ".[matchsplit]"
matchsplit practice.mp4 --out output/
# -> output/boundaries.json, output/clips/game01_*.mp4 ...
```

- 300 秒ブロック単位で `.work/` にキャッシュし中断再開が可能。既定は無劣化 stream copy（`--reencode` でフレーム精度切り出し）。
- Google Colab GPU 実行用ノートブックは [notebooks/colab_split.ipynb](notebooks/colab_split.ipynb)、設計・検証履歴は [docs/evaluation.md](docs/evaluation.md) を参照してください。

### 半自動・目視レビューツール（ML なし）

FFmpeg と NumPy のみでサムネイル一覧レビュー HTML の生成および `segments.csv` からの無劣化切り出しを行えます。

```bash
python3 tools/make_review.py practice.mp4 --out review/
python3 tools/split_matches.py cut practice.mp4 --segments segments.csv --out clips/
```

---

## ディレクトリ構成

```text
badminton-match-splitter/
├── rallycut/                  # ラリー単位の休憩カット CLI (`rallycut` / `python -m rallycut`)
│   ├── __main__.py            # CLI エントリーポイント・進捗表示
│   ├── audio.py               # 4帯域オンセット音響特徴
│   ├── boundary.py            # 方向性境界トリミング・固定座席/着席/歩行/前屈マスク
│   ├── detect.py              # 姿勢+音響+3D奥行速度によるラリー区間検出
│   ├── media.py               # FFprobe メタデータ取得・FFmpeg 結合レンダリング
│   ├── pose.py                # YOLOv8n-pose (ONNX / CoreML) 姿勢推定
│   └── scenes.py              # マルチカメラ主画角推定・リプレイ/モップ除外
├── matchsplit/                # 試合単位の全自動分割 CLI (`matchsplit`, P30F)
├── tools/                     # 軽量ユーティリティ（ML なし・目視レビュー補助）
├── notebooks/                 # Google Colab 実行ノートブック
├── data/                      # カメラ幾何設定・試合境界正解データ
├── docs/                      # ユーザー・セットアップ・評価ドキュメント
│   ├── rallycut.md            # RallyCut 詳細ガイド・CLI オプション・RC16 性能評価
│   ├── setup.md               # macOS (mise + uv) 環境構築手順
│   └── evaluation.md          # matchsplit 設計・検証履歴 (v1–v34)
├── research/                  # RallyCut ベンチマーク集計・進捗記録 (RC01–RC16)
├── tests/                     # ユニットテスト・結合テスト (34 テスト)
├── .github/                   # GitHub Actions CI・Issue / PR テンプレート
├── pyproject.toml             # パッケージ・CLI エントリーポイント定義
└── requirements-rallycut.txt  # RallyCut 最小依存リスト
```

---

## テスト

```bash
python -m unittest discover -s tests -v
```

---

## コントリビューション・セキュリティ

- バグ報告や改善提案は [CONTRIBUTING.md](CONTRIBUTING.md) および [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) をご確認ください。
- セキュリティに関する報告は [SECURITY.md](SECURITY.md)、変更履歴は [CHANGELOG.md](CHANGELOG.md) を参照してください。

---

## ライセンス・サードパーティ表記

- 本リポジトリのソースコードは [MIT License](LICENSE) のもとで公開されています。
- `rallycut` は実行時に [Xenova/yolov8n-pose (ONNX)](https://huggingface.co/Xenova/yolov8n-pose) の学習済み重みを自動取得します（リポジトリ本体には同梱していません）。モデル重みを同梱して再配布する場合は、Ultralytics YOLOv8 のライセンス条件（AGPL-3.0 / 商用ライセンス）をご確認ください。
