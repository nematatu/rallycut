# badminton-match-splitter

[![CI](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml/badge.svg)](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](../LICENSE)

[English](../README.md) | 日本語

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

> macOS（`mise` + `uv`）の詳細手順とトラブルシューティングは [setup.md](setup.md) を参照してください。

### 3. 実行

```bash
rallycut match.mp4               # 既定は英語表示
rallycut match.mp4 --lang ja     # 日本語表示で実行
# または
python -m rallycut match.mp4 --lang ja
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
rallycut match.mov -o edited.mp4              # 出力ファイル名を指定
rallycut match.mp4 --in-place                 # 元ファイルを一時ファイル経由で安全に上書き
rallycut match.mp4 --analyze-only             # 動画出力せず JSON のみ高速生成
rallycut match.mp4 --before 1.2 --after 0.8   # ラリー前後の余白秒数を調整
rallycut match.mp4 --no-overwrite             # 既存ファイルの上書きを禁止
rallycut match.mp4 --lang ja                  # CLI 表示を日本語に切替（既定: en）
rallycut match.mp4 --quiet                    # 進捗表示を抑制（スクリプト向け）
```

全オプション・アルゴリズム詳細・RC16 ベンチマークは [rallycut.md](rallycut.md)、研究記録は [research/PROGRESS.md](../research/PROGRESS.md) を参照してください。
