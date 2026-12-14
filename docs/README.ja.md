<div align="center">

<img src="assets/hero.jpg" alt="RallyCut — バドミントン動画の自動ラリー抽出ツール" width="100%" />

# 🏸 badminton-match-splitter (`RallyCut`)

**バドミントンの試合動画から、休憩・歩行・リプレイを全自動でカットして「純粋なラリーだけの動画」を1コマンドで作るローカル CLI ツール。**

[![CI](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml/badge.svg)](https://github.com/nematatu/badminton-match-splitter/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981.svg)](../LICENSE)
[![Accuracy: 100% F1](https://img.shields.io/badge/benchmark%20F1-100.0%25%20(396%2F396)-10b981.svg)](#ベンチマーク結果)
[![Speed: 7.48x](https://img.shields.io/badge/speed-7.48x%20realtime-06b6d4.svg)](#ベンチマーク結果)

[English](../README.md) · **日本語** · [詳細ガイド](rallycut.md) · [macOS 環境構築](setup.md)

</div>

---

## ⚡ 実動作デモ（Before / After 比較）

バドミントンの試合動画は、**全体の 70〜95% がラリー以外の空き時間**（シャトル拾い・待機・モップ掛け・リプレイ・インターバル）です。**RallyCut** はそれらを全自動でカットし、音声ズレのない1本のMP4に結合します。

<p align="center">
  <img src="assets/demo.gif" alt="実動作比較 GIF：元動画がタオル休憩・クローズアップで止まっている間に、RallyCut出力は次のラリーへシームレスに進行" width="100%" />
</p>

<p align="center">
  <img src="assets/timeline-comparison.svg" alt="RallyCut 処理前後のタイムライン比較：44分15秒の試合が12分16秒の純粋なラリー映像に" width="100%" />
</p>

## 🎥 実際の多画角映像での動作例

体育館の背面三脚・手持ち斜め撮影・手前観客付きバルコニー・着席審判が多い公式大会・夜間屋外コート・BWF マルチカメラ放送まで、コート内選手の姿勢を捉えつつ着席審判や観客を自動で除外します。

<p align="center">
  <img src="assets/multi-angle-showcase.jpg" alt="6種類の実写画角でのライブ姿勢推定（緑）と着席審判・観客の自動マスク（黄点線）" width="100%" />
</p>

---

## ✨ 主な特長

| | 特長 | できること |
|---|---|---|
| 🎯 | **多画角・BWF 放送まで F1 100%** | 背面三脚・高所バルコニー・手持ち斜め・夜間屋外・騒音クラブ・BWF 公式マルチカメラ放送まで汎用対応。 |
| 🧹 | **非ラリー動作の賢い自動除外** | 着席審判／コーチ／観客、シャトル拾いの90度前屈、モップ掛け、コートチェンジ歩行、リプレイ・ウォームアップを自動除外。 |
| 🚀 | **高速・高同期レンダリング** | Apple Silicon（CoreML）でエンコード込み **平均 7.48 倍速**、A/V 同期誤差 **0.3 ms 以下**（FFmpeg 6〜9 互換）。 |
| 🔒 | **完全ローカル・プライバシー保護** | 動画は外部送信しません。初回のみ SHA-256 検証済みの軽量 ONNX モデル（約 13 MB）をローカルキャッシュ。 |

---

## 🚀 クイックスタート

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
```

### 3. 実行

```bash
rallycut match.mp4               # 既定は英語表示
rallycut match.mp4 --lang ja     # 日本語表示で実行
```

同じフォルダに `match.rallies.mp4` と `match.rallies.json` が生成され、全工程の進捗バー・処理倍率（`x`）・残り予測時間（ETA）がリアルタイムに表示されます。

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

### よく使うオプション

```bash
rallycut match.mov -o edited.mp4              # 出力ファイル名を指定
rallycut match.mp4 --in-place                 # 元ファイルを一時ファイル経由で安全に上書き
rallycut match.mp4 --analyze-only             # 動画出力せず JSON のみ高速生成
rallycut match.mp4 --before 1.2 --after 0.8   # ラリー前後の余白秒数を調整
rallycut match.mp4 --no-overwrite             # 既存ファイルの上書きを禁止
rallycut match.mp4 --lang ja                  # CLI 表示を日本語に切替（既定: en）
rallycut match.mp4 --quiet                    # 進捗表示を抑制（スクリプト向け）
```

---

## 📊 ベンチマーク結果

個別動画へのハードコードなし・厳格基準 **IoU ≥ 0.50** で **全 51 動画（164.9 分・396 ラリー）** を検証した結果です（ネット真横の極端な部分画角のみ例外）。

<p align="center">
  <img src="assets/benchmarks.svg" alt="RC16 ベンチマーク：全51動画 F1 100.0%、休憩削除率 93.4%、平均 7.48倍速" width="100%" />
</p>

全オプション・アルゴリズム詳細・表形式の内訳は [rallycut.md](rallycut.md)、研究記録（RC01〜RC16）は [research/PROGRESS.md](../research/PROGRESS.md) を参照してください。
