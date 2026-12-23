<div align="center">

# 🏸 RallyCut

**バドミントン試合動画の休憩・空き時間を自動カットし、ラリー中だけを 1 本の MP4 に結合。**  
完全ローカル · PyTorch 不要（約 13 MB ONNX） · Apple Silicon CoreML & CPU 対応

[![CI](https://github.com/nematatu/rallycut/actions/workflows/ci.yml/badge.svg)](https://github.com/nematatu/rallycut/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/rallycut.svg)](https://pypi.org/project/rallycut/)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981.svg)](../LICENSE)

[English](../README.md) · **日本語** · [詳細ガイド](guide.md) · [macOS 環境構築](setup.md) · [ベンチマーク](#-ベンチマークrc17)

<br />

<img src="assets/hero.gif" alt="RallyCut がラリー間の空き時間を自動カットし、アクティブなラリーだけを繋ぎ合わせるアニメーション" width="100%" />

</div>

---

## 🎬 CLI 実行デモ

コマンド 1 行で歩行・シャトル拾い・モップ掛け・リプレイ・インターバルを除去し、音声同期された純ラリー MP4 を出力します：

<p align="center">
  <img src="assets/cli-demo.gif" alt="ターミナルで rallycut match.mp4 を実行し、進捗バー完了後に純ラリー動画 match.rallies.mp4 が出力・再生されるデモ" width="100%" />
</p>

---

## ✨ なぜ RallyCut なのか？（既存ツールとの差別化）

世の中のバドミントン自動カットツールは、有料／iOS 専用・クラウド送信が必要だったり、シャトル追跡が画質低下で破綻したり、数 GB の PyTorch＋GPU 環境を要求するものが大半です。**RallyCut はそれらとは異なる設計を採っています：**

- 🪶 **超軽量・PyTorch 不要（モデル約 13 MB）**：依存は `numpy`・`onnxruntime`・`ffmpeg` のみ。数秒で導入でき、CUDA GPU や数 GB の巨大モデルを必要としません。
- 👁️ **シャトルが映らなくても動く**：壊れやすいシャトル追跡に依存せず、**5 Hz の選手姿勢＋4 帯域打球音＋画角クラスタ**で判定するため、低画質スマホ映像・逆光・高所バルコニー・夜間屋外でも安定します。
- 🧹 **実戦のノイズに強い**：着席審判／コーチ／観客の自動マスク、90 度前屈のシャトル拾い・モップ掛け除外、隣接コートの強騒音減衰、BWF 放送のリプレイ・インターバル除外を標準装備。
- 🔒 **完全ローカル・無料・CLI 自動化対応**：動画は一切外部送信せず、Apple Silicon（CoreML）でエンコード込み **平均 7.48 倍速**（CPU 単体でも 2〜3 倍速）、音声同期誤差 **0.3 ms 以下**。

### 🆚 既存サービス・OSS との比較

| | **🏸 RallyCut** | 📱 商用アプリ・Web *(SportArc, Slice 等)* | 🎯 シャトル追跡系 OSS *(TrackNet 系)* | 🧠 重量級動画モデル系 OSS *(PyTorch / V-JEPA 系)* |
|---|---|---|---|---|
| **料金・ライセンス** | ✅ 無料 / MIT OSS | ❌ 有料 / クローズド | ✅ 無料 / OSS | ✅ 無料 / OSS |
| **完全ローカル・OS 対応** | ✅ macOS / Linux / Win | ⚠️ iOS 専用 or クラウド送信 | ✅ ローカル | ✅ ローカル |
| **依存・モデルサイズ** | ✅ **約 13 MB ONNX** *(PyTorch 不要)* | — | ❌ PyTorch + 50〜200 MB | ❌ PyTorch + 1〜4 GB |
| **GPU なしでの速度** | ✅ **7.48× CoreML** / 2〜3× CPU | ✅ 端末 / クラウド | ❌ CPU では極めて低速 | ⚠️ GPU / 大容量メモリ前提 |
| **シャトルが見えない映像** | ✅ 姿勢＋音で安定検出 | ⚠️ 環境依存 | ❌ シャトル消失で破綻 | ✅ 映像特徴で対応 |
| **放送リプレイ・着席審判** | ✅ 自動マスク＆除外 | ⚠️ 固定撮影寄り | ❌ 手動クロップが必要な場合あり | ⚠️ 環境依存 |
| **CLI 一括処理・JSON 出力** | ✅ 標準対応 (`--analyze-only`) | ❌ GUI のみ | ⚠️ スクリプト化可 | ✅ CLI |

---

## ⚡ クイックスタート

**Python 3.11〜3.13** と **FFmpeg / ffprobe**（macOS: `brew install ffmpeg`）が必要です。

```bash
# PyPI から 1 行インストール（uv または pip）
uv tool install --python 3.12 rallycut
# または: pip install rallycut
# インストールせず試す場合: uvx --python 3.12 rallycut match.mp4 --lang ja

# 試合動画を自動カット
rallycut match.mp4 --lang ja
```

入力と同じフォルダに `match.rallies.mp4` と `match.rallies.json` が出力されます。

### 🛠️ よく使うオプション

```bash
rallycut match.mov -o edited.mp4              # 出力先を指定
rallycut match.mp4 --in-place                 # 元ファイルを安全に上書き
rallycut match.mp4 --analyze-only             # JSON だけ高速出力
rallycut match.mov --encoder h264_videotoolbox # 対応する Mac でハードウェア圧縮
rallycut match.mov --software-decode          # 入力動画を CPU でデコード
rallycut match.mov --tracks > tracks.json    # 固定カメラで選手位置と手前・奥を推定（実験機能）
rallycut match.mov --court > court.json      # 支柱とダブルスコートの外周を推定
rallycut match.mov --serves > serves.json    # 斜めから撮ったシングルスのサーブ側を自動拡大で推定（実験機能）
rallycut match.mov --score --serve-ml       # 判定保留の一部を既存の骨格データで補う（シングルス向け実験機能）
rallycut match.mov --score > score.json      # シングルス1ゲームの得点を推定（最終ラリーは保留）
rallycut serves.json --score --score-at 5 4 1 --skip-rally 6 > fixed.json  # 途中点を補正し誤検出を除外
rallycut match.mp4 --before 1.2 --after 0.8   # ラリー前後の余白秒数を調整
rallycut match.mp4 --lang ja                  # CLI 表示を日本語に切替（既定: en）
rallycut match.mp4 --quiet                    # 進捗バーを非表示
```

`--score` は前後のサーブ位置と動きが一致するときに保留を補います。画面端からの入場と推定して集計から外した番号は `auto_skipped_rallies` で確認できます。[判定と補正の方法](guide.md#サーブ側から得点を数える実験機能)

同じ動画で余白を調整する場合は `--project match.rallycut` を付けると、2回目から姿勢・音声解析を再利用できます。[解析データと正解ラベルの保存方法](guide.md#解析結果の再利用と正解データの記録)

既定のエンコーダーは `libx264` です。対応する Mac では `h264_videotoolbox` で書き出しが速くなる場合がありますが、ファイルサイズが大きくなることがあります。どちらもラリー検出と音声処理は同じです。

Apple Silicon では、対応する HEVC 動画の読み込み時に FFmpeg がハードウェアデコードを自動選択します。対象は長辺が 10 ビットで 1920 ピクセル以上、8 ビットで 3840 ピクセル以上の動画です。姿勢解析と書き出しの両方に適用され、出力の圧縮設定は変わりません。読み込みが遅い場合や失敗する場合は `--software-decode` を指定してください。

1920×1080・59.94/60fps・8ビットの対応HEVC動画では、休憩の割合が大きいときに書き出し時の映像の読み込みを省きます。解析、音声処理、libx264の圧縮設定は共通です。ラリーが続く動画や、読み出しに失敗した場合は従来どおり先頭から処理します。

<details>
<summary>💻 <code>pip</code> やソースからインストールする場合</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install rallycut
```

開発用にクローンする場合：

```bash
git clone https://github.com/nematatu/rallycut.git
cd rallycut
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

</details>

---

## 🎥 多画角・BWF 放送への対応

体育館三脚・手持ち斜め・観客付き高所バルコニー・審判が多い公式大会・夜間屋外・BWF マルチカメラ放送まで、コート内選手の姿勢を捉えつつ着席審判や観客を自動で除外します（ネット真横の極端な部分画角のみ例外）。

<p align="center">
  <img src="assets/multi-angle-showcase.jpg" alt="6種類の実写画角での選手姿勢推定と着席審判・観客の自動マスク" width="100%" />
</p>

---

## 📊 ベンチマーク（RC17）

個別動画ハードコードなし・**IoU ≥ 0.50** で **公開 63 動画（200.9 分・466 ラリー）** およびホールドアウト実写試合を検証：

| 評価セット | 動画数 | ラリー数 | 区間 F1 | 見逃し / 分割 / 誤結合 / 誤検出 | 休憩削除率 | 境界誤差中央値 (開始 / 終了) |
|---|---:|---:|---:|---:|---:|---:|
| 既存ベンチマーク群 | 30本 | 137 | **100.0%** | 0 / 0 / 0 / 0 | 95.3% | 0.40秒 / 0.50秒 |
| 新規多画角検証群（Wave 1〜3） | 20本 | 188 | **100.0%** | 0 / 0 / 0 / 0 | 91.5% | 0.45秒 / 0.50秒 |
| 追加 BWF 12大会群（Court 2/3含む） | 12本 | 70 | **100.0%** | 0 / 0 / 0 / 0 | 99.6% | 0.15秒 / 0.10秒 |
| **全 62 ベンチマーク合計** | **62本** | **395** | **100.0%** | **0 / 0 / 0 / 0** | **95.0%** | **0.35秒 / 0.40秒** |
| フル尺 BWF 世界選手権（44.2分） | 1本 | 71 pt | **100.0%** | 0 / 0 / 0 / 0 | 72.3% 削減 | — |

⚡ 実 CLI 出力速度（新規多画角 8 本・計 24 分・CoreML + 720p 再エンコード込み）：**平均 7.48 倍速**（6.06×〜11.86×）、**最大 A/V 同期誤差 0.0003 秒**。詳細は [guide.md](guide.md) を参照してください。
