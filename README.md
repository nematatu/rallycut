# badminton-match-splitter

固定カメラで撮影したバドミントン動画から、**ラリー単位の休憩カット**（`rallycut`）および**試合（ゲーム）単位の自動分割**（`matchsplit`）を行うローカル処理ツール群です。

---

## ディレクトリ構成

```text
badminton-match-splitter/
├── rallycut/                  # ラリー単位の休憩カット CLI (`python -m rallycut`)
│   ├── __main__.py            # エントリーポイント
│   ├── audio.py               # 4帯域オンセット音響特徴
│   ├── detect.py              # 姿勢+音響によるラリー区間検出
│   ├── media.py               # FFmpeg/FFprobe 入出力・結合レンダリング
│   ├── pose.py                # YOLOv8n-pose (ONNX) 姿勢推定
│   └── scenes.py              # 画角切替・リプレイ検出
├── matchsplit/                # 試合（ゲーム）単位の全自動分割 CLI (`python -m matchsplit`, P30F)
│   ├── __main__.py            # エントリーポイント
│   ├── config.py              # 凍結パラメータ (P30F) ・幾何自己較正・較正ガード
│   ├── yolo.py                # YOLOv8n (ONNX, CPU/CUDA) チャンク検出
│   ├── tracking.py            # 2選手トラッキング・速度バースト・コートマスク
│   ├── identity.py            # 胴体 HSV 抽出・トラックレット・凝集クラスタリング・恒常ID
│   ├── rallies.py             # 同一性フィルタ L1 ラリー・共同活動信号・union ラリー
│   ├── features.py            # 候補生成 (R/S/Q/V/J)・swap・直接 HSV・区間ローカル同一性
│   ├── selector.py            # P30F 境界選択カスケード
│   └── media.py               # FFprobe メタデータ取得・FFmpeg クリップ切り出し
├── tools/                     # 軽量ユーティリティ（ML なし・目視レビュー補助）
│   ├── split_matches.py       # 動き+音量ベースの簡易分割 & segments.csv 切り出し
│   ├── make_review.py         # サムネイル列 + 色変化候補のレビュー HTML 生成
│   └── extract_review.py      # 一定間隔フレーム抽出・一覧シート作成
├── notebooks/
│   └── colab_split.ipynb      # Google Colab 実行用ノートブック (`matchsplit`)
├── data/
│   ├── configs/               # カメラ幾何の登録設定 (<video>.json)
│   └── ground_truth/          # 試合境界・ポイント終了の正解データ (<video>.json)
├── tests/                     # ユニットテスト・RallyCut 評価スクリプト
├── research/                  # RallyCut 性能測定データ・集計スクリプト・進捗記録
├── docs/                      # ドキュメント
│   ├── setup.md               # macOS (mise + uv) 環境構築手順
│   ├── rallycut.md            # RallyCut の詳細仕様・実測結果
│   └── evaluation.md          # matchsplit の設計・検証履歴 (v1–v34)
├── pyproject.toml             # パッケージ・依存定義
├── requirements-rallycut.txt  # RallyCut 最小依存リスト
└── mise.toml                  # Python ツールチェーン設定 (3.12)
```

> 過去の実験用バージョンファイルや実行ログ（`v1`–`v34`）は Git 履歴に保管し、作業ツリーには現行構成のみを置いています。

---

## クイックスタート

詳細な環境構築（macOS / mise + uv）は [docs/setup.md](docs/setup.md) を参照してください。

### 1. RallyCut（ラリー単位の休憩カット）

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rallycut.txt

python -m rallycut "試合.mp4"
# -> 試合.rallies.mp4, 試合.rallies.json
```

仕様・オプション・実測結果は [docs/rallycut.md](docs/rallycut.md)、追加 11 本のベンチマークは [research/README.md](research/README.md) と [research/PROGRESS.md](research/PROGRESS.md) を参照してください。

### 2. MatchSplit（長尺練習動画 → 試合ごとの全自動分割 / P30F）

凍結構成 **P30F**（開発 13 動画で P 0.76 / R 0.76）で境界を検出し、試合ごとのクリップを切り出します。`models/yolov8n.onnx` と `opencv-python-headless` が必要です。

```sh
python -m pip install -e ".[matchsplit]"
python -m matchsplit 練習.mp4 --out output/
# -> output/boundaries.json, output/clips/game01_*.mp4 ...
```

- 検出は 300 秒ブロック単位で `.work/` にキャッシュされ、中断しても続きから再開できます。
- 幾何パラメータ（`min_h` / `y2_min` / `y2_max`）は検出分布から自己較正します。登録済み設定を使う場合は `--config data/configs/<name>.json` を指定します。
- 既定の切り出しは無劣化の stream copy です。フレーム精度が必要な場合は `--reencode` を付けてください。
- Google Colab で GPU 実行する場合は [notebooks/colab_split.ipynb](notebooks/colab_split.ipynb) を使用します。
- 設計経緯と全検証記録は [docs/evaluation.md](docs/evaluation.md) を参照してください。

### 3. 半自動・目視レビューツール（ML なし）

画質が低い動画や手動で境界を微調整したい場合は `tools/` を利用します（依存は FFmpeg と NumPy のみ）。

```sh
# サムネイル列 + 境界候補のレビュー画面を作成
python3 tools/make_review.py 練習.mp4 --out review/
open review/review.html

# 編集した segments.csv に従って無劣化切り出し
python3 tools/split_matches.py cut 練習.mp4 --segments segments.csv --out clips/
```

---

## テスト・再集計

```sh
python -m unittest discover -s tests
python research/score.py research/batch1.json research/rc01-results.json research/batch2.json research/rc01-more.json
```
