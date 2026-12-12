> **追加11本の性能測定** は [研究レポート](research/README.md)、各段階の結果は [進捗記録](research/PROGRESS.md) を参照してください。

> **ラリー単位の休憩カット** は [RallyCut の使い方と検証結果](RALLYCUT.md) を参照してください。コマンドは `python -m rallycut 試合.mp4` です。

# バドミントン練習動画 → 試合ごと分割（MVP）

## Colab で使う（現行の本番経路・P30F）

凍結構成 **P30F**（`pipeline_v30`、開発 13 動画で P 0.76 / R 0.76）を、
動画を入れたら試合ごとのクリップが出てくる形で実行するノートブック
`colab_split.ipynb` と実行ラッパー `run_split.py` を用意した。

- ラッパー単体でも動く:
  `python run_split.py 動画.mp4 --out 出力先`
  → `出力先/boundaries.json` と `出力先/clips/*.mp4`（stream copy、
  `--reencode` で正確なカット）が出る。検出は 300 秒ブロック単位で
  保存され、中断しても再実行で続きから再開する。
- 幾何（min_h / y2_min / y2_max）は検出の百分位から開発動画と同一
  ルールで自己較正する。GT が要るのは評価時だけで、本番実行には
  不要（BANDS は評価専用統計のため空で注入）。
- **private repo のため Colab から直接開くことはできない。**
  ノートブックを Colab にアップロードして使う場合、本体ファイル
  一式の置き方は次のどれか（ノートブックのセル1 が自動で探す）:
  - A. リポジトリを clone してフォルダごと Google Drive に置く
    （`MyDrive/badminton-match-splitter/`、`testdata/` `runs/`
    `.venv/` は除いてよい）← おすすめ
  - B. Colab の作業フォルダにリポジトリを置き、セル1 の
    `REPO_DIR` にパスを書く
  - C. セル1 の `GITHUB_TOKEN` に Personal Access Token を入れて
    clone する（トークンはノートブックに保存しないこと）
- Colab では GPU ランタイム（Google AI Pro の premium GPU）を
  選ぶと検出が GPU で走る。CPU でも動くが時間がかかる。

## 全自動版（2026-11-23 追加・検証済み）

人間の確認を前提にしない全自動パイプライン。詳細な検証結果は `EVALUATION.md`。

```sh
.venv/bin/python auto_split.py 動画.webm --out runs/run1   # YOLO検出→detections.json
.venv/bin/python segment_v4.py runs/run1 動画.webm          # 境界検出＋タイトル＋切り出し
```

- 境界の主信号は人物セットではなく **spread（コート上の人の広がり）の低下**。
  試合間のターンアラウンドで全員が集まる瞬間を境界にする（目視検証で 4/4 件が本物の区切り）。
- 人物セット／色クラスタ方式（v1/v2）は検証の結果**失敗**（クラスタが 134–220 個に爆発）。
- タイトルは実名ではなく服装色ラベル（例：`black+olive_vs_white+teal`）。映像のみで実名は不可能。
- 代理動画（固定カメラ103分）での出力：9区間。見逃し・誤検出・組分け失敗が残る（`EVALUATION.md` 参照）。
- **v5（見逃し対策）**：`.venv/bin/python segment_v5.py runs/run1 動画.webm` — 15分以上の長区間だけ
  2fpsで再検出し、「選手がコートを出る（ndet≤3割合≥0.20）」または「深い集合（min_spread<0.20）」の
  episode を境界に追加する。代理動画では 9→10区間になり、27分区間に融合していた2試合が分離できた。
  音声（打球ピーク／無音）はこの動画では使えなかった。詳細は `EVALUATION.md` の v5 節。
- モデルは `models/yolov8n.onnx`（ONNXRuntime、torch 不要）。

1時間半の固定カメラ動画を、試合ごとに切り分けて「誰々対誰々」のタイトルで共有するための、ローカルで動く最小パイプライン。AIに動画を丸ごと渡さない。

## 仕組み

- **区切り検出はAIなし**：動き量（フレーム差分）＋音量を1秒ごとに測り、長い idle（コートが空く／立ち話）が続いた場所で切る。固定カメラにはカットがないので PySceneDetect / TransNetV2 は使わない。
- **名前付けはサムネイルだけ**：各候補から開始・中盤・終了の3枚を抜いて `review.html` に並べる。人はそれを見てタイトルを付ける。90分をVLMに渡す場合と比べて、見る画像は数十枚だけ。
- **切り出しは無劣化**：ffmpeg の stream copy。開始点は直前のキーフレームに寄る点だけ注意（数秒前倒しになることがある）。

## 推奨の使い方（画質が悪い動画向け・半自動）

```sh
python3 make_review.py 練習.mp4 --out review/
open review/review.html
```

60秒ごとのサムネイル列＋境界候補（前後60秒の色分布の変化で検出）＋動き・音量グラフが出る。サムネイルをタップして境界を付け外しし、タイトルを入力して `segments.csv` をダウンロードしたら、下の `cut` で切り出す。全自動で確定はさせない。

## 使い方（Mac）

```sh
brew install ffmpeg
pip install numpy   # これだけ。OpenCV・MLモデル不要
python3 split_matches.py analyze 練習.mp4 --out out/
open out/review.html   # サムネイルを見て、segments.csv の title 列を埋める
python3 split_matches.py cut 練習.mp4 --segments out/segments.csv --out out/clips/
```

`segments.csv` の `keep` を 0 にすると、その区間は切り出されない（基礎打ち・ノックなど）。

## 調整

- 休憩が短くて試合がくっつく → `--min-idle 45` のように小さくする
- 短い区切りが多すぎる → `--min-match 180` のように大きくする
- 境界が少しずれる → `segments.csv` の `start_sec` / `end_sec` を直接直す

## 次の段階（v2）

- YOLO + ByteTrack / BoT-SORT で「コート内に何人いるか」を判定に加える
- 全身の見た目で人物をクラスタリングし、1回名前を付ければ全クリップに反映
- ラリー単位に割る場合は TrackNetV3 + 打球音ピーク（研究用。試合単位には不要）

## テスト済み

合成動画（動きあり60秒→静止50秒→動きあり70秒、音声あり／なし）で、2本の試合候補を正しく検出し、無劣化切り出しまで確認済み。実動画での精度は撮影条件（隣コートの映り込み、全員同じシャツ等）による。
