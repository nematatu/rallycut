# コート検出の比較

リポジトリ直下で仮想環境を有効化し、比較対象の court.py を指定します。指定した両ファイルを Python で実行するので信頼できる版を使用してください。依存モジュールは作業ツリーのものを共用します。

```sh
mkdir -p runs/courts
git show v0.9.1:rallycut/court.py > runs/courts/baseline.py
python -m tools.bench_court runs/courts/manifest.json \
  runs/courts/baseline.py rallycut/court.py runs/courts/next.json --split dev
```

## 入力を固定する

動画、参照座標、出力はローカルの runs 以下に置きます。配布物に実映像は含みません。manifest.json は次の形式の配列です。例の座標は架空です。

```json
[{
  "id": "match1-01", "file": "clip.npy", "sha256": "画像のハッシュに置換",
  "venue": "gym-a", "source": "match1", "view": "gym-a-left",
  "angle": "oblique", "split": "dev", "reference": "visual",
  "points": [[0,0,120,500],[6.1,0,840,500],[6.1,13.4,680,160],[0,13.4,280,160]],
  "feet": [[220,280],[740,280]]
}]
```

次の例では冒頭最大7キーフレームのグレースケール中央値を固定します。動画を直接 file に指定しても同じ処理をします。edited 配下は除外します。画角が固定された16対9の抜粋を使用してください。

```python
import hashlib
from pathlib import Path
import numpy as np
from tools.bench_court import sample

frame = sample(Path("runs/courts/clip.mp4"))
np.save("runs/courts/clip.npy", frame)
print(hashlib.sha256(frame.tobytes()).hexdigest())
```

- 同一会場、同一録画、同一構図の各IDを分割間で共有できません。会場が不明で似た背景なら同じグループに寄せます。録画の別区間は同じ source にします。完全一致する入力は重複エラーになります。類似画像は目視で確認します。
- 調整には dev を使い、採用判断時だけ別会場の holdout を指定します。結果を見て調整に使った会場は以後開発用に移します。
- points は床上の横・縦位置（m）と画像の x・y（px）です。手前左を (0,0)、奥右を (6.1,13.4) とします。feet は左右の支柱の根元を画像左から指定します。960×540 の原点は左上です。各項目は2点以上分かる場合だけ記入します。片側だけの参照点では反対側の精度は分かりません。両方省略すると速度のみ測ります。
- 推定結果を見る前に参照点と出典 reference を固定します。目視の概算と人手で再確認した点は区別します。比較時は出力の manifest ハッシュ、split、threshold と環境を確認します。

## 結果の読み方

- summary の points は推定外周から射影した床の点、feet は直接検出した支柱の根元です。全体、角度、会場、参照点の出典別に集計します。
- hits / labeled は全参照点が指定距離以内だった割合です。未検出も失敗に含めます。既定の20pxは比較用の暫定値で、--threshold で変更できます。view_rate は構図ごとの割合を等しく平均します。
- valid は有効な出力数です。paired_px は両版が出力できた共通画像に限り、画像内の点の平均誤差を求め、画像間の中央値を取ります。個別の点の誤差と生の推定結果は rows に残ります。
- ウォームアップ後、各画像で順序を交互に入れ替え、既定で各版4回計測します。--repeats は正の偶数です。各画像の中央値から p50_ms と p95_ms を出します。対象は locate のみで、動画の読み込み、10秒後の再試行、全編の処理時間は含みません。
