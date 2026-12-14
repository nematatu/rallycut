# badminton-match-splitter 環境構築

macOS（Apple Silicon / ARM64）での RallyCut の環境構築・実行手順。

## 1. 前提環境

- mise がインストール済みであること
- リポジトリを取得済みであること

### 動作確認済みバージョン

| ツール | バージョン |
|---|---|
| mise | 2026.10.19 |
| Python（mise） | 3.12.16 |
| Python（仮想環境） | 3.12.13 |
| uv | 0.11.17 |
| onnxruntime | 1.32.0 |

## 2. 環境構築

リポジトリのルートディレクトリで実行する。

### Python・uv の設定

```bash
mise use python@3.12
mise use -g uv@0.11.17
```

### 仮想環境の作成

```bash
uv venv --python 3.12
```

### 仮想環境の有効化

```bash
source .venv/bin/activate
```

### 依存パッケージのインストール

```bash
uv pip install -r requirements-rallycut.txt
```

## 3. 実行

```bash
uv run python -m rallycut match.mp4
```

`match.mp4` は解析対象の動画ファイルに置き換える。

## 4. 次回以降の実行

環境構築済みの場合は、以下のコマンドのみ実行する。

```bash
source .venv/bin/activate
uv run python -m rallycut match.mp4
```

仮想環境を終了する場合：

```bash
deactivate
```

## 5. トラブルシューティング

### Python 3.15 で onnxruntime をインストールできない

```text
ERROR: No matching distribution found for onnxruntime<2,>=1.18
```

Python 3.15.2 ではインストールに失敗したため、Python 3.12 を使用する。

仮想環境を作成するだけでは Python のバージョンは変更されないため、作成時に明示的に指定する。

```bash
uv venv --python 3.12
```

### uv が起動できない

```text
mise ERROR No version is set for shim: uv
```

mise で uv のバージョンを設定する。

```bash
mise use -g uv@0.11.17
```

### uv@latest のインストールに失敗する

```text
GitHub artifact attestations verification failed
TUF repository load failed
```

uv 0.13.14 では署名検証エラーが発生したため、動作確認済みの 0.11.17 を使用する。

```bash
mise use -g uv@0.11.17
```

## 6. Git 管理

`.gitignore` に以下を追加し、仮想環境を管理対象から除外する。

```gitignore
.venv/
```

## 7. 参考資料

- [mise](https://mise.jdx.dev/cli/use.html)
- [uv — 仮想環境](https://docs.astral.sh/uv/pip/environments/)
- [uv — パッケージ管理](https://docs.astral.sh/uv/pip/packages/)
- [ONNX Runtime — PyPI](https://pypi.org/project/onnxruntime/)

---

2026年12月14日：macOS (Apple Silicon / CoreML) にて RC16 の依存パッケージ導入・動画解析・結合エンコード（平均 7.48 倍速）まで動作確認済み。
