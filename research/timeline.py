"""Generate a self-contained comparison of annotations and predictions."""

import json
from html import escape
from pathlib import Path

from score import measure

ROOT = Path(__file__).resolve().parent
TITLE = {
    "2": "シングルス・短尺",
    "23": "シングルス・短尺",
    "25": "体育館・縦動画",
    "33": "ダブルス・短尺",
    "337": "ダブルス・短尺",
    "5": "低い視点・試合",
    "20": "長いラリーとリプレイ",
    "427": "体育館・高所から撮影",
    "423": "1440p・短尺",
    "425": "放送・リプレイあり",
    "426": "放送・リプレイあり",
}
HEADER = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RallyCut | 区間比較</title>
<style>
body{max-width:960px;margin:auto;padding:24px 4%;font:15px/1.6 system-ui,sans-serif;color:#142837;background:#f3f6f8;font-variant-numeric:tabular-nums}
header{padding:24px 0 18px}h1{margin:.3em 0;font-size:clamp(22px,4vw,32px)}
small{color:#516675}b{color:#136d67}summary,label{cursor:pointer}
section{background:white;padding:18px 22px;border-radius:12px;margin:14px 0;border:1px solid #dee7ed}
h2{font-size:17px;margin:0}p{margin:6px 0 12px}
.row{display:flex;align-items:center;gap:12px;font-size:13px;margin-top:5px}
.track{background:#edf1f3;flex:1;position:relative;height:16px}
span{position:absolute;top:0;bottom:0;background:#108276}span.auto{background:#3955ab}
span:hover{outline:2px solid #e67732}
details{margin-top:10px;color:#435c70;font-size:13px}#multi:checked~section.single{display:none}
</style><header><b>RallyCut　/　RC01　/　2026.12.12</b><h1>どこが残り、どこが欠けたか</h1>
各行の左端は0秒、右端は動画の末尾です。上段が目視の概算、下段が自動抽出です。欠落は目視区間のうち出力にない時間、余分は前後の余白も含む時間です。時間は秒単位です。</header>
<input type="checkbox" id="multi"><label for="multi"> 複数のラリーを含む動画だけ表示</label>"""


def render(sample, run):
    name = sample["file"]
    key = name.removeprefix("found").removesuffix(".mp4")
    truth = sample["truth"]
    m = measure(truth, run)
    duration = m["seconds"]
    clips = run["intervals"]
    print(f"""<section class="{"single" if len(truth) == 1 else "multiple"}">
    <h2>{TITLE[key]}　<small>{escape(name)}</small></h2>
    <small>{run["size"][0]}×{run["size"][1]} · {run["codec"]} · {"音声あり" if run["audio"] else "音声なし"} · {duration:.2f}秒 → 処理 {m["elapsed"]:.2f}秒（{duration / m["elapsed"]:.2f}倍速）</small>
    <p><b>完全保持 {m["complete"]}/{m["n"]}</b>　欠落 {m["play"] - m["covered"]:.2f}秒　余分 {m["kept"] - m["covered"]:.2f}秒</p>""")
    notes = []
    for label, intervals, style in [("目視", truth, "ref"), ("抽出", clips, "auto")]:
        print(f'<div class="row">{label}<div class="track">')
        for a, b in intervals:
            print(
                f'<span class="{style}" title="{a:g}–{b:g}秒" style="left:{100 * a / duration:.4f}%;width:{100 * (b - a) / duration:.4f}%"></span>'
            )
        print("</div></div>")
        notes.append(label + "　" + "　/　".join(f"{a:g}–{b:g}" for a, b in intervals))
    print(
        "<details><summary>時刻一覧</summary>"
        + "<br>".join(notes)
        + "</details></section>"
    )


if __name__ == "__main__":
    print(HEADER)
    for number, file in [(1, "rc01-results"), (2, "rc01-more")]:
        samples = json.loads((ROOT / f"batch{number}.json").read_text())
        runs = json.loads((ROOT / f"{file}.json").read_text())["runs"]
        for sample, run in zip(samples, runs, strict=True):
            if run["file"] != sample["file"]:
                raise ValueError(sample["file"])
            render(sample, run)
    print("</html>")
