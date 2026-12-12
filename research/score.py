"""Summarize a benchmark. Intervals must be ordered and disjoint."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def overlap(x, y):
    return max(0, min(x[1], y[1]) - max(x[0], y[0]))


def pairs(truth, clips):
    # Ordered one-to-one matching, maximizing count at temporal IoU >= .50.
    # Break ties by summed IoU. Retain a backpointer per cell.
    prev = [(0, 0.0)] * (len(clips) + 1)
    trace = []
    for x in truth:
        row = [(0, 0.0)]
        arrows = []
        for j, y in enumerate(clips):
            inter = overlap(x, y)
            union = max(x[1], y[1]) - min(x[0], y[0])
            choices = [(row[-1], "left"), (prev[j + 1], "up")]
            if 2 * inter >= union:
                choices.append(((prev[j][0] + 1, prev[j][1] + inter / union), "match"))
            best, direction = max(choices)
            row.append(best)
            arrows.append(direction)
        trace.append(arrows)
        prev = row
    i, j = len(truth), len(clips)
    while i and j:
        direction = trace[i - 1][j - 1]
        if direction == "match":
            yield truth[i - 1], clips[j - 1]
        if direction != "left":
            i -= 1
        if direction != "up":
            j -= 1


def matched(truth, clips):
    return sum(1 for _ in pairs(truth, clips))


def measure(truth, run):
    clips = run["intervals"]
    duration = run["duration"]
    for spans in [clips, truth]:
        last = 0
        for a, b in spans:
            if not last <= a < b <= duration + 0.001:
                raise ValueError((run["file"], a, b, duration))
            last = b
    play = sum(b - a for a, b in truth)
    covered = sum(overlap(x, y) for x in truth for y in clips)
    kept = sum(b - a for a, b in clips)
    return Counter(
        seconds=duration,
        elapsed=run["elapsed"],
        play=play,
        covered=covered,
        kept=kept,
        rest=duration - play,
        complete=sum(any(a <= x and y <= b for a, b in clips) for x, y in truth),
        n=len(truth),
        detected=len(clips),
        matched=matched(truth, clips),
        splits=sum(sum(overlap(x, y) > 0 for y in clips) > 1 for x in truth),
        joins=sum(sum(overlap(x, y) > 0 for x in truth) > 1 for y in clips),
        empty=sum(not any(overlap(x, y) > 0 for x in truth) for y in clips),
    )


def percent(num, den):
    return f"{100 * num / den:.1f}%" if den > 0.01 else "—"


def line(name, m):
    extra = m["kept"] - m["covered"]
    return " | ".join(
        [
            name,
            f"{m['seconds']:.2f}",
            f"{m['elapsed']:.2f}",
            f"{m['seconds'] / m['elapsed']:.2f}×",
            f"{m['complete']}/{m['n']}",
            f"{m['matched']}/{m['detected']}/{m['n']}",
            f"{m['play'] - m['covered']:.2f}",
            f"{extra:.2f}",
            percent(m["covered"], m["kept"]),
            percent(m["covered"], m["play"]),
            percent(m["rest"] - extra, m["rest"]),
            f"{m['splits']}/{m['joins']}/{m['empty']}",
        ]
    )


def report(samples, runs):
    if sorted(x["file"] for x in samples) != sorted({x["file"] for x in runs}):
        raise ValueError("Incomplete or mismatched results")
    print(
        "入力 | 尺秒 | 処理秒 | 速度 | 完全保持 | 一致/出力/正解 | 欠落秒 | 余分秒 | 時間適合率 | 時間再現率 | 休憩削除率 | 分割/結合/無関係"
    )
    print("---|" * 11 + "---")
    total = Counter()
    by_count = {}
    boundaries = []
    for sample in samples:
        name = sample["file"]
        rows = [x for x in runs if x["file"] == name]
        if any(x["intervals"] != rows[0]["intervals"] for x in rows):
            raise ValueError(f"Non-deterministic predictions for {name}")
        m = measure(sample["truth"], rows[0])
        m["elapsed"] = statistics.median(x["elapsed"] for x in rows)
        total.update(m)
        boundaries.extend(
            (abs(a - x), abs(b - y))
            for (a, b), (x, y) in pairs(sample["truth"], rows[0]["intervals"])
        )
        kind = "複数ラリー" if m["n"] > 1 else "単発" if m["n"] else "ラリーなし"
        by_count.setdefault(kind, Counter()).update(m)
        print(line(name, m))
    if len(by_count) > 1:
        for name, subtotal in by_count.items():
            print(line("小計・" + name, subtotal))
    print(line("全体", total))
    print(
        "\n区間単位の F1", percent(2 * total["matched"], total["detected"] + total["n"])
    )
    if boundaries:
        print("\n両端の誤差がそれぞれ許容範囲内に入る一致ペア数（全正解が分母）")
        for limit in (0.5, 1.0, 2.0):
            good = sum(max(a, b) <= limit + 1e-9 for a, b in boundaries)
            print(f"- ±{limit:g}秒以内 {good}/{total['n']}")
        starts, ends = zip(*boundaries, strict=True)
        print(
            f"\n一致した{len(starts)}区間の境界絶対誤差（平均）は開始{statistics.mean(starts):.2f}秒、終了{statistics.mean(ends):.2f}秒、中央値は開始{statistics.median(starts):.2f}秒、終了{statistics.median(ends):.2f}秒。"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "pairs", type=Path, nargs="+", help="manifest results [manifest results ...]"
    )
    args = p.parse_args()
    if len(args.pairs) % 2:
        p.error("Expected pairs")
    report(
        [x for path in args.pairs[::2] for x in json.loads(path.read_text())],
        [x for path in args.pairs[1::2] for x in json.loads(path.read_text())["runs"]],
    )
