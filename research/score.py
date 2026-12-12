"""Summarize a benchmark. Intervals must be ordered and disjoint."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def overlap(x, y):
    return max(0, min(x[1], y[1]) - max(x[0], y[0]))


def matched(truth, clips):
    # Ordered one-to-one matching, maximizing count at temporal IoU >= .50.
    prev = [0] * (len(clips) + 1)
    for x in truth:
        row = [0]
        for j, y in enumerate(clips):
            inter = overlap(x, y)
            union = max(x[1], y[1]) - min(x[0], y[0])
            row.append(max(row[-1], prev[j + 1], prev[j] + (2 * inter >= union)))
        prev = row
    return prev[-1]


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
    for sample in samples:
        name = sample["file"]
        rows = [x for x in runs if x["file"] == name]
        if any(x["intervals"] != rows[0]["intervals"] for x in rows):
            raise ValueError(f"Non-deterministic predictions for {name}")
        m = measure(sample["truth"], rows[0])
        m["elapsed"] = statistics.median(x["elapsed"] for x in rows)
        total.update(m)
        print(line(name, m))
    print(line("全体", total))
    print(
        "\n区間単位の F1", percent(2 * total["matched"], total["detected"] + total["n"])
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
