#!/usr/bin/env python3
"""v6: ゲーム境界 = 「長いプレー停止」×「停止前後で手前選手が入れ替わった(コートチェンジ)」.

前回(v3-v5)の失敗: 「選手が集まる」瞬間はラリー間にも毎回起きるので境界にならない。
v6の考え方:
 - ゲーム終了とラリー間の違いは (a) 停止の長さ と (b) ゲーム終了特有のコートチェンジ。
 - 11点インターバルは (a) を満たしうるが、G1/G2 ではコートチェンジしないので (b) で落とす。
   (G3 の 11点インターバルはコートチェンジするので原理的に混同する。そこは正直に FP として数える)
 - 手前選手の同定は、最大の検出ボックス (最寄りコートの選手) の平均RGB明度で近似する
   (白シャツ vs 濃色ユニフォーム)。スコア表示・OCR は使わない。

入力: auto_split.py が出した runs/<run>/detections.json と元動画 (動き量用)。
出力: 予測境界の一覧と、ground_truth.json に対する precision/recall (±30秒)。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_review import per_second_signals, duration_of


def near_player_brightness(detections, fps=0.5):
    """サンプル時刻ごとに、最大ボックス検出の平均RGB明度を返す dict[t]=brightness."""
    by_frame = {}
    for d in detections:
        by_frame.setdefault(d["frame"], []).append(d)
    out = {}
    for f, ds in by_frame.items():
        ds = [d for d in ds if (d["box"][2]-d["box"][0]) * (d["box"][3]-d["box"][1]) > 1200]
        if not ds:
            continue
        big = max(ds, key=lambda d: (d["box"][2]-d["box"][0]) * (d["box"][3]-d["box"][1]))
        out[f / fps] = float(np.mean(big["rgb"]))
    return out


def median_brightness(series, t0, t1):
    vals = [v for t, v in series.items() if t0 <= t <= t1]
    return float(np.median(vals)) if len(vals) >= 3 else None


def find_breaks(motion, min_len=12, merge_gap=6):
    """低モーション区間 (プレー停止) を列挙。(start, end) のリスト。"""
    thr = float(np.percentile(motion, 40))
    inactive = motion < thr
    runs, s = [], None
    for i, a in enumerate(inactive):
        if a and s is None:
            s = i
        elif not a and s is not None:
            runs.append([s, i]); s = None
    if s is not None:
        runs.append([s, len(inactive)])
    # 短いギャップ (カメラ移動のスパイク等) を挟んだ run を結合
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged if b - a >= min_len], thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--detections", required=True)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--bright-thr", type=float, default=115)
    ap.add_argument("--mode", choices=["abs", "rel"], default="abs")
    ap.add_argument("--delta", type=float, default=25)
    ap.add_argument("--anchor", choices=["start", "end"], default="start")
    args = ap.parse_args()

    dur = duration_of(args.video)
    motion, _audio = per_second_signals(args.video, dur)
    detections = json.loads(Path(args.detections).read_text())
    bright = near_player_brightness(detections)

    breaks, thr = find_breaks(motion)
    print(f"duration {dur:.0f}s  motion_thr {thr:.2f}  停止区間 {len(breaks)}件")
    preds = []
    for a, b in breaks:
        if a < 45 or dur - b < 60:
            tag = "対象外(端)"
            print(f"  break {a:4d}-{b:4d}s ({b-a:3d}s) {tag}")
            continue
        before = median_brightness(bright, a - 45, a - 5)
        after = median_brightness(bright, b + 5, b + 45)
        if before is None or after is None:
            tag = "判定不能(検出不足)"
            print(f"  break {a:4d}-{b:4d}s ({b-a:3d}s) {tag} before={before} after={after}")
            continue
        if args.mode == "abs":
            flip = (before > args.bright_thr) != (after > args.bright_thr)
        else:  # relative: 明度の大きな変化が持続するか
            after2 = median_brightness(bright, b + 45, b + 90)
            flip = (abs(after - before) >= args.delta and after2 is not None
                    and abs(after2 - before) >= args.delta * 0.7
                    and (after2 - before) * (after - before) > 0)
        tag = "★境界(コートチェンジ)" if flip else "停止のみ(チェンジなし)"
        print(f"  break {a:4d}-{b:4d}s ({b-a:3d}s) before明度{before:6.1f} after明度{after:6.1f} {tag}")
        if flip:
            preds.append(b if args.anchor == "end" else a)
    print(f"予測境界: {preds}")

    if args.gt:
        gt = json.loads(Path(args.gt).read_text())["boundaries_game_end"]
        tol = 30
        hit_gt = set(); fp = []
        for p in preds:
            m = [g for g in gt if abs(p - g) <= tol]
            if m:
                hit_gt.add(m[0])
            else:
                fp.append(p)
        tp = len(hit_gt)
        print(f"\nGT {gt}  許容 ±{tol}s")
        print(f"TP {tp} / GT {len(gt)}  -> recall {tp/len(gt):.2f}")
        print(f"予測 {len(preds)}件中 FP {len(fp)}件 {fp} -> precision {tp/len(preds) if preds else 0:.2f}")


if __name__ == "__main__":
    main()
