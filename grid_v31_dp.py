#!/usr/bin/env python3
"""v31 DP プロトタイプ: gated 動画 (li_level 0 かつ under60>=0.5) では
貪欲カスケードをやめ、クラスタ集合上の動的計画法で区間分割を選ぶ。

ノード = クラスタ (受理位置 pred_u = gap>=40s メンバーの最遅 pred、
なければ最遅メンバー pred)。区間スコアはゲーム形状のソフト窓:
  dur in [400, dur_hi] かつ cnt_u in [12, 90] で 0、それ以外は二次ペナルティ。
境界ボーナス = gap_bonus * min(maxgap gap_len, 300)、境界コスト -λ。
末尾区間 (最終境界→動画末端) は dur 上限なしの緩和窓 (部分ゲームのため)。
同点は先行ノード優先 (厳密 > 比較 + pred 昇順の走査)。
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30
from segment_v8 import evaluate
from diag_v31b import setup
from grid_v31 import setup31, VIDEOS14


def node_pred(cl):
    ms = cl['members']
    qual = [c for c in ms if c.get('gap_len', 0) is not None
            and c['gap_len'] >= 40.0]
    pool = qual if qual else ms
    return max(float(c['pred']) for c in pool)


def seg_score(dur, cnt, dur_hi, tail=False):
    if tail:
        ds = 0.0 if dur >= 300 else -((300.0 - dur) / 300.0) ** 2
    elif dur < 400:
        ds = -((400.0 - dur) / 300.0) ** 2
    elif dur > dur_hi:
        ds = -((dur - dur_hi) / 300.0) ** 2
    else:
        ds = 0.0
    if cnt < 12:
        cs = -((12 - cnt) / 8.0) ** 2
    elif cnt > 90:
        cs = -((cnt - 90) / 10.0) ** 2
    else:
        cs = 0.0
    return ds + cs


def dp_segment(st, lam, dur_hi, gap_bonus):
    clusters = st['clusters']
    starts_u = st['starts_u']
    dur = st['dur']
    nodes = []
    for cl in clusters:
        nodes.append(dict(pred=node_pred(cl),
                          gap=float(cl['maxgap']['gap_len']),
                          cl=cl))
    nodes.sort(key=lambda n: n['pred'])
    # START/END ノード
    alln = [dict(pred=0.0, gap=0.0, cl=None)] + nodes \
        + [dict(pred=float(dur), gap=0.0, cl=None)]
    n = len(alln)
    preds = [a['pred'] for a in alln]
    starts_u = np.asarray(starts_u)

    def cnt_between(i, j):
        a, b = preds[i], preds[j]
        return int(((starts_u >= a) & (starts_u < b)).sum())

    NEG = -1e18
    dp = [NEG] * n
    bk = [-1] * n
    dp[0] = 0.0
    for j in range(1, n - 1):  # END は別扱い
        for i in range(j):
            if dp[i] == NEG:
                continue
            s = seg_score(preds[j] - preds[i], cnt_between(i, j), dur_hi)
            bonus = gap_bonus * min(alln[j]['gap'], 300.0)
            v = dp[i] + s + bonus - lam
            if v > dp[j]:
                dp[j] = v
                bk[j] = i
    # END: 末尾区間は緩和窓、境界ボーナス/λなし
    best, best_i = NEG, -1
    for i in range(n - 1):
        if dp[i] == NEG:
            continue
        s = seg_score(preds[-1] - preds[i], cnt_between(i, n - 1),
                      dur_hi, tail=True)
        v = dp[i] + s
        if v > best:
            best, best_i = v, i
    # バックトラック (END の前任から)
    chosen = []
    i = best_i
    while i > 0:
        chosen.append(alln[i]['pred'])
        i = bk[i]
    chosen.reverse()
    return chosen, best


def run_dp_video(name, p, lam, dur_hi, gap_bonus):
    st = setup31(name, p, merge=True)
    chosen, score = dp_segment(st, lam, dur_hi, gap_bonus)
    tp, fps, hit, prec, rec = evaluate(
        [(t, None, 'dp') for t in chosen], st['bounds'])
    return dict(video=name, tp=tp, fp=len(fps), prec=prec, rec=rec,
                gt=list(st['bounds']),
                preds=[round(t, 1) for t in chosen], score=round(score, 2))


def main():
    p = dict(P30.P30F)
    gated = ['court1', 'dutch1']
    print('== DP grid (merge=True, gated videos only) ==')
    results = {}
    for lam in (0.5, 1.0):
        for dur_hi in (1600, 2000):
            for gap_bonus in (0.0, 0.001):
                tag = f"lam={lam} dur_hi={dur_hi} gapb={gap_bonus}"
                rows = [run_dp_video(v, p, lam, dur_hi, gap_bonus)
                        for v in gated]
                tp = sum(r['tp'] for r in rows)
                fp = sum(r['fp'] for r in rows)
                ngt = sum(len(r['gt']) for r in rows)
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / ngt if ngt else 0.0
                print(f"[{tag}] gated2 P {prec:.2f}/R {rec:.2f} "
                      f"(TP{tp}/FP{fp}/GT{ngt})")
                for r in rows:
                    print(f"   {r['video']}: TP{r['tp']}/FP{r['fp']} "
                          f"preds={r['preds']} score={r['score']}")
                results[tag] = rows
    (ROOT / 'runs/v31/grid_dp_v31.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    print('saved runs/v31/grid_dp_v31.json')


if __name__ == '__main__':
    main()
