#!/usr/bin/env python3
"""pipeline_v31.py — v31 (P31F).

診断の結論 (runs/v31/counterfactuals_v31.json, runs/v31/grid_dp_v31.json,
runs/v31/calibration_v31.json; 詳細は EVALUATION.md の v31 節):
  dutch1 の崩壊の真因は選択器の閾値ではなく、L1 フィルタによる
  ラリー破壊 (GT 区間 3487→4300 は base 53 本→union 6 本) と
  同一性クラスタの全面崩壊 (purity 0.11) であり、turn/swapC/gap/cnt/
  contra/under60 のいずれも真の境界と 11点インターバルを分離できない。
  試した修正はすべて測定で悪化したため、P31F の選択器は P30F と
  ビット同一である。v31 が実際に変えるのは較正ガードのみ。
  DP セグメンテーションと候補マージは実装済みだが既定 OFF
  (測定で悪化: DP は gated2動画で TP1/FP7、マージは 14動画で
  TP56/FP23)。将来の研究用に残す。

P31F = P30F (同一パラメータ)。select31() の既定経路は
pipeline_v30.select() への完全委譲であり、14動画の P/R は
P30F (TP58/FP20, P 0.74/R 0.69) とビット同一であることを検証済み。
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30

P31F = dict(P30.P30F)
"""P31F は P30F と同一。パラメータ変更は測定で全て悪化したため行わない。"""

# ---------------------------------------------------------------- 較正ガード
CAL_MIN_H_TOL = 10   # |Δmin_h| >= 10 で警告
CAL_Y2_TOL = 15      # |Δy2_min| >= 15 で警告


def calibration_check(calibrated, registered):
    """較正値 (自動) と登録値 (人手測定) を比較する。

    14動画の実測 (runs/v31/calibration_v31.json): ルール登録の 7動画は
    Δ=0、人手登録の 5動画は min_h 誤差 -36..-8、y2_min 誤差 +21..-86。
    乖離が大きい場合は較正式がその動画の検出分布に合っていない
    (pool2 ではこの乖離で GT453 を見逃した)。
    戻り値: (ok, messages) — ok=False は警告あり (中止はしない)。
    """
    msgs = []
    dh = int(registered['min_h']) - int(calibrated['min_h'])
    dy = int(registered['y2_min']) - int(calibrated['y2_min'])
    if abs(dh) >= CAL_MIN_H_TOL:
        msgs.append(f'CALIBRATION WARNING: min_h 乖離 Δ={dh} '
                    f'(較正 {calibrated["min_h"]} vs 登録 '
                    f'{registered["min_h"]}) — 較正式がこの動画に合わない '
                    f'可能性。登録値の使用を検討すること。')
    if abs(dy) >= CAL_Y2_TOL:
        msgs.append(f'CALIBRATION WARNING: y2_min 乖離 Δ={dy} '
                    f'(較正 {calibrated["y2_min"]} vs 登録 '
                    f'{registered["y2_min"]}) — 較正式がこの動画に合わない '
                    f'可能性。登録値の使用を検討すること。')
    return (not msgs), msgs


REGISTERED_GLOBS = [
    'runs/colab/{name}_registered_config.json',
    'runs/v30/{name}_config.json',
    'runs/v31/{name}_config.json',
]


def find_registered_config(name):
    """登録 config (人手測定) があればそのパスを返す。なければ None。"""
    for pat in REGISTERED_GLOBS:
        p = ROOT / pat.format(name=name)
        if p.exists():
            return p
    return None


# ------------------------------------------------------- iddead ゲート (診断用)
def gate_info(name):
    """同一性死ゲートの判定材料を返す (診断・将来用。P31F の挙動は変えない)。

    G1 = li_level==0 かつ under60>=0.5: dutch1 と court1 に発火。
    G4 = under60>=0.6: dutch1 のみに発火。
    """
    from diag_v31b import setup
    st = setup(name, dict(P30.P30F))
    rel = st['rel']
    li = st['li_level']
    under60 = st['under60']
    return dict(name=name, li_level=li, under60=under60,
                vtype=rel['types'], contra=rel['contra'],
                gate_g1=bool(li == 0 and under60 >= 0.5),
                gate_g4=bool(under60 >= 0.6))


# ------------------------------------------- DP セグメンテーション (既定 OFF)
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


def dp_segment(st, lam=0.5, dur_hi=1600, gap_bonus=0.001):
    """クラスタ集合上の DP 分割 (実験用)。グリッド結果は
    runs/v31/grid_dp_v31.json: 全設定で gated2動画 TP<=1/FP>=6 と
    貪欲カスケードより悪化するため既定では使わない。"""
    clusters = st['clusters']
    starts_u = np.asarray(st['starts_u'])
    dur = st['dur']
    nodes = [dict(pred=node_pred(cl), gap=float(cl['maxgap']['gap_len']),
                  cl=cl) for cl in clusters]
    nodes.sort(key=lambda n: n['pred'])
    alln = [dict(pred=0.0, gap=0.0, cl=None)] + nodes \
        + [dict(pred=float(dur), gap=0.0, cl=None)]
    n = len(alln)
    preds = [a['pred'] for a in alln]

    def cnt_between(i, j):
        a, b = preds[i], preds[j]
        return int(((starts_u >= a) & (starts_u < b)).sum())

    NEG = -1e18
    dp = [NEG] * n
    bk = [-1] * n
    dp[0] = 0.0
    for j in range(1, n - 1):
        for i in range(j):
            if dp[i] == NEG:
                continue
            s = seg_score(preds[j] - preds[i], cnt_between(i, j), dur_hi)
            v = dp[i] + s + gap_bonus * min(alln[j]['gap'], 300.0) - lam
            if v > dp[j]:
                dp[j] = v
                bk[j] = i
    best, best_i = NEG, -1
    for i in range(n - 1):
        if dp[i] == NEG:
            continue
        v = dp[i] + seg_score(preds[-1] - preds[i],
                              cnt_between(i, n - 1), dur_hi, tail=True)
        if v > best:
            best, best_i = v, i
    chosen = []
    i = best_i
    while i > 0:
        chosen.append(alln[i]['pred'])
        i = bk[i]
    chosen.reverse()
    return chosen, best


# ------------------------------------------------------------------ 選択器
def select31(name, p=None, dp_on=False, merge=False, verbose=True):
    """P31F 選択器。

    既定 (dp_on=False, merge=False): pipeline_v30.select() への完全委譲。
    dp_on=True: ゲート動画で DP を使う実験経路 (測定で悪化)。
    merge=True: v31 候補マージを使う実験経路 (測定で悪化)。
    """
    p = dict(P31F if p is None else p)
    if not dp_on and not merge:
        return P30.select(name, p, verbose=verbose)
    from diag_v31b import setup
    from grid_v31 import setup31
    from segment_v8 import evaluate
    st = setup31(name, p, merge=merge)
    if dp_on:
        chosen, score = dp_segment(st, p.get('dp_lam', 0.5),
                                   p.get('dp_dur_hi', 1600),
                                   p.get('dp_gap_bonus', 0.001))
        tp, fps, hit, prec, rec = evaluate(
            [(t, None, 'dp') for t in chosen], st['bounds'])
        return dict(video=name, tp=tp, fp=len(fps), prec=prec, rec=rec,
                    gt=st['bounds'],
                    preds=[dict(t=t, reason='dp') for t in chosen])
    return P30.select(name, p, verbose=verbose)


def run31(tag, p=None, videos=None, verbose=False, save=True):
    """開発評価ラッパー。P30.run と同一 (P31F 使用)。"""
    return P30.run(tag, p=dict(P31F if p is None else p),
                   videos=videos, verbose=verbose, save=save)


if __name__ == '__main__':
    import sys
    videos = ['pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
              'court2sf', 'court4', 'court4d2', 'court3d2', 'court5',
              'court5d2', 'ptcourt4', 'dutch1']
    res, (tp, fp, prec, rec) = run31('v31final', videos=videos,
                                     verbose=False, save=True)
    print(f'[v31final] 14動画: P {prec:.2f} / R {rec:.2f} '
          f'(TP{tp}/FP{fp}, GT84)')
    for r in res:
        print(f"  {r['video']:10s} TP{r['tp']}/FP{r['fp']}")
