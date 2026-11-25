#!/usr/bin/env python3
"""v20 探索: 各 GT の ±90s に立つ候補を候補源ごとに数える。

候補源:
 - v16: runs/v16/<name>_cands.json (v16 ラリー + v15 同一性で生成)
 - v18: runs/v18/<name>_cands.json (v18 ブロック選出の同一性カバー)
 - J-direct: runs/v19/<name>_l1.npz の joint 信号から、分割 (min_piece)
   を経由せず、v18 構造ラリー内部の低 joint 区間 (lull) を直接抽出。
   v19 の J (runs/v19 cands) と比較する。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18
from v19_l1 import JOINT

W = 90.0


def direct_lulls(name, lo=None, dur_min=None):
    """v18 構造ラリー内部の低 joint 区間を直接抽出 (min_piece なし)。
    戻り値: [(lull_start, lull_end, host_rally)] (ラリーごとに最長のみ
    ではなく全て返す。dur_min 以上のもの)。"""
    lo = JOINT['joint_lo'] if lo is None else lo
    dur_min = JOINT['split_dur'] if dur_min is None else dur_min
    z = np.load(ROOT / 'runs' / 'v19' / f'{name}_l1.npz')
    times, joint = z['times'], z['joint']
    rallies = [tuple(map(float, r)) for r in z['rallies_f']]
    dt = float(np.median(np.diff(times)))
    out = []
    for a, b in rallies:
        ia = int(np.searchsorted(times, a))
        ib = int(np.searchsorted(times, b))
        if ib - ia < 3:
            continue
        low = joint[ia:ib] < lo
        spans, st = [], None
        for j, v in enumerate(low):
            if v and st is None:
                st = j
            elif not v and st is not None:
                spans.append((st, j)); st = None
        if st is not None:
            spans.append((st, len(low)))
        for s0, s1 in spans:
            if (s1 - s0) * dt >= dur_min:
                out.append((float(times[ia + s0]),
                            float(times[min(ia + s1, len(times) - 1)]),
                            (a, b)))
    return out


def main():
    C18.inject()
    for name in C18.VIDEOS_ALL:
        c16 = json.loads((ROOT / f'runs/v16/{name}_cands.json').read_text())
        c18 = json.loads((ROOT / f'runs/v18/{name}_cands.json').read_text())
        c19 = json.loads((ROOT / f'runs/v19/{name}_cands.json').read_text())
        bounds = c16['gt']
        lulls = direct_lulls(name)
        lulls8 = [l for l in lulls if l[1] - l[0] >= 8.0]
        j19 = [c for c in c19['candidates'] if c['kind'] == 'J']
        print(f"== {name}: lull直接 {len(lulls)}件 (>=3s) / {len(lulls8)}件 (>=8s), "
              f"v19 J {len(j19)}件")
        for g in bounds:
            near16 = [c for c in c16['candidates'] if abs(c['pred'] - g) <= W]
            near18 = [c for c in c18['candidates'] if abs(c['pred'] - g) <= W]
            # v18 のうち v16 候補の ±90s に無いもの (= 存在確認で新規に立つ)
            new18 = [c for c in near18
                     if all(abs(c['pred'] - o['pred']) > W
                            for o in c16['candidates'])]
            near_lull = [l for l in lulls if abs(l[0] - g) <= W]
            near_lull8 = [l for l in lulls8 if abs(l[0] - g) <= W]
            near_j19 = [c for c in j19 if abs(c['pred'] - g) <= W]
            print(f"  GT {g:5d}: v16 {len(near16)}件 "
                  f"({','.join(c['kind'] + '@' + str(int(c['pred'])) for c in near16[:6])})")
            print(f"          v18新規 {len(new18)}件 "
                  f"({','.join(c['kind'] + '@' + str(int(c['pred'])) for c in new18[:6])})")
            print(f"          lull直接 {len(near_lull)}件 "
                  f"({','.join(str(int(l[0])) + '(' + format(l[1] - l[0], '.0f') + 's)' for l in near_lull[:6])}) "
                  f">=8s {len(near_lull8)}件, v19J {len(near_j19)}件")


if __name__ == '__main__':
    main()
