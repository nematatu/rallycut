#!/usr/bin/env python3
"""v26 診断 (a): 候補ごとの li 証拠の質を全9動画で一覧する。

狙い: 全体 H で li が切れている動画 (court4d2 等) でも、境界近傍では
li 証拠が立っている候補がある。逆に、li を一律に開くとゲーム内
インターバル (court4d2 1581 付近) が局所的に game break と同型で
FP 化する。候補近傍の「局所健全度」を測る材料として、GT 近傍候補と
li-qual を満たす非 GT 候補の li_* 統計を並べる。
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
CDIR = ROOT / 'runs' / 'v24_sg60'
VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2')


def qual_strict(c, swap_thr=0.5):
    return (c.get('li_swap_cluster') is not None
            and c['li_swap_cluster'] >= swap_thr
            and c.get('li_n_matched', 0) >= 2
            and c.get('li_swap_sig') == 1.0
            and c.get('li_swap_play') is not None
            and c['li_swap_play'] >= 0.5)


def qual_ns(c, swap_thr=0.5):
    return (c.get('li_swap_cluster') is not None
            and c['li_swap_cluster'] >= swap_thr
            and c.get('li_n_matched', 0) >= 2
            and c.get('li_swap_sig') == 1.0
            and (c.get('li_swap_play') is None
                 or c['li_swap_play'] >= 0.5))


def fmt(c):
    f = lambda v, n=2: ('None' if v is None else f'{v:.{n}f}')
    return (f"{c['kind']}@{c['pred']:7.1f} gap{c['gap_len']:6.0f} "
            f"li[swapC {f(c.get('li_swap_cluster'))} "
            f"n{c.get('li_n_matched', 0)} "
            f"turn {f(c.get('li_turnover'))} "
            f"sig {c.get('li_swap_sig')} "
            f"marg {f(c.get('li_sig_margin'))} "
            f"play {f(c.get('li_swap_play'))} "
            f"npre {c.get('li_n_pre', 0)} npost {c.get('li_n_post', 0)} "
            f"seg {c.get('li_seg_pre')}->{c.get('li_seg_post')}] "
            f"glob[swapC {f(c.get('swap_cluster'))} n{c.get('n_matched', 0)} "
            f"sig {c.get('swap_sig')}]")


def main():
    for name in VIDEOS:
        cj = json.loads((CDIR / f'{name}_cands.json').read_text())
        cands, gt = cj['candidates'], cj['gt']
        n_li_ok = sum(1 for c in cands
                      if c.get('li_n_matched', 0) >= 2
                      and c.get('li_swap_sig') is not None)
        print(f"\n===== {name}: cands {len(cands)} "
              f"li証拠あり {n_li_ok} "
              f"({n_li_ok / max(len(cands), 1):.2f}) GT {gt}")
        print("-- GT 近傍 (±40s) で li qual を満たす候補 --")
        for g in gt:
            near = [c for c in cands if abs(c['pred'] - g) <= 40
                    and (qual_strict(c) or qual_ns(c))]
            for c in near:
                tag = 'strict' if qual_strict(c) else 'ns    '
                print(f"  GT{g} [{tag}] {fmt(c)}")
            if not near:
                near2 = [c for c in cands if abs(c['pred'] - g) <= 40
                         and c.get('li_swap_cluster') is not None]
                print(f"  GT{g} [qual なし] 近傍 li 候補 {len(near2)}")
                for c in near2[:3]:
                    print(f"      {fmt(c)}")
        print("-- GT から遠い (>60s) のに li qual を満たす候補 (FP リスク) --")
        far = [c for c in cands
               if all(abs(c['pred'] - g) > 60 for g in gt)
               and (qual_strict(c) or qual_ns(c))]
        for c in far:
            tag = 'strict' if qual_strict(c) else 'ns    '
            print(f"  [{tag}] {fmt(c)}")
        print(f"  (FP リスク候補 {len(far)} 件)")


if __name__ == '__main__':
    main()
