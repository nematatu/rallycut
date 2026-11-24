#!/usr/bin/env python3
"""v24 グリッド: li 経路のスイッチと SEG_GAP の組み合わせを
7動画 (開発6 + court2sf、GT34) で評価する。"""
import sys, json, itertools
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v24 as P24M

OUT = ROOT / 'runs' / 'v24'


def eval_cfg(seg_gap, over, videos=P24M.VIDEOS):
    p = dict(P24M.P24F, **over)
    cdir = ROOT / 'runs' / f'v24_sg{seg_gap}'
    res = [P24M.select(n, p, verbose=False, cands_dir=cdir)
           for n in videos]
    tp, fp, prec, rec = P24M.combined(res)
    per = {r['video']: (r['tp'], r['fp']) for r in res}
    return tp, fp, prec, rec, per, res


def main():
    grids = []
    # 対照: li 全 OFF (P23F 再現のはず)
    grids.append(('ctrl_lioff_sg60', 60, dict()))
    # li 経路の基本組み合わせ
    for src in ('mg', 'qual'):
        grids.append((f'liswap_src{src}_sg60', 60,
                      dict(li_swap=True, li_turn_src=src)))
    grids.append(('limatch_mg_sg60', 60,
                  dict(li_match=True, li_veto_mode='mg')))
    grids.append(('limatch_sig_sg60', 60,
                  dict(li_match=True, li_veto_mode='sig')))
    grids.append(('limatch_off_sg60', 60,
                  dict(li_match=True, li_veto_mode='off')))
    for src in ('mg', 'qual'):
        for vm in ('mg', 'sig'):
            grids.append((f'both_src{src}_veto{vm}_sg60', 60,
                          dict(li_swap=True, li_match=True,
                               li_turn_src=src, li_veto_mode=vm)))
    # SEG_GAP の感度 (両経路 ON の代表構成)
    for gap in (45, 120):
        grids.append((f'both_srcmg_vetomg_sg{gap}', gap,
                      dict(li_swap=True, li_match=True,
                           li_turn_src='mg', li_veto_mode='mg')))
        grids.append((f'both_srcqual_vetosig_sg{gap}', gap,
                      dict(li_swap=True, li_match=True,
                           li_turn_src='qual', li_veto_mode='sig')))
    results = {}
    for tag, gap, over in grids:
        tp, fp, prec, rec, per, _ = eval_cfg(gap, over)
        results[tag] = dict(tp=tp, fp=fp, precision=prec, recall=rec,
                            per=per)
        print(f'{tag:34s} P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp}) '
              f'c2sf {per["court2sf"]}')
    (OUT / 'grid_v24.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    print('saved runs/v24/grid_v24.json')


if __name__ == '__main__':
    main()
