#!/usr/bin/env python3
"""v21 グリッド: 機構トグルのアブレーションとパラメータ変種を回し、
v20 的中 (GT 集合) を壊していないかを含めて比較する。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v21 as V21

OUT = ROOT / 'runs' / 'v21'

# v20 final の的中 GT 集合 (退化検出用)
V20_HITS = {('pool2', 453), ('pool2', 1011),
            ('hillerod', 1765), ('hillerod', 2152), ('hillerod', 3305),
            ('hillerod', 3862),
            ('gltc', 979), ('gltc', 1722), ('gltc', 3037),
            ('irish', 815), ('irish', 1538), ('irish', 3310)}


def hits_of(res):
    return {(r['video'], row['gt']) for r in res for row in r['rows']
            if row['gt'] is not None and row['ok']}


def trial(tag, over):
    res, (tp, fp, prec, rec) = V21.run(tag, p=over, verbose=False,
                                       save=False)
    hits = hits_of(res)
    lost = V20_HITS - hits
    new = hits - V20_HITS
    print(f"{tag:44s} TP{tp:2d} FP{fp} P {prec:.2f} R {rec:.2f} "
          f"新規{sorted(new) if new else '-'} "
          f"喪失{sorted(lost) if lost else '-'}")
    return {'tag': tag, 'over': {k: str(v) for k, v in over.items()},
            'tp': tp, 'fp': fp, 'precision': prec, 'recall': rec,
            'lost': sorted(map(str, lost)), 'new': sorted(map(str, new)),
            'per_video': {r['video']: (r['precision'], r['recall'])
                          for r in res}}


def main():
    out = []
    base = dict(cnt_mode='rescue')
    out.append(trial('full (default, cnt=rescue)', base))
    out.append(trial('full (cnt=v16)', dict(cnt_mode='v16')))
    out.append(trial('full (cnt=max18n)', dict(cnt_mode='max18n')))
    out.append(trial('full (cnt=max18 all)', dict(cnt_mode='max18')))
    for rr in (1.5, 3.0):
        out.append(trial(f'full rescue_ratio={rr}',
                         dict(base, cnt_rescue_ratio=rr)))
    # アブレーション (cnt=rescue 固定)
    out.append(trial('veto=v20 only (他OFF)',
                     dict(base, veto_mode='v20', use_conclusive=False,
                          use_tierA=False, use_tierB=False)))
    out.append(trial('veto のみ', dict(base, use_conclusive=False,
                                       use_tierA=False, use_tierB=False)))
    out.append(trial('conclusive のみ', dict(base, veto_mode='v20',
                                             use_tierA=False,
                                             use_tierB=False)))
    out.append(trial('tierA のみ', dict(base, veto_mode='v20',
                                        use_conclusive=False,
                                        use_tierB=False)))
    out.append(trial('tierB のみ', dict(base, veto_mode='v20',
                                        use_conclusive=False,
                                        use_tierA=False)))
    out.append(trial('tierA+B (veto=v20)', dict(base, veto_mode='v20',
                                                use_conclusive=False)))
    out.append(trial('veto+conclusive', dict(base, use_tierA=False,
                                             use_tierB=False)))
    out.append(trial('veto+tierA', dict(base, use_conclusive=False,
                                        use_tierB=False)))
    out.append(trial('veto+tierB', dict(base, use_conclusive=False,
                                        use_tierA=False)))
    # パラメータ変種 (full 構成)
    for sc in (0.95, 1.0):
        out.append(trial(f'full swap_conclusive={sc}',
                         dict(base, swap_conclusive=sc)))
    for tc in (0.10, 0.20):
        out.append(trial(f'full turn_conclusive={tc}',
                         dict(base, turn_conclusive=tc)))
    for ls in (14.0, 16.0):
        out.append(trial(f'full lull_strong={ls}',
                         dict(base, lull_strong=ls)))
    for tb in (0.58, 0.62):
        out.append(trial(f'full turn_b={tb}', dict(base, turn_b=tb)))
    for gh in (180.0, 300.0):
        out.append(trial(f'full gap_b_hi={gh}', dict(base, gap_b_hi=gh)))
    out.append(trial('full veto_nm=3', dict(base, veto_nm=3)))
    (OUT / 'grid_v21.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print('saved runs/v21/grid_v21.json')


if __name__ == '__main__':
    main()
