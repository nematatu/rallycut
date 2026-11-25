#!/usr/bin/env python3
"""v18 手順3: v18 L1 上の候補生成 + swap 特徴測定。
方式は v16_features と同一 (候補3種 R/S/Q、region_len_max =
clip(6*LS_F, 90, 180)、swap は v18 恒常トラックで測定)。
追加: Q 候補に rally_dur (pred で終わるラリーの長さ) を付ける
(クラスタ代表 pred の規則検討用)。出力: runs/v18/<name>_cands.json。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18

OUT = ROOT / 'runs' / 'v18'


def main():
    C18.inject()
    import v16_features as F
    from pipeline_v9 import CFG
    for name in C18.VIDEOS_ALL:
        l1 = np.load(OUT / f'{name}_l1.npz')
        times, rallies = l1['times'], [tuple(map(float, r)) for r in l1['rallies_f']]
        dur = float(times[-1])
        durs = np.array([b - a for a, b in rallies])
        LS = max(F.BASE16['ls_min'], float(np.percentile(durs, F.BASE16['ls_pct'])))
        idz = np.load(OUT / f'{name}_idtracks.npz')
        itimes, itracks, sel_ids = idz['times'], idz['tracks'], \
            [int(x) for x in idz['sel_ids']]
        cj = json.loads((ROOT / f'runs/v15/{name}_clusters.json').read_text())
        cents_all = {int(k): np.array(v, np.float32) for k, v in cj['cents'].items()}
        cents_by_pos = [cents_all[i] for i in sel_ids]
        cands, rlm = F.gen_candidates(rallies, dur, LS)
        dur_by_end = {round(b, 1): b - a for a, b in rallies}
        split = F.net_split(itimes, itracks, rallies)
        starts = np.array([r[0] for r in rallies])
        gt = json.loads((ROOT / CFG[name]['gt']).read_text())
        bounds = list(gt['boundaries_game_end'])
        for c in cands:
            pred = c['pred']
            if c['kind'] == 'Q':
                c['rally_dur'] = float(dur_by_end.get(round(pred, 1), 0.0))
            gap_end = F.next_subst_start(rallies, pred, dur)
            c['gap'] = [pred, gap_end]
            c['gap_len'] = gap_end - pred
            inside = [(a, b) for a, b in rallies
                      if a >= pred - 0.5 and b <= gap_end + 0.5]
            c['n_inside'] = len(inside)
            c['cnt_from_start'] = int((starts < pred).sum())
            prev_b = max([0.0] + [float(b) for b in bounds if b < pred - 30])
            c['cnt_since_gt'] = int(((starts >= prev_b) & (starts < pred)).sum())
            c.update(F.swap_features(itimes, itracks, cents_by_pos, rallies,
                                     pred, gap_end, split))
            hit = [g for g in bounds if abs(pred - g) <= 30]
            c['label'] = f'GT{hit[0]}' if hit else ''
        out = dict(video=name, LS=float(LS), region_len_max=rlm, dur=dur,
                   net_split=float(split), sel_ids=sel_ids, gt=bounds,
                   candidates=cands)
        (OUT / f'{name}_cands.json').write_text(
            json.dumps(out, ensure_ascii=False, indent=1))
        cov = {g: any(abs(c['pred'] - g) <= 30 for c in cands) for g in bounds}
        print(f"== {name}: LS_F {LS:.1f} rlm {rlm:.0f} split {split:.0f} "
              f"cands {len(cands)} (R {sum(1 for c in cands if c['kind'] == 'R')} "
              f"S {sum(1 for c in cands if c['kind'] == 'S')} "
              f"Q {sum(1 for c in cands if c['kind'] == 'Q')}) GT候補カバー {cov}")
        for g in bounds:
            near = [c for c in cands if abs(c['pred'] - g) <= 45]
            for c in near:
                print(f"   GT{g} {c['kind']} pred {c['pred']:7.1f} "
                      f"gap {c['gap_len']:5.0f} swapC {c['swap_cluster']} "
                      f"(n{c['n_matched']}) sig {c['swap_sig']} "
                      f"play {c.get('swap_play')} "
                      f"turn {None if c['turnover'] is None else round(c['turnover'], 2)}")
    print('saved runs/v18/*_cands.json')


if __name__ == '__main__':
    main()
