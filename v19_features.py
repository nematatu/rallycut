#!/usr/bin/env python3
"""v19 手順2: 候補生成 + swap 特徴測定 + J 候補の追加。

候補生成 (R/S/Q) と swap 測定は v18_features と同一で、構造ラリー
(runs/v19/<name>_l1.npz の rallies_f = v18 F ラリー) の上で行う
(候補集合は v18 と一致するはず)。その上に、v19 の分割情報から
J 候補を追加する:

 J (共同活動消失点): 構造ラリーが分割された場合、最長の消失区間
 (lull) の開始 = 最初のピースの終了時刻を pred とする。「対戦相手
 同士の活動が止んだ時刻」そのものが境界候補になる。gap_end は
 分割ラリー列での次の実質ラリー開始 (休憩後のウォームアップ
 断片を実質ラリーと数えないため)。swap 特徴は構造ラリーで測る。

出力: runs/v19/<name>_cands.json。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18

OUT = ROOT / 'runs' / 'v19'
SRC18 = ROOT / 'runs' / 'v18'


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
        idz = np.load(SRC18 / f'{name}_idtracks.npz')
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
        # --- J 候補: 分割された構造ラリーの最長 lull 開始点 ---
        rallies_split = [tuple(map(float, r)) for r in l1['rallies_split']]
        n_j = 0
        for a, b in rallies:
            pieces = [(x, y) for x, y in rallies_split
                      if x >= a - 0.5 and y <= b + 0.5]
            if len(pieces) < 2:
                continue
            lulls = [(pieces[i][1], pieces[i + 1][0])
                     for i in range(len(pieces) - 1)]
            g0, g1 = max(lulls, key=lambda g: g[1] - g[0])
            pred = float(g0)
            gap_end = F.next_subst_start(rallies_split, pred, dur)
            c = dict(kind='J', key=pred, pred=pred,
                     lull=[float(g0), float(g1)], lull_len=float(g1 - g0),
                     walk=0.0, land_dur=0.0)
            c['gap'] = [pred, gap_end]
            c['gap_len'] = gap_end - pred
            inside = [(x, y) for x, y in rallies
                      if x >= pred - 0.5 and y <= gap_end + 0.5]
            c['n_inside'] = len(inside)
            c['cnt_from_start'] = int((starts < pred).sum())
            prev_b = max([0.0] + [float(x) for x in bounds if x < pred - 30])
            c['cnt_since_gt'] = int(((starts >= prev_b) & (starts < pred)).sum())
            c.update(F.swap_features(itimes, itracks, cents_by_pos, rallies,
                                     pred, gap_end, split))
            hit = [g for g in bounds if abs(pred - g) <= 30]
            c['label'] = f'GT{hit[0]}' if hit else ''
            cands.append(c)
            n_j += 1
        cands.sort(key=lambda c: c['pred'])
        out = dict(video=name, LS=float(LS), region_len_max=rlm, dur=dur,
                   net_split=float(split), sel_ids=sel_ids, gt=bounds,
                   candidates=cands)
        (OUT / f'{name}_cands.json').write_text(
            json.dumps(out, ensure_ascii=False, indent=1))
        cov = {g: any(abs(c['pred'] - g) <= 30 for c in cands) for g in bounds}
        print(f"== {name}: LS {LS:.1f} rlm {rlm:.0f} split {split:.0f} "
              f"cands {len(cands)} (R {sum(1 for c in cands if c['kind'] == 'R')} "
              f"S {sum(1 for c in cands if c['kind'] == 'S')} "
              f"Q {sum(1 for c in cands if c['kind'] == 'Q')} "
              f"J {n_j}) GT候補カバー {cov}")
    print('saved runs/v19/*_cands.json')


if __name__ == '__main__':
    main()
