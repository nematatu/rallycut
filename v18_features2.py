#!/usr/bin/env python3
"""v18 手順3 (改訂): swap/turnover のアンカー投票を「候補近傍で
最も在席する上位4トラック」に局所制限する。

理由: ブロック別選出でトラック数が増えると (irish 13, hillerod 9)、
アンカー窓に周辺人物 (審判・コーチ・次試合の選手) のトラックが
混ざり、インターバルや試合開始でも swapC が立つようになった
(hillerod FP3108/FP3541、irish 初版の FP 群)。swap は本来
「その試合の選手同士の半面入れ替わり」であり、局所的に支配的な
トラックだけで測るのが正しい。シングルスは2人・ダブルスは4人
なので top4 を全動画共通とする。

候補生成・その他の特徴は v18_features と同一。
出力: runs/v18/<name>_cands.json (差し替え)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18

OUT = ROOT / 'runs' / 'v18'
ANCHOR_TOPK = 4


def local_topk(itimes, itracks, rallies, pred, gap_end, topk=ANCHOR_TOPK):
    prev_r = [r for r in rallies if r[1] <= pred + 2][-3:]
    next_r = [r for r in rallies if r[0] >= gap_end - 2][:3]
    wins = prev_r + next_r
    if not wins:
        return list(range(itracks.shape[0]))
    m = np.zeros(len(itimes), dtype=bool)
    for a, b in wins:
        m |= (itimes >= a) & (itimes <= b)
    if m.sum() == 0:
        return list(range(itracks.shape[0]))
    pres = (itracks[:, m, 3] > 0).mean(axis=1)
    order = np.argsort(-pres)
    keep = [int(k) for k in order[:topk] if pres[k] > 0]
    return keep if keep else list(range(itracks.shape[0]))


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
            keep = local_topk(itimes, itracks, rallies, pred, gap_end)
            c['anchor_tracks'] = [sel_ids[k] for k in keep]
            c.update(F.swap_features(itimes, itracks[keep], [cents_by_pos[k] for k in keep],
                                     rallies, pred, gap_end, split))
            hit = [g for g in bounds if abs(pred - g) <= 30]
            c['label'] = f'GT{hit[0]}' if hit else ''
        out = dict(video=name, LS=float(LS), region_len_max=rlm, dur=dur,
                   net_split=float(split), sel_ids=sel_ids, gt=bounds,
                   candidates=cands, anchor_topk=ANCHOR_TOPK)
        (OUT / f'{name}_cands.json').write_text(
            json.dumps(out, ensure_ascii=False, indent=1))
        cov = {g: any(abs(c['pred'] - g) <= 30 for c in cands) for g in bounds}
        print(f"== {name}: LS_F {LS:.1f} rlm {rlm:.0f} cands {len(cands)} "
              f"GT候補カバー {cov}")
        for g in bounds:
            for c in [x for x in cands if abs(x['pred'] - g) <= 45]:
                print(f"   GT{g} {c['kind']} pred {c['pred']:7.1f} "
                      f"gap {c['gap_len']:5.0f} swapC {c['swap_cluster']} "
                      f"(n{c['n_matched']}) sig {c['swap_sig']} "
                      f"play {c.get('swap_play')} "
                      f"turn {None if c['turnover'] is None else round(c['turnover'], 2)} "
                      f"tracks {c['anchor_tracks']}")
    print('saved runs/v18/*_cands.json (features2, anchor topk=4)')


if __name__ == '__main__':
    main()
