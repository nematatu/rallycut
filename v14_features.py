#!/usr/bin/env python3
"""v14 特徴抽出: v12 候補生成 (R/S) + v13 gated 領域 (G) を全候補とし、
各候補に「休憩を跨いだ再同定 + コート半面入れ替わり」特徴を付ける。

v13 の棄却事項との違い:
 - 色は単一フレーム中央値ではなく、胴体クロップの HSV ヒストグラムを
   休憩前後の窓で複数フレーム平均して使う。
 - same/swap の距離そのものではなく、ヒストグラム割り当て (同一人物の
   組み合わせ) を決めた上で「その人物がコート半面を変えたか」を測る。
   トラック slot の連続性だけでも半面は測れるため、色が使えない場合は
   slot 代替 (source='slot') に落とす。
 - 半面の分割線 (ネット相当) は、その動画のラリー中トラック cy 分布を
   1次元 2-means して自己較正する。

出力: runs/v14/{name}_cands.json
  {LS, region_len_max, dur, net_split, rallies, candidates:[...]}
候補フィールド: kind (R/S/G), pred, key, minCov, prev3, walk, land_dur,
  gap_len, n_inside, inside_cov, both_pres, longest_absent, gap_spd,
  swap_score (0..1, 人物が半面を変えた割合), swap_conf, swap_source,
  half_pre [slot0, slot1], half_post, cost_same, cost_swap, label (GT照合)
"""
import sys, json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from pipeline_v10 import BASE, build_regions, walk_back
from pipeline_v12 import estimate_mask, make_accept
from pipeline_v13 import seg_inmask_frac
from pipeline_v9 import CFG

VIDEOS = {'pool2': 'testdata/pool_match2.mp4',
          'hillerod': 'testdata/hillerod_v7.mp4',
          'gltc': 'testdata/gltc_v11.mp4'}
OUT = ROOT / 'runs' / 'v14'
OUT.mkdir(parents=True, exist_ok=True)


def net_split(times, tracks, rallies):
    """ラリー中の全 present サンプルの cy を 1次元 2-means し分割線を返す。"""
    m = np.zeros(len(times), dtype=bool)
    for a, b in rallies:
        m |= (times >= a) & (times <= b)
    cy = np.concatenate([tracks[k, m & (tracks[k, :, 3] > 0), 1] for k in range(2)])
    c = np.array([np.percentile(cy, 25), np.percentile(cy, 75)])
    for _ in range(50):
        lab = (np.abs(cy - c[0]) > np.abs(cy - c[1])).astype(int)
        nc = np.array([cy[lab == 0].mean() if (lab == 0).any() else c[0],
                       cy[lab == 1].mean() if (lab == 1).any() else c[1]])
        if np.allclose(nc, c):
            break
        c = nc
    return float((c[0] + c[1]) / 2), [float(c[0]), float(c[1])]


def torso_hist(cap, t, cx, cy, h):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, fr = cap.read()
    if not ok:
        return None
    H, W = fr.shape[:2]
    x1 = int(max(0, cx - 0.16 * h)); x2 = int(min(W, cx + 0.16 * h))
    y1 = int(max(0, cy - 0.22 * h)); y2 = int(min(H, cy + 0.12 * h))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = cv2.cvtColor(fr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([crop], [0, 1], None, [12, 6], [0, 180, 0, 256])
    hist = hist.flatten().astype(np.float64)
    s = hist.sum()
    return hist / s if s > 0 else None


def rally_anchor_feats(cap, times, tracks, rally_list, split):
    """ラリー開始直後 (サーブ体勢) の slot 別 (半面, ヒストグラム) を
    複数ラリー分集約する。歩行・ベンチ移動を含まないため窓中央値より安定。"""
    out = []
    for k in range(2):
        halves, hists = [], []
        for a, b in rally_list:
            m = (times >= a) & (times <= min(b, a + 2.0))
            idx = np.where(m & (tracks[k, :, 3] > 0))[0]
            if len(idx) < 2:
                continue
            halves.append(int(np.median(tracks[k, idx, 1]) > split))
            for i in idx[np.linspace(0, len(idx) - 1, min(3, len(idx))).astype(int)]:
                hh = torso_hist(cap, float(times[i]), tracks[k, i, 0], tracks[k, i, 1],
                                tracks[k, i, 2])
                if hh is not None:
                    hists.append(hh)
        if not halves:
            out.append(None)
            continue
        out.append({'half': int(np.round(np.mean(halves))),
                    'hist': np.mean(hists, axis=0) if hists else None,
                    'n': len(halves)})
    return out


def hist_dist(a, b):
    """ヒストグラム積集合距離 (0=同一, 1=無関係)。"""
    return float(1.0 - np.minimum(a, b).sum())


def swap_feature(cap, times, tracks, pred, gap_end, rallies, split):
    """休憩 [pred, gap_end] を跨いだコートチェンジ特徴。"""
    prev_r = [r for r in rallies if r[1] <= pred + 0.5]
    next_r = [r for r in rallies if r[0] >= gap_end - 0.5]
    if not prev_r or not next_r:
        return {'swap_score': None, 'swap_conf': 0.0, 'swap_source': 'none'}
    pre = rally_anchor_feats(cap, times, tracks, prev_r[-3:], split)
    post = rally_anchor_feats(cap, times, tracks, next_r[:3], split)
    if pre[0] is None or pre[1] is None or post[0] is None or post[1] is None:
        # 片 slot 欠落: 残った slot の半面変化だけ (低信頼)
        ch = [int(pre[k]['half'] != post[k]['half'])
              for k in range(2) if pre[k] and post[k]]
        if ch:
            return {'swap_score': float(np.mean(ch)), 'swap_conf': 0.25,
                    'swap_source': 'partial'}
        return {'swap_score': None, 'swap_conf': 0.0, 'swap_source': 'none'}
    res = {'half_pre': [pre[0]['half'], pre[1]['half']],
           'half_post': [post[0]['half'], post[1]['half']]}
    if all(pre[k]['hist'] is not None and post[k]['hist'] is not None for k in range(2)):
        cs = hist_dist(pre[0]['hist'], post[0]['hist']) + hist_dist(pre[1]['hist'], post[1]['hist'])
        cw = hist_dist(pre[0]['hist'], post[1]['hist']) + hist_dist(pre[1]['hist'], post[0]['hist'])
        res['cost_same'] = cs; res['cost_swap'] = cw
        crossed = cw < cs
        conf = float(np.clip(abs(cs - cw) / 0.30, 0.15, 1.0))
        src = 'color'
    else:
        crossed = False
        conf = 0.4
        src = 'slot'
    # 人物 i (pre slot i) の行き先 slot: crossed なら 1-i
    ch = []
    for i in range(2):
        j = 1 - i if crossed else i
        ch.append(int(pre[i]['half'] != post[j]['half']))
    res.update({'swap_score': float(np.mean(ch)), 'swap_conf': conf,
                'swap_source': src, 'crossed': bool(crossed)})
    return res


def main():
    base = dict(BASE, min_len=15)
    for name in ('pool2', 'hillerod', 'gltc'):
        d = np.load(ROOT / f'runs/v13/{name}_l1.npz')
        times, tracks, spd = d['times'], d['tracks'], d['spd']
        rallies = [tuple(map(float, r)) for r in d['rallies']]
        dur = float(times[-1])
        durs = np.array([b - a for a, b in rallies])
        LS = max(base['ls_min'], float(np.percentile(durs, base['ls_pct'])))
        region_len_max = float(np.clip(3.0 * LS, 60, 120))
        # --- 候補: v13 candfeats の R/S を再利用 (v12 候補生成と同一) ---
        cf = json.loads((ROOT / f'runs/v13/{name}_candfeats.json').read_text())
        cands = []
        for e in cf['events']:
            cands.append({'kind': e['kind'], 'pred': float(e['pred']), 'key': float(e['key']),
                          'minCov': e.get('minCov'), 'prev3': e.get('prev3'),
                          'walk': e.get('walk'), 'land_dur': e.get('land_dur'),
                          'region': e.get('region')})
        # --- 候補追加: gated 領域 (G), pipeline_v13 と同じ生成 ---
        mask, _ = estimate_mask(tracks, 0.85)
        acc = make_accept(mask)
        gated = [r for r in rallies if seg_inmask_frac(times, tracks, acc, r[0], r[1]) >= 0.3]
        act_g = np.zeros(int(dur) + 1)
        for a, b in gated:
            act_g[int(a):int(b) + 1] = 1
        sm_g = np.convolve(act_g, np.ones(base['win']) / base['win'], mode='same')
        std_regs = set(build_regions(rallies, dur, base))
        for a, b in build_regions(gated, dur, base):
            if (a, b) in std_regs or b - a > region_len_max:
                continue
            idx = [i for i, r in enumerate(rallies) if r[1] <= a + 2]
            pred = rallies[idx[-1]][1] if idx else float(a)
            prev3 = max((rallies[j][1] - rallies[j][0] for j in idx[-3:]), default=0.0)
            cands.append({'kind': 'G', 'pred': float(pred), 'key': float(a),
                          'minCov': float(sm_g[a:b].min()), 'prev3': float(prev3),
                          'walk': None, 'land_dur': None, 'region': [a, b]})
        cands.sort(key=lambda c: c['pred'])
        # --- 共通特徴: 休憩窓 + swap ---
        split, centers = net_split(times, tracks, rallies)
        cap = cv2.VideoCapture(str(ROOT / VIDEOS[name]))
        starts = np.array([r[0] for r in rallies])
        dtg = float(np.median(np.diff(times)))
        for c in cands:
            pred = c['pred']
            nxt = starts[starts > pred + 1]
            gap_end = float(nxt[0]) if len(nxt) else dur
            c['gap'] = [pred, gap_end]
            c['gap_len'] = gap_end - pred
            inside = [(a, b) for a, b in rallies if a >= pred - 0.5 and b <= gap_end + 0.5]
            c['n_inside'] = len(inside)
            c['inside_cov'] = float(sum(b - a for a, b in inside) / max(gap_end - pred, 1e-6))
            gm = (times >= pred) & (times <= gap_end)
            if gm.sum() >= 3:
                pres = tracks[:, gm, 3] > 0
                c['both_pres'] = float((pres[0] & pres[1]).mean())
                c['any_pres'] = float((pres[0] | pres[1]).mean())
                none = ~(pres[0] | pres[1])
                run = mx = 0
                for v in none:
                    run = run + 1 if v else 0
                    mx = max(mx, run)
                c['longest_absent'] = float(mx * dtg)
                c['gap_spd'] = float(np.nanmean(np.nanmax(spd[:, gm], axis=0)))
            c.update(swap_feature(cap, times, tracks, pred, gap_end, rallies, split))
        cap.release()
        gt = json.loads((ROOT / CFG[name]['gt']).read_text())
        bounds = gt['boundaries_game_end']
        for c in cands:
            hit = [g for g in bounds if abs(c['pred'] - g) <= 30]
            c['label'] = f"GT{hit[0]}" if hit else ''
        out = {'video': name, 'LS': LS, 'region_len_max': region_len_max, 'dur': dur,
               'net_split': split, 'net_centers': centers,
               'rallies': [list(r) for r in rallies], 'candidates': cands,
               'gt': list(bounds)}
        (OUT / f'{name}_cands.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
        lab = [(round(c['pred']), c['kind'], c['label'], c['swap_score'], c['swap_source'])
               for c in cands]
        print(f"== {name}: LS {LS:.0f} split {split:.0f} cands {len(cands)} "
              f"(G {sum(1 for c in cands if c['kind'] == 'G')})")
        for row in lab:
            print('   ', row)


if __name__ == '__main__':
    main()
