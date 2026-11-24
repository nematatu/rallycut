#!/usr/bin/env python3
"""v13: v12 + 候補生成の union 化 (標準被覆率 ∪ マスクゲート被覆率)。

動機: gltc GT979 の休憩は対象コート上/前景の人の動きで標準被覆率の
低活動領域が形成されない。v12 の hard マスクはトラッキング自体を壊したが、
ここではトラッキングは v12 既定 (mask none) のまま、領域生成だけに
「両トラックが自動推定コートマスク内にあるセグメントだけの被覆率」
(gated 系列) を追加する。ゲート (本数 30/20/18・深さ 0.20・rescue・
遡行・不応期) と本数/prev3 の計算は標準ラリー列で共通。
gated 領域の minCov は gated 系列で測る (系列が違うため)。
パラメータ追加は gate_thr=0.3 のみ (全動画共通)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
import pipeline_v12 as P12
from pipeline_v12 import estimate_mask, make_accept
from pipeline_v10 import BASE, build_regions, walk_back
from segment_v8 import evaluate
from pipeline_v9 import CFG

P13 = dict(P12.P12, gate_thr=0.3)


def seg_inmask_frac(times, tracks, acc, a, b):
    m = (times >= a) & (times <= b)
    if m.sum() < 2:
        return 0.0
    either = (tracks[0, m, 3] > 0) | (tracks[1, m, 3] > 0)
    if not either.any():
        return 0.0
    both = np.ones(int(m.sum()), dtype=bool)
    for k in range(2):
        pres = tracks[k, m, 3] > 0
        cx, cy = tracks[k, m, 0], tracks[k, m, 1]
        inside = np.array([bool(p) and acc(x, y) for x, y, p in zip(cx, cy, pres)])
        both &= inside
    return float(both[either].mean())


def run(name, base, p, rallies, times, tracks, verbose=True):
    cfg = CFG[name]
    dur = float(times[-1])
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = gt['boundaries_game_end']
    durs = np.array([b - a for a, b in rallies])
    LS = max(base['ls_min'], float(np.percentile(durs, base['ls_pct'])))
    region_len_max = float(np.clip(p['len_mult'] * LS, p['len_floor'], p['len_cap']))
    # gated 系列
    mask, _ = estimate_mask(tracks, p['cover'])
    acc = make_accept(mask)
    gated = [r for r in rallies if seg_inmask_frac(times, tracks, acc, r[0], r[1]) >= p['gate_thr']]
    act_g = np.zeros(int(dur) + 1)
    for a, b in gated:
        act_g[int(a):int(b) + 1] = 1
    sm_g = np.convolve(act_g, np.ones(base['win']) / base['win'], mode='same')
    regs_std = build_regions(rallies, dur, base)
    regs_g = build_regions(gated, dur, base)
    std_set = set(regs_std)
    events = []
    for a, b in regs_std + [r for r in regs_g if r not in std_set]:
        if b - a > region_len_max:
            continue
        idx = [i for i, r in enumerate(rallies) if r[1] <= a + 2]
        pred = rallies[idx[-1]][1] if idx else float(a)
        prev3 = max((rallies[j][1] - rallies[j][0] for j in idx[-3:]), default=0.0)
        src = 'R' if (a, b) in std_set else 'R2'
        sm = None
        # minCov は候補を出した系列で測る
        if src == 'R':
            act = np.zeros(int(dur) + 1)
            for x, y in rallies:
                act[int(x):int(y) + 1] = 1
            sm = np.convolve(act, np.ones(base['win']) / base['win'], mode='same')
        else:
            sm = sm_g
        events.append((a, src, float(pred), float(sm[a:b].min()), prev3,
                       f"領域 {a}-{b} (len {b-a}, minCov {sm[a:b].min():.2f}, 直前3セグ最大 {prev3:.0f}s)"))
    for i, (a, b) in enumerate(rallies):
        if b - a >= LS:
            pred = walk_back(rallies, i, base)
            land = [r for r in rallies if abs(r[1] - pred) < 0.01]
            land_dur = (land[0][1] - land[0][0]) if land else 0.0
            events.append((a, 'S', float(pred), a - pred, land_dur,
                           f"長大セグメント {a:.0f}-{b:.0f} ({b-a:.0f}s, LS={LS:.0f}) -> 遡行 {pred:.0f} "
                           f"(遡行距離 {a-pred:.0f}s, 着地セグ {land_dur:.0f}s)"))
    events.sort(key=lambda e: e[0])
    starts = np.array([r[0] for r in rallies])
    preds = []
    last_pred = float(times[0])
    last_acc = -1e9
    for key, kind, pred, feat1, feat2, detail in events:
        if preds and pred - last_acc < p['refractory']:
            continue
        cnt = float(((starts >= last_pred) & (starts < pred)).sum())
        ok = False; branch = ''
        if kind in ('R', 'R2'):
            if cnt >= p['cnt_region'] and feat1 <= p['depth']:
                ok, branch = True, ('R-main' if kind == 'R' else 'R2-main')
            elif feat2 >= LS and cnt >= p['cnt_rescue']:
                ok, branch = True, ('R-rescue' if kind == 'R' else 'R2-rescue')
        else:
            if cnt >= p['cnt_longseg'] and feat1 >= p['walk_min'] and feat2 < p['land_frac'] * LS:
                ok, branch = True, 'S'
        if ok:
            preds.append((pred, None, f"{branch}: {detail}, 本数{cnt:.0f}"))
            last_pred = pred; last_acc = pred
    tp, fps, hit, prec, rec = evaluate([(t, g, r) for t, g, r in preds], bounds)
    rows = []
    for b in bounds:
        if b in hit:
            t, reason = hit[b]
            rows.append({'gt': b, 'pred': t, 'err': t - b, 'ok': True, 'reason': reason})
        else:
            rows.append({'gt': b, 'pred': None, 'err': None, 'ok': False, 'reason': None})
    for t, reason in fps:
        rows.append({'gt': None, 'pred': t, 'err': None, 'ok': False, 'reason': reason})
    if verbose:
        print(f"=== v13 {name}: LS={LS:.0f} gated {len(gated)}/{len(rallies)} "
              f"予測 {len(preds)} TP {tp} FP {len(fps)} precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} (誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'params': {**base, **p}, 'LS': LS,
            'region_len_max': region_len_max, 'n_rallies': len(rallies),
            'n_gated': len(gated),
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}


if __name__ == '__main__':
    base = dict(BASE, min_len=15)
    Path('runs/v13').mkdir(exist_ok=True)
    tot_tp = tot_fp = 0
    for n in ('pool2', 'hillerod', 'gltc'):
        d = np.load(ROOT / f'runs/v13/{n}_l1.npz')
        rallies = [tuple(map(float, r)) for r in d['rallies']]
        out = run(n, base, P13, rallies, d['times'], d['tracks'])
        (ROOT / f'runs/v13/{n}_v13.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
        tot_tp += out['tp']; tot_fp += out['fp']
        print(f'saved runs/v13/{n}_v13.json')
    prec = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
    print(f"combined: TP {tot_tp} FP {tot_fp} precision {prec:.2f} recall {tot_tp / 9:.2f}")
