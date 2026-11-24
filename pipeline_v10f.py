#!/usr/bin/env python3
"""v10-F (最終): v10-D/E の統合。
 - R-main : 本数 >= 30 かつ minCov <= 0.20
 - R-rescue: 直前3セグメントの最大長 >= LS (最終ラリー群に完全な結合塊)
             かつ 本数 >= 20
 - S      : 本数 >= 18 かつ 遡行距離 >= 8s かつ 着地セグ < 0.6*LS
 - 領域長 <= 60s, 受理後不応期 45s。LS = ラリー長 p97.5 (下限 16s)。
パラメータは全動画共通1セット。自己較正は LS のみ。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v9 import track_players, speed_series, rallies_burst
from segment_v8 import evaluate
from eval_v9 import load_chunks
from pipeline_v9 import CFG, L1
from pipeline_v10 import BASE, build_regions, walk_back

P10F = dict(cnt_region=30, depth=0.20, cnt_longseg=18, walk_min=8.0,
            cnt_rescue=20, land_frac=0.6, region_len_max=60, refractory=45.0)

def run(name, base, p, verbose=True):
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    dur = float(times[-1])
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = gt['boundaries_game_end']
    durs = np.array([b - a for a, b in rallies])
    LS = max(base['ls_min'], float(np.percentile(durs, base['ls_pct'])))
    act = np.zeros(int(dur) + 1)
    for a, b in rallies:
        act[int(a):int(b) + 1] = 1
    sm = np.convolve(act, np.ones(base['win']) / base['win'], mode='same')
    regs = build_regions(rallies, dur, base)
    events = []
    for a, b in regs:
        if b - a > p['region_len_max']:
            continue
        idx = [i for i, r in enumerate(rallies) if r[1] <= a + 2]
        pred = rallies[idx[-1]][1] if idx else float(a)
        prev3 = max((rallies[j][1] - rallies[j][0] for j in idx[-3:]), default=0.0)
        events.append((a, 'R', float(pred), float(sm[a:b].min()), prev3,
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
    preds = []
    last_pred = float(times[0])
    last_acc = -1e9
    for key, kind, pred, feat1, feat2, detail in events:
        if preds and pred - last_acc < p['refractory']:
            continue
        cnt = sum(1 for r in rallies if last_pred <= r[0] < pred)
        ok = False; branch = ''
        if kind == 'R':
            if cnt >= p['cnt_region'] and feat1 <= p['depth']:
                ok, branch = True, 'R-main'
            elif feat2 >= LS and cnt >= p['cnt_rescue']:
                ok, branch = True, 'R-rescue'
        else:
            if cnt >= p['cnt_longseg'] and feat1 >= p['walk_min'] and feat2 < p['land_frac'] * LS:
                ok, branch = True, 'S'
        if ok:
            preds.append((pred, None, f"{branch}: {detail}, 本数{cnt}"))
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
        print(f"=== v10-F {name}: LS={LS:.0f} 予測 {len(preds)} TP {tp} FP {len(fps)} "
              f"precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} (誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'params': {**base, **p}, 'LS': LS, 'n_rallies': len(rallies),
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}

if __name__ == '__main__':
    base = dict(BASE, min_len=15)
    mode = sys.argv[1] if len(sys.argv) > 1 else 'final'
    if mode == 'sweep':
        import itertools
        for cs, cr_ in itertools.product([16, 18, 20], [18, 20, 22]):
            p = dict(P10F, cnt_longseg=cs, cnt_rescue=cr_)
            outs = [run(n, base, p, verbose=False) for n in ('pool2', 'hillerod')]
            tp = sum(o['tp'] for o in outs); fp = sum(o['fp'] for o in outs)
            prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / 6
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            print(f"cntS={cs} cntRescue={cr_}: pool2 P{outs[0]['precision']:.2f}/R{outs[0]['recall']:.2f} "
                  f"hillerod P{outs[1]['precision']:.2f}/R{outs[1]['recall']:.2f} combined P{prec:.2f}/R{rec:.2f} F1 {f1:.2f}")
    else:
        for n in ('pool2', 'hillerod'):
            out = run(n, base, P10F)
            (ROOT / f'runs/v10/{n}_v10f.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
            print(f'saved runs/v10/{n}_v10f.json')
