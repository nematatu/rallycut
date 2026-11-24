#!/usr/bin/env python3
"""v10-C: v10-A (逐次走査+本数ゲート) への構造的改修。
 - 領域には深さ条件 (平滑被覆率の最小値 <= depth) を追加。
   浅い沈み込みはスロープレー区間であり休憩ではない、という仮説。
 - 長大セグメント受理には遡行距離 (前方の短セグメント連続 = 休憩中の
   ウォームアップ打撃の痕跡) >= walk_min を追加。
 - 直前セグメントが長い領域は「最終ラリー群の結合 + 静穏」の型として
   本数ゲートを下げる (rescue)。
 - 受理後 45 秒は不応期 (休憩の尾の領域を二重に拾わない)。
パラメータは全動画共通1セット。自己較正は LS (ラリー長 p97.5) のみ。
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

P10C = dict(cnt_region=28, depth=0.30, cnt_longseg=20, walk_min=8.0,
            cnt_rescue=14, rescue_frac=0.8, refractory=45.0)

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
        idx = [i for i, r in enumerate(rallies) if r[1] <= a + 2]
        pred = rallies[idx[-1]][1] if idx else float(a)
        prev_dur = (rallies[idx[-1]][1] - rallies[idx[-1]][0]) if idx else 0.0
        events.append((a, 'R', float(pred), b - a, float(sm[a:b].min()), prev_dur,
                       f"領域 {a}-{b} (len {b-a}, minCov {sm[a:b].min():.2f}, 直前セグ {prev_dur:.0f}s)"))
    for i, (a, b) in enumerate(rallies):
        if b - a >= LS:
            pred = walk_back(rallies, i, base)
            events.append((a, 'S', float(pred), b - a, a - pred, 0.0,
                           f"長大セグメント {a:.0f}-{b:.0f} ({b-a:.0f}s, LS={LS:.0f}) -> 遡行 {pred:.0f} (遡行距離 {a-pred:.0f}s)"))
    events.sort(key=lambda e: e[0])
    preds = []
    last_pred = float(times[0])
    last_acc = -1e9
    for key, kind, pred, feat1, feat2, prev_dur, detail in events:
        if pred - last_acc < p['refractory'] and preds:
            continue
        cnt = sum(1 for r in rallies if last_pred <= r[0] < pred)
        ok = False
        if kind == 'R':
            if cnt >= p['cnt_region'] and feat2 <= p['depth']:
                ok = True
            elif prev_dur >= p['rescue_frac'] * LS and cnt >= p['cnt_rescue']:
                ok = True
        else:
            if cnt >= p['cnt_longseg'] and feat2 >= p['walk_min']:
                ok = True
        if ok:
            preds.append((pred, None, f"{kind}: {detail}, 本数{cnt}"))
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
        print(f"=== v10-C {name}: LS={LS:.0f} 予測 {len(preds)} TP {tp} FP {len(fps)} "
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
    mode = sys.argv[1] if len(sys.argv) > 1 else 'final'
    if mode == 'sweep':
        import itertools
        results = []
        for cr, dep, cs in itertools.product([26, 28, 30], [0.30, 0.40], [18, 20, 22]):
            p = dict(P10C, cnt_region=cr, depth=dep, cnt_longseg=cs)
            outs = [run(n, BASE, p, verbose=False) for n in ('pool2', 'hillerod')]
            tp = sum(o['tp'] for o in outs); fp = sum(o['fp'] for o in outs)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / 6
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            print(f"cntR={cr} depth={dep} cntS={cs}: pool2 P{outs[0]['precision']:.2f}/R{outs[0]['recall']:.2f} "
                  f"hillerod P{outs[1]['precision']:.2f}/R{outs[1]['recall']:.2f} combined P{prec:.2f}/R{rec:.2f} F1 {f1:.2f}")
            results.append((f1, cr, dep, cs))
        results.sort(reverse=True)
        print('best:', results[0])
    else:
        for n in ('pool2', 'hillerod'):
            out = run(n, BASE, P10C)
            (ROOT / f'runs/v10/{n}_v10c.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
            print(f'saved runs/v10/{n}_v10c.json')
