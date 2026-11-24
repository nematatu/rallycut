#!/usr/bin/env python3
"""v10-E (最終設計): Layer1 (v9 方式B, 固定) + Layer2/3 再設計。

候補 (2種類):
 R: 低活動領域 (被覆率平滑 < 0.5, 長さ 15-60s)。
    60s 超の領域は「休憩」ではなく L1 が試合を見失った区間として棄却。
 S: 長大セグメント (長さ >= LS。LS = 動画内ラリー長 p97.5, 下限 16s)。
    休憩がウォームアップ打撃で分断される代わりに長大セグメントとして
    現れる場合の候補。境界点は短セグメントを遡行して最後の実ラリー終了。

受理 (逐次走査, 本数 = 前回受理境界からの検出ラリー数):
 R-main : 本数 >= 30 かつ 領域の深さ (min 被覆率) <= 0.20
 R-rescue: 直前セグメント >= 0.75*LS (最終ラリー群の結合 + 静穏の型)
           かつ 本数 >= 20
 S      : 本数 >= 20 かつ 遡行距離 >= 8s (休憩中の散発打撃の痕跡)
          かつ 遡行先のセグメント < 0.6*LS (結合塊同士の連なりは
          連続プレーの結合とみなし棄却)
 受理後 45s は不応期。
パラメータは全動画共通1セット。自己較正は LS のみ (動画内分布)。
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

P10E = dict(cnt_region=30, depth=0.20, cnt_longseg=18, walk_min=8.0,
            cnt_rescue=20, rescue_frac=0.75, land_frac=0.6,
            region_len_max=60, refractory=45.0)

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
        prev_dur = max((rallies[j][1] - rallies[j][0] for j in idx[-3:]), default=0.0)
        events.append((a, 'R', float(pred), float(sm[a:b].min()), prev_dur,
                       f"領域 {a}-{b} (len {b-a}, minCov {sm[a:b].min():.2f}, 直前3セグ最大 {prev_dur:.0f}s)"))
    for i, (a, b) in enumerate(rallies):
        if b - a >= LS:
            pred = walk_back(rallies, i, base)
            # 遡行先セグメント (pred で終わるセグメント) の長さ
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
        ok = False
        branch = ''
        if kind == 'R':
            if cnt >= p['cnt_region'] and feat1 <= p['depth']:
                ok, branch = True, 'R-main'
            elif feat2 >= p['rescue_frac'] * LS and cnt >= p['cnt_rescue']:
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
        print(f"=== v10-E {name}: LS={LS:.0f} 予測 {len(preds)} TP {tp} FP {len(fps)} "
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
    for n in ('pool2', 'hillerod'):
        out = run(n, base, P10E)
        (ROOT / f'runs/v10/{n}_v10e.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f'saved runs/v10/{n}_v10e.json')
