#!/usr/bin/env python3
"""v10: Layer1 (v9 方式B, 固定) + Layer2/3 再設計。

v9 の敗因への対応:
 1. v8 の相対 k-means ギャップ分類は使わない。候補は2種類:
    R: 活動被覆率 (窓20s平滑) が 0.5 未満の「低活動領域」
    S: 異常に長いセグメント (長さ >= LS, LS は動画内ラリー長分布の
       p97.5 で自己較正)。休憩はウォームアップ打撃で分断される代わりに
       長大セグメントとして現れることがある (pool2 GT1011, hillerod GT2152)。
       境界点は短いセグメントを遡って最後の実ラリー終了に戻す。
 2. 受理は逐次走査 + ラリー本数ゲート (前回受理境界からの本数)。
    インターバル/遅延は本数が足りず棄却され、本数はリセットされない。
 3. 組成変化・トラック同一性には依存しない (v9/v10探索で信頼性不足を確認)。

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

BASE = dict(win=20, thr=0.5, min_len=18, cnt_region=28, cnt_longseg=22,
            ls_pct=97.5, ls_min=16.0, walk_seg=6.0, walk_gap=8.0)

def build_regions(rallies, dur, p):
    act = np.zeros(int(dur) + 1)
    for a, b in rallies:
        act[int(a):int(b) + 1] = 1
    sm = np.convolve(act, np.ones(p['win']) / p['win'], mode='same')
    low = sm < p['thr']
    regs = []
    st = None
    for i, v in enumerate(low):
        if v and st is None:
            st = i
        elif not v and st is not None:
            if i - st >= p['min_len']:
                regs.append((st, i))
            st = None
    if st is not None and len(low) - st >= p['min_len']:
        regs.append((st, len(low)))
    return regs

def walk_back(rallies, idx, p):
    """rallies[idx] (長大セグメント) の開始から、短いセグメント+短い
    ギャップを遡り、最後の実ラリー終了時刻を返す。"""
    j = idx - 1
    while j >= 0:
        a, b = rallies[j]
        if b - a >= p['walk_seg']:
            return b
        if j == 0:
            return a
        gap = a - rallies[j - 1][1]
        if gap >= p['walk_gap']:
            return b
        j -= 1
    return rallies[0][0]

def run(name, p, verbose=True):
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    dur = float(times[-1])
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = gt['boundaries_game_end']
    durs = np.array([b - a for a, b in rallies])
    LS = max(p['ls_min'], float(np.percentile(durs, p['ls_pct'])))
    regs = build_regions(rallies, dur, p)
    # 候補イベント (時刻順): (sort_key, kind, pred_time, detail)
    events = []
    for a, b in regs:
        prev = [r for r in rallies if r[1] <= a + 2]
        pred = prev[-1][1] if prev else float(a)
        events.append((a, 'R', pred, f"領域 {a}-{b} (len {b-a})"))
    for i, (a, b) in enumerate(rallies):
        if b - a >= LS:
            pred = walk_back(rallies, i, p)
            events.append((a, 'S', pred, f"長大セグメント {a:.0f}-{b:.0f} ({b-a:.0f}s, LS={LS:.0f}) -> 遡行 {pred:.0f}"))
    events.sort(key=lambda e: e[0])
    preds = []
    last_pred = float(times[0])
    used_pred_times = []
    for key, kind, pred, detail in events:
        cnt = sum(1 for r in rallies if last_pred <= r[0] < pred)
        gate = p['cnt_region'] if kind == 'R' else p['cnt_longseg']
        if cnt >= gate and all(abs(pred - u) > 30 for u in used_pred_times):
            preds.append((pred, None, f"{kind}: {detail}, 本数{cnt}"))
            used_pred_times.append(pred)
            last_pred = pred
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
        print(f"=== v10 {name}: LS={LS:.0f} 予測 {len(preds)} TP {tp} FP {len(fps)} "
              f"precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} (誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'params': p, 'LS': LS, 'n_rallies': len(rallies),
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}

if __name__ == '__main__':
    import itertools
    mode = sys.argv[1] if len(sys.argv) > 1 else 'final'
    if mode == 'sweep':
        results = []
        for cnt_r, cnt_s, ml in itertools.product([24, 28, 32], [18, 22, 26], [15, 18]):
            p = dict(BASE, cnt_region=cnt_r, cnt_longseg=cnt_s, min_len=ml)
            outs = [run(n, p, verbose=False) for n in ('pool2', 'hillerod')]
            tp = sum(o['tp'] for o in outs); fp = sum(o['fp'] for o in outs)
            gt_n = sum(len(o['gt']) for o in outs)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / gt_n
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            print(f"cntR={cnt_r} cntS={cnt_s} minlen={ml}: "
                  f"pool2 P{outs[0]['precision']:.2f}/R{outs[0]['recall']:.2f} "
                  f"hillerod P{outs[1]['precision']:.2f}/R{outs[1]['recall']:.2f} "
                  f"combined P{prec:.2f}/R{rec:.2f} F1 {f1:.2f}")
            results.append((f1, cnt_r, cnt_s, ml))
        results.sort(reverse=True)
        print('best:', results[0])
    else:
        for n in ('pool2', 'hillerod'):
            out = run(n, BASE)
            (ROOT / f'runs/v10/{n}_v10.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
            print(f'saved runs/v10/{n}_v10.json')
