#!/usr/bin/env python3
"""v10-B: 候補生成は v10-A と同じ (低活動領域 + 長大セグメント)。
組み立てを貪欲走査から DP に置き換える:
 候補境界でラリー列を「ゲーム」に分割し、各ゲームのラリー本数が
 バドミントンの構造 (1ゲームの総ポイント 21-59、検出本数はその前後)
 と整合する分割のうち、候補強度の合計 - 切断ペナルティ が最大のものを選ぶ。
 頭部 (録画開始が試合途中/ウォームアップ) と尾部は本数ペナルティを免除。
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

DP = dict(lam=4.0, n_lo=20, n_hi=55, slope=0.3, hard_lo=10, hard_hi=80, w_cap=3.0)

def candidates(name, p):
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
    # 活動系列 (強度計算用)
    act = np.zeros(int(dur) + 1)
    for a, b in rallies:
        act[int(a):int(b) + 1] = 1
    sm = np.convolve(act, np.ones(p['win']) / p['win'], mode='same')
    cands = []  # dict: pred, kind, w, detail
    for a, b in build_regions(rallies, dur, p):
        prev = [r for r in rallies if r[1] <= a + 2]
        pred = prev[-1][1] if prev else float(a)
        mass = float(np.sum(np.maximum(p['thr'] - sm[a:b], 0)))
        w = min(DP['w_cap'], ((b - a) + mass) / 25.0)
        cands.append(dict(pred=float(pred), kind='R', w=w,
                          detail=f"領域 {a}-{b} (len {b-a}, mass {mass:.0f})"))
    for i, (a, b) in enumerate(rallies):
        if b - a >= LS:
            pred = walk_back(rallies, i, p)
            w = min(DP['w_cap'], (b - a - LS) / 10.0 + (a - pred) / 15.0 + 0.8)
            cands.append(dict(pred=float(pred), kind='S', w=w,
                              detail=f"長大セグメント {a:.0f}-{b:.0f} ({b-a:.0f}s, LS={LS:.0f}) -> 遡行 {pred:.0f}"))
    # pred が近い候補は強い方を残す
    cands.sort(key=lambda c: c['pred'])
    dedup = []
    for c in cands:
        if dedup and c['pred'] - dedup[-1]['pred'] <= 30:
            if c['w'] > dedup[-1]['w']:
                dedup[-1] = c
        else:
            dedup.append(c)
    return rallies, dedup, bounds, LS

def assemble(rallies, cands, dp):
    """DP: 候補位置で切り、ゲーム本数の整合と強度合計を最大化。"""
    N = len(rallies)
    # 各候補のラリーインデックス (pred 未満に開始するラリー数)
    starts = np.array([r[0] for r in rallies])
    nodes = [(0, None)]  # (rally_idx, cand or None)
    for c in cands:
        m = int(np.searchsorted(starts, c['pred'] - 1e-9))
        if 0 < m < N:
            nodes.append((m, c))
    nodes.append((N, None))
    nodes.sort(key=lambda x: x[0])
    # 同じ idx の候補は強い方
    uniq = []
    for m, c in nodes:
        if uniq and uniq[-1][0] == m:
            if c is not None and (uniq[-1][1] is None or c['w'] > uniq[-1][1]['w']):
                uniq[-1] = (m, c)
        else:
            uniq.append((m, c))
    nodes = uniq
    K = len(nodes)
    NEG = -1e18
    best = [NEG] * K
    back = [-1] * K
    best[0] = 0.0
    def count_cost(n, is_head, is_tail):
        if is_head or is_tail:
            return 0.0 if n <= dp['hard_hi'] else NEG
        if n < dp['hard_lo'] or n > dp['hard_hi']:
            return NEG
        if n < dp['n_lo']:
            return -(dp['n_lo'] - n) * dp['slope']
        if n > dp['n_hi']:
            return -(n - dp['n_hi']) * dp['slope']
        return 0.0
    for j in range(1, K):
        mj, cj = nodes[j]
        for i in range(j):
            mi, ci = nodes[i]
            if best[i] == NEG:
                continue
            n = mj - mi
            cc = count_cost(n, is_head=(i == 0), is_tail=(j == K - 1))
            if cc == NEG:
                continue
            w = cj['w'] if cj is not None else 0.0
            lam = dp['lam'] if cj is not None else 0.0
            val = best[i] + cc + w - lam
            if val > best[j]:
                best[j] = val; back[j] = i
    if best[K - 1] == NEG:
        return []
    path = []
    j = K - 1
    while j > 0:
        m, c = nodes[j]
        if c is not None:
            path.append(c)
        j = back[j]
    return list(reversed(path))

def run(name, p, dp, verbose=True):
    rallies, cands, bounds, LS = candidates(name, p)
    chosen = assemble(rallies, cands, dp)
    preds = [(c['pred'], None, f"{c['kind']}: {c['detail']} (w={c['w']:.2f})") for c in chosen]
    tp, fps, hit, prec, rec = evaluate(preds, bounds)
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
        print(f"=== v10-B {name}: LS={LS:.0f} 候補 {len(cands)} 予測 {len(preds)} TP {tp} FP {len(fps)} "
              f"precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} (誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'params': {**p, **dp}, 'LS': LS, 'n_rallies': len(rallies),
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'final'
    if mode == 'sweep':
        import itertools
        results = []
        for lam, slope, nhi in itertools.product([2.0, 4.0, 8.0], [0.3, 0.8], [55, 65]):
            dp = dict(DP, lam=lam, slope=slope, n_hi=nhi)
            outs = [run(n, BASE, dp, verbose=False) for n in ('pool2', 'hillerod')]
            tp = sum(o['tp'] for o in outs); fp = sum(o['fp'] for o in outs)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / 6
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            print(f"lam={lam} slope={slope} n_hi={nhi}: pool2 P{outs[0]['precision']:.2f}/R{outs[0]['recall']:.2f} "
                  f"hillerod P{outs[1]['precision']:.2f}/R{outs[1]['recall']:.2f} combined P{prec:.2f}/R{rec:.2f} F1 {f1:.2f}")
            results.append((f1, lam, slope, nhi))
        results.sort(reverse=True)
        print('best:', results[0])
    else:
        for n in ('pool2', 'hillerod'):
            out = run(n, BASE, DP)
            (ROOT / f'runs/v10/{n}_v10b.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
            print(f'saved runs/v10/{n}_v10b.json')
