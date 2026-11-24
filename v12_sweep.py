#!/usr/bin/env python3
"""v12 スイープ: マスク付き L1 を1回だけ計算し、ゲート設計の組合せを
3動画で一括評価する。全試行を runs/v12/sweep_results.json に記録する。"""
import sys, json, itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v12
from pipeline_v12 import get_rallies, P12
from pipeline_v10 import BASE, build_regions, walk_back
from segment_v8 import evaluate
from pipeline_v9 import CFG

NAMES = ('pool2', 'hillerod', 'gltc')
base = dict(BASE, min_len=15)

def merged_count(rallies, merge_gap):
    n = 1
    for (a1, b1), (a2, b2) in zip(rallies[:-1], rallies[1:]):
        if a2 - b1 > merge_gap:
            n += 1
    return n

def prepare(name):
    times, trB, rallies, mask = get_rallies(name, P12)
    dur = float(times[-1])
    gt = json.loads((ROOT / CFG[name]['gt']).read_text())
    bounds = gt['boundaries_game_end']
    durs = np.array([b - a for a, b in rallies])
    LS = max(base['ls_min'], float(np.percentile(durs, base['ls_pct'])))
    act = np.zeros(int(dur) + 1)
    for a, b in rallies:
        act[int(a):int(b) + 1] = 1
    sm = np.convolve(act, np.ones(base['win']) / base['win'], mode='same')
    regs = build_regions(rallies, dur, base)
    reg_lens = np.array([b - a for a, b in regs])
    events = []
    for a, b in regs:
        idx = [i for i, r in enumerate(rallies) if r[1] <= a + 2]
        pred = rallies[idx[-1]][1] if idx else float(a)
        prev3 = max((rallies[j][1] - rallies[j][0] for j in idx[-3:]), default=0.0)
        events.append((a, 'R', float(pred), float(sm[a:b].min()), prev3, b - a))
    for i, (a, b) in enumerate(rallies):
        if b - a >= LS:
            pred = walk_back(rallies, i, base)
            land = [r for r in rallies if abs(r[1] - pred) < 0.01]
            ld = (land[0][1] - land[0][0]) if land else 0.0
            events.append((a, 'S', float(pred), a - pred, ld, b - a))
    events.sort(key=lambda e: e[0])
    return {'name': name, 'times': times, 'rallies': rallies, 'bounds': bounds,
            'LS': LS, 'events': events, 'reg_lens': reg_lens}

def scan(prep, gates, f_v, region_len_max):
    rallies, events = prep['rallies'], prep['events']
    LS = prep['LS']
    preds = []
    last_pred = float(prep['times'][0]); last_acc = -1e9
    for key, kind, pred, f1, f2, ln in events:
        if kind == 'R' and ln > region_len_max:
            continue
        if preds and pred - last_acc < 45.0:
            continue
        cnt = sum(1 for r in rallies if last_pred <= r[0] < pred)
        cr = cnt / f_v
        ok = False
        if kind == 'R':
            if cr >= gates[0] and f1 <= 0.20:
                ok = True
            elif f2 >= LS and cr >= gates[1]:
                ok = True
        else:
            if cr >= gates[2] and f1 >= 8.0 and f2 < 0.6 * LS:
                ok = True
        if ok:
            preds.append((pred, None, f"{kind} cnt{cnt} rel{cr:.1f}"))
            last_pred = pred; last_acc = pred
    tp, fps, hit, prec, rec = evaluate([(t, g, r) for t, g, r in preds], prep['bounds'])
    return tp, len(fps), prec, rec, preds

def main():
    preps = {n: prepare(n) for n in NAMES}
    for n, pr in preps.items():
        print(f"{n}: rallies {len(pr['rallies'])} LS {pr['LS']:.0f} regions {len(pr['reg_lens'])} "
              f"reglen p90 {np.percentile(pr['reg_lens'], 90):.0f}")
    results = []
    ests = {'f1.0': lambda rl: 1.0,
            'merge2.5': lambda rl: len(rl) / merged_count(rl, 2.5),
            'merge3': lambda rl: len(rl) / merged_count(rl, 3.0),
            'merge4': lambda rl: len(rl) / merged_count(rl, 4.0)}
    gate_sets = [(30, 20, 18), (26, 18, 16), (24, 16, 14), (22, 15, 13), (20, 14, 12)]
    len_rules = {'gap99x2.2cap150': lambda pr: float(np.clip(np.percentile(
                     [pr['rallies'][i + 1][0] - pr['rallies'][i][1] for i in range(len(pr['rallies']) - 1)], 99) * 2.2, 60, 150)),
                 'regp90x1.7cap90': lambda pr: float(np.clip(np.percentile(pr['reg_lens'], 90) * 1.7, 60, 90)),
                 'regp90x1.7cap120': lambda pr: float(np.clip(np.percentile(pr['reg_lens'], 90) * 1.7, 60, 120)),
                 'fixed60': lambda pr: 60.0}
    for est_name, est_fn in ests.items():
        for gates in gate_sets:
            for lr_name, lr_fn in len_rules.items():
                tot_tp = tot_fp = 0; per = {}
                for n, pr in preps.items():
                    f_v = est_fn(pr['rallies'])
                    tp, fp, prec, rec, _ = scan(pr, gates, f_v, lr_fn(pr))
                    tot_tp += tp; tot_fp += fp
                    per[n] = (round(prec, 2), round(rec, 2))
                prec = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
                rec = tot_tp / 9
                f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                results.append({'est': est_name, 'gates': gates, 'len_rule': lr_name,
                                  'combined_P': round(prec, 3), 'combined_R': round(rec, 3),
                                  'F1': round(f1, 3), 'per': per})
                print(f"est={est_name:9s} gates={gates} len={lr_name:16s} -> "
                      f"P {prec:.2f} R {rec:.2f} F1 {f1:.2f}  per {per}")
    results.sort(key=lambda r: -r['F1'])
    (ROOT / 'runs/v12/sweep_results.json').write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print('BEST:', results[0])

if __name__ == '__main__':
    main()
