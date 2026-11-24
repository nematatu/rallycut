#!/usr/bin/env python3
"""v10 探索 v6: 1秒活動系列を平滑し、低被覆「領域」を抽出して
GT/難例と対照する。領域 = 平滑被覆率 (窓20s) が 0.5 未満の区間のうち
長さ >= 15s のもの。境界候補は領域開始直前のラリー終了。"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v9 import track_players, speed_series, rallies_burst
from eval_v9 import load_chunks
from pipeline_v9 import CFG, L1

KNOWN_NONBOUND = {
    'pool2': [(185, 'G1インターバル'), (705, 'G2インターバル'), (1200, 'G3インターバル(チェンジ有)')],
    'hillerod': [(1684, 'M1G1内停止'), (2006, 'M1G2内停止'), (2815, 'M2G1内停止'),
                 (2973, 'M2G1内停止'), (3120, 'M2G1内停止')],
}
ZONE = {'hillerod': (3542, 3629)}

def regions_from_activity(rallies, dur, win=20, thr=0.5, min_len=15):
    act = np.zeros(int(dur) + 1)
    for a, b in rallies:
        act[int(a):int(b) + 1] = 1
    k = np.ones(win) / win
    sm = np.convolve(act, k, mode='same')
    low = sm < thr
    regs = []
    st = None
    for i, v in enumerate(low):
        if v and st is None:
            st = i
        elif not v and st is not None:
            if i - st >= min_len:
                regs.append((st, i))
            st = None
    if st is not None and len(low) - st >= min_len:
        regs.append((st, len(low)))
    return regs, sm

def analyze(name):
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = gt['boundaries_game_end']
    dur = float(times[-1])
    regs, sm = regions_from_activity(rallies, dur)

    def label(t0, t1):
        for b in bounds:
            if t0 - 35 <= b <= t1 + 10:
                return f"GT{b}"
        for t, lab in KNOWN_NONBOUND.get(name, []):
            if t0 - 35 <= t <= t1 + 35:
                return lab
        if name in ZONE and ZONE[name][0] - 5 <= t0 <= ZONE[name][1]:
            return 'ZONE'
        return ''

    def cnt_oracle(gs):
        prev = max([b for b in bounds if b < gs], default=float(times[0]))
        return sum(1 for r in rallies if prev <= r[0] < gs)

    print(f"=== {name}: regions {len(regs)}")
    print(f"{'start':>7} {'end':>7} {'len':>5} {'lastRallyEnd':>12} {'cntO':>4} {'minCov':>6}  label")
    out = []
    for a, b in regs:
        prev_rallies = [r for r in rallies if r[1] <= a + 2]
        last_end = prev_rallies[-1][1] if prev_rallies else 0.0
        print(f"{a:7d} {b:7d} {b-a:5d} {last_end:12.0f} {cnt_oracle(a):4d} {sm[a:b].min():6.2f}  {label(a, b)}")
        out.append(dict(a=int(a), b=int(b), last_rally_end=float(last_end), cnt_oracle=cnt_oracle(a),
                        min_cov=float(sm[a:b].min()), label=label(a, b)))
    (ROOT / f'runs/v10/{name}_regions.json').write_text(json.dumps(out, indent=1))

if __name__ == '__main__':
    analyze(sys.argv[1])
