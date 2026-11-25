#!/usr/bin/env python3
"""v19 探索: 恒常IDトラック (runs/v18/*_idtracks.npz) から
「両サイド共同活動」信号を作り、ラリー分離の挙動を測る。

信号の定義:
 - 各選択IDの速度系列 (v15_assign.speed_series_k、不在=0)
 - フレームごとに present な ID を net_split (cy) で両サイドに分け、
   サイド速度 = そのサイドの present ID の最大速度
 - joint_side = min(side_near, side_far)  … 両サイドが同時に動いた分だけ残る
 - joint_pair = 区間ごとの対戦ペア (在席率上位2ID) の min 速度
ラリー化は joint のバースト・クラスタリング (rallies_burst と同じ
マージ規則を joint 信号に適用)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18


def load_id(name):
    d = np.load(ROOT / 'runs' / 'v18' / f'{name}_idtracks.npz')
    return d['times'], d['tracks'], [int(x) for x in d['sel_ids']]


def side_signals(times, tracks, split):
    """(joint_side, side_max, allmax, spd) を返す。"""
    from v15_assign import speed_series_k
    spd = speed_series_k(times, tracks)
    K, T = tracks.shape[0], len(times)
    pres = tracks[:, :, 3] > 0
    cy = tracks[:, :, 1]
    side_spd = np.zeros((2, T))
    for s in range(2):
        m = pres & ((cy > split) if s == 1 else (cy <= split))
        v = np.where(m, spd, -1.0)
        side_spd[s] = v.max(axis=0)
    side_spd[side_spd < 0] = 0.0
    joint = np.minimum(side_spd[0], side_spd[1])
    allmax = np.where(pres, spd, 0.0).max(axis=0)
    return joint, side_spd, allmax, spd


def pair_signal(times, tracks, spd, win=120.0, step=10.0):
    """スライディング窓ごとに在席率上位2IDを対戦ペアとし joint=min を作る。"""
    T = len(times)
    pres = tracks[:, :, 3] > 0
    joint = np.zeros(T)
    t0, t1 = float(times[0]), float(times[-1])
    edges = np.arange(t0, t1, step)
    for e in edges:
        m = (times >= e) & (times < e + win)
        if m.sum() < 10:
            continue
        frac = pres[:, m].mean(axis=1)
        top = np.argsort(-frac)[:2]
        if frac[top[1]] < 0.15:
            continue
        seg = (times >= e) & (times < e + step)
        a, b = top
        joint[seg] = np.minimum(
            np.where(pres[a, seg], spd[a, seg], 0.0),
            np.where(pres[b, seg], spd[b, seg], 0.0))
    return joint


def rallies_joint(times, joint, allmax, act_joint=0.30, gap=2.5,
                  min_rally=1.8, smooth_k=3, burst_v=0.9):
    from segment_v9 import smooth
    T = len(times)
    dt = float(times[1] - times[0])
    js = smooth(joint, smooth_k)
    on = js > act_joint
    runs = []
    st = None
    for i, v in enumerate(on):
        if v and st is None:
            st = i
        elif not v and st is not None:
            runs.append([st, i]); st = None
    if st is not None:
        runs.append([st, len(on)])
    if not runs:
        return []
    merged = [runs[0]]
    for r in runs[1:]:
        if (r[0] - merged[-1][1]) * dt <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    out = []
    for a, b in merged:
        if (b - a) * dt < min_rally:
            continue
        if allmax[a:b].max() < burst_v:
            continue
        out.append((float(times[a]), float(times[min(b, T - 1)])))
    return out


def main():
    C18.inject()
    import v16_features as F
    from segment_v9 import evaluate_points
    gt_pts = json.loads((ROOT / 'gt/points_pool2.json').read_text())
    ends = [p['t'] for p in gt_pts['point_ends']]
    for name in C18.VIDEOS_ALL:
        times, tracks, sel = load_id(name)
        l1 = np.load(ROOT / 'runs' / 'v18' / f'{name}_l1.npz')
        rallies_v18 = [tuple(map(float, r)) for r in l1['rallies_f']]
        split = F.net_split(times, tracks, rallies_v18)
        joint, side_spd, allmax, spd = side_signals(times, tracks, split)
        jp = pair_signal(times, tracks, spd)
        print(f"== {name}: sel {sel}, split {split:.0f}, "
              f"joint>0.3 frac {(joint > 0.3).mean():.2f}, "
              f"pair>0.3 frac {(jp > 0.3).mean():.2f}")
        if name == 'pool2':
            for tag, js in (('side', joint), ('pair', jp)):
                for act in (0.25, 0.30, 0.35, 0.40):
                    for gap in (1.2, 2.5, 4.0):
                        rl = rallies_joint(times, js, allmax, act, gap)
                        ev = evaluate_points(rl, ends, (9.0, 1442.0),
                                             censored_windows=[(276, 312)])
                        print(f"  {tag} act {act} gap {gap}: n {len(rl)} "
                              f"sep {ev['separation_rate']:.3f} "
                              f"contam {ev['contamination_rate']:.3f}")
        if name == 'hillerod':
            # GT2152 付近 (1980-2260) の信号を v18 F ラリーと比較
            for lo, hi in ((1980, 2260),):
                m = (times >= lo) & (times <= hi)
                print(f"  [{lo}-{hi}] joint mean {joint[m].mean():.2f} "
                      f"max {joint[m].max():.2f}, "
                      f"v18F rallies in window: "
                      f"{[(round(a), round(b)) for a, b in rallies_v18 if b >= lo and a <= hi]}")
                rl = rallies_joint(times, joint, allmax, 0.30, 2.5)
                print(f"  joint rallies in window: "
                      f"{[(round(a), round(b)) for a, b in rl if b >= lo and a <= hi]}")


if __name__ == '__main__':
    main()
