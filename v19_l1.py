#!/usr/bin/env python3
"""v19 手順1: ラリー定義を「共同活動」ベースに変える。

背景 (v18 の敗因): 変種F (誰か1人の最大速度) では、選手集合が増えた
分だけポイント間の歩行・復帰が「選手の動き」として残り、速度の谷が
消えてラリーが融合した (hillerod GT2152 付近で実証)。

v19 の定義: ラリーは「対戦相手同士の共同活動が続いている時間」だけ
持続する。土台は v18 F ラリー (max 信号、pool2 sep 0.90 を持つ) とし、
その内部で共同活動が joint_lo 未満のまま split_dur 以上続く区間
(= 片側だけが動いている時間) があれば、そこでラリーを分割する。
1人だけの歩行・復帰ではラリーは持続しない。

共同活動信号: 恒常IDトラック (runs/v18/*_idtracks.npz) を、在ラリー
 (v18 F) 中の present 位置の 2-means で得た2つのホーム中心に割り当て、
サイド別最大速度の min を取る (不在=0 の v15 意味論、長期補間なし)。
サイド割当は bbox 中心 cy の1次元分割ではなく2次元ホーム中心への
最近傍 (pool2 では両選手の中心 cy がほぼ一致し1次元分割が無効なため)。

出力: runs/v19/<name>_l1.npz (rallies_f = 分割後のラリー列、
rallies_base = v18 F ラリー列) / <name>_l1stats.json。
併せて純粋 joint 定義 (コア方式) の pool2 sep を試行記録として出す。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18

OUT = ROOT / 'runs' / 'v19'
OUT.mkdir(parents=True, exist_ok=True)

# 全動画共通パラメータ
JOINT = dict(joint_lo=0.35, split_dur=3.0, win=2.5, min_piece=1.2)


def home_centers(times, tracks, rallies):
    """在ラリー中の present 位置を 2-means し、2つのホーム中心を返す。"""
    pres = tracks[:, :, 3] > 0
    m = np.zeros(len(times), bool)
    for a, b in rallies:
        m |= (times >= a) & (times <= b)
    pts = np.concatenate([tracks[k, m & pres[k], :2]
                          for k in range(tracks.shape[0])])
    c = np.array([np.percentile(pts, 25, axis=0),
                  np.percentile(pts, 75, axis=0)])
    for _ in range(100):
        dd = ((pts[:, None, :] - c[None]) ** 2).sum(axis=2)
        lab = dd.argmin(axis=1)
        nc = np.array([pts[lab == s].mean(axis=0) if (lab == s).any()
                       else c[s] for s in range(2)])
        if np.allclose(nc, c):
            break
        c = nc
    return c


def winmax(x, wf):
    from numpy.lib.stride_tricks import sliding_window_view
    if wf <= 1:
        return x
    pad = wf // 2
    xp = np.pad(x, pad, mode='edge')
    return sliding_window_view(xp, wf).max(axis=1)[:len(x)]


def joint_signal(times, tracks, centers, win=2.5):
    """両サイド共同活動: サイド別 (最近傍ホーム中心) 最大速度を窓内
    max したものの min。「直近 win 秒以内に両サイドとも活動したか」。
    瞬時 min は片方が静止する通常のラリーでも 0 になるため窓を使う。"""
    from v15_assign import speed_series_k
    spd = speed_series_k(times, tracks)
    pres = tracks[:, :, 3] > 0
    pos = tracks[:, :, :2]
    dist = ((pos[:, :, None, :] - centers[None, None]) ** 2).sum(axis=3)
    side_of = dist.argmin(axis=2)
    side_spd = np.zeros((2, len(times)))
    for s in range(2):
        m = pres & (side_of == s)
        side_spd[s] = np.where(m, spd, -1.0).max(axis=0)
    side_spd[side_spd < 0] = 0.0
    dt = float(np.median(np.diff(times)))
    wf = int(round(win / dt)) | 1
    joint = np.minimum(winmax(side_spd[0], wf), winmax(side_spd[1], wf))
    return joint, side_spd, spd


def split_rallies(times, rallies, joint, p=JOINT):
    """F ラリーから共同活動消失区間 (joint < lo が dur 以上) を切り取る。
    残ったピースのうち min_piece 以上をラリーとして残す (1つも残ら
    なければ元のラリーを維持)。消失区間がラリー端にかかる場合は
    トリムとして作用する。グリッド実測 (EVALUATION v19 節):
    生 min では消失が頻繁すぎてエッジを失い sep が下がったため、
    窓版 joint + 除去方式を採用した。"""
    dt = float(np.median(np.diff(times)))
    out = []
    n_split = 0
    for a, b in rallies:
        ia = int(np.searchsorted(times, a))
        ib = int(np.searchsorted(times, b))
        if ib - ia < 3:
            out.append((a, b))
            continue
        low = joint[ia:ib] < p['joint_lo']
        spans = []
        st = None
        for j, v in enumerate(low):
            if v and st is None:
                st = j
            elif not v and st is not None:
                spans.append((st, j)); st = None
        if st is not None:
            spans.append((st, len(low)))
        cuts = [(ia + s0, ia + s1) for s0, s1 in spans
                if (s1 - s0) * dt >= p['split_dur']]
        if not cuts:
            out.append((a, b))
            continue
        pieces = []
        cur = ia
        for s0, s1 in cuts:
            pieces.append((cur, s0))
            cur = s1
        pieces.append((cur, ib))
        kept = [(float(times[p0]), float(times[min(p1, len(times) - 1)]))
                for p0, p1 in pieces
                if (p1 - p0) * dt >= p['min_piece']]
        if kept:
            if len(kept) > 1 or kept != [(a, b)]:
                n_split += 1
            out.extend(kept)
        else:
            out.append((a, b))
    return out, n_split


def rallies_joint_core(times, joint, allmax, act=0.5, gap=1.2,
                       min_rally=1.8, burst_v=0.9):
    """純粋 joint 定義 (試行記録用): joint のバーストをラリーとする。"""
    T = len(times)
    dt = float(times[1] - times[0])
    on = joint > act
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
    return [(float(times[a]), float(times[min(b, T - 1)]))
            for a, b in merged
            if (b - a) * dt >= min_rally and allmax[a:b].max() >= burst_v]


def main():
    C18.inject()
    import v16_l1
    from v15_assign import BANDS, in_bands
    from segment_v9 import evaluate_points
    gt_pts = json.loads((ROOT / 'gt/points_pool2.json').read_text())
    ends = [p['t'] for p in gt_pts['point_ends']]
    for name in C18.VIDEOS_ALL:
        l1 = np.load(ROOT / 'runs' / 'v18' / f'{name}_l1.npz')
        times = l1['times']
        rallies_f18 = [tuple(map(float, r)) for r in l1['rallies_f']]
        idz = np.load(ROOT / 'runs' / 'v18' / f'{name}_idtracks.npz')
        itimes, itracks = idz['times'], idz['tracks']
        assert len(itimes) == len(times)
        cen = home_centers(itimes, itracks, rallies_f18)
        joint, side_spd, spd = joint_signal(itimes, itracks, cen)
        rallies19, n_split = split_rallies(times, rallies_f18, joint)
        # rallies_f は構造ラリー (v18 F) を入れる: 選択器の cnt/rest と
        # 候補生成は構造ラリーの統計に較正されており、分割ラリーへの
        # 全面差し替えは候補統計 (LS・S候補・quiet span) を壊すことを
        # 実測した (runs/v19/grid_v19.json, 最良でも P0.27/R0.27)。
        # 分割ラリーは rallies_split として併記し、J 候補の生成に使う。
        np.savez_compressed(OUT / f'{name}_l1.npz', times=times,
                            tracks=l1['tracks'],
                            rallies_f=np.array(rallies_f18),
                            rallies_split=np.array(rallies19),
                            rallies_base=np.array(rallies_f18),
                            joint=joint, centers=cen)
        sf = v16_l1.stats_of(name, rallies19)
        sb = v16_l1.stats_of(name, rallies_f18)
        ff, fm = in_bands(rallies19, BANDS[name])
        bf, bm = in_bands(rallies_f18, BANDS[name])
        extra = {}
        if name == 'pool2':
            ev = evaluate_points(rallies19, ends, (9.0, 1442.0),
                                 censored_windows=[(276, 312)])
            ev18 = evaluate_points(rallies_f18, ends, (9.0, 1442.0),
                                   censored_windows=[(276, 312)])
            pres = itracks[:, :, 3] > 0
            allmax = np.where(pres, spd, 0.0).max(axis=0)
            core = rallies_joint_core(itimes, joint, allmax)
            evc = evaluate_points(core, ends, (9.0, 1442.0),
                                  censored_windows=[(276, 312)])
            extra = dict(sep=ev['separation_rate'],
                         contam=ev['contamination_rate'],
                         sep_v18=ev18['separation_rate'],
                         contam_v18=ev18['contamination_rate'],
                         sep_joint_core=evc['separation_rate'],
                         contam_joint_core=evc['contamination_rate'],
                         n_joint_core=len(core))
        print(f"== {name}: v19 rallies {len(rallies19)} (v18F {len(rallies_f18)}), "
              f"split {n_split}件, centers {cen.round(0).tolist()}")
        print(f"   LS {sf['LS']:.1f} (v18F {sb['LS']:.1f}), "
              f"GT区間本数 {sf['seg_counts']} (v18F {sb['seg_counts']})")
        print(f"   休憩帯 full {ff} mid {fm} (v18F full {bf} mid {bm}) {extra}")
        (OUT / f'{name}_l1stats.json').write_text(json.dumps(
            dict(video=name, v19=sf, v18F=sb, band_v19=[ff, fm],
                 band_v18=[bf, bm], n_split=n_split,
                 centers=cen.tolist(), **extra),
            ensure_ascii=False, indent=1))
    print('saved runs/v19/*_l1.npz / *_l1stats.json')


if __name__ == '__main__':
    main()
