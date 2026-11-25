#!/usr/bin/env python3
"""v18 手順1: 選手クラスタ選出を「全編一括 (SEL 上位6件)」から
「時間ブロックごと」に変える。

v17 の敗因: irish はウィンドウ内に選手10人 (シングルス6+ダブルス4)
+ 断片化があり、全編一括の上限6件では試合2の選手 (例 id26:
span 1956-3370, court 550s) が court_sec の全編順位で漏れた。

v18 の選出 (全動画共通パラメータ):
 - 品質ゲート (着席者の除外): mean_speed >= 0.15 かつ spread >= 60
   (v15 SEL と同じ値。irish の線審・審判クラスタは spd 0.02-0.08 で
   ここで落ちることを v17 診断で確認済み)。
 - 時間ブロック: ベースラインラリーのギャップ >= 120s で分割し、
   240s 未満のブロックは次と統合。試合ごとに顔ぶれが変わる前提。
 - ブロックごとに、品質ゲート通過クラスタのうちブロック内在席
   (ラベル付き検出が存在する時間) >= 45s のものを在席順に上位6件。
 - 全ブロックの和集合を選手セットとする。
割り当ては v15_identity.assign_tracks をそのまま使い、恒常トラックを
runs/v18/<name>_idtracks.npz に出す。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18

OUT = ROOT / 'runs' / 'v18'
OUT.mkdir(parents=True, exist_ok=True)

QUAL = dict(spd_min=0.15, spread_min=60.0)
BLOCK = dict(gap=120.0, min_block=240.0, pres_min=45.0, kmax=6)


def blocks_from_rallies(rallies, dur):
    cuts = [0.0]
    for (a1, b1), (a2, b2) in zip(rallies[:-1], rallies[1:]):
        if a2 - b1 >= BLOCK['gap']:
            cuts.append((b1 + a2) / 2)
    cuts.append(dur)
    blocks = [[cuts[i], cuts[i + 1]] for i in range(len(cuts) - 1)]
    merged = []
    for b in blocks:
        if merged and b[1] - b[0] < BLOCK['min_block']:
            merged[-1][1] = b[1]
        else:
            merged.append(list(b))
    if len(merged) >= 2 and merged[-1][1] - merged[-1][0] < BLOCK['min_block']:
        merged[-2][1] = merged[-1][1]
        merged.pop()
    return [tuple(b) for b in merged]


def select_players(name, cents, stats, times, pres, dt, blocks):
    qual = [cid for cid, s in stats.items()
            if s['mean_speed'] >= QUAL['spd_min'] and s['spread'] >= QUAL['spread_min']]
    per_block = []
    union = []
    for (b0, b1) in blocks:
        f0 = int(np.searchsorted(times, b0))
        f1 = int(np.searchsorted(times, b1))
        cand = []
        for cid in qual:
            n = len([f for f in pres[cid] if f0 <= f < f1])
            sec = n * dt
            if sec >= BLOCK['pres_min']:
                cand.append((cid, sec))
        cand.sort(key=lambda x: -x[1])
        pick = cand[:BLOCK['kmax']]
        per_block.append(dict(block=[b0, b1],
                              picks=[dict(id=c, pres_sec=round(s)) for c, s in pick],
                              qual_in_block=len(cand)))
        for c, s in pick:
            if c not in union:
                union.append(c)
    total_pres = {cid: len(pres[cid]) * dt for cid in union}
    union.sort(key=lambda c: -total_pres[c])
    return union, per_block, qual


def main():
    C18.inject()
    from v15_identity import load_candidates, assign_tracks
    from v15_assign import SEL
    for name in C18.VIDEOS_ALL:
        cj, cents, stats = C18.load_clusters(name)
        times, cands, labels, dt = C18.label_detections(name, cents)
        pres = C18.presence_frames(labels, sorted(cents.keys()))
        l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
        base_rallies = [tuple(map(float, r)) for r in l1['rallies_base']]
        dur = float(times[-1])
        blocks = blocks_from_rallies(base_rallies, dur)
        sel, per_block, qual = select_players(name, cents, stats, times, pres, dt, blocks)
        # 旧 SEL (全編一括) との比較
        old = [s for s in cj['clusters']
               if s['court_sec'] >= SEL['court_min'] and s['mean_speed'] >= SEL['spd_min']
               and s['spread'] >= SEL['spread_min']]
        old = [s['id'] for s in sorted(old, key=lambda s: -s['court_sec'])[:SEL['kmax']]]
        main_stats = [dict(stats[i], hist=cents[i].tolist()) for i in sel]
        id_tracks, det_label, n_cand = assign_tracks(times, cands, main_stats)
        np.savez_compressed(OUT / f'{name}_idtracks.npz', times=times,
                            tracks=id_tracks, sel_ids=np.array(sel),
                            det_label=det_label)
        info = dict(video=name, qual=QUAL, block=BLOCK, blocks=per_block,
                    sel_ids=sel, old_sel_ids=old,
                    total_pres_sec={str(c): round(len(pres[c]) * dt) for c in sel})
        (OUT / f'{name}_selection.json').write_text(
            json.dumps(info, ensure_ascii=False, indent=1))
        pres_ratio = [round(float((id_tracks[k, :, 3] > 0).mean()), 2)
                      for k in range(len(sel))]
        print(f"== {name}: blocks {len(blocks)} "
              f"{[(round(a), round(b)) for a, b in blocks]}")
        print(f"   qual {len(qual)} clusters, old SEL {old}")
        print(f"   v18 SEL ({len(sel)}): {sel}  present {pres_ratio}")
        for pb in per_block:
            print(f"   block {pb['block'][0]:.0f}-{pb['block'][1]:.0f}: "
                  f"picks {[(p['id'], p['pres_sec']) for p in pb['picks']]}")
    print('saved runs/v18/*_idtracks.npz / *_selection.json')


if __name__ == '__main__':
    main()
