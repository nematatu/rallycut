#!/usr/bin/env python3
"""v18 手順1 (改訂): 選手クラスタ選出を時間ブロックごとの
「ブロック内コート滞在時間 (トラックレット実測)」で行う。

初版 (v18_identity.py) は検出ラベル付けによる在席時間で選んだが、
ラベル吸収の偏りで hillerod の id6/id15 (実選手) が落ち、
M1 の F ラリーが 22->15 に減るなど逆効果だった。改訂版は
v15_cluster.agglomerative を再実行してクラスタのフレーム位置を
直接持ち、v15 と同じコートマスク accept でブロック内 court_sec
を測る (全編 court_sec 順だった v15 SEL の局所化)。

ブロック: ベースラインラリーのギャップ >= 60s で分割、240s 未満は統合。
品質ゲート (着席者除外) は v15 SEL と同じ spd>=0.15 / spread>=60。
ブロックごとに court_sec >= 45s の上位6件、全ブロックの和集合が選手集合。
再現性チェック: 再計算した全編 court_sec が保存済み clusters.json と
一致することを確認してから使う。
"""
import sys, json, pickle
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18

OUT = ROOT / 'runs' / 'v18'
QUAL = dict(spd_min=0.15, spread_min=60.0)
BLOCK = dict(gap=60.0, min_block=240.0, court_min=45.0, kmax=6)


def recompute_clusters(name):
    """v15_cluster と同一手順でクラスタを再計算し、保存済み統計と照合。"""
    import eval_v9
    import pipeline_v12
    from pipeline_v9 import CFG
    from segment_v9 import track_players
    from v15_cluster import agglomerative
    from v15_identity import load_candidates
    with open(ROOT / 'runs/v15' / f'{name}_tracklets.pkl', 'rb') as f:
        data = pickle.load(f)
    times, tracklets = data['times'], data['tracklets']
    det = eval_v9.load_chunks(CFG[name]['det'])
    _, btracks = track_players(det, CFG[name]['min_h'], CFG[name]['y2_min'],
                               CFG[name]['y2_max'])
    mask, _ = pipeline_v12.estimate_mask(btracks, 0.85)
    accept = pipeline_v12.make_accept(mask)
    clus = agglomerative(tracklets, 0.30, 0.55)
    dt = float(np.median(np.diff(times)))
    saved = {s['id']: s for s in
             json.loads((ROOT / 'runs/v15' / f'{name}_clusters.json').read_text())['clusters']}
    cents_saved = {int(k): np.array(v, np.float32) for k, v in
                   json.loads((ROOT / 'runs/v15' / f'{name}_clusters.json').read_text())['cents'].items()}
    out = []
    ok_all = True
    for cid, c in enumerate(clus):
        hs = []
        for mi in c.members:
            hs.extend(float(x) for x in tracklets[mi]['h'])
        n_court = sum(1 for f, ps in c.fpos.items()
                      if any(accept(x, y) for (x, y, hh) in ps))
        court_sec = n_court * dt
        steps, allx, ally = [], [], []
        for mi in c.members:
            tr = tracklets[mi]
            if len(tr['frames']) > 1:
                dsp = np.hypot(np.diff(tr['cx']), np.diff(tr['cy'])) / \
                      ((tr['h'][:-1] + tr['h'][1:]) / 2) / dt
                steps.extend(float(x) for x in dsp)
            allx.extend(float(x) for x in tr['cx'])
            ally.extend(float(x) for x in tr['cy'])
        mean_speed = float(np.mean(steps)) if steps else 0.0
        spread = float(np.std(allx) + np.std(ally)) if allx else 0.0
        sv = saved.get(cid)
        match = sv is not None and abs(sv['court_sec'] - court_sec) < 2.0
        if not match:
            ok_all = False
        court_frames = sorted(f for f, ps in c.fpos.items()
                              if any(accept(x, y) for (x, y, hh) in ps))
        out.append(dict(id=cid, court_sec=court_sec, mean_speed=mean_speed,
                        spread=spread, hist=c.hist, court_frames=court_frames,
                        saved_match=bool(match)))
    print(f'{name}: clusters recomputed {len(out)}, saved-stats match: {ok_all}')
    return times, out, dt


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


def main():
    C18.inject()
    from v15_identity import load_candidates, assign_tracks
    from v15_assign import SEL
    for name in C18.VIDEOS_ALL:
        times, clus, dt = recompute_clusters(name)
        l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
        base_rallies = [tuple(map(float, r)) for r in l1['rallies_base']]
        dur = float(times[-1])
        blocks = blocks_from_rallies(base_rallies, dur)
        qual = [c for c in clus if c['mean_speed'] >= QUAL['spd_min']
                and c['spread'] >= QUAL['spread_min']]
        per_block, union = [], []
        for (b0, b1) in blocks:
            cand = []
            for c in qual:
                sec = sum(1 for f in c['court_frames']
                          if b0 <= times[f] < b1) * dt
                if sec >= BLOCK['court_min']:
                    cand.append((c['id'], sec))
            cand.sort(key=lambda x: -x[1])
            pick = cand[:BLOCK['kmax']]
            per_block.append(dict(block=[b0, b1],
                                  picks=[dict(id=i, court_sec=round(s)) for i, s in pick],
                                  qual_in_block=len(cand)))
            for i, s in pick:
                if i not in union:
                    union.append(i)
        total = {c['id']: c['court_sec'] for c in clus}
        union.sort(key=lambda i: -total[i])
        old = [s for s in json.loads((ROOT / 'runs/v15' / f'{name}_clusters.json').read_text())['clusters']
               if s['court_sec'] >= SEL['court_min'] and s['mean_speed'] >= SEL['spd_min']
               and s['spread'] >= SEL['spread_min']]
        old = [s['id'] for s in sorted(old, key=lambda s: -s['court_sec'])[:SEL['kmax']]]
        by_id = {c['id']: c for c in clus}
        main_stats = [dict(id=i, hist=by_id[i]['hist'].tolist()) for i in union]
        t2, cands = load_candidates(name)
        assert len(t2) == len(times)
        id_tracks, det_label, n_cand = assign_tracks(times, cands, main_stats)
        np.savez_compressed(OUT / f'{name}_idtracks.npz', times=times,
                            tracks=id_tracks, sel_ids=np.array(union),
                            det_label=det_label)
        info = dict(video=name, method='tracklet block court_sec', qual=QUAL,
                    block=BLOCK, blocks=per_block, sel_ids=union, old_sel_ids=old)
        (OUT / f'{name}_selection.json').write_text(
            json.dumps(info, ensure_ascii=False, indent=1))
        print(f"== {name}: blocks {len(blocks)} {[(round(a), round(b)) for a, b in blocks]}")
        print(f"   old SEL {old}")
        print(f"   v18 SEL ({len(union)}): {union}")
        for pb in per_block:
            print(f"   block {pb['block'][0]:.0f}-{pb['block'][1]:.0f}: "
                  f"picks {[(p['id'], p['court_sec']) for p in pb['picks']]}")
    print('saved runs/v18/*_idtracks.npz / *_selection.json (identity2)')


if __name__ == '__main__':
    main()
