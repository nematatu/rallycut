#!/usr/bin/env python3
"""v15: 永続的同一性の構築。

段階1 (build): 候補検出を外見+近接でトラックレット化し、トラックレットを
  服装色ヒストグラムでクラスタリングする。各クラスタの統計 (総滞在 /
  対象コート内滞在 / 中央値 h / 時間範囲) を runs/v15/<name>_clusters.json に出す。
段階2 (assign): 主要クラスタ (main) について、全フレームで外見+位置で
  検出を割り当て、恒常トラック (K, T, 4) を runs/v15/<name>_idtracks.npz に出す。
  併せてベースライン (v9 トラッカー) の各サンプルにクラスタラベルを付け、
  同一性ホップ回数を数える。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from pipeline_v9 import CFG
from segment_v9 import track_players
import pipeline_v12

VIDEOS = {'pool2': 'testdata/pool_match2.mp4',
          'hillerod': 'testdata/hillerod_v7.mp4',
          'gltc': 'testdata/gltc_v11.mp4'}

# トラックレット連結・クラスタリングのパラメータ (全動画共通)
LINK = dict(max_dist_h=1.8, w_hist=1.5, cost_thr=2.0, hist_cap=0.55, min_len=5)
MERGE_THR = 0.30          # トラックレット間ヒスト距離 (1-corr) の合併閾値
OVERLAP_FRAMES = 3        # これを超えて時間重なり+位置が離れていれば合併禁止
OVERLAP_DIST_H = 1.2
# 主要クラスタ選択 (全動画共通)
MAIN = dict(min_court_sec=150.0, rel=0.12, kmax=6)
# 割り当て (全動画共通)
ASSIGN = dict(corr_min=0.50, pos_w=0.35, pos_cap=3.0, pos_memory_sec=10.0)

def hist_corr(a, b):
    """ピアソン相関。ゼロベクトル同士/片方ゼロは 0 を返す。"""
    if a.sum() <= 0 or b.sum() <= 0:
        return 0.0
    aa = a - a.mean(); bb = b - b.mean()
    d = np.sqrt((aa * aa).sum() * (bb * bb).sum())
    return float((aa * bb).sum() / d) if d > 0 else 0.0

def load_candidates(name):
    cfg = CFG[name]
    d = np.load(ROOT / 'runs/v15' / f'{name}_feats.npz')
    boxes, counts, times, feats = d['boxes'], d['counts'], d['times'], d['feats']
    T = len(times)
    cands = []  # per frame: list of dict(slot, cx, cy, h, feat)
    for i in range(T):
        lst = []
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            h = y2 - y1
            if h >= cfg['min_h'] and cfg['y2_min'] <= y2 <= cfg['y2_max']:
                lst.append(dict(slot=j, cx=(x1 + x2) / 2, cy=(y1 + y2) / 2,
                                h=float(h), feat=feats[i, j]))
        cands.append(lst)
    return times, cands

# ---------- 段階1: トラックレット + クラスタリング ----------

def build_tracklets(times, cands):
    dt = float(np.median(np.diff(times)))
    active = []   # list of tracklet dicts being extended
    done = []
    for i, lst in enumerate(cands):
        pairs = []
        for ti, tr in enumerate(active):
            a = tr['last']
            for ci, c in enumerate(lst):
                dist = np.hypot(c['cx'] - a['cx'], c['cy'] - a['cy'])
                ha = (c['h'] + a['h']) / 2
                if dist > LINK['max_dist_h'] * ha:
                    continue
                hd = 1.0 - hist_corr(a['feat'], c['feat'])
                if hd > LINK['hist_cap']:
                    continue
                cost = dist / ha + LINK['w_hist'] * hd
                if cost <= LINK['cost_thr']:
                    pairs.append((cost, ti, ci))
        pairs.sort()
        used_t, used_c = set(), set()
        for cost, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti); used_c.add(ci)
            tr = active[ti]
            tr['frames'].append(i); tr['cands'].append(lst[ci])
            tr['last'] = lst[ci]; tr['last_i'] = i
        new_active = []
        for ti, tr in enumerate(active):
            if ti in used_t:
                new_active.append(tr)
            else:
                done.append(tr)
        for ci, c in enumerate(lst):
            if ci not in used_c:
                new_active.append(dict(frames=[i], cands=[c], last=c, last_i=i))
        active = new_active
    done.extend(active)
    out = []
    for tr in done:
        if len(tr['frames']) < LINK['min_len']:
            continue
        F = np.stack([c['feat'] for c in tr['cands']])
        out.append(dict(frames=tr['frames'], cands=tr['cands'],
                        hist=F.mean(axis=0),
                        t0=float(times[tr['frames'][0]]), t1=float(times[tr['frames'][-1]]),
                        n=len(tr['frames'])))
    return out

def cluster_tracklets(tracklets):
    """貪欲凝集: ヒスト距離最小ペアから合併。時間重なり+位置乖離は禁止。"""
    clusters = [dict(members=[k], hist=tr['hist'], n=tr['n']) for k, tr in enumerate(tracklets)]
    def overlap_conflict(ca, cb):
        # メンバー同士で時間重なりが大きく位置が離れているペアがあるか
        for ia in ca['members']:
            for ib in cb['members']:
                A, B = tracklets[ia], tracklets[ib]
                sa, sb = set(A['frames']), set(B['frames'])
                ov = sa & sb
                if len(ov) > OVERLAP_FRAMES:
                    pa = {f: c for f, c in zip(A['frames'], A['cands'])}
                    pb = {f: c for f, c in zip(B['frames'], B['cands'])}
                    ds = [np.hypot(pa[f]['cx'] - pb[f]['cx'], pa[f]['cy'] - pb[f]['cy']) /
                          ((pa[f]['h'] + pb[f]['h']) / 2) for f in sorted(ov)[:8]]
                    if np.median(ds) > OVERLAP_DIST_H:
                        return True
        return False
    while True:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = 1.0 - hist_corr(clusters[i]['hist'], clusters[j]['hist'])
                if d < MERGE_THR and (best is None or d < best[0]):
                    if not overlap_conflict(clusters[i], clusters[j]):
                        best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        ci, cj = clusters[i], clusters[j]
        hist = (ci['hist'] * ci['n'] + cj['hist'] * cj['n']) / (ci['n'] + cj['n'])
        clusters[i] = dict(members=ci['members'] + cj['members'], hist=hist,
                           n=ci['n'] + cj['n'])
        clusters.pop(j)
    return clusters

def cluster_stats(name, times, clusters, tracklets, accept):
    dt = float(np.median(np.diff(times)))
    stats = []
    for cid, cl in enumerate(clusters):
        n_fr = 0; n_court = 0; hs = []; t0, t1 = 1e18, -1e18
        for mi in cl['members']:
            tr = tracklets[mi]
            t0 = min(t0, tr['t0']); t1 = max(t1, tr['t1'])
            for c in tr['cands']:
                n_fr += 1; hs.append(c['h'])
                if accept(c['cx'], c['cy']):
                    n_court += 1
        stats.append(dict(id=cid, n_tracklets=len(cl['members']),
                          dur_sec=n_fr * dt, court_sec=n_court * dt,
                          med_h=float(np.median(hs)) if hs else 0.0,
                          t0=t0, t1=t1, hist=cl['hist'].tolist()))
    stats.sort(key=lambda s: -s['court_sec'])
    for rank, s in enumerate(stats):
        s['rank'] = rank
    return stats

def select_main(stats):
    if not stats:
        return []
    top = stats[0]['court_sec']
    main = [s for s in stats
            if s['court_sec'] >= MAIN['min_court_sec'] and s['court_sec'] >= MAIN['rel'] * top]
    return main[:MAIN['kmax']]

# ---------- 段階2: 恒常トラック割り当て ----------

def assign_tracks(times, cands, main_stats):
    T = len(times)
    K = len(main_stats)
    cents = [np.array(s['hist'], np.float32) for s in main_stats]
    tracks = np.full((K, T, 4), np.nan)
    last_pos = [None] * K   # (cx, cy, t)
    last_h = [0.0] * K
    det_label = np.full((T, 64), -1, np.int32)  # frame x cand index -> main idx or -1
    n_cand = np.zeros(T, np.int32)
    for i in range(T):
        lst = cands[i]
        n_cand[i] = len(lst)
        triples = []
        for k in range(K):
            for ci, c in enumerate(lst):
                corr = hist_corr(cents[k], c['feat'])
                if corr < ASSIGN['corr_min']:
                    continue
                s = corr
                if last_pos[k] is not None and times[i] - last_pos[k][2] <= ASSIGN['pos_memory_sec']:
                    d = np.hypot(c['cx'] - last_pos[k][0], c['cy'] - last_pos[k][1]) / c['h']
                    s -= ASSIGN['pos_w'] * min(d, ASSIGN['pos_cap'])
                triples.append((s, k, ci))
        triples.sort(reverse=True)
        used_k, used_c = set(), set()
        for s, k, ci in triples:
            if k in used_k or ci in used_c:
                continue
            used_k.add(k); used_c.add(ci)
            c = lst[ci]
            tracks[k, i] = [c['cx'], c['cy'], c['h'], 1]
            last_pos[k] = (c['cx'], c['cy'], float(times[i]))
            last_h[k] = c['h']
            det_label[i, ci] = k
        for k in range(K):
            if k not in used_k and last_pos[k] is not None:
                tracks[k, i] = [last_pos[k][0], last_pos[k][1], last_h[k], 0]
    return tracks, det_label, n_cand

def main():
    name = sys.argv[1]
    stage = sys.argv[2] if len(sys.argv) > 2 else 'all'
    times, cands = load_candidates(name)
    # ベースライントラック (コートマスク推定とホップ測定用)
    import eval_v9
    det = eval_v9.load_chunks(CFG[name]['det'])
    btimes, btracks = track_players(det, CFG[name]['min_h'], CFG[name]['y2_min'], CFG[name]['y2_max'])
    assert len(btimes) == len(times), (len(btimes), len(times))
    mask, _ = pipeline_v12.estimate_mask(btracks, 0.85)
    accept = pipeline_v12.make_accept(mask)
    tracklets = build_tracklets(times, cands)
    print(f'{name}: tracklets(>= {LINK["min_len"]}f) {len(tracklets)}')
    clusters = cluster_tracklets(tracklets)
    stats = cluster_stats(name, times, clusters, tracklets, accept)
    print(f'{name}: clusters {len(stats)}')
    for s in stats[:14]:
        print(f"  rank{s['rank']} id{s['id']}: court {s['court_sec']:6.0f}s total {s['dur_sec']:6.0f}s "
              f"med_h {s['med_h']:.0f} tracklets {s['n_tracklets']} span {s['t0']:.0f}-{s['t1']:.0f}")
    main_stats = select_main(stats)
    print(f'{name}: MAIN = {[s["id"] for s in main_stats]} '
          f'(court_sec {[round(s["court_sec"]) for s in main_stats]})')
    out = dict(video=name, link=LINK, merge_thr=MERGE_THR, main_rule=MAIN,
               clusters=[{k: v for k, v in s.items() if k != 'hist'} for s in stats],
               main_ids=[s['id'] for s in main_stats],
               cents={str(s['id']): s['hist'] for s in stats})
    (ROOT / 'runs/v15' / f'{name}_clusters.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    if stage == 'build':
        return
    tracks, det_label, n_cand = assign_tracks(times, cands, main_stats)
    pres = tracks[:, :, 3]
    print(f'{name}: id-track present ratio per main: '
          f'{[round(float((pres[k] > 0).mean()), 3) for k in range(len(main_stats))]}')
    np.savez_compressed(ROOT / 'runs/v15' / f'{name}_idtracks.npz',
                        times=times, tracks=tracks, main_ids=[s['id'] for s in main_stats],
                        det_label=det_label, n_cand=n_cand,
                        btracks=btracks)
    print('saved idtracks')

if __name__ == '__main__':
    main()
