#!/usr/bin/env python3
"""v15 段階B: トラックレットの高速凝集クラスタリング。

- 相関行列をベクトル化し、合併のたびに重心との相関だけ再計算する。
- 競合チェックは cluster ごとの frame->positions dict で行う。
- 本編パス (merge_thr) の後に断片統合パス: 時間スパンは重なるが同時出現が
  ほぼ無い (=同一人物の別断片) ペアを緩い閾値 (frag_thr) で統合する。
  別試合の選手はスパンが重ならないので統合されない。
出力: runs/v15/<name>_clusters.json (v15_identity と同形式 + cents)
      proof_v15/<name>_clusters.jpg (上位クラスタのサンプルクロップ)
"""
import sys, json, pickle
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from pipeline_v9 import CFG
from segment_v9 import track_players
import pipeline_v12
import eval_v9
from v15_identity import select_main, VIDEOS

OVERLAP_FRAMES = 3
OVERLAP_DIST_H = 1.2

def corr_matrix(H):
    Hc = H - H.mean(axis=1, keepdims=True)
    n = np.sqrt((Hc * Hc).sum(axis=1))
    Hn = Hc / np.maximum(n, 1e-12)[:, None]
    return Hn @ Hn.T

def corr_vec(h, H):
    hc = h - h.mean()
    Hc = H - H.mean(axis=1, keepdims=True)
    nh = np.sqrt((hc * hc).sum())
    nH = np.sqrt((Hc * Hc).sum(axis=1))
    return (Hc @ hc) / np.maximum(nH * nh, 1e-12)

class Clu:
    __slots__ = ('members', 'hist', 'n', 'fpos', 'fset', 'fmin', 'fmax')
    def __init__(self, members, hist, n, fpos):
        self.members = members; self.hist = hist; self.n = n; self.fpos = fpos
        self.fset = set(fpos.keys())
        self.fmin = min(self.fset) if self.fset else 0
        self.fmax = max(self.fset) if self.fset else 0

def conflict(a, b):
    small, big = (a, b) if len(a.fset) < len(b.fset) else (b, a)
    shared = [f for f in small.fset if f in big.fset]
    if len(shared) <= OVERLAP_FRAMES:
        return False
    ds = []
    for f in shared[:8]:
        for (x1, y1, h1) in a.fpos[f]:
            for (x2, y2, h2) in b.fpos[f]:
                ds.append(np.hypot(x1 - x2, y1 - y2) / ((h1 + h2) / 2))
    return bool(ds) and np.median(ds) > OVERLAP_DIST_H

def merge(a, b):
    hist = (a.hist * a.n + b.hist * b.n) / (a.n + b.n)
    fpos = dict(a.fpos)
    for f, ps in b.fpos.items():
        fpos.setdefault(f, []).extend(ps)
    return Clu(a.members + b.members, hist, a.n + b.n, fpos)

def agglomerative(tracklets, merge_thr, frag_thr):
    H = np.stack([tr['hist'] for tr in tracklets]).astype(np.float64)
    C = corr_matrix(H)
    D = 1.0 - C
    np.fill_diagonal(D, np.inf)
    clus = []
    for k, tr in enumerate(tracklets):
        fpos = {int(f): [(float(tr['cx'][m]), float(tr['cy'][m]), float(tr['h'][m]))]
                for m, f in enumerate(tr['frames'])}
        clus.append(Clu([k], H[k].copy(), int(tr['n']), fpos))
    blocked = set()
    while True:
        i, j = np.unravel_index(np.argmin(D), D.shape)
        if not np.isfinite(D[i, j]) or D[i, j] >= merge_thr:
            break
        if (i, j) in blocked or conflict(clus[i], clus[j]):
            D[i, j] = D[j, i] = np.inf
            blocked.add((i, j))
            continue
        clus[i] = merge(clus[i], clus[j])
        clus.pop(j)
        D = np.delete(np.delete(D, j, axis=0), j, axis=1)
        Hc = np.stack([c.hist for c in clus])
        row = 1.0 - corr_vec(clus[i].hist, Hc)
        row[i] = np.inf
        D[i, :] = row; D[:, i] = row
    # 断片統合パス
    changed = True
    while changed:
        changed = False
        pairs = []
        for i in range(len(clus)):
            for j in range(i + 1, len(clus)):
                a, b = clus[i], clus[j]
                span_ov = (min(a.fmax, b.fmax) - max(a.fmin, b.fmin) + 1) / \
                          max(1, min(a.fmax - a.fmin, b.fmax - b.fmin) + 1)
                if span_ov <= 0.5:
                    continue
                shared = len(a.fset & b.fset)
                cooc = shared / max(1, min(len(a.fset), len(b.fset)))
                if cooc >= 0.03:
                    continue
                d = 1.0 - float(corr_vec(a.hist, b.hist[None])[0])
                if d < frag_thr:
                    pairs.append((d, i, j))
        pairs.sort()
        used = set()
        for d, i, j in pairs:
            if i in used or j in used:
                continue
            if conflict(clus[i], clus[j]):
                continue
            clus[i] = merge(clus[i], clus[j])
            used.add(i); used.add(j)
            clus[j] = None
            changed = True
        clus = [c for c in clus if c is not None]
    return clus

def main():
    name = sys.argv[1]
    merge_thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.30
    frag_thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.55
    with open(ROOT / 'runs/v15' / f'{name}_tracklets.pkl', 'rb') as f:
        data = pickle.load(f)
    times, tracklets = data['times'], data['tracklets']
    det = eval_v9.load_chunks(CFG[name]['det'])
    _, btracks = track_players(det, CFG[name]['min_h'], CFG[name]['y2_min'], CFG[name]['y2_max'])
    mask, _ = pipeline_v12.estimate_mask(btracks, 0.85)
    accept = pipeline_v12.make_accept(mask)
    clus = agglomerative(tracklets, merge_thr, frag_thr)
    dt = float(np.median(np.diff(times)))
    stats = []
    for cid, c in enumerate(clus):
        hs = []
        for mi in c.members:
            tr = tracklets[mi]
            hs.extend(float(x) for x in tr['h'])
        # 滞在時間はユニークフレームで数える (同一フレームの重複検出を二重計上しない)
        n_fr = len(c.fset)
        n_court = sum(1 for f, ps in c.fpos.items()
                      if any(accept(x, y) for (x, y, hh) in ps))
        # 純度: メンバートラックレットの重心への距離 (本数重み付き平均)
        mem_d = [1.0 - float(corr_vec(tracklets[mi]['hist'].astype(np.float64),
                                      c.hist[None])[0]) for mi in c.members]
        mem_w = [tracklets[mi]['n'] for mi in c.members]
        purity = float(np.average(mem_d, weights=mem_w)) if mem_w else 1.0
        # 運動統計: トラックレット内ステップ変位 (h/秒) の平均と位置の広がり。
        # 選手はコートを動き回り、審判・観客はほぼ静止するはず、という判別用。
        steps = []
        allx, ally = [], []
        for mi in c.members:
            tr = tracklets[mi]
            if len(tr['frames']) > 1:
                dsp = np.hypot(np.diff(tr['cx']), np.diff(tr['cy'])) / \
                      ((tr['h'][:-1] + tr['h'][1:]) / 2) / dt
                steps.extend(float(x) for x in dsp)
            allx.extend(float(x) for x in tr['cx']); ally.extend(float(x) for x in tr['cy'])
        mean_speed = float(np.mean(steps)) if steps else 0.0
        spread = float(np.std(allx) + np.std(ally)) if allx else 0.0
        stats.append(dict(id=cid, n_tracklets=len(c.members),
                          dur_sec=n_fr * dt, court_sec=n_court * dt,
                          med_h=float(np.median(hs)) if hs else 0.0,
                          purity=purity, mean_speed=mean_speed, spread=spread,
                          t0=float(times[c.fmin]), t1=float(times[c.fmax]),
                          hist=c.hist.tolist(), members=c.members,
                          fset=sorted(int(x) for x in c.fset)))
    stats.sort(key=lambda s: -s['court_sec'])
    for rank, s in enumerate(stats):
        s['rank'] = rank
    print(f'{name}: clusters {len(stats)} (merge_thr {merge_thr} frag_thr {frag_thr})')
    for s in stats[:12]:
        print(f"  rank{s['rank']} id{s['id']}: court {s['court_sec']:6.0f}s total {s['dur_sec']:6.0f}s "
              f"med_h {s['med_h']:.0f} purity {s['purity']:.2f} spd {s['mean_speed']:.2f} "
              f"spread {s['spread']:.0f} tracklets {s['n_tracklets']} "
              f"span {s['t0']:.0f}-{s['t1']:.0f}")
    top = stats[:8]
    print('  co-occurrence (shared frames / min frames) among top8:')
    for a in top:
        row = []
        for b in top:
            sh = len(set(a['fset']) & set(b['fset']))
            row.append(f"{sh / max(1, min(len(a['fset']), len(b['fset']))):.2f}")
        print(f"    id{a['id']:3d}: " + ' '.join(row))
    main_stats = select_main(stats)
    print(f'{name}: MAIN = {[s["id"] for s in main_stats]} '
          f'(court_sec {[round(s["court_sec"]) for s in main_stats]})')
    out = dict(video=name, merge_thr=merge_thr, frag_thr=frag_thr,
               clusters=[{k: v for k, v in s.items() if k not in ('hist', 'fset', 'members')}
                         for s in stats],
               main_ids=[s['id'] for s in main_stats],
               cents={str(s['id']): s['hist'] for s in stats})
    (ROOT / 'runs/v15' / f'{name}_clusters.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    # --- exemplar sheet ---
    cap = cv2.VideoCapture(str(ROOT / VIDEOS[name]))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    tiles = []
    for s in top:
        mem = [tracklets[m] for m in s['members']]
        samples = []
        allfr = sorted([(int(tr['frames'][m]), ti, m)
                        for ti, tr in enumerate(mem) for m in range(len(tr['frames']))],
                       key=lambda x: x[0])
        if not allfr:
            continue
        picks = [allfr[int(q * (len(allfr) - 1))] for q in (0.1, 0.4, 0.6, 0.9)]
        for fidx, ti, m in picks:
            tr = mem[ti]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(times[fidx] * src_fps))
            ok, fr = cap.read()
            if not ok:
                continue
            cx, cy, h = float(tr['cx'][m]), float(tr['cy'][m]), float(tr['h'][m])
            x1 = int(max(0, cx - 0.8 * h)); x2 = int(min(fr.shape[1], cx + 0.8 * h))
            y1 = int(max(0, cy - 0.75 * h)); y2 = int(min(fr.shape[0], cy + 0.75 * h))
            crop = fr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (90, 120))
            cv2.putText(crop, f"{times[fidx]:.0f}s", (2, 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 255, 255), 1)
            samples.append(crop)
        if samples:
            row = np.concatenate(samples, axis=1)
            lab = np.zeros((120, 70, 3), np.uint8)
            cv2.putText(lab, f"id{s['id']}", (4, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(lab, f"{s['court_sec']:.0f}s", (4, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(lab, f"h{s['med_h']:.0f}", (4, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(np.concatenate([lab, row], axis=1))
    cap.release()
    if tiles:
        w = max(t.shape[1] for t in tiles)
        tiles = [np.pad(t, ((0, 0), (0, w - t.shape[1]), (0, 0))) for t in tiles]
        sheet = np.concatenate(tiles, axis=0)
        p = ROOT / 'proof_v15' / f'{name}_clusters.jpg'
        cv2.imwrite(str(p), sheet)
        print('saved', p)

if __name__ == '__main__':
    main()
