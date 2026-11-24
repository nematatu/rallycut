#!/usr/bin/env python3
"""v12 最終版: v11 で特定した構造問題3点への対応と、その実測結果に基づく構成。

対応1 コート領域マスク (実装済み・既定オフ):
  pass A トラッキングの中心位置ヒートマップ (両トラック合算) から、
  上位 cover 分の質量を覆うセル集合 + 1セル膨張を対象コート領域として
  自動推定する (手作業マスクなし)。適用は hard (全候補を絞る) /
  soft (再初期化時のみ) の2案を実装し測定した。
  実測: hard は gltc の GT979 領域を形成したが hillerod の L1 構造
  (LS 29->23、GT3305 の prev3 30->5) を壊し combined で大幅悪化。
  soft は L1 をほぼ保存 (pool2 separation 0.900->0.890) したが、
  gltc の休憩帯の活動は「対象コート上を歩く人」であり (フレーム証拠
  proof_v12/gltc_break_frames.jpg)、空間マスクでは除去できなかった。
  どちらの案も combined を改善しないため既定は 'none'。

対応2 本数ゲートの相対化 (実装済み・既定オフ):
  3種の推定器を実装し測定した。
  - merge-gap 再結合比 f_v: pool2 1.76 / hillerod 1.63 / gltc 1.60。
    実ポイント比 (pool2 1.15) と乖離し、全動画で一様に過大。
  - プレー・クラスタ比: pool2 1.37 / hillerod 1.65 / gltc 1.13。
    gltc は休憩中の偽セグメントが密でクラスタが連結してしまい過小。
  - both-present 重み付き本数 (cnt_w = Σ 両トラック同時存在率):
    f_bp = pool2 1.29 / hillerod 1.44 / gltc 1.75 と、GT 由来の膨張率
    (pool2 ~1.15 / gltc 1.3-1.8) に最も近い測定値。しかしゲート入力に
    すると、本数がゲート近傍 (±15%) に密集する現行スキャンでは
    カスケードが増幅され combined は悪化した (最良でも TP4)。
  さらに根本制約として、動画内の本数逆転 (hillerod FP2617 cnt37 >
  GT3862 cnt32、gltc FP715 cnt53 > GT1722 cnt32) があり、動画単位の
  一様な再スケールでは原理的に分離できない。既定は 'plain' (絶対本数)。

対応3 region_len_max の自己較正 (採用):
  固定 60s を廃止し、region_len_max = clip(3.0 * LS, 60, 120) とした。
  LS は従来通り動画内ラリー長 p97.5 の自己較正値。根拠: 本物の休憩領域は
  その動画の活動テンポ (LS) に比例して伸びる。gltc では LS=27 -> 上限 81s
  となり、v11 で棄却された 65s の本物の試合終了領域 (GT3037) が受理され
  +17s で的中するようになった。pool2 は下限 60 で v10 と同一動作、
  hillerod は 87s で従来の受理領域 (最大 36s) に影響なし。

最終構成: mask_mode='none', count_mode='plain', len_rule='LS3',
ゲートは v10-F と同一 (30/20/18)。パラメータは全動画共通1セット。
結果 (GT 9件): pool2 P1.00/R1.00、hillerod P0.60/R0.75、
gltc P0.40/R0.67、combined P0.58/R0.78 (TP7/FP5)。
v11 時点の combined (P0.55/R0.67) から recall が改善。
なお gltc は v12 から開発データに含まれる (held-out ではない)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from segment_v9 import track_players, speed_series, rallies_burst
from segment_v8 import evaluate
from eval_v9 import load_chunks
from pipeline_v9 import CFG, L1
from pipeline_v10 import BASE, build_regions, walk_back

GW, GH = 32, 18
FRAME_W, FRAME_H = 640.0, 360.0

P12 = dict(mask_mode='none', cover=0.85,
           count_mode='plain',           # 'plain' | 'bpw' | 'merge' | 'cluster'
           merge_gap=4.0, cluster_gap=20.0, cluster_min=10, cluster_span=180.0,
           cnt_region=30, cnt_rescue=20, cnt_longseg=18,
           depth=0.20, walk_min=8.0, land_frac=0.6,
           len_mult=3.0, len_floor=60.0, len_cap=120.0, refractory=45.0)

# ---------- 対応1: コート領域マスク ----------

def estimate_mask(tracks, cover):
    """トラック中心位置の合算ヒートマップから対象コート領域を推定する。"""
    pooled = np.zeros((GH, GW))
    for k in range(2):
        pres = tracks[k, :, 3] > 0
        cx, cy = tracks[k, pres, 0], tracks[k, pres, 1]
        gx = np.clip((cx / FRAME_W * GW).astype(int), 0, GW - 1)
        gy = np.clip((cy / FRAME_H * GH).astype(int), 0, GH - 1)
        np.add.at(pooled, (gy, gx), 1)
    flat = np.sort(pooled.ravel())[::-1]
    if flat.sum() == 0:
        return np.ones((GH, GW), dtype=bool), pooled
    cum = np.cumsum(flat)
    n = int(np.searchsorted(cum, cover * flat.sum())) + 1
    thr = flat[min(n - 1, len(flat) - 1)]
    mask = pooled >= max(thr, 1)
    d = mask.copy()
    d[1:, :] |= mask[:-1, :]; d[:-1, :] |= mask[1:, :]
    d[:, 1:] |= mask[:, :-1]; d[:, :-1] |= mask[:, 1:]
    return d, pooled

def make_accept(mask):
    def accept(cx, cy):
        gx = min(GW - 1, max(0, int(cx / FRAME_W * GW)))
        gy = min(GH - 1, max(0, int(cy / FRAME_H * GH)))
        return bool(mask[gy, gx])
    return accept

def get_rallies(name, p):
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, trA = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    if p['mask_mode'] == 'none':
        trB = trA
    else:
        mask, _ = estimate_mask(trA, p['cover'])
        acc = make_accept(mask)
        if p['mask_mode'] == 'hard':
            _, trB = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'], accept=acc)
        else:  # soft
            _, trB = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'],
                                   reinit_accept=acc)
    spd = speed_series(times, trB)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    return times, trB, rallies

# ---------- 対応2: 本数の相対化 (推定器) ----------

def factor_merge(rallies, merge_gap):
    if not rallies:
        return 1.0
    merged = 1
    for (a1, b1), (a2, b2) in zip(rallies[:-1], rallies[1:]):
        if a2 - b1 > merge_gap:
            merged += 1
    return len(rallies) / merged

def factor_cluster(rallies, p):
    if not rallies:
        return 1.0
    clusters = [[rallies[0]]]
    for r in rallies[1:]:
        if r[0] - clusters[-1][-1][1] <= p['cluster_gap']:
            clusters[-1].append(r)
        else:
            clusters.append([r])
    n_play = sum(len(c) for c in clusters
                 if len(c) >= p['cluster_min'] and c[-1][1] - c[0][0] >= p['cluster_span'])
    return len(rallies) / n_play if n_play else 1.0

def bp_weights(times, tracks, rallies):
    pres = (tracks[0, :, 3] > 0) & (tracks[1, :, 3] > 0)
    return np.array([float(pres[(times >= a) & (times <= b)].mean())
                     if ((times >= a) & (times <= b)).any() else 0.0
                     for a, b in rallies])

# ---------- 本体 ----------

def run(name, base, p, rallies=None, times=None, tracks=None, verbose=True):
    cfg = CFG[name]
    if rallies is None:
        times, tracks, rallies = get_rallies(name, p)
    dur = float(times[-1])
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = gt['boundaries_game_end']
    durs = np.array([b - a for a, b in rallies])
    LS = max(base['ls_min'], float(np.percentile(durs, base['ls_pct'])))
    # 対応3: region_len_max の自己較正
    region_len_max = float(np.clip(p['len_mult'] * LS, p['len_floor'], p['len_cap']))
    # 対応2: 本数の重み/係数
    if p['count_mode'] == 'bpw':
        w = bp_weights(times, tracks, rallies)
        f_v = len(rallies) / max(float(w.sum()), 1e-9)
    elif p['count_mode'] == 'merge':
        w = None; f_v = factor_merge(rallies, p['merge_gap'])
    elif p['count_mode'] == 'cluster':
        w = None; f_v = factor_cluster(rallies, p)
    else:
        w = None; f_v = 1.0
    act = np.zeros(int(dur) + 1)
    for a, b in rallies:
        act[int(a):int(b) + 1] = 1
    sm = np.convolve(act, np.ones(base['win']) / base['win'], mode='same')
    regs = build_regions(rallies, dur, base)
    events = []
    for a, b in regs:
        if b - a > region_len_max:
            continue
        idx = [i for i, r in enumerate(rallies) if r[1] <= a + 2]
        pred = rallies[idx[-1]][1] if idx else float(a)
        prev3 = max((rallies[j][1] - rallies[j][0] for j in idx[-3:]), default=0.0)
        events.append((a, 'R', float(pred), float(sm[a:b].min()), prev3,
                       f"領域 {a}-{b} (len {b-a}, minCov {sm[a:b].min():.2f}, 直前3セグ最大 {prev3:.0f}s)"))
    for i, (a, b) in enumerate(rallies):
        if b - a >= LS:
            pred = walk_back(rallies, i, base)
            land = [r for r in rallies if abs(r[1] - pred) < 0.01]
            land_dur = (land[0][1] - land[0][0]) if land else 0.0
            events.append((a, 'S', float(pred), a - pred, land_dur,
                           f"長大セグメント {a:.0f}-{b:.0f} ({b-a:.0f}s, LS={LS:.0f}) -> 遡行 {pred:.0f} "
                           f"(遡行距離 {a-pred:.0f}s, 着地セグ {land_dur:.0f}s)"))
    events.sort(key=lambda e: e[0])
    starts = np.array([r[0] for r in rallies])
    preds = []
    last_pred = float(times[0])
    last_acc = -1e9
    for key, kind, pred, feat1, feat2, detail in events:
        if preds and pred - last_acc < p['refractory']:
            continue
        sel = (starts >= last_pred) & (starts < pred)
        if p['count_mode'] == 'bpw':
            cnt = float(w[sel].sum())
        else:
            cnt = float(sel.sum()) / f_v
        ok = False; branch = ''
        if kind == 'R':
            if cnt >= p['cnt_region'] and feat1 <= p['depth']:
                ok, branch = True, 'R-main'
            elif feat2 >= LS and cnt >= p['cnt_rescue']:
                ok, branch = True, 'R-rescue'
        else:
            if cnt >= p['cnt_longseg'] and feat1 >= p['walk_min'] and feat2 < p['land_frac'] * LS:
                ok, branch = True, 'S'
        if ok:
            preds.append((pred, None, f"{branch}: {detail}, 本数{cnt:.0f}"))
            last_pred = pred; last_acc = pred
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
        print(f"=== v12 {name}: LS={LS:.0f} region_max={region_len_max:.0f} f_v={f_v:.2f} "
              f"予測 {len(preds)} TP {tp} FP {len(fps)} precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} (誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'params': {**base, **p}, 'LS': LS, 'region_len_max': region_len_max,
            'f_v': f_v, 'n_rallies': len(rallies),
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}

if __name__ == '__main__':
    base = dict(BASE, min_len=15)
    Path('runs/v12').mkdir(exist_ok=True)
    tot_tp = tot_fp = 0
    for n in ('pool2', 'hillerod', 'gltc'):
        times, tracks, rallies = get_rallies(n, P12)
        out = run(n, base, P12, rallies=rallies, times=times, tracks=tracks)
        (ROOT / f'runs/v12/{n}_v12.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
        tot_tp += out['tp']; tot_fp += out['fp']
        print(f'saved runs/v12/{n}_v12.json')
    prec = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
    print(f"combined: TP {tot_tp} FP {tot_fp} precision {prec:.2f} recall {tot_tp / 9:.2f}")
