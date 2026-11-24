#!/usr/bin/env python3
"""v12 探索: コート領域マスク (トラック位置ヒートマップから自動推定) の診断。

pass A: 従来トラッキング → present フレームの中心位置をグリッド集計
  → peak の frac 以上のセル → peak を含む連結成分 → 1セル膨張 = マスク
pass B: マスクで候補を絞って再トラッキングし、L1 統計を比較する。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from pipeline_v9 import CFG, L1
from segment_v9 import track_players, speed_series, rallies_burst
from eval_v9 import load_chunks

GW, GH = 32, 18  # グリッド (640x360 を 20px セル)

def largest_component(cand):
    """True セルの最大連結成分 (4近傍) を返す。"""
    best = np.zeros_like(cand)
    seen = np.zeros_like(cand)
    for sy in range(cand.shape[0]):
        for sx in range(cand.shape[1]):
            if not cand[sy, sx] or seen[sy, sx]:
                continue
            comp = np.zeros_like(cand)
            stack = [(sy, sx)]; seen[sy, sx] = True; comp[sy, sx] = True
            while stack:
                y, x = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < cand.shape[0] and 0 <= nx < cand.shape[1] \
                            and cand[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; comp[ny, nx] = True
                        stack.append((ny, nx))
            if comp.sum() > best.sum():
                best = comp
    return best

def estimate_mask(times, tracks, W=640.0, H=360.0, frac=0.05, dilate=1):
    """v12 改訂: トラック別にヒストグラムを作り、各トラックの最大連結成分
    (その選手のホームコート半面) の和集合をマスクとする。全体一括閾値だと
    動きの大きい手前選手の領域が拡散して落ちるため。"""
    hist = np.zeros((GH, GW))
    mask = np.zeros((GH, GW), dtype=bool)
    for k in range(2):
        hk = np.zeros((GH, GW))
        pres = tracks[k, :, 3] > 0
        cx = tracks[k, pres, 0]; cy = tracks[k, pres, 1]
        gx = np.clip((cx / W * GW).astype(int), 0, GW - 1)
        gy = np.clip((cy / H * GH).astype(int), 0, GH - 1)
        np.add.at(hk, (gy, gx), 1)
        hist += hk
        if hk.max() == 0:
            continue
        comp = largest_component(hk >= frac * hk.max())
        mask |= comp
    for _ in range(dilate):
        d = mask.copy()
        d[1:, :] |= mask[:-1, :]; d[:-1, :] |= mask[1:, :]
        d[:, 1:] |= mask[:, :-1]; d[:, :-1] |= mask[:, 1:]
        mask = d
    return hist, mask, hist.max()

def make_accept(mask, W=640.0, H=360.0):
    def accept(cx, cy):
        gx = min(GW - 1, max(0, int(cx / W * GW)))
        gy = min(GH - 1, max(0, int(cy / H * GH)))
        return bool(mask[gy, gx])
    return accept

def diag(name, tracks, times, label):
    pres = tracks[:, :, 3]
    both = float(np.mean((pres[0] > 0) & (pres[1] > 0)))
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    gt = json.loads((ROOT / CFG[name]['gt']).read_text())
    bounds = gt['boundaries_game_end']
    edges = [0] + list(bounds) + [int(times[-1])]
    counts = [sum(1 for s, e in rallies if a <= s < b) for a, b in zip(edges[:-1], edges[1:])]
    gaps = np.array([rallies[i + 1][0] - rallies[i][1] for i in range(len(rallies) - 1)]) if len(rallies) > 1 else np.array([0.])
    print(f"  [{label}] presence {np.nanmean(pres):.2f} both {both:.2f} rallies {len(rallies)} "
          f"区間本数 {counts} gap p99 {np.percentile(gaps, 99):.0f} p99.5 {np.percentile(gaps, 99.5):.0f} max {gaps.max():.0f}")
    return rallies

def main():
    outdir = ROOT / 'runs/v12'; outdir.mkdir(exist_ok=True)
    for name in ('pool2', 'hillerod', 'gltc'):
        cfg = CFG[name]
        det = load_chunks(cfg['det'])
        times, tracksA = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
        hist, mask, peak = estimate_mask(times, tracksA)
        print(f"== {name}: peak cell count {peak:.0f}, mask cells {int(mask.sum())}/{GW*GH}")
        # ASCII ヒートマップ (証拠)
        chars = ' .:-=+*#%@'
        mx = hist.max()
        lines = []
        for y in range(GH):
            row = ''
            for x in range(GW):
                c = chars[min(9, int(hist[y, x] / mx * 10))] if mx else ' '
                row += ('M' if mask[y, x] and hist[y, x] < 0.10 * mx else c)
            lines.append(row)
        (outdir / f'{name}_heatmap.txt').write_text('\n'.join(lines))
        ralliesA = diag(name, tracksA, times, 'A no-mask')
        accept = make_accept(mask)
        times2, tracksB = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'], accept=accept)
        ralliesB = diag(name, tracksB, times2, 'B masked ')
        if name == 'gltc':
            for w0, w1, lab in ((950, 1050, 'GT979 休憩帯'), (3030, 3130, 'GT3037 後')):
                a = [r for r in ralliesA if r[1] > w0 and r[0] < w1]
                b = [r for r in ralliesB if r[1] > w0 and r[0] < w1]
                print(f"    {lab} {w0}-{w1}: ラリー A {len(a)} -> B {len(b)}")
        json.dump({'mask': mask.astype(int).tolist(), 'hist': hist.tolist(),
                   'rallies_masked': ralliesB},
                  open(outdir / f'{name}_mask.json', 'w'))

if __name__ == '__main__':
    main()
