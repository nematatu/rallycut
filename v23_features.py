#!/usr/bin/env python3
"""v23 特徴生成: v20 候補に (A) 頑健 gap と (B) 直接 HSV フォール
バック証拠を追加し、runs/v23/<name>_cands.json を出す。

(A) 頑健 gap:
 gap_end は v16 F ラリーだけから「次の実質ラリー (長さ>=6s) 開始」
 で決まっていた。court3 試合3 G2 のように v16 ラリーが 2-4s の
 断片ばかりの区間では実質ラリーが無く、gap_end が約750s先まで
 飛んで post アンカーが空になり全経路が死んだ。v23 では v16 F と
 v18 F の union (重なりをマージした区間列) から次の実質ラリーを
 探す。gap が変わった候補は swap 特徴 (turnover / swap_cluster /
 n_matched / swap_sig / pre / post 等) を新しい gap_end で再計算
 する。再計算前の値は c['orig'] に保存し、選択器の対照モード
 (gap_mode='orig') で復元できるようにする。

(B) 直接 HSV フォールバック (fb_*):
 恒常クラスタ ID を経由せず、候補の前後アンカー (頑健 gap 基準の
 前後各3ラリーの開始 2.5s) に実在する生検出の胴体 HSV ヒスト
 グラム (runs/v15/<name>_feats.npz) を直接比較する。
 - fb_swap_sig / fb_sig_margin: 半面別の平均ヒストグラムで
   same vs crossed の割当コスト比較 (swap_sig の直接版)。
 - 貪欲マッチング (corr >= 0.5): fb_n_match (照合できた検出数)、
   fb_swap_frac (照合ペアのうち半面が変わった割合 = swap_cluster
   の直接版)、fb_turn (未照合を 0 として 1 - 照合相関和/max(n)
   = 顔ぶれ変化率、turnover の直接版)。
 - fb_n_pre / fb_n_post: アンカーで取れた検出数 (存在証拠)。
 幾何フィルタ (min_h / y2 範囲) は動画固有の登録値 (CFG) を使う。
 ネット分割は union ラリー中の検出 cy の 2-means (net_split と
 同方式を生検出に適用)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v16_features as F
from v15_identity import hist_corr

OUT = ROOT / 'runs' / 'v23'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3')
ANCHOR_WIN = 2.5
FB_CORR_THR = 0.5
FB_MAX_DET = 60

GEOM = {
    'pool2': dict(min_h=55, y2_min=110, y2_max=360),
    'hillerod': dict(min_h=38, y2_min=170, y2_max=365),
    'gltc': dict(min_h=25, y2_min=120, y2_max=360),
    'irish': dict(min_h=35, y2_min=100, y2_max=360),
    'court1': dict(min_h=30, y2_min=35, y2_max=360),
    'court3': dict(min_h=28, y2_min=65, y2_max=360),
}
SWAP_KEYS = ('turnover', 'swap_cluster', 'n_matched', 'swap_sig',
             'sig_margin', 'sig_costs', 'swap_play', 'n_play_matched',
             'play_pre', 'play_post', 'pre', 'post', 'player_pres_frac',
             'longest_absent')


def union_rallies(r16, r18):
    iv = sorted([tuple(map(float, r)) for r in r16]
                + [tuple(map(float, r)) for r in r18])
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def load_det(name):
    d = np.load(ROOT / 'runs/v15' / f'{name}_feats.npz')
    return d['boxes'], d['counts'], d['times'], d['feats']


def det_split(boxes, counts, times, feats, geom, union):
    """union ラリー中の幾何通過検出の cy で 2-means ネット分割。"""
    cys = []
    for i in range(len(times)):
        t = times[i]
        if not any(a - 0.1 <= t <= b + 0.1 for a, b in union):
            continue
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            if (y2 - y1) >= geom['min_h'] \
                    and geom['y2_min'] <= y2 <= geom['y2_max'] \
                    and feats[i, j].sum() > 0:
                cys.append((y1 + y2) / 2)
    cy = np.array(cys)
    c = np.array([np.percentile(cy, 25), np.percentile(cy, 75)])
    for _ in range(50):
        lab = (np.abs(cy - c[0]) > np.abs(cy - c[1])).astype(int)
        nc = np.array([cy[lab == 0].mean() if (lab == 0).any() else c[0],
                       cy[lab == 1].mean() if (lab == 1).any() else c[1]])
        if np.allclose(nc, c):
            break
        c = nc
    return float((c[0] + c[1]) / 2)


def collect(boxes, counts, times, feats, geom, split, windows):
    """アンカー窓内の幾何通過検出を (hist, half) で集める。"""
    hs, halves = [], []
    for i in range(len(times)):
        t = times[i]
        if not any(a <= t <= b for a, b in windows):
            continue
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            if (y2 - y1) < geom['min_h'] \
                    or not (geom['y2_min'] <= y2 <= geom['y2_max']):
                continue
            f = feats[i, j]
            if f.sum() <= 0:
                continue
            hs.append(f)
            halves.append(int(((y1 + y2) / 2) > split))
    if not hs:
        return np.zeros((0, 72), np.float32), np.zeros(0, int)
    return np.stack(hs), np.array(halves)


def fb_features(boxes, counts, times, feats, geom, split, union, pred,
                gap_end):
    pre_r = [r for r in union if r[1] <= pred + 2][-3:]
    post_r = [r for r in union if r[0] >= gap_end - 2][:3]
    win = lambda rs: [(a, min(b, a + ANCHOR_WIN)) for a, b in rs]
    H0, hf0 = collect(boxes, counts, times, feats, geom, split, win(pre_r))
    H1, hf1 = collect(boxes, counts, times, feats, geom, split, win(post_r))
    out = {'fb_n_pre': int(len(H0)), 'fb_n_post': int(len(H1)),
           'fb_swap_sig': None, 'fb_sig_margin': 0.0,
           'fb_n_match': 0, 'fb_swap_frac': None, 'fb_turn': None,
           'fb_match_corr': None}
    if len(H0) < 6 or len(H1) < 6:
        return out

    def half_mean(H, hf, half):
        m = hf == half
        return H[m].mean(axis=0) if m.sum() >= 2 else None
    sp = {h: half_mean(H0, hf0, h) for h in (0, 1)}
    sq = {h: half_mean(H1, hf1, h) for h in (0, 1)}
    if all(v is not None for v in list(sp.values()) + list(sq.values())):
        d = lambda a, b: 1.0 - hist_corr(a, b)
        cs = d(sp[0], sq[0]) + d(sp[1], sq[1])
        cw = d(sp[0], sq[1]) + d(sp[1], sq[0])
        out['fb_swap_sig'] = 1.0 if cw < cs else 0.0
        out['fb_sig_margin'] = float(abs(cs - cw))
    # 貪欲マッチング (サブサンプルして corr 行列)
    def sub(H, hf):
        if len(H) <= FB_MAX_DET:
            return H, hf
        idx = np.linspace(0, len(H) - 1, FB_MAX_DET).astype(int)
        return H[idx], hf[idx]
    A, ha = sub(H0, hf0)
    B, hb = sub(H1, hf1)
    Az = A - A.mean(axis=1, keepdims=True)
    Bz = B - B.mean(axis=1, keepdims=True)
    An = np.sqrt((Az * Az).sum(axis=1))
    Bn = np.sqrt((Bz * Bz).sum(axis=1))
    C = (Az @ Bz.T) / np.maximum(np.outer(An, Bn), 1e-9)
    used_a, used_b = set(), set()
    pairs = []
    flat = np.dstack(np.unravel_index(np.argsort(-C, axis=None),
                                      C.shape))[0]
    for i, j in flat:
        if C[i, j] < FB_CORR_THR:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j)
        pairs.append((float(C[i, j]), int(ha[i] != hb[j])))
    if pairs:
        out['fb_n_match'] = len(pairs)
        out['fb_swap_frac'] = float(np.mean([s for _, s in pairs]))
        out['fb_match_corr'] = float(np.mean([c for c, _ in pairs]))
        out['fb_turn'] = float(1.0 - sum(c for c, _ in pairs)
                               / max(len(A), len(B)))
    return out


def main():
    for name in VIDEOS:
        cj = json.loads((ROOT / 'runs/v20' / f'{name}_cands.json').read_text())
        bounds, dur = cj['gt'], cj['dur']
        l16 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
        rallies16 = [tuple(map(float, r)) for r in l16['rallies_f']]
        l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
        rallies18 = [tuple(map(float, r)) for r in l18['rallies_f']]
        union = union_rallies(rallies16, rallies18)
        # swap 再計算用の v15 恒常トラック
        idz = np.load(ROOT / f'runs/v15/{name}_idtracks.npz')
        itimes, itracks = idz['times'], idz['tracks']
        sel_ids = [int(x) for x in idz['sel_ids']]
        c15 = json.loads((ROOT / f'runs/v15/{name}_clusters.json').read_text())
        cents_all = {int(k): np.array(v, np.float32)
                     for k, v in c15['cents'].items()}
        cents_by_pos = [cents_all[i] for i in sel_ids]
        split15 = F.net_split(itimes, itracks, rallies16)
        boxes, counts, times, feats = load_det(name)
        geom = GEOM[name]
        dsplit = det_split(boxes, counts, times, feats, geom, union)
        n_gap_changed = 0
        for c in cj['candidates']:
            pred = float(c['pred'])
            ge_r = F.next_subst_start(union, pred, dur)
            orig = {'gap': c['gap'], 'gap_len': c['gap_len']}
            for k in SWAP_KEYS:
                if k in c:
                    orig[k] = c[k]
            c['orig'] = orig
            if abs(ge_r - float(c['gap'][1])) > 1.0:
                n_gap_changed += 1
                c.update(F.swap_features(itimes, itracks, cents_by_pos,
                                         rallies16, pred, ge_r, split15))
            c['gap'] = [pred, float(ge_r)]
            c['gap_len'] = float(ge_r) - pred
            c['gap_len_orig'] = float(orig['gap_len'])
            c.update(fb_features(boxes, counts, times, feats, geom,
                                 dsplit, union, pred, ge_r))
        out = dict(cj)
        out['v23_note'] = 'robust gap (union subst) + direct HSV fb'
        (OUT / f'{name}_cands.json').write_text(
            json.dumps(out, ensure_ascii=False, indent=1))
        cov = {g: any(abs(c['pred'] - g) <= 90 for c in cj['candidates'])
               for g in bounds}
        print(f"== {name}: cands {len(cj['candidates'])} gap変更 "
              f"{n_gap_changed} dsplit {dsplit:.0f} cov90 {cov}")
        for g in bounds:
            near = [c for c in cj['candidates'] if abs(c['pred'] - g) <= 35]
            for c in near:
                print(f"   GT{g} {c['kind']}@{c['pred']:.0f} "
                      f"gap {c['gap_len_orig']:.0f}->{c['gap_len']:.0f} "
                      f"turn {c['turnover']} swapC {c['swap_cluster']} "
                      f"nm {c['n_matched']} post {len(c['post'])} "
                      f"fb: n {c['fb_n_pre']}/{c['fb_n_post']} "
                      f"match {c['fb_n_match']} swapfrac "
                      f"{None if c['fb_swap_frac'] is None else round(c['fb_swap_frac'], 2)} "
                      f"turn {None if c['fb_turn'] is None else round(c['fb_turn'], 2)} "
                      f"sig {c['fb_swap_sig']}")
    print('saved runs/v23/*_cands.json')


if __name__ == '__main__':
    main()
