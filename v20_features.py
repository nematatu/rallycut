#!/usr/bin/env python3
"""v20 手順: 候補集合の統合 (v16 候補 + V 候補 + J 候補)。

土台は v16: 候補は runs/v16/<name>_cands.json をそのまま引き継ぎ、
ラリー統計 (LS・cnt・rest の基礎) も v16 の F ラリーのまま維持する
(選択器は runs/v16/<name>_l1.npz を読む)。その上に2種類の候補を足す。

V 候補 (v18 同一性カバーによる存在確認):
 v18 の候補 (ブロック選出の同一性カバーで生成され、候補カバー
 15/15 を持つ) のうち、v16 の全候補から ±90s 以上離れたものだけを
 輸入する。v16 が候補を立てられた場所には一切触らない (存在確認
 専用)。輸入候補は gap_end の共有 (同一休憩 = 次の実質ラリー開始
 を共有) でグループ化し、1グループ = 1つの V 候補に合成する:
 pred は最遅メンバー (断片的な活動が最後に止んだ点。v16 の
 Q クラスタで rep が最遅メンバーになるのと同じ意味論)、特徴は
 最大 gap メンバー (選択器が maxgap として使う代表) から引き
 継ぎ、swap の集約証拠 (qual メンバー / swapC_max) はグループ
 全体から保持する (ネイティブクラスタの集約と同じ意味論)。
 irish では GT3310 近傍 (v16 は候補ゼロだった) にのみ立つ。

J 候補 (直接 lull 形):
 v19 の joint 信号 (runs/v19/<name>_l1.npz、v18 恒常トラックから
 計算) を使い、構造ラリー (v18 F) の内部にある低 joint 区間を、
 分割 (split_rallies) と min_piece フィルタを経由せずに直接抽出
 する。各ホストラリーから最長の低区間を1件取り、その開始を pred
 とする。v19 では min_piece 未満のピースが落ちると lull 自体が
 消えた (irish は名目34分割中 J 4件のみ) が、直接形では消えない。
 各 J に j_internal (ホストラリー内で前後に joint 高活動がある
 = ラリー内部の消失か) を付け、選択器側で形を選べるようにする。
 swap 特徴は v19 と同じく v18 恒常トラックで測るが、アンカーの
 基礎ラリーは v16 F (ラリー統計を v16 に維持するため)。

出力: runs/v20/<name>_cands.json (gt/LS/dur は v16 のものを継承)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18
from v19_l1 import JOINT

OUT = ROOT / 'runs' / 'v20'
OUT.mkdir(parents=True, exist_ok=True)

V_WINDOW = 90.0      # v16 候補からこの距離より離れた v18 候補だけ輸入
V_GAP_END_TOL = 15.0  # 同一休憩とみなす gap_end の差 (v18 のグループ化は 10s)
J_DUR_MIN = JOINT['split_dur']   # 3.0s: v19 の分割と同じ消失の最小長


def synth_v(c16, c18):
    """v18 候補から V 候補を合成する。(V候補リスト, 輸入候補リスト)

    グループ化は gap_end の共有 (差 <= V_GAP_END_TOL) で行う。
    chain 方式は irish の崩壊区間で候補が 160s 以上連鎖して
    中央値が休憩から外れたため不採用 (実測で確認)。"""
    p16 = [c['pred'] for c in c16['candidates']]
    imports = [c for c in c18['candidates']
               if min(abs(c['pred'] - q) for q in p16) > V_WINDOW]
    imports.sort(key=lambda c: c['gap'][1])
    groups = []
    for c in imports:
        if groups and abs(c['gap'][1] - groups[-1][0]['gap'][1]) \
                <= V_GAP_END_TOL:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for g in groups:
        mg = max(g, key=lambda c: c['gap_len'])
        pred = max(float(c['pred']) for c in g)
        v = dict(mg)
        v['pred'] = pred
        v['key'] = pred
        v['gap'] = [pred, float(mg['gap'][1])]
        v['gap_len'] = float(mg['gap'][1]) - pred
        v['src'] = 'v18V'
        v['n_members'] = len(g)
        v['member_preds'] = [float(c['pred']) for c in g]
        # クラスタ集約の swap 証拠 (ネイティブクラスタと同じ意味論)
        sw = [c['swap_cluster'] for c in g
              if c['swap_cluster'] is not None and c['n_matched'] >= 2]
        v['agg_swapC_max'] = max(sw) if sw else None
        qual = [c for c in g if c['swap_cluster'] is not None
                and c['swap_cluster'] >= 0.5 and c['n_matched'] >= 2
                and c['swap_sig'] == 1.0
                and (c['swap_play'] is None or c['swap_play'] >= 0.5)]
        v['agg_qual'] = ({'pred': float(max(qual,
                                            key=lambda c: c['swap_cluster'])
                                        ['pred']),
                          'swap_cluster': max(c['swap_cluster'] for c in qual)}
                         if qual else None)
        out.append(v)
    return out, imports


def gen_j(name, rallies16, dur16, itimes, itracks, cents_by_pos, split,
          bounds):
    """直接 lull 形の J 候補を生成する。"""
    import v16_features as F
    z = np.load(ROOT / 'runs' / 'v19' / f'{name}_l1.npz')
    times, joint = z['times'], z['joint']
    hosts = [tuple(map(float, r)) for r in z['rallies_f']]
    lo = JOINT['joint_lo']
    dt = float(np.median(np.diff(times)))
    starts16 = np.array([r[0] for r in rallies16])
    js = []
    for a, b in hosts:
        ia = int(np.searchsorted(times, a))
        ib = int(np.searchsorted(times, b))
        if ib - ia < 3:
            continue
        low = joint[ia:ib] < lo
        spans, st = [], None
        for j, v in enumerate(low):
            if v and st is None:
                st = j
            elif not v and st is not None:
                spans.append((st, j)); st = None
        if st is not None:
            spans.append((st, len(low)))
        spans = [(s0, s1) for s0, s1 in spans
                 if (s1 - s0) * dt >= J_DUR_MIN]
        if not spans:
            continue
        s0, s1 = max(spans, key=lambda s: s[1] - s[0])
        pred = float(times[ia + s0])
        lend = float(times[min(ia + s1, len(times) - 1)])
        internal = s0 > 0 and bool((joint[ia:ia + s0] >= lo).any()) \
            and s1 < (ib - ia) and bool((joint[ia + s1:ib] >= lo).any())
        gap_end = F.next_subst_start(rallies16, pred, dur16)
        c = dict(kind='J', key=pred, pred=pred,
                 lull=[pred, lend], lull_len=float(lend - pred),
                 j_internal=bool(internal), walk=0.0, land_dur=0.0,
                 host=[float(a), float(b)], src='v20J')
        c['gap'] = [pred, gap_end]
        c['gap_len'] = gap_end - pred
        inside = [(x, y) for x, y in rallies16
                  if x >= pred - 0.5 and y <= gap_end + 0.5]
        c['n_inside'] = len(inside)
        c['cnt_from_start'] = int((starts16 < pred).sum())
        prev_b = max([0.0] + [float(x) for x in bounds if x < pred - 30])
        c['cnt_since_gt'] = int(((starts16 >= prev_b)
                                 & (starts16 < pred)).sum())
        c.update(F.swap_features(itimes, itracks, cents_by_pos, rallies16,
                                 pred, gap_end, split))
        hit = [g for g in bounds if abs(pred - g) <= 30]
        c['label'] = f'GT{hit[0]}' if hit else ''
        js.append(c)
    return js


def main():
    C18.inject()
    import v16_features as F
    for name in C18.VIDEOS_ALL:
        c16 = json.loads((ROOT / f'runs/v16/{name}_cands.json').read_text())
        c18 = json.loads((ROOT / f'runs/v18/{name}_cands.json').read_text())
        bounds = c16['gt']
        # --- V 候補 ---
        vs, imports = synth_v(c16, c18)
        for v in vs:
            hit = [g for g in bounds if abs(v['pred'] - g) <= 30]
            v['label'] = f'GT{hit[0]}' if hit else ''
        # --- J 候補 ---
        l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
        times16 = l1['times']
        rallies16 = [tuple(map(float, r)) for r in l1['rallies_f']]
        dur16 = float(times16[-1])
        idz = np.load(ROOT / f'runs/v18/{name}_idtracks.npz')
        itimes, itracks, sel_ids = idz['times'], idz['tracks'], \
            [int(x) for x in idz['sel_ids']]
        cj = json.loads((ROOT / f'runs/v15/{name}_clusters.json').read_text())
        cents_all = {int(k): np.array(v, np.float32)
                     for k, v in cj['cents'].items()}
        cents_by_pos = [cents_all[i] for i in sel_ids]
        split = F.net_split(itimes, itracks, rallies16)
        js = gen_j(name, rallies16, dur16, itimes, itracks, cents_by_pos,
                   split, bounds)
        cands = list(c16['candidates']) + vs + js
        cands.sort(key=lambda c: c['pred'])
        out = dict(c16)
        out['candidates'] = cands
        out['v20_note'] = 'v16 cands + V (v18 existence) + J (direct lull)'
        (OUT / f'{name}_cands.json').write_text(
            json.dumps(out, ensure_ascii=False, indent=1))
        cov = {g: any(abs(c['pred'] - g) <= 90 for c in cands)
               for g in bounds}
        cov16 = {g: any(abs(c['pred'] - g) <= 90
                        for c in c16['candidates']) for g in bounds}
        print(f"== {name}: v16 {len(c16['candidates'])} + V {len(vs)} "
              f"(輸入 {len(imports)}) + J {len(js)} "
              f"(internal {sum(1 for c in js if c['j_internal'])}) "
              f"= {len(cands)}")
        print(f"   V preds: {[round(v['pred']) for v in vs]}")
        print(f"   GT ±90s カバー v16 {cov16} -> v20 {cov}")
    print('saved runs/v20/*_cands.json')


if __name__ == '__main__':
    main()
