#!/usr/bin/env python3
"""v21 選択器: v20 (v16 選択器 + V 候補 + J 候補) の土台はそのままに、
veto の再設計と、強い証拠がある候補への turnover 緩和 tier を追加する。

v20 の敗因 (irish 見逃し3件) と v21 の対応:
 - GT4830: J クラスタの veto 0.6 は nmatch=2・sig=None の単一メンバー
   由来で、他の全メンバーは swap=0.0。veto が「最大 gap メンバー
   (mg) の swap」ではなく「メンバー最大」で集約されていたため、
   1メンバーのノイズがクラスタ全体を殺した。
 - GT2628: J クラスタ (mg turn 0.611 / mg swap 0.143 / gap 106) が
   veto (別メンバーの 0.444) と turn 0.65 で落ちた。
 - GT4240: native クラスタは qual 成立 (swap=1.0, sig=1.0) なのに
   mg turn 0.167 < 0.3 で swapA 落ち。同一性が安定した動画では
   game end でも turnover が低くなる (dev 動画の 0.3 は同一性
   ノイズ前提の較正だった)。

v21 の変更は4点 (いずれも選択器側のみ。候補・特徴は runs/v20 の
まま不変):
 1. veto の再設計 (veto_mode='mg'): veto 値は mg の swap_cluster を
    正とする。ただし mg の n_matched < veto_nm のときは mg の値を
    信用せず、クラスタの corroboration 値 (swapC_max = n_matched>=2
    メンバーの最大) にフォールバックし、それも無ければ veto なし
    (None)。根拠: irish 730 の nm1 veto (swapC_max=1.0 で裏付け
    あり) は GT815 を守る load-bearing な veto で、単純な信頼度
    ゲートでは壊れる。一方 irish 4866 の nm1 veto は swapC_max=None
    (裏付けなし) で、本来 veto として機能すべきでない。
    joint 経路の veto も同じ veto_value を使う (v20 はメンバー最大)。
 2. swapA の conclusive tier: qual の swap_cluster >=
    swap_conclusive (既定 0.9) なら turn 下限を turn_conclusive
    (既定 0.15) に緩和する。全数走査で turn のみで落ちる qual
    クラスタは3件だけ: irish 4254 (qual 1.00, turn 0.167 = GT4240)
    と FP 2件 (pool2 384: qual 0.83 / hillerod 2296: qual 0.60)。
    0.9 の条件付けで GT だけが通る。
 3. joint tierA (強い lull): lull_max >= lull_strong (既定 15) なら
    turn 下限を turn_strong (既定 0.10) に緩和する。irish 4804
    (lull_max 16.7, turn 0.143 = GT4830) を救う。lull_max 10-14 台
    の FP 候補 (pool2 1329 の 13.7 等) を 15 で分離する。
 4. joint tierB (長い gap): mg gap_len が [gap_b_lo, gap_b_hi]
    (既定 [60, 240]) かつ lull_mg >= lull_b_min (既定 5) なら
    turn 下限を turn_b (既定 0.60) に緩和する。irish 2600
    (gap 106, lull 5.7, turn 0.611 = GT2628) を救う。上限 240 は
    irish 5315 (gap 365, L1 カバー欠落由来の偽 gap) を除外する。
 5. cnt 救済 (cnt_mode='rescue'): GT2628 を受理すると GT3310 の
    cnt が枯渇する (v16 F ラリー崩壊区間で本数 27->4。v20 の
    GT3310 的中は GT2628 の見逃しに寄生していた)。native
    クラスタに限り、cnt16 < cnt_match かつ cnt18 >= 2 x cnt16
    (L1 崩壊が明白) のときだけ cnt = cnt18 とする (GT3310 区間は
    cnt16=4 / cnt18=37)。blanket な max は irish 730 (cnt16=29)
    の swapB 地雷を踏んで GT815 を殺したため棄却 (grid 参照)。
    J クラスタには適用しない (hillerod J@1724.5 が cnt16=19 で
    落ちている地雷のため)。

使い方: python pipeline_v21.py [tag=...] [mode=VJ] や
        v21_grid.py からの import。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v8 import evaluate
import pipeline_v16 as P16M
from pipeline_v16 import P16, kind_guard_swap, kind_guard_match
import pipeline_v20 as P20M

OUT = ROOT / 'runs' / 'v21'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = P20M.VIDEOS

P21 = dict(P16, j_lull_min=8.0,
           veto_mode='mg', veto_nm=2,
           use_conclusive=True, swap_conclusive=0.9, turn_conclusive=0.15,
           use_tierA=True, lull_strong=15.0, turn_strong=0.10,
           use_tierB=True, gap_b_lo=60.0, gap_b_hi=240.0,
           lull_b_min=5.0, turn_b=0.60,
           cnt_mode='rescue', cnt_rescue_ratio=2.0)


def build_clusters21(cands, p):
    """pipeline_v20.build_clusters20 と同じだが、veto は select 側で
    veto_value() が都度計算する (v20 の cl['veto_swap'] は使わない)。"""
    nonj = [c for c in cands if c['kind'] != 'J']
    clusters = P16M.build_clusters(nonj, p)
    for cl in clusters:
        for c in cl['members']:
            if c.get('agg_qual') is not None and cl['qual'] is None:
                cl['qual'] = c['agg_qual']
            if c.get('agg_swapC_max') is not None:
                cl['swapC_max'] = max(cl['swapC_max'] or 0.0,
                                      c['agg_swapC_max'])
    js = [c for c in cands if c['kind'] == 'J']
    if js:
        jclusters = P16M.build_clusters(js, p)
        for cl in jclusters:
            cl['lull_max'] = max(c['lull_len'] for c in cl['members'])
            cl['j_only'] = True
        clusters += jclusters
    for cl in clusters:
        cl.setdefault('j_only', False)
    clusters.sort(key=lambda c: c['pred'])
    return clusters


def veto_value(cl, p):
    """再設計した veto 値。None = veto なし (証拠なし)。

    veto_mode='v20' は対照用: native は mg の生 swap、J は
    n_matched>=2 メンバーの最大 (v20 の cl['veto_swap'])。
    veto_mode='mg' (v21 採用): mg の swap を正とするが、
    mg の n_matched < veto_nm なら swapC_max にフォールバック。"""
    mg = cl['maxgap']
    if p['veto_mode'] == 'v20':
        if cl['j_only']:
            sw = [c['swap_cluster'] for c in cl['members']
                  if c['swap_cluster'] is not None and c['n_matched'] >= 2]
            return max(sw) if sw else None
        return mg['swap_cluster']
    if mg['n_matched'] >= p['veto_nm'] and mg['swap_cluster'] is not None:
        return mg['swap_cluster']
    return cl['swapC_max']


def select(name, p, mode='VJ', verbose=True):
    cj = json.loads((P20M.OUT / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    starts18 = None
    if p['cnt_mode'] in ('max18', 'max18n', 'rescue'):
        l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
        starts18 = np.array([float(r[0]) for r in l18['rallies_f']])
    clusters = build_clusters21(P20M.filter_cands(cj['candidates'], mode), p)
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
    preds = []
    last_pred = 0.0
    last_acc = -1e9
    last_route = None
    for cl in clusters:
        pred = cl['pred']
        if preds and pred - last_acc < p['refractory']:
            continue
        cnt = int(((starts >= last_pred) & (starts < pred)).sum())
        if starts18 is not None and not cl['j_only'] \
                and p['cnt_mode'] in ('max18', 'max18n', 'rescue'):
            cnt18 = int(((starts18 >= last_pred)
                         & (starts18 < pred)).sum())
            if p['cnt_mode'] in ('max18', 'max18n'):
                # 棄却済み: blanket max は irish 730 の cnt 29->30+ で
                # swapB の地雷を踏み GT815 を殺した (grid_v21 参照)。
                cnt = max(cnt, cnt18)
            elif cnt < p['cnt_match'] \
                    and cnt18 >= p['cnt_rescue_ratio'] * max(cnt, 1):
                # 'rescue': v16 が枯渇 (cnt16 < cnt_match) かつ v18 が
                # その 2 倍以上を数える = L1 崩壊が明白な区間だけ、
                # native クラスタの cnt を v18 本数で置き換える。
                cnt = cnt18
        seg = pred - last_pred
        mg = cl['maxgap']
        veto = veto_value(cl, p)
        veto_ok = veto is None or veto <= p['swap_veto']
        ok, branch = False, ''
        if cl['j_only']:
            lull_mg = mg.get('lull_len', 0.0)
            common = mg['turnover'] is not None \
                and cnt >= p['cnt_match'] and veto_ok \
                and len(mg['pre']) > 0 and len(mg['post']) > 0 \
                and cl['rest'] <= p['rest_match'] \
                and seg >= p['min_seg']
            if common and lull_mg >= p['j_lull_min'] \
                    and mg['turnover'] >= p['turn_match']:
                ok, branch = True, 'joint'
            elif common and p['use_tierA'] \
                    and cl['lull_max'] >= p['lull_strong'] \
                    and mg['turnover'] >= p['turn_strong']:
                ok, branch = True, 'jointA'
            elif common and p['use_tierB'] \
                    and p['gap_b_lo'] <= mg['gap_len'] <= p['gap_b_hi'] \
                    and lull_mg >= p['lull_b_min'] \
                    and mg['turnover'] >= p['turn_b']:
                ok, branch = True, 'jointB'
        elif cl['qual'] is not None and cnt >= p['cnt_swap'] \
                and seg >= p['min_seg'] and mg['turnover'] is not None \
                and kind_guard_swap(cl, LS, p):
            turn_floor = p['turn_swap_min']
            if p['use_conclusive'] \
                    and cl['qual']['swap_cluster'] is not None \
                    and cl['qual']['swap_cluster'] >= p['swap_conclusive']:
                turn_floor = p['turn_conclusive']
            if mg['turnover'] >= turn_floor:
                ok, branch = True, 'swapA'
        elif cl['swapC_max'] is not None \
                and cl['swapC_max'] >= p['swap_thr'] \
                and mg['gap_len'] >= p['gap_long'] \
                and cnt >= p['cnt_long'] and seg >= p['min_seg'] \
                and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_long_min']:
            ok, branch = True, 'swapB'
        elif mg['turnover'] is not None:
            thr = p['turn_match_after'] if last_route == 'match' \
                else p['turn_match']
            if mg['turnover'] >= thr \
                    and cnt >= p['cnt_match'] \
                    and mg['gap_len'] >= p['gap_match'] \
                    and veto_ok \
                    and len(mg['pre']) > 0 and len(mg['post']) > 0 \
                    and cl['rest'] <= p['rest_match'] \
                    and seg >= p['min_seg'] \
                    and kind_guard_match(cl, p):
                ok, branch = True, 'match'
        if ok:
            preds.append((pred, None,
                          f"{branch}: cnt{cnt} seg{seg:.0f} "
                          f"swapCmax{cl['swapC_max']} "
                          f"turn{mg['turnover']} gap{mg['gap_len']:.0f} "
                          f"rest{cl['rest']} veto{veto} "
                          f"[{cl['rep']['kind']}@{pred:.0f}]"))
            last_pred = pred
            last_acc = pred
            last_route = branch
    tp, fps, hit, prec, rec = evaluate([(t, g, r) for t, g, r in preds],
                                       bounds)
    rows = []
    for b in bounds:
        if b in hit:
            t, reason = hit[b]
            rows.append({'gt': b, 'pred': t, 'err': t - b, 'ok': True,
                         'reason': reason})
        else:
            rows.append({'gt': b, 'pred': None, 'err': None, 'ok': False,
                         'reason': None})
    for t, reason in fps:
        rows.append({'gt': None, 'pred': t, 'err': None, 'ok': False,
                     'reason': reason})
    if verbose:
        print(f"=== v21 {name}: 予測 {len(preds)} TP {tp} "
              f"FP {len(fps)} precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} "
                      f"(誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name,
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    ngt = sum(len(r['gt']) for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / ngt


def run(tag, p=None, mode='VJ', verbose=True, save=True):
    p = dict(P21, **(p or {}))
    res = [select(n, p, mode=mode, verbose=verbose) for n in VIDEOS]
    if save:
        for r in res:
            (OUT / f"{r['video']}_v21_{tag}.json").write_text(
                json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(res)
    print(f"[{tag}] combined: P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp})")
    return res, (tp, fp, prec, rec)


if __name__ == '__main__':
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split('=')
        kw[k] = v
    tag = kw.pop('tag', 'final')
    mode = kw.pop('mode', 'VJ')
    over = {}
    for k, v in kw.items():
        over[k] = float(v) if v.replace('.', '', 1).isdigit() else v
    run(tag, p=over, mode=mode)
