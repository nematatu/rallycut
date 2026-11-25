#!/usr/bin/env python3
"""v30 診断: (1) P29F を 13 動画で再現 (対照)、(2) 信頼性指標の
候補 (情報源間の矛盾率・発火不足) を全動画で実測、(3) ptcourt4 の
見逃し 3 件の近傍クラスタを全数ダンプする。"""
import sys, json, copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v29 as P29
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v22 as P22M
import pipeline_v23 as P23M

OUT = ROOT / 'runs' / 'v30'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS13 = P29.VIDEOS + ('ptcourt4',)


def build_clusters(name, p):
    """pipeline_v29.select のクラスタ構築部を再現する。"""
    cj = json.loads((P29.CANDS_DIR / f'{name}_cands.json').read_text())
    cands = P20M.filter_cands(cj['candidates'], 'VJ')
    cands = copy.deepcopy(cands)
    for c in cands:
        c['gap_end_r'] = float(c['gap'][1])
    if p['gap_mode'] == 'orig':
        cands = P23M._restore_orig(cands)
    clusters = P21M.build_clusters21(cands, p)
    if p['j_regroup']:
        clusters = P23M._merge_j23(clusters, p)
    elif p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
    P29._li_agg25(clusters, p)
    return cj, clusters


def verdicts(cl, p):
    """情報源ごとの verdict: +1=変化あり, -1=変化なし, 0=無言/弱い。"""
    ms = cl['members']
    v = {}
    # G: グローバル同一性 (qual / swapC)
    if cl.get('qual') is not None:
        v['G'] = 1
    elif any(c.get('n_matched', 0) >= 2 and c.get('swap_sig') == 0.0
             and c.get('swap_cluster') is not None
             and c['swap_cluster'] <= 0.1 for c in ms):
        v['G'] = -1
    else:
        v['G'] = 0
    # L: 区間ローカル同一性 (li)
    if cl.get('li_qual') is not None:
        v['L'] = 1
    elif cl.get('li_swapC_max') is not None and cl['li_swapC_max'] <= 0.1:
        v['L'] = -1
    else:
        v['L'] = 0
    # T: グローバル turnover (maxgap メンバー)
    t = cl['maxgap'].get('turnover')
    v['T'] = 1 if (t is not None and t >= 0.5) else \
        (-1 if (t is not None and t <= 0.15) else 0)
    # LT: li turnover (maxgap メンバー)
    lt = cl['maxgap'].get('li_turnover')
    v['LT'] = 1 if (lt is not None and lt >= 0.5) else \
        (-1 if (lt is not None and lt <= 0.15) else 0)
    # F: 直接 HSV フォールバック (fb, maxgap メンバー)
    fb = cl['maxgap']
    if fb.get('fb_swap_sig') == 1.0 and (fb.get('fb_swap_frac') or 0) >= 0.5:
        v['F'] = 1
    elif fb.get('fb_swap_sig') == 0.0 and fb.get('fb_n_match', 0) >= 2:
        v['F'] = -1
    else:
        v['F'] = 0
    return v


def reliability_stats(clusters, p):
    """矛盾率と発火不足を測る。pool は q25 と同じ gap>=25、
    併せて gap>=60 も測る。"""
    out = {}
    for gmin, tag in ((25, '25'), (60, '60')):
        pool = [c for c in clusters if c['maxgap']['gap_len'] >= gmin]
        n_multi = n_contra = n_under = n_any = 0
        for cl in pool:
            v = verdicts(cl, p)
            vals = [x for x in v.values() if x != 0]
            if len(vals) >= 2:
                n_multi += 1
                if 1 in vals and -1 in vals:
                    n_contra += 1
            if vals:
                n_any += 1
            if 1 not in v.values():
                n_under += 1
        out[f'n{tag}'] = len(pool)
        out[f'contra{tag}'] = n_contra / n_multi if n_multi else 0.0
        out[f'under{tag}'] = n_under / len(pool) if pool else 0.0
        out[f'silent{tag}'] = 1 - n_any / len(pool) if pool else 0.0
    return out


def main():
    p = dict(P29.P29F)
    # ---- (1) ベースライン 13 動画 ----
    res = [P29.select(n, dict(p), verbose=False) for n in VIDEOS13]
    tp, fp, prec, rec = P29.combined(res)
    print(f"[baseline P29F 13動画] P {prec:.2f} / R {rec:.2f} "
          f"(TP{tp}/FP{fp}, GT{sum(len(r['gt']) for r in res)})")
    base = {r['video']: r for r in res}
    (OUT / 'baseline13.json').write_text(json.dumps(
        {r['video']: {'tp': r['tp'], 'fp': r['fp'],
                      'preds': r['preds'], 'gt': r['gt'],
                      'rows': r['rows']} for r in res},
        ensure_ascii=False, indent=1))
    # ---- (2) 信頼性統計 ----
    print(f"\n{'video':10s} {'q25':>5s} {'contra25':>8s} "
          f"{'contra60':>8s} {'under60':>8s} {'silent60':>8s} "
          f"{'P29F tp/fp':>10s} {'recall':>6s}")
    stats = {}
    for n in VIDEOS13:
        cj, clusters = build_clusters(n, p)
        st = reliability_stats(clusters, p)
        rel, q = P29.identity_reliability(clusters, p)
        st['q25'] = q
        stats[n] = st
        r = base[n]
        print(f"{n:10s} {q:5.2f} {st['contra25']:8.2f} "
              f"{st['contra60']:8.2f} {st['under60']:8.2f} "
              f"{st['silent60']:8.2f} {r['tp']:4d}/{r['fp']:<5d} "
              f"{r['recall']:6.2f}")
    (OUT / 'reliability_stats.json').write_text(json.dumps(
        stats, ensure_ascii=False, indent=1))
    # ---- (3) ptcourt4 見逃し近傍ダンプ ----
    cj, clusters = build_clusters('ptcourt4', p)
    print("\n=== ptcourt4 clusters near missed GTs ===")
    for gt in (1191, 1881, 3471):
        print(f"-- GT {gt} --")
        for cl in clusters:
            if abs(cl['pred'] - gt) <= 170:
                mg = cl['maxgap']
                v = verdicts(cl, p)
                print(f"  pred {cl['pred']:7.1f} rep {cl['rep']['kind']} "
                      f"jonly {cl['j_only']} gap {mg['gap'][0]:.0f}-"
                      f"{mg['gap'][1]:.0f} len {mg['gap_len']:.0f} "
                      f"turn {mg.get('turnover')} swapC "
                      f"{mg.get('swap_cluster')} sig {mg.get('swap_sig')} "
                      f"nm {mg.get('n_matched')} | li swapC "
                      f"{mg.get('li_swap_cluster')} sig "
                      f"{mg.get('li_swap_sig')} turn "
                      f"{mg.get('li_turnover')} nm "
                      f"{mg.get('li_n_matched')} | fb frac "
                      f"{mg.get('fb_swap_frac')} sig "
                      f"{mg.get('fb_swap_sig')} turn {mg.get('fb_turn')} "
                      f"| cl swapCmax {cl['swapC_max']} li_max "
                      f"{cl['li_swapC_max']} qual "
                      f"{cl['qual'] is not None} li_qual "
                      f"{cl['li_qual'] is not None} verdicts {v} "
                      f"members {[round(c['pred']) for c in cl['members']]}")
    # GT 近傍 (±90) の単独強証拠カバー
    print("\n=== solo-strong coverage per GT (ptcourt4) ===")
    for gt in cj['gt']:
        near = [cl for cl in clusters if abs(cl['pred'] - gt) <= 90]
        solo = {}
        for cl in near:
            v = verdicts(cl, p)
            for src, x in v.items():
                if x == 1:
                    solo.setdefault(src, []).append(round(cl['pred']))
        print(f"  GT {gt}: solo sources {solo}")


if __name__ == '__main__':
    main()
