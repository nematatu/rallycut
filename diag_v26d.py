#!/usr/bin/env python3
"""v26 診断 (d): クラスタ単位で (a) 局所健全度 h_loc と昇格ガード
(leak / post_run)、(b) xmatch (完全 turnover) 候補を全9動画で実測。

leak: li の post アンカー (v24 定義: post_from = max(eff_gap_end-2,
pred+45) 以降の union ラリー先頭3件) の内部最大ギャップ。
eff_gap_end は v24 の patho 規則 (orig gap_len>=300 なら頑健 gap_end、
それ以外は orig gap_end)。
post_run: eff_gap_end 以降、>=40s のラリー間ギャップが来るまでに
始まる union ラリーの本数。
h_loc: メンバーの li_sig_margin の最大 (li_n_matched>=2 かつ
li_swap_sig が None でないメンバーに限る)。
"""
import copy, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v25 as P25
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v23 as P23M
from v23_features import union_rallies

VIDEOS = P25.VIDEOS + ('court4d2',)
PATHO = 300.0
POST_DELAY = 45.0


def eff_gap_end(c):
    o = c.get('orig') or {}
    if float(o.get('gap_len', 0.0)) >= PATHO:
        return float(c['gap_end_r'])
    return float((o.get('gap') or c['gap'])[1])


def member_guards(c, union):
    ge = eff_gap_end(c)
    post_from = max(ge - 2, c['pred'] + POST_DELAY)
    post = [r for r in union if r[0] >= post_from][:3]
    leak = 0.0
    for i in range(len(post) - 1):
        leak = max(leak, post[i + 1][0] - post[i][1])
    run = 0
    prev_end = None
    for a, b in union:
        if a < ge:
            prev_end = b
            continue
        if prev_end is not None and a - prev_end >= 40.0 and run > 0:
            break
        run += 1
        prev_end = b
    return leak, run


def q_of(c):
    if c.get('li_n_matched', 0) >= 2 and c.get('li_swap_sig') is not None:
        return float(c.get('li_sig_margin') or 0.0)
    return 0.0


def main():
    p = dict(P25.P25F)
    for name in VIDEOS:
        cj = json.loads((P25.CANDS_DIR / f'{name}_cands.json').read_text())
        gt = cj['gt']
        cands = P20M.filter_cands(cj['candidates'], 'VJ')
        cands = copy.deepcopy(cands)
        for c in cands:
            c['gap_end_r'] = float(c['gap'][1])
        if p['gap_mode'] == 'orig':
            cands = P23M._restore_orig(cands)
        l16 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
        l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
        union = union_rallies(
            [tuple(map(float, r)) for r in l16['rallies_f']],
            [tuple(map(float, r)) for r in l18['rallies_f']])
        for c in cands:
            lk, rn = member_guards(c, union)
            c['x_leak'], c['x_run'] = lk, rn
        clusters = P21M.build_clusters21(cands, p)
        if p['j_regroup']:
            clusters = P23M._merge_j23(clusters, p)
        P25._li_agg25(clusters, p)

        def gtd(pred):
            return min(abs(pred - g) for g in gt)

        print(f"\n===== {name} GT {gt}")
        print("-- h_loc >= 0.40 のクラスタ (昇格候補) --")
        for cl in clusters:
            hl = max((q_of(c) for c in cl['members']), default=0.0)
            if hl < 0.40:
                continue
            q = cl['li_qual'] or cl.get('li_qual_ns')
            gtxt = ''
            if q is not None:
                gtxt = (f"qual@{q['pred']:.0f} leak {q['x_leak']:.0f} "
                        f"run {q['x_run']}")
            print(f"  CL@{cl['pred']:7.1f} h_loc {hl:.2f} GTdist {gtd(cl['pred']):6.0f} "
                  f"jonly {cl['j_only']} {gtxt}")
        print("-- xmatch 候補 (li_turn>=0.9, nm<=1, npre>=3, npost>=1, "
              "seg 変化, mg gap>=120) --")
        for cl in clusters:
            if cl['j_only'] or cl['maxgap']['gap_len'] < 120:
                continue
            for c in cl['members']:
                if (c.get('li_turnover') is not None
                        and c['li_turnover'] >= 0.9
                        and c.get('li_n_matched', 99) <= 1
                        and c.get('li_n_pre', 0) >= 3
                        and c.get('li_n_post', 0) >= 1
                        and c.get('li_seg_pre', -1) >= 0
                        and c.get('li_seg_post', -1) >= 0
                        and c['li_seg_pre'] != c['li_seg_post']):
                    print(f"  CL@{cl['pred']:7.1f} GTdist {gtd(cl['pred']):6.0f} "
                          f"member {c['kind']}@{c['pred']:.0f} "
                          f"li_turn {c['li_turnover']:.2f} nm {c['li_n_matched']} "
                          f"npre {c['li_n_pre']} npost {c['li_n_post']} "
                          f"gap {cl['maxgap']['gap_len']:.0f}")
                    break


if __name__ == '__main__':
    main()
