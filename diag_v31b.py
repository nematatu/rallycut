#!/usr/bin/env python3
"""v31 診断 (cluster level): dutch1 の GT クラスタが選択器の
どのゲートで落ちるかを、条件ごとに分解して表示する。
pipeline_v30.select のセットアップをそのまま流用し (本体は不変)、
各クラスタについて swapA/swapB/match(0.65/0.3)/xmatch/struct/
soloL/soloT の全条件を個別に評価する。
"""
import json, sys, copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v22 as P22M
import pipeline_v23 as P23M
import pipeline_v24 as P24M
from pipeline_v21 import veto_value
from pipeline_v16 import kind_guard_swap, kind_guard_match
from v23_features import union_rallies

GT = [1249, 2458, 3487, 4300, 5491, 6391, 7858, 8785]


def setup(name, p):
    cdir = P30.CANDS_DIR
    cj = json.loads((cdir / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    health = P24M.identity_health(cj['candidates'])
    level = P30.li_level_of(health, p)
    cands = P20M.filter_cands(cj['candidates'], 'VJ')
    cands = copy.deepcopy(cands)
    for c in cands:
        c['gap_end_r'] = float(c['gap'][1])
    if p['gap_mode'] == 'orig':
        cands = P23M._restore_orig(cands)
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
    starts18 = np.array([float(r[0]) for r in l18['rallies_f']])
    urallies = union_rallies(
        rallies, [tuple(map(float, r)) for r in l18['rallies_f']])
    starts_u = np.array([a for a, b in urallies])
    clusters = P21M.build_clusters21(cands, p)
    if p['j_regroup']:
        clusters = P23M._merge_j23(clusters, p)
    elif p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
    P30._li_agg25(clusters, p)
    for cl in clusters:
        for c in cl['members']:
            c['n_after'] = int(((starts > c['pred'])
                                & (starts <= dur)).sum())
    for cl in clusters:
        for c in cl['members']:
            c['x_nb'] = P30._next_break(rallies, P30._eff_gap_end(c), dur,
                                        p['nb_gap'])
        hl = P30._h_loc(cl)
        cl['h_loc'] = hl
        loc = P30._loc_level(hl, p) if p['loc_gate'] else 0
        if p['loc_gate'] and level == 0 and loc > 0:
            cl['li_level26'] = min(loc, p['loc_cap'])
            cl['promoted26'] = True
        else:
            cl['li_level26'] = level
            cl['promoted26'] = False
        cl['sb_block26'] = False
    if p['loc_gate'] and p['sb_on']:
        for i, cl in enumerate(clusters):
            if not cl['promoted26']:
                continue
            ge = P30._sb_ge(cl, p)
            for o in clusters:
                if o['pred'] > cl['pred'] \
                        and (p['sb_jblock'] or not o['j_only']) \
                        and abs(P30._sb_ge(o, p) - ge) <= p['sb_tol'] \
                        and (o['li_qual'] is not None
                             or (p['sb_mode'] == 'v26'
                                 and o.get('li_qual_ns') is not None)):
                    cl['sb_block26'] = True
                    break
    for cl in clusters:
        ge = P30._sb_ge(cl, p)
        cl['sb2_block'] = any(
            cl['pred'] < o['pred'] <= cl['pred'] + p['swapA_sb2_win']
            and o['li_qual'] is not None
            and abs(P30._sb_ge(o, p) - ge) > 30
            for o in clusters)
    P30._attach_ctx_on(clusters, name, rallies, p)
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
    for cl in clusters:
        ge = float(cl['maxgap']['gap'][1])
        nxt = [o for o in clusters
               if o['pred'] > ge + 60
               and o['maxgap']['gap_len'] >= p['struct_gap_min']]
        if nxt:
            o = min(nxt, key=lambda o: o['pred'])
            cnt_n = int(((starts >= ge) & (starts < o['pred'])).sum())
            cl['struct_next_ok'] = bool(
                p['struct_next_dur_lo'] <= o['pred'] - ge
                <= p['struct_next_dur_hi']
                and p['struct_next_cnt_lo'] <= cnt_n
                <= p['struct_next_cnt_hi'])
        else:
            cl['struct_next_ok'] = True
    rel, rel_q = P30.identity_reliability(clusters, p)
    rel30 = P30.reliability30(clusters, p, rel=rel, q=rel_q)
    return dict(cj=cj, bounds=bounds, LS=LS, dur=dur, health=health,
                level=level, rallies=rallies, starts=starts,
                starts18=starts18, urallies=urallies, starts_u=starts_u,
                clusters=clusters, rel=rel, rel_q=rel_q, rel30=rel30)


def trace_cluster(cl, cnt, seg, cnt_u, p, last_route=None):
    """各経路の条件を個別に評価し、通った条件と落ちた条件を返す。"""
    mg = cl['maxgap']
    ts = p['turn_thr_scale']
    out = {}
    veto = veto_value(cl, p)
    veto_ok = veto is None or veto <= p['swap_veto']
    fb_presence = bool(p['fb_waive']
                       and mg.get('fb_n_pre', 0) >= p['fb_n_min']
                       and mg.get('fb_n_post', 0) >= p['fb_n_min']
                       and mg.get('fb_swap_frac') is not None
                       and mg['fb_swap_frac'] >= p['waive_swapfrac'])
    post_ok = len(mg['post']) > 0 or fb_presence
    pre_ok = len(mg['pre']) > 0 or fb_presence
    gl_r = mg['gap_len']
    gl_o = mg.get('gap_len_orig', gl_r)
    hybrid = p['gap_mode'] == 'hybrid'

    def gap_ge(thr):
        return gl_r >= thr or (hybrid and gl_o >= thr)
    # swapA
    tf = p['turn_swap_min']
    if p['use_conclusive'] and cl['qual'] is not None \
            and cl['qual']['swap_cluster'] is not None \
            and cl['qual']['swap_cluster'] >= p['swap_conclusive']:
        tf = p['turn_conclusive']
    out['swapA'] = dict(
        qual=cl['qual'] is not None,
        cnt=cnt >= p['cnt_swap'], seg=seg >= p['min_seg'],
        turn=(mg['turnover'] is not None
              and mg['turnover'] >= tf * ts),
        turn_v=mg['turnover'], turn_floor=tf,
        kguard=kind_guard_swap(cl, 16.0, p))
    # swapB
    out['swapB'] = dict(
        swapC=(cl['swapC_max'] is not None
               and cl['swapC_max'] >= p['swap_thr']),
        gap_long=gap_ge(p['gap_long']),
        gap_hi=(p['swapB_gap_hi'] is None or gl_r <= p['swapB_gap_hi']),
        cnt=cnt >= p['cnt_long'], seg=seg >= p['min_seg'],
        turn=(mg['turnover'] is not None
              and mg['turnover'] >= p['turn_long_min'] * ts),
        turn_v=mg['turnover'])
    # match @0.65 / @0.3
    for thr, key in ((p['turn_match'], 'match065'),
                     (0.3, 'match030')):
        out[key] = dict(
            turn=(mg['turnover'] is not None
                  and mg['turnover'] >= thr * ts),
            turn_v=mg['turnover'], cnt=cnt >= p['cnt_match'],
            gap=gap_ge(p['gap_match']), veto=veto_ok, veto_v=veto,
            pre=pre_ok, post=post_ok, rest=cl['rest'] <= p['rest_match'],
            rest_v=cl['rest'], seg=seg >= p['min_seg'],
            kguard=kind_guard_match(cl, p))
    # xmatch
    out['xmatch'] = P30._xmatch(cl, cnt_u, seg, p)
    # struct (+ struct_contra)
    out['struct'] = dict(
        cnt=cnt >= p['struct_cnt_min'],
        gap=mg['gap_len'] >= p['struct_gap_min'],
        rest=cl['rest'] <= p['struct_rest_max'],
        seg=seg >= p['struct_seg_min'],
        kguard=(cl['j_only'] or kind_guard_match(cl, p)),
        contra_ok=not _struct_contra_blocks(cl, p),
        ctx=(cl.get('ctx_on_pre')),
        next_ok=cl.get('struct_next_ok'))
    # soloL / soloT (型が contra の場合のみ有効だが条件自体は測る)
    cnt_ok_u = cnt_u is not None and cnt_u >= p['soloL_cnt_u_min']
    turn_soloL = (mg.get('li_turnover')
                  if p['li_turn_src'] == 'mg' else
                  (cl['li_qual'] or {}).get('li_turnover'))
    out['soloL'] = dict(
        li_qual=cl['li_qual'] is not None,
        seg=seg >= p['min_seg'], cnt_u=cnt_ok_u, cnt_u_v=cnt_u,
        turn=(turn_soloL is not None
              and turn_soloL >= p['soloL_turn_min'] * ts),
        turn_v=turn_soloL,
        kguard=kind_guard_swap(cl, 16.0, p))
    out['soloT'] = dict(
        turn=(mg.get('turnover') is not None
              and mg['turnover'] >= p['soloT_turn_min'] * ts),
        turn_v=mg['turnover'],
        li_turn=(mg.get('li_turnover') is not None
                 and mg['li_turnover'] >= p['soloT_li_turn_min']),
        li_turn_v=mg.get('li_turnover'),
        cnt_u=(cnt_u is not None and cnt_u >= p['soloT_cnt_u_min']),
        cnt_u_v=cnt_u, seg=seg >= p['min_seg'],
        gap=(p['gap_match'] <= mg['gap_len'] <= p['soloT_gap_hi']),
        gap_v=mg['gap_len'], rest=cl['rest'] <= p['rest_match'],
        swap_ok=(cl['swapC_max'] is None
                 or cl['swapC_max'] <= p['swap_veto']),
        kguard=kind_guard_match(cl, p))
    return out


def _struct_contra_blocks(cl, p):
    if not p.get('struct_contra'):
        return False
    ms = cl['members']
    turns = [c['turnover'] for c in ms if c.get('turnover') is not None]
    if turns and max(turns) <= p['struct_contra_turn']:
        swaps = [c['swap_cluster'] for c in ms
                 if c.get('swap_cluster') is not None
                 and c.get('n_matched', 0) >= 2]
        lis = [c['li_swap_cluster'] for c in ms
               if c.get('li_swap_cluster') is not None
               and c.get('li_n_matched', 0) >= 2]
        if (not swaps or max(swaps) <= p['struct_contra_swap']) \
                and (not lis or max(lis) <= p['struct_contra_swap']):
            return True
    return False


def main():
    p = dict(P30.P30F)
    st = setup('dutch1', p)
    clusters = st['clusters']
    starts, starts_u = st['starts'], st['starts_u']
    print(f"dutch1: clusters {len(clusters)} H={st['health']:.3f} "
          f"li_level={st['level']} rel={st['rel']:.2f} "
          f"type={st['rel30']['types']} contra={st['rel30']['contra']:.2f} "
          f"under60={st['rel30']['under60']:.2f}")
    # カスケード状態を再現しつつ、各クラスタをトレース
    last_pred = 0.0
    last_acc = -1e9
    last_route = None
    history = []
    for cl in clusters:
        pred = cl['pred']
        if history and pred - last_acc < p['refractory']:
            continue
        cnt = int(((starts >= last_pred) & (starts < pred)).sum())
        seg = pred - last_pred
        cnt_u = int(((starts_u >= last_pred) & (starts_u < pred)).sum())
        near = [g for g in GT if abs(pred - g) <= 120]
        is_fp = abs(pred - 3100.3) < 5 or abs(pred - 8944.3) < 5
        if near or is_fp:
            prev_gt = max([0.0] + [g for g in GT if g < pred - 30])
            cnt_sa = int(((starts >= prev_gt)
                          & (starts < pred)).sum())
            seg_sa = pred - prev_gt
            cnt_u_sa = int(((starts_u >= prev_gt)
                           & (starts_u < pred)).sum())
            mg = cl['maxgap']
            print(f"\n== cluster pred {pred:.1f} rep {cl['rep']['kind']} "
                  f"j_only={cl['j_only']} members={len(cl['members'])} "
                  f"nearGT={near} {'FP3100/8944' if is_fp else ''}")
            print(f"   cascade: cnt={cnt} seg={seg:.0f} cnt_u={cnt_u} "
                  f"last_pred={last_pred:.0f} last_route={last_route}")
            print(f"   standalone(from prevGT {prev_gt:.0f}): "
                  f"cnt={cnt_sa} seg={seg_sa:.0f} cnt_u={cnt_u_sa}")
            print(f"   mg: turn={mg['turnover']} gap={mg['gap_len']:.0f} "
                  f"(orig {mg.get('gap_len_orig', -1):.0f}) "
                  f"swapC={mg['swap_cluster']} n={mg['n_matched']} "
                  f"sig={mg['swap_sig']} pre={len(mg['pre'])} "
                  f"post={len(mg['post'])} li_turn={mg.get('li_turnover')} "
                  f"li_swapC={mg.get('li_swap_cluster')} "
                  f"li_n={mg.get('li_n_matched')} "
                  f"li_sig={mg.get('li_swap_sig')} "
                  f"fb_frac={mg.get('fb_swap_frac')} "
                  f"fb_turn={mg.get('fb_turn')}")
            print(f"   cl: qual={cl['qual']} swapC_max={cl['swapC_max']} "
                  f"rest={cl['rest']} ctx_on_pre={cl.get('ctx_on_pre')} "
                  f"li_qual={cl['li_qual']} li_swapC_max={cl['li_swapC_max']} "
                  f"li_mturn={cl['li_mturn']} h_loc={cl.get('h_loc')} "
                  f"li_level26={cl.get('li_level26')} "
                  f"promoted={cl.get('promoted26')} "
                  f"sb_block={cl.get('sb_block26')} "
                  f"verdicts={P30._src_verdicts(cl)}")
            print(f"   members: "
                  f"{[(round(c['pred'],1), c['kind'], c['turnover'], c['swap_cluster'], c['gap_len'] if 'gap_len' in c else None) for c in cl['members']]}")
            for label, (cc, ss, uu) in (('cascade', (cnt, seg, cnt_u)),
                                        ('standalone', (cnt_sa, seg_sa, cnt_u_sa))):
                tr = trace_cluster(cl, cc, ss, uu, p, last_route)
                print(f"   -- {label}:")
                for route in ('swapA', 'swapB', 'match065', 'match030',
                              'soloL', 'soloT'):
                    d = tr[route]
                    fails = [k for k, v in d.items()
                             if isinstance(v, bool) and not v]
                    print(f"      {route}: {'PASS' if not fails else 'FAIL ' + str(fails)} "
                          f"{ {k: v for k, v in d.items() if '_v' in k or k in ('turn_floor',)} }")
                s = tr['struct']
                fails = [k for k, v in s.items()
                         if isinstance(v, bool) and not v]
                print(f"      struct: {'PASS' if not fails else 'FAIL ' + str(fails)} "
                      f"ctx_on_pre={s['ctx']} next_ok={s['next_ok']}")
                print(f"      xmatch: {tr['xmatch']}")
        ok, branch, ov = P30._eval27(
            cl, cnt, seg, last_route, p, 16.0, st['dur'], 1.0,
            cnt_fb=cnt, li_level=cl['li_level26'], cnt_u=cnt_u,
            last_pred=last_pred, promoted=cl['promoted26'],
            sb_block=cl['sb_block26'], n_acc=len(history))
        if ok:
            history.append((pred, cl['maxgap']['gap'][1],
                            branch.split('+')[0]))
            last_pred = pred
            last_acc = pred
            last_route = branch.split('+')[0]
            print(f"   >> ACCEPTED as {branch} (cascade)")
    print(f"\naccepted: {[(round(h[0],1), h[2]) for h in history]}")


if __name__ == '__main__':
    main()
