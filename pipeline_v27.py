#!/usr/bin/env python3
"""v27 選択器: v26 (P26F) を土台に、runs/v27 の頑健化 li 特徴と
2つの選択段の修正を加える。

1. **joint 系経路の同一性 veto** (j_id_veto): v26 held-out
   (court3d2) では joint FP の大半が、li が実測で「サイド交代
   なし」と言っている (li_swap_sig が測れて 1.0 のメンバーが
   おらず、li_swapC_max が小さい) クラスタで発火していた。
   開発動画の joint 的中は、li 未測定 (irish 2600 / gltc 3034)
   か li が肯定的 (swap 高 / sig 1.0) のどちらかだった。
   mode='lineg': li sig が測れているのに sig==1.0 のメンバーが
   皆無で li_swapC_max <= j_veto_swap_max のクラスタでは
   joint / jointA / jointB を発火させない (jswap は元々 qual
   必須なので対象外)。mode='zero': 同一性証拠 (global / li /
   fb) が完全にゼロのクラスタでのみ発火させない (実測では
   該当する受理が無く無力だった対照モード)。
2. **sb ガードの厳格化** (sb_mode='strict'): v26 の sb は後方
   クラスタに li_qual_ns があるだけでも昇格を抑止したが、
   court3d2 GT2977 では正位置クラスタ (pred 2992) が Δ+92 の
   後方クラスタ (3069, ns qual のみ) のために抑止され、両方とも
   落ちた。'strict' では後方クラスタに厳格 li_qual がある場合
   のみ抑止する。'v26' は従来通り (対照)。

候補・特徴は runs/v27 (v27_features.py)。スイッチを全て切る
(j_id_veto='off', sb_mode='v26') と、runs/v27 候補に対する
P26F を再現する (対照実験)。
"""
import sys, json, copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v8 import evaluate
from pipeline_v16 import kind_guard_swap, kind_guard_match
import pipeline_v20 as P20M
import pipeline_v21 as P21M
from pipeline_v21 import veto_value
import pipeline_v22 as P22M
import pipeline_v23 as P23M
import pipeline_v24 as P24M
from pipeline_v24 import li_veto_value

OUT = ROOT / 'runs' / 'v27'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = P24M.VIDEOS + ('court4', 'court4d2', 'court3d2')
CANDS_DIR = ROOT / 'runs' / 'v27'

P27 = dict(P24M.P24F,
           j_id_veto='off', j_veto_swap_max=0.25, a_id_veto='off',
           sb_mode='v26', sb_jblock=True, cnt_u_mode='pred',
           li_gate_mode='binary', li_health_lo=0.035, li_health_hi=0.055,
           li_mid_turn_swap_min=0.35, li_mid_turn_scale=1.0,
           li_mid_qual_play_strict=True,
           li_mid_turn_swap_min_ns=0.6, li_mid_routes='ABM',
           li_pred_mode='cluster', li_pred_full=False,
           tail_on=False, tail_gap_min=90.0, tail_turn_min=0.85,
           tail_pre_min=2, tail_fbpost_max=20, tail_n_after_max=None,
           tail_margin=15.0,
           # v26: 局所健全度ゲート + xmatch
           loc_gate=False, loc_mid=0.4, loc_full=0.9, loc_cap=1,
           sb_on=True, sb_tol=20.0,
           nb_on=True, nb_min=120.0, nb_gap=50.0,
           promo_cnt_min=None,
           x_on=False, x_turn=0.9, x_nm_max=1, x_npre_min=3,
           x_npost_min=1, x_gap_min=120.0)


def li_level_of(health, p):
    """0=off, 1=mid, 2=full。binary モードは v24 の二値ゲート。"""
    if p['li_gate_mode'] == 'binary':
        return 2 if health < p['li_health_thr'] else 0
    if health < p['li_health_lo']:
        return 2
    if health < p['li_health_hi']:
        return 1
    return 0



def _id_evidence(cl):
    """クラスタの同一性証拠の要約 (joint veto 用)。"""
    ms = cl['members']
    return dict(
        li_sig_any=any(c.get('li_swap_sig') is not None for c in ms),
        li_sig_pos=any(c.get('li_swap_sig') == 1.0 for c in ms),
        li_swap_max=cl.get('li_swapC_max'),
        g_any=any(c.get('swap_sig') is not None
                  or (c.get('n_matched', 0) >= 1
                      and c.get('swap_cluster') is not None)
                  for c in ms),
        fb_any=any(c.get('fb_n_match', 0) >= 1
                   and c.get('fb_swap_frac') is not None for c in ms),
        li_any=any(c.get('li_swap_sig') is not None
                   or (c.get('li_n_matched', 0) >= 1
                       and c.get('li_swap_cluster') is not None)
                   for c in ms))


def _joint_blocked(cl, p):
    """joint 系経路 (joint/jointA/jointB) の同一性 veto。"""
    mode = p.get('j_id_veto', 'off')
    if mode == 'off' or not cl['j_only']:
        return False
    ev = _id_evidence(cl)
    if mode == 'zero':
        return not (ev['g_any'] or ev['li_any'] or ev['fb_any'])
    if mode == 'lineg':
        return bool(ev['li_sig_any'] and not ev['li_sig_pos']
                    and ev['li_swap_max'] is not None
                    and ev['li_swap_max'] <= p['j_veto_swap_max'])
    return False


def _li_negative(cl, p):
    """li が実測で「サイド交代なし」と言っているか (lineg 条件)。"""
    ev = _id_evidence(cl)
    return bool(ev['li_sig_any'] and not ev['li_sig_pos']
                and ev['li_swap_max'] is not None
                and ev['li_swap_max'] <= p['j_veto_swap_max'])


def _eval23_27(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
               cnt_fb=None):
    """P23M._eval23 の v27 版: j_only の joint 経路に同一性 veto
    を挟み、a_id_veto='lineg' のときは native swapA の受理も
    li-negative なら取り消す。それ以外は _eval23 と同一。"""
    if cl['j_only'] and _joint_blocked(cl, p):
        return False, ''
    ok, branch = P23M._eval23(cl, cnt, seg, last_route, p, LS, dur,
                               ts, j_scale, cnt_fb=cnt_fb)
    if ok and branch == 'swapA' and not cl['j_only'] \
            and p.get('a_id_veto', 'off') == 'lineg' \
            and _li_negative(cl, p):
        return False, ''
    return ok, branch


def _li_agg25(clusters, p):
    """v24 の _li_agg に非厳格版 qual (li_qual_ns) を追加する。
    li_qual / li_swapC_max / li_mturn は v24 と同一に保つ。"""
    P24M._li_agg(clusters, p)
    for cl in clusters:
        ms = cl['members']
        qual = [c for c in ms
                if c.get('li_swap_cluster') is not None
                and c['li_swap_cluster'] >= p['swap_thr']
                and c.get('li_n_matched', 0) >= 2
                and c.get('li_swap_sig') == 1.0
                and (c.get('li_swap_play') is None
                     or c['li_swap_play'] >= 0.5)]
        cl['li_qual_ns'] = max(qual, key=lambda c: c['li_swap_cluster']) \
            if qual else None


def _tail_member(cl, p, dur, last_pred):
    """窓端 tail 条件を満たす最初のメンバーを返す (なければ None)。"""
    best = None
    for c in cl['members']:
        if c['gap'][1] < dur - p['tail_margin']:
            continue
        if len(c['post']) != 0:
            continue
        if c['gap_len'] < p['tail_gap_min']:
            continue
        if c['turnover'] is None or c['turnover'] < p['tail_turn_min']:
            continue
        if len(c['pre']) < p['tail_pre_min']:
            continue
        if c.get('fb_n_post', 0) > p['tail_fbpost_max']:
            continue
        if p['tail_n_after_max'] is not None \
                and c.get('n_after', 0) > p['tail_n_after_max']:
            continue
        if c['pred'] - last_pred < p['min_seg']:
            continue
        if best is None or c['pred'] < best['pred']:
            best = c
    return best


def _eval25_core27(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
                 cnt_fb=None, li_level=0, cnt_u=None, last_pred=0.0):
    """v25 の評価そのもの。戻り値 (ok, branch, pred_override)。"""
    ok, branch = _eval23_27(cl, cnt, seg, last_route, p, LS, dur, ts,
                              j_scale, cnt_fb=cnt_fb)
    if ok or cl['j_only']:
        return ok, branch, None
    mg = cl['maxgap']
    # --- 窓端 tail 経路 (post 欠落時の pre 側証拠のみでの受理) ---
    if p['tail_on']:
        tm = _tail_member(cl, p, dur, last_pred)
        if tm is not None:
            veto = veto_value(cl, p)
            if (veto is None or veto <= p['swap_veto']) \
                    and cnt >= p['cnt_match'] \
                    and cl['rest'] <= p['rest_match'] \
                    and kind_guard_match(cl, p):
                return True, 'tailmatch', float(tm['pred'])
    if not li_level:
        return False, '', None
    # li 経路の本数は union ラリーで数える (v24 と同じ)。
    if cnt_u is not None:
        cnt = cnt_u
    hybrid = p['gap_mode'] == 'hybrid'
    gl_r = mg['gap_len']
    gl_o = mg.get('gap_len_orig', gl_r)

    def gap_ge(thr):
        return gl_r >= thr or (hybrid and gl_o >= thr)

    mid = li_level == 1
    li_turn_mg = mg.get('li_turnover')
    cnt_swap_li = p['cnt_swap'] if p.get('li_cnt_swap') is None \
        else p['li_cnt_swap']
    # pred のメンバー寄せは mid 帯でのみ既定で有効 (full 帯は
    # v24 の較正がクラスタ pred 前提で、寄せると cascade の
    # cnt_u が 1 本差で崩れる箇所がある: court2sf GT5944)。
    member_pred = p['li_pred_mode'] == 'member' \
        and (mid or p['li_pred_full'])
    if p['li_swap']:
        if cnt >= cnt_swap_li and seg >= p['min_seg'] \
                and kind_guard_swap(cl, LS, p):
            if mid:
                # mid 帯は二段構え: play 裏付けのある厳格 qual は
                # 通常の mid 下限、裏付けの無い ns qual は高い
                # turnover を要求する (実測: GT593 は厳格 qual で
                # turn 0.44、GT1468 は ns qual で turn 0.71、
                # FP 2件は ns qual で turn 0.5)。
                attempts = []
                if cl['li_qual'] is not None:
                    attempts.append(
                        (cl['li_qual'], p['li_mid_turn_swap_min']))
                if cl['li_qual_ns'] is not None and (
                        cl['li_qual'] is None
                        or cl['li_qual_ns']['pred']
                        != cl['li_qual']['pred']):
                    attempts.append(
                        (cl['li_qual_ns'],
                         p['li_mid_turn_swap_min_ns']))
                for q, turn_floor in attempts:
                    turn = li_turn_mg if p['li_turn_src'] == 'mg' \
                        else q.get('li_turnover')
                    if turn is None:
                        continue
                    if p['use_conclusive'] \
                            and q['li_swap_cluster'] is not None \
                            and q['li_swap_cluster'] \
                            >= p['swap_conclusive']:
                        turn_floor = p['turn_conclusive']
                    if turn >= turn_floor * ts:
                        ov = float(q['pred']) if member_pred else None
                        return True, 'liswapA', ov
            elif cl['li_qual'] is not None:
                q = cl['li_qual']
                turn = li_turn_mg if p['li_turn_src'] == 'mg' \
                    else q.get('li_turnover')
                if turn is not None:
                    turn_floor = p['turn_swap_min'] \
                        if p['li_turn_swap_min'] is None \
                        else p['li_turn_swap_min']
                    if p['use_conclusive'] \
                            and q['li_swap_cluster'] is not None \
                            and q['li_swap_cluster'] \
                            >= p['swap_conclusive']:
                        turn_floor = p['turn_conclusive']
                    if turn >= turn_floor * ts:
                        ov = float(q['pred']) if member_pred else None
                        return True, 'liswapA', ov
        if (not mid or 'B' in p['li_mid_routes']) \
                and cl['li_swapC_max'] is not None \
                and cl['li_swapC_max'] >= p['swap_thr'] \
                and gap_ge(p['gap_long']) \
                and (p['li_gap_hi'] is None
                     or gl_r <= p['li_gap_hi']
                     or (hybrid and gl_o <= p['li_gap_hi'])) \
                and cnt >= max(p['cnt_long'], cnt_swap_li) \
                and seg >= p['min_seg'] \
                and li_turn_mg is not None \
                and li_turn_mg >= p['turn_long_min'] * ts:
            return True, 'liswapB', None
    if p['li_match'] and (not mid or 'M' in p['li_mid_routes']):
        thr = p['turn_match_after'] if last_route == 'match' \
            else p['turn_match']
        if mid:
            thr = thr * p['li_mid_turn_scale']
        if p['li_turn_src'] == 'member' \
                and cl.get('li_mturn_member') is not None:
            mm = cl['li_mturn_member']
            turn_m = cl['li_mturn']
            lv = mm.get('li_swap_cluster')
            sig_m = mm.get('li_swap_sig')
            npre = mm.get('li_n_pre', 0)
            npost = mm.get('li_n_post', 0)
            sameseg_ok = not p['li_match_sameseg'] or (
                mm.get('li_seg_pre', -1) >= 0
                and mm.get('li_seg_pre') == mm.get('li_seg_post'))
            src_member = mm
        else:
            turn_m = li_turn_mg
            lv = li_veto_value(cl, p)
            sig_m = mg.get('li_swap_sig')
            npre = mg.get('li_n_pre', 0)
            npost = mg.get('li_n_post', 0)
            sameseg_ok = not p['li_match_sameseg'] or (
                mg.get('li_seg_pre', -1) >= 0
                and mg.get('li_seg_pre') == mg.get('li_seg_post'))
            src_member = mg
            if mg.get('li_n_matched', 0) < 2:
                return False, '', None
        if turn_m is None:
            return False, '', None
        if p['li_veto_mode'] == 'off':
            lv_ok = True
        elif p['li_veto_mode'] == 'sig':
            lv_ok = lv is None or lv <= p['swap_veto'] \
                or sig_m != 1.0
        else:
            lv_ok = lv is None or lv <= p['swap_veto']
        if turn_m >= thr * ts \
                and cnt >= p['cnt_match'] \
                and gap_ge(p['gap_match']) \
                and lv_ok \
                and sameseg_ok \
                and npre > 0 and npost > 0 \
                and cl['rest'] <= p['rest_match'] \
                and seg >= p['min_seg'] \
                and kind_guard_match(cl, p):
            ov = float(src_member['pred']) if member_pred else None
            return True, 'limatch', ov
    return False, '', None


# ---------------- v26 追加機構 ----------------

def _h_loc(cl):
    """クラスタの局所健全度: li が測れている (n_matched>=2 かつ
    li_swap_sig が None でない) メンバーの li_sig_margin の最大。"""
    q = [float(c.get('li_sig_margin') or 0.0) for c in cl['members']
         if c.get('li_n_matched', 0) >= 2
         and c.get('li_swap_sig') is not None]
    return max(q) if q else 0.0


def _loc_level(hloc, p):
    if hloc >= p['loc_full']:
        return 2
    if hloc >= p['loc_mid']:
        return 1
    return 0


def _eff_gap_end(c):
    """v24 のアンカー gap_end 規則 (patho なら頑健 gap_end)。"""
    o = c.get('orig') or {}
    if float(o.get('gap_len', 0.0)) >= 300.0:
        return float(c['gap_end_r'])
    return float(c['gap'][1])


def _next_break(rallies, ge, dur, gap_thr):
    """ge から、v16 F ラリーの次の >=gap_thr ギャップ手前のラリー
    終了までの時間。無ければ dur - ge。"""
    prev_end = None
    for a, b in rallies:
        if b <= ge:
            prev_end = b
            continue
        if prev_end is not None and a - prev_end >= gap_thr:
            return prev_end - ge
        prev_end = b
    return dur - ge


def _promo_guards(cl, branch, cnt_u, p):
    """昇格 li 受理のガード (next_break / cnt_u)。"""
    if p['promo_cnt_min'] is not None:
        if cnt_u is None or cnt_u < p['promo_cnt_min']:
            return False
    if p['nb_on']:
        if branch == 'liswapA':
            ms = [m for m in (cl['li_qual'], cl.get('li_qual_ns'))
                  if m is not None]
        elif branch == 'liswapB':
            ms = [cl['maxgap']]
        else:  # limatch
            ms = [cl['li_mturn_member'] or cl['maxgap']]
        if not any(m.get('x_nb') is not None
                   and m['x_nb'] >= p['nb_min'] for m in ms):
            return False
    return True


def _xmatch(cl, cnt_u, seg, p):
    """試合交代経路: 完全な顔ぶれ交代 (li_turnover 高・照合ゼロ・
    セグメント変化) + 長い gap + 本数。"""
    if cl['maxgap']['gap_len'] < p['x_gap_min']:
        return False
    if cnt_u is None or cnt_u < p['cnt_match']:
        return False
    if seg < p['min_seg']:
        return False
    for c in cl['members']:
        if (c.get('li_turnover') is not None
                and c['li_turnover'] >= p['x_turn']
                and c.get('li_n_matched', 99) <= p['x_nm_max']
                and c.get('li_n_pre', 0) >= p['x_npre_min']
                and c.get('li_n_post', 0) >= p['x_npost_min']
                and c.get('li_seg_pre', -1) >= 0
                and c.get('li_seg_post', -1) >= 0
                and c['li_seg_pre'] != c['li_seg_post']):
            return True
    return False


def _eval27(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
            cnt_fb=None, li_level=0, cnt_u=None, last_pred=0.0,
            promoted=False, sb_block=False):
    ok, branch, ov = _eval25_core27(cl, cnt, seg, last_route, p, LS, dur,
                                  ts, j_scale, cnt_fb=cnt_fb,
                                  li_level=li_level, cnt_u=cnt_u,
                                  last_pred=last_pred)
    if ok and branch in ('liswapA', 'liswapB', 'limatch') and promoted:
        if (p['sb_on'] and sb_block) \
                or not _promo_guards(cl, branch, cnt_u, p):
            ok, branch, ov = False, '', None
        else:
            ov = None  # 昇格時はクラスタ pred で受理する
    if not ok and p['x_on'] and not cl['j_only']:
        if _xmatch(cl, cnt_u if cnt_u is not None else cnt, seg, p):
            return True, 'xmatch', None
    return ok, branch, ov


def select(name, p, mode='VJ', verbose=True, cands_dir=None):
    cdir = cands_dir or CANDS_DIR
    cj = json.loads((cdir / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    health = P24M.identity_health(cj['candidates'])
    level = li_level_of(health, p)
    cands = P20M.filter_cands(cj['candidates'], mode)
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
    from v23_features import union_rallies
    starts_u = np.array([a for a, b in union_rallies(
        rallies, [tuple(map(float, r)) for r in l18['rallies_f']])])
    clusters = P21M.build_clusters21(cands, p)
    if p['j_regroup']:
        clusters = P23M._merge_j23(clusters, p)
    elif p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
    _li_agg25(clusters, p)
    for cl in clusters:
        for c in cl['members']:
            c['n_after'] = int(((starts > c['pred'])
                                & (starts <= dur)).sum())
    # --- v26: 局所健全度によるクラスタ別 li レベルと昇格ガード ---
    for cl in clusters:
        for c in cl['members']:
            c['x_nb'] = _next_break(rallies, _eff_gap_end(c), dur,
                                    p['nb_gap'])
        hl = _h_loc(cl)
        cl['h_loc'] = hl
        loc = _loc_level(hl, p) if p['loc_gate'] else 0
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
            ge = cl['maxgap']['gap'][1]
            for o in clusters:
                if o['pred'] > cl['pred'] \
                        and (p['sb_jblock'] or not o['j_only']) \
                        and abs(o['maxgap']['gap'][1] - ge) <= p['sb_tol'] \
                        and (o['li_qual'] is not None
                             or (p['sb_mode'] == 'v26'
                                 and o.get('li_qual_ns') is not None)):
                    cl['sb_block26'] = True
                    break
    j_scale = 1.0
    if p['j_norm'] == 'div':
        pool = clusters if p['j_norm_scope'] == 'all' \
            else [c for c in clusters if c['j_only']]
        jturns = [c['maxgap']['turnover'] for c in pool
                  if c['maxgap']['turnover'] is not None]
        if jturns:
            j_scale = float(min(max(
                np.percentile(np.array(jturns), p['j_norm_q']),
                p['j_norm_floor']), 1.0))
    ts = p['turn_thr_scale']
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)

    def cnt_of(cl, last_pred):
        pred = cl['pred']
        cnt = int(((starts >= last_pred) & (starts < pred)).sum())
        if starts18 is not None and not cl['j_only'] \
                and p['cnt_mode'] in ('max18', 'max18n', 'rescue'):
            cnt18 = int(((starts18 >= last_pred)
                         & (starts18 < pred)).sum())
            if p['cnt_mode'] in ('max18', 'max18n'):
                cnt = max(cnt, cnt18)
            elif cnt < p['cnt_match'] \
                    and cnt18 >= p['cnt_rescue_ratio'] * max(cnt, 1):
                cnt = cnt18
        return cnt

    def cnt_fb_of(cl, last_pred, cnt16):
        if starts18 is None:
            return cnt16
        pred = cl['pred']
        cnt18 = int(((starts18 >= last_pred) & (starts18 < pred)).sum())
        if p['cnt_fb_mode'] == '18':
            return cnt18
        if p['cnt_fb_mode'] == 'rescue':
            if cnt16 < p['cnt_match'] \
                    and cnt18 >= p['cnt_rescue_ratio'] * max(cnt16, 1):
                cnt = cnt18
        return cnt16

    preds = []
    history = []
    last_pred = 0.0
    last_acc = -1e9
    last_route = None
    for cl in clusters:
        pred = cl['pred']
        if preds and pred - last_acc < p['refractory']:
            continue
        cnt = cnt_of(cl, last_pred)
        seg = pred - last_pred
        cnt_fb = cnt_fb_of(cl, last_pred, cnt)
        pred_u = pred
        if p['cnt_u_mode'] == 'member_max':
            pred_u = max(float(c['pred']) for c in cl['members'])
        cnt_u = int(((starts_u >= last_pred) & (starts_u < pred_u)).sum())
        ok, branch, ov = _eval27(cl, cnt, seg, last_route, p, LS, dur, ts,
                                 j_scale, cnt_fb=cnt_fb,
                                 li_level=cl['li_level26'],
                                 cnt_u=cnt_u, last_pred=last_pred,
                                 promoted=cl['promoted26'],
                                 sb_block=cl['sb_block26'])
        if not ok and p['defer'] and history:
            lp, lge, _lr = history[-1]
            if abs(cl['maxgap']['gap'][1] - lge) <= p['group_tol']:
                ppred = history[-2][0] if len(history) >= 2 else 0.0
                proute = history[-2][2] if len(history) >= 2 else None
                cnt2 = cnt_of(cl, ppred)
                seg2 = pred - ppred
                cnt_fb2 = cnt_fb_of(cl, ppred, cnt2)
                cnt_u2 = int(((starts_u >= ppred)
                              & (starts_u < pred_u)).sum())
                ok2, branch2, ov2 = _eval27(
                    cl, cnt2, seg2, proute, p, LS, dur, ts, j_scale,
                    cnt_fb=cnt_fb2, li_level=cl['li_level26'],
                    cnt_u=cnt_u2, last_pred=ppred,
                    promoted=cl['promoted26'],
                    sb_block=cl['sb_block26'])
                if ok2:
                    ok, branch, ov = True, branch2 + '+defer', ov2
                    cnt, seg = cnt2, seg2
        if ok:
            epred = ov if ov is not None else pred
            mg = cl['maxgap']
            veto = veto_value(cl, p)
            preds.append((epred, None,
                          f"{branch}: cnt{cnt} seg{seg:.0f} "
                          f"swapCmax{cl['swapC_max']} "
                          f"turn{mg['turnover']} gap{mg['gap_len']:.0f} "
                          f"(orig {mg.get('gap_len_orig', -1):.0f}) "
                          f"rest{cl['rest']} veto{veto} "
                          f"li[swapC{mg.get('li_swap_cluster')} "
                          f"n{mg.get('li_n_matched')} "
                          f"turn{mg.get('li_turnover')} "
                          f"sig{mg.get('li_swap_sig')} "
                          f"max{cl['li_swapC_max']}] "
                          f"[{cl['rep']['kind']}@{pred:.0f}]"))
            history.append((epred, mg['gap'][1], branch.split('+')[0]))
            last_pred = epred
            last_acc = epred
            last_route = branch.split('+')[0]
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
        print(f"=== v27 {name} (H {health:.3f} li_level {level}): "
              f"予測 {len(preds)} TP {tp} FP {len(fps)} "
              f"precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} "
                      f"(誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'identity_health': health, 'li_level': level,
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}


# v25 凍結構成 P25F (2026-11-25、グリッド r1-r3 で決定)。
# 土台は P24F。変更は3点: (1) ゲート段階化 — mid 帯
# (0.035 <= H < 0.055) では li 経路を liswapA のみに限定し、
# qual を二段構え (厳格 qual は turn 下限 0.35、play 裏付けの
# 無い ns qual は 0.6) で評価する。(2) mid 帯でのみ受理 pred を
# 証拠メンバーの pred に寄せる。(3) 窓端 tail 経路。
# 開発8動画で P 0.87 / R 0.89 (TP34/FP5、GT38)。対照 P24F は
# 同一8動画で TP31/FP6。
P25F = dict(P27,
            li_gate_mode='tiered', li_health_lo=0.035,
            li_health_hi=0.055,
            li_mid_turn_swap_min=0.35, li_mid_turn_swap_min_ns=0.6,
            li_mid_routes='A', li_pred_mode='member',
            li_pred_full=False,
            tail_on=True, tail_gap_min=90.0, tail_turn_min=0.85,
            tail_pre_min=2, tail_fbpost_max=20, tail_n_after_max=None,
            tail_margin=15.0)

# v26 凍結構成 P26F (2026-11-25、grid_v26 r1/r2 で決定)。
# 土台は P25F。追加は2点: (1) 局所健全度ゲート — 全体ゲートが
# li を切る動画でのみ、h_loc>=loc_mid のクラスタを mid (cap=1)
# まで昇格。昇格 li は sb (同一ブレーク優先) + cnt_u>=26 の
# ガード付き、受理 pred はクラスタ pred。nb ガードは全閾値で
# 真陽性を塞いだため不採用 (grid r1/r2 で実測)。
# (2) xmatch 経路 (完全 turnover の試合交代)。
# 開発9動画 (GT44) で P 0.89 / R 0.91 (TP40/FP5)。対照 P25F は
# 同一9動画で TP36/FP5。court4d2 は 2/0 → 6/0、他動画は不変。
P27BASE = dict(P25F,
            loc_gate=True, loc_mid=0.4, loc_full=0.9, loc_cap=1,
            sb_on=True, sb_tol=20.0,
            nb_on=False, nb_min=120.0, nb_gap=50.0,
            promo_cnt_min=26,
            x_on=True, x_turn=0.9, x_nm_max=1, x_npre_min=3,
            x_npost_min=1, x_gap_min=120.0)


# v27 凍結構成 P27F (2026-11-25、grid_v27 / grid_v27_r2 で決定)。
# 土台は P27BASE (= P26F)。追加は joint 系経路の li-negative
# veto のみ (j_id_veto='lineg', j_veto_swap_max=0.0): li sig が
# 測れているのに sig==1.0 のメンバーが皆無で li_swapC_max==0.0
# の j_only クラスタでは joint/jointA/jointB を発火させない。
# 開発10動画 (GT50、全て開発データ) で P 0.83 / R 0.86
# (TP43/FP9)。対照 (veto off) は同一10動画で TP41/FP12。
# 棄却した変種: j_veto_swap_max 0.25/0.5 (irish の joint 的中を
# 食う)、sb_mode='strict' (court1 が退化)、a_id_veto (native
# swapA への拡張、court3d2 が悪化)、sb_jblock=False (court1 が
# 退化)、cnt_u_mode='member_max' (全動画で無変化)。
P27F = dict(P27BASE,
            j_id_veto='lineg', j_veto_swap_max=0.0,
            a_id_veto='off', sb_mode='v26', sb_jblock=True,
            cnt_u_mode='pred')


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    ngt = sum(len(r['gt']) for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / ngt


def run(tag, p=None, videos=VIDEOS, verbose=True, save=True,
        cands_dir=None):
    p = dict(P27, **(p or {}))
    res = [select(n, p, verbose=verbose, cands_dir=cands_dir)
           for n in videos]
    if save:
        for r in res:
            (OUT / f"{r['video']}_v27_{tag}.json").write_text(
                json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(res)
    print(f"[{tag}] combined({len(videos)}動画): P {prec:.2f} / "
          f"R {rec:.2f} (TP{tp}/FP{fp}, "
          f"GT{sum(len(r['gt']) for r in res)})")
    return res, (tp, fp, prec, rec)


if __name__ == '__main__':
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split('=')
        kw[k] = v
    tag = kw.pop('tag', 'base')
    over = {}
    for k, v in kw.items():
        if v in ('True', 'False'):
            over[k] = v == 'True'
        elif v == 'None':
            over[k] = None
        else:
            try:
                over[k] = float(v)
            except ValueError:
                over[k] = v
    run(tag, p=over)
