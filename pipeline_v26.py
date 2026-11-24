#!/usr/bin/env python3
"""v26 選択器: v25 (P25F) を土台に2つの機構を追加する。

A. **局所健全度ゲート** (loc_gate): v25 の敗因は、動画全体の同一性
健全度 H がカメラ条件で決まってしまい、H が高い (li OFF) 動画でも
境界近傍では li 証拠が立っている事例 (court4d2 GT881/1658/4343)
を丸ごと失ったこと。v26 では全体ゲートが li を切っている動画
(global level 0) に限り、候補近傍の局所健全度 h_loc (メンバーの
li_sig_margin の最大、li_n_matched>=2 かつ li_swap_sig が測れて
いるメンバーに限る) でクラスタごとに li を昇格させる。全体ゲート
が mid/full の動画は v25 の較正をそのまま守る (昇格しない)。
昇格したクラスタの li 受理には3つのガードを課す:
 - 同一ブレーク優先 (sb): 自クラスタと同じ gap_end (±sb_tol) を
   指す後方の li qual クラスタが存在すれば、自クラスタの li 受理
   を抑止する (court4d2 の 1581/1658 は同一ブレークの別クラスタで、
   証拠ではなく pred 配置の問題だった)。
 - next_break (nb): qual メンバーの gap_end から、v16 F ラリーの
   次の >=50s ギャップ手前のラリー終了までの時間。受理直後にまた
   長い休憩が来る候補 (ゲーム内ブレーク+アンカー漏れ) を落とす。
 - cnt_u 下限 (promo_cnt): 昇格 li は union 本数が十分な場合のみ。
昇格時の受理 pred はメンバー pred ではなくクラスタ pred を使う
(qual メンバーの pred が許容外にずれる事例があったため)。

B. **xmatch 経路** (試合交代): 完全な顔ぶれ交代では li_n_matched=0
になり、照合ベースの全経路が立たない (court4d2 GT2300: li_turnover
1.0 だが nm 0)。「li_turnover がほぼ 1 かつ照合ゼロ、セグメントが
変わり、gap が長い」候補を試合交代として受理する。診断では全9動画
で該当クラスタは GT2300 の1件のみだった。

以下は v25 のドキュメント (土台の説明):

1. **同一性ゲートの段階化** (li_gate_mode='tiered'):
   動画レベルの同一性健全度 H で li 経路の有効化を3段階にする。
    - H < li_health_lo (0.035): full — P24F と同一条件。
    - li_health_lo <= H < li_health_hi: mid — li 経路は使うが
      条件を厳しくする (liswapA の turn 下限を引き上げ、
      limatch の turn 閾値に倍率を掛ける)。qual の play 厳格化は
      li_mid_qual_play_strict で切替 (mid では非厳格版 li_qual_ns
      を使う選択肢: court3 GT1468 の証拠メンバーは play=None で
      厳格版では qual が立たない)。
    - H >= li_health_hi: off — P24F のゲート OFF と同一。
   v24 の敗因: court4 は H=0.053 で二値ゲートの外側に落ちたが、
   GT593 の li 証拠 (swapC 0.6 / sig 1.0 / turn 0.44) は強かった。

2. **li 経路の pred を証拠メンバーに寄せる** (li_pred_mode='member'):
   liswapA は li_qual メンバー、limatch は turnover を担った
   メンバー (li_turn_src='member' なら li_mturn_member、それ以外は
   mg) の pred を受理 pred とする。根拠: クラスタ rep の pred は
   証拠の発生位置とずれることがある (court4 GT593: クラスタ pred
   560 に対し qual メンバーは 593 で Δ-33 → そのままでは許容外。
   court2sf の既存 TP はメンバー pred の方が誤差が小さいことを
   実測: 1426→1416 (+30→+20)、2114→2090 (+18→-7)、5925→5918)。

3. **窓端 tail 経路** ('tailmatch'):
   窓の終わり際では post アンカーが構造的に空になり、全経路が
   証拠を失う (court4 GT3381)。メンバー単位で「gap が窓端まで
   届く + post 空 + その後の F ラリーがほぼ無い + fb の生検出も
   後方に無い」候補を、pre 側証拠 (turnover・本数・seg) のみで
   受理し、pred は最初に条件を満たしたメンバーに置く。
   対照集団の実測 (diag_v25b): 窓端メンバーは全動画で turn 1.0 /
   nm 0 に退化しており、turnover では分離できない。分離軸は
   gap_len (pool2 の FP 候補は最大 53.5、court4 GT は 137.3)、
   fb_n_post (irish の FP 候補は 135-170、court4 GT は 0)、
   pre 本数 (irish 5554 は pre 1、court4 GT は 3-4)、
   seg (hillerod 4009 は seg < min_seg で遮断) の組合せ。

候補・特徴は runs/v24_sg60 のまま不変 (court4 を含む8動画)。
スイッチを全て切る (li_gate_mode='binary', li_pred_mode='cluster',
tail_on=False) と P24F を完全再現する (対照実験)。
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

OUT = ROOT / 'runs' / 'v26'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = P24M.VIDEOS + ('court4', 'court4d2')
CANDS_DIR = P24M.CANDS_DIR

P26 = dict(P24M.P24F,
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


def _eval25_core(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
                 cnt_fb=None, li_level=0, cnt_u=None, last_pred=0.0):
    """v25 の評価そのもの。戻り値 (ok, branch, pred_override)。"""
    ok, branch = P23M._eval23(cl, cnt, seg, last_route, p, LS, dur, ts,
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


def _eval26(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
            cnt_fb=None, li_level=0, cnt_u=None, last_pred=0.0,
            promoted=False, sb_block=False):
    ok, branch, ov = _eval25_core(cl, cnt, seg, last_route, p, LS, dur,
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
                        and abs(o['maxgap']['gap'][1] - ge) <= p['sb_tol'] \
                        and (o['li_qual'] is not None
                             or o.get('li_qual_ns') is not None):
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
        cnt_u = int(((starts_u >= last_pred) & (starts_u < pred)).sum())
        ok, branch, ov = _eval26(cl, cnt, seg, last_route, p, LS, dur, ts,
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
                              & (starts_u < pred)).sum())
                ok2, branch2, ov2 = _eval26(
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
        print(f"=== v26 {name} (H {health:.3f} li_level {level}): "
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
P25F = dict(P26,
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
P26F = dict(P25F,
            loc_gate=True, loc_mid=0.4, loc_full=0.9, loc_cap=1,
            sb_on=True, sb_tol=20.0,
            nb_on=False, nb_min=120.0, nb_gap=50.0,
            promo_cnt_min=26,
            x_on=True, x_turn=0.9, x_nm_max=1, x_npre_min=3,
            x_npost_min=1, x_gap_min=120.0)


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    ngt = sum(len(r['gt']) for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / ngt


def run(tag, p=None, videos=VIDEOS, verbose=True, save=True,
        cands_dir=None):
    p = dict(P26, **(p or {}))
    res = [select(n, p, verbose=verbose, cands_dir=cands_dir)
           for n in videos]
    if save:
        for r in res:
            (OUT / f"{r['video']}_v26_{tag}.json").write_text(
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
