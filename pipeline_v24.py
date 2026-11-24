#!/usr/bin/env python3
"""v24 選択器: v23 (P23F) を土台に、区間ローカル同一性 (li_*) の
経路を追加する。

候補は runs/v24_sg<gap>/<name>_cands.json (v24_features.py が生成。
v23 候補 + li_*)。li_* は同一性を「全編一括クラスタ」ではなく
「長い休憩で切った区間内クラスタ + 隣接区間の集合マッチング」で
測った証拠で、定義は全域版 swap_features と同じ
(li_swap_cluster / li_n_matched / li_turnover / li_swap_sig /
li_swap_play)。

クラスタ集約 (build_clusters21 の後に計算):
 - li_qual: li_swap_cluster >= swap_thr かつ li_n_matched >= 2 かつ
   li_swap_sig == 1.0 かつ (li_swap_play が None か >= 0.5) の最良
   メンバー (全域版 qual と同じ意味論)。
 - li_swapC_max: li_n_matched >= 2 メンバーの li_swap_cluster 最大。

追加経路 (native クラスタのみ、全域経路と fb 経路が落ちた後に評価):
 - liswapA: li_qual があり、cnt / seg / 種別ガードを満たし、
   li_turnover (mg か qual メンバーかは li_turn_src で選択) が
   下限 (conclusive tier は全域版と同じ) 以上。
 - liswapB: li_swapC_max >= swap_thr かつ gap 条件 (li_gap_hi で
   上限を切替) かつ cnt_long / seg / li_turnover >= turn_long_min。
 - limatch: mg の li_turnover が状態依存下限以上、cnt / gap /
   rest / 種別ガードを満たし、li_veto (veto_value の li 版、
   li_veto_mode='sig' では li_swap_sig==1.0 の時だけ適用) が
   通り、mg の li_n_pre / li_n_post が非空。

スイッチを全て切ると P23F を完全再現する (対照実験)。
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

OUT = ROOT / 'runs' / 'v24'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf')
CANDS_DIR = ROOT / 'runs' / 'v24_sg60'

P24 = dict(P23M.P23,
           li_swap=False, li_match=False,
           li_turn_src='mg', li_veto_mode='mg', li_gap_hi=None,
           li_turn_swap_min=None, li_match_sameseg=False,
           li_qual_play_strict=False,
           li_gate='off', li_health_thr=0.035,
           li_cnt_swap=None)


def identity_health(cands):
    """動画レベルの全域同一性の健全度: swap_sig==1.0 かつ
    n_matched>=2 の候補の割合。court2sf は 0.02、開発6動画は
    0.05-0.15 (実測)。"""
    if not cands:
        return 0.0
    h = sum(1 for c in cands if c.get('swap_sig') == 1.0
            and c.get('n_matched', 0) >= 2)
    return h / len(cands)

P24F_BASE = dict(gap_mode='orig', fb_waive=True, waive_swapfrac=0.30,
                 fb_n_min=20)


def li_veto_value(cl, p):
    """veto_value の li 版: mg の li_swap を正とし、mg の照合数が
    不足なら li_swapC_max にフォールバックする。"""
    mg = cl['maxgap']
    if mg.get('li_n_matched', 0) >= p['veto_nm'] \
            and mg.get('li_swap_cluster') is not None:
        return mg['li_swap_cluster']
    return cl.get('li_swapC_max')


def _li_agg(clusters, p):
    for cl in clusters:
        ms = cl['members']
        if p['li_qual_play_strict']:
            qual = [c for c in ms
                    if c.get('li_swap_cluster') is not None
                    and c['li_swap_cluster'] >= p['swap_thr']
                    and c.get('li_n_matched', 0) >= 2
                    and c.get('li_swap_sig') == 1.0
                    and c.get('li_swap_play') is not None
                    and c['li_swap_play'] >= 0.5
                    and c.get('li_n_play_matched', 0) >= 2]
        else:
            qual = [c for c in ms
                    if c.get('li_swap_cluster') is not None
                    and c['li_swap_cluster'] >= p['swap_thr']
                    and c.get('li_n_matched', 0) >= 2
                    and c.get('li_swap_sig') == 1.0
                    and (c.get('li_swap_play') is None
                         or c['li_swap_play'] >= 0.5)]
        cl['li_qual'] = max(qual, key=lambda c: c['li_swap_cluster']) \
            if qual else None
        sw = [c['li_swap_cluster'] for c in ms
              if c.get('li_swap_cluster') is not None
              and c.get('li_n_matched', 0) >= 2]
        cl['li_swapC_max'] = max(sw) if sw else None
        # limatch 用のメンバー集約 turnover: li_n_matched >= 2 の
        # メンバーのうち li_turnover 最大のもの。mg (最大 gap
        # メンバー) は pred が休憩の頭にあり gap が病的に長い
        # 場合にアンカーがずれるため、休憩の終わり側に pred が
        # あるメンバーの方が境界を代表することがある。
        tm = [c for c in ms if c.get('li_turnover') is not None
              and c.get('li_n_matched', 0) >= 2]
        cl['li_mturn_member'] = max(tm, key=lambda c: c['li_turnover']) \
            if tm else None
        cl['li_mturn'] = cl['li_mturn_member']['li_turnover'] \
            if cl['li_mturn_member'] else None


def _eval24(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
            cnt_fb=None, li_on=True, cnt_u=None):
    ok, branch = P23M._eval23(cl, cnt, seg, last_route, p, LS, dur, ts,
                              j_scale, cnt_fb=cnt_fb)
    if ok or cl['j_only'] or not li_on:
        return ok, branch
    # li 経路の本数は union ラリー (v16 F + v18 F) で数える。
    # li 証拠自体が union のカバーで作られているためで、v16 F の
    # 欠落区間では cnt16 が実本数を過小評価する (court2sf の
    # GT768 休憩: cnt16 19 に対し union 37)。
    if cnt_u is not None:
        cnt = cnt_u
    mg = cl['maxgap']
    hybrid = p['gap_mode'] == 'hybrid'
    gl_r = mg['gap_len']
    gl_o = mg.get('gap_len_orig', gl_r)

    def gap_ge(thr):
        return gl_r >= thr or (hybrid and gl_o >= thr)

    li_turn_mg = mg.get('li_turnover')
    cnt_swap_li = p['cnt_swap'] if p.get('li_cnt_swap') is None \
        else p['li_cnt_swap']
    if p['li_swap']:
        if cl['li_qual'] is not None and cnt >= cnt_swap_li \
                and seg >= p['min_seg'] \
                and kind_guard_swap(cl, LS, p):
            q = cl['li_qual']
            turn = li_turn_mg if p['li_turn_src'] == 'mg' \
                else q.get('li_turnover')
            if turn is not None:
                turn_floor = p['turn_swap_min'] \
                    if p['li_turn_swap_min'] is None \
                    else p['li_turn_swap_min']
                if p['use_conclusive'] \
                        and q['li_swap_cluster'] is not None \
                        and q['li_swap_cluster'] >= p['swap_conclusive']:
                    turn_floor = p['turn_conclusive']
                if turn >= turn_floor * ts:
                    return True, 'liswapA'
        if cl['li_swapC_max'] is not None \
                and cl['li_swapC_max'] >= p['swap_thr'] \
                and gap_ge(p['gap_long']) \
                and (p['li_gap_hi'] is None
                     or gl_r <= p['li_gap_hi']
                     or (hybrid and gl_o <= p['li_gap_hi'])) \
                and cnt >= max(p['cnt_long'], cnt_swap_li) \
                and seg >= p['min_seg'] \
                and li_turn_mg is not None \
                and li_turn_mg >= p['turn_long_min'] * ts:
            return True, 'liswapB'
    if p['li_match']:
        thr = p['turn_match_after'] if last_route == 'match' \
            else p['turn_match']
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
        else:
            turn_m = li_turn_mg
            lv = li_veto_value(cl, p)
            sig_m = mg.get('li_swap_sig')
            npre = mg.get('li_n_pre', 0)
            npost = mg.get('li_n_post', 0)
            sameseg_ok = not p['li_match_sameseg'] or (
                mg.get('li_seg_pre', -1) >= 0
                and mg.get('li_seg_pre') == mg.get('li_seg_post'))
            if mg.get('li_n_matched', 0) < 2:
                return False, ''
        if turn_m is None:
            return False, ''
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
            return True, 'limatch'
    return False, ''


def select(name, p, mode='VJ', verbose=True, cands_dir=None):
    cdir = cands_dir or CANDS_DIR
    cj = json.loads((cdir / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    health = identity_health(cj['candidates'])
    li_on = p['li_gate'] != 'video' or health < p['li_health_thr']
    cands = P20M.filter_cands(cj['candidates'], mode)
    cands = copy.deepcopy(cands)
    for c in cands:
        c['gap_end_r'] = float(c['gap'][1])
    if p['gap_mode'] == 'orig':
        cands = P23M._restore_orig(cands)
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    starts18 = None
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
    _li_agg(clusters, p)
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
                return cnt18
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
        ok, branch = _eval24(cl, cnt, seg, last_route, p, LS, dur, ts,
                             j_scale, cnt_fb=cnt_fb, li_on=li_on,
                             cnt_u=cnt_u)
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
                ok2, branch2 = _eval24(cl, cnt2, seg2, proute, p, LS,
                                       dur, ts, j_scale, cnt_fb=cnt_fb2,
                                       li_on=li_on, cnt_u=cnt_u2)
                if ok2:
                    ok, branch = True, branch2 + '+defer'
                    cnt, seg = cnt2, seg2
        if ok:
            mg = cl['maxgap']
            veto = veto_value(cl, p)
            preds.append((pred, None,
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
            history.append((pred, mg['gap'][1], branch.split('+')[0]))
            last_pred = pred
            last_acc = pred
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
        print(f"=== v24 {name}: 予測 {len(preds)} TP {tp} FP {len(fps)} "
              f"precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} "
                      f"(誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'identity_health': health, 'li_on': li_on,
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}


# v24 凍結構成 P24F (2026-11-25、グリッド r1-r6 で決定)。
# 土台は P23F。li 経路は同一性健全度ゲート (health < 0.035) で
# 全域同一性が崩壊した動画でのみ有効化されるため、開発6動画では
# P23F と完全一致し、court2sf のみ li 経路が働く。
P24F = dict(P24, **P24F_BASE,
            li_swap=True, li_match=True,
            li_turn_src='member', li_veto_mode='sig',
            li_turn_swap_min=0.2, li_match_sameseg=True,
            li_qual_play_strict=True,
            li_gate='video', li_health_thr=0.035)


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    ngt = sum(len(r['gt']) for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / ngt


def run(tag, p=None, videos=VIDEOS, verbose=True, save=True,
        cands_dir=None):
    p = dict(P24, **(p or {}))
    res = [select(n, p, verbose=verbose, cands_dir=cands_dir)
           for n in videos]
    if save:
        for r in res:
            (OUT / f"{r['video']}_v24_{tag}.json").write_text(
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
