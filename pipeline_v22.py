#!/usr/bin/env python3
"""v22 選択器: v21 の土台に (a) turnover の動画内自己較正 (正規化) と
(b) v21 held-out 敗因への個別機構を追加し、どちらが何を直すかを
グリッドで切り分けるための実験用フォーク。候補・特徴は runs/v20 の
まま不変 (court1 を含む5動画)。

第1ラウンドの実測 (runs/v22/grid_v22.json):
 - 正規化 (div, q=60..90) は全構成で悪化。court1 でも FP が増える
   だけで TP は増えなかった。turnover の単調変換では直らない。
 - j_swap 単独は court1 で J@664 (Δ-58) を拾い J@704.7 (Δ-17) を
   不応期で殺し、irish では J@725 の誤受理が GT815 を cascade で
   殺した。endwin 単独は GT5754 を救うが pool2/irish の窓端に
   FP を出す (gap 54 / 154)。swapB gap 上限単独は FP1365 を消すが
   代わりに Q@1574 が同じ休憩で FP 化する。

第2ラウンドの追加機構 (いずれも「同一休憩 = 同一 gap_end」への対策):
 - j_merge: gap_end を共有する J クラスタ同士を統合する (pred は
   最遅メンバー、特徴は最大 gap メンバー、qual/swapC_max/lull_max
   は集約)。court1 の J@664 と J@704.7 は同一休憩 (gap_end 839.7)
   の断片で、統合すれば pred が正しい側 (704.7) に寄る。
 - defer: 直前の受理と gap_end を共有するクラスタが cascade 状態
   (cnt / seg) だけで落ちた場合、その受理が無かったものとして
   (1つ前の受理から cnt/seg を数え直して) 再評価する。同一休憩内の
   早い誤受理が真の境界を殺す cascade 汚染への対策。
 - endwin_gap_min: endwin (窓端で post アンカー空を許す) に
   gap_len の下限を追加。窓端 FP は gap 54/154、救済対象の
   court1 GT5754 は gap 310。

使い方: python pipeline_v22.py [tag=...] や v22_grid.py から import。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v8 import evaluate
import pipeline_v16 as P16M
from pipeline_v16 import kind_guard_swap, kind_guard_match
import pipeline_v20 as P20M
import pipeline_v21 as P21M
from pipeline_v21 import P21, build_clusters21, veto_value

OUT = ROOT / 'runs' / 'v22'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish', 'court1')

P22 = dict(P21,
           norm_mode='none', norm_q=75.0, norm_floor=0.35, norm_cap=1.0,
           turn_thr_scale=1.0,
           j_swap=False, j_swap_lull=3.0,
           endwin=False, endwin_margin=15.0, endwin_gap_min=0.0,
           swapB_gap_hi=None,
           j_merge=False, defer=False, group_tol=15.0,
           j_norm='none', j_norm_q=75.0, j_norm_floor=0.35,
           j_norm_scope='all', j_veto_waive_nm=0, j_norm_qual_only=True)


def _norm_scale(clusters, p):
    turns = np.array([cl['maxgap']['turnover'] for cl in clusters
                      if cl['maxgap']['turnover'] is not None])
    if p['norm_mode'] == 'div':
        if not len(turns):
            return 1.0
        s = float(np.percentile(turns, p['norm_q']))
        return float(min(max(s, p['norm_floor']), p['norm_cap']))
    return 1.0


def _apply_norm(clusters, p):
    """turnover を動画内分布で変換する。'div' は percentile 除算、
    'rank' は経験 CDF (順位率) への置換。GT は参照しない。"""
    if p['norm_mode'] == 'none':
        return 1.0
    if p['norm_mode'] == 'div':
        s = _norm_scale(clusters, p)
        for cl in clusters:
            mg = cl['maxgap']
            if mg['turnover'] is not None:
                mg['turnover_raw'] = mg['turnover']
                mg['turnover'] = min(1.0, mg['turnover'] / s)
        return s
    if p['norm_mode'] == 'rank':
        turns = sorted(cl['maxgap']['turnover'] for cl in clusters
                       if cl['maxgap']['turnover'] is not None)
        if not turns:
            return 1.0
        import bisect
        for cl in clusters:
            mg = cl['maxgap']
            if mg['turnover'] is not None:
                mg['turnover_raw'] = mg['turnover']
                mg['turnover'] = bisect.bisect_right(turns,
                                                     mg['turnover']) / len(turns)
        return float(len(turns))
    return 1.0


def _merge_j(clusters, p):
    """gap_end を共有 (差 <= group_tol) する J クラスタ同士を統合。"""
    js = [c for c in clusters if c['j_only']]
    others = [c for c in clusters if not c['j_only']]
    js.sort(key=lambda c: c['maxgap']['gap'][1])
    groups = []
    for cl in js:
        ge = cl['maxgap']['gap'][1]
        if groups and abs(ge - groups[-1][0]['maxgap']['gap'][1]) \
                <= p['group_tol']:
            groups[-1].append(cl)
        else:
            groups.append([cl])
    merged = []
    for g in groups:
        if len(g) == 1:
            merged.append(g[0])
            continue
        mg_cl = max(g, key=lambda c: c['maxgap']['gap_len'])
        m = {'members': [c for cl in g for c in cl['members']],
             'rep': max(g, key=lambda c: c['pred'])['rep'],
             'pred': max(cl['pred'] for cl in g),
             'maxgap': mg_cl['maxgap'],
             'qual': None, 'swapC_max': None, 'j_only': True,
             'lull_max': max(cl['lull_max'] for cl in g),
             'label': next((cl['label'] for cl in g if cl['label']), '')}
        quals = [cl['qual'] for cl in g if cl['qual'] is not None]
        if quals:
            m['qual'] = max(quals, key=lambda q: q['swap_cluster'])
        sws = [cl['swapC_max'] for cl in g if cl['swapC_max'] is not None]
        if sws:
            m['swapC_max'] = max(sws)
        merged.append(m)
    out = others + merged
    out.sort(key=lambda c: c['pred'])
    return out


def _eval_routes(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0):
    """cascade 状態 (cnt/seg/last_route) を与えて経路判定だけを行う。
    戻り値 (ok, branch)。j_scale は J 経路専用の turn 正規化係数。"""
    mg = cl['maxgap']
    veto = veto_value(cl, p)
    veto_ok = veto is None or veto <= p['swap_veto']
    post_ok = len(mg['post']) > 0 or (
        p['endwin'] and mg['gap'][1] >= dur - p['endwin_margin']
        and mg['gap_len'] >= p['endwin_gap_min'])
    if cl['j_only']:
        # qual の裏付け (swap が実測で一貫) があり mg の照合数が
        # 十分な J では、veto は「インターバルらしさ」ではなく
        # game end の積極証拠と解釈し、veto を免除する。
        waived = bool(p['j_veto_waive_nm'] and cl['qual'] is not None
                      and mg['n_matched'] >= p['j_veto_waive_nm'])
        if waived:
            veto_ok = True
        # J 経路専用の turn 正規化 (j_norm) は、この qual 裏付けの
        # ある J にだけ適用する (j_norm_qual_only)。swap 証拠のない
        # J にまで増幅すると、最終ゲームのインターバル等が
        # turn 下限を越えて FP 化する (pool2 1329 / court1 2046)。
        eff_scale = j_scale if (waived or not p['j_norm_qual_only']) \
            else 1.0
        turn_j = None if mg['turnover'] is None else min(
            1.0, mg['turnover'] / eff_scale)
        lull_mg = mg.get('lull_len', 0.0)
        common = mg['turnover'] is not None \
            and cnt >= p['cnt_match'] and veto_ok \
            and len(mg['pre']) > 0 and post_ok \
            and cl['rest'] <= p['rest_match'] \
            and seg >= p['min_seg']
        if common and lull_mg >= p['j_lull_min'] \
                and turn_j >= p['turn_match'] * ts:
            return True, 'joint'
        if common and p['use_tierA'] \
                and cl['lull_max'] >= p['lull_strong'] \
                and turn_j >= p['turn_strong'] * ts:
            return True, 'jointA'
        if common and p['use_tierB'] \
                and p['gap_b_lo'] <= mg['gap_len'] <= p['gap_b_hi'] \
                and lull_mg >= p['lull_b_min'] \
                and turn_j >= p['turn_b'] * ts:
            return True, 'jointB'
        if p['j_swap'] and cl['qual'] is not None \
                and cnt >= p['cnt_swap'] and seg >= p['min_seg'] \
                and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_swap_min'] * ts \
                and cl['rest'] <= p['rest_match'] \
                and lull_mg >= p['j_swap_lull']:
            return True, 'jswap'
        return False, ''
    if cl['qual'] is not None and cnt >= p['cnt_swap'] \
            and seg >= p['min_seg'] and mg['turnover'] is not None \
            and kind_guard_swap(cl, LS, p):
        turn_floor = p['turn_swap_min']
        if p['use_conclusive'] \
                and cl['qual']['swap_cluster'] is not None \
                and cl['qual']['swap_cluster'] >= p['swap_conclusive']:
            turn_floor = p['turn_conclusive']
        if mg['turnover'] >= turn_floor * ts:
            return True, 'swapA'
    elif cl['swapC_max'] is not None \
            and cl['swapC_max'] >= p['swap_thr'] \
            and mg['gap_len'] >= p['gap_long'] \
            and (p['swapB_gap_hi'] is None
                 or mg['gap_len'] <= p['swapB_gap_hi']) \
            and cnt >= p['cnt_long'] and seg >= p['min_seg'] \
            and mg['turnover'] is not None \
            and mg['turnover'] >= p['turn_long_min'] * ts:
        return True, 'swapB'
    elif mg['turnover'] is not None:
        thr = p['turn_match_after'] if last_route == 'match' \
            else p['turn_match']
        if mg['turnover'] >= thr * ts \
                and cnt >= p['cnt_match'] \
                and mg['gap_len'] >= p['gap_match'] \
                and veto_ok \
                and len(mg['pre']) > 0 and post_ok \
                and cl['rest'] <= p['rest_match'] \
                and seg >= p['min_seg'] \
                and kind_guard_match(cl, p):
            return True, 'match'
    return False, ''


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
    if p['j_merge']:
        clusters = _merge_j(clusters, p)
    scale = _apply_norm(clusters, p)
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

    preds = []
    history = []  # (pred, gap_end, route)
    last_pred = 0.0
    last_acc = -1e9
    last_route = None
    for cl in clusters:
        pred = cl['pred']
        if preds and pred - last_acc < p['refractory']:
            continue
        cnt = cnt_of(cl, last_pred)
        seg = pred - last_pred
        ok, branch = _eval_routes(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale)
        if not ok and p['defer'] and history:
            lp, lge, _lr = history[-1]
            if abs(cl['maxgap']['gap'][1] - lge) <= p['group_tol']:
                ppred = history[-2][0] if len(history) >= 2 else 0.0
                proute = history[-2][2] if len(history) >= 2 else None
                cnt2 = cnt_of(cl, ppred)
                seg2 = pred - ppred
                ok2, branch2 = _eval_routes(cl, cnt2, seg2, proute,
                                            p, LS, dur, ts, j_scale)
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
                          f"rest{cl['rest']} veto{veto} "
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
        print(f"=== v22 {name} (norm S={scale:.2f}): 予測 {len(preds)} "
              f"TP {tp} FP {len(fps)} precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} "
                      f"(誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'norm_scale': scale, 'j_scale': j_scale,
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}


# v22 最終構成 (5動画で確定、全動画共通1セット):
#  - 正規化 (div/rank) の全面適用は棄却 (grid r1: 全構成で悪化)。
#    効いたのは J 経路限定・qual 裏付け J 限定の turn 正規化。
#  - j_swap / defer は棄却 (cascade 汚染・重複 FP)。
#  - endwin は gap_len >= 200 の条件付きでのみ有効。
P22F = dict(P22, j_merge=True, endwin=True, endwin_gap_min=200.0,
            swapB_gap_hi=240.0, j_veto_waive_nm=4, j_norm='div',
            j_norm_scope='all', j_norm_q=75.0, j_norm_qual_only=True)


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    ngt = sum(len(r['gt']) for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / ngt


def run(tag, p=None, mode='VJ', verbose=True, save=True):
    p = dict(P22, **(p or {}))
    res = [select(n, p, mode=mode, verbose=verbose) for n in VIDEOS]
    if save:
        for r in res:
            (OUT / f"{r['video']}_v22_{tag}.json").write_text(
                json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(res)
    print(f"[{tag}] combined(5動画): P {prec:.2f} / R {rec:.2f} "
          f"(TP{tp}/FP{fp}, GT{sum(len(r['gt']) for r in res)})")
    return res, (tp, fp, prec, rec)


if __name__ == '__main__':
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split('=')
        kw[k] = v
    tag = kw.pop('tag', 'base')
    mode = kw.pop('mode', 'VJ')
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
    run(tag, p=over, mode=mode)
