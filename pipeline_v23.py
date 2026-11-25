#!/usr/bin/env python3
"""v23 選択器: v22 (P22F) を土台に、証拠側の頑健化を加える。

候補は runs/v23/<name>_cands.json (v23_features.py が生成):
 - gap / gap_len は頑健版 (v16+v18 union の実質ラリー基準) に置換
   済みで、swap 特徴も新しい gap_end で再計算済み。元の値は
   c['orig'] と c['gap_len_orig'] に保持。
 - fb_* は恒常 ID を経由しない直接 HSV 証拠。

スイッチ:
 - gap_mode='orig': c['orig'] を復元して v22 を完全再現 (対照)。
 - gap_mode='robust': 頑健 gap を全条件に使う。
 - gap_mode='hybrid': maxgap・rest・統合は頑健 gap、経路の gap
   範囲条件 (gap_match 下限 / swapB 範囲 / tierB 範囲) は頑健・
   元のどちらかが満たせば可。endwin の gap 下限は常に元の gap
   (窓端救済の意味論は「窓端までの長い沈黙」) で判定する。
 - fb_swap: native クラスタに fb 由来の qual (fb_swap_sig==1 かつ
   fb_swap_frac>=fb_swap_thr かつ fb_n_match>=fb_nm_min の
   メンバー) があれば swapA と同じ条件で受理する経路。
 - fb_match: mg の同一性証拠が欠落 (n_matched<fb_nm_route 以下、
   または pre/post アンカー空) の native クラスタで、fb の存在
   証拠 (fb_n_pre/fb_n_post >= fb_n_min) と顔ぶれ変化
   (fb_turn >= fb_turn_thr) があれば match と同じ条件 (turn は
   mg の turnover と fb_turn の大きい方) で受理する経路。
   cnt は cnt_fb_mode ('16' / 'rescue' / '18') で選ぶ。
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

OUT = ROOT / 'runs' / 'v23'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3')
CANDS_DIR = ROOT / 'runs' / 'v23'

P23 = dict(P22M.P22F,
           gap_mode='orig',
           fb_swap=False, fb_swap_thr=0.5, fb_nm_min=8,
           fb_match=False, fb_turn_thr=0.55, fb_n_min=20,
           fb_nm_route=1, cnt_fb_mode='rescue',
           fb_waive=False, waive_swapfrac=0.0,
           j_regroup=False, patho_thr=300.0)


def _restore_orig(cands):
    for c in cands:
        o = c.get('orig')
        if not o:
            continue
        for k, v in o.items():
            c[k] = v
    return cands


def _fb_qual(cl):
    """クラスタ内 fb qual メンバー (最良 swap_frac) を返す。"""
    best = None
    for c in cl['members']:
        if c.get('fb_swap_sig') == 1.0 \
                and c.get('fb_swap_frac') is not None \
                and c['fb_swap_frac'] >= 0.0 \
                and c.get('fb_n_match', 0) >= 1:
            if best is None or c['fb_swap_frac'] > best['fb_swap_frac']:
                best = c
    return best


def _eval23(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
            cnt_fb=None):
    mg = cl['maxgap']
    veto = veto_value(cl, p)
    veto_ok = veto is None or veto <= p['swap_veto']
    hybrid = p['gap_mode'] == 'hybrid'
    gl_r = mg['gap_len']
    gl_o = mg.get('gap_len_orig', gl_r)

    def gap_ge(thr):
        return gl_r >= thr or (hybrid and gl_o >= thr)

    def gap_in(lo, hi):
        return (lo <= gl_r <= hi) or (hybrid and lo <= gl_o <= hi)

    # fb 存在証拠によるアンカー空の救済 (Rescue A): 恒常トラックが
    # アンカーで投票できなくても、生検出が前後に十分あれば「選手は
    # いた」とみなす。turn 等のスコアは元の特徴のまま使う。
    fb_presence = bool(p['fb_waive']
                       and mg.get('fb_n_pre', 0) >= p['fb_n_min']
                       and mg.get('fb_n_post', 0) >= p['fb_n_min']
                       and mg.get('fb_swap_frac') is not None
                       and mg['fb_swap_frac'] >= p['waive_swapfrac'])
    post_ok = len(mg['post']) > 0 or fb_presence or (
        p['endwin'] and mg['gap'][1] >= dur - p['endwin_margin']
        and gl_o >= p['endwin_gap_min'])
    pre_ok = len(mg['pre']) > 0 or fb_presence
    if cl['j_only']:
        return P22M._eval_routes(cl, cnt, seg, last_route, p, LS, dur,
                                 ts, j_scale)
    # --- native: v22 の経路を gap 条件だけ差し替えて再実装 ---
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
            and gap_ge(p['gap_long']) \
            and (p['swapB_gap_hi'] is None
                 or gl_r <= p['swapB_gap_hi'] or (hybrid and gl_o <= p['swapB_gap_hi'])) \
            and cnt >= p['cnt_long'] and seg >= p['min_seg'] \
            and mg['turnover'] is not None \
            and mg['turnover'] >= p['turn_long_min'] * ts:
        return True, 'swapB'
    elif mg['turnover'] is not None:
        thr = p['turn_match_after'] if last_route == 'match' \
            else p['turn_match']
        if mg['turnover'] >= thr * ts \
                and cnt >= p['cnt_match'] \
                and gap_ge(p['gap_match']) \
                and veto_ok \
                and pre_ok and post_ok \
                and cl['rest'] <= p['rest_match'] \
                and seg >= p['min_seg'] \
                and kind_guard_match(cl, p):
            return True, 'match'
    # --- v23 追加経路 ---
    if p['fb_swap'] and cl['qual'] is None:
        fq = _fb_qual(cl)
        if fq is not None and fq['fb_swap_frac'] >= p['fb_swap_thr'] \
                and fq['fb_n_match'] >= p['fb_nm_min'] \
                and cnt >= p['cnt_swap'] and seg >= p['min_seg'] \
                and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_swap_min'] * ts \
                and kind_guard_swap(cl, LS, p):
            return True, 'fbswapA'
    if p['fb_match']:
        weak_id = mg['n_matched'] <= p['fb_nm_route'] \
            or len(mg['pre']) == 0 or len(mg['post']) == 0
        fbc = cnt if cnt_fb is None else cnt_fb
        if weak_id and mg.get('fb_turn') is not None \
                and mg['fb_turn'] >= p['fb_turn_thr'] \
                and mg.get('fb_n_pre', 0) >= p['fb_n_min'] \
                and mg.get('fb_n_post', 0) >= p['fb_n_min'] \
                and fbc >= p['cnt_match'] \
                and gap_ge(p['gap_match']) \
                and veto_ok \
                and cl['rest'] <= p['rest_match'] \
                and seg >= p['min_seg'] \
                and kind_guard_match(cl, p):
            return True, 'fbmatch'
    return False, ''


def _merge_j23(clusters, p):
    """j_merge の変種 (Rescue B): グループ化キーを、mg の元 gap が
    病的に長い (gap_len_orig >= patho_thr) クラスタでは頑健 gap_end
    に切り替える。court3 では全 J が異常 gap_end=4503 を共有して
    800秒超の巨大クラスタに統合されていた。"""
    def key(cl):
        mg = cl['maxgap']
        if mg.get('gap_len_orig', 0) >= p['patho_thr'] \
                and 'gap_end_r' in mg:
            return mg['gap_end_r']
        return mg['gap'][1]
    js = [c for c in clusters if c['j_only']]
    others = [c for c in clusters if not c['j_only']]
    js.sort(key=key)
    groups = []
    for cl in js:
        if groups and abs(key(cl) - key(groups[-1][0])) <= p['group_tol']:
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


def select(name, p, mode='VJ', verbose=True):
    cj = json.loads((CANDS_DIR / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    cands = P20M.filter_cands(cj['candidates'], mode)
    cands = copy.deepcopy(cands)
    for c in cands:
        c['gap_end_r'] = float(c['gap'][1])
    if p['gap_mode'] == 'orig':
        cands = _restore_orig(cands)
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    starts18 = None
    if p['cnt_mode'] in ('max18', 'max18n', 'rescue') \
            or p['cnt_fb_mode'] in ('rescue', '18'):
        l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
        starts18 = np.array([float(r[0]) for r in l18['rallies_f']])
    clusters = P21M.build_clusters21(cands, p)
    if p['j_regroup']:
        clusters = _merge_j23(clusters, p)
    elif p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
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
        ok, branch = _eval23(cl, cnt, seg, last_route, p, LS, dur, ts,
                             j_scale, cnt_fb=cnt_fb)
        if not ok and p['defer'] and history:
            lp, lge, _lr = history[-1]
            if abs(cl['maxgap']['gap'][1] - lge) <= p['group_tol']:
                ppred = history[-2][0] if len(history) >= 2 else 0.0
                proute = history[-2][2] if len(history) >= 2 else None
                cnt2 = cnt_of(cl, ppred)
                seg2 = pred - ppred
                cnt_fb2 = cnt_fb_of(cl, ppred, cnt2)
                ok2, branch2 = _eval23(cl, cnt2, seg2, proute, p, LS,
                                       dur, ts, j_scale, cnt_fb=cnt_fb2)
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
        print(f"=== v23 {name}: 予測 {len(preds)} TP {tp} FP {len(fps)} "
              f"precision {prec:.2f} recall {rec:.2f}")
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


# v23 最終構成 (凍結): 土台は v22 のまま (gap_mode='orig' で完全
# 再現)、追加は fb アンカー救済のみ。頑健 gap の全面適用と swap
# 特徴の再計算は較正破壊のため棄却 (grid_v23.json)、j_regroup と
# fb_swap/fb_match 経路は効果なし (grid_v23_r2.json)。
P23F = dict(P23, gap_mode='orig', fb_waive=True, waive_swapfrac=0.30,
            fb_n_min=20)


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    ngt = sum(len(r['gt']) for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / ngt


def run(tag, p=None, videos=VIDEOS, verbose=True, save=True):
    p = dict(P23, **(p or {}))
    res = [select(n, p, verbose=verbose) for n in videos]
    if save:
        for r in res:
            (OUT / f"{r['video']}_v23_{tag}.json").write_text(
                json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(res)
    print(f"[{tag}] combined({len(videos)}動画): P {prec:.2f} / R {rec:.2f} "
          f"(TP{tp}/FP{fp}, GT{sum(len(r['gt']) for r in res)})")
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
