#!/usr/bin/env python3
"""v28 診断: 全11動画で P27F の選択ループを再演し、受理/未受理の
全クラスタに「試合文脈」特徴を付けて記録する。

文脈特徴 (クラスタ pred / gap_end 基準):
- pre_f{W} / post_f{W}: v16 F ラリー本数 (W=600/1200, post は 600/900)
- pre_u{W} / post_u{W}: union (v16+v18) ラリー本数
- pre_d{W} / post_d{W}: ラリー継続時間の合計 (秒)
- first: その動画で最初の受理より前か (受理がまだ無い状態か)
出力: runs/v28/diag_clusters.json
"""
import sys, json, copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v27 as P27
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v22 as P22M
import pipeline_v23 as P23M
import pipeline_v24 as P24M
from v23_features import union_rallies

OUT = ROOT / 'runs' / 'v28'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = P27.VIDEOS + ('court5',)
CDIR = {'court5': ROOT / 'runs' / 'v27'}
for v in P27.VIDEOS:
    CDIR[v] = ROOT / 'runs' / 'v27'


def ctx_feats(pred, gap_end, starts, rallies):
    f = {}
    for W in (600, 1200):
        m = (starts >= pred - W) & (starts < pred)
        f[f'pre_f{W}'] = int(m.sum())
        f[f'pre_d{W}'] = float(sum(b - a for a, b in
                                   [rallies[i] for i in np.where(m)[0]])) \
            if m.any() else 0.0
    for W in (600, 900):
        m = (starts >= gap_end) & (starts < gap_end + W)
        f[f'post_f{W}'] = int(m.sum())
        f[f'post_d{W}'] = float(sum(b - a for a, b in
                                    [rallies[i] for i in np.where(m)[0]])) \
            if m.any() else 0.0
    return f


def run_video(name, p):
    cdir = CDIR[name]
    cj = json.loads((cdir / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    health = P24M.identity_health(cj['candidates'])
    level = P27.li_level_of(health, p)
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
    rallies18 = [tuple(map(float, r)) for r in l18['rallies_f']]
    starts18 = np.array([float(r[0]) for r in rallies18])
    urallies = union_rallies(rallies, rallies18)
    ustarts = np.array([a for a, b in urallies])
    clusters = P21M.build_clusters21(cands, p)
    if p['j_regroup']:
        clusters = P23M._merge_j23(clusters, p)
    elif p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
    P27._li_agg25(clusters, p)
    for cl in clusters:
        for c in cl['members']:
            c['n_after'] = int(((starts > c['pred'])
                                & (starts <= dur)).sum())
    for cl in clusters:
        for c in cl['members']:
            c['x_nb'] = P27._next_break(rallies, P27._eff_gap_end(c),
                                        dur, p['nb_gap'])
        hl = P27._h_loc(cl)
        cl['h_loc'] = hl
        loc = P27._loc_level(hl, p) if p['loc_gate'] else 0
        if p['loc_gate'] and level == 0 and loc > 0:
            cl['li_level26'] = min(loc, p['loc_cap'])
            cl['promoted26'] = True
        else:
            cl['li_level26'] = level
            cl['promoted26'] = False
        cl['sb_block26'] = False
    if p['loc_gate'] and p['sb_on']:
        for cl in clusters:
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

    rows = []
    history = []
    last_pred = 0.0
    last_acc = -1e9
    last_route = None
    n_acc = 0
    for cl in clusters:
        pred = cl['pred']
        if n_acc and pred - last_acc < p['refractory']:
            continue
        cnt = cnt_of(cl, last_pred)
        seg = pred - last_pred
        cnt_fb = cnt_fb_of(cl, last_pred, cnt)
        pred_u = pred
        if p['cnt_u_mode'] == 'member_max':
            pred_u = max(float(c['pred']) for c in cl['members'])
        cnt_u = int(((ustarts >= last_pred) & (ustarts < pred_u)).sum())
        ok, branch, ov = P27._eval27(
            cl, cnt, seg, last_route, p, LS, dur, ts, j_scale,
            cnt_fb=cnt_fb, li_level=cl['li_level26'], cnt_u=cnt_u,
            last_pred=last_pred, promoted=cl['promoted26'],
            sb_block=cl['sb_block26'])
        if not ok and p['defer'] and history:
            lp, lge, _lr = history[-1]
            if abs(cl['maxgap']['gap'][1] - lge) <= p['group_tol']:
                ppred = history[-2][0] if len(history) >= 2 else 0.0
                proute = history[-2][2] if len(history) >= 2 else None
                cnt2 = cnt_of(cl, ppred)
                seg2 = pred - ppred
                cnt_fb2 = cnt_fb_of(cl, ppred, cnt2)
                cnt_u2 = int(((ustarts >= ppred)
                              & (ustarts < pred_u)).sum())
                ok2, branch2, ov2 = P27._eval27(
                    cl, cnt2, seg2, proute, p, LS, dur, ts, j_scale,
                    cnt_fb=cnt_fb2, li_level=cl['li_level26'],
                    cnt_u=cnt_u2, last_pred=ppred,
                    promoted=cl['promoted26'],
                    sb_block=cl['sb_block26'])
                if ok2:
                    ok, branch, ov = True, branch2 + '+defer', ov2
                    cnt, seg = cnt2, seg2
        mg = cl['maxgap']
        ge = float(mg['gap'][1])
        ev = P27._id_evidence(cl)
        row = dict(video=name, pred=float(pred), j_only=bool(cl['j_only']),
                   kind=cl['rep']['kind'], cnt=int(cnt), cnt_u=int(cnt_u),
                   seg=float(seg), gap_len=float(mg['gap_len']),
                   gap_end=ge, turnover=mg['turnover'],
                   lull_max=float(cl.get('lull_max', 0.0)),
                   lull_mg=float(mg.get('lull_len', 0.0)),
                   rest=int(cl['rest']),
                   swapC_max=cl['swapC_max'],
                   li_swapC_max=cl.get('li_swapC_max'),
                   li_sig_any=ev['li_sig_any'], li_sig_pos=ev['li_sig_pos'],
                   g_any=ev['g_any'], fb_any=ev['fb_any'],
                   li_any=ev['li_any'],
                   n_matched_mg=int(mg.get('n_matched', 0)),
                   mg_li_nm=int(mg.get('li_n_matched', 0)),
                   mg_li_turn=mg.get('li_turnover'),
                   mg_li_swap=mg.get('li_swap_cluster'),
                   mg_li_sig=mg.get('li_swap_sig'),
                   mg_fb_turn=mg.get('fb_turn'),
                   mg_fb_frac=mg.get('fb_swap_frac'),
                   mg_npre=len(mg['pre']), mg_npost=len(mg['post']),
                   qual_swap=(None if cl['qual'] is None
                              else cl['qual'].get('swap_cluster')),
                   accepted=bool(ok), branch=branch if ok else '',
                   first_state=(n_acc == 0),
                   gt_near=min(bounds, key=lambda g: abs(g - pred))
                   if bounds else None)
        row['gt_err'] = row['pred'] - row['gt_near'] \
            if row['gt_near'] is not None else None
        row.update(ctx_feats(pred, ge, starts, rallies))
        # union 版 post/pre (本数)
        for W in (600, 1200):
            row[f'pre_u{W}'] = int(((ustarts >= pred - W)
                                    & (ustarts < pred)).sum())
        for W in (600, 900):
            row[f'post_u{W}'] = int(((ustarts >= ge)
                                     & (ustarts < ge + W)).sum())
        rows.append(row)
        if ok:
            epred = ov if ov is not None else pred
            history.append((epred, mg['gap'][1], branch.split('+')[0]))
            last_pred = epred
            last_acc = epred
            last_route = branch.split('+')[0]
            n_acc += 1
    return rows


def main():
    p = dict(P27.P27F)
    all_rows = []
    for v in VIDEOS:
        rows = run_video(v, p)
        all_rows += rows
        acc = [r for r in rows if r['accepted']]
        print(f"{v}: clusters {len(rows)} accepted {len(acc)}")
    (OUT / 'diag_clusters.json').write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=1))
    print('saved runs/v28/diag_clusters.json')


if __name__ == '__main__':
    main()
