#!/usr/bin/env python3
"""v31 グリッド: 新経路 ddmatch (identity-dead match) の原型評価。

ddmatch: 同一性が死んでいる動画 (li_level 0 かつ under60 高) でのみ有効な
フォールバック経路。同一性特徴 (turn/swap/veto/li) を一切使わず、
  - gap_end 共有 (差 <=15s) のクラスタ群を同一ブレークとみなし、
  - 受理位置は群内メンバーの最遅 pred (最後のラリー終了の推定)、
  - union ラリー本数 cnt_u と区間長 seg だけで判定する。
候補マージ (v18 候補の >30s 離れたものの輸入) の on/off も同時に測る。
選択器本体 (pipeline_v30) は呼ばず、diag_v31b.setup で再現した
クラスタに対し _eval27 (P30F) + ddmatch のカスケードを回す。
"""
import json, sys, copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30
from pipeline_v16 import kind_guard_match
from segment_v8 import evaluate
from diag_v31b import setup

VIDEOS14 = ['pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
            'court2sf', 'court4', 'court4d2', 'court3d2', 'court5',
            'court5d2', 'ptcourt4', 'dutch1']
V18_KEYS_NONE = ['fb_match_corr', 'fb_sig_margin', 'fb_swap_frac',
                 'fb_swap_sig', 'fb_turn', 'li_sig_margin', 'li_src',
                 'li_swap_cluster', 'li_swap_play', 'li_swap_sig',
                 'li_turnover']
V18_KEYS_ZERO = ['fb_n_match', 'fb_n_post', 'fb_n_pre', 'li_n_matched',
                 'li_n_play_matched', 'li_n_post', 'li_n_pre',
                 'li_seg_post', 'li_seg_pre', 'li_shift']


def merged_cands(name):
    """v27 候補 + v18 候補 (v27 候補から >30s 離れたもの)。fb/li は None。"""
    c27 = json.loads((ROOT / 'runs/v27' / f'{name}_cands.json').read_text())
    c18 = json.loads((ROOT / 'runs/v18' / f'{name}_cands.json').read_text())
    p27 = [c['pred'] for c in c27['candidates']]
    add = []
    for c in c18['candidates']:
        if min(abs(c['pred'] - q) for q in p27) > 30.0:
            cc = dict(c)
            for k in V18_KEYS_NONE:
                cc[k] = None
            for k in V18_KEYS_ZERO:
                cc[k] = 0
            cc['li_pre'] = {}
            cc['li_post'] = {}
            cc['gap_len_orig'] = float(c['gap_len'])
            cc['orig'] = None
            cc['src'] = 'v18merge31'
            add.append(cc)
    out = dict(c27)
    out['candidates'] = sorted(c27['candidates'] + add,
                               key=lambda c: c['pred'])
    out['v31_merge_n'] = len(add)
    return out


def setup31(name, p, merge):
    """diag_v31b.setup と同一のセットアップだが、候補ファイルを差し替え可能に。
    merge=True のときは runs/v31/_tmp_cands.json にマージ済み候補を置き、
    P30.CANDS_DIR を一時的にそこへ向ける。"""
    if not merge:
        return setup(name, p)
    cj = merged_cands(name)
    tmpdir = ROOT / 'runs/v31/_tmp'
    tmpdir.mkdir(parents=True, exist_ok=True)
    (tmpdir / f'{name}_cands.json').write_text(
        json.dumps(cj, ensure_ascii=False))
    old = P30.CANDS_DIR
    P30.CANDS_DIR = tmpdir
    try:
        return setup(name, p)
    finally:
        P30.CANDS_DIR = old


def gap_end_r(cl):
    mg = cl['maxgap']
    return float(mg.get('gap_end_r', mg['gap'][1]))


def run_video(name, p, merge, gate, cnt_u_min, seg_min, verbose=False,
              debug_gt=None):
    st = setup31(name, p, merge)
    clusters = st['clusters']
    starts_u = st['starts_u']
    dur = st['dur']
    rel30 = st['rel30']
    level = st['level']
    # --- 動画ゲート ---
    if gate == 'none':
        gated = True
    elif gate == 'G1':   # li_level 0 かつ under60 >= 0.5
        gated = (level == 0 and rel30['under60'] >= 0.5)
    elif gate == 'G4':   # li_level 0 かつ under60 >= 0.6 (dutch1 のみ)
        gated = (level == 0 and rel30['under60'] >= 0.6)
    else:
        raise ValueError(gate)
    preds = []
    history = []
    last_pred = 0.0
    last_acc = -1e9
    last_route = None
    consumed = set()
    for ci, cl in enumerate(clusters):
        if ci in consumed:
            continue
        pred = cl['pred']
        if preds and pred - last_acc < p['refractory']:
            continue
        cnt = int(((st['starts'] >= last_pred)
                   & (st['starts'] < pred)).sum())
        seg = pred - last_pred
        cnt_u = int(((starts_u >= last_pred)
                     & (starts_u < pred)).sum())
        ok, branch, ov = P30._eval27(
            cl, cnt, seg, last_route, p, st['LS'], dur, 1.0,
            cnt_fb=cnt, li_level=cl['li_level26'], cnt_u=cnt_u,
            last_pred=last_pred, promoted=cl['promoted26'],
            sb_block=cl['sb_block26'], n_acc=len(history))
        epred = ov if ov is not None else pred
        if ok and p.get('pos_corr') \
                and (p.get('pos_corr_types') is None
                     or set(rel30['types']) & set(p['pos_corr_types'])) \
                and cl['maxgap']['gap_len'] >= p['pos_corr_gap_min']:
            from v23_features import union_rallies
            epred = P30._pos_correct(epred, cl, p, st['urallies'])
        if not ok and gated:
            # --- ddmatch ---
            ge = gap_end_r(cl)
            grp_idx = [oi for oi, o in enumerate(clusters)
                       if abs(gap_end_r(o) - ge) <= 15.0]
            grp = [clusters[oi] for oi in grp_idx]
            pred_u = max(float(c['pred']) for o in grp for c in o['members'])
            cnt_u2 = int(((starts_u >= last_pred)
                          & (starts_u < pred_u)).sum())
            seg2 = pred_u - last_pred
            gap_g = max(o['maxgap']['gap_len'] for o in grp)
            rest_ok = cl['rest'] <= p['rest_match']
            kguard = any(kind_guard_match(o, p) for o in grp)
            cold_ok = True
            if not history:
                on = cl.get('ctx_on_pre')
                cold_ok = not (on is not None
                               and on < p['j_ctx_on_min'])
            if (cnt_u2 >= cnt_u_min and seg2 >= seg_min
                    and gap_g >= p['gap_match'] and rest_ok and kguard
                    and cold_ok):
                ok, branch, epred = True, 'ddmatch', pred_u
                for oi in grp_idx:
                    consumed.add(oi)
            elif debug_gt is not None and any(
                    abs(pred_u - g) <= 120 for g in debug_gt):
                print(f"   ddmatch? cl@{pred:.1f} group_ge~{ge:.0f} "
                      f"pred_u={pred_u:.1f} cnt_u={cnt_u2}>={cnt_u_min} "
                      f"seg={seg2:.0f}>={seg_min} gap_g={gap_g:.0f} "
                      f"rest={cl['rest']} kguard={kguard} cold={cold_ok} "
                      f"last_pred={last_pred:.0f} grp_n={len(grp)}")
        if ok:
            preds.append((epred, None, branch))
            history.append((epred, cl['maxgap']['gap'][1],
                            branch.split('+')[0]))
            last_pred = epred
            last_acc = epred
            last_route = branch.split('+')[0]
    tp, fps, hit, prec, rec = evaluate(
        [(t, g, r) for t, g, r in preds], st['bounds'])
    return dict(video=name, tp=tp, fp=len(fps), prec=prec, rec=rec,
                gt=list(st['bounds']),
                preds=[{'t': t, 'reason': r} for t, g, r in preds],
                gated=gated, merge_n=st['cj'].get('v31_merge_n', 0))


def main():
    p = dict(P30.P30F)
    configs = []
    for merge in (False, True):
        for gate in ('G1', 'G4'):
            for cnt_u_min, seg_min in ((20, 600), (25, 700), (30, 700),
                                       (30, 800), (25, 800)):
                configs.append((merge, gate, cnt_u_min, seg_min))
    # 参照: gate なし (全動画で ddmatch 解放) は最良パラメータでのみ
    configs.append((True, 'none', 25, 700))
    results = {}
    for merge, gate, cnt_u_min, seg_min in configs:
        tag = (f"merge={int(merge)} gate={gate} "
               f"cnt_u>={cnt_u_min} seg>={seg_min}")
        res = [run_video(v, p, merge, gate, cnt_u_min, seg_min)
               for v in VIDEOS14]
        tp = sum(r['tp'] for r in res)
        fp = sum(r['fp'] for r in res)
        ngt = sum(len(r['gt']) for r in res)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / ngt if ngt else 0.0
        d = [r for r in res if r['video'] == 'dutch1'][0]
        dev = [r for r in res if r['video'] != 'dutch1']
        dtp = sum(r['tp'] for r in dev)
        dfp = sum(r['fp'] for r in dev)
        dngt = sum(len(r['gt']) for r in dev)
        dprec = dtp / (dtp + dfp) if dtp + dfp else 0.0
        drec = dtp / dngt if dngt else 0.0
        print(f"[{tag}] 14動画 P {prec:.2f}/R {rec:.2f} "
              f"(TP{tp}/FP{fp}/GT{ngt}) | dutch1 P {d['prec']:.2f}/R {d['rec']:.2f} "
              f"(TP{d['tp']}/FP{d['fp']}) preds={[round(x['t']) for x in d['preds']]} | "
              f"dev13 P {dprec:.2f}/R {drec:.2f} (TP{dtp}/FP{dfp}) "
              f"gated={[r['video'] for r in res if r['gated']]}")
        results[tag] = dict(combined=dict(tp=tp, fp=fp, prec=prec, rec=rec),
                            dutch1=d, dev13=[{k: r[k] for k in
                                              ('video', 'tp', 'fp', 'prec',
                                               'rec', 'preds')}
                                             for r in dev])
    (ROOT / 'runs/v31/grid_v31.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    print('saved runs/v31/grid_v31.json')


if __name__ == '__main__':
    main()
