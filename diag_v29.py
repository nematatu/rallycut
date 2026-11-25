#!/usr/bin/env python3
"""v29 診断: 12 動画の全クラスタについて、GT 近傍 (±30 秒) かどうかと
構造特徴 (cnt_gt / seg_gt / gap / rest / lull / 次区間長) ・同一性特徴
(turnover / swapC_max / qual / li 系) をダンプし、動画レベルの
「同一性信頼性」統計が court5d2 型の分布逆転を検出できるか測る。

cnt_gt / seg_gt は cascade 非依存の oracle 量 (直前 GT 境界からの
ラリー本数・経過時間)。struct 経路が cascade で見る cnt/seg は、
直前の境界が正しく受理されていればこれに一致する。
"""
import sys, json, copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v28 as P28M
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v22 as P22M
import pipeline_v23 as P23M
import pipeline_v24 as P24M
from v23_features import union_rallies

OUT = ROOT / 'runs' / 'v29'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = P28M.VIDEOS + ('court5d2',)
P = dict(P28M.P28F)


def prep(name, p):
    """pipeline_v28.select の cascade 前段を再現してクラスタを返す。"""
    cj = json.loads((P28M.CANDS_DIR / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    health = P24M.identity_health(cj['candidates'])
    cands = copy.deepcopy(P20M.filter_cands(cj['candidates'], 'VJ'))
    for c in cands:
        c['gap_end_r'] = float(c['gap'][1])
    if p['gap_mode'] == 'orig':
        cands = P23M._restore_orig(cands)
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    clusters = P21M.build_clusters21(cands, p)
    if p['j_regroup']:
        clusters = P23M._merge_j23(clusters, p)
    elif p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
    P28M._li_agg25(clusters, p)
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
    return cj, bounds, LS, dur, health, rallies, starts, clusters


def main():
    all_rows = {}
    summary = {}
    for name in VIDEOS:
        cj, bounds, LS, dur, health, rallies, starts, clusters = \
            prep(name, P)
        rows = []
        for cl in clusters:
            pred = float(cl['pred'])
            mg = cl['maxgap']
            hit = [g for g in bounds if abs(pred - g) <= 30]
            prev_gt = max([0.0] + [float(g) for g in bounds
                                   if g < pred - 30])
            next_gt = min([float(g) for g in bounds if g > pred],
                          default=None)
            cnt_gt = int(((starts >= prev_gt) & (starts < pred)).sum())
            ge = float(mg['gap'][1])
            rows.append(dict(
                pred=pred, tp=bool(hit),
                gt_hit=float(hit[0]) if hit else None,
                j_only=bool(cl['j_only']),
                kind=cl['rep']['kind'],
                gap_len=float(mg['gap_len']),
                gap_len_orig=float(mg.get('gap_len_orig', -1)),
                turnover=mg.get('turnover'),
                swapC_max=cl.get('swapC_max'),
                qual=cl['qual'] is not None,
                li_swapC_max=cl.get('li_swapC_max'),
                li_turnover=mg.get('li_turnover'),
                li_n_matched=mg.get('li_n_matched'),
                n_matched=mg.get('n_matched'),
                swap_sig=mg.get('swap_sig'),
                lull_len=float(mg.get('lull_len', 0.0)),
                lull_max=float(cl.get('lull_max', 0.0)),
                rest=int(cl['rest']),
                cnt_gt=cnt_gt, seg_gt=pred - prev_gt,
                next_seg=(next_gt - ge) if next_gt is not None else None,
                n_members=len(cl['members'])))
        all_rows[name] = rows
        tp_rows = [r for r in rows if r['tp']]
        fp_rows = [r for r in rows if not r['tp']]

        def frac(rs, f):
            return float(np.mean([f(r) for r in rs])) if rs else None

        def med(rs, k):
            v = [r[k] for r in rs if r[k] is not None]
            return float(np.median(v)) if v else None

        short = [r for r in rows if r['gap_len'] < 40]
        # turnover の oracle AUC (TP vs 非TP)
        tv_tp = [r['turnover'] for r in tp_rows if r['turnover'] is not None]
        tv_fp = [r['turnover'] for r in fp_rows if r['turnover'] is not None]
        auc = None
        if tv_tp and tv_fp:
            wins = sum(1.0 if a > b else 0.5 if a == b else 0.0
                       for a in tv_tp for b in tv_fp)
            auc = wins / (len(tv_tp) * len(tv_fp))
        summary[name] = dict(
            health=health, n_cl=len(rows), n_tp_cl=len(tp_rows),
            frac_swapC05=frac(rows, lambda r: r['swapC_max'] is not None
                              and r['swapC_max'] >= 0.5),
            frac_turn05=frac(rows, lambda r: r['turnover'] is not None
                             and r['turnover'] >= 0.5),
            frac_qual=frac(rows, lambda r: r['qual']),
            med_turn_short=med(short, 'turnover'),
            med_turn_tp=med(tp_rows, 'turnover'),
            med_turn_fp=med(fp_rows, 'turnover'),
            turn_auc=auc,
            med_cnt_gt_tp=med(tp_rows, 'cnt_gt'),
            med_gap_tp=med(tp_rows, 'gap_len'),
            med_gap_fp=med(fp_rows, 'gap_len'))
        s = summary[name]
        print(f"{name:9s} H {health:.3f} cl {s['n_cl']:3d} "
              f"TPcl {s['n_tp_cl']:2d} | swapC>=.5 {s['frac_swapC05']:.2f} "
              f"turn>=.5 {s['frac_turn05']:.2f} qual {s['frac_qual']:.2f} "
              f"turnShort {s['med_turn_short']} AUC {auc} "
              f"turnTP {s['med_turn_tp']} turnFP {s['med_turn_fp']}")
    (OUT / 'diag_clusters.json').write_text(json.dumps(
        dict(summary=summary, rows=all_rows), ensure_ascii=False,
        indent=1))
    print('saved runs/v29/diag_clusters.json')


if __name__ == '__main__':
    main()
