#!/usr/bin/env python3
"""v18 選択器: v16 (v2.2) を土台に、経路設計とクラスタ化を直す。

v18 初版 (同一性L1 の差し替え + veto 修正 + swapS のみ) は
combined P0.10/R0.07 に崩壊した。原因は v16 の条件 conjunction が
薄いマージンの積み重ねで、L1 の統計が少し動くと早期の誤受理が
カスケード (cnt/seg リセット) を毒すること。特に pool2 の
{376,384} クラスタは GT453 と同じ休憩 (gap_end 457 を共有) の
二重検出で、v16 では cnt 29<30 と swap_play の偶然で落ちていた。

v18 の設計変更 (全て実測で選ぶ、グリッドは v18_grid.py):
 1. veto 修正: match 経路の veto は n_matched>=2 のメンバー
    (swap 経路が使用可能な証拠) の swap_cluster 最大値でのみ効く。
 2. swapS 経路: qual の swap_cluster >= 0.75 (sig=1.0 を含む) なら
    turn 条件を 0.1 に緩和 (irish GT4240: turn 0.17 で全経路落ち)。
 3. 休憩グループ化: maxgap メンバーの gap_end が 10s 以内で近い
    クラスタ同士を同一休憩として統合し、二重検出の早期受理を防ぐ。
 4. rep 規則: 「最も早い R」を「最も遅い R」に変える選択肢
    (R は領域開始 = 休憩の開始側。同一休憩内に R が複数ある場合、
    遅い R の方が GT に近い: pool2 453 グループ R384/R429)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v8 import evaluate
import pipeline_v16 as P16M
from pipeline_v16 import P16, kind_guard_swap, kind_guard_match
import v18_common as C18

OUT = ROOT / 'runs' / 'v18'

P18 = dict(P16, swap_strong=0.75, turn_strong_min=0.1)


def build_clusters(cands, p, rep_mode='v16', group_gap_end=False):
    clusters = P16M.build_clusters(cands, p)
    for cl in clusters:
        sw = [c['swap_cluster'] for c in cl['members']
              if c['swap_cluster'] is not None and c['n_matched'] >= 2]
        cl['veto_swap'] = max(sw) if sw else None
    if group_gap_end:
        merged = []
        for cl in sorted(clusters, key=lambda c: c['pred']):
            if merged:
                prev = merged[-1]
                ge_new = cl['maxgap']['gap'][1]
                ge_prev = prev['maxgap']['gap'][1]
                if abs(ge_new - ge_prev) <= 10.0 and \
                        cl['pred'] - prev['members'][-1]['pred'] <= 120.0:
                    prev['members'].extend(cl['members'])
                    prev['members'].sort(key=lambda c: c['pred'])
                    # 派生フィールドを再計算
                    ms = prev['members']
                    prev['maxgap'] = max(ms, key=lambda c: c['gap_len'])
                    qual = [c for c in ms if c['swap_cluster'] is not None
                            and c['swap_cluster'] >= p['swap_thr']
                            and c['n_matched'] >= 2 and c['swap_sig'] == 1.0
                            and (c['swap_play'] is None or c['swap_play'] >= 0.5)]
                    prev['qual'] = max(qual, key=lambda c: c['swap_cluster']) if qual else None
                    sw = [c['swap_cluster'] for c in ms
                          if c['swap_cluster'] is not None and c['n_matched'] >= 2]
                    prev['swapC_max'] = max(sw) if sw else None
                    prev['veto_swap'] = prev['swapC_max']
                    prev['label'] = next((c['label'] for c in ms if c['label']), '')
                    cl = None
            if cl is not None:
                merged.append(cl)
        clusters = merged
    if rep_mode != 'v16':
        for cl in clusters:
            ms = cl['members']
            rs = [c for c in ms if c['kind'] == 'R']
            if rep_mode == 'qual':
                quals = [c for c in ms if c['swap_cluster'] is not None
                         and c['swap_cluster'] >= p['swap_thr']
                         and c['n_matched'] >= 2 and c['swap_sig'] == 1.0
                         and (c['swap_play'] is None or c['swap_play'] >= 0.5)]
                if quals:
                    mx = max(c['swap_cluster'] for c in quals)
                    cl['rep'] = max((c for c in quals if c['swap_cluster'] == mx),
                                    key=lambda c: c['pred'])
                elif rs:
                    cl['rep'] = rs[-1]
                else:
                    cl['rep'] = max(ms, key=lambda c: c['pred'])
            elif rs:
                cl['rep'] = rs[-1] if rep_mode in ('latestR', 'latestR_min') else rs[0]
            elif rep_mode == 'latestR_min':
                cl['rep'] = min(ms, key=lambda c: c['pred'])
            else:
                cl['rep'] = max(ms, key=lambda c: c['pred'])
            cl['pred'] = cl['rep']['pred']
        clusters.sort(key=lambda c: c['pred'])
    return clusters


def select(name, p, mode='full', rep_mode='v16', group_gap_end=False,
           verbose=True):
    cj = json.loads((OUT / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    l1 = np.load(OUT / f'{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    clusters = build_clusters(cj['candidates'], p, rep_mode, group_gap_end)
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
    use_veto_fix = mode in ('veto', 'full')
    use_swapS = mode in ('swapS', 'full')
    preds = []
    last_pred = 0.0
    last_acc = -1e9
    last_route = None
    for cl in clusters:
        pred = cl['pred']
        if preds and pred - last_acc < p['refractory']:
            continue
        cnt = int(((starts >= last_pred) & (starts < pred)).sum())
        seg = pred - last_pred
        mg = cl['maxgap']
        ok, branch = False, ''
        if cl['qual'] is not None and cnt >= p['cnt_swap'] \
                and seg >= p['min_seg'] and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_swap_min'] \
                and kind_guard_swap(cl, LS, p):
            ok, branch = True, 'swapA'
        elif use_swapS and cl['qual'] is not None \
                and cl['qual']['swap_cluster'] >= p['swap_strong'] \
                and cnt >= p['cnt_swap'] and seg >= p['min_seg'] \
                and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_strong_min'] \
                and kind_guard_swap(cl, LS, p):
            ok, branch = True, 'swapS'
        elif cl['swapC_max'] is not None \
                and cl['swapC_max'] >= p['swap_thr'] and mg['gap_len'] >= p['gap_long'] \
                and cnt >= p['cnt_long'] and seg >= p['min_seg'] \
                and mg['turnover'] is not None and mg['turnover'] >= p['turn_long_min']:
            ok, branch = True, 'swapB'
        else:
            thr = p['turn_match_after'] if last_route == 'match' else p['turn_match']
            veto_val = cl['veto_swap'] if use_veto_fix else mg['swap_cluster']
            if mg['turnover'] is not None and mg['turnover'] >= thr \
                    and cnt >= p['cnt_match'] and mg['gap_len'] >= p['gap_match'] \
                    and (veto_val is None or veto_val <= p['swap_veto']) \
                    and len(mg['pre']) > 0 and len(mg['post']) > 0 \
                    and cl['rest'] <= p['rest_match'] and seg >= p['min_seg'] \
                    and kind_guard_match(cl, p):
                ok, branch = True, 'match'
        if ok:
            preds.append((pred, None,
                          f"{branch}: cnt{cnt} seg{seg:.0f} swapCmax{cl['swapC_max']} "
                          f"vetoSwap{cl['veto_swap']} turn{mg['turnover']} "
                          f"gap{mg['gap_len']:.0f} rest{cl['rest']} "
                          f"[{cl['rep']['kind']}@{pred:.0f}]"))
            last_pred = pred
            last_acc = pred
            last_route = branch
    tp, fps, hit, prec, rec = evaluate([(t, g, r) for t, g, r in preds], bounds)
    rows = []
    for b in bounds:
        if b in hit:
            t, reason = hit[b]
            rows.append({'gt': b, 'pred': t, 'err': t - b, 'ok': True, 'reason': reason})
        else:
            rows.append({'gt': b, 'pred': None, 'err': None, 'ok': False, 'reason': None})
    for t, reason in fps:
        rows.append({'gt': None, 'pred': t, 'err': None, 'ok': False, 'reason': reason})
    if verbose:
        print(f"=== v18[{mode}/{rep_mode}/grp{int(group_gap_end)}] {name}: "
              f"予測 {len(preds)} TP {tp} FP {len(fps)} "
              f"precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} (誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'mode': mode, 'rep_mode': rep_mode,
            'group_gap_end': group_gap_end,
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    ngt = sum(len(r['gt']) for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / ngt


if __name__ == '__main__':
    # 最終構成 (v18_grid の実測で選択): grp1 + rep qual + full
    finals = [select(n, P18, mode='full', rep_mode='qual',
                     group_gap_end=True) for n in C18.VIDEOS_ALL]
    for r in finals:
        (OUT / f"{r['video']}_v18.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(finals)
    print(f"FINAL combined: P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp})")
    print('saved runs/v18/*_v18.json')
