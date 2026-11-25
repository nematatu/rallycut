#!/usr/bin/env python3
"""v19 選択器: pipeline_v18.select の fork。

v18 との差分は2点だけ:
 1. J 候補 (共同活動消失点) は非J候補と連鎖させず、J 同士でのみ
    クラスタを作る (build_clusters19)。初版は J が chain=30s で
    既存クラスタに入り rep/maxgap/qual を変え、v18 の較正済み
    クラスタ挙動を壊して pool2 が 1.00/1.00 -> 0.33/0.50 に落ちた。
 2. J のみのクラスタは専用の joint 経路でのみ評価する:
    lull_len >= 8 (guard) かつ turnover >= turn_match かつ
    cnt >= cnt_match かつ rest <= rest_match かつ veto_swap が
    None か <= swap_veto。gap_len 条件は課さない — J の pred は
    「共同活動が消えた時刻」であり、lull 自体が測定された静穏
    区間なので、後続ラリーまでの gap を二重に要求すると
    ウォームアップ断片に阻まれる (hillerod GT2152: J@2149 は
    lull 17s / turn 0.93 だが gap_len 17 < gap_match 25 で
    match 経路が落ちた)。swap 経路は J には使わない (J@2998 の
    ようにゲーム中の片側消失が swap 証拠の偶然で通るのを防ぐ;
    veto が joint 経路側でそれを止める)。

非Jクラスタの評価は v18 と完全同一 (J なしで走らせると v18 の
combined P 0.50 / R 0.53 を再現する: runs/v19/control_noJ.json)。
最終構成は v18 と同じ grp1 + rep qual + full。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v8 import evaluate
import pipeline_v18 as S
import v18_common as C18

OUT = ROOT / 'runs' / 'v19'
_orig_build_clusters = S.build_clusters

J_LULL_MIN = 8.0


def build_clusters19(cands, p, rep_mode='v16', group_gap_end=False):
    nonj = [c for c in cands if c['kind'] != 'J']
    js = [c for c in cands if c['kind'] == 'J']
    clusters = _orig_build_clusters(nonj, p, rep_mode, group_gap_end)
    if js:
        clusters += _orig_build_clusters(js, p, rep_mode, group_gap_end)
    clusters.sort(key=lambda c: c['pred'])
    return clusters


def select19(name, p, mode='full', rep_mode='qual', group_gap_end=True,
             verbose=True):
    cj = json.loads((OUT / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    l1 = np.load(OUT / f'{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    clusters = build_clusters19(cj['candidates'], p, rep_mode, group_gap_end)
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
        j_only = all(c['kind'] == 'J' for c in cl['members'])
        if j_only:
            veto_val = cl['veto_swap'] if use_veto_fix else mg['swap_cluster']
            if mg.get('lull_len', 0.0) >= J_LULL_MIN \
                    and mg['turnover'] is not None \
                    and mg['turnover'] >= p['turn_match'] \
                    and cnt >= p['cnt_match'] \
                    and (veto_val is None or veto_val <= p['swap_veto']) \
                    and len(mg['pre']) > 0 and len(mg['post']) > 0 \
                    and cl['rest'] <= p['rest_match'] and seg >= p['min_seg']:
                ok, branch = True, 'joint'
        elif cl['qual'] is not None and cnt >= p['cnt_swap'] \
                and seg >= p['min_seg'] and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_swap_min'] \
                and S.kind_guard_swap(cl, LS, p):
            ok, branch = True, 'swapA'
        elif use_swapS and cl['qual'] is not None \
                and cl['qual']['swap_cluster'] >= p['swap_strong'] \
                and cnt >= p['cnt_swap'] and seg >= p['min_seg'] \
                and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_strong_min'] \
                and S.kind_guard_swap(cl, LS, p):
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
                    and S.kind_guard_match(cl, p):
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
        print(f"=== v19 {name}: 予測 {len(preds)} TP {tp} FP {len(fps)} "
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


def main():
    C18.inject()
    finals = [select19(n, S.P18) for n in C18.VIDEOS_ALL]
    for r in finals:
        (OUT / f"{r['video']}_v19.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1))
    tp = sum(r['tp'] for r in finals)
    fp = sum(r['fp'] for r in finals)
    ngt = sum(len(r['gt']) for r in finals)
    prec = tp / (tp + fp) if tp + fp else 0.0
    print(f"FINAL combined: P {prec:.2f} / R {tp / ngt:.2f} (TP{tp}/FP{fp})")
    print('saved runs/v19/*_v19.json')


if __name__ == '__main__':
    main()
