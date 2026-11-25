#!/usr/bin/env python3
"""v20 選択器: v16 (v2.2) を土台に、V 候補 (v18 同一性カバーによる
存在確認) と J 候補 (直接 lull) を統合する。

v16 からの変更は3点だけ (それ以外は pipeline_v16.select と同一):
 1. 候補は runs/v20/<name>_cands.json から読む。ラリー統計の基礎
    (cnt / rest / seg) は runs/v16/<name>_l1.npz の v16 F ラリー
    のまま (維持)。候補フィルタで mode を切り替える:
    base = v16 候補のみ (対照: v16 を完全再現するはず) /
    V = +V 候補 / J = +J 候補 / VJ = 両方。
 2. V 候補は単独でクラスタを作る (v16 候補から ±90s 以上離れて
    いるため既存クラスタには混ざらない)。合成時に保持した
    クラスタ集約の swap 証拠 (agg_qual / agg_swapC_max) を、
    ネイティブクラスタの集約と同じ意味論で取り込む。
 3. J 候補は v19 と同様に非J候補と連鎖させず J 同士でのみ
    クラスタ化し、専用の joint 経路でのみ評価する:
    lull >= j_lull_min (maxgap メンバーの lull で判定する mg
    方式を最終採用。any-member 方式 (クラスタ内最大 lull) は
    irish で mg メンバーの lull が 4.0 のクラスタを通してしまい
    FP653 の誤受理 -> カスケード汚染で GT815 を落としたため
    棄却 (実測)) かつ turnover >= turn_match かつ
    cnt >= cnt_match かつ veto_swap (n>=2 メンバーの swap 最大)
    が None か <= swap_veto かつ rest <= rest_match かつ
    seg >= min_seg。gap_len 条件は課さない (v19 と同じ理由)。

最終構成: mode=VJ, j_lull_min=8, j_form=loose, j_lull_mode=mg
 -> combined P 0.92 / R 0.80 (TP12/FP1)。全試行は EVALUATION.md
 v20 節と runs/v20/ablation_v20.json。

使い方: python pipeline_v20.py [mode=VJ] [j_lull_min=8]
        [j_form=loose|internal] [j_lull_mode=mg|any] [tag=...]
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v8 import evaluate
import pipeline_v16 as P16M
from pipeline_v16 import P16, kind_guard_swap, kind_guard_match

OUT = ROOT / 'runs' / 'v20'
VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish')

P20 = dict(P16, j_lull_min=8.0)


def build_clusters20(cands, p, j_form='loose'):
    nonj = [c for c in cands if c['kind'] != 'J']
    clusters = P16M.build_clusters(nonj, p)
    for cl in clusters:
        # V 候補のクラスタ集約 swap 証拠を取り込む
        for c in cl['members']:
            if c.get('agg_qual') is not None and cl['qual'] is None:
                cl['qual'] = c['agg_qual']
            if c.get('agg_swapC_max') is not None:
                cl['swapC_max'] = max(cl['swapC_max'] or 0.0,
                                      c['agg_swapC_max'])
    js = [c for c in cands if c['kind'] == 'J'
          and (j_form == 'loose' or c.get('j_internal'))]
    if js:
        jclusters = P16M.build_clusters(js, p)
        for cl in jclusters:
            sw = [c['swap_cluster'] for c in cl['members']
                  if c['swap_cluster'] is not None and c['n_matched'] >= 2]
            cl['veto_swap'] = max(sw) if sw else None
            cl['lull_max'] = max(c['lull_len'] for c in cl['members'])
            cl['j_only'] = True
        clusters += jclusters
    for cl in clusters:
        cl.setdefault('j_only', False)
    clusters.sort(key=lambda c: c['pred'])
    return clusters


def filter_cands(cands, mode):
    if mode == 'base':
        return [c for c in cands if c['kind'] != 'J'
                and c.get('src') != 'v18V']
    if mode == 'V':
        return [c for c in cands if c['kind'] != 'J']
    if mode == 'J':
        return [c for c in cands if c.get('src') != 'v18V']
    return list(cands)  # VJ


def select(name, p, mode='VJ', j_form='loose', j_lull_mode='any',
           verbose=True):
    cj = json.loads((OUT / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    clusters = build_clusters20(filter_cands(cj['candidates'], mode), p,
                                j_form)
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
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
        if cl['j_only']:
            lull_ok = (cl['lull_max'] >= p['j_lull_min']
                       if j_lull_mode == 'any'
                       else mg.get('lull_len', 0.0) >= p['j_lull_min'])
            veto_val = cl['veto_swap']
            if lull_ok and mg['turnover'] is not None \
                    and mg['turnover'] >= p['turn_match'] \
                    and cnt >= p['cnt_match'] \
                    and (veto_val is None or veto_val <= p['swap_veto']) \
                    and len(mg['pre']) > 0 and len(mg['post']) > 0 \
                    and cl['rest'] <= p['rest_match'] \
                    and seg >= p['min_seg']:
                ok, branch = True, 'joint'
        elif cl['qual'] is not None and cnt >= p['cnt_swap'] \
                and seg >= p['min_seg'] and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_swap_min'] \
                and kind_guard_swap(cl, LS, p):
            ok, branch = True, 'swapA'
        elif cl['swapC_max'] is not None \
                and cl['swapC_max'] >= p['swap_thr'] \
                and mg['gap_len'] >= p['gap_long'] \
                and cnt >= p['cnt_long'] and seg >= p['min_seg'] \
                and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_long_min']:
            ok, branch = True, 'swapB'
        elif mg['turnover'] is not None:
            thr = p['turn_match_after'] if last_route == 'match' \
                else p['turn_match']
            if mg['turnover'] >= thr \
                    and cnt >= p['cnt_match'] \
                    and mg['gap_len'] >= p['gap_match'] \
                    and (mg['swap_cluster'] is None
                         or mg['swap_cluster'] <= p['swap_veto']) \
                    and len(mg['pre']) > 0 and len(mg['post']) > 0 \
                    and cl['rest'] <= p['rest_match'] \
                    and seg >= p['min_seg'] \
                    and kind_guard_match(cl, p):
                ok, branch = True, 'match'
        if ok:
            preds.append((pred, None,
                          f"{branch}: cnt{cnt} seg{seg:.0f} "
                          f"swapCmax{cl['swapC_max']} "
                          f"turn{mg['turnover']} gap{mg['gap_len']:.0f} "
                          f"rest{cl['rest']} "
                          f"[{cl['rep']['kind']}@{pred:.0f}]"))
            last_pred = pred
            last_acc = pred
            last_route = branch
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
        print(f"=== v20[{mode}] {name}: 予測 {len(preds)} TP {tp} "
              f"FP {len(fps)} precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} "
                      f"(誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'mode': mode,
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    ngt = sum(len(r['gt']) for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / ngt


def run(tag, mode='VJ', j_lull_min=8.0, j_form='loose', j_lull_mode='any',
        verbose=True):
    p = dict(P20, j_lull_min=j_lull_min)
    res = [select(n, p, mode=mode, j_form=j_form,
                  j_lull_mode=j_lull_mode, verbose=verbose)
           for n in VIDEOS]
    for r in res:
        (OUT / f"{r['video']}_v20_{tag}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(res)
    print(f"[{tag}] combined: P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp})")
    return res, (tp, fp, prec, rec)


if __name__ == '__main__':
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split('=')
        kw[k] = v
    mode = kw.get('mode', 'VJ')
    tag = kw.get('tag', mode)
    run(tag, mode=mode,
        j_lull_min=float(kw.get('j_lull_min', 8.0)),
        j_form=kw.get('j_form', 'loose'),
        j_lull_mode=kw.get('j_lull_mode', 'mg'))
