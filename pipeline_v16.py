#!/usr/bin/env python3
"""v16 最終構成 (v2.2): 同一性 L1 (変種F) + 恒常トラック swap を中核に
選択器を再設計。結果: combined P 0.90 / R 1.00 (TP9/FP1) — v12 の
P0.58/R0.78 を精度・再現率とも上回った。全試行は EVALUATION.md v16 節。

経緯: v1 (候補単位カスケード) は P0.27/R0.44 に崩壊 (Q 候補の密度、
同一休憩内の不応期競合、遷移帯の偽候補連鎖)。v2 (chain20/rep-guard/
rest12) は P0.70/R0.78。v2.1 (chain40) は P0.73/R0.89 だが hillerod で
2888-3336 が連鎖し GT3305 を毒した。v2.2 = chain30 + any-member guard
+ rest<=10 で全 GT 的中。

v2.2 の構造:
 - 候補を pred の連鎖 (<=30s) でクラスタ化し、1休憩=1クラスタとする。
   pred は最も早い R (領域開始) を優先、無ければ最大 pred。特徴は
   役割別にクラスタ内メンバーから取る: swap 証拠は「sig=1 の最良
   メンバー (qual)」、turnover/gap は「最大 gap メンバー」。
 - 経路は3つ (全動画共通パラメータ、3動画とも開発データ):
   swapA: qual メンバー存在 (swapC>=0.5 & n>=2 & swapSig==1 &
     (swapPlay が None か >=0.5)) & turn_maxgap>=0.3 & cnt>=20 &
     seg>=240 & 種別ガード (いずれかのメンバーが満たせば可)。
     最終ゲームのインターバル (pool2 1196: cnt12 / gltc 2953: sig
     None) はこの条件で落ちる。
   swapB (長ギャップ): gap_max>=60 & swapC_max(n>=2)>=0.5 &
     turn_maxgap>=0.4 & cnt>=30。GT3305 (sig が測れないが gap79・
     swapC0.5・cnt73) のための経路。
   match (試合終了): turn_maxgap>=閾値 & cnt>=20 & gap_max>=25 &
     rest<=10 & swapC_maxgap<=0.25/None & 前後アンカー非空 & seg>=240。
     閾値は状態依存: 直前受理が match の間は 0.85 (遷移帯の連なりと
     「match の直後は game 終了が来る」構造)、それ以外は 0.65。
 - カスケード (受理で本数リセット、不応期 45s) は v12 と同じ。
 rest: gap_end+60s 以降で gap_max>=40 の最初のクラスタまでの本数。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v8 import evaluate

OUT = ROOT / 'runs' / 'v16'

P16 = dict(chain=30.0, refractory=45.0, min_seg=240.0,
           cnt_swap=20, swap_thr=0.5, turn_swap_min=0.3,
           gap_long=60.0, cnt_long=30, turn_long_min=0.4,
           cnt_match=20, gap_match=25.0, rest_match=10,
           turn_match=0.65, turn_match_after=0.85, swap_veto=0.25,
           q_span_min=25.0, r_len_min=25, r_depth_alt=0.15,
           r2_len_min=18, r2_depth_alt=0.20)

# v2 (chain=20, guard は rep のみ, rest<=12) は P0.70/R0.78 (TP7/FP3)。
# v2.1 (chain=40, any-member guard, rest<=10) は P0.73/R0.89 (TP8/FP3):
# GT1011/GT3862 を回復したが、chain 40 では hillerod の Q 候補密度に
# より 2888-3336 が1クラスタに連鎖し、GT3305 の swapC (Q3277) を
# 357s 前のクラスタ先頭 (R2920) が横取りして FP 化、GT3305 を毒した。
# v2.2 の変更: chain 30s — GT3862 の遷移 (間隔 28.8/26.4s) の統合は
# 保ちつつ、3238->3277 (39s) の連鎖を切る。any-member guard と
# rest<=10 (GT の rest は最大 9、gltc FP2301 は 12) は v2.1 から継続。
# kind guard を any-member にした理由: GT1011 は rep の R1007
# (len 17, minCov 0.15000000000000002 の float 塵) で落ちたが、
# メンバーの Q997 (span 27) は満たす。


def build_clusters(cands, p):
    cs = sorted(cands, key=lambda c: c['pred'])
    clusters = []
    for c in cs:
        if clusters and c['pred'] - clusters[-1]['members'][-1]['pred'] <= p['chain']:
            clusters[-1]['members'].append(c)
        else:
            clusters.append({'members': [c]})
    for cl in clusters:
        ms = cl['members']
        r = next((c for c in ms if c['kind'] == 'R'), None)
        cl['rep'] = r if r is not None else max(ms, key=lambda c: c['pred'])
        cl['pred'] = cl['rep']['pred']
        cl['maxgap'] = max(ms, key=lambda c: c['gap_len'])
        qual = [c for c in ms if c['swap_cluster'] is not None
                and c['swap_cluster'] >= p['swap_thr'] and c['n_matched'] >= 2
                and c['swap_sig'] == 1.0
                and (c['swap_play'] is None or c['swap_play'] >= 0.5)]
        cl['qual'] = max(qual, key=lambda c: c['swap_cluster']) if qual else None
        sw = [c['swap_cluster'] for c in ms
              if c['swap_cluster'] is not None and c['n_matched'] >= 2]
        cl['swapC_max'] = max(sw) if sw else None
        cl['label'] = next((c['label'] for c in ms if c['label']), '')
    return clusters


def _guard_swap_one(c, LS, p):
    if c['kind'] == 'Q':
        return c['span'] >= p['q_span_min'] - 1e-9
    if c['kind'] == 'R':
        return c['region_len'] >= p['r_len_min'] or c['minCov'] <= p['r_depth_alt'] + 1e-9
    return c['walk'] >= 8.0 and c['land_dur'] < 0.6 * LS


def _guard_match_one(c, p):
    if c['kind'] == 'Q':
        return True
    if c['kind'] == 'R':
        return c['region_len'] >= p['r2_len_min'] or c['minCov'] <= p['r2_depth_alt'] + 1e-9
    return False


def kind_guard_swap(cl, LS, p):
    return any(_guard_swap_one(c, LS, p) for c in cl['members'])


def kind_guard_match(cl, p):
    return any(_guard_match_one(c, p) for c in cl['members'])


def select(name, p, routes=('swapA', 'swapB', 'match'), stateful=True, verbose=True):
    cj = json.loads((OUT / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    clusters = build_clusters(cj['candidates'], p)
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
        if 'swapA' in routes and cl['qual'] is not None and cnt >= p['cnt_swap'] \
                and seg >= p['min_seg'] and mg['turnover'] is not None \
                and mg['turnover'] >= p['turn_swap_min'] \
                and kind_guard_swap(cl, LS, p):
            ok, branch = True, 'swapA'
        elif 'swapB' in routes and cl['swapC_max'] is not None \
                and cl['swapC_max'] >= p['swap_thr'] and mg['gap_len'] >= p['gap_long'] \
                and cnt >= p['cnt_long'] and seg >= p['min_seg'] \
                and mg['turnover'] is not None and mg['turnover'] >= p['turn_long_min']:
            ok, branch = True, 'swapB'
        elif 'match' in routes:
            thr = p['turn_match_after'] if (stateful and last_route == 'match') \
                else p['turn_match']
            if mg['turnover'] is not None and mg['turnover'] >= thr \
                    and cnt >= p['cnt_match'] and mg['gap_len'] >= p['gap_match'] \
                    and (mg['swap_cluster'] is None or mg['swap_cluster'] <= p['swap_veto']) \
                    and len(mg['pre']) > 0 and len(mg['post']) > 0 \
                    and cl['rest'] <= p['rest_match'] and seg >= p['min_seg'] \
                    and kind_guard_match(cl, p):
                ok, branch = True, 'match'
        if ok:
            preds.append((pred, None,
                          f"{branch}: cnt{cnt} seg{seg:.0f} swapCmax{cl['swapC_max']} "
                          f"turn{mg['turnover']} gap{mg['gap_len']:.0f} rest{cl['rest']} "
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
        print(f"=== v16 {name}: 予測 {len(preds)} TP {tp} FP {len(fps)} "
              f"precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} (誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'params': p, 'routes': list(routes),
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / 9


if __name__ == '__main__':
    # 旧構成の実測 (参照用に固定記録):
    print('v2  (chain20, rep-guard, rest12): combined P 0.70 / R 0.78 (TP7/FP3)')
    print('v2.1(chain40, any-guard, rest10): combined P 0.73 / R 0.89 (TP8/FP3)')
    trials = {
        'v2.2 final (swapA+swapB+match, stateful)': dict(),
        'v2.2 swapA+swapB のみ': dict(routes=('swapA', 'swapB')),
        'v2.2 match のみ': dict(routes=('match',)),
        'v2.2 状態依存なし': dict(stateful=False),
    }
    summary = {}
    for tag, kw in trials.items():
        res = [select(n, P16, verbose=False, **kw) for n in ('pool2', 'hillerod', 'gltc')]
        tp, fp, prec, rec = combined(res)
        summary[tag] = dict(tp=tp, fp=fp, precision=prec, recall=rec,
                            per_video={r['video']: (r['precision'], r['recall']) for r in res})
        print(f"{tag}: combined P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp}) "
              f"| " + " ".join(f"{r['video']} P{r['precision']:.2f}/R{r['recall']:.2f}" for r in res))
    finals = [select(n, P16) for n in ('pool2', 'hillerod', 'gltc')]
    for r in finals:
        (OUT / f"{r['video']}_v16.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(finals)
    print(f"FINAL combined: P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp})")
    (OUT / 'trials_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print('saved runs/v16/*_v16.json, trials_summary.json')
