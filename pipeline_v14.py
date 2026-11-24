#!/usr/bin/env python3
"""v14: 逐次走査+本数リセットのカスケードを全局最適化 (DP) に置換。

設計 (v13 結論 (i)(ii) + 構造事前分布への対応):
 - 候補は v12 候補生成 (R/S) + v13 gated 領域 (G) の全候補
   (v14_features.py が runs/v14/{name}_cands.json に特徴付きで保存)。
 - DP は「直前境界・現境界」のペアを状態とし、境界集合を全局で選ぶ。
   遷移スコア = セグメント事前 (本数・長さ) + 境界証拠 (局所特徴 + swap)
   - λ + 本数ゲート項 (その境界で終わるセグメントの本数への軟らかい報酬)
   + インターバル罰 (境界が前後セグメント本数の約半分の位置にある場合)。
   受理で本数がリセットされるカスケードは無い。
 - 本数事前: 1ゲーム 20-65 本を台地とし緩やかに減衰 (検出本数は膨張・
   過少の両方向に狂うため v12 の硬い下限ゲートは使わない)。
 - コートチェンジ (swap): 再同定ベースの swap_score を使うが、
   休憩前後とも2 slot が相異なる半面にいる候補でのみ有効とする
   (slot が選手以外にロックしている候補では測れていないため)。
   FP1677 は swap 0.0 (conf 1.0)、GT1765 は swap 1.0 と実測で分離した。

パラメータは全動画共通1セット。3動画とも開発データ (held-out ではない)。
"""
import sys, json, itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v8 import evaluate

OUT = ROOT / 'runs' / 'v14'


def load(name):
    return json.loads((OUT / f'{name}_cands.json').read_text())


# ---------- 候補の統合 (近接候補を1ノードに) ----------

def base_ev(c, LS):
    if c['kind'] in ('R', 'G'):
        w = 1.2 if c['kind'] == 'R' else 0.9
        ev = w * float(np.clip((0.35 - (c['minCov'] if c['minCov'] is not None else 0.35)) / 0.35, 0, 1))
        bl = (c['region'][1] - c['region'][0]) if c.get('region') else 0.0
        ev += 0.7 * float(np.clip((c.get('prev3') or 0.0) / LS, 0, 1))
    else:  # S
        ev = 1.6 * float(np.clip((c.get('walk') or 0.0) / 40.0, 0, 1))
        ev += 0.5 * float(np.clip(1.0 - (c.get('land_dur') or 0.0) / LS, 0, 1))
        ev += 0.9 * float(np.clip((c.get('seg_dur') or 0.0) / 60.0, 0, 1))
        bl = c.get('walk') or 0.0
    ev += 0.8 * float(np.clip(np.log(max(bl, 1.0) / 12.0) / np.log(5.0), 0, 1))
    ev += 0.8 * float(np.clip((c.get('longest_absent') or 0.0) / 25.0, 0, 1))
    return ev, bl


def merge_nodes(data, use_G=True):
    LS = data['LS']
    cands = [c for c in data['candidates'] if (use_G or c['kind'] != 'G') and c['pred'] > 5]
    nodes = []
    for c in cands:
        ev, bl = base_ev(c, LS)
        c = dict(c, base_ev=ev, break_len=bl)
        if nodes and c['pred'] - nodes[-1]['pred'] <= 10:
            if ev > nodes[-1]['base_ev']:
                keep = dict(nodes[-1]); keep.update(c)
                keep['members'] = nodes[-1]['members'] + [round(c['pred'])]
                nodes[-1] = keep
            else:
                nodes[-1]['members'].append(round(c['pred']))
        else:
            c['members'] = [round(c['pred'])]
            nodes.append(c)
    # S 候補の遡行窓 [pred, pred+walk] 内にある R/G 候補は同じ休憩の
    # 「再開側の影」なので S ノードに統合する (pool2 GT1011 の競合対策)
    s_nodes = [n for n in nodes if n['kind'] == 'S']
    out = []
    for n in nodes:
        if n['kind'] in ('R', 'G'):
            host = [s for s in s_nodes
                    if s['pred'] - 5 <= n['pred'] <= s['pred'] + (s.get('walk') or 0) + 10]
            if host:
                h = host[0]
                h['base_ev'] = max(h['base_ev'], n['base_ev'])
                h['members'].append(round(n['pred']))
                continue
        out.append(n)
    out.sort(key=lambda n: n['pred'])
    return out


def swap_term(c, w_swap):
    """swap が測れている候補 (前後とも slot が相異なる半面) でのみ効く。"""
    if w_swap == 0 or c.get('swap_score') is None:
        return 0.0
    hp, hq = c.get('half_pre'), c.get('half_post')
    if not hp or not hq or set(hp) != {0, 1} or set(hq) != {0, 1}:
        return 0.0
    conf = float(np.clip(c.get('swap_conf') or 0.0, 0, 1))
    if c.get('swap_source') != 'color':
        conf *= 0.5
    return w_swap * (c['swap_score'] - 0.5) * 2.0 * conf


# ---------- セグメント事前 ----------

def logp_cnt(n, edge):
    hi = 75 if edge else 65
    if n < 20:
        v = -1.2 * ((20 - n) / 6.0) ** 2
    elif n > hi:
        v = -1.2 * ((n - hi) / 30.0) ** 2
    else:
        v = 0.0
    return max(0.35 * v, -2.0) if edge else max(v, -5.0)


def logp_dur(d, edge):
    if edge:
        return -0.8 * ((d - 1600) / 600.0) ** 2 if d > 1600 else 0.0
    if d < 280:
        return -1.2 * ((280 - d) / 110.0) ** 2
    if d > 1250:
        return -1.2 * ((d - 1250) / 450.0) ** 2
    return 0.0


# ---------- ペア状態 DP ----------

def swap_valid(node):
    hp, hq = node.get('half_pre'), node.get('half_post')
    return bool(hp and hq and set(hp) == {0, 1} and set(hq) == {0, 1}
                and node.get('swap_score') is not None)


def feasible(node, n, LS):
    """v12 の分岐条件を「直前境界からの本数」に対する実行可能性として使う。
    カスケードとの違い: 棄却ではなく候補集合の制約として全局で効く。
    追加: 再同定でコートチェンジが確認できた候補 (swap=1.0, 測定有効) は
    本数下限を 18 に緩和する (GT1765 のように本数が僅差で落ちる真境界対策)。"""
    if node['kind'] in ('R', 'G'):
        if n >= 30 or ((node.get('prev3') or 0.0) >= LS and n >= 20):
            return True
        return swap_valid(node) and node['swap_score'] >= 1.0 and n >= 18
    return n >= 18 and (node.get('walk') or 0.0) >= 8 and \
        (node.get('land_dur') or 0.0) < 0.6 * LS


def solve(data, nodes, lam, w_swap, w_int, gate_alpha=1.0, hybrid=False):
    rallies = data['rallies']
    starts = np.array([r[0] for r in rallies])
    dur = data['dur']
    times = [0.0] + [c['pred'] for c in nodes] + [dur + 1.0]
    N = len(times)
    m = N - 2
    # cnt[i][j], seg[i][j] を前計算
    cnt = np.zeros((N, N), dtype=int)
    for i in range(N):
        for j in range(i + 1, N):
            cnt[i, j] = int(((starts >= times[i]) & (starts < times[j])).sum())
    seg = np.full((N, N), None, dtype=object)
    for i in range(N):
        for j in range(i + 1, N):
            n, d = cnt[i, j], times[j] - times[i]
            edge = (i == 0) or (j == N - 1)
            if not edge and (n < 5 or d < 75):
                continue
            if edge and n < 2 and d > 200:
                continue
            seg[i, j] = logp_cnt(n, edge) + logp_dur(d, edge)
    ev = np.zeros(N)
    for j in range(1, N - 1):
        ev[j] = nodes[j - 1]['base_ev'] + swap_term(nodes[j - 1], w_swap) - lam

    def gate_term(n):
        return gate_alpha * float(np.clip((n - 14) / 16.0, -1, 1))

    def int_pen(a, b):
        if w_int == 0 or a < 7 or b < 7 or not (20 <= a + b <= 60):
            return 0.0
        r = a / (a + b)
        if not (0.32 <= r <= 0.68):
            return 0.0
        return -w_int * max(0.0, 1.0 - abs(r - 0.5) / 0.18)

    NEG = -1e18
    # 状態 (i, j): 境界列が ...i, j で終わる最良スコア (j までのセグメント含む)
    best = {}
    par = {}
    for j in range(1, N):
        if seg[0, j] is not None:
            if hybrid and j <= m and not feasible(nodes[j - 1], cnt[0, j], data['LS']):
                continue
            best[(0, j)] = seg[0, j] + ev[j]
            par[(0, j)] = None
    for j in range(1, N - 1):
        for i in range(j):
            if (i, j) not in best:
                continue
            for k in range(j + 1, N):
                if seg[j, k] is None:
                    continue
                if hybrid and k <= m and not feasible(nodes[k - 1], cnt[j, k], data['LS']):
                    continue
                val = (best[(i, j)] + seg[j, k] + ev[k] + gate_term(cnt[j, k])
                       + int_pen(cnt[i, j], cnt[j, k]))
                if val > best.get((j, k), NEG):
                    best[(j, k)] = val
                    par[(j, k)] = (i, j)
    # 終端: 最後の境界 j (または境界なし)
    cands_end = [(v, s) for s, v in best.items() if s[1] == N - 1]
    empty = seg[0, N - 1] - 6.0 if seg[0, N - 1] is not None else NEG
    if not cands_end or empty > max(v for v, s in cands_end):
        return [], float(empty)
    (score, state) = max(cands_end, key=lambda x: x[0])
    path = []
    s = state
    while s is not None:
        i, j = s
        if 1 <= j <= m:
            path.append(nodes[j - 1])
        s = par[s]
    path.reverse()
    return path, float(score)


def run_config(lam, w_swap, w_int, use_G, gate_alpha=1.0, hybrid=False, verbose=False):
    tot_tp = tot_fp = 0
    per = {}
    for name in ('pool2', 'hillerod', 'gltc'):
        data = load(name)
        nodes = merge_nodes(data, use_G=use_G)
        path, score = solve(data, nodes, lam, w_swap, w_int, gate_alpha, hybrid)
        preds = [(c['pred'], None, f"DP[{c['kind']} ev{c['base_ev']:.2f} swap{c.get('swap_score')} "
                                   f"members{c['members']}]") for c in path]
        tp, fps, hit, prec, rec = evaluate(preds, data['gt'])
        rows = []
        for b in data['gt']:
            if b in hit:
                t, reason = hit[b]
                rows.append({'gt': b, 'pred': t, 'err': t - b, 'ok': True, 'reason': reason})
            else:
                rows.append({'gt': b, 'pred': None, 'err': None, 'ok': False, 'reason': None})
        for t, reason in fps:
            rows.append({'gt': None, 'pred': t, 'err': None, 'ok': False, 'reason': reason})
        per[name] = {'precision': prec, 'recall': rec, 'tp': tp, 'fp': len(fps),
                     'preds': [{'t': t, 'reason': r} for t, g, r in preds],
                     'gt': data['gt'], 'rows': rows, 'score': score}
        tot_tp += tp; tot_fp += len(fps)
        if verbose:
            print(f"== {name}: P{prec:.2f}/R{rec:.2f} score {score:.1f}")
            for r in rows:
                if r['gt'] is not None and r['ok']:
                    print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} (誤差 {r['err']:+.0f}s) [{r['reason']}]")
                elif r['gt'] is not None:
                    print(f"  GT {r['gt']:5d} ✗ 見逃し")
                else:
                    print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    prec = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
    rec = tot_tp / 9
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {'lam': lam, 'w_swap': w_swap, 'w_int': w_int, 'use_G': use_G,
            'gate_alpha': gate_alpha, 'hybrid': hybrid,
            'precision': prec, 'recall': rec, 'f1': f1,
            'tp': tot_tp, 'fp': tot_fp, 'per': per}


if __name__ == '__main__':
    results = []
    grids = []
    for lam, w_swap, w_int, ug in itertools.product(
            [0.3, 0.6, 1.0, 1.5], [0.0, 1.5, 3.0], [0.0, 1.5], [True, False]):
        grids.append((lam, w_swap, w_int, ug, 1.0, False))   # 純粋 DP (軟らかい事前)
        grids.append((lam, w_swap, w_int, ug, 0.0, True))    # ハイブリッド (v12 実行可能性 + DP)
    for lam, w_swap, w_int, ug, ga, hy in grids:
        r = run_config(lam, w_swap, w_int, ug, ga, hy)
        results.append(r)
        print(f"lam={lam} wswap={w_swap} wint={w_int} G={ug} gate={ga} hybrid={hy}: "
              f"P{r['precision']:.2f}/R{r['recall']:.2f} F1 {r['f1']:.2f} (TP{r['tp']}/FP{r['fp']}) "
              f"pool2 {r['per']['pool2']['precision']:.2f}/{r['per']['pool2']['recall']:.2f} "
              f"hillerod {r['per']['hillerod']['precision']:.2f}/{r['per']['hillerod']['recall']:.2f} "
              f"gltc {r['per']['gltc']['precision']:.2f}/{r['per']['gltc']['recall']:.2f}")
    results.sort(key=lambda r: (r['f1'], r['precision']), reverse=True)
    print('\nTOP5:')
    for r in results[:5]:
        print(' ', {k: r[k] for k in ('lam', 'w_swap', 'w_int', 'use_G', 'gate_alpha',
                                      'hybrid', 'precision', 'recall', 'f1', 'tp', 'fp')})
    (OUT / 'grid_v14.json').write_text(json.dumps(
        [{k: v for k, v in r.items() if k != 'per'} | {'per': {
            n: {kk: vv for kk, vv in p.items() if kk != 'rows'} for n, p in r['per'].items()}}
         for r in results], ensure_ascii=False, indent=1))
    b = results[0]
    out = run_config(b['lam'], b['w_swap'], b['w_int'], b['use_G'],
                     b['gate_alpha'], b['hybrid'], verbose=True)
    (OUT / 'best_v14.json').write_text(json.dumps(
        {k: v for k, v in out.items()}, ensure_ascii=False, indent=1, default=str))
    print('saved runs/v14/best_v14.json')
