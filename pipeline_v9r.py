#!/usr/bin/env python3
"""v9r: Layer1 (v9 方式B) + 改修 Layer2/3。
改修の原理 (動画ごとの調整なし・共通パラメータ):
 - 休憩は「短い疑似ラリー (<3秒) を挟んで分断される」ことが多いので、
   ギャップを疑似ラリー越しに連結した「静穏スパン」を候補にする
 - 候補条件: スパン >= 20秒 かつ スパン内のラリー被覆率 <= 25%
 - 受理条件: 直前境界からのラリー本数 >= 26 (1ゲームは実ポイント37前後、
   11点インターバルは約22ポイントの位置に来るため、その上)
   かつ 組成変化 (v8 の gap_comp_distance) >= 0.10 (コートチェンジ/退場)
 - 長いスパン (>=90秒) は本数 >= 18 でも受理 (試合間の長い休憩)
境界時刻はスパン開始 (= 最終ラリー終了)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v9 import track_players, speed_series, rallies_burst
from segment_v8 import gap_comp_distance, evaluate
from eval_v9 import load_chunks
from pipeline_v9 import CFG, L1

P = dict(span_min=20.0, cover_max=0.25, pseudo_max=3.0,
         cnt_min=26, cnt_long=18, span_long=90.0, comp_min=0.10)

def quiet_spans(rallies):
    """ギャップ列を、短いラリー (pseudo) 越しに連結したスパン候補を返す。"""
    spans = []
    cur = None
    for i in range(len(rallies) - 1):
        gs, ge = rallies[i][1], rallies[i + 1][0]
        nxt = rallies[i + 1]
        nxt_dur = nxt[1] - nxt[0]
        if cur is None:
            cur = {'start': gs, 'end': ge, 'rally_in': 0.0, 'last_rally_end': gs}
        else:
            # cur.end から gs の間にあるラリー (前のイテレーションの nxt) の長さ
            cur['rally_in'] += (gs - cur['end'])
            cur['end'] = ge
        if nxt_dur >= P['pseudo_max']:
            spans.append(cur); cur = None
    if cur: spans.append(cur)
    out = []
    for s in spans:
        dur = s['end'] - s['start']
        if dur >= P['span_min'] and s['rally_in'] <= P['cover_max'] * dur:
            out.append(s)
    return out

def run(name):
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    sig = np.load(ROOT / cfg['sig'])
    ct, cv = sig['comp_times'], sig['comp_vecs']
    spans = quiet_spans(rallies)
    # 受理した境界を基準に本数を数え直しながら判定する
    preds = []
    last_t = float(times[0])
    for s in spans:
        cnt = sum(1 for r in rallies if last_t <= r[0] < s['start'])
        comp = gap_comp_distance(s['start'], s['end'], ct, cv)
        dur = s['end'] - s['start']
        ok = (comp is not None and comp >= P['comp_min'] and
              (cnt >= P['cnt_min'] or (dur >= P['span_long'] and cnt >= P['cnt_long'])))
        if ok:
            preds.append((s['start'], s, f"静穏スパン {dur:.0f}s 本数{cnt} 組成{comp:.2f}"))
            last_t = s['end']
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = gt['boundaries_game_end']
    tp, fps, hit, prec, rec = evaluate([(t, g, r) for t, g, r in preds], bounds)
    print(f"=== v9r {name}: 予測 {len(preds)} TP {tp} FP {len(fps)} precision {prec:.2f} recall {rec:.2f}")
    rows = []
    for b in bounds:
        if b in hit:
            t, reason = hit[b]
            print(f"  GT {b:5d} ✓ 予測 {t:7.1f} (誤差 {t-b:+.0f}s) [{reason}]")
            rows.append({'gt': b, 'pred': t, 'err': t - b, 'ok': True, 'reason': reason})
        else:
            print(f"  GT {b:5d} ✗ 見逃し")
            rows.append({'gt': b, 'pred': None, 'err': None, 'ok': False, 'reason': None})
    for t, reason in fps:
        print(f"  予測 {t:7.1f} ✗ 誤検出 [{reason}]")
        rows.append({'gt': None, 'pred': t, 'err': None, 'ok': False, 'reason': reason})
    print('候補スパン一覧 (受理=○):')
    last_t = float(times[0])
    acc_starts = {t for t, _, _ in preds}
    for s in spans:
        cnt = sum(1 for r in rallies if last_t <= r[0] < s['start'])
        comp = gap_comp_distance(s['start'], s['end'], ct, cv)
        mark = '○' if s['start'] in acc_starts else '×'
        print(f"  {mark} span {s['start']:7.1f}-{s['end']:7.1f} ({s['end']-s['start']:5.1f}s) 本数 {cnt} 組成 {comp if comp is None else round(comp,3)}")
        if s['start'] in acc_starts: last_t = s['end']
    out = {'video': name, 'params': P, 'L1': L1, 'n_rallies': len(rallies),
           'preds': [{'t': t, 'reason': r} for t, g, r in preds],
           'gt': list(bounds), 'tp': tp, 'fp': len(fps),
           'precision': prec, 'recall': rec, 'rows': rows}
    (ROOT / f'runs/v9/{name}_v9r.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f'saved runs/v9/{name}_v9r.json')
    return out

if __name__ == '__main__':
    run(sys.argv[1])
