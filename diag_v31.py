#!/usr/bin/env python3
"""v31 診断: dutch1 の候補レベル検査 + 選択器の反実仮想。

Part A: runs/v27/dutch1_cands.json (選択器への入力そのもの) を使い、
  GT 付近 ±30s の候補と 11点インターバル等の偽候補の特徴量を並べる。
Part B: 凍結 pipeline_v30.select にパラメータ override を与えて
  反実仮想を実測する (パイプライン本体は一切変更しない)。
  (a) turn_match 下限 0.65 -> 0.3
  (b) contra_thr 0.12 -> 0.08 (solo 発動)
  (c) under_thr 0.99 -> 0.5 (under60 トリガで solo 発動)
  (d) struct_on + struct_d_min 0.0 (同一性不使用の構造経路を dutch1 で解放)
  (e) (b)+(a) / (c)+(a) の併用
Part C: (b)(c)(e) を開発13動画にも適用し誤発火を測る。
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

GT = [1249, 2458, 3487, 4300, 5491, 6391, 7858, 8785]
INTERVALS = [(700, 760), (1730, 1830), (3100, 3200), (3880, 3960),
             (5110, 5200), (6010, 6100), (7240, 7330), (8380, 8470)]
WARMUPS = [(2458, 2865), (4300, 4705), (6391, 6880), (8785, 9290)]


def feat(c):
    mg = c
    return dict(kind=c['kind'], pred=round(c['pred'], 1),
                turn=c['turnover'], swapC=c['swap_cluster'],
                n=c['n_matched'], sig=c['swap_sig'],
                gap=round(c['gap_len'], 0),
                cnt_gt=c['cnt_since_gt'],
                li_turn=c['li_turnover'], li_swapC=c['li_swap_cluster'],
                li_n=c['li_n_matched'], li_sig=c['li_swap_sig'],
                fb_frac=c['fb_swap_frac'], fb_turn=c['fb_turn'],
                fb_n=c['fb_n_match'])


def part_a():
    cj = json.loads((ROOT / 'runs/v27/dutch1_cands.json').read_text())
    cands = cj['candidates']
    print(f"== Part A: v27 cands {len(cands)}件 (dur {cj['dur']:.0f}s)")
    print("-- GT 付近 ±30s の候補 --")
    for g in GT:
        near = [c for c in cands if abs(c['pred'] - g) <= 30]
        print(f"GT{g}: {len(near)}件")
        for c in sorted(near, key=lambda c: c['pred']):
            print('   ', json.dumps(feat(c), ensure_ascii=False))
    print("-- 11点インターバル内の候補 --")
    for a, b in INTERVALS:
        inside = [c for c in cands if a <= c['pred'] <= b]
        print(f"interval {a}-{b}: {len(inside)}件")
        for c in sorted(inside, key=lambda c: c['pred']):
            print('   ', json.dumps(feat(c), ensure_ascii=False))
    print("-- 試合間ウォームアップ内の候補 (gap>=25 のみ) --")
    for a, b in WARMUPS:
        inside = [c for c in cands if a <= c['pred'] <= b and c['gap_len'] >= 25]
        print(f"warmup {a}-{b}: {len(inside)}件")
        for c in sorted(inside, key=lambda c: c['pred']):
            print('   ', json.dumps(feat(c), ensure_ascii=False))
    print("-- GT1249 付近の候補密集度 (1150-1350) --")
    near = [c for c in cands if 1150 <= c['pred'] <= 1350]
    for c in sorted(near, key=lambda c: c['pred']):
        print('   ', json.dumps(feat(c), ensure_ascii=False))


def run_cf(name, overrides, videos, tag):
    import pipeline_v30 as P30
    p = dict(P30.P30F, **overrides)
    res = []
    for v in videos:
        r = P30.select(v, dict(p), verbose=False)
        res.append(r)
    tp = sum(r['tp'] for r in res)
    fp = sum(r['fp'] for r in res)
    ngt = sum(len(r['gt']) for r in res)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / ngt if ngt else 0.0
    print(f"[{tag}] {name}: P {prec:.2f} / R {rec:.2f} "
          f"(TP{tp}/FP{fp}, GT{ngt})")
    for r in res:
        hits = {row['gt']: row for row in r['rows'] if row['gt'] is not None}
        miss = [g for g in r['gt'] if not hits[g]['ok']]
        fps = [row for row in r['rows'] if row['gt'] is None]
        print(f"   {r['video']}: TP{r['tp']}/FP{r['fp']} "
              f"miss={miss} fps={[round(f['pred'],1) for f in fps]} "
              f"type={r['vtype']} contra={r['contra']:.2f} "
              f"under60={r['under60']:.2f} solo={r['solo_active']} "
              f"H={r['identity_health']:.3f} li={r['li_level']}")
        for row in r['rows']:
            if row['gt'] is not None and row['ok']:
                print(f"      GT{row['gt']} <- {row['pred']:.1f} "
                      f"[{row['reason'][:110]}]")
            if row['gt'] is None:
                print(f"      FP {row['pred']:.1f} [{row['reason'][:110]}]")
    return dict(tag=tag, overrides={k: str(v) for k, v in overrides.items()},
                results=[{k: r[k] for k in
                          ('video', 'tp', 'fp', 'precision', 'recall',
                           'vtype', 'contra', 'under60', 'solo_active',
                           'identity_health', 'li_level', 'preds', 'gt')}
                         for r in res],
                combined=dict(tp=tp, fp=fp, prec=prec, rec=rec, ngt=ngt))


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    out = {}
    if which in ('all', 'a'):
        part_a()
    if which in ('all', 'b'):
        import pipeline_v30 as P30
        dev13 = list(P30.VIDEOS)
        print("== Part B: dutch1 反実仮想 (選択器は凍結・override のみ) ==")
        cfs = [
            ('baseline P30F', {}),
            ('(a) turn_match 0.3', dict(turn_match=0.3, turn_match_after=0.3)),
            ('(a2) turn_match 0.3 + turn_long_min 0.3',
             dict(turn_match=0.3, turn_match_after=0.3, turn_long_min=0.3)),
            ('(b) contra_thr 0.08', dict(contra_thr=0.08)),
            ('(c) under_thr 0.5', dict(under_thr=0.5)),
            ('(d) struct_on d_min 0', dict(struct_on=True, struct_d_min=0.0)),
            ('(b+a) contra 0.08 + turn 0.3',
             dict(contra_thr=0.08, turn_match=0.3, turn_match_after=0.3)),
            ('(c+a) under 0.5 + turn 0.3',
             dict(under_thr=0.5, turn_match=0.3, turn_match_after=0.3)),
            ('(b+d) contra 0.08 + struct',
             dict(contra_thr=0.08, struct_on=True, struct_d_min=0.0)),
            ('(c+d) under 0.5 + struct',
             dict(under_thr=0.5, struct_on=True, struct_d_min=0.0)),
        ]
        for tag, ov in cfs:
            out[tag] = run_cf('dutch1', ov, ['dutch1'], tag)
        print("== Part C: (b)(c)(e) を開発13動画に適用 (誤発火チェック) ==")
        for tag, ov in [('(b) contra 0.08', dict(contra_thr=0.08)),
                        ('(c) under 0.5', dict(under_thr=0.5)),
                        ('(b+a) contra 0.08 + turn 0.3',
                         dict(contra_thr=0.08, turn_match=0.3,
                              turn_match_after=0.3)),
                        ('(c+a) under 0.5 + turn 0.3',
                         dict(under_thr=0.5, turn_match=0.3,
                              turn_match_after=0.3)),
                        ('(c+d) under 0.5 + struct',
                         dict(under_thr=0.5, struct_on=True,
                              struct_d_min=0.0))]:
            out['dev13 ' + tag] = run_cf('dev13', ov, dev13, 'dev13 ' + tag)
        (ROOT / 'runs/v31').mkdir(parents=True, exist_ok=True)
        (ROOT / 'runs/v31/counterfactuals_v31.json').write_text(
            json.dumps(out, ensure_ascii=False, indent=1))
        print('saved runs/v31/counterfactuals_v31.json')
