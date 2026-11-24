#!/usr/bin/env python3
"""v22 分析: 5動画のクラスタ特徴をダンプし、turnover / swap の
動画内分布と GT クラスタの位置を比較する。

選択器 (pipeline_v21) と同じ手順でクラスタを構築し (候補は
runs/v20/<name>_cands.json、mode=VJ)、rest も同じ定義で計算する。
GT ラベルは分析専用 (選択器は参照しない)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v20 as P20M
import pipeline_v21 as P21M
from pipeline_v21 import P21, build_clusters21, veto_value

OUT = ROOT / 'runs' / 'v22'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish', 'court1')


def dump(name):
    cj = json.loads((P20M.OUT / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    clusters = build_clusters21(P20M.filter_cands(cj['candidates'], 'VJ'), P21)
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
    rows = []
    for cl in clusters:
        mg = cl['maxgap']
        d = min((abs(cl['pred'] - g) for g in bounds), default=1e9)
        rows.append(dict(
            pred=round(float(cl['pred']), 1), j_only=bool(cl['j_only']),
            rep_kind=cl['rep']['kind'], n_mem=len(cl['members']),
            turn=mg['turnover'], gap_len=round(float(mg['gap_len']), 1),
            gap_end=round(float(mg['gap'][1]), 1),
            mg_swap=mg['swap_cluster'], mg_nm=mg['n_matched'],
            qual=(cl['qual']['swap_cluster'] if cl['qual'] else None),
            swapC_max=cl['swapC_max'], veto=veto_value(cl, P21),
            lull_mg=round(float(mg.get('lull_len', 0.0)), 1),
            lull_max=(round(float(cl['lull_max']), 1)
                      if cl['j_only'] else None),
            rest=cl['rest'],
            pre_n=len(mg['pre']), post_n=len(mg['post']),
            gt_dist=round(float(d), 1),
            label=('hit30' if d <= 30 else 'near90' if d <= 90 else '')))
    return dict(video=name, gt=list(bounds), LS=LS, dur=dur, clusters=rows)


def main():
    allrows = {}
    for name in VIDEOS:
        d = dump(name)
        allrows[name] = d
        cls = d['clusters']
        turns = np.array([c['turn'] for c in cls if c['turn'] is not None])
        gt_turns = [c['turn'] for c in cls if c['label'] == 'hit30']
        print(f"== {name}: clusters {len(cls)} (J {sum(c['j_only'] for c in cls)}), "
              f"GT {len(d['gt'])}")
        qs = [50, 75, 90, 95, 100]
        print('   turn pct ' + ' '.join(
            f"p{q}={np.percentile(turns, q):.2f}" for q in qs)
            + f"  mean={turns.mean():.2f}")
        print(f"   GT-cluster turns (hit30): "
              f"{[round(t, 2) if t is not None else None for t in gt_turns]}")
        near = [(c['pred'], c['turn'], c['label']) for c in cls
                if c['label'] == 'near90']
        print(f"   near90 (31-90s): {[(p, round(t, 2) if t is not None else None) for p, t, _ in near]}")
    (OUT / 'clusters_dump.json').write_text(
        json.dumps(allrows, ensure_ascii=False, indent=1))
    print('saved runs/v22/clusters_dump.json')


if __name__ == '__main__':
    main()
