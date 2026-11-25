#!/usr/bin/env python3
"""v27 診断: court3d2 で li_swap が None になる条件の特定。
候補ごとに li_features の失敗段を再現する:
 A: pre/post アンカーなし  B: spre/spost 空 (状態なし)
 C: pairs 空 (corr>=0.5 の対応なし)  D: 正常
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

def classify(c):
    if c.get('li_seg_pre', -1) < 0 and c.get('li_seg_post', -1) < 0 \
            and c.get('li_n_pre', 0) == 0 and c.get('li_n_post', 0) == 0:
        return 'A/B?'  # アンカー無し or 区間なし (区別は下で)
    if c.get('li_n_pre', 0) == 0 or c.get('li_n_post', 0) == 0:
        return 'B:状態空'
    if c.get('li_n_matched', 0) == 0:
        return 'C:対応なし'
    return 'D:正常'

for name in ['court3d2', 'court4d2', 'court3', 'court2sf', 'court1',
             'irish', 'court4', 'pool2', 'hillerod', 'gltc']:
    cj = json.loads((ROOT / 'runs/v24_sg60' / f'{name}_cands.json').read_text())
    cs = cj['candidates']
    from collections import Counter
    cnt = Counter(classify(c) for c in cs)
    sg = json.loads((ROOT / 'runs/v24_sg60' / f'{name}_segments.json').read_text())
    empty_segs = [s['seg'] for s in sg['segments'] if not s['selected']]
    print(f"{name}: {dict(cnt)}  空区間 {empty_segs}")
    if name == 'court3d2':
        print("  区間詳細 (seg: span rallies tracklets clusters selected):")
        for s in sg['segments']:
            print(f"   seg{s['seg']}: {s['start']:.0f}-{s['end']:.0f} "
                  f"r{s['n_rallies']} trk{s['n_tracklets']} "
                  f"cl{s['n_clusters']} sel{len(s['selected'])}")
        print("  GT 近傍候補 (±120s):")
        for g in cj['gt']:
            near = [c for c in cs if abs(c['pred'] - g) <= 120]
            print(f"  GT{g}: {len(near)}件")
            for c in sorted(near, key=lambda c: c['pred']):
                print(f"    {c['kind']}@{c['pred']:.0f} (Δ{c['pred']-g:+.0f}) "
                      f"seg {c['li_seg_pre']}->{c['li_seg_post']} "
                      f"npre {c['li_n_pre']} npost {c['li_n_post']} "
                      f"nm {c['li_n_matched']} "
                      f"swap {None if c['li_swap_cluster'] is None else round(c['li_swap_cluster'],2)} "
                      f"turn {None if c['li_turnover'] is None else round(c['li_turnover'],2)} "
                      f"sig {c['li_swap_sig']} [{classify(c)}]")
