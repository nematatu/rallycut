#!/usr/bin/env python3
"""v27 グリッド: runs/v27 候補に対し、joint veto と sb_mode の
組合せを10動画で評価する。"""
import sys, json
from pathlib import Path
sys.path.insert(0, '.')
import pipeline_v27 as P27M

VIDEOS = P27M.VIDEOS  # 10動画 (court3d2 含む)
CONFIGS = {
    'ctrl':      dict(j_id_veto='off', sb_mode='v26'),
    'zero':      dict(j_id_veto='zero', sb_mode='v26'),
    'lineg0.0':  dict(j_id_veto='lineg', j_veto_swap_max=0.0, sb_mode='v26'),
    'lineg0.25': dict(j_id_veto='lineg', j_veto_swap_max=0.25, sb_mode='v26'),
    'lineg0.5':  dict(j_id_veto='lineg', j_veto_swap_max=0.5, sb_mode='v26'),
    'strict':    dict(j_id_veto='off', sb_mode='strict'),
    'both0.25':  dict(j_id_veto='lineg', j_veto_swap_max=0.25, sb_mode='strict'),
    'both0.5':   dict(j_id_veto='lineg', j_veto_swap_max=0.5, sb_mode='strict'),
}

def main():
    only = sys.argv[1:] or list(CONFIGS)
    out = {}
    for tag in only:
        p = dict(P27M.P27BASE, **CONFIGS[tag])
        res = [P27M.select(n, p, verbose=False) for n in VIDEOS]
        tp = sum(r['tp'] for r in res)
        fp = sum(r['fp'] for r in res)
        ngt = sum(len(r['gt']) for r in res)
        prec = tp / (tp + fp) if tp + fp else 0.0
        per = {r['video']: (r['tp'], r['fp']) for r in res}
        out[tag] = dict(tp=tp, fp=fp, prec=prec, rec=tp / ngt, per=per)
        print(f"[{tag}] P {prec:.2f} / R {tp/ngt:.2f} (TP{tp}/FP{fp}, GT{ngt})")
        for n, (t, f) in per.items():
            print(f"    {n}: TP{t} FP{f}")
    Path('runs/v27/grid_v27.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print('saved runs/v27/grid_v27.json')

if __name__ == '__main__':
    main()
