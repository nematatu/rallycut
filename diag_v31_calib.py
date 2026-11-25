#!/usr/bin/env python3
"""較正ルールの実測: 登録 config (min_h/y2_min) と検出の百分位の突き合わせ。

run_split.py の本番デフォルトは min_h = h_p1 - 10、y2_min = y2_p1 - 13。
pool2 で min_h=19 / y2_min=131 を出し、登録 (55/110) との差で GT453 を
見逃した (Colab スモークテスト)。全14動画で p1/p2/p5/p10/p25 を実測し、
登録値を再現する百分位とオフセットを求める。
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from eval_v9 import load_chunks

REG = {
    'pool2': (55, 110, 'runs/v9/pool2_det_*.npz'),
    'hillerod': (38, 170, 'runs/v9/h2_det_*.npz'),
    'gltc': (25, 120, 'runs/v11/gltc_det_*.npz'),
    'irish': (35, 100, 'runs/v17/irish_det_*.npz'),
    'court1': (30, 35, 'runs/v21/court1_det_*.npz'),
    'court3': (28, 65, 'runs/v22/court3_det_*.npz'),
    'court2sf': (25, 35, 'runs/v23/court2sf_det_*.npz'),
    'court4': (22, 30, 'runs/v24/court4_det_*.npz'),
    'court4d2': (25, 35, 'runs/v25/court4d2_det_*.npz'),
    'court3d2': (22, 26, 'runs/v26/court3d2_det_*.npz'),
    'court5': (22, 27, 'runs/v27/court5_det_*.npz'),
    'court5d2': (22, 31, 'runs/v28/court5d2_det_*.npz'),
    'ptcourt4': (21, 113, 'runs/v29/ptcourt4_det_*.npz'),
    'dutch1': (30, 90, 'runs/v30/dutch1_det_*.npz'),
}
QS = (0.5, 1, 2, 5, 10, 25)


def pcts(name):
    det = load_chunks(REG[name][2])
    boxes, counts, times = det['boxes'], det['counts'], det['times']
    hs, y2s = [], []
    for i in range(len(times)):
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            if cf < 0.4:
                continue
            hs.append(y2 - y1)
            y2s.append(y2)
    hs, y2s = np.array(hs), np.array(y2s)
    return len(hs), {q: (float(np.percentile(hs, q)),
                         float(np.percentile(y2s, q))) for q in QS}


def main():
    rows = {}
    for name in REG:
        n, p = pcts(name)
        rows[name] = dict(n=n, p=p, reg=REG[name][:2])
        mh, y2 = REG[name][:2]
        print(f"{name:10s} n={n:7d} reg min_h={mh:3d} y2_min={y2:3d} | "
              + ' '.join(f"p{q}: h{p[q][0]:.0f}/y2{p[q][1]:.0f}"
                         for q in QS))
    # 各百分位について、登録値を再現する最適オフセットと残差を評価
    print('\n-- min_h = h_pq - off として登録値を最もよく再現する (pq, off) --')
    for q in QS:
        errs = []
        for name, r in rows.items():
            off = r['p'][q][0] - r['reg'][0]
            errs.append(off)
        errs = np.array(errs)
        # オフセットを中央値に固定したときの残差
        med = float(np.median(errs))
        resid = np.array([r['p'][q][0] - med - r['reg'][0]
                          for r in rows.values()])
        print(f"h p{q}: off中央値 {med:.0f} (範囲 {errs.min():.0f}..{errs.max():.0f}) "
              f"残差 mean|.|={np.abs(resid).mean():.1f} max|.|={np.abs(resid).max():.1f}")
    print('\n-- y2_min = y2_pq - off として登録値を最もよく再現する (pq, off) --')
    for q in QS:
        errs = np.array([r['p'][q][1] - r['reg'][1] for r in rows.values()])
        med = float(np.median(errs))
        resid = np.array([r['p'][q][1] - med - r['reg'][1]
                          for r in rows.values()])
        print(f"y2 p{q}: off中央値 {med:.0f} (範囲 {errs.min():.0f}..{errs.max():.0f}) "
              f"残差 mean|.|={np.abs(resid).mean():.1f} max|.|={np.abs(resid).max():.1f}")
    # 現行ルール (p1-10 / p1-13) の登録値との差
    print('\n-- 現行ルール (h_p1-10 / y2_p1-13) と登録値の差 --')
    for name, r in rows.items():
        mh = r['p'][1][0] - 10
        y2 = r['p'][1][1] - 13
        print(f"{name:10s} calib min_h={mh:.0f} (reg {r['reg'][0]}, 差 {mh - r['reg'][0]:+.0f}) "
              f"y2_min={y2:.0f} (reg {r['reg'][1]}, 差 {y2 - r['reg'][1]:+.0f})")
    (ROOT / 'runs/v31/calibration_v31.json').write_text(json.dumps(
        {k: dict(n=v['n'], reg=v['reg'],
                 p={str(q): [round(a, 1), round(b, 1)]
                    for q, (a, b) in v['p'].items()})
         for k, v in rows.items()}, ensure_ascii=False, indent=1))
    print('saved runs/v31/calibration_v31.json')


if __name__ == '__main__':
    main()
