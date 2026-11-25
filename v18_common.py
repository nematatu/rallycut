#!/usr/bin/env python3
"""v18 共通: 4動画 (pool2/hillerod/gltc/irish) の登録注入と、
全クラスタへの検出ラベル付け (ベクトル化)。

irish の CFG 幾何は runs/v17/irish_config.json (v17 で実測登録した
動画固有の幾何パラメータ。判定パラメータではない)。
BANDS は GT evidence からの休憩帯転記で、L1 健全性集計にのみ使う。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

VIDEOS_ALL = ('pool2', 'hillerod', 'gltc', 'irish')
TOTAL_GT = 15  # pool2 2 + hillerod 4 + gltc 3 + irish 6


def inject():
    import pipeline_v9
    if 'gltc' not in pipeline_v9.CFG:
        pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25,
                                       y2_min=120, y2_max=360,
                                       gt='gt/ground_truth_v11.json')
    cj = json.loads((ROOT / 'runs/v17/irish_config.json').read_text())
    pipeline_v9.CFG['irish'] = dict(det='runs/v17/irish_det_*.npz',
                                    min_h=cj['min_h'], y2_min=cj['y2_min'],
                                    y2_max=cj['y2_max'],
                                    gt='gt/ground_truth_v17.json')
    import v15_identity
    v15_identity.VIDEOS['irish'] = 'testdata/irish_v17.mp4'
    import v15_assign
    v15_assign.BANDS['irish'] = [tuple(b) for b in cj['bands']]
    return cj


def load_clusters(name):
    cj = json.loads((ROOT / 'runs/v15' / f'{name}_clusters.json').read_text())
    cents = {int(k): np.array(v, np.float32) for k, v in cj['cents'].items()}
    stats = {s['id']: s for s in cj['clusters']}
    return cj, cents, stats


def _zcorr(F, C):
    """F (n,D), C (m,D) の行間ピアソン相関 (m,n)。"""
    Fz = F - F.mean(axis=1, keepdims=True)
    Cz = C - C.mean(axis=1, keepdims=True)
    Fn = np.sqrt((Fz * Fz).sum(axis=1))
    Cn = np.sqrt((Cz * Cz).sum(axis=1))
    denom = np.maximum(np.outer(Cn, Fn), 1e-12)
    return (Cz @ Fz.T) / denom


def label_detections(name, cents):
    """load_candidates の各検出に最良クラスタ (corr>=0.5) のラベルを付ける。
    戻り値: times, cands, labels (T x maxcand, -1=なし), dt。
    v15_assign / v16_l1 のラベル付けと同一規則 (最良相関 >= 0.5)。"""
    from v15_identity import load_candidates
    times, cands = load_candidates(name)
    ids = sorted(cents.keys())
    C = np.stack([cents[i] for i in ids]).astype(np.float64)
    maxc = max((len(l) for l in cands), default=0)
    labels = np.full((len(times), maxc), -1, np.int32)
    for i, lst in enumerate(cands):
        if not lst:
            continue
        F = np.stack([c['feat'] for c in lst]).astype(np.float64)
        R = _zcorr(F, C)  # (ncluster, ncand)
        best = R.argmax(axis=0)
        for j in range(len(lst)):
            if R[best[j], j] >= 0.5:
                labels[i, j] = ids[best[j]]
    dt = float(np.median(np.diff(times)))
    return times, cands, labels, dt


def presence_frames(labels, ids):
    """クラスタ id -> ラベルされた検出が存在するフレーム index の集合。"""
    out = {}
    for cid in ids:
        out[cid] = set(np.where((labels == cid).any(axis=1))[0].tolist())
    return out
