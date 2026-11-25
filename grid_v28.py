#!/usr/bin/env python3
"""v28 グリッド: 11動画 (全て開発データ、GT59) で v28 機構の
組み合わせを評価する。土台は P27F (v28 スイッチ全 OFF で再現)。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v28 as P28

BASE = dict(P28.P27F)  # v28 スイッチは P27 既定で全 OFF

CONFIGS = {
    'ctrl': {},
    'ctx_prior': {'j_ctx_mode': 'prior'},
    'ctx_prior_acc50': {'j_ctx_mode': 'prior_acc', 'j_ctx_pre_min': 50},
    'ctx_prior_acc40': {'j_ctx_mode': 'prior_acc', 'j_ctx_pre_min': 40},
    'ctx_acc50': {'j_ctx_mode': 'acc', 'j_ctx_pre_min': 50},
    'ctx_acc40': {'j_ctx_mode': 'acc', 'j_ctx_pre_min': 40},
    'ctx_acc60': {'j_ctx_mode': 'acc', 'j_ctx_pre_min': 60},
    'gap340': {'swapA_gap_hi': 340.0},
    'gap360': {'swapA_gap_hi': 360.0},
    'gap380': {'swapA_gap_hi': 380.0},
    'neg01': {'match_neg_thr': 0.1},
    'neg02': {'match_neg_thr': 0.2},
    'pos_joint': {'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.4},
    'pos_joint_cold': {'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.4,
                       'cold_pos': True},
    'pos_joint03': {'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.3},
    'pos_joint05': {'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.5},
    'cold_only': {'cold_pos': True, 'j_ctx_on_min': 0.4},
    'combo_prior_gap360_neg01': {
        'j_ctx_mode': 'prior', 'swapA_gap_hi': 360.0,
        'match_neg_thr': 0.1},
    'combo_acc50_gap360_neg01': {
        'j_ctx_mode': 'acc', 'j_ctx_pre_min': 50,
        'swapA_gap_hi': 360.0, 'match_neg_thr': 0.1},
    'combo_pos_gap360_neg01': {
        'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.4, 'cold_pos': True,
        'swapA_gap_hi': 360.0, 'match_neg_thr': 0.1},
    'combo_final': {
        'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.5, 'cold_pos': True,
        'cold_post_min': 20, 'swapA_gap_hi': 360.0,
        'match_neg_thr': 0.1, 'swapA_sb2': True, 'swapA_sb2_q': 0.6},
    'combo2_pos05': {
        'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.5, 'cold_pos': True,
        'swapA_gap_hi': 360.0, 'match_neg_thr': 0.1},
    'combo3_pos05_swapneg': {
        'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.5, 'cold_pos': True,
        'cold_swap_neg': True,
        'swapA_gap_hi': 360.0, 'match_neg_thr': 0.1},
    'pos_joint05_cold': {'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.5,
                         'cold_pos': True},
    'combo_pos_gap340_neg02': {
        'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.4, 'cold_pos': True,
        'swapA_gap_hi': 340.0, 'match_neg_thr': 0.2},
    'combo_pos_gap380_neg01': {
        'j_ctx_mode': 'pos', 'j_ctx_on_min': 0.4, 'cold_pos': True,
        'swapA_gap_hi': 380.0, 'match_neg_thr': 0.1},
}


def main():
    names = sys.argv[1:] or list(CONFIGS)
    out = {}
    for tag in names:
        p = dict(BASE, **CONFIGS[tag])
        res, (tp, fp, prec, rec) = P28.run(tag, p=p, verbose=False,
                                           save=False)
        per = {r['video']: (r['tp'], r['fp']) for r in res}
        out[tag] = dict(tp=tp, fp=fp, precision=prec, recall=rec,
                        per=per)
        print(f"[{tag}] P {prec:.3f} / R {rec:.3f} (TP{tp}/FP{fp})")
        for v, (t, f) in per.items():
            print(f"    {v:9s} TP{t} FP{f}")
    (ROOT / 'runs' / 'v28' / 'grid_v28.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print('saved runs/v28/grid_v28.json')


if __name__ == '__main__':
    main()
