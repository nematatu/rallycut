#!/usr/bin/env python3
"""v25 グリッド: ゲート段階化 (二段 qual) / pred メンバー寄せ /
tail 経路の組合せを8動画 (GT38) で測る。"""
import sys, json, itertools
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v25 as P25M

WATCH = {
    'court4_593': ('court4', 593), 'court4_3381': ('court4', 3381),
    'court3_1468': ('court3', 1468), 'court1_1418': ('court1', 1418),
    'court1_4894': ('court1', 4894),
}


def summarize(res):
    by = {r['video']: r for r in res}
    out = {}
    for k, (v, g) in WATCH.items():
        row = next((r for r in by[v]['rows'] if r['gt'] == g), None)
        out[k] = (f"pred{row['pred']:.0f}" if row and row['ok']
                  else ('FP@' + f"{row['pred']:.0f}" if row and row['pred']
                        else 'FN'))
    return out


def run_cfg(tag, over):
    res, (tp, fp, prec, rec) = P25M.run(tag, p=over, verbose=False,
                                        save=False)
    per = ' '.join(f"{r['video']}:{r['tp']}/{r['fp']}" for r in res)
    w = summarize(res)
    print(f"[{tag}] P {prec:.2f} R {rec:.2f} TP{tp}/FP{fp} | {per}")
    print(f"    watch: " + ' '.join(f"{k}={v}" for k, v in w.items()))
    return res, (tp, fp, prec, rec)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'r2'
    results = {}
    if which == 'r2':
        # 二段 qual の mid 帯 + pred 寄せ (tail OFF)
        for hi, mts, mts_ns, routes, pm in itertools.product(
                (0.055, 0.06), (0.3, 0.35, 0.4), (0.55, 0.6, 0.65),
                ('A', 'ABM'), ('cluster', 'member')):
            tag = (f"r2_hi{hi}_mts{mts}_ns{mts_ns}_{routes}_{pm}")
            over = dict(li_gate_mode='tiered', li_health_hi=hi,
                        li_mid_turn_swap_min=mts,
                        li_mid_turn_swap_min_ns=mts_ns,
                        li_mid_routes=routes,
                        tail_on=False, li_pred_mode=pm)
            results[tag] = run_cfg(tag, over)
    elif which == 'r3':
        # tail の分離軸グリッド (土台は引数の JSON: [hi, mts, mts_ns, routes])
        hi, mts, mts_ns, routes = json.loads(sys.argv[2])
        for gm, fbp, pre, na in itertools.product(
                (90.0, 120.0), (0, 20), (1, 2), (None, 5)):
            tag = f"r3_gm{gm:.0f}_fb{fbp}_pre{pre}_na{na}"
            over = dict(li_gate_mode='tiered', li_health_hi=hi,
                        li_mid_turn_swap_min=mts,
                        li_mid_turn_swap_min_ns=mts_ns,
                        li_mid_routes=routes,
                        tail_on=True, tail_gap_min=gm,
                        tail_fbpost_max=fbp, tail_pre_min=pre,
                        tail_n_after_max=na, li_pred_mode='member')
            results[tag] = run_cfg(tag, over)
    elif which == 'r4':
        for over in json.loads(sys.argv[2]):
            tag = over.pop('tag')
            results[tag] = run_cfg(tag, over)
    (ROOT / 'runs' / 'v25').mkdir(parents=True, exist_ok=True)
    (ROOT / 'runs' / 'v25' / f'grid_v25_{which}.json').write_text(
        json.dumps({k: v[1] for k, v in results.items()}, indent=1))
