#!/usr/bin/env python3
"""v34 診断2: mot34 ラリー列の構造測定 (選択器に通す前の段階)。

- GT 区間別ラリー本数 (base / F / motA / motB)
- break zone へのラリー侵入 (本数と重なり秒数): 休憩の橋渡し量
- dutch1 は GT 検証済みの試合間ブレーク帯 [試合終了, 次の初サーブ]
  への侵入も別途数える

出力: runs/v34/diag_struct_v34.json + コンソール表。
"""
import json
from pathlib import Path
import numpy as np

import v34_common as V34
import v33_common as V33

ROOT = Path(__file__).parent


def seg_counts(rallies, bounds, dur):
    edges = [0.0] + [float(b) for b in bounds] + [float(dur)]
    return [sum(1 for s, e in rallies if edges[i] <= s < edges[i + 1])
            for i in range(len(edges) - 1)]


def overlap(rallies, zs):
    n = 0; sec = 0.0
    for s, e in rallies:
        ov = sum(max(0.0, min(e, b) - max(s, a)) for a, b in zs)
        if ov > 0:
            n += 1; sec += ov
    return n, round(sec, 1)


def match_breaks(name):
    gt = json.loads((ROOT / 'gt' / V34.GT_FILE[name]).read_text())
    out = []
    for m in gt.get('matches') or []:
        if m.get('next_first_serve_sec') is not None and m.get('games'):
            end = m['games'][-1].get('end_sec')
            if end is not None:
                out.append((float(end) + 10.0,
                            float(m['next_first_serve_sec']) - 10.0))
    return out


def main():
    res = {}
    for name in V34.VIDEOS:
        cj = json.loads((ROOT / 'runs/v27' / f'{name}_cands.json')
                        .read_text())
        bounds, dur = cj['gt'], float(cj['dur'])
        base = V33.base_rallies(name, 16)
        fr = V33.f_rallies(name, 16)
        motA = V34.mot_rallies(name, V34.RULES['A'], 'A')
        motB = V34.mot_rallies(name, V34.RULES['B'], 'B')
        motfA = V34.motf_rallies(name, V34.RULES['A'], 'A')
        motfB = V34.motf_rallies(name, V34.RULES['B'], 'B')
        _, brk, _ = V34.zones(name)
        ent = dict(
            n=dict(base=len(base), F=len(fr), motA=len(motA),
                   motB=len(motB), motfA=len(motfA), motfB=len(motfB)),
            seg=dict(base=seg_counts(base, bounds, dur),
                     F=seg_counts(fr, bounds, dur),
                     motA=seg_counts(motA, bounds, dur),
                     motB=seg_counts(motB, bounds, dur),
                     motfA=seg_counts(motfA, bounds, dur),
                     motfB=seg_counts(motfB, bounds, dur)),
            break_overlap=dict(
                base=overlap(base, brk), F=overlap(fr, brk),
                motA=overlap(motA, brk), motB=overlap(motB, brk),
                motfA=overlap(motfA, brk), motfB=overlap(motfB, brk)))
        mb = match_breaks(name)
        if mb:
            ent['match_break_overlap'] = dict(
                base=overlap(base, mb), F=overlap(fr, mb),
                motA=overlap(motA, mb), motB=overlap(motB, mb),
                motfA=overlap(motfA, mb), motfB=overlap(motfB, mb))
        res[name] = ent
        print(f"{name}: n base{ent['n']['base']} F{ent['n']['F']} "
              f"motA{ent['n']['motA']} motB{ent['n']['motB']} "
              f"motfA{ent['n']['motfA']} motfB{ent['n']['motfB']} | "
              f"break侵入 base{ent['break_overlap']['base']} "
              f"F{ent['break_overlap']['F']} "
              f"motA{ent['break_overlap']['motA']} "
              f"motfA{ent['break_overlap']['motfA']} "
              f"motfB{ent['break_overlap']['motfB']}")
        if name == 'dutch1':
            print(f"   seg base {ent['seg']['base']}")
            print(f"   seg F    {ent['seg']['F']}")
            print(f"   seg motA {ent['seg']['motA']}")
            print(f"   seg motfA {ent['seg']['motfA']}")
            print(f"   seg motfB {ent['seg']['motfB']}")
            print(f"   match-break侵入 {ent['match_break_overlap']}")
    out = ROOT / 'runs' / 'v34' / 'diag_struct_v34.json'
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print('saved', out)


if __name__ == '__main__':
    main()
