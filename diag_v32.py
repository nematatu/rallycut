#!/usr/bin/env python3
"""v32 診断1: v20 V輸入規則の変更で輸入集合がどう変わるか + GTカバー。

旧規則 (V_WINDOW=90): v18 候補は全 v16 候補から >90s 離れたものだけ輸入。
新規則A (dist30): 全 v16 候補から >30s 離れたものを輸入。
新規則B (usable30): ±30s 内に「使える」v16 候補 (gap_len>=40 の候補。
全受理経路が実質ブレークを要求する最小前提) が無い場合に輸入。
カバーは v20 統合候補 (±30s) で測る (v31 の 74/84 と同じ定義域か確認)。
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
VIDEOS = ['pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2', 'court3d2', 'court5',
          'court5d2', 'ptcourt4', 'dutch1']
USABLE_GAP = 40.0
TOL = 30.0


def imports_of(c16, c18, rule):
    p16 = [c['pred'] for c in c16['candidates']]
    out = []
    for c in c18['candidates']:
        d = min(abs(c['pred'] - q) for q in p16)
        if rule == 'old':
            ok = d > 90.0
        elif rule == 'dist30':
            ok = d > TOL
        elif rule == 'usable30':
            near = [q for q in c16['candidates']
                    if abs(q['pred'] - c['pred']) <= TOL
                    and (q.get('gap_len') or 0) >= USABLE_GAP]
            ok = not near
        out.append(c) if ok else None
    return out


def synth_preds(imports):
    """v20_features.synth_v と同じグループ化で合成 V 候補の pred を返す。"""
    im = sorted(imports, key=lambda c: c['gap'][1])
    groups = []
    for c in im:
        if groups and abs(c['gap'][1] - groups[-1][0]['gap'][1]) <= 15.0:
            groups[-1].append(c)
        else:
            groups.append([c])
    return [max(float(c['pred']) for c in g) for g in groups]


def main():
    tot = {'old': 0, 'dist30': 0, 'usable30': 0}
    tot_gt = 0
    for name in VIDEOS:
        c16 = json.loads((ROOT / f'runs/v16/{name}_cands.json').read_text())
        c18 = json.loads((ROOT / f'runs/v18/{name}_cands.json').read_text())
        c20 = json.loads((ROOT / f'runs/v20/{name}_cands.json').read_text())
        gt = c16['gt']
        tot_gt += len(gt)
        base_preds = [c['pred'] for c in c16['candidates']] + \
            [c['pred'] for c in c20['candidates'] if c.get('src') == 'v20J']
        line = [name]
        for rule in ('old', 'dist30', 'usable30'):
            im = imports_of(c16, c18, rule)
            vp = synth_preds(im)
            preds = base_preds + vp
            cov = sum(1 for g in gt
                      if any(abs(p - g) <= TOL for p in preds))
            tot[rule] += cov
            line.append(f"{rule}: 輸入{len(im)} V{len(vp)} カバー{ cov}/{len(gt)}")
        print(' | '.join(line))
        # 旧規則で阻害された v18 候補の詳細 (dist30 で復活するもの)
        p16 = [c['pred'] for c in c16['candidates']]
        blocked = [c for c in c18['candidates']
                   if TOL < min(abs(c['pred'] - q) for q in p16) <= 90.0]
        for c in blocked:
            near = min(c16['candidates'],
                       key=lambda q: abs(q['pred'] - c['pred']))
            gtn = [g for g in gt if abs(c['pred'] - g) <= TOL]
            print(f"    復活候補 @{c['pred']:.0f} gap{c['gap_len']:.0f} "
                  f"阻害v16 @{near['pred']:.0f} (gap{near.get('gap_len')}) "
                  f"距離{abs(c['pred']-near['pred']):.0f} GT近傍{gtn}")
    print(f"合計カバー: old {tot['old']}/{tot_gt}  dist30 {tot['dist30']}"
          f"/{tot_gt}  usable30 {tot['usable30']}/{tot_gt}")


if __name__ == '__main__':
    main()
