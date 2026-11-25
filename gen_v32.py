#!/usr/bin/env python3
"""v32 特徴生成: v20 V輸入規則の変種について v20->v23->v27 チェーンを
runs/v32/<rule>/ 配下に再生成する (ベースラインの runs/v20・v23・v27 は
一切上書きしない)。

規則:
- dist30: 輸入条件を「全 v16 候補から >30s」に変更 (v20_features.synth_v
  を V_WINDOW=30 でそのまま使う)。
- usable30: ±30s 内に「使える」v16 候補 (gap_len>=40) が無い場合に輸入。
  グループ化・合成は synth_v と同一コード (輸入フィルタのみ差し替え)。

輸入集合が旧規則と同一の動画は再生成せず、ベースラインの
runs/v27/<name>_cands.json へのシンボリックリンクを置く。
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

VIDEOS = ['pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2', 'court3d2', 'court5',
          'court5d2', 'ptcourt4', 'dutch1']
USABLE_GAP = 40.0
TOL = 30.0
CFG_GLOBS = ['runs/v17/{n}_config.json', 'runs/v21/{n}_config.json',
             'runs/v22/{n}_config.json', 'runs/v23/{n}_config.json',
             'runs/v24/{n}_config.json', 'runs/v25/{n}_config.json',
             'runs/v26/{n}_config.json', 'runs/v27/{n}_config.json',
             'runs/v28/{n}_config.json', 'runs/v29/{n}_config.json',
             'runs/v30/{n}_config.json']


def synth_v32(c16, c18, rule):
    """v20_features.synth_v の複製。輸入フィルタだけを rule で差し替える
    (グループ化・合成の意味論は完全に同一)。"""
    if rule == 'usable30':
        imports = []
        for c in c18['candidates']:
            near = [q for q in c16['candidates']
                    if abs(q['pred'] - c['pred']) <= TOL
                    and (q.get('gap_len') or 0) >= USABLE_GAP]
            if not near:
                imports.append(c)
    else:
        raise ValueError(rule)
    imports.sort(key=lambda c: c['gap'][1])
    groups = []
    for c in imports:
        if groups and abs(c['gap'][1] - groups[-1][0]['gap'][1]) <= 15.0:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for g in groups:
        mg = max(g, key=lambda c: c['gap_len'])
        pred = max(float(c['pred']) for c in g)
        v = dict(mg)
        v['pred'] = pred
        v['key'] = pred
        v['gap'] = [pred, float(mg['gap'][1])]
        v['gap_len'] = float(mg['gap'][1]) - pred
        v['src'] = 'v18V'
        v['n_members'] = len(g)
        v['member_preds'] = [float(c['pred']) for c in g]
        sw = [c['swap_cluster'] for c in g
              if c['swap_cluster'] is not None and c['n_matched'] >= 2]
        v['agg_swapC_max'] = max(sw) if sw else None
        qual = [c for c in g if c['swap_cluster'] is not None
                and c['swap_cluster'] >= 0.5 and c['n_matched'] >= 2
                and c['swap_sig'] == 1.0
                and (c['swap_play'] is None or c['swap_play'] >= 0.5)]
        v['agg_qual'] = ({'pred': float(max(qual,
                                            key=lambda c: c['swap_cluster'])
                                        ['pred']),
                          'swap_cluster': max(c['swap_cluster']
                                              for c in qual)}
                         if qual else None)
        out.append(v)
    return out, imports


def build_v20(name, rule, outdir):
    import v20_features as V20F
    c16 = json.loads((ROOT / f'runs/v16/{name}_cands.json').read_text())
    c18 = json.loads((ROOT / f'runs/v18/{name}_cands.json').read_text())
    c20 = json.loads((ROOT / f'runs/v20/{name}_cands.json').read_text())
    bounds = c16['gt']
    if rule == 'dist30':
        old = V20F.V_WINDOW
        V20F.V_WINDOW = 30.0
        try:
            vs, imports = V20F.synth_v(c16, c18)
        finally:
            V20F.V_WINDOW = old
    else:
        vs, imports = synth_v32(c16, c18, rule)
    for v in vs:
        hit = [g for g in bounds if abs(v['pred'] - g) <= 30]
        v['label'] = f'GT{hit[0]}' if hit else ''
    js = [c for c in c20['candidates'] if c.get('src') == 'v20J']
    cands = list(c16['candidates']) + vs + js
    cands.sort(key=lambda c: c['pred'])
    out = dict(c16)
    out['candidates'] = cands
    out['v20_note'] = f'v32 {rule}: v16 cands + V (rule={rule}) + J'
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f'{name}_cands.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    old_v = sorted(c['pred'] for c in c20['candidates']
                   if c.get('src') == 'v18V')
    new_v = sorted(v['pred'] for v in vs)
    return old_v, new_v, len(imports)


def geom_of(name):
    import v23_features as V23F
    if name in V23F.GEOM:
        return V23F.GEOM[name]
    for pat in CFG_GLOBS:
        p = ROOT / pat.format(n=name)
        if p.exists():
            cj = json.loads(p.read_text())
            return dict(min_h=cj['min_h'], y2_min=cj['y2_min'],
                        y2_max=cj['y2_max'])
    raise KeyError(f'GEOM not found for {name}')


def build_v23(name, indir, outdir):
    """v23_features.main のループ本体の複製 (入出力 dir と GEOM のみ変更)。"""
    import v16_features as F
    import v23_features as V23F
    cj = json.loads((indir / f'{name}_cands.json').read_text())
    bounds, dur = cj['gt'], cj['dur']
    l16 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies16 = [tuple(map(float, r)) for r in l16['rallies_f']]
    l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
    rallies18 = [tuple(map(float, r)) for r in l18['rallies_f']]
    union = V23F.union_rallies(rallies16, rallies18)
    idz = np.load(ROOT / f'runs/v15/{name}_idtracks.npz')
    itimes, itracks = idz['times'], idz['tracks']
    sel_ids = [int(x) for x in idz['sel_ids']]
    c15 = json.loads((ROOT / f'runs/v15/{name}_clusters.json').read_text())
    cents_all = {int(k): np.array(v, np.float32)
                 for k, v in c15['cents'].items()}
    cents_by_pos = [cents_all[i] for i in sel_ids]
    split15 = F.net_split(itimes, itracks, rallies16)
    boxes, counts, times, feats = V23F.load_det(name)
    geom = geom_of(name)
    dsplit = V23F.det_split(boxes, counts, times, feats, geom, union)
    for c in cj['candidates']:
        pred = float(c['pred'])
        ge_r = F.next_subst_start(union, pred, dur)
        orig = {'gap': c['gap'], 'gap_len': c['gap_len']}
        for k in V23F.SWAP_KEYS:
            if k in c:
                orig[k] = c[k]
        c['orig'] = orig
        if abs(ge_r - float(c['gap'][1])) > 1.0:
            c.update(F.swap_features(itimes, itracks, cents_by_pos,
                                     rallies16, pred, ge_r, split15))
        c['gap'] = [pred, float(ge_r)]
        c['gap_len'] = float(ge_r) - pred
        c['gap_len_orig'] = float(orig['gap_len'])
        c.update(V23F.fb_features(boxes, counts, times, feats, geom,
                                  dsplit, union, pred, ge_r))
    out = dict(cj)
    out['v23_note'] = 'v32: robust gap (union subst) + direct HSV fb'
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f'{name}_cands.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))


def build_v27(name, v23dir, outdir):
    """v27_features.process をシャドウ ROOT で実行する
    (runs/v23 だけを変種 dir に差し替え、他は実 dir への symlink)。"""
    import v27_features as V27F
    shadow = ROOT / 'runs' / 'v32' / '_shadow'
    (shadow / 'runs').mkdir(parents=True, exist_ok=True)
    for d in ('v15', 'v16', 'v18'):
        link = shadow / 'runs' / d
        if not link.exists():
            link.symlink_to(ROOT / 'runs' / d)
    link23 = shadow / 'runs' / 'v23'
    if link23.exists() or link23.is_symlink():
        link23.unlink()
    link23.symlink_to(v23dir.resolve())
    old_root = V27F.ROOT
    V27F.ROOT = shadow
    try:
        V27F.process(name, 60.0, outdir, verbose=True)
    finally:
        V27F.ROOT = old_root


def main():
    rule = sys.argv[1]
    names = sys.argv[2:] or VIDEOS
    base = ROOT / 'runs' / 'v32' / rule
    for name in names:
        old_v, new_v, nimp = build_v20(name, rule, base / 'v20')
        if old_v == new_v:
            dst = base / 'v27' / f'{name}_cands.json'
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to((ROOT / 'runs' / 'v27'
                            / f'{name}_cands.json').resolve())
            print(f'== {name}: V輸入不変 (輸入{nimp}) -> baseline link')
            continue
        print(f'== {name}: V {len(old_v)} -> {len(new_v)} (輸入{nimp}) 再生成')
        build_v23(name, base / 'v20', base / 'v23')
        build_v27(name, base / 'v23', base / 'v27')
    print(f'saved runs/v32/{rule}/')


if __name__ == '__main__':
    main()
