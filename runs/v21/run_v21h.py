#!/usr/bin/env python3
"""v21 held-out 検証ラッパー: 凍結した v21 (pipeline_v21.py / P21) は
一切変更せず、新動画 'court1' の登録情報 (CFG 幾何・VIDEOS・BANDS)
だけを注入して全段を実行する (v17 の run_v17.py と同じ方式)。

- CFG の min_h / y2_min / y2_max は対象コート選手の bbox 幾何 (実測)
  に基づく動画固有パラメータで、判定パラメータではない。
  実測値は runs/v21/court1_config.json に記録する。
- BANDS は GT の evidence から転記した休憩帯で、L1 健全性集計にのみ
  使う。選択器は参照しない。
- 判定パラメータ (P21, P16, L1, SEL, LINK 等) は全て既存モジュールの
  ものをそのまま使う。pipeline_v21.select は P21 既定値で呼ぶ。

使い方:
  python run_v21h.py geometry   # 検出 npz から bbox 幾何を実測表示
  python run_v21h.py stages     # v15 段階 (tracklets->cluster->assign)
  python run_v21h.py l1         # v16 L1 (変種F) -> runs/v16/
  python run_v21h.py features   # v16_features 本体 (1動画分)
  python run_v21h.py v18        # v18 段階 (identity2->l1->features)
  python run_v21h.py v19        # v19 L1 (joint 信号)
  python run_v21h.py v20f       # v20_features (候補統合)
  python run_v21h.py select     # pipeline_v21.select を凍結構成で実行
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
NAME = 'court1'
CFGJ = ROOT / 'runs' / 'v21' / f'{NAME}_config.json'


def load_cfgj():
    return json.loads(CFGJ.read_text())


def inject():
    cj = load_cfgj()
    import pipeline_v9
    pipeline_v9.CFG[NAME] = dict(det='runs/v21/court1_det_*.npz',
                                 min_h=cj['min_h'], y2_min=cj['y2_min'],
                                 y2_max=cj['y2_max'],
                                 gt='gt/ground_truth_v21.json')
    import v15_identity
    v15_identity.VIDEOS[NAME] = 'testdata/court1_v21.mp4'
    import v15_assign
    v15_assign.BANDS[NAME] = [tuple(b) for b in cj['bands']]
    return cj


def geometry():
    from eval_v9 import load_chunks
    det = load_chunks('runs/v21/court1_det_*.npz')
    boxes, counts, times = det['boxes'], det['counts'], det['times']
    hs, y2s, cxs = [], [], []
    for i in range(len(times)):
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            if cf < 0.4:
                continue
            hs.append(y2 - y1); y2s.append(y2); cxs.append((x1 + x2) / 2)
    hs, y2s, cxs = map(np.array, (hs, y2s, cxs))
    print(f'detections conf>=0.4: {len(hs)}')
    for nm, a in (('h', hs), ('y2', y2s), ('cx', cxs)):
        print(f'  {nm}: p1 {np.percentile(a, 1):.0f} p5 {np.percentile(a, 5):.0f} '
              f'p25 {np.percentile(a, 25):.0f} p50 {np.percentile(a, 50):.0f} '
              f'p75 {np.percentile(a, 75):.0f} p95 {np.percentile(a, 95):.0f} '
              f'p99 {np.percentile(a, 99):.0f}')
    m = (cxs >= 170) & (cxs <= 470)
    print(f'central band n={m.sum()}: h p5 {np.percentile(hs[m], 5):.0f} '
          f'p50 {np.percentile(hs[m], 50):.0f} p95 {np.percentile(hs[m], 95):.0f}; '
          f'y2 p1 {np.percentile(y2s[m], 1):.0f} p50 {np.percentile(y2s[m], 50):.0f} '
          f'p99 {np.percentile(y2s[m], 99):.0f}')
    # ラリー中 (試合1 G1: t=200-700) の検出だけでも見る
    tarr = np.asarray(times)
    for (a, b) in [(200, 700), (1800, 2400), (4400, 4800)]:
        idx = np.where((tarr >= a) & (tarr <= b))[0]
        hh, yy = [], []
        for i in idx:
            for j in range(int(counts[i])):
                x1, y1, x2, y2, cf = boxes[i, j]
                if cf < 0.4:
                    continue
                cx = (x1 + x2) / 2
                if 100 <= cx <= 540:
                    hh.append(y2 - y1); yy.append(y2)
        hh, yy = map(np.array, (hh, yy))
        if len(hh):
            print(f'rally window {a}-{b} (cx 100-540) n={len(hh)}: '
                  f'h p2 {np.percentile(hh, 2):.0f} p50 {np.percentile(hh, 50):.0f}; '
                  f'y2 p1 {np.percentile(yy, 1):.0f} p99 {np.percentile(yy, 99):.0f}')


def extract():
    import v15_extract
    sys.argv = ['v15_extract.py', NAME, 'testdata/court1_v21.mp4',
                'runs/v21/court1_det_*.npz']
    v15_extract.main()


def stages():
    inject()
    import v15_tracklets, v15_cluster, v15_assign
    sys.argv = ['v15_tracklets.py', NAME]
    v15_tracklets.main()
    sys.argv = ['v15_cluster.py', NAME]
    v15_cluster.main()
    sys.argv = ['v15_assign.py', NAME]
    v15_assign.main()


def l1():
    cj = inject()
    import v16_l1
    from v15_assign import in_bands
    times, tracks, rallies_f, rallies_b, nz, nt, sel_ids = \
        v16_l1.filtered_rallies(NAME)
    out = ROOT / 'runs' / 'v16'
    np.savez_compressed(out / f'{NAME}_l1.npz', times=times, tracks=tracks,
                        rallies_f=np.array(rallies_f),
                        rallies_base=np.array(rallies_b))
    sf = v16_l1.stats_of(NAME, rallies_f)
    sb = v16_l1.stats_of(NAME, rallies_b)
    bands = [tuple(b) for b in cj['bands']]
    ff, fm = in_bands(rallies_f, bands)
    bf, bm = in_bands(rallies_b, bands)
    print(f"== {NAME}: F rallies {len(rallies_f)} (base {len(rallies_b)}), "
          f"filtered {nz}/{nt} ({nz / max(nt, 1):.2f}), sel {sel_ids}")
    print(f"   LS_F {sf['LS']:.1f} (base {sb['LS']:.1f}), "
          f"GT区間本数 F {sf['seg_counts']} (base {sb['seg_counts']})")
    print(f"   休憩帯ラリー F full {ff} mid {fm} (base full {bf} mid {bm})")
    (out / f'{NAME}_l1stats.json').write_text(json.dumps(
        dict(video=NAME, F=sf, base=sb, band_f=[ff, fm], band_base=[bf, bm],
             n_filtered=nz, n_samples=nt, sel_ids=sel_ids),
        ensure_ascii=False, indent=1))
    print(f'saved runs/v16/{NAME}_l1.npz / {NAME}_l1stats.json')


def features():
    """v16_features.main の per-video 本体をそのまま court1 だけに実行。"""
    inject()
    import v16_features as F
    from pipeline_v9 import CFG
    name = NAME
    l1z = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    times, rallies = l1z['times'], [tuple(map(float, r)) for r in l1z['rallies_f']]
    dur = float(times[-1])
    durs = np.array([b - a for a, b in rallies])
    LS = max(F.BASE16['ls_min'], float(np.percentile(durs, F.BASE16['ls_pct'])))
    idz = np.load(ROOT / f'runs/v15/{name}_idtracks.npz')
    itimes, itracks, sel_ids = idz['times'], idz['tracks'], \
        [int(x) for x in idz['sel_ids']]
    cj = json.loads((ROOT / f'runs/v15/{name}_clusters.json').read_text())
    cents_all = {int(k): np.array(v, np.float32) for k, v in cj['cents'].items()}
    cents_by_pos = [cents_all[i] for i in sel_ids]
    cands, rlm = F.gen_candidates(rallies, dur, LS)
    split = F.net_split(itimes, itracks, rallies)
    starts = np.array([r[0] for r in rallies])
    gt = json.loads((ROOT / CFG[name]['gt']).read_text())
    bounds = list(gt['boundaries_game_end'])
    for c in cands:
        pred = c['pred']
        gap_end = F.next_subst_start(rallies, pred, dur)
        c['gap'] = [pred, gap_end]
        c['gap_len'] = gap_end - pred
        inside = [(a, b) for a, b in rallies
                  if a >= pred - 0.5 and b <= gap_end + 0.5]
        c['n_inside'] = len(inside)
        c['cnt_from_start'] = int((starts < pred).sum())
        prev_b = max([0.0] + [float(b) for b in bounds if b < pred - 30])
        c['cnt_since_gt'] = int(((starts >= prev_b) & (starts < pred)).sum())
        c.update(F.swap_features(itimes, itracks, cents_by_pos, rallies,
                                 pred, gap_end, split))
        hit = [g for g in bounds if abs(pred - g) <= 30]
        c['label'] = f'GT{hit[0]}' if hit else ''
    out = dict(video=name, LS=float(LS), region_len_max=rlm, dur=dur,
               net_split=float(split), sel_ids=sel_ids, gt=bounds,
               candidates=cands)
    (ROOT / 'runs' / 'v16' / f'{name}_cands.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    cov = {g: any(abs(c['pred'] - g) <= 30 for c in cands) for g in bounds}
    print(f"== {name}: LS_F {LS:.1f} rlm {rlm:.0f} split {split:.0f} "
          f"cands {len(cands)} GT候補カバー {cov}")


def _patch_videos_all():
    import v18_common as C18
    C18.VIDEOS_ALL = (NAME,)
    return C18


def v18():
    inject()
    _patch_videos_all()
    import v18_identity2, v18_l1, v18_features
    v18_identity2.main()
    v18_l1.main()
    v18_features.main()


def v19():
    inject()
    _patch_videos_all()
    import v19_l1
    v19_l1.main()


def v20f():
    inject()
    _patch_videos_all()
    import v20_features
    v20_features.main()


def select():
    inject()
    import pipeline_v21
    r = pipeline_v21.select(NAME, dict(pipeline_v21.P21))
    (ROOT / 'runs' / 'v21' / f'{NAME}_v21_heldout.json').write_text(
        json.dumps(r, ensure_ascii=False, indent=1))
    print(f"held-out {NAME}: P {r['precision']:.2f} / R {r['recall']:.2f} "
          f"(TP{r['tp']}/FP{r['fp']}, GT {len(r['gt'])})")
    print('saved runs/v21/court1_v21_heldout.json')


if __name__ == '__main__':
    {'geometry': geometry, 'extract': extract, 'stages': stages, 'l1': l1,
     'features': features, 'v18': v18, 'v19': v19, 'v20f': v20f,
     'select': select}[sys.argv[1]]()
