#!/usr/bin/env python3
"""v18 L1 別案 (runs/v18b/): ラリーを変種F (ベース2トラックの速度
ゼロ化) ではなく、v18 恒常トラック (idtracks) から直接作る。
assign_tracks は不在区間を補間しない (pres=0 -> 速度0) ため、
ポイント間の速度の谷が残り、境界を跨ぐラリー融合が起きにくい
はず、という仮説の検証用。統計は v18_l1 と同じ形式で出す。
"""
import sys, json, shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18

SRC = ROOT / 'runs' / 'v18'
OUT = ROOT / 'runs' / 'v18b'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    C18.inject()
    import v16_l1
    from v15_assign import BANDS, in_bands, rallies_of
    from segment_v9 import evaluate_points
    for name in C18.VIDEOS_ALL:
        idz = np.load(SRC / f'{name}_idtracks.npz')
        times, tracks = idz['times'], idz['tracks']
        rallies_id = rallies_of(times, tracks)
        l1 = np.load(SRC / f'{name}_l1.npz')
        base = [tuple(map(float, r)) for r in l1['rallies_base']]
        np.savez_compressed(OUT / f'{name}_l1.npz', times=times,
                            tracks=l1['tracks'],
                            rallies_f=np.array(rallies_id),
                            rallies_base=np.array(base))
        shutil.copy(SRC / f'{name}_idtracks.npz', OUT / f'{name}_idtracks.npz')
        sf = v16_l1.stats_of(name, rallies_id)
        ff, fm = in_bands(rallies_id, BANDS[name])
        extra = {}
        if name == 'pool2':
            gt = json.loads((ROOT / 'gt/points_pool2.json').read_text())
            ends = [p['t'] for p in gt['point_ends']]
            ev = evaluate_points(rallies_id, ends, (9.0, 1442.0),
                                 censored_windows=[(276, 312)])
            extra = dict(sep=ev['separation_rate'], contam=ev['contamination_rate'])
        print(f"== {name}: id rallies {len(rallies_id)} (F {len(l1['rallies_f'])}), "
              f"LS {sf['LS']:.1f}, GT区間本数 {sf['seg_counts']}, "
              f"休憩帯 full {ff} mid {fm} {extra}")
        (OUT / f'{name}_l1stats.json').write_text(json.dumps(
            dict(video=name, F=sf, band_f=[ff, fm], **extra),
            ensure_ascii=False, indent=1))
    print('saved runs/v18b/*_l1.npz')


if __name__ == '__main__':
    main()
