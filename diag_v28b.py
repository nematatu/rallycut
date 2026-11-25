#!/usr/bin/env python3
"""v28 診断2: 位置ベース文脈特徴の分離力測定。

idtracks の形式は (cx, cy, h, side)。F ラリーごとに、その区間の
同一性トラックサンプルの重心中央値を「ラリー位置」とする。
動画内自己較正: 全 F ラリー位置の中央値 (mx, my) と MAD から
頑健スケールを作り、|cx-mx| <= kz*sx かつ |cy-my| <= kz*sy を
「主コート上」とする。各クラスタについて pred 直前 1200 秒 /
gap_end 直後 1200 秒の F ラリーの主コート率を測る。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2', 'court3d2', 'court5')


def rally_positions(name):
    idz = np.load(ROOT / f'runs/v15/{name}_idtracks.npz')
    times, tracks = idz['times'], idz['tracks']
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    pos = []
    for a, b in rallies:
        m = (times >= a) & (times <= b)
        if not m.any():
            pos.append(None)
            continue
        tr = tracks[:, m, :]
        present = np.abs(tr).sum(axis=2) > 0
        if not present.any():
            pos.append(None)
            continue
        cx = tr[:, :, 0][present]
        cy = tr[:, :, 1][present]
        pos.append((float(np.median(cx)), float(np.median(cy))))
    return rallies, pos


def on_court_flags(rallies, pos, kz=2.5):
    pts = np.array([p for p in pos if p is not None])
    mx, my = np.median(pts, axis=0)
    sx = max(1.4826 * np.median(np.abs(pts[:, 0] - mx)), 5.0)
    sy = max(1.4826 * np.median(np.abs(pts[:, 1] - my)), 5.0)
    flags = []
    for p in pos:
        if p is None:
            flags.append(False)
        else:
            flags.append(abs(p[0] - mx) <= kz * sx
                         and abs(p[1] - my) <= kz * sy)
    return flags, (float(mx), float(my), float(sx), float(sy))


def frac_in(rallies, flags, lo, hi):
    sel = [f for (a, b), f in zip(rallies, flags) if lo <= a < hi]
    if not sel:
        return None, 0
    return float(np.mean(sel)), len(sel)


def main():
    diag = json.loads((ROOT / 'runs/v28/diag_clusters.json').read_text())
    out = {}
    for name in VIDEOS:
        rallies, pos = rally_positions(name)
        flags, ref = on_court_flags(rallies, pos)
        rows = [r for r in diag if r['video'] == name]
        print(f"== {name}: ref cx{ref[0]:.0f} cy{ref[1]:.0f} "
              f"sx{ref[2]:.0f} sy{ref[3]:.0f} "
              f"on-court rally率 {np.mean(flags):.2f}")
        for r in rows:
            pre, npre = frac_in(rallies, flags, r['pred'] - 1200,
                                r['pred'])
            post, npost = frac_in(rallies, flags, r['gap_end'],
                                  r['gap_end'] + 1200)
            r['ctx_on_pre'] = pre
            r['ctx_on_post'] = post
            out.setdefault(name, []).append(
                dict(pred=r['pred'], on_pre=pre, on_post=post))
        # 興味のある受理だけ表示
        for r in rows:
            if r['accepted']:
                tp = r['gt_err'] is not None and abs(r['gt_err']) <= 30
                print(f"   {'TP' if tp else 'FP'} {r['branch']:9s} "
                      f"pred{r['pred']:8.0f} li_any={r['li_sig_any']} "
                      f"on_pre={r['ctx_on_pre']} "
                      f"on_post={r['ctx_on_post']}")
    (ROOT / 'runs/v28/diag_oncourt.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    # court5 の未受理 j_only (リードイン) も表示
    rallies, pos = rally_positions('court5')
    flags, ref = on_court_flags(rallies, pos)
    print('--- court5 lead-in j_only (未受理含む) ---')
    for r in [x for x in diag if x['video'] == 'court5'
              and x['j_only'] and x['pred'] < 4400]:
        pre, _ = frac_in(rallies, flags, r['pred'] - 1200, r['pred'])
        post, _ = frac_in(rallies, flags, r['gap_end'],
                          r['gap_end'] + 1200)
        print(f"   pred{r['pred']:8.0f} acc={r['accepted']} "
              f"on_pre={pre} on_post={post}")


if __name__ == '__main__':
    main()
