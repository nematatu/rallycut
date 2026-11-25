#!/usr/bin/env python3
"""v23 証拠生成: 6動画の最終結果 (runs/v23/<name>_v23_final.json) から、
境界ごとのフレームシート (前後40秒・5秒間隔) と、court3 の waive 救済
2境界 + 残見逃し GT1468 の再生可能クリップ (GT±45秒) を proof_v23/ に作る。
"""
import json, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent.parent.parent
OUT = ROOT / 'proof_v23'
OUT.mkdir(exist_ok=True)
VID = {'pool2': 'testdata/pool_match2.mp4', 'hillerod': 'testdata/hillerod_v7.mp4',
       'gltc': 'testdata/gltc_v11.mp4', 'irish': 'testdata/irish_v17.mp4',
       'court1': 'testdata/court1_v21.mp4', 'court3': 'testdata/court3_v22.mp4'}
TMP = Path('/tmp/proof23'); TMP.mkdir(exist_ok=True)


def sheet(video, center, path, label):
    frames = []
    for dt in range(-40, 41, 5):
        t = max(0, int(round(center)) + dt)
        p = TMP / f'f_{abs(hash((video, t)))%10**8}.png'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-ss', str(t), '-i',
                        str(ROOT / video), '-frames:v', '1', '-vf',
                        'scale=320:-1', str(p)], check=True)
        im = Image.open(p).convert('RGB'); d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 74, 14], fill='black')
        d.text((3, 3), f'{t}s {dt:+d}', fill='yellow')
        frames.append(im)
    W, H = frames[0].size; cols = 6
    rows = (len(frames) + cols - 1) // cols
    sh = Image.new('RGB', (W * cols, H * rows + 18))
    dr = ImageDraw.Draw(sh); dr.text((4, 3), label, fill='white')
    for i, f in enumerate(frames):
        sh.paste(f, ((i % cols) * W, 18 + (i // cols) * H))
    sh.save(path, quality=82)
    print('sheet', path.name)


def clip(video, center, path, pre=45, post=45):
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-ss', str(max(0, center - pre)),
                    '-i', str(ROOT / video), '-t', str(pre + post),
                    '-c', 'copy', str(path)], check=True)
    print('clip', path.name)


def main():
    for name, video in VID.items():
        d = json.loads((ROOT / 'runs' / 'v23' / f'{name}_v23_final.json').read_text())
        rows = {r.get('gt'): r for r in d['rows']} if d.get('rows') else {}
        # 的中・見逃し: GT ごと
        matched = {}
        for r in d.get('rows', []):
            if r.get('gt') is not None and r.get('pred') is not None:
                matched[r['gt']] = r['pred']
        fps = [r['pred'] for r in d.get('rows', []) if r.get('gt') is None and r.get('pred') is not None]
        for gt in d['gt']:
            if gt in matched:
                if name in ('court3', 'court1', 'pool2'):
                    sheet(video, gt, OUT / f'{name}_GT{gt}_pred{int(round(matched[gt]))}.jpg',
                          f'{name} GT {gt} HIT pred {matched[gt]:.0f}')
            else:
                sheet(video, gt, OUT / f'{name}_GT{gt}_MISS.jpg',
                      f'{name} GT {gt} MISS')
        for fp in fps:
            sheet(video, fp, OUT / f'{name}_FP_{int(round(fp))}.jpg',
                  f'{name} FP pred {fp:.0f}')
    # court3 の救済2境界と残見逃しのクリップ
    cdir = OUT / 'clips_court3'; cdir.mkdir(exist_ok=True)
    clip(VID['court3'], 3757, cdir / 'GT3757_pred3764_waive_rescue.mp4')
    clip(VID['court3'], 4454, cdir / 'GT4454_pred4472_waive_rescue.mp4')
    clip(VID['court3'], 1468, cdir / 'GT1468_MISS.mp4')
    print('done')


if __name__ == '__main__':
    main()
