#!/usr/bin/env python3
"""本番用ラッパー: 固定カメラの長尺動画 → 試合ごとのクリップに全自動分割。

凍結構成 P30F (pipeline_v30) を一切変更せず、runs/v30/run_v30h.py の
held-out 検証で使った正式手順を任意の新規動画向けに一般化したもの。

  python run_split.py VIDEO.mp4 --out OUTDIR [--name NAME]
                      [--t1 SEC] [--reencode] [--config CONFIG.json]

手順:
  1. 検出: detect_v9.py (YOLOv8n ONNX, 3fps) を 300 秒ブロックで増分実行
     (既存ブロックはスキップするので中断・再開できる)。
  2. 幾何の自己較正: 検出 (conf>=0.4) の百分位から、開発動画の
     config 導出ルールと同一の式で min_h = h_p1 - 10、
     y2_min = y2_p1 - 13、y2_max = 動画の高さ を決める
     (runs/v27/court5_config.json の geometry_note に記録されたルール)。
  3. v15_extract (胴体 HSV) → tracklets/cluster/assign (恒常 ID) →
     v16 L1 (変種 F) → v16 特徴 → v18 → v19 L1 → v20 特徴 →
     v23 特徴 → v27 特徴、を run_v30h と同じ順序・同じ引数で実行。
     BANDS は GT 由来の評価専用統計 (休憩帯の偽ラリー数) にしか
     使われないため本番では空リストを注入する。GT スタブも空境界で、
     特徴側の label / cnt_since_gt は表示専用で選択には使われない
     (pipeline_v27-v30 の選択コードに参照が無いことを確認済み)。
  4. pipeline_v30.select(NAME, P30F) で境界を選択 (パラメータ無変更)。
  5. ffmpeg で区間ごとに切り出し、OUTDIR/boundaries.json と
     OUTDIR/clips/*.mp4 を出す。既定は stream copy (無劣化・高速、
     開始点は直前キーフレームに寄る)。--reencode で正確なカット。

GPU: Colab 等で onnxruntime-gpu が使える場合のみ、検出セッションの
プロバイダを CUDA 優先にする (auto_split.YoloOnnx の初期化だけを
差し替え、検出パラメータ・モデルは不変)。CPU 環境では従来通り。
"""
import argparse, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

BLOCK = 300.0
WORK = ROOT / 'runs' / 'colab'


def sanitize(stem):
    s = re.sub(r'[^0-9A-Za-z_]+', '_', stem).strip('_')
    return s or 'video'


def probe(video):
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height', '-show_entries',
         'format=duration', '-of', 'json', str(video)],
        capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    st = d['streams'][0]
    return float(d['format']['duration']), int(st['width']), int(st['height'])


def patch_yolo_gpu():
    """CUDA があれば検出セッションだけ GPU 化する (任意・失敗時は CPU)。"""
    try:
        import onnxruntime as ort
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            return False
        import auto_split
        orig_init = auto_split.YoloOnnx.__init__

        def gpu_init(self, model_path):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.sess = ort.InferenceSession(
                str(model_path), sess_options=opts,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            self.in_name = self.sess.get_inputs()[0].name

        auto_split.YoloOnnx.__init__ = gpu_init
        print('YOLO: CUDAExecutionProvider を使用', flush=True)
        return True
    except Exception as e:  # GPU 化は任意。失敗しても CPU で続行する
        print(f'YOLO: GPU 化をスキップ ({e})', flush=True)
        return False


def detect(name, video, dur, t1):
    """detect_v9 を 300 秒ブロックで実行し、検出 npz 群のパターンを返す。"""
    import detect_v9
    end = dur if t1 is None else min(t1, dur)
    n = int(np.ceil(end / BLOCK))
    for i in range(n):
        out = WORK / f'{name}_det_{i:03d}.npz'
        if out.exists():
            print(f'detect block {i}: exists, skip', flush=True)
            continue
        t0, tt1 = i * BLOCK, min((i + 1) * BLOCK, end)
        sys.argv = ['detect_v9.py', str(video), '--fps', '3',
                    '--t0', str(t0), '--t1', str(tt1), '--out', str(out)]
        t_start = time.time()
        detect_v9.main()
        print(f'detect block {i} [{t0:.0f}-{tt1:.0f}s] '
              f'{time.time() - t_start:.0f}s', flush=True)
    return f'runs/colab/{name}_det_*.npz'


def geometry(det_pattern, height):
    """検出の百分位から幾何を自己較正する (開発動画の導出ルールと同一)。"""
    from eval_v9 import load_chunks
    det = load_chunks(det_pattern)
    boxes, counts = det['boxes'], det['counts']
    hs, y2s = [], []
    for i in range(len(det['times'])):
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            if cf < 0.4:
                continue
            hs.append(y2 - y1); y2s.append(y2)
    hs, y2s = np.array(hs), np.array(y2s)
    assert len(hs) >= 100, f'検出が少なすぎます ({len(hs)} 件)'
    min_h = max(5, int(round(np.percentile(hs, 1))) - 10)
    y2_min = max(0, int(round(np.percentile(y2s, 1))) - 13)
    cfg = dict(min_h=min_h, y2_min=y2_min, y2_max=height, bands=[],
               geometry_note=f'検出 (conf>=0.4, 全 {len(hs)} 件) の実測: '
                             f'h p1 {np.percentile(hs, 1):.0f}, '
                             f'y2 p1 {np.percentile(y2s, 1):.0f}。'
                             f'開発動画と同一ルール (min_h=h_p1-10, '
                             f'y2_min=y2_p1-13, y2_max=画面下端 {height})')
    print(f"geometry: min_h={min_h} y2_min={y2_min} y2_max={height} "
          f"(検出 {len(hs)} 件)", flush=True)
    return cfg


def inject(name, video, det_pattern, cfg, gt_rel):
    import pipeline_v9
    pipeline_v9.CFG[name] = dict(det=det_pattern, min_h=cfg['min_h'],
                                 y2_min=cfg['y2_min'], y2_max=cfg['y2_max'],
                                 gt=gt_rel)
    import v15_identity
    v15_identity.VIDEOS[name] = str(video)
    import v15_assign
    v15_assign.BANDS[name] = [tuple(b) for b in cfg['bands']]


def stage_extract(name, video, det_pattern):
    import v15_extract
    sys.argv = ['v15_extract.py', name, str(video), det_pattern]
    v15_extract.main()


def stage_v15(name):
    import v15_tracklets, v15_cluster, v15_assign
    sys.argv = ['v15_tracklets.py', name]
    v15_tracklets.main()
    sys.argv = ['v15_cluster.py', name]
    v15_cluster.main()
    sys.argv = ['v15_assign.py', name]
    v15_assign.main()


def stage_l1(name, cfg):
    import v16_l1
    from v15_assign import in_bands
    times, tracks, rallies_f, rallies_b, nz, nt, sel_ids = \
        v16_l1.filtered_rallies(name)
    out = ROOT / 'runs' / 'v16'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'{name}_l1.npz', times=times, tracks=tracks,
                        rallies_f=np.array(rallies_f),
                        rallies_base=np.array(rallies_b))
    sf = v16_l1.stats_of(name, rallies_f)
    sb = v16_l1.stats_of(name, rallies_b)
    bands = [tuple(b) for b in cfg['bands']]
    ff, fm = in_bands(rallies_f, bands)
    bf, bm = in_bands(rallies_b, bands)
    print(f"== {name}: F rallies {len(rallies_f)} (base {len(rallies_b)}), "
          f"filtered {nz}/{nt} ({nz / max(nt, 1):.2f}), sel {sel_ids}",
          flush=True)
    (out / f'{name}_l1stats.json').write_text(json.dumps(
        dict(video=name, F=sf, base=sb, band_f=[ff, fm], band_base=[bf, bm],
             n_filtered=nz, n_samples=nt, sel_ids=sel_ids),
        ensure_ascii=False, indent=1))


def stage_features(name):
    import v16_features as F
    from pipeline_v9 import CFG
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
    print(f"== {name}: LS_F {LS:.1f} rlm {rlm:.0f} split {split:.0f} "
          f"cands {len(cands)}", flush=True)


def _patch_videos_all(name):
    import v18_common as C18
    C18.VIDEOS_ALL = (name,)
    return C18


def stage_v18(name):
    _patch_videos_all(name)
    import v18_identity2, v18_l1, v18_features
    v18_identity2.main()
    v18_l1.main()
    v18_features.main()


def stage_v19(name):
    _patch_videos_all(name)
    import v19_l1
    v19_l1.main()


def stage_v20f(name):
    _patch_videos_all(name)
    import v20_features
    v20_features.main()


def stage_v23f(name, cfg):
    import v23_features
    v23_features.VIDEOS = (name,)
    v23_features.GEOM[name] = dict(min_h=cfg['min_h'], y2_min=cfg['y2_min'],
                                   y2_max=cfg['y2_max'])
    v23_features.main()


def stage_v27f(name):
    import v27_features
    v27_features.VIDEOS = (name,)
    sys.argv = ['v27_features.py', '60', 'v27']
    v27_features.main()


def fmt(t):
    t = int(round(t))
    return f'{t // 60:02d}:{t % 60:02d}'


def cut_clips(video, segments, clips_dir, reencode):
    clips_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i, (a, b) in enumerate(segments, 1):
        out = clips_dir / f'game{i:02d}_{fmt(a)}-{fmt(b)}.mp4'
        cmd = ['ffmpeg', '-y', '-v', 'error', '-ss', f'{a:.2f}',
               '-i', str(video), '-t', f'{b - a:.2f}']
        cmd += (['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                 '-c:a', 'aac'] if reencode else ['-c', 'copy'])
        cmd.append(str(out))
        subprocess.run(cmd, check=True)
        files.append(out.name)
        print(f'clip {i}: {out.name} ({b - a:.0f}s)', flush=True)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('video')
    ap.add_argument('--out', required=True, help='出力ディレクトリ')
    ap.add_argument('--name', default=None, help='内部名 (既定: ファイル名)')
    ap.add_argument('--t1', type=float, default=None,
                    help='この秒数までを対象にする (既定: 全長)')
    ap.add_argument('--reencode', action='store_true',
                    help='再エンコードして正確に切る (既定: stream copy)')
    ap.add_argument('--config', default=None,
                    help='幾何 config JSON (min_h/y2_min/y2_max[/bands])。'
                         '指定時は自動較正をせずこれを使う')
    ap.add_argument('--calibration-strict', action='store_true',
                    help='較正ガード: 較正値と登録値の乖離が大きい場合に中止する '
                         '(v31: pool2 の GT453 見逃しの再発防止)')
    args = ap.parse_args()

    video = Path(args.video).resolve()
    assert video.exists(), video
    name = args.name or sanitize(video.stem)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    dur_full, width, height = probe(video)
    dur = dur_full if args.t1 is None else min(args.t1, dur_full)
    print(f'video: {video.name} {width}x{height} {dur_full:.0f}s '
          f'(対象 {dur:.0f}s) name={name}', flush=True)

    patch_yolo_gpu()
    t_all = time.time()
    det_pattern = detect(name, video, dur_full, args.t1)
    # v31 較正ガード: 登録 config (人手測定) と自動較正値を突き合わせる。
    # pool2 では較正 min_h=19/y2_min=131 が登録 55/110 と大きく乖離し
    # GT453 を見逃した (runs/v31/calibration_v31.json)。
    from pipeline_v31 import calibration_check, find_registered_config
    if args.config:
        cfg = json.loads(Path(args.config).read_text())
        cfg.setdefault('bands', [])
        print(f"geometry: --config を使用 min_h={cfg['min_h']} "
              f"y2_min={cfg['y2_min']} y2_max={cfg['y2_max']}", flush=True)
        cal = geometry(det_pattern, height)
        ok, msgs = calibration_check(cal, cfg)
        for m in msgs:
            print(m, flush=True)
        if not ok and args.calibration_strict:
            raise SystemExit('較正ガードにより中止 (--calibration-strict)。'
                             '登録値と較正値の乖離を確認すること。')
    else:
        reg = find_registered_config(name)
        if reg is not None:
            print(f'CALIBRATION WARNING: 登録 config {reg} が存在するのに '
                  f'--config が指定されていない。自動較正で実行する。'
                  f'登録値を使う場合は --config {reg} を指定すること。',
                  flush=True)
        cfg = geometry(det_pattern, height)

    gt_path = WORK / f'{name}_gt.json'
    gt_path.write_text(json.dumps({'boundaries_game_end': []}))
    gt_rel = f'runs/colab/{name}_gt.json'
    (WORK / f'{name}_config.json').write_text(
        json.dumps(cfg, ensure_ascii=False, indent=1))

    inject(name, video, det_pattern, cfg, gt_rel)
    stage_extract(name, video, det_pattern)
    stage_v15(name)
    stage_l1(name, cfg)
    stage_features(name)
    stage_v18(name)
    stage_v19(name)
    stage_v20f(name)
    stage_v23f(name, cfg)
    stage_v27f(name)

    import pipeline_v30
    r = pipeline_v30.select(name, dict(pipeline_v30.P30F))
    bounds = sorted(p['t'] for p in r['preds'])
    cj = json.loads((ROOT / f'runs/v27/{name}_cands.json').read_text())
    dur_pipe = float(cj['dur'])
    edges = [0.0] + bounds + [dur_pipe]
    segments = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1.0]

    files = cut_clips(video, segments, outdir / 'clips', args.reencode)
    result = dict(video=str(video), name=name, duration=dur_pipe,
                  boundaries=[round(b, 1) for b in bounds],
                  segments=[dict(index=i + 1, start=round(a, 1),
                                 end=round(b, 1), file=f)
                            for i, ((a, b), f) in
                            enumerate(zip(segments, files))],
                  config=cfg,
                  elapsed_sec=round(time.time() - t_all, 1))
    (outdir / 'boundaries.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=1))
    print(f'== 完了: 境界 {len(bounds)} 件 → 試合 {len(segments)} 区間 '
          f'({time.time() - t_all:.0f}s)', flush=True)
    for s in result['segments']:
        print(f"  試合{s['index']}: {fmt(s['start'])} - {fmt(s['end'])} "
              f"{s['file']}", flush=True)
    print(f'boundaries.json -> {outdir / "boundaries.json"}', flush=True)


if __name__ == '__main__':
    main()
