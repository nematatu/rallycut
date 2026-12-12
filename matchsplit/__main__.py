"""CLI entry point: split a fixed-camera badminton recording into per-game clips.

Usage:
    python -m matchsplit VIDEO.mp4 --out OUTDIR [--name NAME]
                         [--t1 SEC] [--reencode] [--config CONFIG.json]
                         [--model PATH] [--work-dir DIR] [--calibration-strict]
"""

import argparse
import json
import re
import time
from pathlib import Path

from .config import (
    DEFAULT_MODEL_PATH,
    P30F,
    calibrate_geometry,
    calibration_check,
    find_registered_config,
)
from .features import (
    add_local_identity,
    add_robust_gap_and_fb,
    build_stage_candidates,
    merge_vj_candidates,
)
from .identity import (
    assign_tracks,
    build_tracklets,
    compute_global_clusters,
    extract_torso_features,
    filter_candidates,
    select_block_players,
    select_global_players,
)
from .media import cut_clips, format_timestamp, probe_video
from .rallies import filtered_rallies, home_centers, joint_signal
from .selector import select_boundaries
from .tracking import baseline_rallies
from .yolo import detect_video_chunks


def _sanitize(stem):
    s = re.sub(r"[^0-9A-Za-z_]+", "_", stem).strip("_")
    return s or "video"


def run_pipeline(
    video,
    outdir,
    name=None,
    t1=None,
    reencode=False,
    config_path=None,
    model_path=DEFAULT_MODEL_PATH,
    work_dir=None,
    calibration_strict=False,
):
    """Execute the full match-splitting pipeline (P30F) end to end."""
    video = Path(video).resolve()
    if not video.exists():
        raise FileNotFoundError(video)
    name = name or _sanitize(video.stem)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir) if work_dir else outdir / ".work" / name
    work.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    dur_full, width, height = probe_video(video)
    dur = dur_full if t1 is None else min(t1, dur_full)
    print(
        f"video: {video.name} {width}x{height} {dur_full:.0f}s (target {dur:.0f}s) name={name}",
        flush=True,
    )

    # 1. Resumable chunked YOLO detection (3fps, 300s blocks)
    det = detect_video_chunks(video, work, dur_full, t1=t1, model_path=model_path)

    # 2. Geometry calibration + calibration guard
    if config_path:
        cfg = json.loads(Path(config_path).read_text())
        cfg.setdefault("bands", [])
        print(
            f"geometry: --config min_h={cfg['min_h']} y2_min={cfg['y2_min']} y2_max={cfg['y2_max']}",
            flush=True,
        )
        cal = calibrate_geometry(det, height)
        ok, msgs = calibration_check(cal, cfg)
        for m in msgs:
            print(m, flush=True)
        if not ok and calibration_strict:
            raise SystemExit(
                "Aborted by calibration guard (--calibration-strict). "
                "Check divergence between calibrated and registered geometry."
            )
    else:
        reg = find_registered_config(name)
        if reg is not None:
            print(
                f"CALIBRATION WARNING: registered config exists at {reg} but --config was not passed. "
                f"Using auto-calibration. Pass --config {reg} to use registered geometry.",
                flush=True,
            )
        cfg = calibrate_geometry(det, height)
        print(
            f"geometry: min_h={cfg['min_h']} y2_min={cfg['y2_min']} y2_max={cfg['y2_max']}",
            flush=True,
        )
    (work / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))

    # 3. Torso HSV extraction, tracklets, global & block identity clustering
    feat_data = extract_torso_features(video, det, out_path=work / "feats.npz")
    times, base_tracks, base_rallies = baseline_rallies(det, cfg)
    _, cands = filter_candidates(feat_data, cfg)
    tracklets = build_tracklets(times, cands)
    print(f"identity: tracklets={len(tracklets)}", flush=True)

    cluster_stats, cents, dt = compute_global_clusters(times, tracklets, base_tracks)
    global_sel = select_global_players(cluster_stats)
    global_tracks, _, _ = assign_tracks(times, cands, global_sel, cents)
    print(f"identity: clusters={len(cluster_stats)} global_players={global_sel}", flush=True)

    # 4. Global L1 rallies + global candidates
    rallies_global, n_zero, n_tot = filtered_rallies(times, base_tracks, cands, cents, global_sel)
    print(
        f"L1(global): rallies={len(rallies_global)} (base={len(base_rallies)}) "
        f"filtered={n_zero}/{n_tot}",
        flush=True,
    )
    c_global = build_stage_candidates(
        name, times, rallies_global, times, global_tracks, global_sel, cents
    )

    # 5. Block-adaptive player identity + block L1 rallies + block candidates
    block_sel, blocks = select_block_players(times, cluster_stats, base_rallies, dt)
    block_tracks, _, _ = assign_tracks(times, cands, block_sel, cents)
    rallies_block, _, _ = filtered_rallies(times, base_tracks, cands, cents, block_sel)
    print(
        f"L1(block): blocks={len(blocks)} players={len(block_sel)} rallies={len(rallies_block)}",
        flush=True,
    )
    c_block = build_stage_candidates(
        name,
        times,
        rallies_block,
        times,
        block_tracks,
        block_sel,
        cents,
        include_rally_dur=True,
    )

    # 6. Joint-activity signal + V/J candidate merge
    centers = home_centers(times, block_tracks, rallies_block)
    joint, _, _ = joint_signal(times, block_tracks, centers)
    merged = merge_vj_candidates(
        c_global,
        c_block,
        times,
        joint,
        rallies_global,
        rallies_block,
        block_tracks,
        block_sel,
        cents,
    )

    # 7. Robust union-rally gap + direct HSV fallback + segment-local identity
    add_robust_gap_and_fb(
        merged, rallies_global, rallies_block, global_tracks, global_sel, cents, feat_data, cfg
    )
    add_local_identity(merged, rallies_global, rallies_block, times, tracklets, seg_gap=60.0)

    # 8. P30F boundary selection
    sel_result = select_boundaries(
        merged, rallies_global, rallies_block, times, global_tracks, params=dict(P30F)
    )
    bounds = sorted(p["t"] for p in sel_result["preds"])
    dur_pipe = float(merged["dur"])
    edges = [0.0] + bounds + [dur_pipe]
    segments = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1.0]

    # 9. Cut clips & write boundaries.json
    files = cut_clips(video, segments, outdir / "clips", reencode=reencode)
    result = dict(
        video=str(video),
        name=name,
        duration=dur_pipe,
        boundaries=[round(b, 1) for b in bounds],
        segments=[
            dict(index=i + 1, start=round(a, 1), end=round(b, 1), file=f)
            for i, ((a, b), f) in enumerate(zip(segments, files))
        ],
        config=cfg,
        elapsed_sec=round(time.time() - t_all, 1),
    )
    out_json = outdir / "boundaries.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(
        f"== done: {len(bounds)} boundaries -> {len(segments)} games "
        f"({time.time() - t_all:.0f}s)",
        flush=True,
    )
    for s in result["segments"]:
        print(
            f"  game {s['index']}: {format_timestamp(s['start'])} - "
            f"{format_timestamp(s['end'])} {s['file']}",
            flush=True,
        )
    print(f"boundaries.json -> {out_json}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(
        prog="python -m matchsplit",
        description="Split a fixed-camera badminton practice video into per-game clips (P30F).",
    )
    ap.add_argument("video", help="Input video file")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--name", default=None, help="Internal run name (default: video stem)")
    ap.add_argument("--t1", type=float, default=None, help="Process up to this timestamp in seconds")
    ap.add_argument("--reencode", action="store_true", help="Re-encode for frame-accurate cuts")
    ap.add_argument("--config", default=None, help="Registered camera geometry JSON")
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to yolov8n.onnx")
    ap.add_argument("--work-dir", default=None, help="Cache directory for intermediate chunks")
    ap.add_argument(
        "--calibration-strict",
        action="store_true",
        help="Abort if auto-calibrated geometry diverges from --config",
    )
    args = ap.parse_args()
    run_pipeline(
        video=args.video,
        outdir=args.out,
        name=args.name,
        t1=args.t1,
        reencode=args.reencode,
        config_path=args.config,
        model_path=args.model,
        work_dir=args.work_dir,
        calibration_strict=args.calibration_strict,
    )


if __name__ == "__main__":
    main()
