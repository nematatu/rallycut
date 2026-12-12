"""Frozen pipeline parameters, geometry auto-calibration, and calibration guard."""

from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "data" / "configs"
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "yolov8n.onnx"

# Layer 1 rally detection parameters
L1_PARAMS = dict(act_v=0.4, gap=1.2, min_rally=1.8, smooth_k=3)

# Low-activity region & long-segment candidate generation parameters
REGION_BASE = dict(
    win=20,
    thr=0.5,
    min_len=15,
    cnt_region=28,
    cnt_longseg=22,
    ls_pct=97.5,
    ls_min=16.0,
    walk_seg=6.0,
    walk_gap=8.0,
)

# Court mask estimation parameters
MASK_PARAMS = dict(mask_mode="none", cover=0.85)

# Tracklet linking, clustering, and identity assignment parameters
LINK_PARAMS = dict(max_dist_h=1.8, w_hist=1.5, cost_thr=2.0, hist_cap=0.55, min_len=5)
MERGE_THR = 0.30
FRAG_THR = 0.55
OVERLAP_FRAMES = 3
OVERLAP_DIST_H = 1.2
ASSIGN_PARAMS = dict(corr_min=0.50, pos_w=0.35, pos_cap=3.0, pos_memory_sec=10.0)
GLOBAL_SEL = dict(court_min=150.0, spd_min=0.15, spread_min=60.0, kmax=6)
BLOCK_QUAL = dict(spd_min=0.15, spread_min=60.0)
BLOCK_PARAMS = dict(gap=60.0, min_block=240.0, court_min=45.0, kmax=6)

# Joint-activity L1 split parameters
JOINT_PARAMS = dict(joint_lo=0.35, split_dur=3.0, win=2.5, min_piece=1.2)

# Frozen boundary selector configuration (P30F)
P30F = {
    "a_id_veto": "off",
    "chain": 30.0,
    "cnt_fb_mode": "rescue",
    "cnt_long": 30,
    "cnt_match": 20,
    "cnt_mode": "rescue",
    "cnt_rescue_ratio": 2.0,
    "cnt_swap": 20,
    "cnt_u_mode": "pred",
    "cold_pos": True,
    "cold_post_gap": 120.0,
    "cold_post_horizon": 1200.0,
    "cold_post_min": 20,
    "cold_swap_neg": False,
    "contra_thr": 0.12,
    "defer": False,
    "dwA_gap": 45.0,
    "dwB_turn": 0.0,
    "dwJ_turn": 0.2,
    "dwM_turn": 0.0,
    "endwin": True,
    "endwin_gap_min": 200.0,
    "endwin_margin": 15.0,
    "fb_match": False,
    "fb_n_min": 20,
    "fb_nm_min": 8,
    "fb_nm_route": 1,
    "fb_swap": False,
    "fb_swap_thr": 0.5,
    "fb_turn_thr": 0.55,
    "fb_waive": True,
    "gap_b_hi": 240.0,
    "gap_b_lo": 60.0,
    "gap_long": 60.0,
    "gap_match": 25.0,
    "gap_mode": "orig",
    "group_tol": 15.0,
    "j_ctx_kz": 1.5,
    "j_ctx_mode": "pos",
    "j_ctx_on_min": 0.5,
    "j_ctx_pre_min": 50,
    "j_id_veto": "lineg",
    "j_lull_min": 8.0,
    "j_merge": True,
    "j_norm": "div",
    "j_norm_floor": 0.35,
    "j_norm_q": 75.0,
    "j_norm_qual_only": True,
    "j_norm_scope": "all",
    "j_regroup": False,
    "j_swap": False,
    "j_swap_lull": 3.0,
    "j_veto_swap_max": 0.0,
    "j_veto_waive_nm": 4,
    "li_cnt_swap": None,
    "li_gap_hi": None,
    "li_gate": "video",
    "li_gate_mode": "tiered",
    "li_health_hi": 0.055,
    "li_health_lo": 0.035,
    "li_health_thr": 0.035,
    "li_match": True,
    "li_match_sameseg": True,
    "li_mid_qual_play_strict": True,
    "li_mid_routes": "A",
    "li_mid_turn_scale": 1.0,
    "li_mid_turn_swap_min": 0.35,
    "li_mid_turn_swap_min_ns": 0.6,
    "li_pred_full": False,
    "li_pred_mode": "member",
    "li_qual_play_strict": True,
    "li_swap": True,
    "li_turn_src": "member",
    "li_turn_swap_min": 0.2,
    "li_veto_mode": "sig",
    "loc_cap": 1,
    "loc_full": 0.9,
    "loc_gate": True,
    "loc_mid": 0.4,
    "lull_b_min": 5.0,
    "lull_strong": 15.0,
    "match_neg_thr": 0.1,
    "min_seg": 240.0,
    "nb_gap": 50.0,
    "nb_min": 120.0,
    "nb_on": False,
    "norm_cap": 1.0,
    "norm_floor": 0.35,
    "norm_mode": "none",
    "norm_q": 75.0,
    "patho_thr": 300.0,
    "pos_corr": True,
    "pos_corr_gap_min": 300.0,
    "pos_corr_max_shift": 40.0,
    "pos_corr_types": ("contra",),
    "pos_corr_win": 45.0,
    "promo_cnt_min": 26,
    "q_span_min": 25.0,
    "r2_depth_alt": 0.2,
    "r2_len_min": 18,
    "r_depth_alt": 0.15,
    "r_len_min": 25,
    "refractory": 45.0,
    "rel_hi": 0.35,
    "rel_lo": 0.13,
    "rel_stat": "q25",
    "rest_match": 10,
    "sb_gap_src": "robust",
    "sb_jblock": True,
    "sb_mode": "v26",
    "sb_on": True,
    "sb_patho_min": 600.0,
    "sb_tol": 20.0,
    "soloL_cnt_mode": "u",
    "soloL_cnt_u_min": 16,
    "soloL_turn_min": 0.5,
    "soloT_cnt_u_min": 14,
    "soloT_gap_hi": 360.0,
    "soloT_li_turn_min": 0.5,
    "soloT_turn_min": 0.6,
    "solo_on": True,
    "solo_types": ("contra",),
    "struct_cnt_min": 16,
    "struct_contra": True,
    "struct_contra_swap": 0.1,
    "struct_contra_turn": 0.15,
    "struct_ctx_guard": True,
    "struct_d_min": 0.5,
    "struct_gap_min": 40.0,
    "struct_lookahead": False,
    "struct_next_cnt_hi": 70,
    "struct_next_cnt_lo": 12,
    "struct_next_dur_hi": 1500.0,
    "struct_next_dur_lo": 240.0,
    "struct_on": False,
    "struct_rest_max": 10,
    "struct_seg_min": 240.0,
    "struct_weak_turn": 0.0,
    "swapA_gap_hi": 360.0,
    "swapA_sb2": True,
    "swapA_sb2_q": 0.6,
    "swapA_sb2_win": 180.0,
    "swapB_gap_hi": 240.0,
    "swap_conclusive": 0.9,
    "swap_thr": 0.5,
    "swap_veto": 0.25,
    "tail_fbpost_max": 20,
    "tail_gap_min": 90.0,
    "tail_margin": 15.0,
    "tail_n_after_max": None,
    "tail_on": True,
    "tail_pre_min": 2,
    "tail_turn_min": 0.85,
    "turn_b": 0.6,
    "turn_conclusive": 0.15,
    "turn_long_min": 0.4,
    "turn_match": 0.65,
    "turn_match_after": 0.85,
    "turn_strong": 0.1,
    "turn_swap_min": 0.3,
    "turn_thr_scale": 1.0,
    "under_thr": 0.99,
    "use_conclusive": True,
    "use_tierA": True,
    "use_tierB": True,
    "veto_mode": "mg",
    "veto_nm": 2,
    "waive_swapfrac": 0.3,
    "x_gap_min": 120.0,
    "x_nm_max": 1,
    "x_npost_min": 1,
    "x_npre_min": 3,
    "x_on": True,
    "x_turn": 0.9,
}

# Calibration guard thresholds
CAL_MIN_H_TOL = 10
CAL_Y2_TOL = 15


def calibrate_geometry(det, height):
    """Self-calibrate (min_h, y2_min, y2_max) from high-confidence detections."""
    boxes, counts = det["boxes"], det["counts"]
    hs, y2s = [], []
    for i in range(len(det["times"])):
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            if cf < 0.4:
                continue
            hs.append(y2 - y1)
            y2s.append(y2)
    hs_arr, y2s_arr = np.array(hs), np.array(y2s)
    if len(hs_arr) < 100:
        raise ValueError(f"Too few detections for geometry calibration ({len(hs_arr)})")
    min_h = max(5, int(round(np.percentile(hs_arr, 1))) - 10)
    y2_min = max(0, int(round(np.percentile(y2s_arr, 1))) - 13)
    cfg = dict(
        min_h=min_h,
        y2_min=y2_min,
        y2_max=height,
        bands=[],
        geometry_note=(
            f"Auto-calibrated from {len(hs_arr)} detections (conf>=0.4): "
            f"h p1={np.percentile(hs_arr, 1):.0f}, y2 p1={np.percentile(y2s_arr, 1):.0f} "
            f"(min_h=h_p1-10, y2_min=y2_p1-13, y2_max={height})"
        ),
    )
    return cfg


def calibration_check(calibrated, registered):
    """Compare auto-calibrated geometry against a registered camera config.

    Returns ``(ok, warning_messages)``.
    """
    msgs = []
    dh = int(registered["min_h"]) - int(calibrated["min_h"])
    dy = int(registered["y2_min"]) - int(calibrated["y2_min"])
    if abs(dh) >= CAL_MIN_H_TOL:
        msgs.append(
            f"CALIBRATION WARNING: min_h divergence Δ={dh} "
            f"(calibrated {calibrated['min_h']} vs registered {registered['min_h']})"
        )
    if abs(dy) >= CAL_Y2_TOL:
        msgs.append(
            f"CALIBRATION WARNING: y2_min divergence Δ={dy} "
            f"(calibrated {calibrated['y2_min']} vs registered {registered['y2_min']})"
        )
    return (not msgs), msgs


def find_registered_config(name):
    """Return path to a registered camera config JSON if one exists, else None."""
    p = CONFIGS_DIR / f"{name}.json"
    return p if p.exists() else None
