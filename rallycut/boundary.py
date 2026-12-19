"""Physics-based directional boundary refinement for fixed-camera rallies.

Uses scale-invariant kinematic features (hip acceleration, vertical split-step/lunge
velocity, hip-relative 2D wrist and ankle speeds, path tortuosity, straight-line
dropped-arm walking, prolonged court-wide standing, alternating near/far play, and
baseline-calibrated audio attacks) to trim pre-serve standing and post-rally walking
tails inward without dropping, splitting, or merging detected rallies.
"""

from dataclasses import dataclass

import numpy as np

from .pose import FPS

# Folded L2-regularized linear weights fit exclusively on public fixed-camera
# benchmark datasets (batch1, batch2, doubles, gym150, demo_huji).
# Causal P_start uses past 1.6s context (no future lookahead -> crisp serve starts).
# Anti-causal P_end uses future 1.6s context (no past lookback -> crisp rally ends).
_START_COEF = np.array(
    [
        1.12011, 1.99088, 1.39771, -1.87312, -0.53699, 0.57367, 0.86279,
        1.56686, -1.34082, 0.21830, 0.53808, 0.07962, -0.09624, -0.59305,
        0.57651, 0.22491, 2.34479, -0.00463, 1.11247,
    ],
    dtype=np.float64,
)
_START_BIAS = -2.48660

_END_COEF = np.array(
    [
        0.88682, 1.63550, 1.07471, -2.02092, -0.40939, 0.56541, 0.69990,
        1.66203, -1.03723, -0.13766, 0.37875, 0.15249, -0.00486, -0.66853,
        0.53458, 0.18819, 2.57693, 0.03554, 2.78107,
    ],
    dtype=np.float64,
)
_END_BIAS = -2.88166


def _rmean(x, w):
    if w <= 1 or len(x) == 0:
        return x.copy()
    k = np.ones(w, dtype=np.float64) / w
    pl = w // 2
    pr = w - 1 - pl
    return np.convolve(np.pad(x, (pl, pr), mode="edge"), k, mode="valid")


def _rmax(x, w):
    if w <= 1 or len(x) == 0:
        return x.copy()
    n = len(x)
    pl = w // 2
    pr = w - 1 - pl
    xp = np.pad(x, (pl, pr), mode="edge")
    s = xp.strides[0]
    return np.lib.stride_tricks.as_strided(xp, shape=(n, w), strides=(s, s)).max(axis=1)


def quiet_windows(impacts):
    """Isolated handling noises should not disable silent play detection for a match."""
    radius = 15 * FPS
    return _rmax(impacts, 2 * radius + 1) <= 0.65


def _past_mean(x, w):
    k = np.ones(w, dtype=np.float64) / w
    return np.convolve(np.pad(x, (w - 1, 0), mode="edge"), k, mode="valid")


def _future_mean(x, w):
    k = np.ones(w, dtype=np.float64) / w
    return np.convolve(np.pad(x, (0, w - 1), mode="edge"), k, mode="valid")


def _norm_v(x, floor=0.35):
    p95 = max(float(np.percentile(x, 95)), floor) if len(x) else floor
    return np.clip(x / p95, 0.0, 1.5)


def _groups(indices, gap):
    if len(indices):
        yield from np.split(indices, np.flatnonzero(np.diff(indices) > gap) + 1)


def static_seats(frames):
    """Detect stationary non-player seats (line judges, umpires, railing/sideline crowds)."""
    n = len(frames)
    if n < 200:
        return []
    grid16 = {}
    grid48 = {}
    for frame in frames:
        s16 = set()
        s48 = set()
        for row in frame:
            x, y, _w, h, _conf = row[:5]
            if not (25 < h < 340 and 85 < x < 555 and 170 < y < 480):
                continue
            c16 = (int(x // 16), int(y // 16))
            if c16 not in s16:
                s16.add(c16)
                grid16[c16] = grid16.get(c16, 0) + 1
            if y >= 410:
                for dx in (0, 24):
                    for dy in (0, 16):
                        c48 = (int((x + dx) // 48), int((y + dy) // 32), dx, dy)
                        if c48 not in s48:
                            s48.add(c48)
                            grid48[c48] = grid48.get(c48, 0) + 1
    seats = []
    for (gx, gy), cnt in grid16.items():
        if cnt >= 0.45 * n:
            seats.append((gx * 16 + 8.0, gy * 16 + 8.0, 14.0))
    for (gx, gy, dx, dy), cnt in grid48.items():
        if cnt >= 0.50 * n:
            seats.append((gx * 48 + 24.0 - dx, gy * 32 + 16.0 - dy, 26.0))
    return seats


def _on_seat(x, y, seats):
    for sx, sy, sr in seats:
        if abs(x - sx) <= sr and abs(y - sy) <= sr:
            return True
    return False


@dataclass
class Court:
    players: list
    median_height: float
    edge_height: np.ndarray
    pickup_bow: np.ndarray


def parse_court(frames, *, is_fixed_cam):
    """Filter players once for both movement scoring and boundary tracking."""
    n = len(frames)
    seats = static_seats(frames) if is_fixed_cam else []

    top_hs = []
    parsed = []
    edge_height = np.zeros(n)
    pickup_bow = np.zeros(n)

    pre_hs = []
    for frame in frames:
        best_h = 0.0
        for row in frame:
            x, y, _w, h, _conf = row[:5]
            if 32 < h < 390 and 85 < x < 555 and 170 < y < 480 and h > best_h:
                best_h = h
        if best_h > 0:
            pre_hs.append(best_h)
    close_baseline = (
        is_fixed_cam and len(pre_hs) >= 50 and float(np.median(pre_hs)) >= 225.0
    )
    pre_med_h = float(np.median(pre_hs)) if pre_hs else 100.0

    for fi, frame in enumerate(frames):
        cands = []
        for row in frame:
            x, y, _w, h, _conf = row[:5]
            if not (32 < h < 390 and 170 < y < 480):
                continue
            in_x = 85 < x < 555 or (
                close_baseline and 20 < x < 620 and h >= 0.65 * pre_med_h
            )
            if not in_x:
                if 15 < x <= 85 or 555 <= x < 625:
                    edge_height[fi] = max(edge_height[fi], h)
                continue
            if seats and _on_seat(x, y, seats):
                continue
            p = row[5:].reshape(17, 3)
            if min(p[11, 2] + p[12, 2], p[15, 2] + p[16, 2]) < 2 * 0.42:
                continue
            sh, hip, kn, ft = ((p[j, :2] + p[j + 1, :2]) * 0.5 for j in (5, 11, 13, 15))
            torso_px = hip[1] - sh[1]
            if ft[1] < hip[1] + 0.2 * h:
                continue
            arms_h = max(
                [(p[i - 4, 1] - p[i, 1]) / h for i in (9, 10) if p[i, 2] > 0.4],
                default=-0.3,
            )
            low_w_h = max(
                [(p[wi, 1] - hip[1]) / h for wi in (9, 10) if p[wi, 2] > 0.35],
                default=-0.5,
            )
            if torso_px < 0.23 * h and low_w_h > 0.08 and arms_h < -0.15:
                pickup_bow[fi] = 1.0
            if torso_px < 0.10 * h:
                continue
            if (
                torso_px > 0.41 * h
                and (kn[1] - hip[1]) < 0.08 * h
                and (ft[1] - hip[1]) < 0.68 * torso_px
            ):
                continue
            sz = max(0.82 * h, 1.17 * (ft[1] - sh[1]))
            cands.append((sz, hip, p))
        cands.sort(key=lambda a: -a[0])
        if cands:
            top_hs.append(cands[0][0])
        parsed.append(cands)

    med_h = float(np.median(top_hs)) if top_hs else 100.0
    h_cap = 1.55 * med_h if (is_fixed_cam and len(top_hs) >= 50) else 1e9

    for i, cands in enumerate(parsed):
        parsed[i] = [c for c in cands if c[0] <= h_cap][:4]
    return Court(parsed, med_h, edge_height, pickup_bow)


def analyze_boundaries(
    frames,
    impacts,
    is_fixed_cam=True,
    *,
    cut_frames=(),
    return_still=False,
    court=None,
    quiet_mask=None,
):
    """Compute directional play probabilities (p_start, p_end) and rest masks."""
    n = len(frames)
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return (z, z, z, z, z, z, z) if return_still else (z, z, z, z, z, z)
    cut_set = set(cut_frames)
    if court is None:
        court = parse_court(frames, is_fixed_cam=is_fixed_cam)
    med_h = court.median_height
    edge_act = (court.edge_height > 75).astype(float)
    pickup_bow = court.pickup_bow

    prev = []  # (tid, sz, hip, vel, p)
    next_id = 0
    by_tid = {}
    per_frame = []
    raw_clean = np.zeros(n)
    near_act = np.zeros(n)
    far_act = np.zeros(n)

    for fi, valid in enumerate(court.players):
        if cut_set and fi in cut_set:
            prev = []
        pairs = []
        for ci, c in enumerate(valid):
            for pi, pr in enumerate(prev):
                d = float(np.linalg.norm(pr[2] - c[1]) / c[0] + 0.18 * abs(pr[1] / c[0] - 1))
                if d < 0.90:
                    pairs.append((d, ci, pi))
        pairs.sort()
        uc, up, matched = set(), set(), {}
        for _d, ci, pi in pairs:
            if ci not in uc and pi not in up:
                uc.add(ci)
                up.add(pi)
                matched[ci] = pi

        cur = []
        finfo = []
        max_h = valid[0][0] if valid else 0.0
        min_r = 0.24 if len(valid) == 2 else 0.35
        scs = []

        for ci, (sz, hip, p) in enumerate(valid):
            wide = float(np.linalg.norm(p[15, :2] - p[16, :2]) / sz)
            knees = float(abs(p[13, 0] - p[14, 0]) / sz)
            arms = max(
                [(p[i - 4, 1] - p[i, 1]) / sz for i in (9, 10) if p[i, 2] > 0.4],
                default=-0.3,
            )
            vel = np.zeros(2)
            sp = acc = v_y = w2d = ank_sp = 0.0
            if ci in matched:
                tid, oh, opos, ovel, op = prev[matched[ci]]
                vel = (hip - opos) / sz * FPS
                sp = float(np.linalg.norm(vel))
                v_y = abs(float(vel[1]))
                acc = float(np.linalg.norm(vel - ovel))
                w_vels = [
                    float(np.linalg.norm((p[wi, :2] - hip) / sz - (op[wi, :2] - opos) / oh) * FPS)
                    for wi in (9, 10)
                    if p[wi, 2] > 0.4 and op[wi, 2] > 0.4
                ]
                w2d = max(w_vels, default=0.0)
                a_vels = [
                    float(np.linalg.norm((p[ai, :2] - hip) / sz - (op[ai, :2] - opos) / oh) * FPS)
                    for ai in (15, 16)
                    if p[ai, 2] > 0.4 and op[ai, 2] > 0.4
                ]
                ank_sp = max(a_vels, default=0.0)
            else:
                tid = next_id
                next_id += 1
            cur.append((tid, sz, hip, vel, p))

            if sz >= min_r * max_h:
                st = float(np.clip((wide + 0.65 * knees - 0.38) * 3, 0, 1))
                sw = float(np.clip((arms + 0.1) * 3, 0, 1))
                bu = float(np.clip((sp - 0.55) * 1.6, 0, 1))
                sc = 0.65 * st + 0.22 * sw + 0.42 * bu
                scs.append(sc)
                rec = dict(
                    tid=tid, h=sz, hip=hip, arms=arms,
                    sp=min(sp, 4.0), acc=min(acc, 4.0), v_y=min(v_y, 3.0),
                    w2d=min(w2d, 5.0), ank=min(ank_sp, 5.0),
                    st=st, sw=sw,
                )
                finfo.append(rec)
                by_tid.setdefault(tid, []).append((fi, rec))
                act_v = (
                    0.45 * st
                    + 0.40 * sw
                    + 0.45 * min(acc, 2.5) / 2.5
                    + 0.30 * min(w2d, 3.0) / 3.0
                )
                if sz >= 0.72 * med_h:
                    near_act[fi] = max(near_act[fi], act_v)
                else:
                    far_act[fi] = max(far_act[fi], act_v)
        prev = cur
        per_frame.append(finfo)
        scs.sort(reverse=True)
        raw_clean[fi] = sum(scs[:2])

    # Track-level tortuosity, straight-line walking, and prolonged motionless states
    tort_s = np.zeros(n)
    walk_s = np.zeros(n)
    frozen_s = np.zeros(n)
    tid_walk_strict = set()
    tid_still_win = set()

    # A distant player chasing a shuttle can move straight with both wrists
    # below shoulder level. Without impact cues, avoid trimming fast footwork
    # as a walk. Speeds are measured in player heights per second.
    if quiet_mask is None and is_fixed_cam:
        quiet_mask = quiet_windows(impacts)
    for tid, pts in by_tid.items():
        m = len(pts)
        if m < 4:
            continue
        fis = np.array([p[0] for p in pts])
        hips = np.array([p[1]["hip"] for p in pts])
        hs = np.array([p[1]["h"] for p in pts])
        arms_a = np.array([p[1]["arms"] for p in pts])
        accs_a = np.array([p[1]["acc"] for p in pts])
        sps_a = np.array([p[1]["sp"] for p in pts])
        w2d_a = np.array([p[1]["w2d"] for p in pts])
        for i in range(m):
            fi = int(fis[i])
            lo_s, hi_s = max(0, i - 2), min(m - 1, i + 2)
            if hi_s - lo_s >= 3 and fis[hi_s] - fis[lo_s] <= (hi_s - lo_s) + 2:
                seg_h = hips[lo_s : hi_s + 1]
                h_med_s = float(np.median(hs[lo_s : hi_s + 1]))
                rad = float(np.linalg.norm(seg_h - seg_h.mean(0), axis=1).max())
                if rad < 0.16 * h_med_s and float(arms_a[lo_s : hi_s + 1].max()) < -0.08:
                    tid_still_win.add((tid, fi))
            lo, hi = max(0, i - 3), min(m - 1, i + 3)
            if hi - lo >= 3 and fis[hi] - fis[lo] <= (hi - lo) + 2:
                plen = float(np.linalg.norm(np.diff(hips[lo : hi + 1], axis=0), axis=1).sum())
                disp = float(np.linalg.norm(hips[hi] - hips[lo]))
                h_med = float(np.median(hs[lo : hi + 1]))
                excess = (plen - disp) / (h_med * max(1, hi - lo) / FPS + 1e-6)
                if excess > tort_s[fi]:
                    tort_s[fi] = min(excess, 3.0)
                eff = disp / (plen + 1e-6)
                ndisp = disp / (h_med + 1e-6)
                med_arms = float(np.median(arms_a[lo : hi + 1]))
                med_acc = float(np.median(accs_a[lo : hi + 1]))
                med_sp = float(np.median(sps_a[lo : hi + 1]))
                if eff > 0.78 and ndisp > 0.30 and med_arms < -0.10 and med_acc < 1.15 and med_sp < 1.70:
                    walk_s[fi] = max(walk_s[fi], eff)
                # When several people cross, apparent speed alone is unreliable
                # because the tracker can switch between nearby people.
                solo_chase = (
                    quiet_mask is not None
                    and quiet_mask[fi]
                    and len(per_frame[fi]) == 1
                    and med_sp >= 1.25
                )
                if (
                    eff > 0.80
                    and ndisp > 0.35
                    and med_arms < -0.14
                    and float(arms_a[lo : hi + 1].max()) < -0.05
                    and med_acc < 1.05
                    and med_sp < 1.65
                    and not solo_chase
                ):
                    tid_walk_strict.add((tid, fi))
            lo2, hi2 = max(0, i - 4), min(m - 1, i + 4)
            if (
                hi2 - lo2 >= 7
                and fis[hi2] - fis[lo2] <= (hi2 - lo2) + 2
                and float(sps_a[lo2 : hi2 + 1].max()) < 0.42
                and float(accs_a[lo2 : hi2 + 1].max()) < 0.50
                and float(w2d_a[lo2 : hi2 + 1].max()) < 0.65
                and float(arms_a[lo2 : hi2 + 1].max()) < -0.08
            ):
                frozen_s[fi] = 1.0

    sp1 = np.zeros(n)
    acc1 = np.zeros(n)
    vy1 = np.zeros(n)
    st1 = np.zeros(n)
    st2 = np.zeros(n)
    sw1 = np.zeros(n)
    w2d1 = np.zeros(n)
    ank1 = np.zeros(n)
    max_arms = np.full(n, -0.3)
    walk_only = np.zeros(n)
    all_walk = np.zeros(n)

    for fi, finfo in enumerate(per_frame):
        if not finfo:
            continue
        sp1[fi] = max(p["sp"] for p in finfo)
        acc1[fi] = max(p["acc"] for p in finfo)
        vy1[fi] = max(p["v_y"] for p in finfo)
        sts = sorted((p["st"] for p in finfo), reverse=True)
        st1[fi] = sts[0]
        st2[fi] = sts[1] if len(sts) > 1 else 0.0
        sw1[fi] = max(p["sw"] for p in finfo)
        w2d1[fi] = max(p["w2d"] for p in finfo)
        ank1[fi] = max(p["ank"] for p in finfo)
        max_arms[fi] = max(p["arms"] for p in finfo)
        if walk_s[fi] > 0.78 and sw1[fi] < 0.15 and acc1[fi] < 1.15:
            walk_only[fi] = 1.0
        movers = [p for p in finfo if p["sp"] > 0.40 or p["acc"] > 0.60 or p["arms"] > -0.08]
        if movers and all((p["tid"], fi) in tid_walk_strict for p in movers):
            all_walk[fi] = 1.0

    n_vis = np.array([len(f) for f in per_frame], dtype=np.int32)
    calm = (
        (n_vis >= 1)
        & (edge_act < 0.5)
        & (sp1 < 0.45)
        & (acc1 < 0.55)
        & (w2d1 < 0.70)
        & (max_arms < -0.08)
    )
    all_frozen = np.zeros(n)
    for g in _groups(np.flatnonzero(calm), 1):
        if len(g) >= 8:
            all_frozen[g] = 1.0

    # Arm-agnostic hip-stillness mask (doubles players holding rackets up waiting for serve,
    # resilient to crowd applause impacts, tiny wrist jitter, and sideline spectator flicker).
    edge_chase = (edge_act >= 0.5) & (n_vis <= 1)
    fg_still = np.zeros(n, dtype=bool)
    for fi, finfo in enumerate(per_frame):
        if not finfo or edge_chase[fi]:
            continue
        max_h_f = max(p["h"] for p in finfo)
        fg = [p for p in finfo if p["h"] >= 0.50 * max_h_f]
        if fg and all((p["tid"], fi) in tid_still_win for p in fg):
            fg_still[fi] = True
    still = (n_vis >= 1) & (~edge_chase) & (sp1 < 0.45) & (acc1 < 0.70)
    all_still = np.zeros(n)
    for g in _groups(np.flatnonzero(still), 1):
        if len(g) >= 6:
            all_still[g] = 1.0
    for g in _groups(np.flatnonzero(still | fg_still), 2):
        if len(g) >= 12:
            all_still[int(g[0]) : int(g[-1]) + 1] = 1.0

    dyn = (1.0 - 0.85 * walk_only) * (
        0.40 * np.clip(sp1 - 0.4, 0, 2.5)
        + 0.65 * np.clip(acc1 - 0.4, 0, 2.5)
        + 0.35 * np.clip(w2d1 - 0.5, 0, 3.0)
        + 0.35 * np.clip(vy1 - 0.2, 0, 2.0)
    )
    inst_e = _norm_v(raw_clean, 0.55) * (1.0 - 0.5 * frozen_s) + 0.6 * _norm_v(dyn, 0.55)
    p_e8 = _past_mean(inst_e, 8)
    f_e8 = _future_mean(inst_e, 8)
    both_14 = np.minimum(_rmax(near_act, 7), _rmax(far_act, 7))

    imp_sm5 = _rmean(impacts, 5)
    imp_base = float(np.percentile(_rmean(impacts, 15), 30)) if np.any(impacts) else 0.0
    imp_r5 = np.clip(imp_sm5 - imp_base, 0.0, 1.0)

    base = np.column_stack(
        [
            _norm_v(_rmean(raw_clean, 3), 0.55),
            _norm_v(_rmean(raw_clean, 5), 0.55),
            _rmean(st1, 3),
            _rmean(st2, 3),
            _norm_v(_rmean(sp1, 3), 0.60),
            _norm_v(_rmean(acc1, 3), 0.60),
            _norm_v(_rmean(vy1, 3), 0.35),
            _norm_v(_rmean(w2d1, 3), 0.70),
            _norm_v(_rmean(ank1, 3), 0.70),
            _rmax(sw1, 5),
            _norm_v(_rmean(tort_s, 5), 0.30),
            _rmean(walk_only, 3),
            _rmean(frozen_s, 3),
            _norm_v(_rmean(dyn, 3), 0.55),
            _norm_v(_rmean(dyn, 5), 0.55),
            _norm_v(both_14, 0.35),
            imp_r5,
            _rmean(edge_act, 5),
        ]
    )
    xs = np.column_stack([base, p_e8])
    xe = np.column_stack([base, f_e8])
    ls = np.clip(xs @ _START_COEF + _START_BIAS, -15.0, 15.0)
    le = np.clip(xe @ _END_COEF + _END_BIAS, -15.0, 15.0)
    p_start = 1.0 / (1.0 + np.exp(-ls))
    p_end = 1.0 / (1.0 + np.exp(-le))
    if return_still:
        return p_start, p_end, all_frozen, all_walk, max_arms, pickup_bow, all_still
    return p_start, p_end, all_frozen, all_walk, max_arms, pickup_bow


def trim_spans(
    spans,
    far_protected,
    p_start,
    p_end,
    all_frozen,
    all_walk,
    duration,
    *,
    max_arms=None,
    pickup_bow=None,
    all_still=None,
    impacts=None,
    noisy_audio=False,
    th_s=0.68,
    th_e=0.60,
    pad_l=0.95,
    pad_r=0.82,
    snip_th=0.42,
):
    """Trim pre-serve waiting and post-rally walking tails inward on fixed-camera spans."""
    if not spans or len(p_start) == 0:
        return spans
    ps = np.convolve(np.pad(p_start, (1, 1), mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    pe = np.convolve(np.pad(p_end, (1, 1), mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    # Only suppress leading probability during frozen states that have not yet begun a serve.
    frozen_dead = (all_frozen > 0.5) & (pe < 0.55)
    ps_lead = ps * (1.0 - 0.75 * frozen_dead)
    has_real_play = float(p_start.max()) > 0.80

    trimmed = []
    for k, ((a, b), fe) in enumerate(zip(spans, far_protected)):
        i = max(0, int(round(a * FPS)))
        j = min(len(ps), int(round(b * FPS)))
        if j - i < 8:
            trimmed.append((a, b))
            continue
        # Reject non-rally spans:
        # 1) low directional play probability dominated by walking (mopping) or stillness;
        # 2) brief pure walking with dropped rackets and zero strong shuttle impacts;
        # 3) brief 100%-motionless standing spans inflated only by adjacent-court audio.
        if all_still is not None and has_real_play:
            ps_m = float(p_start[i:j].max())
            pe_m = float(p_end[i:j].max())
            aw_m = float(all_walk[i:j].mean())
            st_m = float(all_still[i:j].mean())
            if (
                ps_m < 0.70
                and pe_m < 0.66
                and (aw_m >= 0.30 or (j - i >= 15 and st_m >= 0.50))
            ):
                continue
            bow_cnt = int(np.sum(pickup_bow[i:j] > 0.5)) if pickup_bow is not None else 0
            if (
                b - a < 4.0
                and (
                    (
                        aw_m >= 0.50
                        and ps_m < 0.75
                        and pe_m < 0.72
                        and max_arms is not None
                        and float(max_arms[i:j].max(initial=-0.3)) < -0.05
                    )
                    or (bow_cnt >= 3 and aw_m >= 0.40)
                )
                and (
                    noisy_audio
                    or (
                        impacts is not None
                        and float(impacts[i:j].max(initial=0.0)) < 0.65
                    )
                )
            ):
                continue
            if (
                b - a < 3.5
                and st_m >= 0.90
                and ps_m < 0.80
                and pe_m < 0.76
                and (
                    noisy_audio
                    or (
                        max_arms is not None
                        and float(max_arms[i:j].max(initial=-0.3)) < 0.0
                    )
                )
            ):
                continue
        seg_s = ps_lead[i:j]
        seg_e = pe[i:j]
        seg_w = all_walk[i:j]
        seg_f = frozen_dead[i:j]
        seg_st = all_still[i:j] if all_still is not None else None
        seg_bow = pickup_bow[i:j] if pickup_bow is not None else None

        l_rel, r_rel = 0, len(seg_e)
        # 1a) Snip trailing walking/pickup tail separated by >= 1.0s low-probability valley.
        low_runs = [g for g in _groups(np.flatnonzero(seg_e < snip_th), 1) if len(g) >= 5]
        for lg in reversed(low_runs):
            g_start, g_end = int(lg[0]), int(lg[-1]) + 1
            if g_start >= 6 and len(seg_e) - g_end <= 24:
                tail_seg = seg_e[g_end:]
                has_pickup = (
                    seg_bow is not None
                    and 0 < len(tail_seg) <= 10
                    and bool(np.any(seg_bow[g_end:] > 0.5))
                    and float(tail_seg.mean()) < 0.65
                )
                if (
                    len(tail_seg) == 0
                    or (tail_seg.max() < 0.68 and tail_seg.mean() < 0.52)
                    or has_pickup
                ):
                    r_rel = g_start
                    break

        # 1a2) Snip trailing shuttle-pickup bow separated by a >= 0.6s dip in play probability.
        if seg_bow is not None and r_rel == len(seg_e):
            dip_runs = [g for g in _groups(np.flatnonzero(seg_e < 0.55), 1) if len(g) >= 3]
            for dg in reversed(dip_runs):
                d_start, d_end = int(dg[0]), int(dg[-1]) + 1
                if (
                    d_start >= 6
                    and 0 < len(seg_e) - d_end <= 14
                    and float(seg_e[:d_start].max()) >= 0.65
                    and int(np.sum(seg_bow[d_end:] > 0.5)) >= 2
                ):
                    r_rel = d_start
                    break

        # 1b) Snip trailing sustained straight-line dropped-arm walk (>= 1.0s) after a strong rally core.
        w_runs = [g for g in _groups(np.flatnonzero(seg_w[:r_rel] > 0.5), 2) if len(g) >= 5]
        for wg in reversed(w_runs):
            w_start, w_end = int(wg[0]), int(wg[-1]) + 1
            if w_start >= 6 and r_rel - w_end <= 20:
                pre_seg = seg_e[:w_start]
                walk_seg = seg_e[w_start:w_end]
                tail_seg = seg_e[w_end:r_rel]
                tail_clap = (
                    len(wg) >= 6
                    and pre_seg.max() >= 0.90
                    and walk_seg.mean() < 0.66
                    and 0 < len(tail_seg) <= 14
                    and tail_seg.max() < 0.85
                )
                if (
                    pre_seg.max() >= 0.72
                    and walk_seg.mean() < 0.72
                    and (
                        len(tail_seg) == 0
                        or (tail_seg.max() < 0.78 and tail_seg.mean() < 0.65)
                        or tail_clap
                    )
                ):
                    r_rel = w_start
                    break

        # 1c) Snip short pre-serve shuttle-pass blip separated from the rally by >= 1.0s court-wide stillness.
        f_runs = [g for g in _groups(np.flatnonzero(seg_f[:r_rel]), 1) if len(g) >= 5]
        for fg in f_runs:
            f_start, f_end = int(fg[0]), int(fg[-1]) + 1
            if 2 <= f_start <= 15 and f_end <= 28 and r_rel - f_end >= 8:
                if seg_s[f_end:r_rel].max() > 0.75:
                    l_rel = f_end
                    break

        # 1c2) Snip prolonged leading motionless/walking pre-serve waiting (>= 2.4s) before active play.
        if seg_st is not None:
            lead_idle = (seg_st[l_rel:r_rel] > 0.5) | (seg_w[l_rel:r_rel] > 0.5)
            st_runs = [g for g in _groups(np.flatnonzero(lead_idle), 2) if len(g) >= 12]
            for sg in st_runs:
                s_st = l_rel + int(sg[0])
                s_en = l_rel + int(sg[-1]) + 1
                imp_in = (
                    int(np.sum(impacts[i + s_st : i + s_en] > 0.65))
                    if impacts is not None
                    else 0
                )
                if (
                    s_st - l_rel <= 20
                    and s_en <= 75
                    and r_rel - s_en >= 8
                    and imp_in < 0.15 * len(sg)
                    and float(seg_st[s_st:s_en].mean()) >= 0.78
                    and float(ps[i + s_en : i + r_rel].max(initial=0.0)) > 0.82
                    and float(seg_st[s_en:r_rel].mean()) < 0.60
                    and (
                        len(sg) >= 20
                        or float(ps[i + s_st : i + s_en].max(initial=0.0))
                        <= float(ps[i + s_en : i + r_rel].max(initial=0.0))
                    )
                ):
                    l_rel = s_en
                else:
                    break

        core_s = seg_s[l_rel:r_rel]
        ts = min(th_s, 0.74 * float(core_s.max()))
        hi_l = np.flatnonzero(core_s >= ts)
        if hi_l.size:
            runs = list(_groups(hi_l, 1))
            first_idx = int(runs[0][0])
            # 1d) Skip a short pre-serve pickup/walk blip followed by a walking + dropped-racket gap.
            if max_arms is not None and len(runs) >= 2:
                r0, r1 = runs[0], runs[1]
                g0, g1 = int(r0[-1]) + 1, int(r1[0])
                gap = g1 - g0
                if (
                    len(r0) <= 6
                    and gap >= 3
                    and g1 <= 28
                    and float(core_s[r0].max()) < 0.88
                    and len(r1) >= 6
                    and float(core_s[r1].max()) > 0.85
                ):
                    gap_aw = float(all_walk[i + l_rel + g0 : i + l_rel + g1].sum())
                    gap_arms = float(
                        max_arms[i + l_rel + g0 : i + l_rel + g1].max(initial=-0.3)
                    )
                    if gap_aw >= 1.0 and gap_arms <= -0.10:
                        first_idx = int(r1[0])
            new_l = l_rel + first_idx
            while new_l < r_rel - 4 and (
                frozen_dead[i + new_l]
                or (
                    seg_st is not None
                    and seg_st[new_l] > 0.5
                    and ps[i + new_l] < 0.70
                )
            ):
                new_l += 1
            a_cand = max(a, (i + new_l) / FPS - pad_l)
            a_new = a if (a == 0.0 and a_cand < 1.5) else a_cand
        else:
            a_new = a

        # Snap clip-opening rally to 0.0 when video begins directly into play.
        if k == 0 and 0.0 < a_new <= 1.2 and ps[: min(len(ps), 8)].max() > 0.45:
            a_new = 0.0

        core_e = seg_e[l_rel:r_rel]
        te = min(th_e, 0.60 * float(core_e.max()))
        hi_r = np.flatnonzero(core_e >= te)
        if hi_r.size:
            new_r = l_rel + int(hi_r[-1]) + 1
            while new_r > l_rel + 5 and all_walk[i + new_r - 1] > 0.5:
                new_r -= 1
            b_cand = min(b, (i + new_r) / FPS + pad_r)
            b_new = b if (b >= duration - 0.05 and duration - b_cand < 1.5) else b_cand
        else:
            b_new = b

        if fe > 0:
            b_new = max(b_new, min(b, fe))
        if b_new - a_new < 1.6:
            a_new, b_new = a, b
        if all_still is not None and has_real_play and b_new - a_new < 4.0:
            i_n = max(0, int(round(a_new * FPS)))
            j_n = min(len(all_walk), int(round(b_new * FPS)))
            bow_n = int(np.sum(pickup_bow[i_n:j_n] > 0.5)) if pickup_bow is not None else 0
            aw_n = float(all_walk[i_n:j_n].mean()) if j_n > i_n else 0.0
            idle_n = (
                float(np.mean((all_walk[i_n:j_n] > 0.5) | (all_still[i_n:j_n] > 0.5)))
                if j_n > i_n
                else 0.0
            )
            if (
                j_n > i_n
                and (
                    (
                        aw_n >= 0.50
                        and (
                            (
                                float(p_start[i_n:j_n].max(initial=0.0)) < 0.75
                                and float(p_end[i_n:j_n].max(initial=0.0)) < 0.72
                                and max_arms is not None
                                and float(max_arms[i_n:j_n].max(initial=-0.3)) < -0.05
                            )
                            or (
                                b_new - a_new < 3.0
                                and idle_n >= 0.80
                                and max_arms is not None
                                and float(max_arms[i_n:j_n].max(initial=-0.3)) < 0.0
                            )
                        )
                    )
                    or (bow_n >= 3 and aw_n >= 0.40)
                )
                and (
                    noisy_audio
                    or (
                        impacts is not None
                        and float(impacts[i_n:j_n].max(initial=0.0)) < 0.65
                    )
                )
            ):
                continue
        trimmed.append((round(max(0.0, a_new), 3), round(min(duration, b_new), 3)))
    return trimmed
