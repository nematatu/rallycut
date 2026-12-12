"""P30F boundary cluster aggregation, reliability typing, and cascade selector."""

import copy

import numpy as np

from .config import P30F
from .rallies import union_rallies
from .tracking import evaluate_boundaries


# ------------------------------------------------------------------ Candidate & cluster builders


def _filter_cands(cands, mode):
    if mode == "base":
        return [c for c in cands if c["kind"] != "J" and c.get("src") != "v18V"]
    if mode == "V":
        return [c for c in cands if c["kind"] != "J"]
    if mode == "J":
        return [c for c in cands if c.get("src") != "v18V"]
    return list(cands)


def _restore_orig(cands):
    for c in cands:
        o = c.get("orig")
        if not o:
            continue
        for k, v in o.items():
            c[k] = v
    return cands


def _build_clusters_base(cands, p):
    cs = sorted(cands, key=lambda c: c["pred"])
    clusters = []
    for c in cs:
        if clusters and c["pred"] - clusters[-1]["members"][-1]["pred"] <= p["chain"]:
            clusters[-1]["members"].append(c)
        else:
            clusters.append({"members": [c]})
    for cl in clusters:
        ms = cl["members"]
        r = next((c for c in ms if c["kind"] == "R"), None)
        cl["rep"] = r if r is not None else max(ms, key=lambda c: c["pred"])
        cl["pred"] = cl["rep"]["pred"]
        cl["maxgap"] = max(ms, key=lambda c: c["gap_len"])
        qual = [
            c
            for c in ms
            if c["swap_cluster"] is not None
            and c["swap_cluster"] >= p["swap_thr"]
            and c["n_matched"] >= 2
            and c["swap_sig"] == 1.0
            and (c["swap_play"] is None or c["swap_play"] >= 0.5)
        ]
        cl["qual"] = max(qual, key=lambda c: c["swap_cluster"]) if qual else None
        sw = [
            c["swap_cluster"]
            for c in ms
            if c["swap_cluster"] is not None and c["n_matched"] >= 2
        ]
        cl["swapC_max"] = max(sw) if sw else None
        cl["label"] = next((c["label"] for c in ms if c["label"]), "")
    return clusters


def _build_clusters(cands, p):
    nonj = [c for c in cands if c["kind"] != "J"]
    clusters = _build_clusters_base(nonj, p)
    for cl in clusters:
        for c in cl["members"]:
            if c.get("agg_qual") is not None and cl["qual"] is None:
                cl["qual"] = c["agg_qual"]
            if c.get("agg_swapC_max") is not None:
                cl["swapC_max"] = max(cl["swapC_max"] or 0.0, c["agg_swapC_max"])
    js = [c for c in cands if c["kind"] == "J"]
    if js:
        jclusters = _build_clusters_base(js, p)
        for cl in jclusters:
            cl["lull_max"] = max(c["lull_len"] for c in cl["members"])
            cl["j_only"] = True
        clusters += jclusters
    for cl in clusters:
        cl.setdefault("j_only", False)
    clusters.sort(key=lambda c: c["pred"])
    return clusters


def _merge_j_clusters(clusters, p, regroup=False):
    def key(cl):
        mg = cl["maxgap"]
        if regroup and mg.get("gap_len_orig", 0) >= p["patho_thr"] and "gap_end_r" in mg:
            return mg["gap_end_r"]
        return mg["gap"][1]

    js = [c for c in clusters if c["j_only"]]
    others = [c for c in clusters if not c["j_only"]]
    js.sort(key=key)
    groups = []
    for cl in js:
        if groups and abs(key(cl) - key(groups[-1][0])) <= p["group_tol"]:
            groups[-1].append(cl)
        else:
            groups.append([cl])
    merged = []
    for g in groups:
        if len(g) == 1:
            merged.append(g[0])
            continue
        mg_cl = max(g, key=lambda c: c["maxgap"]["gap_len"])
        m = {
            "members": [c for cl in g for c in cl["members"]],
            "rep": max(g, key=lambda c: c["pred"])["rep"],
            "pred": max(cl["pred"] for cl in g),
            "maxgap": mg_cl["maxgap"],
            "qual": None,
            "swapC_max": None,
            "j_only": True,
            "lull_max": max(cl["lull_max"] for cl in g),
            "label": next((cl["label"] for cl in g if cl["label"]), ""),
        }
        quals = [cl["qual"] for cl in g if cl["qual"] is not None]
        if quals:
            m["qual"] = max(quals, key=lambda q: q["swap_cluster"])
        sws = [cl["swapC_max"] for cl in g if cl["swapC_max"] is not None]
        if sws:
            m["swapC_max"] = max(sws)
        merged.append(m)
    out = others + merged
    out.sort(key=lambda c: c["pred"])
    return out


# ------------------------------------------------------------------ Kind guards & vetoes


def _guard_swap_one(c, ls_thr, p):
    if c["kind"] == "Q":
        return c["span"] >= p["q_span_min"] - 1e-9
    if c["kind"] == "R":
        return c["region_len"] >= p["r_len_min"] or c["minCov"] <= p["r_depth_alt"] + 1e-9
    return c["walk"] >= 8.0 and c["land_dur"] < 0.6 * ls_thr


def _guard_match_one(c, p):
    if c["kind"] == "Q":
        return True
    if c["kind"] == "R":
        return c["region_len"] >= p["r2_len_min"] or c["minCov"] <= p["r2_depth_alt"] + 1e-9
    return False


def _kind_guard_swap(cl, ls_thr, p):
    return any(_guard_swap_one(c, ls_thr, p) for c in cl["members"])


def _kind_guard_match(cl, p):
    return any(_guard_match_one(c, p) for c in cl["members"])


def _veto_value(cl, p):
    mg = cl["maxgap"]
    if p["veto_mode"] == "v20":
        if cl["j_only"]:
            sw = [
                c["swap_cluster"]
                for c in cl["members"]
                if c["swap_cluster"] is not None and c["n_matched"] >= 2
            ]
            return max(sw) if sw else None
        return mg["swap_cluster"]
    if mg["n_matched"] >= p["veto_nm"] and mg["swap_cluster"] is not None:
        return mg["swap_cluster"]
    return cl["swapC_max"]


def _li_veto_value(cl, p):
    mg = cl["maxgap"]
    if mg.get("li_n_matched", 0) >= p["veto_nm"] and mg.get("li_swap_cluster") is not None:
        return mg["li_swap_cluster"]
    return cl.get("li_swapC_max")


def _identity_health(cands):
    if not cands:
        return 0.0
    h = sum(1 for c in cands if c.get("swap_sig") == 1.0 and c.get("n_matched", 0) >= 2)
    return h / len(cands)


def _li_level_of(health, p):
    if p["li_gate_mode"] == "binary":
        return 2 if health < p["li_health_thr"] else 0
    if health < p["li_health_lo"]:
        return 2
    if health < p["li_health_hi"]:
        return 1
    return 0


def _li_aggregate(clusters, p):
    for cl in clusters:
        ms = cl["members"]
        if p["li_qual_play_strict"]:
            qual = [
                c
                for c in ms
                if c.get("li_swap_cluster") is not None
                and c["li_swap_cluster"] >= p["swap_thr"]
                and c.get("li_n_matched", 0) >= 2
                and c.get("li_swap_sig") == 1.0
                and c.get("li_swap_play") is not None
                and c["li_swap_play"] >= 0.5
                and c.get("li_n_play_matched", 0) >= 2
            ]
        else:
            qual = [
                c
                for c in ms
                if c.get("li_swap_cluster") is not None
                and c["li_swap_cluster"] >= p["swap_thr"]
                and c.get("li_n_matched", 0) >= 2
                and c.get("li_swap_sig") == 1.0
                and (c.get("li_swap_play") is None or c["li_swap_play"] >= 0.5)
            ]
        cl["li_qual"] = max(qual, key=lambda c: c["li_swap_cluster"]) if qual else None
        sw = [
            c["li_swap_cluster"]
            for c in ms
            if c.get("li_swap_cluster") is not None and c.get("li_n_matched", 0) >= 2
        ]
        cl["li_swapC_max"] = max(sw) if sw else None
        tm = [
            c for c in ms if c.get("li_turnover") is not None and c.get("li_n_matched", 0) >= 2
        ]
        cl["li_mturn_member"] = max(tm, key=lambda c: c["li_turnover"]) if tm else None
        cl["li_mturn"] = cl["li_mturn_member"]["li_turnover"] if cl["li_mturn_member"] else None
        qual_ns = [
            c
            for c in ms
            if c.get("li_swap_cluster") is not None
            and c["li_swap_cluster"] >= p["swap_thr"]
            and c.get("li_n_matched", 0) >= 2
            and c.get("li_swap_sig") == 1.0
            and (c.get("li_swap_play") is None or c["li_swap_play"] >= 0.5)
        ]
        cl["li_qual_ns"] = max(qual_ns, key=lambda c: c["li_swap_cluster"]) if qual_ns else None


# ------------------------------------------------------------------ Evidence & route evaluators


def _fb_qual(cl):
    best = None
    for c in cl["members"]:
        if (
            c.get("fb_swap_sig") == 1.0
            and c.get("fb_swap_frac") is not None
            and c["fb_swap_frac"] >= 0.0
            and c.get("fb_n_match", 0) >= 1
        ):
            if best is None or c["fb_swap_frac"] > best["fb_swap_frac"]:
                best = c
    return best


def _eval_joint_routes(cl, cnt, seg, p, dur, ts, j_scale):
    mg = cl["maxgap"]
    veto = _veto_value(cl, p)
    veto_ok = veto is None or veto <= p["swap_veto"]
    post_ok = len(mg["post"]) > 0 or (
        p["endwin"]
        and mg["gap"][1] >= dur - p["endwin_margin"]
        and mg["gap_len"] >= p["endwin_gap_min"]
    )
    waived = bool(
        p["j_veto_waive_nm"]
        and cl["qual"] is not None
        and mg["n_matched"] >= p["j_veto_waive_nm"]
    )
    if waived:
        veto_ok = True
    eff_scale = j_scale if (waived or not p["j_norm_qual_only"]) else 1.0
    turn_j = None if mg["turnover"] is None else min(1.0, mg["turnover"] / eff_scale)
    lull_mg = mg.get("lull_len", 0.0)
    common = (
        mg["turnover"] is not None
        and cnt >= p["cnt_match"]
        and veto_ok
        and len(mg["pre"]) > 0
        and post_ok
        and cl["rest"] <= p["rest_match"]
        and seg >= p["min_seg"]
    )
    if common and lull_mg >= p["j_lull_min"] and turn_j >= p["turn_match"] * ts:
        return True, "joint"
    if (
        common
        and p["use_tierA"]
        and cl["lull_max"] >= p["lull_strong"]
        and turn_j >= p["turn_strong"] * ts
    ):
        return True, "jointA"
    if (
        common
        and p["use_tierB"]
        and p["gap_b_lo"] <= mg["gap_len"] <= p["gap_b_hi"]
        and lull_mg >= p["lull_b_min"]
        and turn_j >= p["turn_b"] * ts
    ):
        return True, "jointB"
    if (
        p["j_swap"]
        and cl["qual"] is not None
        and cnt >= p["cnt_swap"]
        and seg >= p["min_seg"]
        and mg["turnover"] is not None
        and mg["turnover"] >= p["turn_swap_min"] * ts
        and cl["rest"] <= p["rest_match"]
        and lull_mg >= p["j_swap_lull"]
    ):
        return True, "jswap"
    return False, ""


def _eval_global_routes(cl, cnt, seg, last_route, p, ls_thr, dur, ts, j_scale=1.0, cnt_fb=None):
    mg = cl["maxgap"]
    veto = _veto_value(cl, p)
    veto_ok = veto is None or veto <= p["swap_veto"]
    hybrid = p["gap_mode"] == "hybrid"
    gl_r = mg["gap_len"]
    gl_o = mg.get("gap_len_orig", gl_r)

    def gap_ge(thr):
        return gl_r >= thr or (hybrid and gl_o >= thr)

    fb_presence = bool(
        p["fb_waive"]
        and mg.get("fb_n_pre", 0) >= p["fb_n_min"]
        and mg.get("fb_n_post", 0) >= p["fb_n_min"]
        and mg.get("fb_swap_frac") is not None
        and mg["fb_swap_frac"] >= p["waive_swapfrac"]
    )
    post_ok = (
        len(mg["post"]) > 0
        or fb_presence
        or (
            p["endwin"]
            and mg["gap"][1] >= dur - p["endwin_margin"]
            and gl_o >= p["endwin_gap_min"]
        )
    )
    pre_ok = len(mg["pre"]) > 0 or fb_presence
    if cl["j_only"]:
        return _eval_joint_routes(cl, cnt, seg, p, dur, ts, j_scale)

    if (
        cl["qual"] is not None
        and cnt >= p["cnt_swap"]
        and seg >= p["min_seg"]
        and mg["turnover"] is not None
        and _kind_guard_swap(cl, ls_thr, p)
    ):
        turn_floor = p["turn_swap_min"]
        if (
            p["use_conclusive"]
            and cl["qual"]["swap_cluster"] is not None
            and cl["qual"]["swap_cluster"] >= p["swap_conclusive"]
        ):
            turn_floor = p["turn_conclusive"]
        if mg["turnover"] >= turn_floor * ts:
            return True, "swapA"
    elif (
        cl["swapC_max"] is not None
        and cl["swapC_max"] >= p["swap_thr"]
        and gap_ge(p["gap_long"])
        and (
            p["swapB_gap_hi"] is None
            or gl_r <= p["swapB_gap_hi"]
            or (hybrid and gl_o <= p["swapB_gap_hi"])
        )
        and cnt >= p["cnt_long"]
        and seg >= p["min_seg"]
        and mg["turnover"] is not None
        and mg["turnover"] >= p["turn_long_min"] * ts
    ):
        return True, "swapB"
    elif mg["turnover"] is not None:
        thr = p["turn_match_after"] if last_route == "match" else p["turn_match"]
        if (
            mg["turnover"] >= thr * ts
            and cnt >= p["cnt_match"]
            and gap_ge(p["gap_match"])
            and veto_ok
            and pre_ok
            and post_ok
            and cl["rest"] <= p["rest_match"]
            and seg >= p["min_seg"]
            and _kind_guard_match(cl, p)
        ):
            return True, "match"

    if p["fb_swap"] and cl["qual"] is None:
        fq = _fb_qual(cl)
        if (
            fq is not None
            and fq["fb_swap_frac"] >= p["fb_swap_thr"]
            and fq["fb_n_match"] >= p["fb_nm_min"]
            and cnt >= p["cnt_swap"]
            and seg >= p["min_seg"]
            and mg["turnover"] is not None
            and mg["turnover"] >= p["turn_swap_min"] * ts
            and _kind_guard_swap(cl, ls_thr, p)
        ):
            return True, "fbswapA"
    if p["fb_match"]:
        weak_id = mg["n_matched"] <= p["fb_nm_route"] or len(mg["pre"]) == 0 or len(mg["post"]) == 0
        fbc = cnt if cnt_fb is None else cnt_fb
        if (
            weak_id
            and mg.get("fb_turn") is not None
            and mg["fb_turn"] >= p["fb_turn_thr"]
            and mg.get("fb_n_pre", 0) >= p["fb_n_min"]
            and mg.get("fb_n_post", 0) >= p["fb_n_min"]
            and fbc >= p["cnt_match"]
            and gap_ge(p["gap_match"])
            and veto_ok
            and cl["rest"] <= p["rest_match"]
            and seg >= p["min_seg"]
            and _kind_guard_match(cl, p)
        ):
            return True, "fbmatch"
    return False, ""


def _id_evidence(cl):
    ms = cl["members"]
    return dict(
        li_sig_any=any(c.get("li_swap_sig") is not None for c in ms),
        li_sig_pos=any(c.get("li_swap_sig") == 1.0 for c in ms),
        li_swap_max=cl.get("li_swapC_max"),
        g_any=any(
            c.get("swap_sig") is not None
            or (c.get("n_matched", 0) >= 1 and c.get("swap_cluster") is not None)
            for c in ms
        ),
        fb_any=any(
            c.get("fb_n_match", 0) >= 1 and c.get("fb_swap_frac") is not None for c in ms
        ),
        li_any=any(
            c.get("li_swap_sig") is not None
            or (c.get("li_n_matched", 0) >= 1 and c.get("li_swap_cluster") is not None)
            for c in ms
        ),
    )


def _joint_blocked(cl, p, n_acc=None):
    if not cl["j_only"]:
        return False
    ev = _id_evidence(cl)
    ctx_mode = p.get("j_ctx_mode", "off")
    if ctx_mode == "pos" and not ev["li_sig_any"]:
        on = cl.get("ctx_on_pre")
        if on is not None and on < p["j_ctx_on_min"]:
            return True
    elif ctx_mode != "off" and not ev["li_sig_any"]:
        pre = cl.get("ctx_pre1200", 0)
        if ctx_mode == "prior" and not n_acc:
            return True
        if ctx_mode == "prior_acc" and not n_acc and pre < p["j_ctx_pre_min"]:
            return True
        if ctx_mode == "acc" and pre < p["j_ctx_pre_min"]:
            return True
    mode = p.get("j_id_veto", "off")
    if mode == "off":
        return False
    if mode == "zero":
        return not (ev["g_any"] or ev["li_any"] or ev["fb_any"])
    if mode == "lineg":
        return bool(
            ev["li_sig_any"]
            and not ev["li_sig_pos"]
            and ev["li_swap_max"] is not None
            and ev["li_swap_max"] <= p["j_veto_swap_max"]
        )
    return False


def _cold_li_negative(cl):
    sigs = [c for c in cl["members"] if c.get("li_swap_sig") is not None]
    if not sigs or any(c["li_swap_sig"] == 1.0 for c in sigs):
        return False
    swaps = [c["li_swap_cluster"] for c in sigs if c.get("li_swap_cluster") is not None]
    return bool(swaps) and max(swaps) <= 0.0


def _li_negative(cl, p):
    ev = _id_evidence(cl)
    return bool(
        ev["li_sig_any"]
        and not ev["li_sig_pos"]
        and ev["li_swap_max"] is not None
        and ev["li_swap_max"] <= p["j_veto_swap_max"]
    )


def _eval_guarded_global(cl, cnt, seg, last_route, p, ls_thr, dur, ts, j_scale=1.0, cnt_fb=None, n_acc=None):
    if cl["j_only"] and _joint_blocked(cl, p, n_acc):
        return False, ""
    ok, branch = _eval_global_routes(
        cl, cnt, seg, last_route, p, ls_thr, dur, ts, j_scale, cnt_fb=cnt_fb
    )
    if not ok:
        return ok, branch
    if p.get("cold_pos") and not n_acc and branch in ("match", "fbmatch"):
        ev = _id_evidence(cl)
        on = cl.get("ctx_on_pre")
        if not ev["li_sig_any"] and on is not None and on < p["j_ctx_on_min"]:
            return False, ""
        if (
            not ev["li_sig_any"]
            and p.get("cold_post_min") is not None
            and cl.get("ctx_post_run", 0) < p["cold_post_min"]
        ):
            return False, ""
        if _cold_li_negative(cl):
            return False, ""
    if p.get("cold_swap_neg") and not n_acc and branch == "swapA" and not cl["j_only"] and _li_negative(cl, p):
        return False, ""
    mg = cl["maxgap"]
    if branch == "swapA" and not cl["j_only"]:
        if p.get("a_id_veto", "off") == "lineg" and _li_negative(cl, p):
            return False, ""
        if p.get("swapA_gap_hi") is not None and mg["gap_len"] > p["swapA_gap_hi"]:
            return False, ""
        if (
            p.get("swapA_sb2")
            and cl.get("sb2_block")
            and cl["qual"] is not None
            and cl["qual"].get("swap_cluster") is not None
            and cl["qual"]["swap_cluster"] <= p["swapA_sb2_q"]
        ):
            return False, ""
    if branch == "match" and not cl["j_only"] and p.get("match_neg_thr") is not None:
        if (
            mg.get("li_swap_sig") == 0.0
            and mg.get("li_turnover") is not None
            and mg["li_turnover"] <= p["match_neg_thr"]
        ):
            return False, ""
    d = p.get("_distrust", 0.0)
    if d > 0.0:
        if (
            branch == "swapA"
            and not cl["j_only"]
            and p.get("dwA_gap", 0.0) > 0.0
            and mg["gap_len"] < p["dwA_gap"] * d
        ):
            return False, ""
        if (
            branch == "swapB"
            and not cl["j_only"]
            and p.get("dwB_turn", 0.0) > 0.0
            and (
                mg.get("turnover") is None
                or mg["turnover"] < (p["turn_long_min"] + p["dwB_turn"] * d) * ts
            )
        ):
            return False, ""
        if branch == "match" and not cl["j_only"] and p.get("dwM_turn", 0.0) > 0.0:
            thr = p["turn_match_after"] if last_route == "match" else p["turn_match"]
            if mg.get("turnover") is None or mg["turnover"] < (thr + p["dwM_turn"] * d) * ts:
                return False, ""
        if (
            branch == "joint"
            and cl["j_only"]
            and p.get("dwJ_turn", 0.0) > 0.0
            and (
                mg.get("turnover") is None
                or mg["turnover"] < (p["turn_match"] + p["dwJ_turn"] * d) * ts
            )
        ):
            return False, ""
    return ok, branch


def _tail_member(cl, p, dur, last_pred):
    best = None
    for c in cl["members"]:
        if c["gap"][1] < dur - p["tail_margin"]:
            continue
        if len(c["post"]) != 0 or c["gap_len"] < p["tail_gap_min"]:
            continue
        if c["turnover"] is None or c["turnover"] < p["tail_turn_min"]:
            continue
        if len(c["pre"]) < p["tail_pre_min"] or c.get("fb_n_post", 0) > p["tail_fbpost_max"]:
            continue
        if p["tail_n_after_max"] is not None and c.get("n_after", 0) > p["tail_n_after_max"]:
            continue
        if c["pred"] - last_pred < p["min_seg"]:
            continue
        if best is None or c["pred"] < best["pred"]:
            best = c
    return best


def _eval_core(
    cl,
    cnt,
    seg,
    last_route,
    p,
    ls_thr,
    dur,
    ts,
    j_scale=1.0,
    cnt_fb=None,
    li_level=0,
    cnt_u=None,
    last_pred=0.0,
    n_acc=None,
):
    ok, branch = _eval_guarded_global(
        cl, cnt, seg, last_route, p, ls_thr, dur, ts, j_scale, cnt_fb=cnt_fb, n_acc=n_acc
    )
    if ok or cl["j_only"]:
        return ok, branch, None
    mg = cl["maxgap"]
    if p["tail_on"]:
        tm = _tail_member(cl, p, dur, last_pred)
        if tm is not None:
            veto = _veto_value(cl, p)
            if (
                (veto is None or veto <= p["swap_veto"])
                and cnt >= p["cnt_match"]
                and cl["rest"] <= p["rest_match"]
                and _kind_guard_match(cl, p)
            ):
                return True, "tailmatch", float(tm["pred"])
    if not li_level:
        return False, "", None
    if cnt_u is not None:
        cnt = cnt_u
    hybrid = p["gap_mode"] == "hybrid"
    gl_r = mg["gap_len"]
    gl_o = mg.get("gap_len_orig", gl_r)

    def gap_ge(thr):
        return gl_r >= thr or (hybrid and gl_o >= thr)

    mid = li_level == 1
    li_turn_mg = mg.get("li_turnover")
    cnt_swap_li = p["cnt_swap"] if p.get("li_cnt_swap") is None else p["li_cnt_swap"]
    member_pred = p["li_pred_mode"] == "member" and (mid or p["li_pred_full"])
    if p["li_swap"]:
        if cnt >= cnt_swap_li and seg >= p["min_seg"] and _kind_guard_swap(cl, ls_thr, p):
            if mid:
                attempts = []
                if cl["li_qual"] is not None:
                    attempts.append((cl["li_qual"], p["li_mid_turn_swap_min"]))
                if cl["li_qual_ns"] is not None and (
                    cl["li_qual"] is None or cl["li_qual_ns"]["pred"] != cl["li_qual"]["pred"]
                ):
                    attempts.append((cl["li_qual_ns"], p["li_mid_turn_swap_min_ns"]))
                for q, turn_floor in attempts:
                    turn = li_turn_mg if p["li_turn_src"] == "mg" else q.get("li_turnover")
                    if turn is None:
                        continue
                    if (
                        p["use_conclusive"]
                        and q["li_swap_cluster"] is not None
                        and q["li_swap_cluster"] >= p["swap_conclusive"]
                    ):
                        turn_floor = p["turn_conclusive"]
                    if turn >= turn_floor * ts:
                        ov = float(q["pred"]) if member_pred else None
                        return True, "liswapA", ov
            elif cl["li_qual"] is not None:
                q = cl["li_qual"]
                turn = li_turn_mg if p["li_turn_src"] == "mg" else q.get("li_turnover")
                if turn is not None:
                    turn_floor = (
                        p["turn_swap_min"]
                        if p["li_turn_swap_min"] is None
                        else p["li_turn_swap_min"]
                    )
                    if (
                        p["use_conclusive"]
                        and q["li_swap_cluster"] is not None
                        and q["li_swap_cluster"] >= p["swap_conclusive"]
                    ):
                        turn_floor = p["turn_conclusive"]
                    if turn >= turn_floor * ts:
                        ov = float(q["pred"]) if member_pred else None
                        return True, "liswapA", ov
        if (
            (not mid or "B" in p["li_mid_routes"])
            and cl["li_swapC_max"] is not None
            and cl["li_swapC_max"] >= p["swap_thr"]
            and gap_ge(p["gap_long"])
            and (
                p["li_gap_hi"] is None
                or gl_r <= p["li_gap_hi"]
                or (hybrid and gl_o <= p["li_gap_hi"])
            )
            and cnt >= max(p["cnt_long"], cnt_swap_li)
            and seg >= p["min_seg"]
            and li_turn_mg is not None
            and li_turn_mg >= p["turn_long_min"] * ts
        ):
            return True, "liswapB", None
    if p["li_match"] and (not mid or "M" in p["li_mid_routes"]):
        thr = p["turn_match_after"] if last_route == "match" else p["turn_match"]
        if mid:
            thr = thr * p["li_mid_turn_scale"]
        if p["li_turn_src"] == "member" and cl.get("li_mturn_member") is not None:
            mm = cl["li_mturn_member"]
            turn_m = cl["li_mturn"]
            lv = mm.get("li_swap_cluster")
            sig_m = mm.get("li_swap_sig")
            npre = mm.get("li_n_pre", 0)
            npost = mm.get("li_n_post", 0)
            sameseg_ok = not p["li_match_sameseg"] or (
                mm.get("li_seg_pre", -1) >= 0 and mm.get("li_seg_pre") == mm.get("li_seg_post")
            )
            src_member = mm
        else:
            turn_m = li_turn_mg
            lv = _li_veto_value(cl, p)
            sig_m = mg.get("li_swap_sig")
            npre = mg.get("li_n_pre", 0)
            npost = mg.get("li_n_post", 0)
            sameseg_ok = not p["li_match_sameseg"] or (
                mg.get("li_seg_pre", -1) >= 0 and mg.get("li_seg_pre") == mg.get("li_seg_post")
            )
            src_member = mg
            if mg.get("li_n_matched", 0) < 2:
                return False, "", None
        if turn_m is None:
            return False, "", None
        if p["li_veto_mode"] == "off":
            lv_ok = True
        elif p["li_veto_mode"] == "sig":
            lv_ok = lv is None or lv <= p["swap_veto"] or sig_m != 1.0
        else:
            lv_ok = lv is None or lv <= p["swap_veto"]
        if (
            turn_m >= thr * ts
            and cnt >= p["cnt_match"]
            and gap_ge(p["gap_match"])
            and lv_ok
            and sameseg_ok
            and npre > 0
            and npost > 0
            and cl["rest"] <= p["rest_match"]
            and seg >= p["min_seg"]
            and _kind_guard_match(cl, p)
        ):
            ov = float(src_member["pred"]) if member_pred else None
            return True, "limatch", ov
    return False, "", None


# ------------------------------------------------------------------ Local promotion, xmatch, solo, reliability


def _h_loc(cl):
    q = [
        float(c.get("li_sig_margin") or 0.0)
        for c in cl["members"]
        if c.get("li_n_matched", 0) >= 2 and c.get("li_swap_sig") is not None
    ]
    return max(q) if q else 0.0


def _loc_level(hloc, p):
    if hloc >= p["loc_full"]:
        return 2
    if hloc >= p["loc_mid"]:
        return 1
    return 0


def _eff_gap_end(c):
    o = c.get("orig") or {}
    if float(o.get("gap_len", 0.0)) >= 300.0:
        return float(c["gap_end_r"])
    return float(c["gap"][1])


def _next_break(rallies, ge, dur, gap_thr):
    prev_end = None
    for a, b in rallies:
        if b <= ge:
            prev_end = b
            continue
        if prev_end is not None and a - prev_end >= gap_thr:
            return prev_end - ge
        prev_end = b
    return dur - ge


def _promo_guards(cl, branch, cnt_u, p):
    if p["promo_cnt_min"] is not None and (cnt_u is None or cnt_u < p["promo_cnt_min"]):
        return False
    if p["nb_on"]:
        if branch == "liswapA":
            ms = [m for m in (cl["li_qual"], cl.get("li_qual_ns")) if m is not None]
        elif branch == "liswapB":
            ms = [cl["maxgap"]]
        else:
            ms = [cl["li_mturn_member"] or cl["maxgap"]]
        if not any(m.get("x_nb") is not None and m["x_nb"] >= p["nb_min"] for m in ms):
            return False
    return True


def _xmatch(cl, cnt_u, seg, p):
    if cl["maxgap"]["gap_len"] < p["x_gap_min"] or cnt_u is None or cnt_u < p["cnt_match"] or seg < p["min_seg"]:
        return False
    for c in cl["members"]:
        if (
            c.get("li_turnover") is not None
            and c["li_turnover"] >= p["x_turn"]
            and c.get("li_n_matched", 99) <= p["x_nm_max"]
            and c.get("li_n_pre", 0) >= p["x_npre_min"]
            and c.get("li_n_post", 0) >= p["x_npost_min"]
            and c.get("li_seg_pre", -1) >= 0
            and c.get("li_seg_post", -1) >= 0
            and c["li_seg_pre"] != c["li_seg_post"]
        ):
            return True
    return False


def _struct_ok(cl, cnt, seg, p, n_acc=None):
    mg = cl["maxgap"]
    if (
        cnt < p["struct_cnt_min"]
        or mg["gap_len"] < p["struct_gap_min"]
        or cl["rest"] > p["struct_rest_max"]
        or seg < p["struct_seg_min"]
    ):
        return False
    if not cl["j_only"] and not _kind_guard_match(cl, p):
        return False
    if p.get("struct_lookahead") and not cl.get("struct_next_ok"):
        return False
    wt = p.get("struct_weak_turn", 0.0)
    if wt > 0.0:
        t = mg.get("turnover")
        s = cl.get("swapC_max")
        if t is not None and t < wt and not (s is not None and s >= 0.3):
            return False
    if p.get("struct_ctx_guard") and not n_acc:
        on = cl.get("ctx_on_pre")
        if on is not None and on < p["j_ctx_on_min"]:
            return False
    if p.get("struct_contra"):
        ms = cl["members"]
        turns = [c["turnover"] for c in ms if c.get("turnover") is not None]
        if turns and max(turns) <= p["struct_contra_turn"]:
            swaps = [
                c["swap_cluster"]
                for c in ms
                if c.get("swap_cluster") is not None and c.get("n_matched", 0) >= 2
            ]
            lis = [
                c["li_swap_cluster"]
                for c in ms
                if c.get("li_swap_cluster") is not None and c.get("li_n_matched", 0) >= 2
            ]
            if (not swaps or max(swaps) <= p["struct_contra_swap"]) and (
                not lis or max(lis) <= p["struct_contra_swap"]
            ):
                return False
    return True


def _eval_full(
    cl,
    cnt,
    seg,
    last_route,
    p,
    ls_thr,
    dur,
    ts,
    j_scale=1.0,
    cnt_fb=None,
    li_level=0,
    cnt_u=None,
    last_pred=0.0,
    promoted=False,
    sb_block=False,
    n_acc=None,
):
    ok, branch, ov = _eval_core(
        cl,
        cnt,
        seg,
        last_route,
        p,
        ls_thr,
        dur,
        ts,
        j_scale,
        cnt_fb=cnt_fb,
        li_level=li_level,
        cnt_u=cnt_u,
        last_pred=last_pred,
        n_acc=n_acc,
    )
    if ok and branch in ("liswapA", "liswapB", "limatch") and promoted:
        if (p["sb_on"] and sb_block) or not _promo_guards(cl, branch, cnt_u, p):
            ok, branch, ov = False, "", None
        else:
            ov = None
    if not ok and p["x_on"] and not cl["j_only"]:
        if _xmatch(cl, cnt_u if cnt_u is not None else cnt, seg, p):
            return True, "xmatch", None
    if not ok and p.get("struct_on") and p.get("_distrust", 0.0) >= p["struct_d_min"]:
        if _struct_ok(cl, cnt, seg, p, n_acc):
            return True, "struct", None
    if not ok and p.get("solo_on") and p.get("_solo_active") and not cl["j_only"]:
        mg = cl["maxgap"]
        cnt_ok = (
            cnt_u is not None and cnt_u >= p["soloL_cnt_u_min"]
            if p["soloL_cnt_mode"] == "u"
            else (cnt >= p["cnt_swap"] and (cnt_u is None or cnt_u >= p["soloL_cnt_u_min"]))
        )
        if cl["li_qual"] is not None and seg >= p["min_seg"] and cnt_ok and _kind_guard_swap(cl, ls_thr, p):
            q = cl["li_qual"]
            turn = mg.get("li_turnover") if p["li_turn_src"] == "mg" else q.get("li_turnover")
            if turn is not None and turn >= p["soloL_turn_min"] * ts:
                return True, "soloL", None
        if (
            mg.get("turnover") is not None
            and (
                p["soloT_li_turn_min"] <= 0.0
                or (mg.get("li_turnover") is not None and mg["li_turnover"] >= p["soloT_li_turn_min"])
            )
            and mg["turnover"] >= p["soloT_turn_min"] * ts
            and cnt_u is not None
            and cnt_u >= p["soloT_cnt_u_min"]
            and seg >= p["min_seg"]
            and p["gap_match"] <= mg["gap_len"] <= p["soloT_gap_hi"]
            and cl["rest"] <= p["rest_match"]
            and (cl["swapC_max"] is None or cl["swapC_max"] <= p["swap_veto"])
            and _kind_guard_match(cl, p)
        ):
            return True, "soloT", None
    return ok, branch, ov


def _identity_reliability(clusters, p):
    stat = p.get("rel_stat", "q25")
    if stat == "q25":
        pool = [c for c in clusters if c["maxgap"]["gap_len"] >= 25]
        q = float(np.mean([c["qual"] is not None for c in pool])) if pool else 0.0
    elif stat == "q60":
        pool = [c for c in clusters if c["maxgap"]["gap_len"] >= 60]
        q = float(np.mean([c["qual"] is not None for c in pool])) if pool else 0.0
    elif stat == "qall":
        q = float(np.mean([c["qual"] is not None for c in clusters])) if clusters else 0.0
    elif stat == "sc60":
        pool = [c for c in clusters if c["maxgap"]["gap_len"] >= 60]
        q = (
            float(
                np.mean(
                    [c["swapC_max"] is not None and c["swapC_max"] >= p["swap_thr"] for c in pool]
                )
            )
            if pool
            else 0.0
        )
    else:
        q = 0.0
    lo, hi = p["rel_lo"], p["rel_hi"]
    rel = 1.0 if hi <= lo else min(1.0, max(0.0, (hi - q) / (hi - lo)))
    return rel, q


def _src_verdicts(cl):
    ms = cl["members"]
    v = {}
    if cl.get("qual") is not None:
        v["G"] = 1
    elif any(
        c.get("n_matched", 0) >= 2
        and c.get("swap_sig") == 0.0
        and c.get("swap_cluster") is not None
        and c["swap_cluster"] <= 0.1
        for c in ms
    ):
        v["G"] = -1
    else:
        v["G"] = 0
    if cl.get("li_qual") is not None:
        v["L"] = 1
    elif cl.get("li_swapC_max") is not None and cl["li_swapC_max"] <= 0.1:
        v["L"] = -1
    else:
        v["L"] = 0
    t = cl["maxgap"].get("turnover")
    v["T"] = 1 if (t is not None and t >= 0.5) else (-1 if (t is not None and t <= 0.15) else 0)
    lt = cl["maxgap"].get("li_turnover")
    v["LT"] = 1 if (lt is not None and lt >= 0.5) else (-1 if (lt is not None and lt <= 0.15) else 0)
    fb = cl["maxgap"]
    if fb.get("fb_swap_sig") == 1.0 and (fb.get("fb_swap_frac") or 0) >= 0.5:
        v["F"] = 1
    elif fb.get("fb_swap_sig") == 0.0 and fb.get("fb_n_match", 0) >= 2:
        v["F"] = -1
    else:
        v["F"] = 0
    return v


def _reliability_type(clusters, p, rel=None, q=None):
    if rel is None:
        rel, q = _identity_reliability(clusters, p)
    pool25 = [c for c in clusters if c["maxgap"]["gap_len"] >= 25]
    n_contra = 0
    for cl in pool25:
        v = _src_verdicts(cl)
        if (v["G"] == 1 or v["L"] == 1) and any(v[s] == -1 for s in ("G", "L", "T", "LT", "F")):
            n_contra += 1
    contra = n_contra / len(pool25) if pool25 else 0.0
    pool60 = [c for c in clusters if c["maxgap"]["gap_len"] >= 60]
    n_under = sum(1 for cl in pool60 if 1 not in _src_verdicts(cl).values())
    under60 = n_under / len(pool60) if pool60 else 0.0
    types = []
    if rel < 1.0:
        types.append("over")
    if contra >= p["contra_thr"] or under60 >= p["under_thr"]:
        types.append("contra")
    if not types:
        types.append("ok")
    return dict(rel=rel, q25=q, contra=contra, under60=under60, types=tuple(types))


def _sb_ge(cl, p):
    mg = cl["maxgap"]
    if (
        p.get("sb_gap_src") == "robust"
        and mg["gap_len"] >= p["sb_patho_min"]
        and mg.get("gap_end_r") is not None
    ):
        return float(mg["gap_end_r"])
    return float(mg["gap"][1])


def _pos_correct(epred, p, urallies):
    if not urallies:
        return epred
    cur = None
    for _a, b in urallies:
        if b <= epred + 3.0 and (cur is None or b > cur):
            cur = b
    if cur is None:
        return epred
    changed = True
    while changed:
        changed = False
        for a, b in urallies:
            if a - cur <= p["pos_corr_win"] and b > cur and a <= epred + p["pos_corr_max_shift"]:
                cur = b
                changed = True
    if epred < cur <= epred + p["pos_corr_max_shift"]:
        return float(cur)
    return epred


def _attach_ctx_on(clusters, times, tracks, rallies, p):
    if tracks is None or len(tracks) == 0:
        return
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
        pos.append(
            (float(np.median(tr[:, :, 0][present])), float(np.median(tr[:, :, 1][present])))
        )
    pts = np.array([q for q in pos if q is not None])
    if len(pts) < 20:
        return
    mx, my = np.median(pts, axis=0)
    sx = max(1.4826 * np.median(np.abs(pts[:, 0] - mx)), 5.0)
    sy = max(1.4826 * np.median(np.abs(pts[:, 1] - my)), 5.0)
    kz = p.get("j_ctx_kz", 1.5)
    flags = np.array(
        [
            False if q is None else (abs(q[0] - mx) <= kz * sx and abs(q[1] - my) <= kz * sy)
            for q in pos
        ]
    )
    starts_r = np.array([a for a, _ in rallies])
    for cl in clusters:
        m = (starts_r >= cl["pred"] - 1200) & (starts_r < cl["pred"])
        cl["ctx_on_pre"] = float(flags[m].mean()) if m.sum() >= 5 else 0.0
        ge = float(cl["maxgap"]["gap"][1])
        n = 0
        prev_end = ge
        for a, b in rallies:
            if a < ge:
                continue
            if a - prev_end >= p.get("cold_post_gap", 120.0):
                break
            if a - ge > p.get("cold_post_horizon", 1200.0):
                break
            n += 1
            prev_end = b
        cl["ctx_post_run"] = n


# ------------------------------------------------------------------ Public entry point


def select_boundaries(
    cand_bundle,
    rallies_global,
    rallies_block,
    times,
    global_tracks,
    params=None,
    mode="VJ",
    verbose=True,
):
    """Run the frozen P30F boundary selector on candidate features and rally sequences."""
    p = dict(P30F if params is None else params)
    bounds = list(cand_bundle.get("gt", []))
    ls_thr = float(cand_bundle["LS"])
    dur = float(cand_bundle["dur"])
    name = cand_bundle.get("video", "video")

    health = _identity_health(cand_bundle["candidates"])
    level = _li_level_of(health, p)
    cands = copy.deepcopy(_filter_cands(cand_bundle["candidates"], mode))
    for c in cands:
        c["gap_end_r"] = float(c["gap"][1])
    if p["gap_mode"] == "orig":
        cands = _restore_orig(cands)

    rallies = [tuple(map(float, r)) for r in rallies_global]
    rallies18 = [tuple(map(float, r)) for r in rallies_block]
    starts = np.array([r[0] for r in rallies])
    starts18 = np.array([r[0] for r in rallies18])
    urallies = union_rallies(rallies, rallies18)
    starts_u = np.array([a for a, _ in urallies])

    clusters = _build_clusters(cands, p)
    if p["j_regroup"]:
        clusters = _merge_j_clusters(clusters, p, regroup=True)
    elif p["j_merge"]:
        clusters = _merge_j_clusters(clusters, p, regroup=False)
    _li_aggregate(clusters, p)

    for cl in clusters:
        for c in cl["members"]:
            c["n_after"] = int(((starts > c["pred"]) & (starts <= dur)).sum())
            c["x_nb"] = _next_break(rallies, _eff_gap_end(c), dur, p["nb_gap"])
        hl = _h_loc(cl)
        cl["h_loc"] = hl
        loc = _loc_level(hl, p) if p["loc_gate"] else 0
        if p["loc_gate"] and level == 0 and loc > 0:
            cl["li_level26"] = min(loc, p["loc_cap"])
            cl["promoted26"] = True
        else:
            cl["li_level26"] = level
            cl["promoted26"] = False
        cl["sb_block26"] = False

    if p["loc_gate"] and p["sb_on"]:
        for cl in clusters:
            if not cl["promoted26"]:
                continue
            ge = _sb_ge(cl, p)
            for o in clusters:
                if (
                    o["pred"] > cl["pred"]
                    and (p["sb_jblock"] or not o["j_only"])
                    and abs(_sb_ge(o, p) - ge) <= p["sb_tol"]
                    and (
                        o["li_qual"] is not None
                        or (p["sb_mode"] == "v26" and o.get("li_qual_ns") is not None)
                    )
                ):
                    cl["sb_block26"] = True
                    break

    for cl in clusters:
        ge = _sb_ge(cl, p)
        cl["sb2_block"] = any(
            cl["pred"] < o["pred"] <= cl["pred"] + p["swapA_sb2_win"]
            and o["li_qual"] is not None
            and abs(_sb_ge(o, p) - ge) > 30
            for o in clusters
        )

    j_scale = 1.0
    if p["j_norm"] == "div":
        pool = clusters if p["j_norm_scope"] == "all" else [c for c in clusters if c["j_only"]]
        jturns = [
            c["maxgap"]["turnover"] for c in pool if c["maxgap"]["turnover"] is not None
        ]
        if jturns:
            j_scale = float(
                min(max(np.percentile(np.array(jturns), p["j_norm_q"]), p["j_norm_floor"]), 1.0)
            )

    ts = p["turn_thr_scale"]
    for cl in clusters:
        cl["ctx_pre1200"] = int(((starts >= cl["pred"] - 1200) & (starts < cl["pred"])).sum())
    _attach_ctx_on(clusters, times, global_tracks, rallies, p)

    for cl in clusters:
        ge = cl["maxgap"]["gap"][1]
        nxt = [
            o["pred"] for o in clusters if o["pred"] > ge + 60 and o["maxgap"]["gap_len"] >= 40
        ]
        end = min(nxt) if nxt else dur
        cl["rest"] = sum(1 for a, _ in rallies if ge <= a < end)

    for cl in clusters:
        ge = float(cl["maxgap"]["gap"][1])
        nxt = [
            o
            for o in clusters
            if o["pred"] > ge + 60 and o["maxgap"]["gap_len"] >= p["struct_gap_min"]
        ]
        if nxt:
            o = min(nxt, key=lambda o: o["pred"])
            cnt_n = int(((starts >= ge) & (starts < o["pred"])).sum())
            cl["struct_next_ok"] = bool(
                p["struct_next_dur_lo"] <= o["pred"] - ge <= p["struct_next_dur_hi"]
                and p["struct_next_cnt_lo"] <= cnt_n <= p["struct_next_cnt_hi"]
            )
        else:
            cl["struct_next_ok"] = True

    rel, rel_q = _identity_reliability(clusters, p)
    rel30 = _reliability_type(clusters, p, rel=rel, q=rel_q)
    solo_active = bool(set(rel30["types"]) & set(p["solo_types"]))
    p = dict(
        p,
        _distrust=1.0 - rel,
        _rel_q=rel_q,
        _vtype=rel30["types"],
        _solo_active=solo_active,
        _contra=rel30["contra"],
        _under60=rel30["under60"],
    )

    def cnt_of(cl, last_pred):
        pred = cl["pred"]
        cnt = int(((starts >= last_pred) & (starts < pred)).sum())
        if not cl["j_only"] and p["cnt_mode"] in ("max18", "max18n", "rescue"):
            cnt18 = int(((starts18 >= last_pred) & (starts18 < pred)).sum())
            if p["cnt_mode"] in ("max18", "max18n"):
                cnt = max(cnt, cnt18)
            elif cnt < p["cnt_match"] and cnt18 >= p["cnt_rescue_ratio"] * max(cnt, 1):
                cnt = cnt18
        return cnt

    def cnt_fb_of(cl, last_pred, cnt16):
        pred = cl["pred"]
        cnt18 = int(((starts18 >= last_pred) & (starts18 < pred)).sum())
        if p["cnt_fb_mode"] == "18":
            return cnt18
        return cnt16

    preds = []
    history = []
    last_pred = 0.0
    last_acc = -1e9
    last_route = None

    for cl in clusters:
        pred = cl["pred"]
        if preds and pred - last_acc < p["refractory"]:
            continue
        cnt = cnt_of(cl, last_pred)
        seg = pred - last_pred
        cnt_fb = cnt_fb_of(cl, last_pred, cnt)
        pred_u = (
            max(float(c["pred"]) for c in cl["members"])
            if p["cnt_u_mode"] == "member_max"
            else pred
        )
        cnt_u = int(((starts_u >= last_pred) & (starts_u < pred_u)).sum())
        n_acc = len(history)
        ok, branch, ov = _eval_full(
            cl,
            cnt,
            seg,
            last_route,
            p,
            ls_thr,
            dur,
            ts,
            j_scale,
            cnt_fb=cnt_fb,
            li_level=cl["li_level26"],
            cnt_u=cnt_u,
            last_pred=last_pred,
            promoted=cl["promoted26"],
            sb_block=cl["sb_block26"],
            n_acc=n_acc,
        )
        if not ok and p["defer"] and history:
            _, lge, _ = history[-1]
            if abs(cl["maxgap"]["gap"][1] - lge) <= p["group_tol"]:
                ppred = history[-2][0] if len(history) >= 2 else 0.0
                proute = history[-2][2] if len(history) >= 2 else None
                cnt2 = cnt_of(cl, ppred)
                seg2 = pred - ppred
                cnt_fb2 = cnt_fb_of(cl, ppred, cnt2)
                cnt_u2 = int(((starts_u >= ppred) & (starts_u < pred_u)).sum())
                ok2, branch2, ov2 = _eval_full(
                    cl,
                    cnt2,
                    seg2,
                    proute,
                    p,
                    ls_thr,
                    dur,
                    ts,
                    j_scale,
                    cnt_fb=cnt_fb2,
                    li_level=cl["li_level26"],
                    cnt_u=cnt_u2,
                    last_pred=ppred,
                    promoted=cl["promoted26"],
                    sb_block=cl["sb_block26"],
                    n_acc=n_acc,
                )
                if ok2:
                    ok, branch, ov = True, branch2 + "+defer", ov2
                    cnt, seg = cnt2, seg2
        if ok:
            epred = ov if ov is not None else pred
            mg = cl["maxgap"]
            if (
                p["pos_corr"]
                and (
                    p["pos_corr_types"] is None
                    or set(rel30["types"]) & set(p["pos_corr_types"])
                )
                and mg["gap_len"] >= p["pos_corr_gap_min"]
            ):
                epred = _pos_correct(epred, p, urallies)
            veto = _veto_value(cl, p)
            preds.append(
                (
                    epred,
                    None,
                    f"{branch}: cnt{cnt} seg{seg:.0f} swapCmax{cl['swapC_max']} "
                    f"turn{mg['turnover']} gap{mg['gap_len']:.0f} "
                    f"(orig {mg.get('gap_len_orig', -1):.0f}) rest{cl['rest']} veto{veto} "
                    f"li[swapC{mg.get('li_swap_cluster')} n{mg.get('li_n_matched')} "
                    f"turn{mg.get('li_turnover')} sig{mg.get('li_swap_sig')} "
                    f"max{cl['li_swapC_max']}] [{cl['rep']['kind']}@{pred:.0f}]",
                )
            )
            history.append((epred, mg["gap"][1], branch.split("+")[0]))
            last_pred = epred
            last_acc = epred
            last_route = branch.split("+")[0]

    tp, fps, hit, prec, rec = evaluate_boundaries([(t, g, r) for t, g, r in preds], bounds)
    if verbose:
        print(
            f"=== {name} (H={health:.3f} li_level={level} rel={rel:.2f} "
            f"type={rel30['types']} contra={rel30['contra']:.2f}): "
            f"preds={len(preds)}",
            flush=True,
        )
    return {
        "video": name,
        "identity_health": health,
        "li_level": level,
        "reliability": rel,
        "rel_q": rel_q,
        "distrust": 1.0 - rel,
        "vtype": list(rel30["types"]),
        "contra": rel30["contra"],
        "under60": rel30["under60"],
        "solo_active": solo_active,
        "preds": [{"t": t, "reason": r} for t, _, r in preds],
        "gt": bounds,
        "tp": tp,
        "fp": len(fps),
        "precision": prec,
        "recall": rec,
    }
