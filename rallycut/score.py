"""Estimate rally points within one uninterrupted singles game."""

import math


def _validate(report):
    if (
        not isinstance(report, dict)
        or report.get("version") != 1
        or not isinstance(report.get("rallies"), list)
        or "court" not in report
    ):
        raise ValueError("Expected a version 1 --serves report")
    previous_end = 0
    for i, row in enumerate(report["rallies"], 1):
        if not isinstance(row, dict) or "server" not in row or row["server"] not in (None, "near", "far"):
            raise ValueError(f"Invalid server for rally {i}")
        start, end = row.get("start"), row.get("end")
        valid = all(type(t) is int or (type(t) is float and math.isfinite(t)) for t in (start, end))
        if not valid or not previous_end <= start < end:
            raise ValueError(f"Invalid or overlapping times for rally {i}")
        previous_end = end


def _recover_servers(rows, active, boundaries):
    """Require both motion and service-court alternation in a fixed singles view."""
    result = rows.copy()
    for i, j, k in zip(active, active[1:], active[2:]):
        left, mid, right = (rows[n - 1] for n in (i, j, k))
        # Do not let a model guess generate another point through parity.
        if left.get("reason") == "pose_model" or right.get("reason") == "pose_model":
            continue
        hint = mid.get("motion_hint")
        if (mid["server"] or mid.get("reason") != "unclear_motion"
                or hint not in ("near", "far") or i in boundaries or j in boundaries
                or not left["server"] or not right["server"]
                or mid["start"] - left["end"] > 30 or right["start"] - mid["end"] > 30):
            continue
        spacing = [row.get("spacing") for row in (left, mid, right)]
        if not all(type(x) in (int, float) and 0 < x < 2 for x in spacing):
            continue
        a, b, c = spacing
        # A continuing server must change diagonal. Require one clearly
        # distinct setup as evidence that the camera separates both diagonals.
        if left["server"] == hint == right["server"]:
            consistent = abs(a - c) <= 0.08 and min(abs(a - b), abs(b - c)) >= 0.20
        elif left["server"] != hint == right["server"]:
            consistent = abs(a - b) <= 0.08 and min(abs(a - c), abs(b - c)) >= 0.20
        else:
            continue
        if consistent:
            result[j - 1] = dict(mid, server=hint, reason="service_parity")
    return result


def score_report(report, initial=(0, 0), last_winner=None, change_after=None, *,
                 checkpoints=(), skip=()):
    """Scores refer to the near and far players *during* each rally."""
    _validate(report)
    if len(initial) != 2 or any(type(n) is not int or n < 0 for n in initial):
        raise ValueError("Expected non-negative near and far scores")
    if last_winner not in (None, "near", "far"):
        raise ValueError("Invalid last winner")
    rows = report["rallies"]
    # Options always address the original detection order, even after exclusions.
    if report.get("skipped_rallies"):
        raise ValueError("Use the original report before rally exclusions to keep detection indices stable")
    excluded = set(skip)
    if any(not 1 <= n <= len(rows) for n in excluded):
        raise ValueError("--skip-rally must identify a detected rally")
    checkpoints = list(checkpoints)
    protected = {n for n, _, _ in checkpoints} | {change_after}
    automatic = {i for i, row in enumerate(rows, 1)
                 if row.get("reason") == "court_entry" and row["server"] is None
                 and i not in protected and i not in excluded}
    excluded.update(automatic)
    active = [i for i in range(1, len(rows) + 1) if i not in excluded]
    last = active[-1] if active else 0
    if change_after is not None and change_after not in active[:-1]:
        raise ValueError("--change-ends-after must identify a retained rally before the last one")
    if last_winner and not active:
        raise ValueError("--last-winner requires at least one rally")
    anchors = {}
    for n, near, far in checkpoints:
        if not 1 <= n <= len(rows) or n in excluded or n in anchors or min(near, far) < 0:
            raise ValueError("--score-at needs a unique retained rally and non-negative scores")
        if n == last and last_winner:
            raise ValueError("Use either --last-winner or a final --score-at")
        anchors[n] = [near, far]
    rows = _recover_servers(rows, active, protected)
    baseline = list(initial)
    points = list(initial)
    unknown = 0
    rallies = []
    for offset, i in enumerate(active):
        row = rows[i - 1]
        if "checkpoint" in row:
            raise ValueError("Reapply corrections to the original report without checkpoints")
        before = None if unknown else points.copy()
        switch = i == change_after
        if i == last:
            winner = last_winner
            reason = "manual" if winner else "no_next_rally"
        else:
            # Only the immediately following serve is evidence. Skipping a
            # missing server would attribute a later point to this rally.
            winner = rows[active[offset + 1] - 1]["server"]
            if winner and switch:
                winner = "far" if winner == "near" else "near"
            reason = "next_server" if winner else "unknown_server"
        if winner:
            points[0 if winner == "near" else 1] += 1
        else:
            unknown += 1
        if i in anchors:
            actual = anchors[i]
            if any(a < b for a, b in zip(actual, baseline)):
                raise ValueError("Checkpoint scores cannot decrease from the last confirmed score")
            row = row.copy()
            row["checkpoint"] = dict(
                estimated=points, unresolved=unknown,
                delta=[a - b for a, b in zip(actual, points)],
            )
            # The aggregate is known, not necessarily which earlier rally was
            # wrong. Never rewrite earlier winners to force the total to fit.
            if before is not None and (unknown or actual != points):
                winner = None
                reason = "checkpoint"
            points = actual.copy()
            baseline = actual.copy()
            unknown = 0
        rallies.append(dict(
            row, winner=winner, winner_reason=reason, change_ends=switch,
            score_before=before, score_after=None if unknown else points.copy(),
            known_score=points.copy(), unresolved=unknown,
        ))
        if excluded:
            rallies[-1]["detection_index"] = i
        if switch:
            points.reverse()
            baseline.reverse()

    result = dict(
        report, rallies=rallies, initial_score=list(initial), known_score=points,
        unresolved=unknown, score=None if unknown or not active else points.copy(),
    )
    if excluded:
        result["skipped_rallies"] = sorted(excluded)
    if automatic:
        result["auto_skipped_rallies"] = sorted(automatic)
    return result
