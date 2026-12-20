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


def score_report(report, initial=(0, 0), last_winner=None, change_after=None):
    """Scores refer to the near and far players *during* each rally."""
    _validate(report)
    if len(initial) != 2 or any(type(n) is not int or n < 0 for n in initial):
        raise ValueError("Expected non-negative near and far scores")
    if last_winner not in (None, "near", "far"):
        raise ValueError("Invalid last winner")
    rows = report["rallies"]
    if change_after is not None and not 1 <= change_after < len(rows):
        raise ValueError("--change-ends-after must identify a rally before the last one")
    if last_winner and not rows:
        raise ValueError("--last-winner requires at least one rally")
    points = list(initial)
    unknown = 0
    rallies = []
    for i, row in enumerate(rows, 1):
        before = None if unknown else points.copy()
        switch = i == change_after
        if i == len(rows):
            winner = last_winner
            reason = "manual" if winner else "no_next_rally"
        else:
            # Only the immediately following serve is evidence. Skipping a
            # missing server would attribute a later point to this rally.
            winner = rows[i]["server"]
            if winner and switch:
                winner = "far" if winner == "near" else "near"
            reason = "next_server" if winner else "unknown_server"
        if winner:
            points[0 if winner == "near" else 1] += 1
        else:
            unknown += 1
        rallies.append(dict(
            row, winner=winner, winner_reason=reason, change_ends=switch,
            score_before=before, score_after=None if unknown else points.copy(),
            known_score=points.copy(), unresolved=unknown,
        ))
        if switch:
            points.reverse()

    return dict(
        report, rallies=rallies, initial_score=list(initial), known_score=points,
        unresolved=unknown, score=None if unknown or not rows else points.copy(),
    )
