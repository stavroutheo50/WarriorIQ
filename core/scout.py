"""Scout the other corner: the opponent, from the analysis already run (2026-11-26).

WarriorIQ tracks both fighters, which no competitor in the teardown does, so
every report already holds the opponent's measurements and their own coaching
(core/coaching.py builds it for A and B alike). This turns that around for the
athlete: where the opponent was open (their "work on" items, with the moments
they showed), what they did well (their strengths), and the two fighters'
numbers side by side. Nothing is measured or guessed here.

Shown only when the identity check held - on a fight where WarriorIQ could
not tell the two apart, "the opponent" may be the athlete.
"""

from __future__ import annotations

from core.coaching import POSE_DIMENSIONS, STYLE_IN_SPORT

# What a weakness in each measurement means for the person facing them, and
# what a strength means. Plain coaching language about the measurement only.
_OPEN = {
    "guard_index": "Their guard drops",
    "balance_index": "They lose their balance after throwing",
    "ring_center_control": "They give up the centre",
    "pressure_index": "They get backed up",
    "footwork_body_lengths_per_second": "They stand still",
}
_GOOD = {
    "guard_index": "A tight guard",
    "balance_index": "Steady after they throw",
    "ring_center_control": "They hold the centre",
    "pressure_index": "They walk you down",
    "footwork_body_lengths_per_second": "Busy feet",
}
_LABELS = {key: label.replace(" (experimental)", "") for key, label, _ref, _drill, _rx in POSE_DIMENSIONS}


def _shown(key: str, value: float) -> str:
    if key == "pressure_index":
        return f"{(value + 1) / 2 * 100:.0f} of 100"
    if key == "footwork_body_lengths_per_second":
        return f"{value:.1f} body lengths/s"
    return f"{value * 100:.0f}%"


def _clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _metric_of(item: dict) -> str | None:
    if item.get("metric") in _OPEN:
        return str(item["metric"])
    title = str(item.get("title") or "").lower()
    for key, label in _LABELS.items():
        if label.lower() in title:
            return key
    return None


def scout(report: dict, athlete: str) -> dict | None:
    """The opponent of ``athlete`` ("A" or "B"), as a scouting card, or None."""
    if athlete not in {"A", "B"}:
        return None
    if not (report.get("integrity") or {}).get("identity_evidence_trusted", True):
        return None
    opponent = "B" if athlete == "A" else "A"
    metrics = report.get("metrics") or {}
    theirs, mine = metrics.get(opponent) or {}, metrics.get(athlete) or {}
    sport = str((report.get("scorecard") or {}).get("sport") or "")
    style = STYLE_IN_SPORT.get(sport, frozenset())
    rows = []
    for key, label in _LABELS.items():
        if key in style or not isinstance(theirs.get(key), (int, float)):
            continue
        row = {"key": key, "label": label, "theirs": _shown(key, float(theirs[key])), "yours": None}
        if isinstance(mine.get(key), (int, float)):
            row["yours"] = _shown(key, float(mine[key]))
        rows.append(row)
    if not rows:
        return None
    coaching = (report.get("coaching") or {}).get(opponent) or {}
    openings, good = [], []
    for item in coaching.get("improvements") or []:
        key = _metric_of(item) if isinstance(item, dict) else None
        if key is None or key in style:
            continue
        times = sorted(float(t) for t in item.get("evidence_times") or [] if isinstance(t, (int, float)))
        openings.append({"title": _OPEN[key], "measured": _shown(key, float(theirs[key])) if key in theirs else None,
                         "label": _LABELS[key],
                         "moments": [{"seconds": t, "clock": _clock(t)} for t in times[:4]]})
    for item in coaching.get("strengths") or []:
        key = _metric_of(item) if isinstance(item, dict) else None
        if key is None or key in style:
            continue
        good.append({"title": _GOOD[key], "measured": _shown(key, float(theirs[key])) if key in theirs else None,
                     "label": _LABELS[key]})
    return {"opponent": opponent, "rows": rows, "openings": openings, "good": good}
