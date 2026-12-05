"""The fight in one screen, at the top of the report (owner, 2026-12-05).

"Competitors have way more summed-up reports": WarriorIQ's report held the
numbers, but spread over a long page, with nothing saying in a few lines who
had the better of what. This reads the head-to-head stat sheet
(core/stat_sheet.py) - the same rows, the same values, the same estimate and
experimental labels - and says who had the edge in each part of the fight.

It measures nothing of its own and shows no number the stat sheet does not:
a part either fighter lacks a value for is left out, and strike output is
only here when the stat sheet has strike rows (the fighters were told apart
and this sport's counts are published).

In app/ rather than core/: presentation only, and every core/*.py is part of
the analysis-code fingerprint the worker must match.
"""

from __future__ import annotations

# (Title on the summary, the stat sheet row it reads, what a higher value means)
PARTS = (
    ("Pressure", "Pressure", "walked the other fighter down more"),
    ("Ring control", "Time in the centre", "held the centre longer"),
    ("Footwork", "Movement speed", "moved their feet more"),
    ("Balance", "Balance", "stayed steadier after throwing"),
    ("Guard", "Guard up", "kept the hands up longer"),
    ("Output", "Strikes thrown", "threw more"),
)
# Within this many points of an even split (50% of the two values together),
# a part is called even: a small gap on one fight is not an edge.
EVEN_WITHIN = 4.0
MIN_PARTS = 3


def build(stat_sheet: dict | None) -> dict | None:
    """Who had the edge in each part of the fight, or None if too little was measured."""
    if not stat_sheet or not stat_sheet.get("available"):
        return None
    rows = {row["label"]: row for row in [*(stat_sheet.get("strikes") or []), *(stat_sheet.get("movement") or [])]}
    parts = []
    for title, label, meaning in PARTS:
        row = rows.get(label)
        if not row:
            continue
        if abs(float(row["share_a"]) - 50.0) <= EVEN_WITHIN:
            edge = None
        else:
            edge = "A" if row["a"] > row["b"] else "B"
        parts.append({"title": title, "a_text": row["a_text"], "b_text": row["b_text"], "unit": row.get("unit") or "",
                      "note": row.get("note") or "", "share_a": row["share_a"], "edge": edge, "meaning": meaning})
    if len(parts) < MIN_PARTS:
        return None
    led = {side: [part for part in parts if part["edge"] == side] for side in ("A", "B")}
    even = [part for part in parts if part["edge"] is None]
    return {"parts": parts, "led": led, "even": even,
            "count": {side: len(led[side]) for side in ("A", "B")}, "total": len(parts)}


def headline(summary: dict, names: dict) -> str:
    """One sentence: who had the edge in more parts of the fight, or that it was close."""
    a, b = summary["count"]["A"], summary["count"]["B"]
    name_a, name_b = names.get("A", "Fighter A"), names.get("B", "Fighter B")
    if a == b:
        return f"Close: {name_a} and {name_b} each had the edge in {a} of {summary['total']} parts."
    leader, other, more, fewer = (name_a, name_b, a, b) if a > b else (name_b, name_a, b, a)
    return f"{leader} had the edge in {more} of {summary['total']} parts, {other} in {fewer}."
