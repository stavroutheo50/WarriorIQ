"""The fight lab: the top of a fight report as one screen of graphs (owner, 2026-12-12).

"I want to feel huge... make it look scientific... all sorts of graphs, and I
don't want to scroll all the way down." This arranges what the analysis
already measured into the approved mock-up's panels: a profile shape for both
fighters, who was walking forward through the fight, the head-to-head rows,
how each fighter moved, the strikes timeline and the moments behind it.

Nothing here is a new measurement and nothing is filled in. A panel whose
numbers were not measured for both fighters is left out, scaled values say
what they were scaled against, and strike numbers only appear where the
stat sheet already publishes them (as estimates). There was no ring-position
data, so the mock-up's heat maps became "how you moved" and "range", which
were measured.
"""

from __future__ import annotations

import math
from typing import Any

from core.scout import scout

# The radar's measures, all "more is better" on WarriorIQ's own reading, each
# as a share 0..1 of its own scale. Movement speed is a style, not a score, so
# it is in the head-to-head rows but not on the profile shape.
RADAR = ("Pressure", "Centre", "Output", "Guard", "Balance")
# Who was walking forward: the difference between the two fighters' pressure
# (each -1 backing straight off .. 1 walking straight in) has to clear this
# for a stretch to count for one of them; the same 0.2 core/movement_graphs.py
# uses for one fighter walking the other down. Measured values are small (a
# stretch's mean, mostly within +-0.4), so the drawing is scaled to the
# largest difference in this fight, never below 0.5.
PUSH_MARGIN = 0.2
# The head-to-head rows, by the stat sheet's own labels, in this order.
DUELS = ("Pressure", "Time in the centre", "Strikes thrown", "Guard up", "Balance", "Movement speed")

# Drawing sizes (SVG viewBox units).
RADAR_SIZE = 260.0
MOMENTUM_W, MOMENTUM_H = 540.0, 170.0


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return "%d:%02d" % (seconds // 60, seconds % 60)


def _strike_total(report: dict, side: str, families: list[str]) -> float | None:
    fighter = ((report.get("statistics") or {}).get("fighters") or {}).get(side) or {}
    values = [_num(fighter.get(f"{family}_attempts")) for family in families]
    if not values or all(v is None for v in values):
        return None
    return sum(v or 0.0 for v in values)


def _radar(report: dict, focus: str, other: str, families: list[str]) -> dict | None:
    metrics = report.get("metrics") or {}

    def own(side: str) -> dict[str, float | None]:
        m = metrics.get(side) or {}
        n = m.get("numbers") or {}
        pressure = _num(m.get("pressure_index"))
        return {"Pressure": None if pressure is None else (pressure + 1.0) / 2.0,
                "Centre": _num(m.get("ring_center_control")),
                "Guard": _num(n.get("hands_up_share")),
                "Balance": _num(m.get("balance_index")),
                "Output": _strike_total(report, side, families) if families else None}

    mine, theirs = own(focus), own(other)
    # Strikes have no fixed top: both are scaled to the busier fighter.
    if mine["Output"] is not None and theirs["Output"] is not None:
        top = max(mine["Output"], theirs["Output"])
        mine["Output"], theirs["Output"] = (0.0, 0.0) if top <= 0 else (mine["Output"] / top, theirs["Output"] / top)
    else:
        mine["Output"] = theirs["Output"] = None
    names = [name for name in RADAR if mine[name] is not None and theirs[name] is not None]
    if len(names) < 3:                                 # two axes are a line, not a shape
        return None

    centre, reach = RADAR_SIZE / 2.0, RADAR_SIZE / 2.0 - 44.0

    def point(index: int, value: float) -> tuple[float, float]:
        angle = -math.pi / 2.0 + index * 2.0 * math.pi / len(names)
        value = min(1.0, max(0.0, value))
        return centre + math.cos(angle) * reach * value, centre + math.sin(angle) * reach * value

    def polygon(values: list[float]) -> str:
        return " ".join("%.1f,%.1f" % point(i, v) for i, v in enumerate(values))

    axes = []
    for i, name in enumerate(names):
        x, y = point(i, 1.0)
        lx, ly = point(i, 1.28)
        anchor = "middle" if abs(lx - centre) < 8 else ("start" if lx > centre else "end")
        axes.append({"label": name, "x": round(lx, 1), "y": round(ly + 4, 1), "anchor": anchor,
                     "x2": round(x, 1), "y2": round(y, 1),
                     "mine": round(mine[name] * 100), "theirs": round(theirs[name] * 100)})
    higher = sum(1 for name in names if mine[name] > theirs[name])
    return {"mine": polygon([mine[n] for n in names]), "theirs": polygon([theirs[n] for n in names]),
            "rings": [polygon([r] * len(names)) for r in (0.25, 0.5, 0.75, 1.0)],
            "axes": axes, "higher": higher, "count": len(names), "size": RADAR_SIZE,
            "relative": "Output" in names}


def _momentum(report: dict, focus: str, other: str) -> dict | None:
    """Who was walking forward, stretch by stretch, from both fighters' measured pressure."""
    metrics = report.get("metrics") or {}
    series = {side: ((metrics.get(side) or {}).get("numbers") or {}).get("series") or {} for side in (focus, other)}
    step = _num(series[focus].get("step_seconds")) or _num(series[other].get("step_seconds"))
    if not step or step <= 0:
        return None
    by_time = {side: {round(float(p["t"]), 1): _num(p.get("pressure"))
                      for p in (series[side].get("points") or []) if isinstance(p, dict) and _num(p.get("t")) is not None}
               for side in (focus, other)}
    times = sorted(set(by_time[focus]) | set(by_time[other]))
    if not times:
        return None
    start, end = times[0], times[-1] + step
    span = max(step, end - start)
    # Both measured in the same stretch, or no reading for it.
    diffs = [(t, None if by_time[focus].get(t) is None or by_time[other].get(t) is None
              else by_time[focus][t] - by_time[other][t]) for t in times]
    measured = [(t, d) for t, d in diffs if d is not None]
    if len(measured) < 3:
        return None

    mid = MOMENTUM_H / 2.0
    half = mid - 10.0
    top = max(0.5, max(abs(d) for _, d in measured))

    def x(t: float) -> float:
        return (t + step / 2.0 - start) / span * MOMENTUM_W

    def y(d: float) -> float:
        return mid - d / top * half

    runs, run = [], []
    for t, d in diffs:
        if d is None:
            if run:
                runs.append(run)
            run = []
        else:
            run.append((t, d))
    if run:
        runs.append(run)
    lines, mine_areas, their_areas = [], [], []
    for part in runs:
        if len(part) == 1:                              # one stretch: a short flat mark across it
            t, d = part[0]
            part = [(t - step / 2.0, d), (t + step / 2.0, d)]
        pts = [(x(t), y(d)) for t, d in part]
        lines.append(" ".join("%.1f,%.1f" % p for p in pts))
        left, right = pts[0][0], pts[-1][0]
        above = [(px, min(py, mid)) for px, py in pts]
        below = [(px, max(py, mid)) for px, py in pts]
        mine_areas.append(" ".join("%.1f,%.1f" % p for p in [(left, mid), *above, (right, mid)]))
        their_areas.append(" ".join("%.1f,%.1f" % p for p in [(left, mid), *below, (right, mid)]))

    mine_s = sum(step for _, d in measured if d > PUSH_MARGIN)
    theirs_s = sum(step for _, d in measured if d < -PUSH_MARGIN)
    even_s = len(measured) * step - mine_s - theirs_s
    # The longest stretch the focus fighter kept walking the other down.
    best, current = None, None
    for t, d in diffs:
        if d is not None and d > PUSH_MARGIN:
            current = [t, t + step] if current is None else [current[0], t + step]
            if best is None or current[1] - current[0] > best[1] - best[0]:
                best = list(current)
        else:
            current = None
    marks = []
    minute = 60.0 * math.ceil(start / 60.0)
    while minute < end:
        if minute > start:
            marks.append({"x": round((minute - start) / span * MOMENTUM_W, 1), "clock": _clock(minute)})
        minute += 60.0
    return {"lines": lines, "mine_areas": mine_areas, "their_areas": their_areas, "mid": mid,
            "width": MOMENTUM_W, "height": MOMENTUM_H, "marks": marks,
            "start_clock": _clock(start), "end_clock": _clock(end),
            "mine_clock": _clock(mine_s), "theirs_clock": _clock(theirs_s), "even_clock": _clock(even_s),
            "mine_seconds": round(mine_s, 1), "theirs_seconds": round(theirs_s, 1),
            "measured_clock": _clock(len(measured) * step),
            "longest": ({"from": best[0], "clock": _clock(best[0]), "to_clock": _clock(best[1]),
                         "seconds": round(best[1] - best[0], 1)} if best else None)}


def _duels(stat_sheet: dict, focus: str) -> list[dict]:
    rows = {row["label"]: row for group in ("movement", "strikes") for row in (stat_sheet.get(group) or [])}
    out = []
    for label in DUELS:
        row = rows.get(label)
        if not row:
            continue
        mine_a = focus == "A"
        out.append({"label": label, "unit": row.get("unit") or "", "note": row.get("note") or "",
                    "mine": row["a_text"] if mine_a else row["b_text"],
                    "theirs": row["b_text"] if mine_a else row["a_text"],
                    "share": row["share_a"] if mine_a else round(100.0 - row["share_a"], 1)})
    return out


def _output(stat_sheet: dict, focus: str, other: str) -> dict | None:
    timeline = stat_sheet.get("timeline")
    if not timeline or not timeline.get("buckets"):
        return None
    buckets = timeline["buckets"]
    steps = [{"label": b["label"], "mine": b[focus], "theirs": b[other],
              "mine_h": b["a_height"] if focus == "A" else b["b_height"],
              "theirs_h": b["b_height"] if focus == "A" else b["a_height"]} for b in buckets]

    def busiest(side: str) -> dict | None:
        top = max(buckets, key=lambda b: b[side])
        return {"count": top[side], "clock": top["label"], "seconds": top["start"]} if top[side] > 0 else None

    every = max(1, math.ceil(len(steps) / 6))
    return {"steps": steps, "bucket_seconds": timeline["bucket_seconds"], "peak": timeline["peak"],
            "mine_best": busiest(focus), "theirs_best": busiest(other), "label_every": every}


def build(report: dict | None, focus: str, stat_sheet: dict | None, graphs: dict | None,
          families: list[str] | None, strikes_published: bool) -> dict | None:
    """Every panel of the fight lab for ``focus``, or None when there is too little to fill it."""
    report = report or {}
    if focus not in ("A", "B") or not stat_sheet or not stat_sheet.get("available"):
        return None
    other = "B" if focus == "A" else "A"
    families = list(families or []) if strikes_published else []
    radar = _radar(report, focus, other, families)
    momentum = _momentum(report, focus, other)
    duels = _duels(stat_sheet, focus)
    output = _output(stat_sheet, focus, other) if families else None
    graphs = graphs or {}
    moved = graphs.get("moved") or {}
    moved = {"mine": moved.get(focus), "theirs": moved.get(other)} if moved.get(focus) and moved.get(other) else None
    ranges = (graphs.get("ranges") or {}).get(focus)
    card = scout(report, focus)

    keys = []
    if momentum and momentum["mine_seconds"] > 0:
        moment = momentum["longest"]
        keys.append({"text": f"You were the one walking forward for {momentum['mine_clock']} of the "
                             f"{momentum['measured_clock']} measured; your opponent for {momentum['theirs_clock']}.",
                     "seconds": moment["from"] if moment else None, "clock": moment["clock"] if moment else None})
    for opening in (card or {}).get("openings") or []:
        if opening.get("moments"):
            first = opening["moments"][0]
            keys.append({"text": f"Your opponent: {opening['title'][:1].lower()}{opening['title'][1:]}.",
                         "seconds": first["seconds"], "clock": first["clock"]})
            break
    if output and output["mine_best"]:
        best = output["mine_best"]
        keys.append({"text": f"Your busiest {output['bucket_seconds']} seconds: {best['count']} "
                             f"strike{'' if best['count'] == 1 else 's'} (estimate).",
                     "seconds": best["seconds"], "clock": best["clock"]})

    metrics = report.get("metrics") or {}
    seen = {side: (None if _num((metrics.get(side) or {}).get("pose_coverage")) is None
                   else round(_num(metrics[side]["pose_coverage"]) * 100)) for side in ("A", "B")}
    panels = [radar, momentum, duels, moved or ranges, output, keys]
    if sum(1 for panel in panels if panel) < 2:
        return None
    return {"focus": focus, "other": other, "seen": seen, "radar": radar, "momentum": momentum,
            "duels": duels, "moved": moved, "ranges": ranges, "output": output, "moments": keys,
            "scout": card}
