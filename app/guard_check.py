"""Guard check: the owner says "hands up" or "hands down" on still frames (2026-12-05).

The guard figure (core/guard.py) has never been checked against a person:
HANDS_UP is "a definition, not a validated norm - no labelled guard data
exists", which is why guard is shown as Experimental. This collects that
labelled data and measures the reading against it.

Frames come only from the signed-in admin's own finished fights, from their
tracking file, on frames where core.guard.reading gave a value. They are
spread over the range of readings, so the frames near the hands-up line are
asked about as well as the obvious ones. Each answer is stored as an
annotation with source "guard_check" (no new table), with the reading the
analysis had on that frame, so the answers can be scored again if the line
moves.

The answers measure the guard; they never change a report and are never a
strike or technique label, so every place that reads technique corrections
skips them (is_guard_check).

In app/ rather than core/: it is not analysis, and core/*.py is the worker's
analysis-code fingerprint.
"""

from __future__ import annotations

import json
from pathlib import Path

from core import guard

SOURCE = "guard_check"
VERDICTS = ("up", "down", "unclear")
# Answers share the annotations table, whose key is (job_id, event_time).
# Strike checks sit on whole milliseconds and "who went down" answers half a
# millisecond after; a guard answer sits on these fractions instead, one per
# fighter, so no answer replaces another.
TIME_OFFSET = {"A": 0.0002, "B": 0.0008}
PER_FIGHT = 30
SPACING_SECONDS = 2.0
# Readings are sampled from each of these bands in turn, so the frames close
# to HANDS_UP (0.9) are asked about as often as the clear ones.
BANDS = (0.0, 0.6, 0.8, 0.9, 1.0, 1.2, 1.6, float("inf"))
# A suggested line needs this many answers, with at least MIN_EACH of each kind.
MIN_ANSWERS = 40
MIN_EACH = 8
THRESHOLDS = tuple(round(0.4 + 0.05 * step, 2) for step in range(25))   # 0.40 .. 1.60

_cache: dict[tuple[str, float], list[dict]] = {}


def is_guard_check(annotation: dict) -> bool:
    """A hands-up / hands-down answer on a still frame, not a strike or technique label."""
    return (annotation.get("corrected") or {}).get("source") == SOURCE


def answer_time(seconds: float, fighter: str) -> float:
    return round(float(seconds), 3) + TIME_OFFSET[fighter]


def candidates(tracking: Path) -> list[dict]:
    """Frames to ask about in one fight, with the analysis's reading on each.

    Each is {"frame", "seconds", "fighter", "box", "reading", "raw"}: "reading"
    is the smoothed value the report classifies, "raw" this frame's own.
    """
    if not tracking.is_file():
        return []
    key = (str(tracking), tracking.stat().st_mtime)
    if key not in _cache:
        _cache.clear()
        _cache[key] = _pick(_readings(tracking))
    return _cache[key]


def _readings(tracking: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"A": [], "B": []}
    with tracking.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("selected_round") is False:
                continue
            for side in ("A", "B"):
                observation = (record.get(f"fighter_{side}") or {}).get("observation") or {}
                value, _why = guard.reading(observation.get("keypoints"), observation.get("keypoint_conf"))
                box = observation.get("box")
                if value is None or not box or len(box) < 4:
                    continue
                out[side].append({"frame": int(record.get("source_frame") or 0),
                                  "seconds": float(record.get("time_seconds") or 0.0),
                                  "fighter": side, "box": [float(v) for v in box[:4]], "raw": value})
    for rows in out.values():
        if rows:
            smoothed = guard._smoothed([row["seconds"] for row in rows], [row["raw"] for row in rows])
            for row, value in zip(rows, smoothed):
                row["reading"] = value
    return out


def _pick(readings: dict[str, list[dict]]) -> list[dict]:
    """Up to PER_FIGHT frames, both fighters, spread over the reading bands and the fight."""
    bands: list[list[dict]] = [[] for _ in BANDS[:-1]]
    for side in ("A", "B"):
        last = -SPACING_SECONDS
        for row in readings[side]:
            if row["seconds"] - last < SPACING_SECONDS:
                continue
            last = row["seconds"]
            index = next(i for i in range(len(BANDS) - 1) if BANDS[i] <= row["reading"] < BANDS[i + 1])
            bands[index].append(row)
    # Share PER_FIGHT out over the bands in turn, then take evenly spaced
    # frames within each band, so the picks cover the whole fight.
    quota = [0] * len(bands)
    while sum(quota) < PER_FIGHT and any(quota[i] < len(band) for i, band in enumerate(bands)):
        for i, band in enumerate(bands):
            if quota[i] < len(band) and sum(quota) < PER_FIGHT:
                quota[i] += 1
    picked = [band[int(j * len(band) / count)] for band, count in zip(bands, quota) for j in range(count)]
    return sorted(picked, key=lambda row: (row["seconds"], row["fighter"]))


def answered(annotations: list[dict]) -> dict[tuple[str, float], dict]:
    """Guard answers keyed by (job_id, event_time)."""
    return {(item["job_id"], round(float(item["event_time"]), 4)): item
            for item in annotations if is_guard_check(item)}


def score(annotations: list[dict]) -> dict:
    """How often the reading agrees with the answers, at today's line and at the best one."""
    pairs = []
    for item in annotations:
        if not is_guard_check(item):
            continue
        verdict = (item.get("corrected") or {}).get("guard")
        value = (item.get("predicted") or {}).get("reading")
        if verdict in {"up", "down"} and isinstance(value, (int, float)):
            pairs.append((float(value), verdict == "up"))
    unclear = sum(1 for item in annotations if is_guard_check(item)
                  and (item.get("corrected") or {}).get("guard") == "unclear")
    ups = sum(1 for _value, up in pairs if up)
    result = {"answered": len(pairs), "up": ups, "down": len(pairs) - ups, "unclear": unclear,
              "line": guard.HANDS_UP, "current": _agreement(pairs, guard.HANDS_UP), "best": None}
    if len(pairs) >= MIN_ANSWERS and min(ups, len(pairs) - ups) >= MIN_EACH:
        best = max((_agreement(pairs, line) for line in THRESHOLDS),
                   key=lambda row: (row["balanced"], -abs(row["line"] - guard.HANDS_UP)))
        result["best"] = best
    return result


def _agreement(pairs: list[tuple[float, bool]], line: float) -> dict:
    """Share of answers the reading agrees with when hands up means reading <= line.

    "balanced" is the mean of the hands-up and hands-down hit rates, so a
    line is not rewarded for calling everything "up" when most answers are up.
    """
    up = [value <= line for value, said_up in pairs if said_up]
    down = [value > line for value, said_up in pairs if not said_up]
    total = len(up) + len(down)
    hits = sum(up) + sum(down)
    rates = [sum(group) / len(group) for group in (up, down) if group]
    return {"line": line, "agree": round(100.0 * hits / total, 1) if total else None,
            "up_right": f"{sum(up)}/{len(up)}", "down_right": f"{sum(down)}/{len(down)}",
            "balanced": round(100.0 * sum(rates) / len(rates), 1) if rates else 0.0}


# Each answer carries the reading it was compared with, but not the body
# points behind it, so "why is a raised guard read as down?" could not be
# answered from the answers alone (owner, 2026-12-11: 19 of 36 hands-up
# answers read above the line). The export pairs every answer with the
# fighter's pose over the smoothing window around that frame, so other ways
# of measuring the guard can be tested against the same answers offline.
EXPORT_WINDOW_SECONDS = 0.5


def export(annotations: list[dict], tracking_by_job: dict[str, Path]) -> dict:
    """Every guard answer with the answered fighter's keypoints around that frame."""
    wanted: dict[str, list[dict]] = {}
    for item in annotations:
        if not is_guard_check(item):
            continue
        predicted, corrected = item.get("predicted") or {}, item.get("corrected") or {}
        if item["job_id"] in tracking_by_job and predicted.get("fighter") in ("A", "B"):
            wanted.setdefault(item["job_id"], []).append({
                "job_id": item["job_id"], "fighter": predicted["fighter"], "frame": predicted.get("frame"),
                "seconds": round(float(item["event_time"]) - TIME_OFFSET[predicted["fighter"]], 3),
                "verdict": corrected.get("guard"), "reading": predicted.get("reading"), "raw": predicted.get("raw"),
                "line": predicted.get("line"), "definition": predicted.get("definition"), "window": []})
    for job_id, answers in wanted.items():
        tracking = tracking_by_job[job_id]
        if not tracking.is_file():
            continue
        with tracking.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                seconds = float(record.get("time_seconds") or 0.0)
                for answer in answers:
                    if abs(seconds - answer["seconds"]) > EXPORT_WINDOW_SECONDS:
                        continue
                    observation = (record.get(f"fighter_{answer['fighter']}") or {}).get("observation") or {}
                    if observation.get("keypoints") is None:
                        continue
                    answer["window"].append({"frame": int(record.get("source_frame") or 0), "seconds": seconds,
                                             "keypoints": observation.get("keypoints"),
                                             "keypoint_conf": observation.get("keypoint_conf"),
                                             "box": observation.get("box")})
    rows = [answer for answers in wanted.values() for answer in answers]
    return {"version": 1, "hands_up_line": guard.HANDS_UP, "definition": guard.GUARD_DEFINITION,
            "window_seconds": EXPORT_WINDOW_SECONDS, "answers": sorted(rows, key=lambda r: (r["job_id"], r["seconds"]))}
