"""Strike marking: the owner taps every strike in their own fights (2026-12-06).

Measured 2026-12-06 (tools/strike_errors.py): of the strikes a report counts
on hand-labelled clips, 44% were thrown, and it found 39% of the strikes
thrown. The biggest single cause was the defender's guard being knocked back
and read as a strike of their own. Nothing the action engine measures
separates those echoes from real strikes - speed, extension, reach and guard
distance have nearly the same medians for both - so no threshold can be
tuned to fix it without fitting the 73 labelled strikes there are. The fix
is a strike model trained on real fights marked by a person, and this page
collects those marks.

The admin plays one of their own finished fights here and taps each strike as
it happens: whose it was and whether it was a punch, kick or knee. One
marking session covers the stretch played from "Start" to "Finish", so a
strike in that stretch that was not tapped really was not thrown, and the
benchmark can count misses as well as false strikes
(tools/benchmark_dense_strikes.py). "Can't see" marks stretches nobody could
judge, which are left out of both sides.

Stored as strike_marks.json beside the analysis's tracking.jsonl, because the
fighters are "A" and "B" as that tracking calls them, and deleted with the
fight. The marks never change a report. The download is the folder the
benchmark and training read (dataset/public/own_fights/<name>/), one per
session; it holds the fight's pose track, so it stays off Git like the rest
of that folder.

In app/ rather than core/: it is not analysis, and core/*.py is the worker's
analysis-code fingerprint.
"""

from __future__ import annotations

import gzip
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

FILE = "strike_marks.json"
FIGHTERS = ("A", "B")
FAMILIES = ("punch", "kick", "knee")
RATES = (1.0, 0.5, 0.25)
# A tap lands after the strike is seen. About 0.2 s of a person's own time is
# the usual visual reaction; slowed playback shrinks it in video time, so the
# export moves each tap back by REACTION_SECONDS * rate. The raw tap is kept
# beside it, so this can be changed and the keys rebuilt.
REACTION_SECONDS = 0.2
MAX_MARKS = 2000
MAX_SESSIONS = 50


class MarkError(ValueError):
    """The session sent by the page cannot be stored as it is."""


def load(directory: Path) -> dict:
    path = Path(directory) / FILE
    if not path.is_file():
        return {"version": 1, "sessions": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "sessions": []}
    if not isinstance(data, dict) or not isinstance(data.get("sessions"), list):
        return {"version": 1, "sessions": []}
    return data


def _write(directory: Path, data: dict) -> None:
    path = Path(directory) / FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    temporary.replace(path)


def _number(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise MarkError(f"{name} is not a number") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise MarkError(f"{name} is not a number")
    return number


def clean_session(raw: dict, duration: float | None) -> dict:
    """The session the page sent, checked: times inside the stretch played."""
    if not isinstance(raw, dict):
        raise MarkError("no session")
    rate = _number(raw.get("rate"), "rate")
    if rate not in RATES:
        raise MarkError("unknown speed")
    start, end = (_number(value, "covered") for value in (raw.get("covered") or [None, None])[:2])
    limit = (float(duration) + 1.0) if duration else None
    if start < 0 or end - start < 1.0 or (limit is not None and end > limit):
        raise MarkError("the stretch played is too short or outside the video")
    unreadable = []
    for span in raw.get("unreadable") or []:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise MarkError("a can't-see stretch is malformed")
        a, b = _number(span[0], "can't see"), _number(span[1], "can't see")
        a, b = max(start, min(a, b)), min(end, max(a, b))
        if b > a:
            unreadable.append([round(a, 3), round(b, 3)])
    marks = []
    for mark in raw.get("marks") or []:
        if not isinstance(mark, dict):
            raise MarkError("a mark is malformed")
        fighter, family = mark.get("fighter"), mark.get("family")
        if fighter not in FIGHTERS or family not in FAMILIES:
            raise MarkError("a mark has an unknown fighter or strike")
        t = _number(mark.get("t"), "mark time")
        if not start <= t <= end + 0.5:
            raise MarkError("a mark is outside the stretch played")
        marks.append({"t": round(t, 3), "fighter": fighter, "family": family})
    if len(marks) > MAX_MARKS:
        raise MarkError("too many marks in one session")
    return {"saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rate": rate,
            "covered": [round(start, 3), round(end, 3)], "unreadable": unreadable,
            "marks": sorted(marks, key=lambda m: m["t"])}


def add_session(directory: Path, raw: dict, duration: float | None) -> dict:
    data = load(directory)
    if len(data["sessions"]) >= MAX_SESSIONS:
        raise MarkError("this fight already has the most marking sessions it can hold")
    session = clean_session(raw, duration)
    data["sessions"].append(session)
    _write(directory, data)
    return session


def delete_session(directory: Path, index: int) -> bool:
    data = load(directory)
    if not 0 <= int(index) < len(data["sessions"]):
        return False
    data["sessions"].pop(int(index))
    _write(directory, data)
    return True


def summary(directory: Path) -> dict:
    sessions = load(directory)["sessions"]
    watched = sum(s["covered"][1] - s["covered"][0] - sum(b - a for a, b in s.get("unreadable") or [])
                  for s in sessions)
    return {"sessions": len(sessions), "marks": sum(len(s["marks"]) for s in sessions),
            "watched_seconds": round(watched, 1)}


def answer_key(session: dict) -> dict:
    """One session as tools/benchmark_dense_strikes.py reads strikes.json."""
    rate = float(session.get("rate") or 1.0)
    shift = REACTION_SECONDS * rate
    start, end = session["covered"]
    strikes = [{"t": round(max(start, m["t"] - shift), 3), "tapped_at": m["t"], "fighter": m["fighter"],
                "family": m["family"], "outcome": "unclear", "sure": True} for m in session["marks"]]
    return {"covered": [start, end], "unreadable": session.get("unreadable") or [], "strikes": strikes,
            "notes": (f"Marked by a person on the WarriorIQ admin strike-marking page, watching at {rate:g}x "
                      f"speed, saved {session.get('saved_at')}. Fighters A and B are as the analysis's "
                      f"tracking names them. Each tap is moved back {shift:.2f} s for reaction time "
                      "(tapped_at is the raw tap). Outcomes were not asked.")}


def export_zip(directory: Path, job_id: str, ruleset: str | None) -> bytes:
    """Every session as a dataset/public/own_fights/<job>_<n>/ folder, zipped."""
    directory = Path(directory)
    sessions = load(directory)["sessions"]
    tracking = (directory / "tracking.jsonl").read_bytes()
    track = gzip.compress(tracking, mtime=0)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for number, session in enumerate(sessions, 1):
            folder = f"own_fights/{job_id}_{number}/"
            key = json.dumps(answer_key(session), indent=1)
            archive.writestr(folder + "strikes.json", key)
            archive.writestr(folder + "strikes.human.json", key)
            archive.writestr(folder + "track.jsonl.gz", track)
            archive.writestr(folder + "source.json", json.dumps(
                {"job_id": job_id, "ruleset": ruleset, "source": "admin_strike_marks",
                 "covered": session["covered"]}, indent=1))
    return buffer.getvalue()


def track_zip(directory: Path, job_id: str, ruleset: str | None, video_name: str | None,
              video_sha256: str | None) -> bytes:
    """The fight's pose track alone, as dataset/public/own_fights/<job>/, zipped (2026-12-22).

    For a fight with no marks: the analysis PC deletes its copy of the track
    once the website has it, so the strike-clip sheets for an answer key
    (tools/strike_clips.py) need it from here. source.json names the video and
    its SHA-256, so the PC pairs the track with that exact file and no other.
    """
    directory = Path(directory)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"own_fights/{job_id}/track.jsonl.gz",
                         gzip.compress((directory / "tracking.jsonl").read_bytes(), mtime=0))
        archive.writestr(f"own_fights/{job_id}/source.json", json.dumps(
            {"job_id": job_id, "ruleset": ruleset, "source": "admin_track", "video": video_name or "",
             "source_video_sha256": video_sha256 or ""}, indent=1))
    return buffer.getvalue()
