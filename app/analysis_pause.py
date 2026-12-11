"""The owner's "analysis paused" notice (owner, 2026-12-11).

The analysis PC was off for almost three days. Fights were still accepted
and queued - that part works - but the page told people "The analysis
machine is asleep and is being woken now", which was not true, and nobody
learned of the wait before uploading. When the owner knows the PC will be
off, they switch this on from the admin page, optionally with the day it is
back. Uploads still work; the upload and fighter-picking pages and the
message after Start say plainly that the fight will wait.

Shown only while the analysis PC is really not connected: switching the PC
back on is enough, so a forgotten switch never tells anyone a wrong thing.
Stored as one small file beside the jobs, like the worker alerts' flags.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

FILE = "analysis_pause.json"


def get(outputs: Path) -> dict | None:
    try:
        data = json.loads((Path(outputs) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def set_paused(outputs: Path, back_on: str | None, by: int) -> dict:
    back = None
    if back_on:
        back = date.fromisoformat(back_on).isoformat()        # ValueError for anything else
    data = {"paused_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "back_on": back, "by": by}
    path = Path(outputs) / FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)
    return data


def clear(outputs: Path) -> None:
    (Path(outputs) / FILE).unlink(missing_ok=True)


def notice(pause: dict | None, worker_connected: bool, today: date | None = None) -> str | None:
    """The sentence people see, or None when nothing should be said."""
    if not pause or worker_connected:
        return None
    today = today or datetime.now(timezone.utc).date()
    back = pause.get("back_on")
    when = ""
    if back:
        try:
            day = date.fromisoformat(back)
        except ValueError:
            day = None
        if day and day >= today:
            when = f" until {day.strftime('%A %d %B').replace(' 0', ' ')}"
    return (f"Fight analysis is paused{when}: our analysis computer is offline. You can still upload "
            "and pick your fighters now. Your fight is saved and waits in line, and we email you the "
            "moment your report is ready.")
