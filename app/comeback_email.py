"""Bring people back to their training (owner, 2026-12-01: "send emails a lot
more often so they actually go to the website").

Two notes to someone who analysed a fight and then went quiet: a week after
their last fight or training session, and again at three weeks. Each carries
only their own training - what their latest fight found to work on and the
first drill (core.report.fix_first / more_training) - and the way back in. No
prices, no plans. Sent to accounts that keep the training emails on (the same
switch as the weekly note, accounts.weekly_email), to a confirmed address that
mail is known to reach, never more than one optional email in three days
(OPTIONAL_GAP), and once per quiet spell.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from core import referrals
from core.report import fix_first, more_training

STEPS = ((7, 10, "7"), (21, 24, "21"))       # days quiet: from, until, name
EVENTS = {"7": "comeback_7_sent", "21": "comeback_21_sent"}
OPTIONAL_GAP = timedelta(days=3)


def _moment(stamp: object) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(stamp))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def last_activity(records: list[dict], sessions: list[dict]) -> datetime | None:
    moments = [_moment(r.get("created_at")) for r in records] + [_moment(s.get("created_at")) for s in sessions]
    moments = [m for m in moments if m is not None]
    return max(moments) if moments else None


def step_due(last: datetime | None, now: datetime) -> str | None:
    if last is None:
        return None
    days = (now - last).total_seconds() / 86400
    return next((name for start, end, name in STEPS if start <= days < end), None)


def build(records: list[dict], step: str, base_url: str, invite_link: str | None = None) -> tuple[str, str] | None:
    """(subject, body) for one person, or None when there is nothing of theirs to say."""
    base = base_url.rstrip("/")
    card, more = None, []
    for record in records:
        card = fix_first(record["report"], record["fighter"])
        if card is not None:
            more = more_training(record["report"], record["fighter"])
            break
    if step == "7":
        subject = "Your training plan is waiting"
        opening = "It has been a week since your last fight or training session on WarriorIQ."
    else:
        subject = "Three weeks on: pick up where you left off"
        opening = "It has been three weeks since your last fight or training session on WarriorIQ."
    lines = [opening, ""]
    if card is not None:
        found = [card["title"]] + [item["title"] for item in more]
        lines.append("Your latest fight found these to work on:")
        lines += [f"- {title}" for title in found[:4]]
        drill = card.get("drill")
        if drill:
            lines += ["", f"Start with this drill: {drill['name']}", drill["prescription"]]
    else:
        lines.append("Your training plan and your numbers are where you left them.")
    lines += ["",
              "Film your next round and WarriorIQ shows whether the training moved your numbers.",
              "",
              f"{base}/camp",
              "",
              f"Analyse a new fight: {base}/analyze"]
    lines += referrals.email_lines(invite_link)
    lines += ["",
              "You get training emails because you have a WarriorIQ account. "
              f"Turn them off in Settings: {base}/settings/privacy#weeklyEmail"]
    return subject, "\n".join(lines)
