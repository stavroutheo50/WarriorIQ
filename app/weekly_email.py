"""The weekly progress email (owner, 2026-11-26).

From the competitor teardown: a weekly note is what brings people back to
train. This one carries only the person's own training record - fights
analysed and training sessions counted this week, the drill from their latest
fight (core.report.fix_first, core/drills.py) and the faults that keep coming
back (core.camp.recurring_faults). No promotion, no plans or prices, nothing
that is not already on their Fight Camp page. Sent once a week, on the
weekday and at the hour the person signed up (owner, 2026-12-12: sending
everyone at once on Monday was more than the mail provider takes), to active
accounts with a confirmed address that have analysed at
least one fight and have not turned it off in Settings (accounts.weekly_email).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from core import referrals
from core.camp import recurring_faults
from core.report import fix_first

EVENT = "weekly_email_sent"
CYCLE = timedelta(days=7)
# Never two weekly emails closer than this (the switch from Monday sends).
MIN_GAP = timedelta(days=6)
# At most this many per hourly sweep; the rest go next hour.
PER_SWEEP = 15


def cycle(signed_up: object, now: datetime) -> int:
    """Whole weeks since signup: 1 a week after, 2 two weeks after... 0 before, or when unknown."""
    try:
        start = datetime.fromisoformat(str(signed_up))
    except ValueError:
        return 0
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return max(0, (now - start) // CYCLE)


def recent(last_sent: object, now: datetime) -> bool:
    """Whether the last weekly email went less than MIN_GAP ago."""
    return _after(last_sent, now - MIN_GAP)


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _after(stamp: object, since: datetime) -> bool:
    try:
        moment = datetime.fromisoformat(str(stamp))
    except ValueError:
        return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment >= since


def build(records: list[dict], sessions: list[dict], now: datetime, base_url: str,
          invite_link: str | None = None) -> tuple[str, str] | None:
    """(subject, body) for one person, or None when there is nothing of theirs to say.

    ``records`` are their fights newest first, each {"job_id", "created_at",
    "report", "fighter"}; ``sessions`` their training sessions (core.db).
    """
    if not records:
        return None
    since = now - timedelta(days=7)
    fights_this_week = sum(1 for record in records if _after(record.get("created_at"), since))
    counted = sum(1 for item in sessions if item.get("verdict") == "counted" and _after(item.get("created_at"), since))
    base = base_url.rstrip("/")
    lines = ["Your week on WarriorIQ", ""]
    if fights_this_week or counted:
        lines.append(f"This week: {_plural(fights_this_week, 'fight')} analysed, "
                     f"{_plural(counted, 'training session')} counted.")
    else:
        lines.append("No fights or training sessions this week. One session is enough to keep the habit going.")
    card = None
    for record in records:
        card = fix_first(record["report"], record["fighter"])
        if card is not None:
            break
    if card is not None:
        lines += ["", f"From your latest fight, fix this first: {card['title']}"]
        if card["detail"]:
            lines.append(card["detail"])
        drill = card.get("drill")
        if drill:
            lines += ["", f"This week's drill: {drill['name']}", drill["prescription"]]
            how = drill.get("how")
            if how:
                lines += [f"{index}. {step['label']}: {step['text']}" for index, step in enumerate(how["steps"], 1)]
                lines.append(how["solo"])
    faults = recurring_faults(records)["faults"]
    if faults:
        lines += ["", "Keeps coming back:"]
        lines += [f"- {fault['label']}: flagged in {fault['seen']} of your last {fault['of']} fights, "
                  + ("still showing in your latest." if fault["in_latest"] else "not flagged in your latest.")
                  for fault in faults]
    lines += ["", f"Open Fight Camp: {base}/camp"]
    lines += referrals.email_lines(invite_link)
    lines += ["",
              "You get this weekly note because you have a WarriorIQ account. "
              f"Turn it off in Settings: {base}/settings/privacy#weeklyEmail"]
    return "Your week on WarriorIQ", "\n".join(lines)
