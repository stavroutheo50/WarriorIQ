"""One email to people who signed up but never chose a video (owner, 2026-11-29).

The funnel: 4 of the last 10 new accounts opened the upload page and stopped
before choosing a video - most likely they had no fight on their phone. One
email, a day to three days after sign-up, with how to film a first round in
two minutes and the way in. It encourages using the product, so it goes only
to accounts that agreed to product emails at sign-up or in Settings
(accounts.marketing_consent), never to an under-18 account, only to a
confirmed address, and once per account ever. No prices or plans in it.
"""

from __future__ import annotations

from datetime import datetime, timedelta

EVENT = "first_video_nudge_sent"
SEND_AFTER = timedelta(days=1)
SEND_UNTIL = timedelta(days=3)
SUBJECT = "Film your first round in two minutes"


def window(now: datetime) -> tuple[str, str]:
    """The sign-up times due an email now: between three days and one day ago."""
    return (now - SEND_UNTIL).isoformat(), (now - SEND_AFTER).isoformat()


def body(base_url: str) -> str:
    base = base_url.rstrip("/")
    return "\n".join([
        "Your first WarriorIQ analysis is still waiting for a video.",
        "",
        "No fight on your phone? A sparring round or two filmed at your next session is enough:",
        "1. Phone sideways (landscape), on the ropes, a tripod or held by a teammate.",
        "2. Side-on to the fighters, chest height or higher, far enough back to see both from head to feet.",
        "3. Keep it still: no zooming or following the action.",
        "4. One or two rounds is plenty.",
        "",
        "No partner today? Film 30 seconds of shadowboxing, bag or pad work and choose Solo session.",
        "",
        f"Upload it here: {base}/analyze",
        f"More filming tips: {base}/how-to-record-a-fight-for-analysis",
        "",
        "You get this because you agreed to product emails from WarriorIQ. "
        f"Turn them off in Settings: {base}/settings/privacy",
    ])


# A second, shorter note a week after sign-up for anyone still without a video
# (owner, 2026-12-01: more emails that bring people back). Same consent and
# once per account.
SECOND_EVENT = "first_video_nudge_2_sent"
SECOND_AFTER = timedelta(days=6)
SECOND_UNTIL = timedelta(days=8)
SECOND_SUBJECT = "Your first analysis takes one round"


def second_window(now: datetime) -> tuple[str, str]:
    return (now - SECOND_UNTIL).isoformat(), (now - SECOND_AFTER).isoformat()


def second_body(base_url: str) -> str:
    base = base_url.rstrip("/")
    return "\n".join([
        "Your WarriorIQ account is ready, and your first analysis is one round of video away.",
        "",
        "Film one round of sparring at your next session - phone sideways, side-on, both fighters "
        "head to feet - and upload it. WarriorIQ follows both fighters and gives you a training plan "
        "made from what it saw.",
        "",
        f"{base}/analyze",
        "",
        "Training on your own? 30 seconds of shadowboxing or bag work works too: choose Solo session.",
        "",
        "You get this because you agreed to product emails from WarriorIQ. "
        f"Turn them off in Settings: {base}/settings/privacy",
    ])
