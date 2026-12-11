"""What the admin page shows about the whole service, in one place (owner, 2026-11-15).

"Organise the admin panel and make it have the most information it can." Every
number here is a count read from the database or the data folders at the time
of the request; nothing is estimated or sampled. Counts only, plus the email
address of an account where a row needs one - the admin page is already
restricted to the configured administrator emails, and every visit is logged.

Kept apart from app/main.py so the page template stays presentation only.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core.config import DB_PATH, OUTPUTS, UPLOADS
from core.db import connection, init_db

# Walking the report folders reads every file's size. Fine once; not on every
# refresh of the admin page, so the result is kept for a few minutes.
_STORAGE_TTL_SECONDS = 300.0
_storage_cache: dict = {}
_storage_lock = threading.Lock()


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def _folder_bytes(root: Path) -> tuple[int, int]:
    """Total size and number of files under `root`, without following links."""
    total, count = 0, 0
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                            count += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return total, count


def storage(now: float | None = None) -> dict:
    """Bytes used by uploads, reports and the database, and the disk's free space."""
    now = time.monotonic() if now is None else now
    with _storage_lock:
        if _storage_cache and now - _storage_cache["at"] < _STORAGE_TTL_SECONDS:
            return _storage_cache["value"]
    uploads_bytes, uploads_files = _folder_bytes(Path(UPLOADS))
    outputs_bytes, outputs_files = _folder_bytes(Path(OUTPUTS))
    database_bytes = 0
    for suffix in ("", "-wal", "-shm"):
        try:
            database_bytes += Path(f"{DB_PATH}{suffix}").stat().st_size
        except OSError:
            pass
    try:
        disk = shutil.disk_usage(Path(UPLOADS) if Path(UPLOADS).exists() else Path(DB_PATH).parent)
        disk_free, disk_total = disk.free, disk.total
    except OSError:
        disk_free = disk_total = None
    value = {"uploads_bytes": uploads_bytes, "uploads_files": uploads_files,
             "outputs_bytes": outputs_bytes, "outputs_files": outputs_files,
             "database_bytes": database_bytes, "disk_free_bytes": disk_free, "disk_total_bytes": disk_total,
             "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with _storage_lock:
        _storage_cache.update({"at": now, "value": value})
    return value


def accounts(now: datetime | None = None) -> dict:
    """How many accounts, how new, and how they are set up."""
    now = now or datetime.now(timezone.utc)
    day, week, month = (_iso(now - timedelta(days=n)) for n in (1, 7, 30))
    init_db()
    with connection() as con:
        row = con.execute(
            """SELECT COUNT(*) AS total,
                      COALESCE(SUM(a.created_at >= ?),0) AS new_day,
                      COALESCE(SUM(a.created_at >= ?),0) AS new_week,
                      COALESCE(SUM(a.created_at >= ?),0) AS new_month,
                      COALESCE(SUM(a.email_verified_at IS NOT NULL AND a.email_verified_at <> ''),0) AS verified,
                      COALESCE(SUM(a.account_status <> 'active'),0) AS suspended,
                      COALESCE(SUM(a.guardian_approval_status = 'pending_guardian'),0) AS guardian_pending,
                      COALESCE(SUM(a.marketing_consent = 1),0) AS marketing,
                      COALESCE(SUM(p.account_type = 'coach'),0) AS coaches
               FROM accounts a LEFT JOIN profiles p ON p.id = a.profile_id""",
            (day, week, month),
        ).fetchone()
        plans = con.execute(
            """SELECT COALESCE(NULLIF(plan_override,''), plan) AS plan, COUNT(*) AS n
               FROM accounts GROUP BY 1 ORDER BY n DESC""").fetchall()
        # Accounts per linked sign-in provider (2026-11-22): the host has no
        # shell, so this is where the owner sees which sign-ins are in use.
        providers = con.execute(
            "SELECT provider, COUNT(DISTINCT account_id) AS n FROM oauth_identities GROUP BY provider").fetchall()
        signed_in = con.execute(
            "SELECT COUNT(DISTINCT account_id) FROM sessions WHERE expires_at > ?", (_iso(now),)).fetchone()[0]
        recent = con.execute(
            """SELECT a.id, a.email, a.created_at, a.account_status,
                      COALESCE(NULLIF(a.plan_override,''), a.plan) AS plan,
                      a.email_verified_at IS NOT NULL AND a.email_verified_at <> '' AS verified,
                      COALESCE(p.account_type,'athlete') AS account_type,
                      (SELECT COUNT(*) FROM fights f WHERE f.profile_id = a.profile_id) AS fights
               FROM accounts a LEFT JOIN profiles p ON p.id = a.profile_id
               ORDER BY a.id DESC LIMIT 12""").fetchall()
    result = dict(row)
    result["athletes"] = result["total"] - result["coaches"]
    result["plans"] = [dict(item) for item in plans]
    result["sign_in_providers"] = {str(item["provider"]): int(item["n"]) for item in providers}
    result["signed_in"] = int(signed_in)
    result["recent"] = [dict(item) for item in recent]
    return result


def fights(now: datetime | None = None) -> dict:
    """Saved analyses: how many, how recent, which rules, and whether videos are still held."""
    now = now or datetime.now(timezone.utc)
    day, week, month = (_iso(now - timedelta(days=n)) for n in (1, 7, 30))
    init_db()
    with connection() as con:
        row = con.execute(
            """SELECT COUNT(*) AS total,
                      COALESCE(SUM(created_at >= ?),0) AS new_day,
                      COALESCE(SUM(created_at >= ?),0) AS new_week,
                      COALESCE(SUM(created_at >= ?),0) AS new_month,
                      COALESCE(SUM(video_path <> ''),0) AS videos_held,
                      COUNT(DISTINCT profile_id) AS profiles
               FROM fights""",
            (day, week, month),
        ).fetchone()
        rulesets = con.execute(
            "SELECT ruleset, COUNT(*) AS n FROM fights GROUP BY ruleset ORDER BY n DESC").fetchall()
        types = con.execute(
            "SELECT fight_type, COUNT(*) AS n FROM fights GROUP BY fight_type ORDER BY n DESC").fetchall()
        recent = con.execute(
            """SELECT f.job_id, f.created_at, f.ruleset, f.fight_type, f.video_path <> '' AS video_held,
                      a.email
               FROM fights f LEFT JOIN accounts a ON a.profile_id = f.profile_id
               ORDER BY f.id DESC LIMIT 15""").fetchall()
        interest = con.execute(
            "SELECT plan_key, COUNT(DISTINCT account_id) AS n FROM plan_interest GROUP BY plan_key ORDER BY n DESC"
        ).fetchall()
    result = dict(row)
    result["rulesets"] = [dict(item) for item in rulesets]
    result["types"] = [dict(item) for item in types]
    result["recent"] = [dict(item) for item in recent]
    result["plan_interest"] = [dict(item) for item in interest]
    return result


def failures(now: datetime | None = None) -> dict:
    """Analyses that failed in the last 30 days: by reason, and the latest few."""
    now = now or datetime.now(timezone.utc)
    month = _iso(now - timedelta(days=30))
    init_db()
    with connection() as con:
        reasons = con.execute(
            """SELECT reason, COUNT(*) AS n FROM analysis_failures WHERE occurred_at >= ?
               GROUP BY reason ORDER BY n DESC""", (month,)).fetchall()
        recent = con.execute(
            """SELECT f.job_id, f.stage, f.reason, f.detail, f.attempts, f.occurred_at, a.email
               FROM analysis_failures f LEFT JOIN accounts a ON a.id = f.account_id
               ORDER BY f.id DESC LIMIT 10""").fetchall()
    return {"total_month": sum(int(item["n"]) for item in reasons),
            "reasons": [dict(item) for item in reasons], "recent": [dict(item) for item in recent]}


LONG_WAIT_HOURS = 1
_WAIT_OUTCOMES = {"complete": "Report ready", "error": "Failed", "interrupted": "Stopped",
                  "queued": "Still waiting", "running": "Being analysed"}


def long_waits(jobs: list[tuple[str, dict]], now: datetime | None = None, days: int = 7) -> list[dict]:
    """Fights that waited an hour or more for the analysis computer, and how each ended (owner, 2026-12-11).

    The PC was off for almost three days and fights piled up. The failures
    table shows what failed and the queue what is still waiting, but not
    which fights went through the backlog and whether each got its report.
    Read from each job's own file: queued_at_epoch is when Start was pressed,
    worker_started_at_epoch when the computer picked it up; a fight still
    queued has waited until now. A fight that failed and was tried again
    starts its clock again, so its wait shows only the last try's.
    """
    now_epoch = (now or datetime.now(timezone.utc)).timestamp()
    since = now_epoch - days * 86400
    rows = []
    for job_id, job in jobs:
        try:
            queued = float(job.get("queued_at_epoch"))
        except (TypeError, ValueError):
            continue
        started = job.get("worker_started_at_epoch")
        status = str(job.get("status") or "")
        if queued < since or (started is None and status != "queued"):
            continue
        waited = (float(started) if started is not None else now_epoch) - queued
        if waited < LONG_WAIT_HOURS * 3600:
            continue
        owner = str(job.get("owner_key") or "")
        account = owner.split(":", 1)[1] if owner.startswith("account:") else ""
        rows.append({"job_id": job_id, "account_id": int(account) if account.isdigit() else None,
                     "queued_at": _iso(datetime.fromtimestamp(queued, timezone.utc)),
                     "waited_hours": round(waited / 3600, 1), "status": status,
                     "outcome": _WAIT_OUTCOMES.get(status, status.replace("_", " ") or "unknown"),
                     "bad": status not in {"complete", "queued", "running"}})
    owners: dict[int, str] = {}
    ids = {row["account_id"] for row in rows if row["account_id"] is not None}
    if ids:
        init_db()
        with connection() as con:
            marks = ",".join("?" * len(ids))
            owners = {int(row["id"]): row["email"] for row in con.execute(
                f"SELECT id, email FROM accounts WHERE id IN ({marks})", tuple(ids))}
    for row in rows:
        row["email"] = owners.get(row["account_id"]) if row["account_id"] is not None else "guest"
    return sorted(rows, key=lambda row: row["queued_at"])


def live_jobs(jobs: list[tuple[str, dict]]) -> dict:
    """The analyses the site is holding right now, by status, and the active ones."""
    counts: dict[str, int] = {}
    active = []
    for job_id, job in jobs:
        status = str(job.get("status") or "unknown")
        counts[status] = counts.get(status, 0) + 1
        if status in {"queued", "running"}:
            active.append({"job_id": job_id, "status": status, "stage": job.get("stage") or "",
                           "percent": job.get("percent"), "owner_key": job.get("owner_key") or "",
                           "ruleset": job.get("ruleset") or ""})
    owners = {}
    account_ids = {int(item["owner_key"].split(":", 1)[1]) for item in active
                   if item["owner_key"].startswith("account:") and item["owner_key"].split(":", 1)[1].isdigit()}
    if account_ids:
        init_db()
        with connection() as con:
            marks = ",".join("?" * len(account_ids))
            owners = {int(row["id"]): row["email"] for row in con.execute(
                f"SELECT id, email FROM accounts WHERE id IN ({marks})", tuple(account_ids))}
    for item in active:
        owner = item.pop("owner_key")
        account = owner.split(":", 1)[1] if owner.startswith("account:") else ""
        item["email"] = owners.get(int(account)) if account.isdigit() else ("guest" if owner else "")
    return {"counts": dict(sorted(counts.items())), "active": active}


# --- Email (owner, 2026-11-16) -------------------------------------------------
# A friend's password reset never reached his iCloud inbox. The admin page now
# shows how mail is sent and every account email the site tried to send, so
# "was it sent?" has an answer. "Sent" means the mail server accepted it;
# whether the receiving inbox then delivers it, or files it as junk, the site
# cannot see.

EMAIL_EVENTS = {
    "password_reset_requested": "Password reset link",
    "email_verification_requested": "Email verification",
    "email_verification_resent": "Email verification (resent)",
    "email_verification_reminder_sent": "Email verification (reminder)",
    "guardian_approval_requested": "Guardian approval request",
    "email_change_requested": "Email change confirmation",
    "coach_invite_created": "Coaching invitation",
    "gym_invite_created": "Gym invitation",
    "admin_plan_granted": "Plan approved",
    "report_ready_emailed": "Fight report ready",
    "analysis_failed_emailed": "Analysis could not finish",
    "weekly_email_sent": "Weekly progress email",
    "first_video_nudge_sent": "First-video tips",
    "first_video_nudge_2_sent": "First-video reminder (week 1)",
    "comeback_7_sent": "Training plan waiting (1 week)",
    "comeback_21_sent": "Training plan waiting (3 weeks)",
}
# Emails a person can turn off; the rest are about something they asked for.
OPTIONAL_EVENTS = frozenset({"weekly_email_sent", "first_video_nudge_sent", "first_video_nudge_2_sent",
                             "comeback_7_sent", "comeback_21_sent"})
BOUNCE_LABELS = {"invalid": "Wrong address (no such mailbox)", "blocked": "Blocked or sent to spam",
                 "full": "Mailbox full"}
# Sent to someone other than the account the event belongs to.
_OTHER_RECIPIENT = {"guardian_approval_requested": "the guardian named at sign-up",
                    "coach_invite_created": "the person invited", "gym_invite_created": "the person invited"}


def _was_sent(metadata: dict) -> bool:
    # Invitations record {"emailed": bool}; the rest {"email_delivery": "sent" | ...}.
    return metadata.get("email_delivery") == "sent" or metadata.get("emailed") is True


def _domain(address: str) -> str:
    return address.rpartition("@")[2].strip().lower() if "@" in (address or "") else ""


def email_setup() -> dict:
    """How mail is sent, from the website's settings. Never the password."""
    from email.utils import parseaddr

    from core.config import SETTINGS
    from core.notifications import _from_header, email_settings_problem

    username = os.getenv("WARRIORIQ_SMTP_USERNAME", "").strip()
    sender = parseaddr(_from_header(os.getenv("WARRIORIQ_EMAIL_FROM", "").strip(), username))[1]
    host = os.getenv("WARRIORIQ_SMTP_HOST", "").strip()
    warnings = []
    if sender and username and _domain(sender) != _domain(username):
        warnings.append(
            f"The From address ({sender}) is on a different domain from the account that sends the mail "
            f"({username}). iCloud, Yahoo and Outlook often junk or silently drop such mail. Use the same "
            "address for both.")
    if _domain(sender) in _PERSONAL_MAIL:
        warnings.append(
            f"Mail is sent from a personal {_domain(sender)} mailbox. Gmail inboxes take it, but iCloud, Yahoo "
            "and Outlook/Hotmail often junk it or drop it without telling anyone.")
    return {"provider": SETTINGS.email_provider, "host": host, "port": os.getenv("WARRIORIQ_SMTP_PORT", "587"),
            "username": username, "sender": sender, "problem": email_settings_problem(), "warnings": warnings,
            # The setup that reaches every inbox: a mailbox on the site's own
            # domain, sent through the domain's own mail server, which the
            # domain's SPF and DKIM records vouch for.
            "own_domain": bool(sender) and _domain(sender) == SETTINGS.public_email_domain
                          and _domain(username or sender) == SETTINGS.public_email_domain,
            "domain": SETTINGS.public_email_domain}


_PERSONAL_MAIL = {"gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com", "icloud.com",
                  "me.com", "yahoo.com"}


def email_log(limit: int = 60, now: datetime | None = None) -> dict:
    """Account emails the site tried to send, newest first, and totals by inbox provider."""
    import json

    init_db()
    now = now or datetime.now(timezone.utc)
    kinds = tuple(EMAIL_EVENTS)
    marks = ",".join("?" * len(kinds))
    with connection() as con:
        rows = con.execute(
            f"""SELECT e.event_type, e.occurred_at, e.metadata_json, a.email
                FROM security_events e LEFT JOIN accounts a ON a.id = e.account_id
                WHERE e.event_type IN ({marks}) ORDER BY e.id DESC LIMIT ?""",
            (*kinds, max(1, min(int(limit), 300))),
        ).fetchall()
        month = con.execute(
            f"""SELECT e.metadata_json, a.email FROM security_events e LEFT JOIN accounts a ON a.id = e.account_id
                WHERE e.event_type IN ({marks}) AND e.event_type NOT IN ({",".join("?" * len(_OTHER_RECIPIENT))})
                AND e.occurred_at >= ?""",
            (*kinds, *_OTHER_RECIPIENT, _iso(now - timedelta(days=30))),
        ).fetchall()
    recent = []
    for row in rows:
        metadata = json.loads(row["metadata_json"] or "{}")
        sent = _was_sent(metadata)
        recent.append({
            "what": EMAIL_EVENTS[row["event_type"]], "at": row["occurred_at"],
            "to": _OTHER_RECIPIENT.get(row["event_type"]) or row["email"] or "deleted account",
            "sent": sent, "reason": "" if sent else (
                metadata.get("reason") or "Email is switched off or failed; the website log has the reason."),
        })
    providers: dict[str, dict] = {}
    for row in month:
        if not row["email"]:
            continue
        line = providers.setdefault(_domain(row["email"]), {"sent": 0, "not_sent": 0})
        line["sent" if _was_sent(json.loads(row["metadata_json"] or "{}")) else "not_sent"] += 1
    return {"recent": recent, "providers": dict(sorted(providers.items(), key=lambda kv: -sum(kv[1].values())))}


# --- Email health (owner, 2026-12-01) ------------------------------------------
# Whether the emails are going out, which kinds, and which addresses mail does
# not reach (core/bounces.py). Counts from what the site recorded; whether an
# accepted email then reached the inbox or Junk the site cannot see, except
# through the bounces that come back.

def email_health(now: datetime | None = None, recent_bounces: int = 12) -> dict:
    import json

    init_db()
    now = now or datetime.now(timezone.utc)
    kinds = tuple(EMAIL_EVENTS)
    marks = ",".join("?" * len(kinds))
    with connection() as con:
        rows = con.execute(
            f"SELECT event_type, occurred_at, metadata_json FROM security_events "
            f"WHERE event_type IN ({marks}) AND occurred_at >= ?",
            (*kinds, _iso(now - timedelta(days=30)))).fetchall()
        bounce_counts = {row[0]: row[1] for row in con.execute(
            "SELECT email_bounce_kind, COUNT(*) FROM accounts WHERE email_bounce_kind IS NOT NULL "
            "GROUP BY email_bounce_kind").fetchall()}
        with_email = con.execute(
            "SELECT COUNT(*) FROM accounts WHERE email IS NOT NULL AND email<>'' AND account_status='active'"
        ).fetchone()[0]
        latest = con.execute(
            "SELECT id, email, email_bounce_kind, email_bounce_at, email_bounce_detail FROM accounts "
            "WHERE email_bounce_kind IS NOT NULL ORDER BY email_bounce_at DESC LIMIT ?",
            (max(1, int(recent_bounces)),)).fetchall()
    week_start = _iso(now - timedelta(days=7))
    by_kind: dict[str, dict] = {}
    totals = {"week_sent": 0, "week_failed": 0, "month_sent": 0, "month_failed": 0}
    for row in rows:
        sent = _was_sent(json.loads(row["metadata_json"] or "{}"))
        if not sent and json.loads(row["metadata_json"] or "{}").get("email_delivery") == "nothing":
            continue                      # a weekly note with nothing to say was not an attempt
        line = by_kind.setdefault(row["event_type"], {"label": EMAIL_EVENTS[row["event_type"]],
                                                      "optional": row["event_type"] in OPTIONAL_EVENTS,
                                                      "week_sent": 0, "week_failed": 0,
                                                      "month_sent": 0, "month_failed": 0})
        for period in (("week",) if row["occurred_at"] >= week_start else ()) + ("month",):
            key = f"{period}_{'sent' if sent else 'failed'}"
            line[key] += 1
            totals[key] += 1
    attempts = totals["week_sent"] + totals["week_failed"]
    delivery = round(100 * totals["week_sent"] / attempts) if attempts else None
    bounced = sum(bounce_counts.get(kind, 0) for kind in ("invalid", "blocked"))
    bounce_share = round(100 * bounced / with_email, 1) if with_email else None
    warnings = []
    if delivery is not None and attempts >= 10 and delivery < 90:
        warnings.append(f"Only {delivery}% of this week's emails were accepted by the mail server. "
                        "Check the email settings below and the website log.")
    if bounce_share is not None and with_email >= 20 and bounce_share >= 5:
        warnings.append(f"{bounce_share}% of accounts have an address mail does not reach. Above about 5%, "
                        "Gmail and Outlook start treating a sender as careless; check sign-up for typos.")
    if bounce_counts.get("blocked", 0) >= 3:
        warnings.append(f"{bounce_counts['blocked']} addresses refuse our mail as blocked or spam. In cPanel, "
                        "Email Deliverability should show SPF, DKIM (and ideally DMARC) as valid.")
    return {
        "kinds": sorted(by_kind.values(), key=lambda line: (line["optional"], -line["month_sent"])),
        "totals": totals, "delivery_week": delivery, "attempts_week": attempts,
        "bounces": {BOUNCE_LABELS[kind]: bounce_counts.get(kind, 0) for kind in BOUNCE_LABELS},
        "bounced_share": bounce_share, "accounts_with_email": with_email,
        "recent_bounces": [{"account_id": row["id"], "email": row["email"],
                            "kind": BOUNCE_LABELS.get(row["email_bounce_kind"], row["email_bounce_kind"]),
                            "at": row["email_bounce_at"] or "", "detail": row["email_bounce_detail"] or ""}
                           for row in latest],
        "warnings": warnings,
    }


# --- One person, for support (owner, 2026-11-16) -------------------------------

def invites(now: datetime | None = None, top: int = 8) -> dict:
    """Invite a training partner (2026-12-02): who joined through a link, who analysed, points given."""
    now = now or datetime.now(timezone.utc)
    month = _iso(now - timedelta(days=30))
    init_db()
    with connection() as con:
        row = con.execute(
            """SELECT COUNT(*) AS joined,
                      COALESCE(SUM(a.created_at >= ?),0) AS joined_month,
                      COALESCE(SUM(EXISTS(SELECT 1 FROM fights f WHERE f.profile_id = a.profile_id)),0) AS analysed,
                      COUNT(DISTINCT a.referred_by) AS inviters
               FROM accounts a WHERE a.referred_by IS NOT NULL""", (month,)).fetchone()
        rewards = con.execute(
            """SELECT COUNT(*) AS n, COALESCE(SUM(points),0) AS points,
                      COALESCE(SUM(created_at >= ?),0) AS month FROM points_ledger WHERE reason='invited'""",
            (month,)).fetchone()
        people = con.execute(
            """SELECT i.id, i.email, COUNT(a.id) AS joined,
                      COALESCE(SUM(EXISTS(SELECT 1 FROM fights f WHERE f.profile_id = a.profile_id)),0) AS analysed,
                      MAX(a.created_at) AS latest
               FROM accounts a JOIN accounts i ON i.id = a.referred_by
               GROUP BY i.id ORDER BY joined DESC, latest DESC LIMIT ?""", (int(top),)).fetchall()
    result = dict(row)
    result["rewards"], result["points"], result["rewards_month"] = int(rewards["n"]), int(rewards["points"]), int(rewards["month"])
    result["analysed_share"] = round(100 * result["analysed"] / result["joined"]) if result["joined"] else None
    result["top"] = [dict(item) for item in people]
    return result


def person(query: str, limit: int = 5) -> list[dict]:
    """Everything the admin needs to help one person, for accounts whose email matches."""
    import json

    from core.payments import effective_plan_key, override_in_force

    query = (query or "").strip().lower()
    if not query:
        return []
    init_db()
    now = _iso(datetime.now(timezone.utc))
    with connection() as con:
        accounts_found = con.execute(
            """SELECT * FROM accounts WHERE lower(email) LIKE ? ORDER BY (lower(email)=?) DESC, id DESC LIMIT ?""",
            (f"%{query}%", query, max(1, min(int(limit), 10))),
        ).fetchall()
        cards = []
        for account in accounts_found:
            account = dict(account)
            account_id = int(account["id"])
            sessions = con.execute("SELECT COUNT(*) FROM sessions WHERE account_id=? AND expires_at>?",
                                   (account_id, now)).fetchone()[0]
            fights_saved = con.execute("SELECT COUNT(*) FROM fights WHERE profile_id=?",
                                       (int(account["profile_id"]),)).fetchone()[0]
            last_login = con.execute(
                "SELECT occurred_at FROM security_events WHERE account_id=? AND event_type='login_succeeded' "
                "ORDER BY id DESC LIMIT 1", (account_id,)).fetchone()
            events = con.execute(
                "SELECT event_type, severity, occurred_at, metadata_json FROM security_events WHERE account_id=? "
                "ORDER BY id DESC LIMIT 15", (account_id,)).fetchall()
            cards.append({
                "id": account_id, "email": account["email"], "status": account.get("account_status") or "active",
                # The plan the person actually has now, an ended grant ignored.
                "plan": effective_plan_key(account.get("plan"), account.get("plan_override"), account.get("email"),
                                           account.get("plan_override_until")),
                "given_plan": account.get("plan_override") if override_in_force(
                    account.get("plan_override"), account.get("plan_override_until")) else None,
                "given_until": account.get("plan_override_until"),
                "created_at": account.get("created_at") or "",
                "email_verified_at": account.get("email_verified_at"),
                "guardian_status": account.get("guardian_approval_status") or "not_applicable",
                "signed_in_devices": int(sessions), "fights": int(fights_saved),
                "last_sign_in": last_login[0] if last_login else None,
                "events": [{"type": event["event_type"].replace("_", " "), "severity": event["severity"],
                            "at": event["occurred_at"],
                            "email": _email_note(event["event_type"], json.loads(event["metadata_json"] or "{}"))}
                           for event in events],
            })
    return cards


def _email_note(event_type: str, metadata: dict) -> str:
    if event_type not in EMAIL_EVENTS:
        return ""
    return "email sent" if _was_sent(metadata) else "email NOT sent"


# --- Where new accounts stop (owner, 2026-11-22) -------------------------------
# Eight accounts in a week and two analysed a fight; nothing said where the
# other six stopped. Each step below is read from what the site already keeps
# (the account row, saved fights, the analyses it is holding) and from the
# journey_* events app.main records from 2026-11-22 on. For an account older
# than that, the steps between sign-up and a saved fight show as unknown
# unless one of the other sources proves them.

JOURNEY_STEPS = (
    ("signed_up", "Signed up"),
    ("upload_page", "Opened the upload page"),
    # From 2026-11-24: picked a file, then pressed Upload.
    ("video_chosen", "Chose a video"),
    ("upload_started", "Started the upload"),
    ("video_uploaded", "Uploaded a video"),
    ("fighter_picker", "Saw the pick-the-fighters frame"),
    ("fighters_picked", "Picked the fighters and started"),
    ("finished", "Got a finished report"),
)
_STEP_INDEX = {key: index for index, (key, _) in enumerate(JOURNEY_STEPS)}
JOURNEY_TRACKING_SINCE = "2026-11-22"
UPLOAD_STEPS_SINCE = "2026-11-24"      # "Chose a video" and "Started the upload"
_JOB_STEP = {"selecting": "video_uploaded", "uploading": "upload_started", "queued": "fighters_picked",
             "running": "fighters_picked", "interrupted": "fighters_picked", "error": "fighters_picked",
             "complete": "finished"}
_JOB_NOW = {"uploading": "upload still in progress", "selecting": "uploaded, has not picked the fighters",
            "queued": "waiting for the analysis computer", "running": "being analysed now",
            "interrupted": "analysis paused (computer stopped mid-way)", "error": "analysis failed"}


# Why a new account has not confirmed its email (owner, 2026-12-03), from
# what was recorded: the confirmation email, its reminder, a bounce, the code
# page's "Skip for now" (app/main.py CODE_SKIPPED_EVENT) and codes that did
# not work. Skips and code problems are recorded from 2026-12-03 only.
CONFIRM_EVENTS = ("email_verification_requested", "email_verification_resent", "email_verification_reminder_sent",
                  "email_code_skipped", "email_code_problem")
UNCONFIRMED_LABELS = {
    "wrong_address": "The address does not exist (mistyped?)",
    "blocked": "Their mail server refused our email",
    "not_sent": "Our confirmation email failed to send",
    "code_trouble": "Tried the code, it did not work",
    "skipped": "Tapped \"Skip for now\" and never came back to it",
    "not_opened": "Email sent, never used (not opened, or in spam)",
    "unknown": "No confirmation email on record",
}


def why_unconfirmed(account: dict, events: list[dict]) -> dict:
    """The likeliest reason, worst first, with the facts it rests on."""
    def sent(event):
        return _was_sent(event["meta"])

    requested = [e for e in events if e["type"] in {"email_verification_requested", "email_verification_resent"}]
    reminders = [e for e in events if e["type"] == "email_verification_reminder_sent"]
    problems = [e for e in events if e["type"] == "email_code_problem"]
    skipped = any(e["type"] == "email_code_skipped" for e in events)
    facts = []
    if requested:
        good = sum(1 for e in requested if sent(e))
        facts.append(f"{good} of {len(requested)} confirmation email{'' if len(requested) == 1 else 's'} sent")
    if reminders:
        facts.append("reminder sent" if any(sent(e) for e in reminders) else "reminder failed to send")
    if problems:
        facts.append(f"{len(problems)} code tr{'y' if len(problems) == 1 else 'ies'} failed")
    if skipped:
        facts.append("skipped the code page")
    bounce = account.get("email_bounce_kind")
    if bounce == "invalid":
        key = "wrong_address"
    elif bounce == "blocked":
        key = "blocked"
    elif requested and not any(sent(e) for e in requested + reminders):
        key = "not_sent"
    elif problems:
        key = "code_trouble"
    elif skipped:
        key = "skipped"
    elif requested:
        key = "not_opened"
    else:
        key = "unknown"
    return {"key": key, "label": UNCONFIRMED_LABELS[key], "facts": facts}


def _plan_now(row: dict, now: datetime) -> str:
    """The plan the account has today: a given plan until its end date, else its own."""
    given = str(row.get("plan_override") or "")
    until = str(row.get("plan_override_until") or "")
    if given and (not until or until >= _iso(now)):
        return given
    return str(row.get("plan") or "free")


def _test_marks(con) -> dict[int, bool]:
    """Accounts the owner marked as their own tests: account id -> marked (latest mark wins)."""
    marked: dict[int, bool] = {}
    for row in con.execute(
            """SELECT resource_id, metadata_json FROM security_events
               WHERE event_type='admin_marked_test_account' ORDER BY id"""):
        try:
            marked[int(row["resource_id"])] = bool(json.loads(row["metadata_json"] or "{}").get("test"))
        except (TypeError, ValueError):
            continue
    return marked


def last_day(now: datetime | None = None) -> dict:
    """The accounts and fights behind the overview's "last 24 hours" counts (owner, 2026-12-06).

    The tiles counted them, but nothing on the page said which ones they were,
    and the new-accounts list leaves out administrators and test accounts, so
    a count could not be found anywhere below it. Each row says whose it is.
    """
    from core.config import SETTINGS

    now = now or datetime.now(timezone.utc)
    since = _iso(now - timedelta(days=1))
    admins = {email.lower() for email in SETTINGS.admin_emails}
    init_db()
    with connection() as con:
        marked = _test_marks(con)
        accounts_rows = [dict(row) for row in con.execute(
            "SELECT id, email, created_at FROM accounts WHERE created_at >= ? ORDER BY created_at DESC", (since,))]
        fight_rows = [dict(row) for row in con.execute(
            """SELECT f.job_id, f.created_at, f.ruleset, f.original_name, a.id AS account_id, a.email
               FROM fights f LEFT JOIN accounts a ON a.profile_id = f.profile_id
               WHERE f.created_at >= ? ORDER BY f.created_at DESC""", (since,))]

    def whose(account_id, email) -> str:
        if str(email or "").lower() in admins:
            return "administrator"
        if account_id is not None and marked.get(int(account_id)):
            return "test account"
        return ""

    for row in accounts_rows:
        row["left_out"] = whose(row["id"], row["email"])
    for row in fight_rows:
        row["left_out"] = whose(row["account_id"], row["email"])
    return {"accounts": accounts_rows, "fights": fight_rows}


def onboarding(jobs: list[tuple[str, dict]], days: int = 14, now: datetime | None = None) -> dict:
    """Each account made in the last `days`: the furthest step reached and where it stands now."""
    now = now or datetime.now(timezone.utc)
    since = _iso(now - timedelta(days=days))
    init_db()
    with connection() as con:
        rows = [dict(row) for row in con.execute(
            """SELECT a.id, a.email, a.created_at, a.email_verified_at, a.guardian_approval_status,
                      a.account_status, a.plan, a.plan_override, a.plan_override_until, a.email_bounce_kind,
                      (SELECT GROUP_CONCAT(provider) FROM oauth_identities o WHERE o.account_id = a.id) AS providers,
                      (SELECT COUNT(*) FROM fights f WHERE f.profile_id = a.profile_id) AS fights,
                      (SELECT MAX(created_at) FROM sessions s WHERE s.account_id = a.id) AS last_sign_in
               FROM accounts a WHERE a.created_at >= ? ORDER BY a.created_at DESC""", (since,))]
        # Accounts the owner marked as their own tests (latest mark wins), and
        # the administrators themselves: left out of the numbers.
        marked = _test_marks(con)
        events: dict[int, list[dict]] = {}
        signed_in: dict[int, str] = {}
        confirm_events: dict[int, list[dict]] = {}
        if rows:
            marks = ",".join("?" * len(rows))
            for row in con.execute(
                    f"""SELECT account_id, event_type, occurred_at, metadata_json FROM security_events
                        WHERE account_id IN ({marks}) AND event_type LIKE 'journey_%' ORDER BY occurred_at""",
                    tuple(r["id"] for r in rows)):
                try:
                    metadata = json.loads(row["metadata_json"] or "{}")
                except ValueError:
                    metadata = {}
                events.setdefault(int(row["account_id"]), []).append(
                    {"type": row["event_type"], "at": row["occurred_at"], "meta": metadata})
            # Last seen from sign-ins too: a session row is deleted at sign-out,
            # so sessions alone showed "never" for people who had signed out.
            for row in con.execute(
                    f"""SELECT account_id, MAX(occurred_at) AS at FROM security_events
                        WHERE account_id IN ({marks})
                          AND event_type IN ('login_succeeded', 'social_login_succeeded', 'account_created')
                        GROUP BY account_id""", tuple(r["id"] for r in rows)):
                signed_in[int(row["account_id"])] = row["at"]
            for row in con.execute(
                    f"""SELECT account_id, event_type, occurred_at, metadata_json FROM security_events
                        WHERE account_id IN ({marks}) AND event_type IN ({",".join("?" * len(CONFIRM_EVENTS))})
                        ORDER BY occurred_at""", tuple(r["id"] for r in rows) + CONFIRM_EVENTS):
                try:
                    metadata = json.loads(row["metadata_json"] or "{}")
                except ValueError:
                    metadata = {}
                confirm_events.setdefault(int(row["account_id"]), []).append(
                    {"type": row["event_type"], "meta": metadata})
    held: dict[int, list[str]] = {}
    for _, job in jobs:
        owner = str(job.get("owner_key") or "")
        if owner.startswith("account:") and owner.split(":", 1)[1].isdigit():
            held.setdefault(int(owner.split(":", 1)[1]), []).append(str(job.get("status") or ""))

    from core.config import SETTINGS

    admins = {email.lower() for email in SETTINGS.admin_emails}
    people, excluded, reached_counts = [], [], {key: 0 for key, _ in JOURNEY_STEPS}
    for row in rows:
        if marked.get(int(row["id"])) or str(row["email"] or "").lower() in admins:
            excluded.append({"id": row["id"], "email": row["email"], "created_at": row["created_at"],
                             "admin": str(row["email"] or "").lower() in admins})
            continue
        reached = {"signed_up"}
        account_events = events.get(int(row["id"]), [])
        for event in account_events:
            step = event["type"].removeprefix("journey_")
            if step in _STEP_INDEX:
                reached.add(step)
        statuses = held.get(int(row["id"]), [])
        for status in statuses:
            if status in _JOB_STEP:
                reached.add(_JOB_STEP[status])
        if row["fights"]:
            reached.add("finished")
        furthest = max(reached, key=lambda key: _STEP_INDEX[key])
        # Reaching a step means every step before it was passed too.
        for key, _ in JOURNEY_STEPS[:_STEP_INDEX[furthest] + 1]:
            reached_counts[key] += 1
        refusals = [e for e in account_events if e["type"].endswith("_refused") or e["type"] == "journey_analysis_failed"]
        last_problem = refusals[-1] if refusals else None
        current = next((_JOB_NOW[s] for s in ("running", "queued", "interrupted", "selecting", "uploading", "error")
                        if s in statuses), "")
        blocked = ""
        if row["guardian_approval_status"] == "pending_guardian":
            blocked = "waiting for a parent or guardian to approve"
        elif row["account_status"] != "active":
            blocked = f"account {row['account_status']}"
        seen = [value for value in (row["last_sign_in"], signed_in.get(int(row["id"])),
                                    account_events[-1]["at"] if account_events else None) if value]
        people.append({
            "id": row["id"], "email": row["email"], "created_at": row["created_at"],
            "email_confirmed": bool(row["email_verified_at"]),
            "furthest": dict(JOURNEY_STEPS)[furthest], "furthest_key": furthest,
            "next_step": (dict(JOURNEY_STEPS)[JOURNEY_STEPS[_STEP_INDEX[furthest] + 1][0]]
                          if _STEP_INDEX[furthest] + 1 < len(JOURNEY_STEPS) else ""),
            "now": current, "blocked": blocked, "fights": row["fights"],
            "problem": ({"type": last_problem["type"].removeprefix("journey_").replace("_", " "),
                         "reason": str(last_problem["meta"].get("reason") or f"HTTP {last_problem['meta'].get('status')}"),
                         "at": last_problem["at"]} if last_problem else None),
            "refusals": len(refusals),
            "before_tracking": str(row["created_at"] or "") < JOURNEY_TRACKING_SINCE and not account_events,
            "last_seen": max(seen) if seen else None,
            "plan": _plan_now(row, now),
            "given_until": (row["plan_override_until"] or "") if _plan_now(row, now) != (row["plan"] or "free") else "",
            "unconfirmed_why": (None if row["email_verified_at"] else
                                why_unconfirmed(row, confirm_events.get(int(row["id"]), []))),
        })
    total = len(people)
    funnel = [{"key": key, "label": label, "count": reached_counts[key],
               "share": round(reached_counts[key] / total * 100) if total else 0} for key, label in JOURNEY_STEPS]
    reasons: dict[str, int] = {}
    for item in people:
        if item["unconfirmed_why"]:
            reasons[item["unconfirmed_why"]["key"]] = reasons.get(item["unconfirmed_why"]["key"], 0) + 1
    unconfirmed = [{"key": key, "label": UNCONFIRMED_LABELS[key], "count": count}
                   for key, count in sorted(reasons.items(), key=lambda pair: -pair[1])]
    return {"days": days, "total": total, "funnel": funnel, "people": people, "excluded": excluded,
            "unconfirmed": unconfirmed,
            "tracking_since": JOURNEY_TRACKING_SINCE, "upload_steps_since": UPLOAD_STEPS_SINCE}
