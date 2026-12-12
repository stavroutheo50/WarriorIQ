"""The weekly progress email (2026-11-26; per-signup timing 2026-12-12)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import app.main as web
from app import weekly_email
from browser_client import BrowserClient
from core import db
from core.auth import issue_session

MONDAY = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)


def _fight(job, created, fault=True):
    improvements = [{"title": "Work on: Guard", "detail": "Hands low.", "metric": "guard_index",
                     "evidence_times": [10.0]}] if fault else []
    drills = [{"name": "Fighter A · Guard-return audit", "prescription": "4 x 90 sec", "metric": "guard_index"}] if fault else []
    return {"job_id": job, "created_at": created, "fighter": "A",
            "report": {"coaching": {"A": {"improvements": improvements, "drills": drills}}}}


def test_each_persons_week_runs_from_their_own_signup():
    signed_up = "2026-11-23T09:00:00+00:00"
    assert weekly_email.cycle(signed_up, datetime(2026, 11, 30, 8, 59, tzinfo=timezone.utc)) == 0
    assert weekly_email.cycle(signed_up, MONDAY) == 1
    assert weekly_email.cycle(signed_up, datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc)) == 2
    assert weekly_email.cycle("", MONDAY) == 0 and weekly_email.cycle(None, MONDAY) == 0
    assert weekly_email.recent("2026-11-25T09:00:00+00:00", MONDAY)
    assert not weekly_email.recent("2026-11-24T08:00:00+00:00", MONDAY)
    assert not weekly_email.recent(None, MONDAY)


def test_the_body_is_the_persons_own_week_and_nothing_else():
    records = [_fight("2", "2026-11-28T10:00:00+00:00"), _fight("1", "2026-11-10T10:00:00+00:00")]
    sessions = [{"verdict": "counted", "created_at": "2026-11-27T10:00:00+00:00"},
                {"verdict": "rejected", "created_at": "2026-11-27T11:00:00+00:00"},
                {"verdict": "counted", "created_at": "2026-11-01T10:00:00+00:00"}]
    subject, body = weekly_email.build(records, sessions, MONDAY, "https://warrioriq.eu")
    assert subject == "Your week on WarriorIQ"
    assert "1 fight analysed, 1 training session counted." in body
    assert "This week's drill: Guard-return audit" in body and "1. Set up:" in body
    assert "Guard: flagged in 2 of your last 2 fights, still showing in your latest." in body
    assert "https://warrioriq.eu/settings/privacy#weeklyEmail" in body
    for promotion in ("€", "plan", "upgrade", "offer"):
        assert promotion not in body.lower().replace("four-week plan", "")


def test_nothing_to_say_without_a_fight():
    assert weekly_email.build([], [], MONDAY, "https://warrioriq.eu") is None


def test_quiet_week_still_has_the_drill():
    _subject, body = weekly_email.build([_fight("1", "2026-11-01T10:00:00+00:00")], [], MONDAY, "https://x")
    assert "No fights or training sessions this week." in body and "Guard-return audit" in body


def test_settings_switch_and_the_sender_respects_it(monkeypatch):
    account = db.create_account(f"week-{uuid.uuid4().hex[:10]}@example.test", "x")
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(account["id"]))
    assert "Send me my week once a week" in client.get("/settings/privacy").text  # under "Training emails"
    assert int(account["id"]) in db.weekly_email_account_ids()             # on by default
    client.post("/settings/weekly-email", data={}, follow_redirects=False)
    assert int(account["id"]) not in db.weekly_email_account_ids()
    client.post("/settings/weekly-email", data={"enabled": "true"}, follow_redirects=False)
    assert int(account["id"]) in db.weekly_email_account_ids()


def _weekly_account(monkeypatch, signed_up):
    account = db.create_account(f"week-{uuid.uuid4().hex[:10]}@example.test", "x")
    with db.connection() as con:
        con.execute("UPDATE accounts SET email_verified_at=?, created_at=? WHERE id=?",
                    ("2026-11-01T00:00:00+00:00", signed_up, account["id"]))
    monkeypatch.setattr(web, "weekly_email_account_ids", lambda: [int(account["id"])])
    monkeypatch.setattr(web, "_reports_for_profile", lambda profile_id: [
        {"job_id": "j1", "created_at": "2026-11-28T10:00:00+00:00", "report": _fight("j1", "")["report"]}])
    sent = []
    monkeypatch.setattr(web, "send_transactional_email", lambda to, subject, body, **kw: sent.append(to) or True)
    return account, sent


def test_the_sender_sends_once_a_week_from_signup(monkeypatch):
    account, sent = _weekly_account(monkeypatch, "2026-11-24T15:30:00+00:00")   # a Tuesday afternoon
    monkeypatch.setattr(web, "last_security_event_at", lambda account_id, events: None)
    assert web._send_weekly_emails(MONDAY) == 0                                # not a week yet
    tuesday = datetime(2026, 12, 1, 15, 30, tzinfo=timezone.utc)
    assert web._send_weekly_emails(tuesday) == 1
    assert web._send_weekly_emails(tuesday) == 0                               # already sent this week
    assert web._send_weekly_emails(datetime(2026, 12, 8, 15, 29, tzinfo=timezone.utc)) == 0
    assert sent == [account["email"]]


def test_a_week_with_a_recent_monday_email_is_skipped_not_shifted(monkeypatch):
    account, sent = _weekly_account(monkeypatch, "2026-11-24T15:30:00+00:00")
    tuesday = datetime(2026, 12, 1, 15, 30, tzinfo=timezone.utc)
    monkeypatch.setattr(web, "last_security_event_at", lambda account_id, events: "2026-11-30T07:00:00+00:00")
    assert web._send_weekly_emails(tuesday) == 0
    assert web._send_weekly_emails(tuesday) == 0                               # recorded, not retried hourly
    monkeypatch.setattr(web, "last_security_event_at", lambda account_id, events: "2026-12-01T15:30:00+00:00")
    assert web._send_weekly_emails(datetime(2026, 12, 8, 15, 30, tzinfo=timezone.utc)) == 1
    assert sent == [account["email"]]


def test_one_sweep_sends_at_most_a_handful(monkeypatch):
    ids = [int(db.create_account(f"week-{uuid.uuid4().hex[:10]}@example.test", "x")["id"])
           for _ in range(weekly_email.PER_SWEEP + 3)]
    with db.connection() as con:
        for account_id in ids:
            con.execute("UPDATE accounts SET email_verified_at=?, created_at=? WHERE id=?",
                        ("2026-11-01T00:00:00+00:00", "2026-11-20T10:00:00+00:00", account_id))
    monkeypatch.setattr(web, "weekly_email_account_ids", lambda: ids)
    monkeypatch.setattr(web, "last_security_event_at", lambda account_id, events: None)
    monkeypatch.setattr(web, "_reports_for_profile", lambda profile_id: [
        {"job_id": "j1", "created_at": "2026-11-28T10:00:00+00:00", "report": _fight("j1", "")["report"]}])
    monkeypatch.setattr(web, "send_transactional_email", lambda to, subject, body, **kw: True)
    assert web._send_weekly_emails(MONDAY) == weekly_email.PER_SWEEP
    assert web._send_weekly_emails(MONDAY) == 3                                # the rest, next hour
