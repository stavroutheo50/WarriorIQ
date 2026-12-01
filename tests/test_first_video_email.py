"""The first-video email for new accounts with no video yet (2026-11-29)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import app.main as web
from app import first_video_email
from core import db

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)


def _account(hours_ago, consent=True, verified=True, guardian="not_applicable"):
    account = db.create_account(f"fv-{uuid.uuid4().hex[:10]}@example.test", "x")
    with db.connection() as con:
        con.execute("UPDATE accounts SET created_at=?, marketing_consent=?, email_verified_at=?, "
                    "guardian_approval_status=? WHERE id=?",
                    ((NOW - timedelta(hours=hours_ago)).isoformat(), int(consent),
                     NOW.isoformat() if verified else None, guardian, account["id"]))
    return db.get_account(int(account["id"]))


def test_only_consenting_adults_one_to_three_days_in_without_a_video_once(monkeypatch):
    due = _account(30)
    too_new, too_old = _account(10), _account(80)
    no_consent, minor = _account(30, consent=False), _account(30, guardian="approved")
    has_fight = _account(30)
    monkeypatch.setattr(web, "list_fights", lambda profile_id: [{"job_id": "x"}]
                        if profile_id == has_fight["profile_id"] else [])
    monkeypatch.setattr(web, "list_jobs", lambda: [])
    sent = []
    monkeypatch.setattr(web, "send_transactional_email", lambda to, subject, body, **kw: sent.append(to) or True)
    web._send_first_video_emails(NOW)
    web._send_first_video_emails(NOW + timedelta(hours=1))                  # never twice
    assert due["email"] in sent and sent.count(due["email"]) == 1
    for other in (too_new, too_old, no_consent, minor, has_fight):
        assert other["email"] not in sent


def test_the_email_is_tips_and_the_way_in_with_no_prices():
    text = first_video_email.body("https://warrioriq.eu")
    assert "https://warrioriq.eu/analyze" in text and "Solo session" in text
    assert "https://warrioriq.eu/settings/privacy" in text
    assert "€" not in text and "plan" not in text.lower()
