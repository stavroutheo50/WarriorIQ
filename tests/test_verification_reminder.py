"""One reminder to confirm the email address (2026-11-29)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import app.main as web
from core import db

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)


def _account(hours_ago, verified=False):
    account = db.create_account(f"vr-{uuid.uuid4().hex[:10]}@example.test", "x")
    with db.connection() as con:
        con.execute("UPDATE accounts SET created_at=?, email_verified_at=? WHERE id=?",
                    ((NOW - timedelta(hours=hours_ago)).isoformat(), NOW.isoformat() if verified else None,
                     account["id"]))
    return db.get_account(int(account["id"]))


import pytest


@pytest.fixture
def verification(request):
    before = web.SETTINGS.require_email_verification
    object.__setattr__(web.SETTINGS, "require_email_verification", request.param)
    yield
    object.__setattr__(web.SETTINGS, "require_email_verification", before)


@pytest.mark.parametrize("verification", [True], indirect=True)
def test_unconfirmed_accounts_a_day_in_get_one_reminder_with_a_fresh_link(monkeypatch, verification):
    due, fresh, old, confirmed = _account(30), _account(5), _account(100), _account(30, verified=True)
    sent = []
    monkeypatch.setattr(web, "send_transactional_email",
                        lambda to, subject, body: sent.append((to, subject, body)) or True)
    web._send_verification_reminders(NOW)
    web._send_verification_reminders(NOW + timedelta(hours=1))
    to = [item[0] for item in sent]
    assert to.count(due["email"]) == 1
    for other in (fresh, old, confirmed):
        assert other["email"] not in to
    subject, body = next((s, b) for t, s, b in sent if t == due["email"])
    assert subject.endswith("is your WarriorIQ code - one step left") and subject[:6].isdigit()
    assert subject[:6] in body and "/verify-email/" in body


@pytest.mark.parametrize("verification", [False], indirect=True)
def test_nothing_when_verification_is_not_required(verification):
    _account(30)
    assert web._send_verification_reminders(NOW) == 0


@pytest.mark.parametrize("verification", [True], indirect=True)
def test_the_reminder_asks_for_a_first_fight_only_when_there_is_none(monkeypatch, verification):
    """Owner's funnel, 2026-12-05: unconfirmed accounts that never uploaded got no first-video email."""
    no_fight, with_fight = _account(30), _account(30)
    db.save_fight(f"vr{uuid.uuid4().hex[:8]}", int(with_fight["profile_id"]), "f.mp4", "", "", "sparring", "K1",
                  "A", {})
    sent = {}
    monkeypatch.setattr(web, "send_transactional_email",
                        lambda to, subject, body: sent.__setitem__(to, body) or True)
    web._send_verification_reminders(NOW)
    assert "Analyse your first fight:" in sent[no_fight["email"]] and "/analyze" in sent[no_fight["email"]]
    assert "Analyse your first fight" not in sent[with_fight["email"]]
    for body in sent.values():
        assert body.rstrip().endswith("If you did not create this account, ignore this message.")
