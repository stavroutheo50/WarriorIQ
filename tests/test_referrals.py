"""Invite a training partner (owner, 2026-12-01; core/referrals.py)."""

from __future__ import annotations

import dataclasses
import uuid
from datetime import datetime, timezone

import app.main as web
from browser_client import BrowserClient
from core import db, referrals
from core.auth import issue_session

SIGNUP = {"password": "Strong-Local-Password", "accept_terms": "true", "age_group": "adult"}


def _member():
    account = db.create_account(f"inviter-{uuid.uuid4().hex[:8]}@example.test", "x")
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(account["id"]))
    return account, client


def _code(account):
    return referrals.make_code(int(account["id"]), web._session_secret())


def _join(code):
    """A new visitor opens the invite link, then signs up."""
    client = BrowserClient(web.app)
    page = client.get(f"/invite/{code}", follow_redirects=False)
    email = f"invited-{uuid.uuid4().hex[:8]}@example.test"
    client.post("/signup", data={"email": email, **SIGNUP}, follow_redirects=False)
    return page, db.get_account_by_email(email)


def _analysed(account):
    db.save_fight(f"rf{uuid.uuid4().hex[:8]}", int(account["profile_id"]), "f.mp4", "", "", "sparring", "K1", "A", {})


def test_codes_are_signed():
    code = referrals.make_code(1234, "s")
    assert referrals.read_code(code, "s") == 1234
    assert referrals.read_code(code, "other secret") is None
    assert referrals.read_code("ya-0000000000", "s") is None
    assert referrals.read_code("", "s") is None and referrals.read_code("not a code", "s") is None


def test_an_invite_link_lands_on_its_page_and_remembers_who_invited():
    inviter, _ = _member()
    page, joined = _join(_code(inviter))
    assert page.status_code == 200 and "invited you to WarriorIQ" in page.text
    assert referrals.COOKIE in page.headers.get("set-cookie", "")
    assert db.get_account(joined["id"])["referred_by"] == inviter["id"]
    assert [row["id"] for row in db.referred_accounts(inviter["id"])] == [joined["id"]]


def test_a_forged_link_or_a_signed_in_visitor_changes_nothing():
    inviter, client = _member()
    assert client.get(f"/invite/{_code(inviter)}", follow_redirects=False).headers["location"] == "/camp"
    page, joined = _join(f"{inviter['id']}-0000000000")
    assert page.status_code == 404 and db.get_account(joined["id"])["referred_by"] is None   # says so (QA, 2026-12-12)
    # An account cannot be credited to itself, nor credited twice.
    assert db.set_referred_by(inviter["id"], inviter["id"]) is False
    other, _ = _member()
    _, joined = _join(_code(inviter))
    assert db.set_referred_by(joined["id"], other["id"]) is False


def test_points_come_only_after_a_confirmed_email_and_a_fight(monkeypatch):
    monkeypatch.setattr(web, "SETTINGS", dataclasses.replace(web.SETTINGS, require_email_verification=True))
    inviter, _ = _member()
    _, joined = _join(_code(inviter))
    now = datetime.now(timezone.utc)
    web._reward_referrals(now)
    assert db.points_since(inviter["profile_id"], referrals.REWARD_REASON, "2000-01-01") == 0
    _analysed(joined)
    web._reward_referrals(now)
    assert db.points_since(inviter["profile_id"], referrals.REWARD_REASON, "2000-01-01") == 0
    db.mark_email_verified(joined["id"])
    web._reward_referrals(now)
    web._reward_referrals(now)                       # once per partner, however often the sweep runs
    assert db.points_since(inviter["profile_id"], referrals.REWARD_REASON, "2000-01-01") == 1
    assert sum(row["points"] for row in db.list_points(inviter["profile_id"])) == referrals.INVITE_POINTS


def test_rewards_stop_at_four_in_thirty_days():
    inviter, client = _member()
    for _ in range(referrals.MAX_REWARDS_PER_30_DAYS + 2):
        _, joined = _join(_code(inviter))
        _analysed(joined)
    web._reward_referrals(datetime.now(timezone.utc))
    earned = db.points_since(inviter["profile_id"], referrals.REWARD_REASON, "2000-01-01")
    assert earned == referrals.MAX_REWARDS_PER_30_DAYS
    camp = client.get("/camp?full=1").text
    assert 'id="invite"' in camp and "6 joined with your link, 6 analysed a fight" in camp
    assert f"/invite/{_code(inviter)}" in camp


def test_the_training_emails_carry_the_invite_link():
    from app import comeback_email, weekly_email

    link = "https://warrioriq.eu/invite/ya-0123456789"
    _, body = comeback_email.build([], "7", "https://warrioriq.eu", invite_link=link)
    assert link in body and "four invites buy an extra analysis" in body
    # The opt-out line stays last.
    assert body.rstrip().splitlines()[-1].startswith("You get training emails")
    assert link not in comeback_email.build([], "7", "https://warrioriq.eu")[1]
    assert weekly_email.build([], [], datetime.now(timezone.utc), "https://warrioriq.eu", invite_link=link) is None
    # In the HTML the address is a plain link under the sentence, not a second button.
    from core.email_html import render_email_html
    page = render_email_html("Your training plan is waiting", body, "https://warrioriq.eu")
    assert f'href="{link}"' in page and page.count("Open your training plan") == 1


def test_the_admin_page_counts_invites():
    from app import admin_overview

    inviter, client = _member()
    _, joined = _join(_code(inviter))
    _analysed(joined)
    web._reward_referrals(datetime.now(timezone.utc))
    numbers = admin_overview.invites()
    assert numbers["joined"] >= 1 and numbers["analysed"] >= 1 and numbers["rewards"] >= 1
    assert any(row["id"] == inviter["id"] and row["joined"] == 1 for row in numbers["top"])
    previous = web.SETTINGS.admin_emails
    object.__setattr__(web.SETTINGS, "admin_emails", (inviter["email"].lower(),))
    try:
        page = client.get("/admin").text
    finally:
        object.__setattr__(web.SETTINGS, "admin_emails", previous)
    assert 'id="adminInvites"' in page and "Are invites bringing people in?" in page
