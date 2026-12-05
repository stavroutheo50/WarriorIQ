"""Promote a new account and see why its email is unconfirmed (owner, 2026-12-03).

"Add options in 'Where new accounts stop' under each account so I can give
them a better subscription. Six of our last 10 accounts have not confirmed
their email - check why."
"""

from __future__ import annotations

import dataclasses
import uuid

import pytest

import app.main as web
from app import admin_overview
from browser_client import BrowserClient
from core import db
from core.auth import hash_password, issue_session
from core.config import SETTINGS

SIGNUP = {"password": "Strong-Local-Password", "accept_terms": "true", "age_group": "adult"}


def _client(account_id=None):
    client = BrowserClient(web.app)
    if account_id is not None:
        client.cookies.set(web.SESSION_COOKIE, issue_session(account_id))
    web._rate_windows.clear()
    return client


@pytest.fixture
def admin():
    email = f"newacc-admin-{uuid.uuid4().hex[:8]}@example.test"
    account = db.create_account(email, hash_password("Strong-Local-Password"))
    previous = SETTINGS.admin_emails
    object.__setattr__(SETTINGS, "admin_emails", (email.lower(),))
    try:
        yield _client(account["id"])
    finally:
        object.__setattr__(SETTINGS, "admin_emails", previous)


def _row(account_id):
    return next(p for p in admin_overview.onboarding([])["people"] if p["id"] == account_id)


def test_each_reason_for_an_unconfirmed_email():
    def why(account=None, *events):
        return admin_overview.why_unconfirmed(account or {}, [{"type": t, "meta": m} for t, m in events])["key"]

    sent, failed = {"email_delivery": "sent"}, {"email_delivery": "unavailable"}
    assert why(None, ("email_verification_requested", sent)) == "not_opened"
    assert why(None, ("email_verification_requested", failed)) == "not_sent"
    assert why(None, ("email_verification_requested", failed), ("email_verification_reminder_sent", sent)) == "not_opened"
    assert why(None, ("email_verification_requested", sent), ("email_code_skipped", {})) == "skipped"
    assert why(None, ("email_verification_requested", sent), ("email_code_skipped", {}),
               ("email_code_problem", {"outcome": "wrong"})) == "code_trouble"
    assert why({"email_bounce_kind": "invalid"}, ("email_verification_requested", sent)) == "wrong_address"
    assert why({"email_bounce_kind": "blocked"}) == "blocked"
    assert why() == "unknown"


def test_skipping_the_code_is_recorded_and_shown(admin, monkeypatch):
    monkeypatch.setattr(web, "SETTINGS", dataclasses.replace(web.SETTINGS, require_email_verification=True))
    monkeypatch.setattr(web, "send_transactional_email", lambda *a, **k: True)
    client = _client()
    email = f"skipper-{uuid.uuid4().hex[:8]}@example.test"
    page = client.post("/signup", data={"email": email, **SIGNUP})
    assert "/verify-email/code/skip?next=" in page.text
    client.post("/verify-email/code", data={"code": "000000"})   # a wrong code
    skipped = client.get("/verify-email/code/skip?next=/analyze", follow_redirects=False)
    assert skipped.status_code == 303 and skipped.headers["location"] == "/analyze"
    account = db.get_account_by_email(email)
    why = _row(account["id"])["unconfirmed_why"]
    assert why["key"] == "code_trouble" and "skipped the code page" in why["facts"]
    summary = admin_overview.onboarding([])["unconfirmed"]
    assert any(item["key"] == "code_trouble" and item["count"] >= 1 for item in summary)
    page = admin.get("/admin").text
    assert "Why emails are not confirmed" in page and "Tried the code, it did not work" in page
    # A confirmed account has no reason.
    db.mark_email_verified(account["id"])
    assert _row(account["id"])["unconfirmed_why"] is None


def test_a_new_account_can_be_given_a_better_plan_from_its_row(admin, monkeypatch):
    email = f"promote-{uuid.uuid4().hex[:8]}@example.test"
    account = db.create_account(email, hash_password("Strong-Local-Password"))
    page = admin.get("/admin").text
    assert "Give a better plan" in page and f'id="ob{account["id"]}Plan"' in page
    assert _row(account["id"])["plan"] == "free"
    sent = []
    monkeypatch.setattr(web, "send_transactional_email", lambda to, subject, body: sent.append(body) or True)
    done = admin.post("/admin/plans/grant", data={"account_id": account["id"], "plan_key": "athlete_pro",
                                                  "days": "30", "back": "adminOnboarding"}, follow_redirects=False)
    assert done.headers["location"].endswith("#adminOnboarding")
    row = _row(account["id"])
    assert row["plan"] == "athlete_pro" and row["given_until"]
    # Nobody asked, so the email does not say a request was approved.
    assert "upgraded your account" in sent[0] and "request was approved" not in sent[0]
    assert "End the given plan" in admin.get("/admin").text
    ended = admin.post("/admin/plans/end", data={"account_id": account["id"], "back": "adminOnboarding"},
                       follow_redirects=False)
    assert ended.headers["location"].endswith("#adminOnboarding") and _row(account["id"])["plan"] == "free"
    # Anywhere else to go back to is refused.
    odd = admin.post("/admin/plans/grant", data={"account_id": account["id"], "plan_key": "athlete_pro",
                                                 "days": "30", "back": "//evil.example"}, follow_redirects=False)
    assert odd.headers["location"].endswith("#adminPlans")


def test_a_json_refusal_reaches_the_funnel_with_its_words(monkeypatch):
    """Owner, 2026-12-05: refusals answered as JSON showed only "HTTP 400" / "HTTP 429"."""
    from starlette.requests import Request as StarletteRequest

    request = StarletteRequest({"type": "http", "method": "POST", "path": "/", "headers": []})
    response = web._refusal(request, "Your analysis allowance is used for this period.", 429)
    assert response.status_code == 429 and request.state.journey_reason.startswith("Your analysis allowance")
    no_person = web._no_person_refusal(request, "No person was found inside the box.")
    assert no_person.status_code == 400 and b'"start_anyway":true' in no_person.body
    assert request.state.journey_reason == "No person was found inside the box."
    # A refusal built in a middleware is read from its body.
    assert web._json_detail(web.JSONResponse({"detail": "Too many uploads."}, status_code=429)) == "Too many uploads."
    assert web._json_detail(web.JSONResponse({"ok": True}, status_code=200)) == ""


def test_the_picker_says_at_once_when_a_box_is_too_small():
    """The same minimum as the server's _validated_fighter_box, said before Start."""
    page = (web.ROOT / "app" / "templates" / "select.html").read_text(encoding="utf-8") \
        if hasattr(web, "ROOT") else open("app/templates/select.html", encoding="utf-8").read()
    assert "Math.max(16,videoWidth*.025),Math.max(32,videoHeight*.1)" in page
    assert "if(tooSmall(box)){draw();sayTooSmall(true);return}" in page
    assert "too small in this picture to analyse" in page
