"""The 6-digit email code after sign-up (owner, 2026-11-29)."""

from __future__ import annotations

import re
import uuid
from unittest.mock import patch

import pytest

import app.main as web
from browser_client import BrowserClient
from core.config import SETTINGS

SIGNUP = {"password": "Correct-Horse-Battery-9", "accept_terms": "true", "age_group": "adult"}


@pytest.fixture
def verification_on():
    previous = SETTINGS.require_email_verification
    object.__setattr__(SETTINGS, "require_email_verification", True)
    web._rate_windows.clear()
    yield
    object.__setattr__(SETTINGS, "require_email_verification", previous)


def _sign_up(client, next_path="/analyze"):
    sent = []
    with patch.object(web, "send_transactional_email", lambda to, subject, body: sent.append((subject, body)) or True):
        response = client.post("/signup", data={"email": f"code-{uuid.uuid4().hex[:8]}@example.com",
                                                "next_path": next_path, **SIGNUP}, follow_redirects=False)
    assert response.headers["location"].startswith("/verify-email/code?next=")
    subject, body = sent[0]
    code = re.match(r"(\d{6}) is your WarriorIQ code", subject).group(1)
    assert code in body and "/verify-email/" in body              # the link is still there
    return code


def _csrf(client, path):
    return re.search(r'name="csrf_token" value="([^"]+)"', client.get(path).text).group(1)


def test_the_right_code_confirms_and_starts_the_first_analysis_tour(verification_on):
    client = BrowserClient(web.app)
    code = _sign_up(client)
    page = client.get("/verify-email/code?next=%2Fanalyze").text
    assert "We just sent a 6-digit code to" in page and 'autocomplete="one-time-code"' in page and "Skip for now" in page
    token = _csrf(client, "/verify-email/code")
    done = client.post("/verify-email/code", data={"code": code, "next": "/analyze", "csrf_token": token},
                       follow_redirects=False)
    assert done.status_code == 303 and done.headers["location"] == "/analyze?welcome=1"
    tour = client.get("/analyze?welcome=1").text
    assert "Your first analysis, in three steps" in tour
    assert "confirm-email-banner" not in client.get("/history").text


def test_wrong_codes_count_down_and_lock(verification_on):
    client = BrowserClient(web.app)
    code = _sign_up(client)
    wrong = "000000" if code != "000000" else "111111"
    token = _csrf(client, "/verify-email/code")
    first = client.post("/verify-email/code", data={"code": wrong, "next": "/analyze", "csrf_token": token})
    assert first.status_code == 400 and "4 tries left" in first.text
    for _ in range(4):
        last = client.post("/verify-email/code", data={"code": wrong, "next": "/analyze", "csrf_token": token})
    assert "Too many wrong tries" in last.text
    # Even the right code no longer works: a new one has to be sent.
    locked = client.post("/verify-email/code", data={"code": code, "next": "/analyze", "csrf_token": token})
    assert locked.status_code == 400 and "confirm-email-banner" in client.get("/history").text


def test_signed_out_people_are_sent_to_sign_in():
    response = BrowserClient(web.app).get("/verify-email/code", follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"].startswith("/login")


def _signed_up(client):
    """A new account whose code email was sent; its address."""
    address = f"fix-{uuid.uuid4().hex[:8]}@example.com"
    with patch.object(web, "send_transactional_email", lambda to, subject, body: True):
        client.post("/signup", data={"email": address, "next_path": "/analyze", **SIGNUP}, follow_redirects=False)
    return address


def test_the_code_page_shows_the_whole_address_and_a_way_to_fix_it(verification_on):
    client = BrowserClient(web.app)
    address = _signed_up(client)
    page = client.get("/verify-email/code").text
    assert f"<strong>{address}</strong>" in page and 'action="/verify-email/code/email"' in page


def test_a_code_that_cannot_be_sent_says_the_address_is_probably_wrong(verification_on):
    client = BrowserClient(web.app)
    _signed_up(client)
    token = _csrf(client, "/verify-email/code")
    with patch.object(web, "send_transactional_email", lambda to, subject, body: False):
        page = client.post("/verify-email/code/resend", data={"next": "/analyze", "csrf_token": token})
    assert page.status_code == 502
    assert "You have probably entered the wrong email address" in page.text
    assert "<details class=\"code-fix-email\" open>" in page.text


def test_a_bounced_address_is_flagged_on_the_code_page(verification_on):
    client = BrowserClient(web.app)
    address = _signed_up(client)
    web.record_email_bounce(address, "invalid", "550 5.1.1 user unknown")
    page = client.get("/verify-email/code").text
    assert "Our email to this address did not arrive" in page and "probably entered the wrong email" in page


def test_a_mistyped_address_is_fixed_and_the_new_code_goes_there(verification_on):
    client = BrowserClient(web.app)
    old = _signed_up(client)
    new = f"right-{uuid.uuid4().hex[:8]}@example.com"
    token = _csrf(client, "/verify-email/code")
    refused = client.post("/verify-email/code/email", data={"new_email": new, "reauth_password": "wrong-password",
                                                           "next": "/analyze", "csrf_token": token})
    assert refused.status_code == 400 and "password was not right" in refused.text
    assert web.get_account_by_email(old) and not web.get_account_by_email(new)
    sent = []
    with patch.object(web, "send_transactional_email",
                      lambda to, subject, body: sent.append((to, subject)) or True):
        done = client.post("/verify-email/code/email", data={"new_email": new.upper(), "next": "/analyze",
                                                            "reauth_password": SIGNUP["password"], "csrf_token": token})
    assert done.status_code == 200 and f"Your address is now {new}" in done.text
    assert sent and sent[0][0] == new
    assert web.get_account_by_email(new) and not web.get_account_by_email(old)
    code = re.match(r"(\d{6})", sent[0][1]).group(1)
    confirmed = client.post("/verify-email/code", data={"code": code, "next": "/analyze", "csrf_token": token},
                            follow_redirects=False)
    assert confirmed.status_code == 303 and web.get_account_by_email(new)["email_verified_at"]


def test_an_address_in_use_or_a_confirmed_account_cannot_be_moved(verification_on):
    other = BrowserClient(web.app)
    taken = _signed_up(other)
    client = BrowserClient(web.app)
    mine = _signed_up(client)
    token = _csrf(client, "/verify-email/code")
    page = client.post("/verify-email/code/email", data={"new_email": taken, "reauth_password": SIGNUP["password"],
                                                        "next": "/analyze", "csrf_token": token})
    assert page.status_code == 400 and "cannot be used" in page.text
    assert web.get_account_by_email(mine) and web.get_account_by_email(taken)
    confirmed = web.get_account_by_email(mine)
    web.mark_email_verified(int(confirmed["id"]))
    assert not web.correct_unverified_email(int(confirmed["id"]), f"x-{uuid.uuid4().hex[:6]}@example.com")
