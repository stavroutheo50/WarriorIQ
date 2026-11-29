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
