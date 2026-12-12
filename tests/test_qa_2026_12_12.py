"""Fixes from the QA and security pass of 2026-12-12."""

from __future__ import annotations

from browser_client import BrowserClient

import app.main as web
from app.state import get_job, plausible_job_id


def test_a_very_long_fight_id_is_not_found_not_a_server_error():
    """S1: a 300-character id made the folder check fail with "file name too long"."""
    client = BrowserClient(web.app)
    client.get("/")
    long_id = "a" * 300
    for path in ("/result/", "/replay/", "/progress/", "/media/"):
        assert client.get(path + long_id, follow_redirects=False).status_code < 500, path
    assert get_job(long_id) is None
    assert not plausible_job_id("..") and not plausible_job_id("a/b") and not plausible_job_id("")
    assert plausible_job_id("2ec6d55ac83f")


def test_withdrawing_analytics_consent_removes_the_google_analytics_cookies():
    """S2: _ga and _ga_<id> stayed in the browser after "off" was saved."""
    client = BrowserClient(web.app)
    client.get("/")
    client.cookies.set("_ga", "GA1.1.1.1")
    client.cookies.set("_ga_5V5Q4H30LD", "GS1.1.1")
    client.cookies.set("unrelated", "kept")
    token = client.cookies.get("warrioriq_csrf")
    response = client.post("/cookie-preferences", data={"choice": "essential", "csrf_token": token},
                           follow_redirects=False)
    cleared = {line.split("=", 1)[0]: line for line in response.headers.get_list("set-cookie")}
    assert "Max-Age=0" in cleared["_ga"] and "Max-Age=0" in cleared["_ga_5V5Q4H30LD"]
    assert "unrelated" not in cleared
    kept = client.post("/cookie-preferences", data={"choice": "all", "csrf_token": token}, follow_redirects=False)
    assert "_ga=" not in " ".join(kept.headers.get_list("set-cookie"))


def test_an_invalid_invite_link_says_so():
    """F3: it sent the visitor to the home page without a word."""
    page = BrowserClient(web.app).get("/invite/not-a-real-code", follow_redirects=False)
    assert page.status_code == 404 and "This invite link is not valid any more." in page.text
    assert "/signup" in page.text
