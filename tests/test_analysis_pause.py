"""The owner's "analysis paused" notice (owner, 2026-12-11)."""

import uuid
from datetime import date
from unittest.mock import patch

import pytest

import app.main as web
from app import analysis_pause
from browser_client import BrowserClient
from core import db
from core.auth import issue_session


def test_the_notice_shows_only_while_paused_and_the_pc_is_offline(tmp_path):
    assert analysis_pause.notice(None, False) is None
    data = analysis_pause.set_paused(tmp_path, "2026-12-14", 1)
    assert analysis_pause.get(tmp_path) == data
    text = analysis_pause.notice(data, False, today=date(2026, 12, 11))
    assert "paused until Monday 14 December" in text and "email you" in text
    assert analysis_pause.notice(data, True, today=date(2026, 12, 11)) is None
    # A day already past is not promised.
    assert "until" not in analysis_pause.notice(data, False, today=date(2026, 12, 20))
    with pytest.raises(ValueError):
        analysis_pause.set_paused(tmp_path, "next week", 1)
    analysis_pause.clear(tmp_path)
    assert analysis_pause.get(tmp_path) is None


def test_the_admin_switches_it_and_people_are_told_before_and_after_start(tmp_path):
    account = db.create_account(f"pause-admin-{uuid.uuid4().hex[:8]}@example.test", "x")
    previous = web.SETTINGS.admin_emails
    object.__setattr__(web.SETTINGS, "admin_emails", (account["email"].lower(),))
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(account["id"]))
    try:
        with patch.object(web, "OUTPUTS", tmp_path), \
                patch.object(web, "worker_status", return_value={"available": False, "reason": "worker_heartbeat_missing", "heartbeat_age_seconds": None, "mode": "external", "current_job_id": None, "missing_dependencies": []}):
            saved = client.post("/admin/analysis-pause", data={"action": "pause", "back_on": "2099-01-05"},
                                follow_redirects=False)
            assert saved.status_code == 303 and "tool=paused" in saved.headers["location"]
            assert analysis_pause.get(tmp_path)["back_on"] == "2099-01-05"
            assert "Fight analysis is paused until" in client.get("/admin").text
            assert "Fight analysis is paused" in web._deferred_analysis_message()
            assert "Fight analysis is paused" in client.get("/analyze/kickboxing").text
            bad = client.post("/admin/analysis-pause", data={"action": "pause", "back_on": "soon"},
                              follow_redirects=False)
            assert "pause_invalid" in bad.headers["location"]
            client.post("/admin/analysis-pause", data={"action": "resume"}, follow_redirects=False)
            assert analysis_pause.get(tmp_path) is None
            assert "Fight analysis is paused" not in client.get("/analyze/kickboxing").text
            assert "being woken now" in web._deferred_analysis_message()
        stranger = BrowserClient(web.app)
        assert stranger.post("/admin/analysis-pause", data={"action": "pause"}).status_code in {403, 404}
        stranger.close()
    finally:
        object.__setattr__(web.SETTINGS, "admin_emails", previous)
        client.close()
