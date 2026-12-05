"""A public sample report, and the coaches and gyms page (owner, 2026-12-05)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

import app.main as web
from browser_client import BrowserClient
from core import db
from core.auth import issue_session
from core.payments import offered_plans

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "report_sample.json"


@pytest.fixture
def admin(tmp_path, monkeypatch):
    account = db.create_account(f"sample-admin-{uuid.uuid4().hex[:8]}@example.test", "x")
    other = db.create_account(f"sample-other-{uuid.uuid4().hex[:8]}@example.test", "x")
    mine, theirs = f"sm{uuid.uuid4().hex[:8]}", f"so{uuid.uuid4().hex[:8]}"
    db.save_fight(mine, int(account["profile_id"]), "Real Name vs Other Name.mp4", "", "", "competition", "K1", "A", {})
    db.save_fight(theirs, int(other["profile_id"]), "theirs.mp4", "", "", "competition", "K1", "A", {})
    report = tmp_path / "report.json"
    report.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(web, "completed_artifact_directory", lambda job_id: tmp_path)
    monkeypatch.setattr(web, "_require_completed_artifact", lambda job_id, name: report)
    monkeypatch.setattr(web, "_sample_report_file", lambda: tmp_path / "sample_report.json")
    previous = web.SETTINGS.admin_emails
    object.__setattr__(web.SETTINGS, "admin_emails", (account["email"].lower(),))
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(account["id"]))
    try:
        yield client, mine, theirs
    finally:
        object.__setattr__(web.SETTINGS, "admin_emails", previous)
        client.close()


def _pick(client, job_id):
    return client.post("/admin/sample-report", data={"job_id": job_id}, follow_redirects=False)


def test_nothing_is_public_until_the_owner_picks_a_fight(admin):
    client, mine, _ = admin
    # With none picked the old address still leads home, as since 2026-11-02 - and not for good.
    nothing = BrowserClient(web.app).get("/sample-report", follow_redirects=False)
    assert nothing.status_code == 307 and nothing.headers["location"] == "/"
    page = client.get("/admin").text
    assert 'id="adminSample"' in page and "No sample is showing" in page and mine in page


def test_the_sample_is_readable_without_an_account_and_without_names(admin):
    client, mine, _ = admin
    assert "tool=sample_set" in _pick(client, mine).headers["location"]
    page = BrowserClient(web.app).get("/sample-report")
    assert page.status_code == 200
    assert "A real WarriorIQ fight report" in page.text and "Fighter A" in page.text
    assert "Real Name" not in page.text and "<video" not in page.text
    assert "Shared Fight Report" not in page.text and "Sample Fight Report" in page.text
    # The guides point to it while it is up.
    assert 'href="/sample-report"' in client.get("/how-to-analyse-a-fight-video").text
    assert "tool=sample_cleared" in _pick(client, "").headers["location"]
    assert BrowserClient(web.app).get("/sample-report", follow_redirects=False).status_code == 307
    assert 'href="/sample-report"' not in client.get("/how-to-analyse-a-fight-video").text


def test_only_the_admins_own_fights_and_only_admins(admin):
    client, mine, theirs = admin
    assert "tool=sample_invalid" in _pick(client, theirs).headers["location"]
    assert "tool=sample_invalid" in _pick(client, "no-such-fight").headers["location"]
    assert web.sample_report_job() is None
    outsider = db.create_account(f"sample-x-{uuid.uuid4().hex[:8]}@example.test", "x")
    stranger = BrowserClient(web.app)
    stranger.cookies.set(web.SESSION_COOKIE, issue_session(outsider["id"]))
    assert stranger.post("/admin/sample-report", data={"job_id": mine}, follow_redirects=False).status_code == 404


def test_a_deleted_fight_stops_being_the_sample(admin, tmp_path):
    client, mine, _ = admin
    _pick(client, mine)
    (tmp_path / "sample_report.json").write_text(json.dumps({"job_id": "gone-fight"}), encoding="utf-8")
    assert BrowserClient(web.app).get("/sample-report", follow_redirects=False).status_code == 307


def test_the_coaches_page_shows_what_coaches_get_and_the_live_prices():
    page = BrowserClient(web.app).get("/fight-video-analysis-for-coaches").text
    for heading in ("One roster for the team", "Your drills and assignments", "Junior athletes",
                    "Plans for coaches and gyms"):
        assert heading in page
    for plan in (plan for plan in offered_plans().values() if plan.get("audience") == "coach"):
        assert f"{plan['label']}: {plan['price']} {plan['period']}" in page
    assert f"Under {web.SETTINGS.minimum_account_age}, a parent or guardian approves" in page
    if not web.SETTINGS.payments_enabled:
        assert "Billing is not open yet" in page
