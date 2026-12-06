"""The admin control room (owner, 2026-11-15).

"Organise the admin panel and make it have the most information it can." The
numbers are counted from the database on the request, so these tests check
that a new account, fight and failure move them, and that the page shows them
to an administrator only.
"""

from __future__ import annotations

import uuid

import app.main as web
from browser_client import BrowserClient
from app import admin_overview
from core import db
from core.auth import hash_password, issue_session
from core.config import SETTINGS


def _new_account():
    email = f"admin-overview-{uuid.uuid4().hex[:10]}@example.test"
    return db.create_account(email, hash_password("Strong-Local-Password")), email


def test_counts_move_with_a_new_account_fight_and_failure():
    before_accounts = admin_overview.accounts()
    before_fights = admin_overview.fights()
    before_failures = admin_overview.failures()

    created, email = _new_account()
    job_id = f"ov{uuid.uuid4().hex[:10]}"
    db.save_fight(job_id, int(created["profile_id"]), "fight.mp4", "", "", "competition", "BOXING", "A", {})
    db.record_analysis_failure(f"ovf{uuid.uuid4().hex[:8]}", "decode_failed", detail="test detail",
                               account_id=int(created["id"]))

    accounts = admin_overview.accounts()
    fights = admin_overview.fights()
    failures = admin_overview.failures()
    assert accounts["total"] == before_accounts["total"] + 1
    assert accounts["new_day"] == before_accounts["new_day"] + 1
    assert accounts["recent"][0]["email"] == email and accounts["recent"][0]["fights"] == 1
    assert fights["total"] == before_fights["total"] + 1
    assert fights["recent"][0]["job_id"] == job_id and fights["recent"][0]["email"] == email
    assert not fights["recent"][0]["video_held"]                      # saved without a video
    assert failures["total_month"] == before_failures["total_month"] + 1
    assert failures["recent"][0]["email"] == email and failures["recent"][0]["reason"] == "decode_failed"


def test_live_jobs_name_the_account_and_never_a_guest_key():
    created, email = _new_account()
    jobs = [("a1", {"status": "running", "owner_key": f"account:{created['id']}", "stage": "analysis",
                    "percent": 42.0, "ruleset": "K1"}),
            ("a2", {"status": "queued", "owner_key": "guest:secret-guest-id"}),
            ("a3", {"status": "complete"})]
    live = admin_overview.live_jobs(jobs)
    assert live["counts"] == {"complete": 1, "queued": 1, "running": 1}
    assert [(job["job_id"], job["email"]) for job in live["active"]] == [("a1", email), ("a2", "guest")]
    assert "secret-guest-id" not in repr(live)


def test_storage_counts_files_and_bytes(tmp_path, monkeypatch):
    uploads, outputs = tmp_path / "uploads", tmp_path / "outputs"
    (outputs / "job1").mkdir(parents=True)
    uploads.mkdir()
    (uploads / "job1.mp4").write_bytes(b"x" * 1000)
    (outputs / "job1" / "report.json").write_bytes(b"y" * 250)
    monkeypatch.setattr(admin_overview, "UPLOADS", uploads)
    monkeypatch.setattr(admin_overview, "OUTPUTS", outputs)
    monkeypatch.setattr(admin_overview, "_storage_cache", {})
    value = admin_overview.storage()
    assert (value["uploads_bytes"], value["uploads_files"]) == (1000, 1)
    assert (value["outputs_bytes"], value["outputs_files"]) == (250, 1)
    assert value["disk_free_bytes"] is not None


def test_the_page_shows_every_section_to_an_admin_only():
    created, email = _new_account()
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(created["id"]))
    web._rate_windows.clear()
    assert client.get("/admin").status_code == 404                    # not an administrator yet
    previous = SETTINGS.admin_emails
    object.__setattr__(SETTINGS, "admin_emails", (email.lower(),))
    try:
        page = client.get("/admin")
        assert page.status_code == 200
        # Daily sections are in the menu; the rest fold away under "Less often" (2026-12-06).
        for section in ("adminOverview", "adminAnalysis", "adminOnboarding", "adminPeople", "adminFights",
                        "adminPlans"):
            assert f'id="{section}"' in page.text and f'href="#{section}"' in page.text
        for section in ("adminTraffic", "adminSafety", "adminTools", "adminEmail", "adminSpeed"):
            assert f'id="{section}"' in page.text and f'data-fold-for="{section}"' in page.text
        assert 'href="#adminMore"' in page.text
        assert page.text.index('id="adminFights"') < page.text.index('id="adminMore"') < page.text.index('id="adminTools"')
        assert email in page.text                                       # newest accounts
        assert 'class="admin-person"' not in page.text                  # no person shown until looked up
        searched = client.get("/admin", params={"q": email}).text
        assert f"/admin/accounts/{created['id']}/status" in searched
    finally:
        object.__setattr__(SETTINGS, "admin_emails", previous)


def test_linked_sign_ins_are_counted_per_provider():
    """The host has no shell, so /admin is where the owner sees which sign-ins are in use (2026-11-22)."""
    before = admin_overview.accounts()["sign_in_providers"]
    created, email = _new_account()
    db.link_oauth_identity("google", f"g-{uuid.uuid4().hex[:8]}", int(created["id"]), email)
    after = admin_overview.accounts()["sign_in_providers"]
    assert after["google"] == before.get("google", 0) + 1

    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(created["id"]))
    original = SETTINGS.admin_emails
    object.__setattr__(SETTINGS, "admin_emails", (email.lower(),))
    try:
        page = client.get("/admin").text
    finally:
        object.__setattr__(SETTINGS, "admin_emails", original)
    assert f"Google {after['google']}" in page


def test_admin_archives_only_the_exact_qa_fighters_on_their_own_roster():
    """No shell on the host, so the QA clean-up is a confirmed button on /admin (2026-11-22). Reversible."""
    from app import qa_fighters

    admin, email = _new_account()
    other, _ = _new_account()
    profile, other_profile = int(admin["profile_id"]), int(other["profile_id"])
    qa = db.create_fighter(profile, "qa test   boxer")                 # same name, other case and spacing
    real = db.create_fighter(profile, "QA Test Boxer 2")                # not exact: never caught
    elsewhere = db.create_fighter(other_profile, "QA Test Boxer")       # another account's roster
    assert [f["id"] for f in qa_fighters.on_roster(profile)] == [qa["id"]]

    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(admin["id"]))
    original = SETTINGS.admin_emails
    object.__setattr__(SETTINGS, "admin_emails", (email.lower(),))
    try:
        assert "qa test boxer" in client.get("/admin").text
        unconfirmed = client.post("/admin/qa-fighters/archive", data={}, follow_redirects=False)
        assert "tool=qa_none" in unconfirmed.headers["location"]
        assert qa_fighters.on_roster(profile)
        done = client.post("/admin/qa-fighters/archive", data={"confirm": "yes"}, follow_redirects=False)
        assert "tool=qa_archived" in done.headers["location"]
    finally:
        object.__setattr__(SETTINGS, "admin_emails", original)
    roster = {f["id"]: f for f in db.list_fighters(profile, include_archived=True)}
    assert roster[qa["id"]]["archived"] and not roster[real["id"]]["archived"]
    assert not db.list_fighters(other_profile, include_archived=True)[0]["archived"]
    assert elsewhere["id"] != qa["id"]

    stranger = BrowserClient(web.app)
    stranger.cookies.set(web.SESSION_COOKIE, issue_session(other["id"]))
    assert stranger.post("/admin/qa-fighters/archive", data={"confirm": "yes"}).status_code == 404
    assert not db.list_fighters(other_profile, include_archived=True)[0]["archived"]


def test_the_last_24_hours_lists_what_the_counts_are_and_whose():
    """2026-12-06: "+1 account, +5 fights today, but I couldn't see them" -
    the admin's own fights and test accounts were counted in the tiles but
    left out of the new-accounts list, and nothing said which they were."""
    admin, admin_email = _new_account()
    tester, tester_email = _new_account()
    other, other_email = _new_account()
    db.record_security_event("admin_marked_test_account", account_id=int(admin["id"]),
                             resource_type="account", resource_id=str(tester["id"]), metadata={"test": True})
    mine = f"ld{uuid.uuid4().hex[:10]}"
    theirs = f"ld{uuid.uuid4().hex[:10]}"
    db.save_fight(mine, int(admin["profile_id"]), "mine.mp4", "", "", "sparring", "K1", "A", {})
    db.save_fight(theirs, int(other["profile_id"]), "theirs.mp4", "", "", "sparring", "BOXING", "A", {})
    previous = SETTINGS.admin_emails
    object.__setattr__(SETTINGS, "admin_emails", (admin_email.lower(),))
    try:
        ld = admin_overview.last_day()
        whose = {row["email"]: row["left_out"] for row in ld["accounts"]}
        assert whose[admin_email] == "administrator" and whose[tester_email] == "test account"
        assert whose[other_email] == ""
        fights = {row["job_id"]: row["left_out"] for row in ld["fights"]}
        assert fights[mine] == "administrator" and fights[theirs] == ""
        client = BrowserClient(web.app)
        client.cookies.set(web.SESSION_COOKIE, issue_session(admin["id"]))
        page = client.get("/admin").text
        client.close()
        assert "The last 24 hours" in page and "theirs.mp4" in page and "mine.mp4" in page
        assert "in 24 hours" in page and 'href="#adminOnboarding"' in page
    finally:
        object.__setattr__(SETTINGS, "admin_emails", previous)
