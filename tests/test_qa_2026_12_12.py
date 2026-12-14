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


def test_a_roster_fighter_can_be_taken_off_and_brought_back():
    """F1: a fighter added to the roster could never be removed."""
    import uuid

    from core import db
    from core.auth import register
    client = BrowserClient(web.app)
    email = f"roster-{uuid.uuid4().hex[:8]}@example.com"
    register(email, "Strong-Local-Password")
    client.post("/login", data={"email": email, "password": "Strong-Local-Password", "accept_policies": "true"})
    profile_id = int(db.get_account_by_email(email)["profile_id"])
    fighter = db.create_fighter(profile_id, "TEST Fighter")
    db.set_pinned_fighter(profile_id, int(fighter["id"]))
    assert "Remove from roster" in client.get("/camp").text
    token = client.cookies.get("warrioriq_csrf")
    done = client.post(f"/fighters/{fighter['id']}/archive", data={"csrf_token": token}, follow_redirects=False)
    assert done.status_code == 303
    assert int(fighter["id"]) not in {int(f["id"]) for f in db.list_fighters(profile_id)}
    assert not db.get_profile(profile_id).get("pinned_fighter_id")
    # Someone else's fighter, or one already gone: not found.
    assert client.post(f"/fighters/{fighter['id']}/archive", data={"csrf_token": token},
                       follow_redirects=False).status_code == 404
    assert BrowserClient(web.app).post(f"/fighters/{fighter['id']}/archive", data={"csrf_token": token},
                                       follow_redirects=False).status_code in {303, 403}
    assert db.create_fighter(profile_id, "TEST Fighter")["id"] == fighter["id"]       # re-adding restores
    stranger = f"stranger-{uuid.uuid4().hex[:8]}@example.com"
    register(stranger, "Strong-Local-Password")
    theirs = db.create_fighter(int(db.get_account_by_email(stranger)["profile_id"]), "Their fighter")
    assert client.post(f"/fighters/{theirs['id']}/archive", data={"csrf_token": token},
                       follow_redirects=False).status_code == 404
    assert int(theirs["id"]) in {int(f["id"]) for f in db.list_fighters(int(theirs["profile_id"]))}


def test_the_upload_page_warns_about_a_small_video_before_it_is_sent():
    """Owner, 2026-12-12: a 220-pixel-tall fight was only flagged after the upload."""
    page = BrowserClient(web.app).get("/analyze/kickboxing").text
    assert f"const LOW_RES_EDGE={int(web.SETTINGS.low_resolution_edge)};" in page
    assert "upload the original file from the phone that filmed it" in page


def test_fighters_can_be_added_and_removed_from_the_top_of_fight_camp():
    """Owner, 2026-12-14: add or remove any fighter at the top of Fight Camp."""
    import uuid

    from core import db
    from core.auth import register
    client = BrowserClient(web.app)
    email = f"top-{uuid.uuid4().hex[:8]}@example.com"
    register(email, "Strong-Local-Password")
    client.post("/login", data={"email": email, "password": "Strong-Local-Password", "accept_policies": "true"})
    profile_id = int(db.get_account_by_email(email)["profile_id"])
    token = client.cookies.get("warrioriq_csrf")
    page = client.get("/camp?full=1").text
    assert "+ Add a fighter" in page[page.index('id="fighters"'):page.index('id="squad-tools"')]
    added = client.post("/coach/fighters", data={"csrf_token": token, "name": "Fighter One",
                                                 "next_path": "/camp#fighters"}, follow_redirects=False)
    assert added.headers["location"] == "/camp#fighters"
    first = next(f for f in db.list_fighters(profile_id) if f["name"] == "Fighter One")
    page = client.get("/camp").text
    top = page[page.index('id="fighters"'):page.index('id="squad-tools"')]
    assert "+ Add a fighter" in top and "Remove a fighter" in top
    assert f'action="/fighters/{first["id"]}/archive"' in top
    # Said plainly (owner, 2026-12-14): removing never deletes fights or videos.
    assert "does <b>not</b> delete their fights or videos" in top
    assert "Their fights and videos are NOT deleted." in page
    # A refusal (here the free plan's one fighter) comes back to the top form,
    # not into the squad tools.
    refused = client.post("/coach/fighters", data={"csrf_token": token, "name": "Fighter Two",
                                                   "next_path": "/camp#fighters"}, follow_redirects=False)
    assert "at=top" in refused.headers["location"] and refused.headers["location"].endswith("#fighters")
    page = client.get(refused.headers["location"]).text
    assert 'id="fighterErrorTop" role="alert"\n         >This plan holds' in page
    assert 'id="fighterError" role="alert"\n       hidden>' in page
    assert 'value="Fighter Two"' in page
    blank = client.post("/coach/fighters", data={"csrf_token": token, "name": "   ",
                                                 "next_path": "/camp#fighters"}, follow_redirects=False)
    assert "at=top" in blank.headers["location"]
    # The squad-tools form keeps its own address for refusals.
    assert client.post("/coach/fighters", data={"csrf_token": token, "name": " "},
                       follow_redirects=False).headers["location"].endswith("#squad")
    # Removing from the top returns to the top.
    gone = client.post(f"/fighters/{first['id']}/archive", data={"csrf_token": token, "next": "/camp#fighters"},
                       follow_redirects=False)
    assert gone.headers["location"] == "/camp#fighters"
    assert int(first["id"]) not in {int(f["id"]) for f in db.list_fighters(profile_id)}
    # The address stays on this site.
    other = db.create_fighter(profile_id, "Fighter Three")
    away = client.post(f"/fighters/{other['id']}/archive", data={"csrf_token": token, "next": "https://evil.example"},
                       follow_redirects=False)
    assert not away.headers["location"].startswith("https://evil")
