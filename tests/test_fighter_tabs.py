"""A tab per roster fighter on Fight Camp and the Fight library (owner, 2026-11-30)."""

from __future__ import annotations

import re
import uuid

import app.main as web
from browser_client import BrowserClient
from core import db
from core.auth import issue_session


def _coach_with(names):
    account = db.create_account(f"tabs-{uuid.uuid4().hex[:8]}@example.test", "x")
    with db.connection() as con:
        con.execute("UPDATE accounts SET plan_override='gym' WHERE id=?", (account["id"],))
    fighters = [db.create_fighter(int(account["profile_id"]), name) for name in names]
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(account["id"]))
    return account, fighters, client


def test_one_tab_per_fighter_and_the_pinned_one_first():
    account, fighters, client = _coach_with(["Zed", "Anna", "Mia"])
    camp = client.get("/camp?full=1").text
    names = re.findall(r'class="fighter-tab[^"]*"[^>]*>(?:<span[^>]*>[^<]*</span>)?([^<]+)<small>', camp)
    assert names == ["Anna", "Mia", "Zed"]
    zed = next(f for f in fighters if f["name"] == "Zed")
    token = re.search(r'name="csrf_token" value="([^"]+)"', camp).group(1)
    pinned = client.post(f"/fighters/{zed['id']}/pin", data={"csrf_token": token, "next": "/camp"}, follow_redirects=False)
    assert pinned.status_code == 303
    camp = client.get("/camp?full=1").text
    names = re.findall(r'class="fighter-tab[^"]*"[^>]*>(?:<span[^>]*>[^<]*</span>)?([^<]+)<small>', camp)
    assert names[0] == "Zed" and 'aria-label="Pinned to the top"' in camp
    library = client.get("/history").text
    assert ">All fighters</a>" in library and 'class="fighter-tab is-on" href="/history?fighter=all"' in library


def test_another_accounts_fighter_cannot_be_pinned_or_opened():
    _, theirs, _ = _coach_with(["One", "Two"])
    _, _, client = _coach_with(["Mine", "Also mine"])
    camp = client.get("/camp?full=1").text
    token = re.search(r'name="csrf_token" value="([^"]+)"', camp).group(1)
    assert client.post(f"/fighters/{theirs[0]['id']}/pin", data={"csrf_token": token}).status_code == 404
    assert f'?fighter={theirs[0]["id"]}"' not in client.get(f"/camp?full=1&fighter={theirs[0]['id']}").text


def test_one_fighter_needs_no_tabs():
    _, _, client = _coach_with(["Solo"])
    assert "fighter-tabs" not in client.get("/camp?full=1").text


def test_upload_picks_the_pinned_fighter_and_can_add_a_new_one():
    account, fighters, client = _coach_with(["Anna", "Mia"])
    db.set_pinned_fighter(int(account["profile_id"]), fighters[1]["id"])
    page = client.get("/analyze/kickboxing").text
    assert f'<option value="{fighters[1]["id"]}" selected>Mia (your main fighter)</option>' in page
    assert '<option value="new" >+ Add a new fighter</option>' in page or "+ Add a new fighter" in page
