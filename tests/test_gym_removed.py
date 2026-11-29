"""The Gym invite feature was removed (owner, 2026-11-30): a gym is one coach account."""

import uuid

import app.main as web
from browser_client import BrowserClient
from core import db


def test_old_gym_links_go_to_fight_camp_and_nothing_links_to_them():
    client = BrowserClient(web.app)
    for path in ("/gym", "/gym/invite/sometoken"):
        response = client.get(path, follow_redirects=False)
        assert response.status_code == 301 and response.headers["location"] == "/camp"
    base = (web.ROOT / "app" / "templates" / "base.html").read_text(encoding="utf-8")
    assert 'href="/gym"' not in base
    assert not (web.ROOT / "app" / "templates" / "gym.html").exists()


def test_an_old_gym_membership_gives_no_access():
    owner = db.create_account(f"gymo-{uuid.uuid4().hex[:8]}@example.test", "x")
    athlete = db.create_account(f"gyma-{uuid.uuid4().hex[:8]}@example.test", "x")
    org = db.create_organisation(int(owner["profile_id"]), "Old gym")
    with db.connection() as con:
        con.execute("INSERT INTO org_members(org_id,profile_id,role,status,created_at) VALUES(?,?,?,?,?)",
                    (int(org["id"] if isinstance(org, dict) else org), int(athlete["profile_id"]), "athlete", "active",
                     "2026-11-01T00:00:00+00:00"))
    assert not db.coach_can_view(int(owner["profile_id"]), int(athlete["profile_id"]))
