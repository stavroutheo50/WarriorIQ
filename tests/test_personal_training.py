"""Training made for the fighter (owner, 2026-11-30: "prioritise the fighter, more
personal exercises ... a combination of everything").

Three sources, combined in core/drills.py personalize: the fight's own numbers
(the drill's level), the fighter's training profile (stance, experience, what
they train with, sessions a week) and their last fight (the level moves when
the number clearly moved). The coach's own drills come first.
"""

from __future__ import annotations

import json
import re
import uuid

import app.main as web
from browser_client import BrowserClient
from core import db
from core.auth import issue_session
from core.coaching import MIN_EFFECT, build_pose_coaching
from core.guard import GUARD_DEFINITION
from core.drills import (LEVEL_ROUNDS, clean_setup, drill_level, drill_progress, drill_steps,
                         personalize)


def _drill(level="Build", sport="kickboxing"):
    return {"name": "Guard-return audit", "prescription": LEVEL_ROUNDS["Guard-return audit"][level],
            "level": level, "level_why": "from the fight", "how": drill_steps("Guard-return audit", sport)}


# --- The fight's own numbers -------------------------------------------------

def test_the_level_comes_from_how_far_below_the_line_the_number_is():
    assert drill_level("guard_index", 0.018, 0.42) == "Foundation"
    assert drill_level("guard_index", 0.30, 0.42) == "Build"
    assert drill_level("guard_index", 0.50, 0.42) == "Sharpen"
    assert drill_level("guard_index", 0.10, None) == "Build"


def test_a_guard_far_below_the_line_gets_the_foundation_drill_and_says_why():
    """The real Kick Light bout of 2026-11-30: guard 2% against 12%."""
    coaching = build_pose_coaching("A", {"guard_index": 0.018, "balance_index": 0.755},
                                   {"guard_index": 0.118, "balance_index": 0.734}, "kickboxing")
    drill = coaching["drills"][0]
    assert drill["level"] == "Foundation"
    assert drill["prescription"] == LEVEL_ROUNDS["Guard-return audit"]["Foundation"]
    assert "2%" in drill["level_why"] and "42%" in drill["level_why"]


def test_the_steps_are_in_the_words_of_the_fighters_sport():
    boxing = drill_steps("Balanced-finish rounds", "boxing")
    kicking = drill_steps("Balanced-finish rounds", "muay_thai")
    assert "kick" not in " ".join(step["text"] for step in boxing["steps"]).lower()
    assert "kick" in " ".join(step["text"] for step in kicking["steps"]).lower()
    assert "fence" in " ".join(s["text"] for s in drill_steps("Centre-line movement rounds", "mma")["steps"])
    # Unknown or no sport: the drill as it always was.
    assert drill_steps("Guard-return audit") == drill_steps("Guard-return audit", "curling")


# --- The fighter's training profile -----------------------------------------

def test_unknown_answers_are_dropped_not_guessed():
    assert clean_setup("orthodox", "pro", "bag", "4") == {
        "stance": "orthodox", "experience": "pro", "trains_with": "bag", "sessions_per_week": 4}
    assert clean_setup("switch", "legend", "robot", "99") == {
        "stance": None, "experience": None, "trains_with": None, "sessions_per_week": None}


def test_no_answers_leave_the_drill_as_it_was():
    made = personalize(_drill(), clean_setup())
    assert made["prescription"] == _drill()["prescription"] and made["notes"] == []
    assert made["how"]["stance"].startswith("Whatever your stance")


def test_the_profile_makes_the_drill_theirs():
    made = personalize(_drill("Foundation"), clean_setup("southpaw", "pro", "bag", 5))
    assert made["level"] == "Build"                       # a pro skips the half-pace version
    assert made["prescription"].startswith("On the bag")  # they train with a bag
    assert [step["label"] for step in made["how"]["steps"]] == ["Clean rep"]   # no "a partner on pads"
    assert "left hand is the rear hand" in made["how"]["stance"]
    assert any("3 of your 5 sessions" in note for note in made["notes"])

    alone = personalize(_drill("Sharpen"), clean_setup("orthodox", "beginner", "alone", 1))
    assert alone["level"] == "Build"                      # a beginner does not start at fight pace
    assert "shadowboxing" in alone["prescription"] and alone["how"]["solo"] == ""
    assert "Do it in your one session this week." in alone["notes"]


# --- The last fight ----------------------------------------------------------

def test_a_clear_improvement_moves_the_drill_up_and_a_small_one_does_not():
    now = {"video": {"focus_fighter": "A"}, "metrics": {"A": {"guard_index": 0.30}}}
    before = {"video": {"focus_fighter": "A"}, "metrics": {"A": {"guard_index": 0.10}}}
    progress = drill_progress(now, before, "guard_index", MIN_EFFECT["guard_index"])
    assert progress["clear"] and progress["better"]
    made = personalize(_drill("Build"), clean_setup(), progress)
    assert made["level"] == "Sharpen" and "10% to 30%" in made["level_why"]

    small = drill_progress({"metrics": {"A": {"guard_index": 0.12}}}, before, "guard_index", MIN_EFFECT["guard_index"])
    assert not small["clear"]
    made = personalize(_drill("Build"), clean_setup(), small)
    assert made["level"] == "Build" and "too small a change" in made["notes"][0]

    worse = drill_progress({"metrics": {"A": {"guard_index": 0.02}}}, before, "guard_index", MIN_EFFECT["guard_index"])
    assert personalize(_drill("Build"), clean_setup(), worse)["level"] == "Foundation"
    assert drill_progress(now, None, "guard_index", 0.05) is None


# --- Storage and pages -------------------------------------------------------

def _account(plan):
    account = db.create_account(f"train-{uuid.uuid4().hex[:8]}@example.test", "x")
    with db.connection() as con:
        con.execute("UPDATE accounts SET plan_override=? WHERE id=?", (plan, account["id"]))
    fighter = db.create_fighter(int(account["profile_id"]), "Theo")
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(account["id"]))
    return account, fighter, client


def _token(page):
    return re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)


def test_the_profile_is_saved_from_fight_camp():
    account, fighter, client = _account("athlete")
    camp = client.get("/camp?full=1").text
    assert 'id="training-profile"' in camp and "Your drills for" not in camp
    saved = client.post(f"/fighters/{fighter['id']}/training", data={
        "csrf_token": _token(camp), "stance": "southpaw", "experience": "amateur",
        "trains_with": "partner", "sessions_per_week": "3", "next": "/camp"}, follow_redirects=False)
    assert saved.status_code == 303
    stored = db.get_fighter(int(account["profile_id"]), fighter["id"])
    assert (stored["stance"], stored["experience"], stored["trains_with"], stored["sessions_per_week"]) == (
        "southpaw", "amateur", "partner", 3)
    assert '<option value="southpaw" selected>' in client.get("/camp?full=1").text


def test_coach_drills_are_for_coach_plans_and_stay_in_their_workspace():
    _, fighter, athlete = _account("athlete")
    camp = athlete.get("/camp?full=1").text
    refused = athlete.post(f"/fighters/{fighter['id']}/coach-drills",
                           data={"csrf_token": _token(camp), "title": "Jab drill"})
    assert refused.status_code == 403

    account, theo, coach = _account("coach_5")
    camp = coach.get("/camp?full=1").text
    assert "Your drills for Theo" in camp
    added = coach.post(f"/fighters/{theo['id']}/coach-drills", data={
        "csrf_token": _token(camp), "title": "Jab, slip, return", "instructions": "3 x 2 min",
        "next": "/camp"}, follow_redirects=False)
    assert added.status_code == 303
    drills = db.list_coach_drills(int(account["profile_id"]), theo["id"])
    assert [d["title"] for d in drills] == ["Jab, slip, return"]
    # Another workspace's fighter or drill resolves to nothing.
    assert coach.post(f"/fighters/{fighter['id']}/coach-drills",
                      data={"csrf_token": _token(camp), "title": "x"}).status_code == 404
    other_account, _, other = _account("coach_5")
    other_camp = other.get("/camp?full=1").text
    assert other.post(f"/coach-drills/{drills[0]['id']}/remove",
                      data={"csrf_token": _token(other_camp)}).status_code == 404
    assert coach.post(f"/coach-drills/{drills[0]['id']}/remove", data={"csrf_token": _token(camp)},
                      follow_redirects=False).status_code == 303
    assert db.list_coach_drills(int(account["profile_id"]), theo["id"]) == []


def test_a_workspace_holds_at_most_ten_coach_drills_per_fighter():
    account, fighter, _ = _account("gym")
    profile = int(account["profile_id"])
    for number in range(12):
        db.add_coach_drill(profile, fighter["id"], f"Drill {number}", "")
    assert len(db.list_coach_drills(profile, fighter["id"])) == db.MAX_COACH_DRILLS


def test_the_report_puts_the_coach_first_and_the_drill_made_for_the_fighter():
    account, fighter, client = _account("coach_5")
    profile = int(account["profile_id"])
    db.update_fighter_training(profile, fighter["id"], clean_setup("orthodox", "amateur", "bag", 2))
    db.add_coach_drill(profile, fighter["id"], "Teep and step off", "4 x 2 min on the bag")
    job = f"personal{uuid.uuid4().hex[:6]}"
    out = web.OUTPUTS / job
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((web.ROOT / "tests" / "fixtures" / "report_sample.json").read_text(encoding="utf-8"))
    # The page rebuilds coaching from the measurements, so those are what is set.
    report["metrics"]["A"].update(guard_index=0.05, balance_index=0.7, guard_definition=GUARD_DEFINITION)
    report["metrics"]["B"].update(guard_index=0.30, balance_index=0.7, guard_definition=GUARD_DEFINITION)
    report["coaching"] = {"A": build_pose_coaching("A", report["metrics"]["A"], report["metrics"]["B"], "kickboxing")}
    report.setdefault("integrity", {})["identity_evidence_trusted"] = True
    (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
    db.save_fight(job, profile, "fight.mp4", "", str(out / "report.json"), "sparring", "K1", "A",
                  {"score": 0}, None, fighter_id=fighter["id"])
    page = client.get(f"/result/{job}").text
    assert "fix-first-drill" in page
    assert page.index("From your coach") < page.index('class="fix-first-drill"')
    assert "Teep and step off" in page
    assert "On the bag" in page and "You fight orthodox" in page
    assert "Do it in both of your sessions this week." in page


def test_removing_a_fighter_removes_their_coach_drills():
    account, fighter, _ = _account("gym")
    profile = int(account["profile_id"])
    db.add_coach_drill(profile, fighter["id"], "Teep", "")
    db.delete_fighters(profile, [fighter["id"]])
    with db.connection() as con:
        left = con.execute("SELECT COUNT(*) FROM coach_drills WHERE fighter_id=?", (fighter["id"],)).fetchone()[0]
    assert left == 0
