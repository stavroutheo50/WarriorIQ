"""Guard check: the admin labels hands up / down on stills to measure the guard (2026-12-05)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np
import pytest

import app.main as web
from app import accuracy, guard_check
from browser_client import BrowserClient
from core import db, guard
from core.auth import issue_session


def _pose(distance: float) -> tuple[list, list]:
    """COCO keypoints with both wrists `distance` shoulder-scales from the chin (scale 64 px)."""
    points = [[0.0, 0.0]] * 17
    for index in range(5):
        points[index] = [100.0, 50.0]
    points[5], points[6] = [80.0, 100.0], [120.0, 100.0]
    points[11], points[12] = [85.0, 180.0], [115.0, 180.0]
    chin_y = 50.0 + guard.CHIN_FRACTION * 50.0
    points[9] = points[10] = [100.0, chin_y + distance * 64.0]
    confidence = [0.0] * 17
    for index in (0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12):
        confidence[index] = 0.9
    return points, confidence


def _tracking(path: Path, seconds: int = 120, fps: int = 10) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for frame in range(seconds * fps):
            t = frame / fps
            record = {"source_frame": frame, "time_seconds": t, "round_number": 1, "selected_round": True}
            for side, phase in (("A", 0.0), ("B", 7.0)):
                # The hands drift between by the chin and well away over 20 seconds.
                distance = 0.3 + 1.4 * abs(((t + phase) % 20.0) / 10.0 - 1.0)
                keypoints, confidence = _pose(distance)
                record[f"fighter_{side}"] = {"observation": {"box": [60, 30, 140, 200], "keypoints": keypoints,
                                                             "keypoint_conf": confidence}}
            handle.write(json.dumps(record) + "\n")
    return path


def test_frames_cover_both_fighters_and_the_whole_range_of_readings(tmp_path):
    picked = guard_check.candidates(_tracking(tmp_path / "tracking.jsonl"))
    assert len(picked) == guard_check.PER_FIGHT
    assert {row["fighter"] for row in picked} == {"A", "B"}
    readings = [row["reading"] for row in picked]
    assert min(readings) < 0.6 and max(readings) > 1.2
    near_line = [value for value in readings if 0.8 <= value < 1.0]
    assert len(near_line) >= 4                       # the hard frames are asked about too
    assert len({(row["fighter"], row["frame"]) for row in picked}) == len(picked)


def _answer(reading: float, said: str, job: str = "gc-score", i: int = 0) -> dict:
    return {"job_id": job, "event_time": i + 0.0002, "predicted": {"reading": reading},
            "corrected": {"source": "guard_check", "guard": said}}


def test_the_score_and_the_suggested_line():
    answers = [_answer(0.5 + 0.01 * i, "up", i=i) for i in range(30)]           # 0.50 .. 0.79
    answers += [_answer(0.85 + 0.02 * i, "down", i=100 + i) for i in range(20)]   # 0.85 .. 1.23
    answers.append(_answer(1.0, "unclear", i=500))
    result = guard_check.score(answers)
    assert (result["answered"], result["up"], result["down"], result["unclear"]) == (50, 30, 20, 1)
    # Today's 0.9 line calls the 0.85, 0.87 and 0.89 "down" answers up.
    assert result["current"]["up_right"] == "30/30" and result["current"]["down_right"] == "17/20"
    assert result["best"]["line"] == 0.8 and result["best"]["agree"] == 100.0
    # Too few answers: no line is suggested.
    assert guard_check.score(answers[:20])["best"] is None


def test_guard_answers_are_never_counted_as_technique_corrections():
    full = {"job_id": "x", "event_time": 1.0, "predicted": {"technique": "jab"}, "corrected": {"technique": "jab"}}
    assert accuracy.corrections([_answer(0.5, "up"), full])["total"] == 1


@pytest.fixture
def admin(tmp_path, monkeypatch):
    account = db.create_account(f"guard-admin-{uuid.uuid4().hex[:8]}@example.test", "x")
    other = db.create_account(f"guard-other-{uuid.uuid4().hex[:8]}@example.test", "x")
    video = tmp_path / "fight.mp4"
    video.write_bytes(b"video")
    _tracking(tmp_path / "tracking.jsonl")
    mine, theirs = f"gc{uuid.uuid4().hex[:8]}", f"go{uuid.uuid4().hex[:8]}"
    db.save_fight(mine, int(account["profile_id"]), "mine.mp4", str(video), "", "sparring", "K1", "A", {})
    db.save_fight(theirs, int(other["profile_id"]), "theirs.mp4", str(video), "", "sparring", "K1", "A", {})
    monkeypatch.setattr(web, "completed_artifact_directory", lambda job_id, job=None: tmp_path)
    monkeypatch.setattr(web, "read_frame", lambda path, frame: np.zeros((90, 160, 3), dtype=np.uint8))
    previous = web.SETTINGS.admin_emails
    object.__setattr__(web.SETTINGS, "admin_emails", (account["email"].lower(),))
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(account["id"]))
    try:
        yield client, mine, theirs, other
    finally:
        object.__setattr__(web.SETTINGS, "admin_emails", previous)
        client.close()


def _question(page: str) -> dict:
    fields = {}
    for name in ("job_id", "fighter", "frame"):
        marker = f'name="{name}" value="'
        start = page.index(marker) + len(marker)
        fields[name] = page[start:page.index('"', start)]
    return fields


def test_the_admin_answers_one_frame_at_a_time(admin):
    client, mine, _theirs, _other = admin
    page = client.get("/admin/guard-check")
    assert page.status_code == 200 and "Are the hands up?" in page.text and "0 answered" in page.text
    question = _question(page.text)
    assert question["job_id"] == mine
    still = client.get(f"/admin/guard-check/{mine}/{question['fighter']}/{question['frame']}.jpg")
    assert still.status_code == 200 and still.headers["content-type"] == "image/jpeg"
    saved = client.post("/admin/guard-check", data={**question, "verdict": "up"}, follow_redirects=False)
    assert saved.status_code == 303
    stored = [item for item in db.get_annotations(mine) if guard_check.is_guard_check(item)]
    assert len(stored) == 1 and stored[0]["corrected"]["guard"] == "up"
    assert stored[0]["predicted"]["line"] == guard.HANDS_UP and "reading" in stored[0]["predicted"]
    after = client.get("/admin/guard-check").text
    assert "1 answered" in after and _question(after) != question
    # The admin page links to it.
    assert 'href="/admin/guard-check"' in client.get("/admin").text
    # The answer downloads with the pose around its frame (2026-12-11).
    assert 'href="/admin/guard-check/answers.json"' in after
    exported = client.get("/admin/guard-check/answers.json")
    assert exported.status_code == 200 and "attachment" in exported.headers["content-disposition"]
    rows = exported.json()["answers"]
    assert len(rows) == 1 and rows[0]["verdict"] == "up" and rows[0]["fighter"] == question["fighter"]
    assert rows[0]["frame"] == int(question["frame"])
    window = rows[0]["window"]
    assert any(w["frame"] == int(question["frame"]) for w in window)
    assert all(abs(w["seconds"] - rows[0]["seconds"]) <= 0.5 for w in window) and len(window[0]["keypoints"]) == 17


def test_only_admins_and_only_their_own_fights(admin):
    client, mine, theirs, other = admin
    page = client.get("/admin/guard-check").text
    assert theirs not in page
    question = _question(page)
    assert client.post("/admin/guard-check", data={**question, "job_id": theirs, "verdict": "up"}).status_code == 400
    assert client.post("/admin/guard-check", data={**question, "frame": "3", "verdict": "up"}).status_code == 400
    assert client.post("/admin/guard-check", data={**question, "verdict": "maybe"}).status_code == 400
    assert client.get(f"/admin/guard-check/{theirs}/A/{question['frame']}.jpg").status_code == 404
    stranger = BrowserClient(web.app)
    stranger.cookies.set(web.SESSION_COOKIE, issue_session(other["id"]))
    assert stranger.get("/admin/guard-check").status_code == 404
    assert stranger.post("/admin/guard-check", data={**question, "verdict": "up"}).status_code in (403, 404)
    assert stranger.get("/admin/guard-check/answers.json").status_code == 404


def test_hand_height_and_the_frames_where_the_two_readings_disagree(tmp_path):
    # Wrists straight below the chin: hips at y 180, shoulders at 100, so
    # height = (180 - wrist_y) / 80, and today's reading is `distance`.
    keypoints, confidence = _pose(0.5)
    assert guard_check.hand_height(keypoints, confidence) == pytest.approx((180 - (67.5 + 32)) / 80)
    assert guard_check.hand_height(*_pose(0.5)[:1], [0.0] * 17) is None
    rows = guard_check.disagreements(_tracking(tmp_path / "tracking.jsonl"))
    assert rows and all(guard_check.disagrees(row) for row in rows)
    # Only between today's line (0.9) and the distance where hand height reaches 0.6 (1.0075).
    assert all(guard.HANDS_UP < row["reading"] < 1.01 for row in rows)


def test_the_settle_it_round_asks_only_disagreement_frames(admin):
    client, mine, _theirs, _other = admin
    page = client.get("/admin/guard-check")
    assert 'href="/admin/guard-check?decide=1"' in page.text
    page = client.get("/admin/guard-check?decide=1")
    assert "Settle it · 0 of 20 answered" in page.text
    question = _question(page.text)
    assert 'name="decide" value="1"' in page.text
    saved = client.post("/admin/guard-check", data={**question, "verdict": "up", "decide": "1"},
                        follow_redirects=False)
    assert saved.headers["location"] == "/admin/guard-check?decide=1"
    stored = [item for item in db.get_annotations(mine) if guard_check.is_guard_check(item)]
    assert stored[0]["predicted"]["height_line"] == guard_check.HEIGHT_LINE
    after = client.get("/admin/guard-check?decide=1").text
    assert "Settle it · 1 of 20 answered" in after and _question(after) != question
    assert "hand height right 1</strong>" in after and "reading right 0</strong>" in after
