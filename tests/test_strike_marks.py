"""Strike marking: the admin taps every strike in their own fight (2026-12-06)."""

from __future__ import annotations

import gzip
import io
import json
import sys
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pytest

import app.main as web
from app import strike_marks
from browser_client import BrowserClient
from core import db
from core.auth import issue_session

ROOT = Path(__file__).resolve().parents[1]


def _tracking(path: Path) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for frame in range(100):
            record = {"source_frame": frame, "time_seconds": frame / 10, "round_number": 1}
            for side, x in (("A", 20), ("B", 100)):
                record[f"fighter_{side}"] = {"observation": {"box": [x, 10, x + 40, 80]}}
            handle.write(json.dumps(record) + "\n")
    return path


def _session(**overrides) -> dict:
    session = {"rate": 0.5, "covered": [2.0, 8.0], "unreadable": [[5.0, 6.0]],
               "marks": [{"t": 3.1, "fighter": "A", "family": "punch"}, {"t": 4.4, "fighter": "B", "family": "kick"}]}
    session.update(overrides)
    return session


def test_a_session_is_checked_before_it_is_kept(tmp_path):
    saved = strike_marks.add_session(tmp_path, _session(), None)
    assert saved["covered"] == [2.0, 8.0] and [m["fighter"] for m in saved["marks"]] == ["A", "B"]
    for bad in (_session(rate=3), _session(covered=[2.0, 2.5]), _session(covered=[-1, 5]),
                _session(marks=[{"t": 3, "fighter": "C", "family": "punch"}]),
                _session(marks=[{"t": 3, "fighter": "A", "family": "elbow"}]),
                _session(marks=[{"t": 20, "fighter": "A", "family": "punch"}]),
                _session(marks=[{"t": "x", "fighter": "A", "family": "punch"}])):
        with pytest.raises(strike_marks.MarkError):
            strike_marks.add_session(tmp_path, bad, None)
    assert strike_marks.summary(tmp_path) == {"sessions": 1, "marks": 2, "watched_seconds": 5.0}
    assert strike_marks.delete_session(tmp_path, 0) and not strike_marks.delete_session(tmp_path, 0)


def test_the_export_is_what_the_strike_benchmark_reads(tmp_path):
    _tracking(tmp_path / "tracking.jsonl")
    strike_marks.add_session(tmp_path, _session(), None)
    archive = zipfile.ZipFile(io.BytesIO(strike_marks.export_zip(tmp_path, "job1", "K1")))
    folder = "own_fights/job1_1/"
    assert set(archive.namelist()) == {folder + name for name in
                                       ("strikes.json", "strikes.human.json", "track.jsonl.gz", "source.json")}
    key = json.loads(archive.read(folder + "strikes.human.json"))
    # Each tap moved back for reaction time at the speed it was made (0.2 s x 0.5).
    assert [s["t"] for s in key["strikes"]] == [3.0, 4.3] and key["strikes"][0]["tapped_at"] == 3.1
    assert key["covered"] == [2.0, 8.0] and key["unreadable"] == [[5.0, 6.0]]
    assert json.loads(archive.read(folder + "source.json"))["ruleset"] == "K1"
    assert gzip.decompress(archive.read(folder + "track.jsonl.gz")) == (tmp_path / "tracking.jsonl").read_bytes()

    sys.path.insert(0, str(ROOT))
    from tools.benchmark_dense_strikes import score
    result = score([], key)
    assert (result["labelled"], result["missed"], result["watched_seconds"]) == (2, 2, 5.0)


@pytest.fixture
def admin(tmp_path, monkeypatch):
    account = db.create_account(f"marks-admin-{uuid.uuid4().hex[:8]}@example.test", "x")
    other = db.create_account(f"marks-other-{uuid.uuid4().hex[:8]}@example.test", "x")
    video = tmp_path / "fight.mp4"
    video.write_bytes(b"video")
    _tracking(tmp_path / "tracking.jsonl")
    mine, theirs = f"sm{uuid.uuid4().hex[:8]}", f"so{uuid.uuid4().hex[:8]}"
    db.save_fight(mine, int(account["profile_id"]), "mine.mp4", str(video), "", "sparring", "K1", "A", {})
    db.save_fight(theirs, int(other["profile_id"]), "theirs.mp4", str(video), "", "sparring", "K1", "A", {})
    monkeypatch.setattr(web, "completed_artifact_directory", lambda job_id, job=None: tmp_path)
    monkeypatch.setattr(web, "read_frame", lambda path, frame: np.zeros((90, 160, 3), dtype=np.uint8))
    previous = web.SETTINGS.admin_emails
    object.__setattr__(web.SETTINGS, "admin_emails", (account["email"].lower(),))
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(account["id"]))
    try:
        yield client, mine, theirs, other, tmp_path
    finally:
        object.__setattr__(web.SETTINGS, "admin_emails", previous)
        client.close()


def test_the_admin_marks_saves_and_downloads_their_own_fight(admin):
    client, mine, theirs, _other, folder = admin
    listing = client.get("/admin/strike-marks")
    assert listing.status_code == 200 and f"/admin/strike-marks/{mine}" in listing.text and theirs not in listing.text
    page = client.get(f"/admin/strike-marks/{mine}")
    assert page.status_code == 200 and f'src="/media/{mine}"' in page.text and "Start marking" in page.text
    still = client.get(f"/admin/strike-marks/{mine}/who.jpg")
    assert still.status_code == 200 and still.headers["content-type"] == "image/jpeg"
    assert client.get(f"/admin/strike-marks/{mine}/export.zip").status_code == 404     # nothing marked yet
    saved = client.post(f"/admin/strike-marks/{mine}", json=_session())
    assert saved.status_code == 200 and saved.json() == {"saved": True, "marks": 2}
    assert json.loads((folder / strike_marks.FILE).read_text())["sessions"][0]["covered"] == [2.0, 8.0]
    assert client.post(f"/admin/strike-marks/{mine}", json=_session(rate=7)).status_code == 400
    assert "2 strikes marked" in client.get(f"/admin/strike-marks/{mine}").text
    download = client.get(f"/admin/strike-marks/{mine}/export.zip")
    assert download.status_code == 200 and download.headers["content-type"] == "application/zip"
    assert client.post(f"/admin/strike-marks/{mine}/delete", data={"session": "0"}, follow_redirects=False).status_code == 303
    assert strike_marks.summary(folder)["sessions"] == 0
    assert 'href="/admin/strike-marks"' in client.get("/admin").text


def test_only_admins_and_only_their_own_fights(admin):
    client, _mine, theirs, other, _folder = admin
    for path in ("", "/who.jpg", "/export.zip", "/track.zip"):
        assert client.get(f"/admin/strike-marks/{theirs}{path}").status_code == 404
    assert client.post(f"/admin/strike-marks/{theirs}", json=_session()).status_code == 404
    stranger = BrowserClient(web.app)
    stranger.cookies.set(web.SESSION_COOKIE, issue_session(other["id"]))
    assert stranger.get("/admin/strike-marks").status_code == 404
    assert stranger.get(f"/admin/strike-marks/{theirs}").status_code == 404
    stranger.close()


def test_an_unmarked_fight_track_downloads_with_its_video_name(admin):
    """2026-12-22: the PC deletes its copy of a track once the website has it."""
    import io
    import zipfile

    client, mine, _theirs, _other, folder = admin
    assert f"/admin/strike-marks/{mine}/track.zip" in client.get("/admin/strike-marks").text
    download = client.get(f"/admin/strike-marks/{mine}/track.zip")
    assert download.status_code == 200 and f"strike-track-{mine}.zip" in download.headers["content-disposition"]
    archive = zipfile.ZipFile(io.BytesIO(download.content))
    assert set(archive.namelist()) == {f"own_fights/{mine}/track.jsonl.gz", f"own_fights/{mine}/source.json"}
    assert gzip.decompress(archive.read(f"own_fights/{mine}/track.jsonl.gz")) == (folder / "tracking.jsonl").read_bytes()
    source = json.loads(archive.read(f"own_fights/{mine}/source.json"))
    assert source["video"] == "mine.mp4" and source["ruleset"] == "K1"
