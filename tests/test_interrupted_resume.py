"""An analysis the PC stopped mid-way starts again by itself, once (owner, 2026-12-11)."""

import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import admin_overview, state
from app import main as webapp


def _interrupted(job_id, **extra):
    state.create_job(job_id, {"owner_key": "guest:t", "status": "interrupted", "video_path": "fight.mp4",
                              "fighter_a_box": [1, 2, 30, 40], "fighter_b_box": [50, 2, 90, 40], **extra})


def test_an_interrupted_fight_is_queued_again_once_with_its_fighters():
    with TemporaryDirectory() as temporary, patch.object(state, "OUTPUTS", Path(temporary)):
        _interrupted("cut-job")
        run_id = state.resume_interrupted_job("cut-job", {"message": "again"})
        job = state.get_job("cut-job")
        assert run_id and job["status"] == "queued" and job["analysis_run_id"] == run_id
        assert job["fighter_a_box"] == [1, 2, 30, 40] and job["auto_resumes"] == 1
        # Interrupted a second time: it waits for its owner, as before.
        state.update_job("cut-job", {"status": "interrupted"})
        assert state.resume_interrupted_job("cut-job", {}) is None
        assert state.get_job("cut-job")["status"] == "interrupted"


def test_only_interrupted_recent_fights_with_saved_fighters_are_resumed():
    with TemporaryDirectory() as temporary, patch.object(state, "OUTPUTS", Path(temporary)):
        _interrupted("no-b", fighter_b_box=None)
        _interrupted("solo", fighter_b_box=None, solo=True)
        _interrupted("old")
        state.update_job("old", {"updated_at_epoch": time.time() - 8 * 86400})
        state.create_job("done", {"owner_key": "guest:t", "status": "complete"})
        assert state.resume_interrupted_job("no-b", {}) is None
        assert state.resume_interrupted_job("solo", {}) is not None
        assert state._read_session("old")["status"] == "interrupted"
        assert state.resume_interrupted_job("done", {}) is None


def test_the_sweep_resumes_only_while_the_analysis_pc_is_connected():
    with TemporaryDirectory() as temporary, patch.object(state, "OUTPUTS", Path(temporary)), \
            patch.object(webapp, "list_jobs", state.list_jobs), \
            patch.object(webapp, "_wake_analysis_worker") as wake, \
            patch.object(webapp, "recent_worker_refusal", return_value=None):
        previous = webapp.SETTINGS.analysis_worker_mode
        object.__setattr__(webapp.SETTINGS, "analysis_worker_mode", "external")
        try:
            _sweep()
        finally:
            object.__setattr__(webapp.SETTINGS, "analysis_worker_mode", previous)
        wake.assert_called_once_with("swept")


def _sweep():
    _interrupted("swept")
    with patch.object(webapp, "_worker_connected", return_value=False):
        assert webapp._resume_interrupted_analyses() == 0
    assert state.get_job("swept")["status"] == "interrupted"
    with patch.object(webapp, "_worker_connected", return_value=True):
        assert webapp._resume_interrupted_analyses() == 1
    assert state.get_job("swept")["status"] == "queued"


def test_the_admin_lists_fights_that_waited_and_how_they_ended():
    now = datetime(2026, 12, 11, 12, tzinfo=timezone.utc)
    t = now.timestamp()
    jobs = [
        ("waited-done", {"status": "complete", "owner_key": "guest:x", "queued_at_epoch": t - 50 * 3600,
                         "worker_started_at_epoch": t - 2 * 3600}),
        ("waited-cut", {"status": "interrupted", "owner_key": "guest:x", "queued_at_epoch": t - 30 * 3600,
                        "worker_started_at_epoch": t - 3 * 3600}),
        ("still-waiting", {"status": "queued", "owner_key": "guest:x", "queued_at_epoch": t - 5 * 3600}),
        ("quick", {"status": "complete", "owner_key": "guest:x", "queued_at_epoch": t - 3600,
                   "worker_started_at_epoch": t - 3590}),
        ("last-month", {"status": "complete", "owner_key": "guest:x", "queued_at_epoch": t - 20 * 86400,
                        "worker_started_at_epoch": t - 18 * 86400}),
    ]
    rows = admin_overview.long_waits(jobs, now=now)
    assert [r["job_id"] for r in rows] == ["waited-done", "waited-cut", "still-waiting"]
    assert [r["waited_hours"] for r in rows] == [48.0, 27.0, 5.0]
    assert [r["bad"] for r in rows] == [False, True, False] and rows[1]["outcome"] == "Stopped"
