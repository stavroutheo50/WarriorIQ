"""One automatic second try when the PC reports a failed analysis (2026-12-05)."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import app.main as webapp
from app import state
from core.build_info import ANALYSIS_VERSION, analysis_fingerprint
from core.config import SETTINGS

HEADERS = {"Authorization": "Bearer test-worker-token"}


@pytest.fixture
def worker():
    previous = (SETTINGS.analysis_worker_mode, SETTINGS.worker_token)
    object.__setattr__(SETTINGS, "analysis_worker_mode", "remote")
    object.__setattr__(SETTINGS, "worker_token", "test-worker-token")
    client = TestClient(webapp.app)
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        uploads, outputs = root / "uploads", root / "outputs"
        uploads.mkdir()
        outputs.mkdir()
        with patch.object(state, "OUTPUTS", outputs), patch.object(webapp, "OUTPUTS", outputs), \
                patch.object(webapp, "UPLOADS", uploads):
            yield client, uploads
    client.close()
    object.__setattr__(SETTINGS, "analysis_worker_mode", previous[0])
    object.__setattr__(SETTINGS, "worker_token", previous[1])


def _queue(job_id, uploads):
    video = uploads / f"{job_id}.mp4"
    video.write_bytes(b"synthetic-video")
    state.create_job(job_id, {
        "owner_key": "guest:test", "status": "selecting", "video_path": str(video),
        "fighter_a_box": [1, 2, 30, 80], "fighter_b_box": [40, 2, 70, 80], "focus_fighter": "A",
        "fight_type": "competition", "ruleset": "K1", "round_count": 1, "round_duration_seconds": 120.0,
        "break_duration_seconds": 60.0, "start_seconds": 0.0, "end_seconds": 20.0, "persist_result": False,
        "usage_reserved": True,
    })
    state.prepare_job_run(job_id, {})


def _claim(client):
    claimed = client.post("/api/worker/claim", headers=HEADERS, json={
        "worker_id": "gpu-test", "analysis_version": ANALYSIS_VERSION,
        "analysis_fingerprint": analysis_fingerprint()})
    assert claimed.status_code == 200
    return claimed.json()["job"]["analysis_run_id"]


def _fail(client, job_id, run_id, code):
    return client.post(f"/api/worker/jobs/{job_id}/failed", headers=HEADERS,
                       json={"worker_id": "gpu-test", "analysis_run_id": run_id, "error_code": code})


def test_a_failure_is_retried_once_then_reported(worker):
    client, uploads = worker
    try:
        _queue("retry-job", uploads)
        first = _claim(client)
        answer = _fail(client, "retry-job", first, "RemoteWorkerError")
        assert answer.status_code == 200 and answer.json()["retried"] is True
        job = state.get_job("retry-job")
        assert job["status"] == "queued" and job["auto_retries"] == 1
        assert job["analysis_run_id"] != first and job["usage_reserved"] is True
        assert job["last_failure_code"] == "RemoteWorkerError"
        # The failed generation can no longer write to the job.
        stale = client.post("/api/worker/jobs/retry-job/progress", headers=HEADERS, json={
            "worker_id": "gpu-test", "analysis_run_id": first, "patch": {"percent": 50}})
        assert stale.status_code == 409
        second = _claim(client)
        assert second == job["analysis_run_id"]
        answer = _fail(client, "retry-job", second, "RemoteWorkerError")
        assert answer.status_code == 200 and "retried" not in answer.json()
        assert state.get_job("retry-job")["status"] == "error"
    finally:
        state.delete_job("retry-job")


@pytest.mark.parametrize("code", sorted(webapp.NO_RETRY_FAILURES))
def test_failures_that_would_only_repeat_are_not_retried(worker, code):
    client, uploads = worker
    try:
        _queue("no-retry-job", uploads)
        run_id = _claim(client)
        answer = _fail(client, "no-retry-job", run_id, code)
        assert answer.status_code == 200 and "retried" not in answer.json()
        assert state.get_job("no-retry-job")["status"] == "error"
    finally:
        state.delete_job("no-retry-job")
