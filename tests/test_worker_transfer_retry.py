"""Network hiccups between the PC and the website are retried (owner, 2026-11-30)."""

import pytest

import worker
from core.worker_client import RemoteWorkerError, WorkerRefused


def test_a_dropped_connection_is_tried_again():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RemoteWorkerError("Video download failed: ConnectionResetError")
        return "ok"

    assert worker._with_transfer_retries(flaky, "Video download", sleep=waits.append) == "ok"
    assert len(calls) == 3 and waits == list(worker.TRANSFER_RETRY_DELAYS)


def test_a_refusal_is_not_retried():
    for error in (RemoteWorkerError("Artifact upload returned HTTP 413: too large"), WorkerRefused("code differs", "version")):
        calls = []

        def refused(error=error):
            calls.append(1)
            raise error

        with pytest.raises(RemoteWorkerError):
            worker._with_transfer_retries(refused, "Result upload", sleep=lambda _: None)
        assert len(calls) == 1


def test_it_gives_up_after_the_last_try():
    calls = []

    def always():
        calls.append(1)
        raise RemoteWorkerError("Artifact upload failed: TimeoutError")

    with pytest.raises(RemoteWorkerError):
        worker._with_transfer_retries(always, "Result upload", sleep=lambda _: None)
    assert len(calls) == len(worker.TRANSFER_RETRY_DELAYS) + 1
