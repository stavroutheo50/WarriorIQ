from __future__ import annotations

import argparse
import os
import hashlib
import logging
import shutil
import socket
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

import contextlib
import ctypes
import sys

ANALYSIS_REQUIREMENTS = ("dotenv", "numpy", "cv2", "torch", "ultralytics")


def _missing_requirements() -> list[str]:
    """Which analysis dependencies this interpreter lacks.

    Asked before the imports that would need them, and before claiming
    anything. A worker that cannot import the models can still poll, claim a
    job and fail it, and - now that there is a single-worker lock - can hold
    that lock against the one interpreter that could have done the work.

    Seen on the machine that runs this: worker.py was being launched with a
    Python that had none of torch, OpenCV or ultralytics. It died on the first
    third-party import with a bare traceback, over and over, which reads as a
    broken worker rather than as the wrong Python.

    **That Python is usually not a stranger.** On this machine `.venv` was
    created from an interpreter under `.cache/codex-runtimes/`, so that path
    *is* the venv's own base - `pyvenv.cfg` names it as `home`. A child process
    spawned from a venv worker can appear under the base interpreter while
    still having the venv's packages on its path, and it will pass this check
    correctly. Do not go killing worker processes because their executable is
    not literally `.venv/Scripts/python.exe`; check `pyvenv.cfg` first, and
    check whether the process is a child of the real worker.
    """
    import importlib.util

    return [name for name in ANALYSIS_REQUIREMENTS
            if importlib.util.find_spec(name) is None]


if __name__ == "__main__":
    _lacking = _missing_requirements()
    if _lacking:
        print("\n".join([
            "This Python cannot run the WarriorIQ analysis.",
            "  missing:     " + ", ".join(_lacking),
            "  interpreter: " + sys.executable,
            "",
            "Start the worker with the project's own environment instead:",
            "    .venv/Scripts/python.exe worker.py     (or start-worker.bat)",
            "",
            "If that path looks like the venv's own base interpreter, check",
            ".venv/pyvenv.cfg - `home` names it - and check whether this is a",
            "child of a running worker before assuming it is a stray.",
        ]), file=sys.stderr)
        raise SystemExit(2)

from dotenv import load_dotenv

load_dotenv()

from app.state import (
    AnalysisRunLost, analysis_run_directory, persist_completed_job,
    finalize_job_from_worker, claim_next_job, get_job, record_worker_heartbeat,
    update_job, update_job_for_worker,
)
from core.config import OUTPUTS, SETTINGS
from core.db import record_analysis_failure, release_analysis
from core.types import AnalysisRequest
from core.worker_client import RemoteWorkerClient, RemoteWorkerError, WorkerRefused, retry_heartbeat


LOGGER = logging.getLogger("warrioriq.worker")


def _request_from_job(job_id: str, job: dict) -> AnalysisRequest:
    return AnalysisRequest(
        video_path=job["video_path"],
        fighter_a_box=list(job["fighter_a_box"]),
        # Empty for a solo session, which follows one person.
        fighter_b_box=list(job.get("fighter_b_box") or []),
        solo=bool(job.get("solo")),
        original_name=job.get("original_name"),
        analysis_target="BOTH",
        focus_fighter=job.get("focus_fighter") or "A",
        fight_type=job["fight_type"],
        ruleset=job["ruleset"],
        # The whole video unless a later start was asked for; the fighter
        # boxes belong to selection_seconds. An older server sends only
        # start_seconds, which was the selection frame.
        start_seconds=float(job.get("requested_start_seconds", 0.0) or 0.0),
        selection_seconds=float(job.get("selection_seconds", job.get("start_seconds", 0.0)) or 0.0),
        round_count=int(job.get("round_count", 1)),
        round_duration_seconds=float(job.get("round_duration_seconds", 120.0)),
        break_duration_seconds=float(job.get("break_duration_seconds", 60.0)),
        selected_rounds=job.get("selected_rounds"),
        end_seconds=job.get("end_seconds"),
        job_id=job_id,
        profile_id=int(job.get("profile_id", 0)),
        persist_result=False,
        output_dir=str(analysis_run_directory(job_id, str(job["analysis_run_id"]))) if job.get("analysis_run_id") else None,
        openai_identity_recovery=bool(job.get("openai_identity_recovery") and job.get("external_ai_opted_in")),
        fighter_id=job.get("fighter_id"),
        rotate_clockwise=int(job.get("rotate_clockwise") or 0),
        # Sent by the server for a remote worker; read from the job's own
        # orientation record by a local one (app.main._job_still_sideways).
        sideways=bool(job["sideways"] if "sideways" in job else (job.get("orientation") or {}).get(
            "sideways", bool((job.get("orientation") or {}).get("warning")) and not job.get("rotate_clockwise"))),
        identity_anchors=list(job.get("identity_anchors") or []) or None,
    )


def run_claimed_job(worker_id: str, job_id: str, job: dict) -> None:
    from core.analyzer import analyze

    analysis_run_id = str(job.get("analysis_run_id") or "")

    def progress(patch: dict) -> None:
        if not update_job_for_worker(job_id, worker_id, analysis_run_id, patch):
            raise AnalysisRunLost(f"Analysis run {analysis_run_id} no longer owns {job_id}")
        record_worker_heartbeat(worker_id, job_id)

    try:
        report = analyze(_request_from_job(job_id, job), progress)
        output_dir = analysis_run_directory(job_id, analysis_run_id)
        artifacts = {name: output_dir / name for name in ("tracking.jsonl", "events.json", "report.html") if (output_dir / name).is_file()}
        if not finalize_job_from_worker(job_id, worker_id, analysis_run_id, report, artifacts):
            LOGGER.warning("Analysis completion discarded for superseded job %s", job_id)
            return
        persist_completed_job(job_id, analysis_run_id)
    except AnalysisRunLost:
        LOGGER.warning("Analysis worker lost ownership of job %s; stale output was discarded", job_id)
    except Exception as exc:
        current = get_job(job_id) or job
        still_owns_run = current.get("analysis_run_id") == analysis_run_id
        if still_owns_run and current.get("usage_reserved") and current.get("account_id"):
            release_analysis(int(current["account_id"]), job_id)
            update_job(job_id, {"usage_reserved": False})
        LOGGER.exception("Analysis job %s failed", job_id, exc_info=exc)
        # The log is not a queue: it rotates, and it needs shell access to
        # read. Keep the reason where it can be listed and reviewed.
        try:
            record_analysis_failure(
                job_id, type(exc).__name__, detail=str(exc)[:500],
                account_id=int(current["account_id"]) if current.get("account_id") else None)
        except Exception:                       # noqa: BLE001
            LOGGER.warning("Could not record the failure of job %s", job_id)
        if still_owns_run:
            update_job(job_id, {
                "status": "error",
                "message": (
                    "The analysis machine could not decode this video's format, so nothing was analysed. "
                    "Your upload and fighter selections are preserved; exporting the video as MP4 (H.264) "
                    "and uploading that copy will work."
                    if type(exc).__name__ == "UnreadableVideo" else
                    "WarriorIQ could not finish this analysis. Your upload and fighter selections are "
                    "preserved so you can try again."),
                "worker_lease_expires_epoch": None,
            })


def _start_idle_pose_warmup() -> threading.Thread:
    """Warm the models without pausing worker heartbeats.

    Only the joint refiner was warmed here. The pose detector was loaded and
    run for the first time inside the first job, and SAM2 was built inside
    every job (QA, 2026-10-07, item 26). Each step is independent: one failing
    leaves the others warm and the analysis loads what is missing on demand.
    """
    def prepare() -> None:
        try:
            from core.rtm_pose import warmup

            warmup()
        except Exception:  # noqa: BLE001 - idle preparation must not kill the worker
            LOGGER.exception("Idle pose warmup failed; analysis will initialize the model on demand")
        try:
            import numpy as np

            from core.analyzer import get_pose_tracker

            started = time.perf_counter()
            get_pose_tracker().warmup(np.zeros((640, 640, 3), dtype=np.uint8))
            LOGGER.info("pose_detector_warmup_complete seconds=%.2f", time.perf_counter() - started)
        except Exception:  # noqa: BLE001
            LOGGER.exception("Idle pose detector warmup failed; analysis will load it on demand")
        try:
            from core.analyzer import get_pose_tracker

            started = time.perf_counter()
            get_pose_tracker().warm_focus()
            LOGGER.info("focus_model_warmup_complete seconds=%.2f", time.perf_counter() - started)
        except Exception:  # noqa: BLE001
            LOGGER.exception("Idle missing-fighter search warmup failed; analysis will load it on demand")
        try:
            from core.sam_recovery import preload

            preload()
        except Exception:  # noqa: BLE001
            LOGGER.exception("Idle SAM2 preload failed; analysis will build it on demand")

    thread = threading.Thread(target=prepare, name="warrioriq-pose-warmup", daemon=True)
    thread.start()
    return thread


@contextlib.contextmanager
def _keep_machine_awake():
    """Stop Windows sleeping mid-analysis, and only mid-analysis.

    A worker that runs all the time must not also keep the machine awake all
    the time - the whole design depends on the PC sleeping between fights and
    being woken by a magic packet. So the hold is taken when a job starts and
    released the moment it finishes: the analysis can never be suspended
    halfway, and an idle worker never blocks sleep.

    Sleeping does not kill the process. The worker is suspended with the
    machine and resumes polling the instant it wakes, which is why a queued
    fight starts seconds after the wake rather than waiting for a timer.
    """
    if sys.platform != "win32":
        yield
        return
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception:
        LOGGER.debug("Could not take a sleep hold; continuing without one")
        yield
        return
    try:
        yield
    finally:
        try:
            kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        except Exception:
            LOGGER.debug("Could not release the sleep hold")


def run_worker(*, once: bool = False) -> int:
    worker_id = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
    if SETTINGS.worker_remote_url:
        if not SETTINGS.worker_token:
            LOGGER.error("WARRIORIQ_WORKER_TOKEN is required with WARRIORIQ_WORKER_REMOTE_URL")
            return 2
        return run_remote_worker(worker_id, once=once)
    idle_warmup: threading.Thread | None = None
    while True:
        # Says "still here" to the single-worker lock as well as to the queue.
        refresh_worker_lock()
        record_worker_heartbeat(worker_id)
        if idle_warmup is not None and idle_warmup.is_alive():
            time.sleep(SETTINGS.worker_poll_seconds)
            continue
        claimed = claim_next_job(worker_id)
        if claimed:
            job_id, job = claimed
            record_worker_heartbeat(worker_id, job_id)
            run_claimed_job(worker_id, job_id, job)
            record_worker_heartbeat(worker_id)
        elif once:
            return 0
        else:
            if idle_warmup is None:
                # Pay the first inference cost only after an empty poll, never
                # before the worker can claim a job already in the queue.
                idle_warmup = _start_idle_pose_warmup()
            time.sleep(SETTINGS.worker_poll_seconds)


def _remote_request(job: dict, video_path: Path) -> AnalysisRequest:
    payload = dict(job)
    payload.update({
        "video_path": str(video_path),
        "original_name": "Fight video",
        "profile_id": 0,
        "persist_result": False,
    })
    return _request_from_job(str(job["job_id"]), payload)


def _worker_result_archive(job_id: str, destination: Path, analysis_run_id: str | None = None) -> None:
    job_dir = analysis_run_directory(job_id, analysis_run_id) if analysis_run_id else OUTPUTS / job_id
    required = (job_dir / "report.json", job_dir / "tracking.jsonl")
    if any(not path.is_file() for path in required):
        raise RuntimeError("Analysis completed without the report or skeleton tracking artifact")
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for name in ("report.json", "tracking.jsonl", "events.json"):
            path = job_dir / name
            if path.is_file():
                bundle.write(path, arcname=name)


def _keep_remote_lease(
    client: RemoteWorkerClient,
    job_id: str,
    analysis_run_id: str,
    stop: threading.Event,
    ownership_lost: threading.Event,
) -> None:
    """Renew ownership while downloads or model startup have no progress events."""
    interval = max(10.0, min(30.0, SETTINGS.worker_lease_seconds / 3.0))
    while not stop.wait(interval):
        try:
            client.progress(job_id, analysis_run_id, {})
        except AnalysisRunLost:
            ownership_lost.set()
            return
        except RemoteWorkerError as exc:
            # A brief network problem should not stop local inference. The next
            # heartbeat or normal progress update can still renew the lease.
            LOGGER.warning("Remote lease renewal failed for job %s: %s", job_id, exc)


class _ProgressSender:
    """Sends the analysis's progress to the web app from a thread of its own.

    The frame pass reports progress every 40 frames, and used to wait for the
    web app's answer each time. The shared host answers in one to several
    seconds (core/worker_client.py WORKER_HTTP_TIMEOUT_SECONDS), so on the
    owner's RTX 5060 the analysis stood still for it: 0.026 s of every
    analysed frame went to no named step, a quarter of the frame pass
    (analysis_stage_seconds, 2026-10-21, a 197 s fight analysed in 182 s).

    The analysis now hands each update over and carries on. Updates that pile
    up while one is being sent are merged, newest value of each field winning
    - the web app applies them the same way (app.state.update_job_for_worker),
    so the page shows what it would have, a little less often on a slow host.
    A lost run is still noticed: the next update raises AnalysisRunLost. A
    failed send is logged and the next one tried, as the lease keeper does;
    it no longer stops the analysis.
    """

    def __init__(self, client: RemoteWorkerClient, job_id: str, analysis_run_id: str,
                 ownership_lost: threading.Event):
        self._client, self._job_id, self._run_id = client, job_id, analysis_run_id
        self._ownership_lost = ownership_lost
        self._condition = threading.Condition()
        self._pending: dict | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=f"warrioriq-progress-{job_id}", daemon=True)
        self._thread.start()

    def __call__(self, patch: dict) -> None:
        if self._ownership_lost.is_set():
            raise AnalysisRunLost(f"Analysis run {self._run_id} no longer owns {self._job_id}")
        with self._condition:
            self._pending = {**(self._pending or {}), **patch}
            self._condition.notify()

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._pending is None:
                    return
                patch, self._pending = self._pending, None
            try:
                self._client.progress(self._job_id, self._run_id, patch)
            except AnalysisRunLost:
                self._ownership_lost.set()
            except RemoteWorkerError as exc:
                LOGGER.warning("Progress update failed for job %s: %s", self._job_id, exc)

    def close(self, timeout: float) -> None:
        """Send what is waiting, for up to `timeout` seconds, then stop."""
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join(timeout)


# A network hiccup between this PC and the website failed the whole analysis:
# one dropped connection while downloading the video or sending the finished
# report back, and the person saw "RemoteWorkerError" (owner, 2026-11-30).
# Both are now tried again after a short wait. A refusal (HTTP 4xx, or the run
# no longer being this worker's) is never retried: it will not change.
TRANSFER_RETRY_DELAYS = (5.0, 20.0)


def _with_transfer_retries(action, what: str, sleep=time.sleep):
    for attempt, delay in enumerate((*TRANSFER_RETRY_DELAYS, None), start=1):
        try:
            return action()
        except WorkerRefused:
            raise
        except RemoteWorkerError as exc:
            if delay is None or "HTTP 4" in str(exc):
                raise
            LOGGER.warning("%s failed (attempt %d), retrying in %.0fs: %s", what, attempt, delay, exc)
            sleep(delay)


def run_remote_claimed_job(client: RemoteWorkerClient, job: dict) -> None:
    from core.analyzer import analyze

    job_id = str(job["job_id"])
    analysis_run_id = str(job["analysis_run_id"])
    output_dir = analysis_run_directory(job_id, analysis_run_id)
    stop_keepalive = threading.Event()
    ownership_lost = threading.Event()
    keepalive = threading.Thread(
        target=_keep_remote_lease,
        args=(client, job_id, analysis_run_id, stop_keepalive, ownership_lost),
        name=f"warrioriq-lease-{job_id}",
        daemon=True,
    )
    keepalive.start()
    try:
        with tempfile.TemporaryDirectory(prefix=f"warrioriq-{job_id}-") as temporary:
            video_path = Path(temporary) / f"fight{job.get('video_extension') or '.mp4'}"
            archive_path = Path(temporary) / "worker-result.zip"
            _with_transfer_retries(lambda: client.download_video(job, video_path), "Video download")
            if ownership_lost.is_set():
                raise AnalysisRunLost(f"Analysis run {analysis_run_id} no longer owns {job_id}")
            if not output_dir.resolve().is_relative_to(OUTPUTS.resolve()):
                raise RuntimeError("Unsafe worker output path")

            progress = _ProgressSender(client, job_id, analysis_run_id, ownership_lost)
            try:
                analyze(_remote_request(job, video_path), progress)
            finally:
                # The last update goes before the result; a late one is
                # refused by the web app once the run is no longer running.
                progress.close(timeout=30.0)
            if ownership_lost.is_set():
                raise AnalysisRunLost(f"Analysis run {analysis_run_id} no longer owns {job_id}")
            _worker_result_archive(job_id, archive_path, analysis_run_id)
            _with_transfer_retries(lambda: client.complete(job_id, analysis_run_id, archive_path), "Result upload")
    except AnalysisRunLost:
        LOGGER.warning("Remote worker lost ownership of job %s; output was discarded", job_id)
    except Exception as exc:
        LOGGER.exception("Remote analysis job %s failed", job_id, exc_info=exc)
        try:
            client.failed(job_id, analysis_run_id, type(exc).__name__)
        except (AnalysisRunLost, RemoteWorkerError):
            LOGGER.warning("Could not report remote failure for job %s", job_id)
    finally:
        stop_keepalive.set()
        keepalive.join(timeout=2.0)
        if output_dir.resolve().is_relative_to(OUTPUTS.resolve()):
            shutil.rmtree(output_dir, ignore_errors=True)


# Distinct from a crash, so a supervisor can tell a planned restart apart
# from a failing worker if it ever wants to.
EXIT_CODE_CHANGED = 75


def _source_fingerprint() -> str:
    """A fingerprint of the code this worker is running.

    The analysis runs here, on the GPU machine, not on the web server. So
    deploying the website changes nothing about how a fight is analysed, and a
    worker started before a fix keeps running the old code with no sign that it
    is doing so. One worker ran for five hours across fourteen commits - every
    analysis fix of the day sat on disk, loaded by nothing, while the fights it
    was supposed to fix came back unchanged.
    """
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("core/*.py")) + [root / "worker.py"]:
        try:
            stat = path.stat()
        except OSError:
            continue
        digest.update(path.name.encode())
        digest.update(str(stat.st_mtime_ns).encode())
        digest.update(str(stat.st_size).encode())
    return digest.hexdigest()[:12]


def _code_changed_since(fingerprint: str) -> bool:
    return _source_fingerprint() != fingerprint


LOCK_STALE_SECONDS = 90

# Declining because a healthy worker is already running is not a failure, and
# the supervisor has to be able to tell the difference. deploy/run-worker.ps1
# treats a crash with an escalating back-off, up to five minutes; applied to
# this case it retried forever, logged an ERROR every time, and left the queue
# up to five minutes from being picked up if the other worker ever stopped.
EXIT_ANOTHER_WORKER_IS_RUNNING = 3


# 2026-10-14: another program on the worker PC (an AI coding app) kept
# launching worker.py with its own Python. That copy took the single-worker
# lock, so every proper start said "another worker holds the lock" and the
# queued fight never started. On a machine set up with the project's .venv,
# only that Python may run the worker.
EXIT_WRONG_PYTHON = 4


def _foreign_python(windows: bool = os.name == "nt") -> str | None:
    """Why this interpreter may not run the worker, or None when it may."""
    venv = Path(__file__).resolve().parent / ".venv"
    if not windows or not venv.is_dir():
        return None
    if Path(sys.prefix).resolve() == venv.resolve():
        return None
    return (f"This worker was started with {sys.executable}, not the project's Python in {venv}. "
            "It would hold the worker lock without being able to analyse fights, so it is not starting. "
            "Start the worker with start-worker.bat.")


def _lock_path() -> Path:
    return Path(__file__).resolve().parent / "worker.lock"


def _read_lock() -> "tuple[int, float] | None":
    """Who holds the lock and when they last said so, or None if nobody does.

    None has to mean "nobody holds this", because that is what the caller
    does with it: start a second analysis. So a read that merely arrived at
    an awkward moment must not answer None.

    `refresh_worker_lock` swaps the file by rename, which is atomic - but on
    Windows, where the worker actually runs, a reader that opens the file
    during the swap gets a sharing violation rather than either version.
    Measured while one thread refreshed in a loop: 729 of 10340 reads raised
    PermissionError. So a failed read is retried briefly, and only a lock
    that is still unreadable after that is reported as absent.
    """
    for attempt in range(3):
        try:
            parts = _lock_path().read_text(encoding="utf-8").split()
            return int(parts[0]), float(parts[1])
        except (OSError, ValueError, IndexError):
            # A file that is genuinely missing fails the same way, so this
            # costs a few milliseconds on the honest "no worker" path. That
            # path already ends in starting an analysis, which takes minutes.
            if attempt < 2:
                time.sleep(0.02)
    return None


def refresh_worker_lock() -> None:
    """Say the holder is still here, without ever saying nobody is.

    `write_text` opens the file with "w", which truncates it to nothing and
    only then writes. A reader landing in that window gets an empty file, and
    `_read_lock` turns an empty file into None - which is exactly how a
    starting worker concludes that no one holds the lock and begins a second
    analysis on the same 8 GB card. That is the failure the heartbeat exists
    to prevent, reintroduced by the heartbeat's own write.

    Measured: with one thread refreshing and another reading, 905 of 1792
    reads saw the lock as absent. The window is microseconds and production
    beats once every thirty seconds, so the chance of landing in it is small -
    but it is the kind of small that eventually happens on a loaded machine,
    and the cost is two analyses at once.

    Written beside the lock and moved onto it instead. `os.replace` is atomic
    on POSIX and on Windows, so a reader sees the old line or the new one and
    never a half of either. The temporary name carries the pid, so two
    processes refreshing at once cannot collide on it.
    """
    path = _lock_path()
    temporary = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        temporary.write_text(f"{os.getpid()} {time.time():.0f}", encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass


# A third of the staleness limit, so two beats can be missed before anyone
# concludes this worker is gone.
LOCK_HEARTBEAT_SECONDS = LOCK_STALE_SECONDS / 3.0
_heartbeat_started = False


def start_lock_heartbeat() -> None:
    """Keep the lock warm from a thread, not from the poll loop.

    This was the poll loop's job, and the poll loop is the one place that
    cannot do it. `run_claimed_job` runs the entire analysis inside a single
    iteration, and an analysis takes minutes - so between claiming a job and
    finishing it, nothing wrote the lock. After ninety seconds a working
    worker read as a dead one, and the next worker to start would announce
    "taking over the worker lock" and begin a second analysis on the same 8 GB
    card. That is the exact failure the lock was built to prevent, and it fired
    on every job longer than a minute and a half, which is all of them.

    A thread makes the heartbeat mean what `_claim_sole_worker` already says it
    means: this process is alive. Not "this process is between jobs".

    Daemon, so it never holds the process open - a worker exiting to pick up
    new code (EXIT_CODE_CHANGED) must still exit promptly, and a lock left
    behind by a process that has genuinely gone goes stale on its own.
    """
    global _heartbeat_started
    if _heartbeat_started:
        return
    _heartbeat_started = True

    def beat() -> None:
        while True:
            time.sleep(LOCK_HEARTBEAT_SECONDS)
            refresh_worker_lock()

    threading.Thread(target=beat, name="warrioriq-lock-heartbeat", daemon=True).start()


def _claim_sole_worker() -> bool:
    """Refuse to start if a live worker on this machine already holds the lock.

    The analysis is not safe to run many times over: every worker polls the
    same queue and loads its own copy of the models onto one 8 GB card. Two of
    them race for jobs; forty make the machine useless, which is exactly what a
    re-exec bug produced here once.

    The claim is a heartbeat, not a process id, because a process id alone is
    not enough on this machine. Something outside the project was launching
    worker.py with an unrelated Python that could not import the models; it
    took the lock and would not let go of it. A holder that stops refreshing -
    because it crashed, was killed, or never got as far as working - loses the
    lock after LOCK_STALE_SECONDS and the next capable worker takes it. That
    needs no knowledge of who the other process is, which is the only thing
    that reliably works here.
    """
    held = _read_lock()
    if held:
        pid, beat = held
        age = time.time() - beat
        if pid != os.getpid() and age < LOCK_STALE_SECONDS and _worker_is_alive(pid):
            LOGGER.error(
                "Another WarriorIQ worker holds the lock (process %s, last seen "
                "%.0fs ago). Not starting a second one: they would race for the "
                "same jobs and share one GPU.", pid, age)
            return False
        if pid != os.getpid():
            LOGGER.warning(
                "Taking over the worker lock from process %s (last seen %.0fs ago).",
                pid, age)
    refresh_worker_lock()
    start_lock_heartbeat()
    return True


def _worker_is_alive(pid: int) -> bool:
    """Is this process id a live Python process, rather than a recycled number?"""
    try:
        import subprocess

        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=10,
        ).stdout if os.name == "nt" else ""
        if os.name == "nt":
            return "python" in out.lower()
        os.kill(pid, 0)
        return True
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


# How long a refused worker waits before fetching the website's code again,
# when the last fetch did not end the refusal.
CODE_SYNC_RETRY_SECONDS = 600


def _sync_analysis_code(client: RemoteWorkerClient, root: Path | None = None) -> bool:
    """Make this worker's core/ exactly the web app's, after the web app refused it.

    2026-10-19: every website deploy that touched core/ paused every analysis
    ("Analysis is paused for an update") until update-worker was run on this
    PC - and it was run late, in another folder, or from another commit. The
    web app serves the code it compares against, so a refused worker installs
    that, keeps its old core/*.py in core_previous, and exits between jobs (the
    check at the top of the loop) so its launcher starts it on the new code.
    The download is checked against the web app's fingerprint before a file is
    written. WARRIORIQ_WORKER_AUTO_UPDATE=0 turns this off.
    """
    if os.getenv("WARRIORIQ_WORKER_AUTO_UPDATE", "1").strip() == "0":
        return False
    root = root or Path(__file__).resolve().parent
    served = client.analysis_code()
    files = served.get("files") or {}
    if not files or not all(isinstance(text, str) and name.endswith(".py") and name[:-3].isidentifier()
                            for name, text in files.items()):
        LOGGER.error("The web app sent no usable analysis code; core/ left as it is")
        return False
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(files[name].encode("utf-8").replace(b"\r\n", b"\n") + b"\0")
    if digest.hexdigest()[:16] != served.get("fingerprint"):
        LOGGER.error("The analysis code download does not match the web app's fingerprint; core/ left as it is")
        return False
    core, previous = root / "core", root / "core_previous"
    shutil.rmtree(previous, ignore_errors=True)
    previous.mkdir()
    for path in core.glob("*.py"):
        shutil.copy2(path, previous / path.name)
    for name, text in files.items():
        staged = core / f"{name}.sync"
        staged.write_bytes(text.encode("utf-8"))
        os.replace(staged, core / name)
    for path in core.glob("*.py"):
        if path.name not in files:
            path.unlink()
    _sync_worker_file(served.get("worker"), root)
    LOGGER.warning("Analysis code updated to the website's (fingerprint %s); the previous code is in %s. "
                   "Restarting on it.", served.get("fingerprint"), previous)
    return True


def _sync_worker_file(served: dict | None, root: Path) -> bool:
    """Install the website's worker.py beside its core/, keeping the old one.

    2026-10-26: the automatic update installed core/ only, so the owner's PC
    kept a worker.py from a week before - one whose progress reports waited on
    the website, which cost 26 minutes of a 29-minute analysis. Checked against
    the website's hash before it is written; takes effect on the restart that
    follows every code update.
    """
    if not isinstance(served, dict) or not isinstance(served.get("text"), str):
        return False
    data = served["text"].encode("utf-8")
    if hashlib.sha256(data).hexdigest() != served.get("sha256"):
        LOGGER.error("The worker.py download does not match the website's hash; worker.py left as it is")
        return False
    current = root / "worker.py"
    if current.is_file() and current.read_bytes().replace(b"\r\n", b"\n") == data.replace(b"\r\n", b"\n"):
        return False
    if current.is_file():
        shutil.copy2(current, root / "worker_previous.py")
    staged = root / "worker.py.sync"
    staged.write_bytes(data)
    os.replace(staged, current)
    return True


def run_remote_worker(worker_id: str, *, once: bool = False) -> int:
    client = RemoteWorkerClient(SETTINGS.worker_remote_url, SETTINGS.worker_token, worker_id)
    running_code = _source_fingerprint()
    LOGGER.info("Worker running analysis code %s", running_code)
    idle_warmup: threading.Thread | None = None
    next_code_sync = 0.0
    while True:
        # Checked between jobs, never during one. Exiting hands the queue back
        # cleanly and whatever supervises this restarts it on the new code.
        if _code_changed_since(running_code):
            # Exit and let the launcher start the next one. This used to
            # re-exec in place, on the reasoning that re-exec needs no
            # supervisor and cannot leave a hole. That is true on POSIX and
            # false on Windows, where os.execv starts a new process and the
            # old one carries on: every save while editing core/ doubled the
            # workers instead of replacing them. Measured on the machine that
            # actually runs the analysis - 177 restarts logged, 40 live
            # workers, all polling the same queue and sharing one 8 GB GPU.
            #
            # start-worker.bat loops, and the Startup entry launches it, so
            # there is a supervisor on the machine this runs on. Where there is
            # not, the message below says plainly what happened and what to do,
            # which beats a process table filling up silently.
            LOGGER.warning(
                "Analysis code changed on disk (was %s, now %s); exiting so the "
                "launcher can start the new code. If nothing restarts this, run "
                "start-worker.bat.",
                running_code, _source_fingerprint(),
            )
            sys.stdout.flush()
            sys.stderr.flush()
            return EXIT_CODE_CHANGED
        refresh_worker_lock()
        try:
            retry_heartbeat(client)
            if idle_warmup is not None and idle_warmup.is_alive():
                time.sleep(max(2.0, SETTINGS.worker_poll_seconds))
                continue
            claimed = client.claim()
        except WorkerRefused as exc:
            LOGGER.error("%s", exc)
            if time.monotonic() >= next_code_sync:
                next_code_sync = time.monotonic() + CODE_SYNC_RETRY_SECONDS
                try:
                    _sync_analysis_code(client)
                except (RemoteWorkerError, OSError) as sync_error:
                    LOGGER.error("Could not fetch the website's analysis code: %s", sync_error)
            if once:
                return 1
            time.sleep(max(2.0, SETTINGS.worker_poll_seconds))
            continue
        except RemoteWorkerError as exc:
            LOGGER.warning("Remote worker connection unavailable: %s", exc)
            if once:
                return 1
            time.sleep(max(2.0, SETTINGS.worker_poll_seconds))
            continue
        except Exception:
            # A long-lived worker must outlive surprises. Only connection
            # faults were handled above, so anything else -- a decode error, a
            # transient filesystem failure, a bug in one job's payload -- ended
            # the process and left the queue unattended until someone noticed
            # and restarted it by hand. Log it and carry on; the job's own
            # lease expires and the fight becomes claimable again.
            LOGGER.exception("Unexpected worker failure; continuing to poll")
            if once:
                return 1
            time.sleep(max(2.0, SETTINGS.worker_poll_seconds))
            continue
        try:
            if claimed:
                with _keep_machine_awake():
                    run_remote_claimed_job(client, claimed)
            elif once:
                return 0
            else:
                if idle_warmup is None:
                    # Heartbeat and claim first, so model warmup cannot make an
                    # otherwise healthy remote worker look disconnected.
                    idle_warmup = _start_idle_pose_warmup()
                time.sleep(SETTINGS.worker_poll_seconds)
        except AnalysisRunLost:
            # A newer run or a recovery already owns this fight.
            LOGGER.warning("Analysis run ownership lost; returning to the queue")
        except Exception:
            LOGGER.exception("Analysis failed unexpectedly; continuing to poll")
            if once:
                return 1
            time.sleep(max(2.0, SETTINGS.worker_poll_seconds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WarriorIQ durable GPU analysis worker")
    parser.add_argument("--once", action="store_true", help="Claim at most one queued job and exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    foreign = _foreign_python()
    if foreign:
        LOGGER.error(foreign)
        raise SystemExit(EXIT_WRONG_PYTHON)
    if not _claim_sole_worker() and not args.once:
        raise SystemExit(EXIT_ANOTHER_WORKER_IS_RUNNING)
    try:
        raise SystemExit(run_worker(once=args.once))
    finally:
        held = _read_lock()
        if held and held[0] == os.getpid():
            try:
                _lock_path().unlink()
            except OSError:
                pass
