"""The admin control room: /admin and its tools, for configured administrators only.

Moved out of app/main.py unchanged (2026-11-23). Names shared with the rest of
the application are read from app.main when a request arrives (``m.name``), not
copied in at import, so anything that replaces one of them on app.main - the
tests do this - reaches this code too.

The routes are registered straight onto app.main's application, when app.main
imports this module at the spot they used to occupy. Not an APIRouter: newer
FastAPI keeps an included router as one nested entry, which code and tests that
walk app.routes (the CSRF guard test does) would no longer see into. This way
the route table is exactly what it was, in the same order, on any version.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

import app.main as m
from app import analysis_pause, analysis_speed, guard_check, strike_marks
from core import guard

app = m.app


@app.get("/admin", response_class=HTMLResponse)
def admin_page(request: Request, q: str = ""):
    if not m._is_admin(request):
        raise HTTPException(404)
    account = m._account(request)
    m.record_security_event("admin_area_viewed", account_id=int(account["id"]), resource_type="admin")
    return m.templates.TemplateResponse(
        request=request, name="admin.html",
        context={
            "request": request, "query": q[:200], "users": m.list_accounts(q),
            "reports": m.list_moderation_reports(), "security_events": m.list_security_events(),
            "traffic": m.page_view_summary(30),
            "email_problem": m.email_settings_problem(),
            "email_tests": _email_tests(),
            # Set while a worker is being refused for running other code.
            "worker_version_flag": m.worker_alerts.version_mismatch_flag(m.OUTPUTS),
            "release": m.release_version(),
            # The whole service at a glance (app/admin_overview.py): counts
            # read from the database and data folders on this request.
            "overview": {
                "accounts": m.admin_overview.accounts(),
                "fights": m.admin_overview.fights(),
                # Which accounts and fights the "last 24 hours" counts are (2026-12-06).
                "last_day": m.admin_overview.last_day(),
                "failures": m.admin_overview.failures(),
                "storage": m.admin_overview.storage(),
                "live": m.admin_overview.live_jobs(m.list_jobs()),
                # The owner's "analysis paused" switch (app/analysis_pause.py, 2026-12-11).
                "pause": analysis_pause.get(m.OUTPUTS),
                "pause_notice": m._analysis_pause_notice(),
                # Fights that waited for the analysis computer, and how each ended (2026-12-11).
                "long_waits": m.admin_overview.long_waits(m.list_jobs()),
                # Where new accounts stop between sign-up and a report (2026-11-22).
                "onboarding": m.admin_overview.onboarding(m.list_jobs()),
                # Invite a training partner (core/referrals.py, 2026-12-02).
                "invites": m.admin_overview.invites(),
                # The public sample report, picked from the admin's own fights (2026-12-05).
                "sample": _sample_choices(request),
                "worker": m.worker_status(),
                "worker_refusal": m.recent_worker_refusal(),
                "payments_enabled": m.SETTINGS.payments_enabled,
                "worker_mode": m.SETTINGS.analysis_worker_mode,
            },
            # Backups and server checks without a shell (app/site_backup.py).
            "backups": {
                "enabled": m.site_backup.enabled(),
                "keep": m.site_backup.keep(),
                "copies": m.site_backup.backups(),
                "stale": _backup_is_stale(),
            },
            # How often the analysis was right, from people's answers (app/accuracy.py).
            "accuracy": _accuracy_summary(),
            # Where analysis time goes over the newest runs (app/analysis_speed.py).
            "speed": analysis_speed.summary(m.OUTPUTS),
            "server_checks": m.site_backup.server_checks(),
            # How mail is sent and every account email tried, and one person's
            # whole picture for a support question (app/admin_overview.py).
            "email": {"setup": m.admin_overview.email_setup(), "log": m.admin_overview.email_log(),
                      # Email health (2026-12-01): sends by kind, bounces, the mailbox check.
                      "health": m.admin_overview.email_health(), "bounce_check": dict(m._last_bounce_check)},
            "people": m.admin_overview.person(q[:200]) if q.strip() else [],
            "leftovers": m.site_backup.leftover_copies(),
            # The QA pass's test fighters still on the admin's own roster (app/qa_fighters.py).
            "qa_fighters": m.qa_fighters.on_roster(int(m._account(request)["profile_id"])),
            "tool_result": _ADMIN_TOOL_RESULTS.get(request.query_params.get("tool", ""), ""),
            # Plan requests from the pricing page, for a yes with an end date
            # or a no (owner, 2026-11-16).
            "plan_requests": m.pending_plan_requests(),
            "plan_choices": [(key, plan["label"]) for key, plan in m.offered_plans().items() if key != "free"],
            "plan_durations": _PLAN_DURATIONS,
        },
    )


# What the backup and clean-up buttons report, by a fixed code in the address
# (never free text from the address, which anyone could put in a link).
_ADMIN_TOOL_RESULTS = {
    "backup_done": "Backup made and checked.",
    "backup_recent": "A backup was made less than 5 minutes ago, so no new one was made.",
    "backup_busy": "A backup is already being made. Reload in a minute.",
    "backup_failed": "The backup failed. The security log has the reason.",
    "backup_no_database": "No database was found where the website expects it, so nothing was backed up.",
    "leftovers_deleted": "The selected leftover copies were deleted.",
    "leftovers_none": "Nothing was deleted: tick the confirmation and at least one copy.",
    "qa_archived": "The QA test fighters were archived. Their fights were kept; adding a fighter with the same name brings one back.",
    "qa_none": "Nothing was archived: tick the confirmation first.",
    "indexnow_done": "Search engines were told about every public page. Bing usually crawls them within a few days.",
    "indexnow_failed": "The search engines could not be reached, or the site address is not https. The security log has the reason.",
    "training_minors_removed": "Fights from under-18 accounts were taken out of training. The fights and reports themselves were kept.",
    "training_minors_none": "Nothing was removed: tick the confirmation first.",
    "paused": "Analysis is marked as paused. People see the notice while the analysis computer is offline.",
    "unpaused": "The paused notice is off.",
    "pause_invalid": "That date could not be read. Pick a day with the date picker.",
    "plan_granted": "Plan given. The person was emailed if email is working; the Email section shows whether it was sent.",
    "plan_declined": "Request declined. The person's plan was not changed.",
    "plan_ended": "The plan was taken away. The person is back on the plan they pay for, or Starter.",
    "plan_invalid": "Nothing changed: choose a plan and how long it lasts.",
    "sample_set": "Done. That fight is now the sample report anyone can open at /sample-report.",
    "sample_cleared": "The sample report was taken down. /sample-report leads to the homepage again.",
    "sample_invalid": "Nothing changed: pick one of your own finished fights.",
}


def _accuracy_summary() -> dict | None:
    def anchors_for(job_id: str, job: dict) -> list[dict]:
        return m._identity_anchors(m._crossing_questions(job_id, job), dict(job.get("identity_answers") or {}))
    try:
        return m.accuracy_answers.summary(m.list_jobs(), anchors_for)
    except Exception:                                               # noqa: BLE001
        # A figure that cannot be counted is left out; the admin page still opens.
        m.LOGGER.exception("admin_accuracy_failed")
        return None


def _backup_is_stale() -> bool:
    """True when daily backups are on but the newest is over two days old, or missing."""
    if not m.site_backup.enabled():
        return False
    last = m.site_backup.latest()
    return last is None or datetime.now(timezone.utc) - last["created_at"] > timedelta(hours=48)


@app.post("/admin/backup", dependencies=[Depends(m.require_csrf)])
def admin_backup_now(request: Request):
    if not m._is_admin(request):
        raise HTTPException(404)
    actor = m._account(request)
    result = m.site_backup.make_backup(scheduled=False)
    if result["outcome"] in {"done", "failed"}:
        m.record_security_event(
            "database_backup_created" if result["outcome"] == "done" else "database_backup_failed",
            account_id=int(actor["id"]), severity="info" if result["outcome"] == "done" else "warning",
            resource_type="backup", resource_id=result.get("name", ""),
            metadata={"scheduled": False, **{key: result[key] for key in ("bytes", "error", "removed") if key in result}},
        )
    return RedirectResponse(f"/admin?tool=backup_{result['outcome']}#adminTools", status_code=303)


@app.post("/admin/leftovers/delete", dependencies=[Depends(m.require_csrf)])
async def admin_delete_leftovers(request: Request):
    if not m._is_admin(request):
        raise HTTPException(404)
    form = await request.form()
    names = [str(value) for value in form.getlist("name")][:500]
    if form.get("confirm") != "yes" or not names:
        return RedirectResponse("/admin?tool=leftovers_none#adminTools", status_code=303)
    actor = m._account(request)
    for name in m.site_backup.delete_leftover_copies(names):
        m.record_security_event("orphan_web_video_deleted", account_id=int(actor["id"]), resource_type="fight",
                              resource_id=name[: -len("_web.mp4")], metadata={"tool": "admin_page"})
    return RedirectResponse("/admin?tool=leftovers_deleted#adminTools", status_code=303)


@app.post("/admin/training/remove-minors", dependencies=[Depends(m.require_csrf)])
async def admin_remove_minor_training_copies(request: Request):
    """Take fights from under-18 accounts out of training (security review, 2026-11-25).

    Deletes only the training copy (core/training_consent.forget); the fight,
    its report and its own video stay with the account, as before the opt-in.
    """
    if not m._is_admin(request):
        raise HTTPException(404)
    form = await request.form()
    if form.get("confirm") != "yes":
        return RedirectResponse("/admin?tool=training_minors_none#adminTools", status_code=303)
    from app import accuracy
    from core import training_consent

    actor = m._account(request)
    for job_id in accuracy.kept_from_minors(training_consent.kept()):
        training_consent.forget(job_id)
        m.record_security_event("training_copy_removed", account_id=int(actor["id"]), resource_type="fight",
                                resource_id=job_id, metadata={"reason": "under_18_account"})
    accuracy._cache.clear()
    return RedirectResponse("/admin?tool=training_minors_removed#adminTools", status_code=303)


@app.post("/admin/indexnow", dependencies=[Depends(m.require_csrf)])
def admin_submit_indexnow(request: Request):
    """Tell IndexNow's search engines about every public page (app/discovery.py, 2026-11-25)."""
    if not m._is_admin(request):
        raise HTTPException(404)
    from app import discovery

    result = discovery.submit_to_indexnow(m.SETTINGS.public_base_url or "", m.PUBLIC_INDEX_ROUTES,
                                          discovery.indexnow_key(m.DATA_ROOT))
    m.record_security_event("indexnow_submitted", account_id=int(m._account(request)["id"]),
                            severity="info" if result["ok"] else "warning",
                            metadata={"status": result["status"], "count": result["count"]})
    return RedirectResponse(f"/admin?tool=indexnow_{'done' if result['ok'] else 'failed'}#adminTools", status_code=303)


@app.post("/admin/qa-fighters/archive", dependencies=[Depends(m.require_csrf)])
async def admin_archive_qa_fighters(request: Request):
    """Archive the QA pass's test fighters on the admin's own roster. Reversible; no fight is deleted."""
    if not m._is_admin(request):
        raise HTTPException(404)
    form = await request.form()
    if form.get("confirm") != "yes":
        return RedirectResponse("/admin?tool=qa_none#adminTools", status_code=303)
    actor = m._account(request)
    m.qa_fighters.archive_all(int(actor["profile_id"]), int(actor["id"]))
    return RedirectResponse("/admin?tool=qa_archived#adminTools", status_code=303)


@app.post("/admin/email/test", dependencies=[Depends(m.require_csrf)])
def admin_send_test_email(request: Request, to: str = Form("")):
    """Send a test message and show exactly what the mail server said.

    Password resets, verification and guardian emails all go through the same
    sender, so this is the one place an administrator can see why they fail.
    It can go to any address, not only the admin's own: mail was reaching
    Gmail but not iCloud, Yahoo or Outlook (owner, 2026-11-16), and the only
    way to check one of those is to send to an address there.

    The result is kept as a security event and the page shows it from there,
    so nothing in the page's address is ever shown back.
    """
    if not m._is_admin(request):
        raise HTTPException(404)
    m._enforce_rate_limit(request, "admin-email-test", 20, 3600)
    actor = m._account(request)
    recipient = m.normalize_email(to) if to.strip() else actor["email"]
    if not m.valid_email(recipient):
        outcome = "Not sent: that is not an email address."
    else:
        try:
            m.deliver_email(recipient, "WarriorIQ test email",
                          "This is a test from the WarriorIQ admin page. Email is working.")
            outcome = (f"Sent to {recipient}. The mail server accepted it. If it has not arrived within a few "
                       "minutes, look in Junk; if it is not there either, that inbox provider dropped it.")
        except m.EmailNotSent as reason:
            outcome = f"Not sent to {recipient}: {reason}"
    m.record_security_event("admin_email_test", account_id=int(actor["id"]), resource_type="email",
                          metadata={"outcome": outcome[:400], "sent": outcome.startswith("Sent")})
    return RedirectResponse("/admin#adminEmail", status_code=303)


def _email_tests(limit: int = 6) -> list[dict]:
    """The latest test emails and what happened, newest first."""
    tests = [event for event in m.list_security_events(300) if event["event_type"] == "admin_email_test"]
    return [{"at": event["occurred_at"], "outcome": event["metadata"].get("outcome", ""),
             "sent": bool(event["metadata"].get("sent", str(event["metadata"].get("outcome", "")).startswith("Sent")))}
            for event in tests[:limit]]


@app.post("/admin/accounts/{account_id}/status", dependencies=[Depends(m.require_csrf)])
def admin_account_status(request: Request, account_id: int, status: str = Form(...)):
    if not m._is_admin(request):
        raise HTTPException(404)
    actor = m._account(request)
    if int(actor["id"]) == int(account_id) and status != "active":
        raise HTTPException(400, "An administrator cannot suspend their current account.")
    if not m.set_account_status(account_id, status):
        raise HTTPException(404)
    m.record_security_event(
        "admin_account_status_changed", account_id=int(actor["id"]), severity="warning",
        resource_type="account", resource_id=str(account_id), metadata={"status": status},
    )
    return RedirectResponse("/admin", status_code=303)


@app.post("/admin/accounts/{account_id}/test-account", dependencies=[Depends(m.require_csrf)])
def admin_mark_test_account(request: Request, account_id: int, test: str = Form("1")):
    """Leave an account out of "Where new accounts stop", or count it again (2026-11-22).

    The owner's own trial sign-ups were a sixth of the report. Nothing about
    the account changes; the latest mark wins (app/admin_overview.py).
    """
    if not m._is_admin(request):
        raise HTTPException(404)
    if m.get_account(int(account_id)) is None:
        raise HTTPException(404)
    actor = m._account(request)
    m.record_security_event("admin_marked_test_account", account_id=int(actor["id"]), resource_type="account",
                          resource_id=str(int(account_id)), metadata={"test": test == "1"})
    return RedirectResponse("/admin#adminOnboarding", status_code=303)


# How long a plan given from the admin page lasts; "" is no end date.
_PLAN_DURATIONS = [("7", "1 week"), ("14", "2 weeks"), ("30", "1 month"), ("90", "3 months"),
                   ("180", "6 months"), ("365", "1 year"), ("", "No end date")]


def _sample_choices(request: Request) -> dict:
    """The fight shown at /sample-report, and the admin's own finished fights to pick from."""
    profile_id = m._profile_id(request)
    fights = [fight for fight in (m.list_fights(profile_id) if profile_id is not None else [])
              if m.completed_artifact_directory(fight["job_id"]) is not None][:20]
    return {"current": m.sample_report_job(), "fights": fights}


@app.post("/admin/sample-report", dependencies=[Depends(m.require_csrf)])
def admin_sample_report(request: Request, job_id: str = Form("")):
    """Show one of the admin's own fights at /sample-report, or stop showing one.

    Only a fight the signed-in admin uploaded: making someone else's fight
    public is not this page's decision to take.
    """
    if not m._is_admin(request):
        raise HTTPException(404)
    account = m._account(request)
    job_id = job_id.strip()
    if job_id:
        fight = m.get_fight(job_id)
        if (not fight or int(fight["profile_id"]) != int(account["profile_id"])
                or m.completed_artifact_directory(job_id) is None):
            return RedirectResponse("/admin?tool=sample_invalid#adminSample", status_code=303)
    m.set_sample_report(job_id or None, int(account["id"]))
    m.record_security_event("admin_sample_report", account_id=int(account["id"]), resource_type="fight",
                            resource_id=job_id or None)
    return RedirectResponse(f"/admin?tool={'sample_set' if job_id else 'sample_cleared'}#adminSample",
                            status_code=303)


# ---- Guard check (owner, 2026-12-05: "do guard") ------------------------------
# The guard reading has never been checked against a person (core/guard.py
# HANDS_UP). The admin taps "hands up" or "hands down" on still frames from
# their own fights; app/guard_check.py picks the frames and scores the answers.
_GUARD_FIGHTS = 20


def _guard_fights(request: Request) -> list[dict]:
    """The admin's own finished fights whose video and tracking file are both still here."""
    profile_id = m._profile_id(request)
    out = []
    for fight in (m.list_fights(profile_id) if profile_id is not None else []):
        directory = m.completed_artifact_directory(fight["job_id"])
        video = fight.get("video_path")
        if directory is None or not video or not Path(video).is_file():
            continue
        tracking = Path(directory) / "tracking.jsonl"
        if tracking.is_file():
            out.append({"fight": fight, "tracking": tracking})
        if len(out) >= _GUARD_FIGHTS:
            break
    return out


def _guard_question(item: dict, frame: int, fighter: str) -> dict | None:
    """A frame this page asks about: one of the usual picks, or one where the two readings disagree."""
    rows = guard_check.candidates(item["tracking"]) + guard_check.disagreements(item["tracking"])
    return next((row for row in rows if row["frame"] == int(frame) and row["fighter"] == fighter), None)


@app.get("/admin/guard-check", response_class=HTMLResponse)
def admin_guard_check(request: Request, decide: int = 0):
    if not m._is_admin(request):
        raise HTTPException(404)
    fights = _guard_fights(request)
    job_ids = {item["fight"]["job_id"] for item in fights}
    annotations = [item for item in m.list_annotations() if item["job_id"] in job_ids]
    done = guard_check.answered(annotations)

    def unanswered(job_id: str, row: dict) -> bool:
        return (job_id, round(guard_check.answer_time(row["seconds"], row["fighter"]), 4)) not in done

    decide_score = guard_check.decide_score(
        annotations, {item["fight"]["job_id"]: guard_check.all_readings(item["tracking"]) for item in fights})
    question, total = None, 0
    if decide:
        # Settle it (owner, 2026-12-11): only frames where today's reading and
        # the hand height disagree, taken from each fight in turn so the
        # answers do not all come from one video.
        pools = [[{**row, "job_id": item["fight"]["job_id"], "fight": item["fight"]}
                  for row in guard_check.disagreements(item["tracking"]) if unanswered(item["fight"]["job_id"], row)]
                 for item in fights]
        total = sum(len(pool) for pool in pools)
        nonempty = [pool for pool in pools if pool]
        if decide_score["asked"] < guard_check.DECIDE_TARGET and nonempty:
            turn = decide_score["asked"]
            pool = nonempty[turn % len(nonempty)]
            question = pool[(turn // len(nonempty)) * len(pool) // guard_check.DECIDE_TARGET % len(pool)]
    else:
        for item in fights:
            job_id = item["fight"]["job_id"]
            for row in guard_check.candidates(item["tracking"]):
                total += 1
                if question is None and unanswered(job_id, row):
                    question = {**row, "job_id": job_id, "fight": item["fight"]}
    return m.templates.TemplateResponse(request=request, name="admin_guard_check.html", context={
        "request": request, "question": question, "total": total, "done": len(done), "decide": bool(decide),
        "decide_score": decide_score, "score": guard_check.score(annotations), "fights": len(fights)})


@app.get("/admin/guard-check/answers.json", include_in_schema=False)
def admin_guard_export(request: Request):
    """The guard answers with the pose points behind each, to test other guard measurements on."""
    if not m._is_admin(request):
        raise HTTPException(404)
    fights = _guard_fights(request)
    tracking = {item["fight"]["job_id"]: item["tracking"] for item in fights}
    annotations = [item for item in m.list_annotations() if item["job_id"] in tracking]
    data = guard_check.export(annotations, tracking)
    return Response(content=json.dumps(data), media_type="application/json", headers={
        "Content-Disposition": 'attachment; filename="guard-answers.json"', "Cache-Control": "private, no-store"})


@app.get("/admin/guard-check/{job_id}/{fighter}/{frame}.jpg", include_in_schema=False)
def admin_guard_still(request: Request, job_id: str, fighter: str, frame: int):
    """The frame a guard question is asked on, with only that fighter boxed."""
    if not m._is_admin(request):
        raise HTTPException(404)
    m._enforce_rate_limit(request, "guard-still", 120, 300)
    item = next((item for item in _guard_fights(request) if item["fight"]["job_id"] == job_id), None)
    row = _guard_question(item, frame, fighter) if item and fighter in ("A", "B") else None
    if row is None:
        raise HTTPException(404)
    job = m.get_job(job_id) or item["fight"]
    image = m.rotate_frame(m.read_frame(item["fight"]["video_path"], int(frame)), job.get("rotate_clockwise"))
    if image is None:
        raise HTTPException(404)
    x1, y1, x2, y2 = (int(round(v)) for v in row["box"])
    m.cv2.rectangle(image, (x1, y1), (x2, y2), (90, 220, 255), max(2, round(image.shape[0] / 240)))
    # Cropped to the boxed fighter with room around them, and enlarged, so
    # the hands can be judged on a phone (the whole frame left them tiny).
    height, width = image.shape[:2]
    pad_x, pad_y = (x2 - x1) * 0.6, (y2 - y1) * 0.25
    left, right = max(0, int(x1 - pad_x)), min(width, int(x2 + pad_x))
    top, bottom = max(0, int(y1 - pad_y)), min(height, int(y2 + pad_y))
    if right - left > 8 and bottom - top > 8:
        image = image[top:bottom, left:right]
        if image.shape[0] < 540:
            grow = 540 / image.shape[0]
            image = m.cv2.resize(image, (round(image.shape[1] * grow), 540), interpolation=m.cv2.INTER_CUBIC)
    ok, encoded = m.cv2.imencode(".jpg", image, [int(m.cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise HTTPException(404)
    return Response(content=encoded.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@app.post("/admin/guard-check", dependencies=[Depends(m.require_csrf)])
def admin_guard_answer(request: Request, job_id: str = Form(...), fighter: str = Form(...),
                       frame: int = Form(...), verdict: str = Form(...), decide: str = Form("")):
    if not m._is_admin(request):
        raise HTTPException(404)
    item = next((item for item in _guard_fights(request) if item["fight"]["job_id"] == job_id), None)
    row = _guard_question(item, frame, fighter) if item and fighter in ("A", "B") else None
    if row is None or verdict not in guard_check.VERDICTS:
        raise HTTPException(400, "Invalid answer")
    m.save_annotation(job_id, guard_check.answer_time(row["seconds"], fighter), item["fight"].get("ruleset") or "K1",
                      {"event": "guard", "fighter": fighter, "frame": row["frame"], "reading": row["reading"],
                       "raw": row["raw"], "line": guard.HANDS_UP, "definition": guard.GUARD_DEFINITION,
                       "height": row.get("height"), "height_line": guard_check.HEIGHT_LINE},
                      {"source": guard_check.SOURCE, "fighter": fighter, "guard": verdict})
    return RedirectResponse("/admin/guard-check?decide=1" if decide else "/admin/guard-check", status_code=303)


# ---- Strike marking (owner, 2026-12-06: "build it") ----------------------------
# The admin taps every strike in a stretch of their own fight, to train and
# measure strike counting (app/strike_marks.py). The marks never change a report.


def _marking_fight(request: Request, job_id: str) -> dict:
    """One of the admin's own fights with its video and tracking, or 404."""
    if not m._is_admin(request):
        raise HTTPException(404)
    item = next((item for item in _guard_fights(request) if item["fight"]["job_id"] == job_id), None)
    if item is None:
        raise HTTPException(404)
    return item


def _who_is_who_frame(tracking: Path) -> tuple[int, list, list] | None:
    """The first tracked frame with both fighters boxed: (frame, box A, box B)."""
    with tracking.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            boxes = [((record.get(f"fighter_{side}") or {}).get("observation") or {}).get("box") for side in "AB"]
            if all(box and len(box) >= 4 for box in boxes):
                return int(record.get("source_frame") or 0), boxes[0], boxes[1]
    return None


@app.get("/admin/strike-marks", response_class=HTMLResponse)
def admin_strike_marks(request: Request):
    if not m._is_admin(request):
        raise HTTPException(404)
    fights = [{**item["fight"], **strike_marks.summary(item["tracking"].parent)} for item in _guard_fights(request)]
    return m.templates.TemplateResponse(request=request, name="admin_strike_marks.html", context={
        "request": request, "fights": fights, "fight": None})


@app.get("/admin/strike-marks/{job_id}", response_class=HTMLResponse)
def admin_strike_marks_fight(request: Request, job_id: str):
    item = _marking_fight(request, job_id)
    directory = item["tracking"].parent
    return m.templates.TemplateResponse(request=request, name="admin_strike_marks.html", context={
        "request": request, "fights": [], "fight": item["fight"],
        "sessions": strike_marks.load(directory)["sessions"], "summary": strike_marks.summary(directory),
        "rates": strike_marks.RATES})


@app.get("/admin/strike-marks/{job_id}/who.jpg", include_in_schema=False)
def admin_strike_marks_who(request: Request, job_id: str):
    """A still with fighter A boxed blue and B red, as the analysis names them."""
    item = _marking_fight(request, job_id)
    m._enforce_rate_limit(request, "strike-marks-still", 60, 300)
    found = _who_is_who_frame(item["tracking"])
    if found is None:
        raise HTTPException(404)
    frame, box_a, box_b = found
    job = m.get_job(job_id) or item["fight"]
    image = m.rotate_frame(m.read_frame(item["fight"]["video_path"], frame), job.get("rotate_clockwise"))
    if image is None:
        raise HTTPException(404)
    thick = max(2, round(image.shape[0] / 240))
    for label, box, colour in (("A", box_a, (255, 140, 40)), ("B", box_b, (60, 60, 230))):
        x1, y1, x2, y2 = (int(round(float(v))) for v in box[:4])
        m.cv2.rectangle(image, (x1, y1), (x2, y2), colour, thick)
        m.cv2.putText(image, label, (x1 + 4, max(24, y1 - 8)), m.cv2.FONT_HERSHEY_SIMPLEX,
                      max(0.8, image.shape[0] / 600), colour, thick)
    ok, encoded = m.cv2.imencode(".jpg", image, [int(m.cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise HTTPException(404)
    return Response(content=encoded.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@app.post("/admin/strike-marks/{job_id}", dependencies=[Depends(m.require_csrf)])
async def admin_strike_marks_save(request: Request, job_id: str):
    item = _marking_fight(request, job_id)
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(400, "Invalid marks") from None
    try:
        session = strike_marks.add_session(item["tracking"].parent, body, None)
    except strike_marks.MarkError as error:
        raise HTTPException(400, str(error)) from None
    m.record_security_event("admin_strike_marks_saved", account_id=int(m._account(request)["id"]),
                            resource_type="fight", resource_id=job_id,
                            metadata={"marks": len(session["marks"]), "covered": session["covered"]})
    return JSONResponse({"saved": True, "marks": len(session["marks"])})


@app.post("/admin/strike-marks/{job_id}/delete", dependencies=[Depends(m.require_csrf)])
def admin_strike_marks_delete(request: Request, job_id: str, session: int = Form(...)):
    item = _marking_fight(request, job_id)
    if not strike_marks.delete_session(item["tracking"].parent, session):
        raise HTTPException(400, "No such session")
    return RedirectResponse(f"/admin/strike-marks/{job_id}", status_code=303)


@app.get("/admin/strike-marks/{job_id}/export.zip", include_in_schema=False)
def admin_strike_marks_export(request: Request, job_id: str):
    item = _marking_fight(request, job_id)
    if not strike_marks.load(item["tracking"].parent)["sessions"]:
        raise HTTPException(404)
    data = strike_marks.export_zip(item["tracking"].parent, job_id, item["fight"].get("ruleset"))
    return Response(content=data, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="strike-marks-{job_id}.zip"',
        "Cache-Control": "private, no-store"})


@app.get("/admin/strike-marks/{job_id}/track.zip", include_in_schema=False)
def admin_strike_marks_track(request: Request, job_id: str):
    """One of the admin's own fights' pose track, for strike-clip sheets on the PC (2026-12-22)."""
    item = _marking_fight(request, job_id)
    job = m.get_job(job_id) or {}
    data = strike_marks.track_zip(item["tracking"].parent, job_id, item["fight"].get("ruleset"),
                                  job.get("original_name") or item["fight"].get("original_name"),
                                  job.get("source_video_sha256"))
    return Response(content=data, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="strike-track-{job_id}.zip"',
        "Cache-Control": "private, no-store"})


@app.post("/admin/analysis-pause", dependencies=[Depends(m.require_csrf)])
def admin_analysis_pause(request: Request, action: str = Form(...), back_on: str = Form("")):
    """Switch the "analysis paused" notice on (optionally with the day it is back) or off."""
    if not m._is_admin(request):
        raise HTTPException(404)
    actor = int(m._account(request)["id"])
    if action == "pause":
        try:
            data = analysis_pause.set_paused(m.OUTPUTS, back_on.strip() or None, actor)
        except ValueError:
            return RedirectResponse("/admin?tool=pause_invalid#adminAnalysis", status_code=303)
        m.record_security_event("admin_analysis_paused", account_id=actor, resource_type="site",
                                metadata={"back_on": data["back_on"]})
        return RedirectResponse("/admin?tool=paused#adminAnalysis", status_code=303)
    analysis_pause.clear(m.OUTPUTS)
    m.record_security_event("admin_analysis_resumed", account_id=actor, resource_type="site")
    return RedirectResponse("/admin?tool=unpaused#adminAnalysis", status_code=303)


@app.post("/admin/plans/grant", dependencies=[Depends(m.require_csrf)])
def admin_grant_plan(request: Request, account_id: int = Form(...), plan_key: str = Form(...),
                     days: str = Form("30"), back: str = Form("adminPlans")):
    """Give a person a plan for a set time, from their request or their support card.

    Billing is not touched: this is the same local entitlement as
    plan_override, now with an end date, after which the person is back on
    the plan they pay for (or Starter) without anyone having to remember.
    """
    if not m._is_admin(request):
        raise HTTPException(404)
    # Back to the section the form was in: the plan requests, or a new
    # account's row in "Where new accounts stop" (owner, 2026-12-03).
    back = back if back in {"adminPlans", "adminOnboarding", "adminPeople"} else "adminPlans"
    if days not in {value for value, _ in _PLAN_DURATIONS} or plan_key not in m.PLANS or plan_key == "free":
        return RedirectResponse(f"/admin?tool=plan_invalid#{back}", status_code=303)
    target = m.get_account(int(account_id))
    if not target:
        raise HTTPException(404)
    requested = any(int(item["account_id"]) == int(account_id) and item["plan_key"] == plan_key
                    for item in m.pending_plan_requests())
    until = m.grant_plan(int(account_id), plan_key, int(days) if days else None)
    label = m.PLANS[plan_key]["label"]
    ends = f"until {datetime.fromisoformat(until).strftime('%d %B %Y')}" if until else "with no end date"
    # Given without being asked (a new account promoted from the admin
    # page): the email says it is a gift, not an approved request.
    opening = ("Your request was approved." if requested else
               "Good news: we have upgraded your account, on us.")
    emailed = m.send_transactional_email(
        target["email"], f"Your WarriorIQ plan: {label}",
        f"{opening} Your account now has the {label} plan {ends}.\n\n"
        "Nothing is charged for it. When it ends, your account goes back to the plan it had before.\n\n"
        f"Open WarriorIQ: {m._public_base(request)}/camp")
    actor = m._account(request)
    m.record_security_event(
        "admin_plan_granted", account_id=int(target["id"]), severity="warning", resource_type="account",
        resource_id=str(account_id),
        metadata={"plan": plan_key, "until": until, "by": int(actor["id"]),
                  "email_delivery": "sent" if emailed else "failed"})
    return RedirectResponse(f"/admin?tool=plan_granted#{back}", status_code=303)


@app.post("/admin/plans/decline", dependencies=[Depends(m.require_csrf)])
def admin_decline_plan(request: Request, account_id: int = Form(...), plan_key: str = Form(...)):
    if not m._is_admin(request):
        raise HTTPException(404)
    if m.decline_plan_request(int(account_id), plan_key):
        m.record_security_event("admin_plan_request_declined", account_id=int(account_id), resource_type="account",
                              resource_id=str(account_id),
                              metadata={"plan": plan_key, "by": int(m._account(request)["id"])})
    return RedirectResponse("/admin?tool=plan_declined#adminPlans", status_code=303)


@app.post("/admin/plans/end", dependencies=[Depends(m.require_csrf)])
def admin_end_plan(request: Request, account_id: int = Form(...), back: str = Form("adminPlans")):
    """Take away a plan given from the admin page, now."""
    if not m._is_admin(request):
        raise HTTPException(404)
    if not m.set_plan_override(int(account_id), None):
        raise HTTPException(404)
    m.record_security_event("admin_plan_ended", account_id=int(account_id), severity="warning",
                          resource_type="account", resource_id=str(account_id),
                          metadata={"by": int(m._account(request)["id"])})
    back = back if back in {"adminPlans", "adminOnboarding", "adminPeople"} else "adminPlans"
    return RedirectResponse(f"/admin?tool=plan_ended#{back}", status_code=303)


@app.post("/admin/reports/{report_id}/resolve", dependencies=[Depends(m.require_csrf)])
def admin_resolve_report(request: Request, report_id: int):
    if not m._is_admin(request):
        raise HTTPException(404)
    if not m.resolve_moderation_report(report_id):
        raise HTTPException(404)
    actor = m._account(request)
    m.record_security_event(
        "admin_moderation_report_resolved", account_id=int(actor["id"]),
        resource_type="moderation_report", resource_id=str(report_id),
    )
    return RedirectResponse("/admin", status_code=303)


@app.post("/admin/videos/delete", dependencies=[Depends(m.require_csrf)])
def admin_delete_prohibited_video(request: Request, job_id: str = Form(...)):
    if not m._is_admin(request):
        raise HTTPException(404)
    fight = m.delete_fight(job_id.strip())
    if not fight:
        raise HTTPException(404, "No saved analysis matches that ID.")
    m._remove_fight_files(fight)
    actor = m._account(request)
    m.record_security_event(
        "admin_prohibited_content_deleted", account_id=int(actor["id"]), severity="warning",
        resource_type="fight", resource_id=job_id.strip(),
    )
    return RedirectResponse("/admin", status_code=303)


@app.get("/admin/openapi.json", include_in_schema=False)
def admin_openapi(request: Request):
    """The API schema, for a signed-in administrator only."""
    if not m._is_admin(request):
        raise HTTPException(404)
    return JSONResponse(app.openapi())

