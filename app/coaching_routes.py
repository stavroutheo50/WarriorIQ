"""Coaching and gyms: a coach or a gym sees an athlete's fights, with the athlete's consent.

Moved out of app/main.py unchanged (2026-11-24). Names shared with the rest of
the application are read from app.main when a request arrives (``m.name``), not
copied in at import, so anything that replaces one of them on app.main - the
tests do this - reaches this code too.

The routes are registered straight onto app.main's application when app.main
runs this module, at the spot they used to occupy, so the route table is
exactly what it was (see app/admin_routes.py for why not an APIRouter).
"""

from __future__ import annotations

from fastapi import Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

import app.main as m

app = m.app


# ---- Coaching: a coach sees an athlete's fights with their consent ----------
#
# Owner's brief, 2026-11-14: "Coaches must only access athletes who have
# explicitly granted them permission." A coach invites an athlete by email; the
# athlete, signed in to their own account, accepts; from then on the coach can
# read that athlete's reports (read-only), and add notes and training
# objectives, until either of them ends it. Under-18 athletes cannot accept
# yet: that needs a parent or guardian's consent, which this does not collect.

COACH_INVITE_GONE = "This invitation has expired, was withdrawn or was already answered. Ask the coach for a new one."


def _is_coach_account(profile: dict | None) -> bool:
    return str((profile or {}).get("account_type") or "athlete") == "coach"


def _coach_seats(request: Request, coach_profile_id: int) -> dict:
    """Athletes linked or invited, against the plan's roster seats."""
    used = len(m.coach_links_for_coach(coach_profile_id))
    return m.roster_capacity(m._request_plan(request), used)


@app.get("/coaching", response_class=HTMLResponse)
def coaching_page(request: Request, notice: str = "", error: str = ""):
    return _coaching_response(request, notice=notice, error=error)


def _coaching_response(request: Request, *, invite: str = "", notice: str = "", error: str = ""):
    """The coaching page; `invite` only from the invitation form's own response, never an address."""
    profile_id = m._profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login?next=/coaching", status_code=303)
    profile = m.get_profile(profile_id) or {}
    is_coach = _is_coach_account(profile)
    return m.templates.TemplateResponse(
        request=request, name="coaching.html",
        context={"request": request, "is_coach": is_coach,
                 "my_coaches": m.coach_links_for_athlete(profile_id),
                 "notes": m.list_coach_notes(profile_id),
                 "athletes": m.coach_links_for_coach(profile_id) if is_coach else [],
                 # Athletes this person can see because they coach in a gym.
                 "seats": _coach_seats(request, profile_id) if is_coach else None,
                 # The invitation link, shown once, right after it is made.
                 "invite_url": (f"{m._public_base(request).rstrip('/')}/coaching/invite/{invite}"
                                if invite and m.re.fullmatch(r"[A-Za-z0-9_-]{20,100}", invite) else None),
                 "notice": notice[:200], "error": error[:200]})


@app.post("/coaching/invite", dependencies=[Depends(m.require_csrf)])
def coaching_invite(request: Request, email: str = Form(...)):
    m._enforce_rate_limit(request, "coach-invite", 20, 3600)
    profile_id = m._profile_id(request)
    account = m._account(request)
    if profile_id is None or not account:
        return RedirectResponse("/login?next=/coaching", status_code=303)
    if not _is_coach_account(m.get_profile(profile_id)):
        return RedirectResponse("/coaching?" + m.urlencode(
            {"error": "Set your account type to Coach on your athlete profile to invite athletes."}), status_code=303)
    email = email.strip().lower()
    if not m.re.fullmatch(r"[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}", email):
        return RedirectResponse("/coaching?" + m.urlencode({"error": "Enter the athlete's email address."}),
                                status_code=303)
    if email == str(account.get("email") or "").lower():
        return RedirectResponse("/coaching?" + m.urlencode({"error": "That is your own email address."}),
                                status_code=303)
    if not _coach_seats(request, profile_id)["can_add"]:
        return RedirectResponse("/coaching?" + m.urlencode(
            {"error": "Every athlete seat on your plan is taken. End a link or a pending invitation first."}),
            status_code=303)
    token = m.session_token()
    m.create_coach_invite(profile_id, email, m.token_digest(token))
    coach_name = (m.get_profile(profile_id) or {}).get("display_name") or "A coach"
    link = f"{m._public_base(request).rstrip('/')}/coaching/invite/{token}"
    sent = True
    try:
        m.deliver_email(email, f"{coach_name} wants to coach you on WarriorIQ",
                      f"{coach_name} has invited you to share your WarriorIQ fights with them.\n\n"
                      f"If you accept, they can read your fight reports (not change them) and leave notes and "
                      f"training objectives. You can end it at any time from Coaching in your account.\n\n"
                      f"See the invitation: {link}\n\nIt expires in 14 days. If you do not know this person, "
                      f"ignore this email.")
    except m.EmailNotSent:
        sent = False
    m.record_security_event("coach_invite_created", account_id=int(account["id"]), resource_type="coach_link",
                          metadata={"emailed": sent})
    notice = ("Invitation emailed. You can also send them this link yourself:" if sent
              else "Email is not set up, so send them this link yourself:")
    # The link is shown once, on the page that answers the form. It never
    # travels in an address: the front-end server's access log keeps the whole
    # request line, query string included (security review, PR #233).
    return _coaching_response(request, invite=token, notice=notice)


@app.get("/coaching/invite/{token}", response_class=HTMLResponse)
def coaching_invite_page(request: Request, token: str):
    link = m.coach_invite_by_token(m.token_digest(token))
    if not link:
        raise HTTPException(404, COACH_INVITE_GONE)
    profile_id = m._profile_id(request)
    if profile_id is None:
        return RedirectResponse(f"/login?next=/coaching/invite/{token}", status_code=303)
    coach = m.get_profile(int(link["coach_profile_id"])) or {}
    minor = m.social.is_minor_account(m.get_account_by_profile(profile_id))
    return m.templates.TemplateResponse(
        request=request, name="coaching_invite.html",
        context={"request": request, "token": token, "coach_name": coach.get("display_name") or "A coach",
                 "coach_handle": coach.get("handle"), "own_invite": int(link["coach_profile_id"]) == profile_id,
                 "minor": minor})


@app.post("/coaching/invite/{token}/answer", dependencies=[Depends(m.require_csrf)])
def coaching_invite_answer(request: Request, token: str, answer: str = Form(...)):
    m._enforce_rate_limit(request, "coach-invite-answer", 20, 3600)
    link = m.coach_invite_by_token(m.token_digest(token))
    if not link:
        raise HTTPException(404, COACH_INVITE_GONE)
    profile_id = m._profile_id(request)
    account = m._account(request)
    if profile_id is None or not account:
        return RedirectResponse(f"/login?next=/coaching/invite/{token}", status_code=303)
    accept = answer == "accept"
    if accept and m.social.is_minor_account(account):
        raise HTTPException(403, "Under-18 accounts cannot share their fights with a coach yet.")
    if not m.answer_coach_invite(int(link["id"]), profile_id, accept):
        raise HTTPException(404, COACH_INVITE_GONE)
    m.record_security_event("coach_invite_accepted" if accept else "coach_invite_declined",
                          account_id=int(account["id"]), resource_type="coach_link", resource_id=str(link["id"]))
    notice = "Your coach can now see your fights." if accept else "Invitation declined."
    return RedirectResponse("/coaching?" + m.urlencode({"notice": notice}), status_code=303)


@app.post("/coaching/links/{link_id}/end", dependencies=[Depends(m.require_csrf)])
def coaching_end_link(request: Request, link_id: int):
    profile_id = m._profile_id(request)
    account = m._account(request)
    if profile_id is None or not account or not m.end_coach_link(link_id, profile_id):
        raise HTTPException(404)
    m.record_security_event("coach_link_ended", account_id=int(account["id"]), resource_type="coach_link",
                          resource_id=str(link_id))
    return RedirectResponse("/coaching?" + m.urlencode({"notice": "Done. That link is ended."}), status_code=303)


def _linked_athlete(request: Request, athlete_profile_id: int) -> tuple[int, dict]:
    """The coach's id and the athlete's profile, or a 404 when they are not linked."""
    coach_id = m._profile_id(request)
    if coach_id is None or not m.coach_can_view(coach_id, athlete_profile_id):
        raise HTTPException(404)
    return coach_id, m.get_profile(athlete_profile_id) or {}


@app.get("/coaching/athletes/{athlete_profile_id}", response_class=HTMLResponse)
def coaching_athlete_page(request: Request, athlete_profile_id: int, notice: str = ""):
    coach_id, athlete = _linked_athlete(request, athlete_profile_id)
    fights = m.list_fights(athlete_profile_id)
    for fight in fights:
        fight["choice_label"] = m.fight_choice_label(fight.get("ruleset"), fight.get("created_at"),
                                                   fight.get("fight_type"), fight.get("fighter_name"))
        fight["report_failed"] = m._report_failed(fight["job_id"])
    objectives = [item for item in m.list_assignments(athlete_profile_id)
                  if item.get("assigned_by_profile_id") == coach_id]
    return m.templates.TemplateResponse(
        request=request, name="coaching_athlete.html",
        context={"request": request, "athlete": athlete, "athlete_id": athlete_profile_id, "fights": fights,
                 "notes": m.list_coach_notes(athlete_profile_id, coach_id), "objectives": objectives,
                 "notice": notice[:200]})


@app.get("/coaching/reports/{job_id}", response_class=HTMLResponse)
def coaching_report(request: Request, job_id: str):
    fight = m.get_fight(job_id)
    if not fight:
        raise HTTPException(404)
    coach_id, athlete = _linked_athlete(request, int(fight["profile_id"]))
    return m._read_only_report(request, job_id, "This report is not available.",
                             coach_view={"athlete_id": int(fight["profile_id"]),
                                         "athlete_name": athlete.get("display_name") or "Athlete"})


@app.post("/coaching/athletes/{athlete_profile_id}/notes", dependencies=[Depends(m.require_csrf)])
def coaching_add_note(request: Request, athlete_profile_id: int, body: str = Form(...), job_id: str = Form("")):
    m._enforce_rate_limit(request, "coach-notes", 60, 3600)
    coach_id, _ = _linked_athlete(request, athlete_profile_id)
    text = body.strip()
    if not text:
        return RedirectResponse(f"/coaching/athletes/{athlete_profile_id}", status_code=303)
    fight = m.get_fight(job_id) if job_id else None
    if job_id and (not fight or int(fight["profile_id"]) != athlete_profile_id):
        raise HTTPException(404)
    m.add_coach_note(coach_id, athlete_profile_id, text, job_id or None)
    return RedirectResponse(f"/coaching/athletes/{athlete_profile_id}?" + m.urlencode({"notice": "Note saved."}),
                            status_code=303)


@app.post("/coaching/athletes/{athlete_profile_id}/objectives", dependencies=[Depends(m.require_csrf)])
def coaching_add_objective(request: Request, athlete_profile_id: int, title: str = Form(...), detail: str = Form("")):
    m._enforce_rate_limit(request, "coach-objectives", 60, 3600)
    coach_id, _ = _linked_athlete(request, athlete_profile_id)
    title = title.strip()[:120]
    if not title:
        return RedirectResponse(f"/coaching/athletes/{athlete_profile_id}", status_code=303)
    m.add_assignment(athlete_profile_id, title, detail.strip()[:1000], assigned_by_profile_id=coach_id)
    return RedirectResponse(f"/coaching/athletes/{athlete_profile_id}?" + m.urlencode(
        {"notice": "Objective added. It shows in their Fight Camp missions."}), status_code=303)


# ---- The Gym invite feature was removed (owner, 2026-11-30) ---------------
#
# A gym is one coach account now: its fighters are names on that account's
# roster, and nobody else signs in to it. The old organisation pages (create
# a gym, invite coaches and athletes by email, join, leave) are gone; old
# links go to Fight Camp and the forms answer 404. Stored memberships are kept
# (they appear in a data export) but give nobody access any more.


@app.get("/gym")
@app.get("/gym/invite/{token}")
def gym_removed(request: Request):
    return RedirectResponse("/camp", status_code=301)


@app.post("/gym/create", dependencies=[Depends(m.require_csrf)])
@app.post("/gym/invite", dependencies=[Depends(m.require_csrf)])
@app.post("/gym/invite/{token}/answer", dependencies=[Depends(m.require_csrf)])
@app.post("/gym/members/{member_id}/end", dependencies=[Depends(m.require_csrf)])
def gym_form_removed(request: Request):
    raise HTTPException(404)
