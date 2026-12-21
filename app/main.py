from __future__ import annotations

import io
import ipaddress
import json
import html
import hmac
import logging
import re
from logging.handlers import RotatingFileHandler
import math
import shutil
import threading
import time
import uuid
import os
import hashlib
import secrets
import zipfile
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlsplit, urlunsplit

import cv2
import numpy as np
from fastapi import (BackgroundTasks, Depends, FastAPI, File, Form, HTTPException,
                     Request, UploadFile)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.concurrency import run_in_threadpool
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.sessions import SessionMiddleware
from authlib.integrations.base_client.errors import OAuthError

from app.state import (
    plausible_job_id,
    AnalysisRunLost, AnalysisStateNotPersisted, claim_next_job, create_job, delete_job,
    analysis_run_directory, completed_artifact_directory, persist_completed_job,
    finalize_job_from_worker, get_job, list_jobs, prepare_job_run, record_worker_heartbeat, requeue_failed_run,
    resume_interrupted_job,
    record_worker_refusal, recent_worker_refusal, clear_worker_refusal,
    start_job_run, state_generation, update_job, update_job_for_worker, wake_status, worker_status,
    worker_status_heartbeat_age,
)
from core.auth import (
    authenticate, end_session, hash_password, verify_password, issue_session, normalize_email, register, resolve_session,
    new_password_problem, session_token, token_digest, valid_email, valid_password, COMMON_PASSWORD_MESSAGE,
)
from core import common_passwords
from core.email_typos import TYPO_DOMAINS, suggestion as email_typo_suggestion
from core.db import (
    list_account_sessions, revoke_session_by_id, has_security_event, has_security_event_for,
)
from core.identity import fighter_pair_similarity
from core.kit import alike_reason as kit_alike_reason, kit_similarity
from core.csrf import (
    issue_token as issue_csrf_token, tokens_match as csrf_tokens_match,
    usable_token as usable_csrf_token,
)
from core.config import (
    DATA_ROOT, DATASET, DB_PATH, OUTPUTS, ROOT, RULESET_LABELS, RULESET_SHORT, RULESET_SPORTS, SETTINGS, UPLOADS,
)
from core.annotations import accuracy_summary, export_sequence
from core.model_validation import audit_dataset_split
from core.release_validation import assess_end_to_end_validation, end_to_end_metadata
from core.db import (add_coach_drill, archive_fighter, list_coach_drills, remove_coach_drill, set_pinned_fighter,
                     update_fighter_training)
from core.db import (check_email_verification_code, code_attempts_left, new_account_ids_between,
                     unverified_account_ids_between, update_weekly_email, weekly_email_account_ids)
from core.db import (
    HandleTaken, accept_follow, count_follows, follow_status,
    answer_org_invite, create_org_invite, create_organisation, end_org_membership, gym_athletes_for_coach,
    memberships_of, org_invite_by_token, organisation_members, organisation_owned_by,
    add_coach_note, answer_coach_invite, coach_can_view, coach_invite_by_token, coach_links_for_athlete,
    coach_links_for_coach, create_coach_invite, end_coach_link, list_coach_notes, get_account_by_profile, get_profile_by_handle, search_profiles_by_handle,
    list_follows, remove_follow, request_follow, set_public_profile,
    add_assignment, analysis_allowance, apply_subscription_change, award_points, link_camp_mission, list_camp_missions,
    list_points, list_training_sessions, record_training_session, redeem_points_for_analysis, apply_checkout_event, consume_email_verification_token,
    consume_password_reset_token, password_reset_token_usable, auth_wait, claim_auth_wait, create_auth_wait, finish_auth_waits,
    assign_fighter_to_fight, create_fighter, set_account_type, create_moderation_report, create_oauth_account, delete_account, delete_fight,
    delete_legal_acceptances_for_resource, get_account, get_account_by_email,
    get_account_for_oauth_identity, get_annotations, get_fight, get_fight_review, is_down_check, is_strike_check, get_fighter, get_profile,
    get_report_share, init_db, list_accounts, list_all_fight_storage, list_annotations, list_assignments,
    list_expired_fight_videos, list_fighters, list_fights, list_legal_acceptances, list_moderation_reports,
    link_oauth_identity, list_oauth_identities,
    list_outbound_messages, list_security_events, list_subscription_actions, mark_fight_video_deleted,
    mark_email_verified, mark_outbound_message_sent,
    queue_outbound_message, record_account_signup_acceptance, record_legal_acceptance,
    record_security_event, record_subscription_action, release_analysis, reserve_analysis,
    list_active_report_shares, resolve_moderation_report, revoke_account_sessions,
    revoke_report_shares, save_annotation,
    get_story_share, list_profile_posts, list_profile_story_shares, list_story_shares, revoke_story_shares,
    set_story_on_profile, story_share,
    save_email_verification_token, save_email_change_token, consume_email_change_token, pending_email_change, save_fight, save_password_reset_token, save_report_share,
    set_guardian_approval_status,
    set_account_status, set_annotation_sequence,
    page_view_summary, plan_interest_counts, plans_wanted_by, policies_outdated,
    clear_expired_plan_overrides, decline_plan_request, grant_plan, pending_plan_requests, set_plan_override,
    record_page_view, record_plan_interest, record_policy_reacceptance,
    set_fight_review_status, toggle_assignment, update_cookie_preferences, set_fight_details, clean_fight_name,
    update_marketing_consent, update_password_hash, update_profile,
)
from core.evidence_trust import accepted_model_event, report_evidence_trust
from core.fight_stats import normalize_outcome, summarize_fight_events
from core.coaching import POSE_DIMENSIONS, build_coaching, build_training_plan, coaching_gaps
from core.coaching import MIN_EFFECT as COACHING_MIN_EFFECT
from core.coaching import BACKING_MIN_SECONDS, CIRCLING_LINE, PACE_FADE_LINE
from core.bounces import check_mailboxes as check_bounce_mailboxes
from core import referrals
from core.db import (correct_unverified_email, last_security_event_at, points_since, record_email_bounce,
                     referral_inviter_ids,
                     referred_accounts, set_referred_by)
from core.drills import (EXPERIENCE, STANCES, TRAINS_WITH, clean_setup, drill_progress, drill_steps, personalize)
from core.guard import reconcile_report_guard
from core.generalship import movement_comparison
from core.fight_presence import attach_plausibility
from core.features import FEATURES
from core.features import is_on as feature_is_on
from core.features import status as feature_status
from core.payments import comparison_rows as plan_comparison, roster_capacity, PLANS, offered_plans, allowance_column, allowance_text, cancel_subscription_at_period_end, create_checkout, effective_plan_key, plan_for_key, subscription_change, verify_webhook
from core.legal import LEGAL_DOCUMENTS, launch_readiness, resolve_document
from core import social, worker_alerts
from core.notifications import EmailNotSent, deliver_email, email_settings_problem, send_transactional_email
from core.progress_insights import build_progress
from core.progress_view import stage_view
from core.scoring import ruleset_hint, score_explanation
from core.selection_check import pair_verdict
from core.quality_guardian import inspect_video_quality
from core.metric_catalog import BY_KEY as METRIC_CATALOG, EXPERIMENTAL_NOTE, evidence_limitations, readings as metric_readings
from core.crossings import anchors_from_answers
from core.chunked_upload import (
    ChunkedUploadError, StoredUpload, append as append_chunk, begin as begin_chunked,
    discard as discard_chunked, extend_lease, finalise as finalise_chunked,
    load as load_chunked, release_idle_sessions as release_idle_chunked_sessions,
)
from core.css_minify import minify as minify_css
from core.preflight_client import client_thresholds
from core.report_visuals import build as report_visuals
from core.movement_graphs import build as movement_graphs, compare as movement_graphs_compare
from core.upload_security import (
    FIGHT_VIDEO_ACCEPT, FIGHT_VIDEO_EXTENSIONS, FIGHT_VIDEO_LABEL,
    UploadBodyLimitMiddleware, UploadCapacityError, is_fight_upload, limit_upload_route, looks_like_video,
    scan_upload,
    reserve_upload_storage, release_upload_storage, pending_upload_status,
)
from core import sport_check
from core import strike_marks
from core.fight_stats import _deduplicate as _deduplicate_strikes
from core.ground import STRIKING_SPORTS, looks_like_grappling
from core.camp import (
    DAILY_COUNTED_SESSIONS, IMPROVED_POINTS, MISSION_DONE_POINTS, REDEEM_COST, REDEEM_PER_MONTH,
    SESSION_POINTS, camp_standing,
    fight_camp_missions, mission_board, mission_result, missions_from_report, next_step, paid_sessions_on,
    recurring_faults,
    points_history,
)
from core.training_check import check_training_video
from core.share_image import preview_png as story_preview_png
from core.count_plausibility import counts_implausible
from core.report import (
    build_preliminary_scorecard, identity_failure, identity_verdict, kick_minimum_check, observed_summary,
    ESTIMATE_NOTE, STRIKE_COUNTS_PRECISION_VALIDATED, STRIKE_COUNTS_PUBLISHED, published_families,
    strike_numbers_shown,
    coaching_moments, did_well, fix_first, more_training, not_a_fight, not_a_fight_reason, refresh_identity_integrity, share_card,
    unattributed_kick_total, withhold_for_sideways,
)
from core.retention import (
    GUEST_RETENTION_HOURS, cleanup_abandoned_processing_files, cleanup_expired_guest_jobs,
    guest_job_valid,
)
from core import training_consent
from app import admin_overview
from app import weekly_email
from app import first_video_email
from app import comeback_email
from core.scout import scout
from core.share_pose import best_pose
from app import site_backup
from app import qa_fighters
from app import accuracy as accuracy_answers
from app.fight_lab import build as build_fight_lab
from app.guard_check import is_guard_check
from app.progress_periods import period_summary
from core.build_info import ANALYSIS_VERSION, analysis_fingerprint, code_differences, engine_name, release_version, result_check
from core.orientation import needed_turn, tag_rotation
from core.stat_sheet import build_stat_sheet
from core.person_detect import cut_at_side, detect_people as detect_people_in_frame, find_clear_moment, looks_like_referee, pair_score
from core.scoring import RULESETS, SPORTS, deduplicate_scoring_events, event_legality, is_verified_scoring_event, normalize_ruleset, score_fight, sport_counted_families, sport_of, sport_unobserved, coverage_note
from core.sport_policy import counting_policy
from core.sport_profiles import SPORT_IDENTITIES, sport_identity
from core.coaching import count_of
from core.squad import build_squad_view, compare_movement, compare_with_previous, fight_choice_label, fight_choice_stamp, fight_title
from core.squad import movement_value as squad_movement_value
from core.social_auth import SOCIAL_AUTH
from core.types import AnalysisRequest, StrikeEvent
from core.video import (
    detect_shot_changes, ffmpeg_frame, get_video_info, has_video_stream, normalize_container, opencv_decodes,
    playback_file, probe_upload, quarter_turn, read_frame, remove_derivative, rotate_frame,
    selection_frame,
)
from core.video import _ffmpeg_exe

# No public API documentation. /openapi.json, /docs and /redoc were reachable
# signed out and listed every route - /admin/*, /api/worker/claim, the dataset
# and worker-job endpoints - which is a map for anyone probing the site and
# documents nothing a visitor can use. An administrator can still read the
# schema at /admin/openapi.json (see admin_openapi below).
app = FastAPI(title="WarriorIQ", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)
app.add_middleware(UploadBodyLimitMiddleware)
_oauth_cookie_secure = SETTINGS.public_base_url.lower().startswith("https://")
def _session_secret() -> str:
    """A signing key that survives a restart and is shared across processes.

    This used to fall back to secrets.token_urlsafe(48) when the setting was
    missing, which reads as a safe default and is not one: the key is what
    signs the OAuth state cookie, so a fresh key per process means a sign-in
    begun on one worker cannot be finished on another, and every restart
    invalidates every login in flight. The symptom is an intermittent "the
    identity provider could not verify this sign in" that no amount of
    checking the provider's console explains.

    Set WARRIORIQ_OAUTH_STATE_SECRET in production. Without it, a key is
    generated once and kept beside the database so that at least it is stable
    for this host, and the warning says what to do.
    """
    configured = (SETTINGS.oauth_state_secret or "").strip()
    if configured:
        return configured
    path = DATA_ROOT / "session-secret.txt"
    try:
        if path.exists():
            stored = path.read_text(encoding="utf-8").strip()
            if stored:
                return stored
        generated = secrets.token_urlsafe(48)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Created exclusively: several server processes start together
        # (run.py worker_count), and each writing its own key would leave
        # them signing with different ones. The first wins; the rest read it.
        try:
            descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            for _ in range(50):
                stored = path.read_text(encoding="utf-8").strip()
                if stored:
                    return stored
                time.sleep(0.02)
            raise OSError("session secret file stayed empty")
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(generated)
        logging.getLogger("warrioriq").warning(
            "WARRIORIQ_OAUTH_STATE_SECRET is not set; generated one at %s. "
            "Set it in the environment instead - a key on disk is fine for a "
            "single host and wrong the moment there is a second one.", path)
        return generated
    except OSError:
        logging.getLogger("warrioriq").error(
            "WARRIORIQ_OAUTH_STATE_SECRET is not set and %s is not writable. "
            "Falling back to a per-process key: sign-in will fail whenever a "
            "callback lands on a different process than the one that started "
            "it, and after every restart.", path)
        return secrets.token_urlsafe(48)


app.add_middleware(
    SessionMiddleware,
    secret_key=_session_secret(),
    session_cookie="warrioriq_oauth",
    max_age=600,
    same_site="none" if _oauth_cookie_secure else "lax",
    https_only=_oauth_cookie_secure,
)


def _register_routes_from(module_name: str):
    """Run a route module so it registers its routes on `app` here, in their old order.

    Re-run, not just imported, when it already was: reloading app.main (tests do)
    builds a new `app`, and a module Python has already imported would not run
    again to register on it.
    """
    import importlib
    import sys

    module = sys.modules.get(module_name)
    return importlib.reload(module) if module is not None else importlib.import_module(module_name)


# Profile photos and videos (2026-11-15). They used to be saved in
# app/static/profile/ and served by the public static mount at guessable
# names ("profile_<id>.jpg"), whatever the profile's visibility - a minor's
# included. New ones are saved here, outside anything served, and every one is
# served by /profile-media/, which applies the same rules as the athlete page.
PROFILE_MEDIA = DATA_ROOT / "profile_media"
LEGACY_PROFILE_MEDIA = ROOT / "app" / "static" / "profile"
_PROFILE_MEDIA_NAME = re.compile(r"^profile(_video)?_(\d+)\.(jpg|jpeg|png|webp|mp4|mov|m4v|webm)$")


class _PublicStaticFiles(StaticFiles):
    """The static mount, minus the profile media left in it by older uploads."""

    async def get_response(self, path: str, scope):
        # Decided on the file that would be opened, not on the path text:
        # "/static/%2e%2e/static/profile/x.jpg" reaches here as
        # "../static/profile/x.jpg", which does not start with "profile/",
        # yet resolves back inside the served folder (security review, PR #232).
        served = os.path.realpath(str(self.directory))
        private = os.path.join(served, "profile")
        target = os.path.realpath(os.path.join(served, path))
        if target == private or target.startswith(private + os.sep):
            raise HTTPException(404)
        return await super().get_response(path, scope)


app.mount("/static", _PublicStaticFiles(directory=str(ROOT / "app" / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT / "app" / "templates"))


def _profile_media_url(value: str | None) -> str | None:
    """The address a stored profile photo or video is served at.

    Older rows say /static/profile/<name>; their file is still where it was
    and is now served through /profile-media/<name> like a new one.
    """
    if value and value.startswith("/static/profile/"):
        return "/profile-media/" + value.rsplit("/", 1)[-1]
    return value


def _fight_moment(value: str | None, with_time: bool = True) -> str:
    """A stored timestamp as a person reads it.

    Pages were printing the ISO string straight out of the database -
    "2026-09-14T15:52:56.914959+00:00" on /profile - beside a raw ruleset
    enum. Rendered in UTC here and relabelled to the reader's own zone by
    the script in base.html, which is why the markup is a <time> element.

    The audit expected a `timezone` cookie to read; there is none, and there
    is no timezone handling anywhere in the app. The browser already knows,
    so nothing has to be stored to ask it.
    """
    if not value:
        return "—"
    try:
        moment = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return str(value)[:10]
    day = f"{moment.day} {moment:%b %Y}"
    return f"{day}, {moment:%H:%M}" if with_time else day


def _ruleset_label(value: str | None) -> str:
    """"KICK_LIGHT" is a database value, not a thing to show somebody."""
    key = str(value or "").strip()
    if not key:
        return "—"
    # Some callers hand over a label already (core/progress_insights._point);
    # title-casing it again printed "Mma (Standing Exchanges)" (QA, 2026-10-07).
    if key in _RULESET_LABEL_VALUES:
        return key
    return RULESET_LABELS.get(key, key.replace("_", " ").title())


_RULESET_LABEL_VALUES = frozenset(RULESET_LABELS.values())


templates.env.filters["fight_moment"] = _fight_moment
templates.env.filters["profile_media"] = _profile_media_url


def _date_search_terms(value: str | None) -> str:
    """A fight's date in the ways somebody might type it into a search.

    QA, 2026-10-07: cards read "OCT 7 2026" but only "7 oct" matched; "oct
    7", "2026-10-07" and "october" found nothing. The page adds the date as
    the viewer's browser shows it, in their own time zone (history.html);
    this covers the stored (UTC) date for the rest.
    """
    try:
        moment = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
    except ValueError:
        return ""
    day, month, year = moment.day, moment.month, moment.year
    short, long = moment.strftime("%b").lower(), moment.strftime("%B").lower()
    forms = [f"{day} {short} {year}", f"{short} {day} {year}", f"{day} {long} {year}", f"{long} {day} {year}",
             f"{year}-{month:02d}-{day:02d}", f"{day:02d}/{month:02d}/{year}", f"{month:02d}/{day:02d}/{year}",
             f"{day}/{month}/{year}", f"{month}/{day}/{year}", f"{day}.{month}.{year}", f"{day:02d}.{month:02d}.{year}"]
    return " | ".join(forms)


templates.env.filters["date_search_terms"] = _date_search_terms
# "1 attempt", never "1 attempts": {{ n|count_of('attempt') }}.
templates.env.filters["count_of"] = count_of
templates.env.filters["ruleset_label"] = _ruleset_label


def _asset_version() -> str:
    """A cache key that changes whenever a stylesheet or script changes.

    base.html used to carry a hand-typed "?v=20260906-simple1". It never
    changed, so every CSS and JS deploy was invisible to anyone who had already
    visited: their browser kept serving the old stylesheet against the new
    markup, which looks like the site broke rather than like a stale cache.

    Hashing the files themselves means the token moves on its own with every
    real change and stays put when nothing changed, so caches still do their
    job between deploys.

    The contents, not the modification time. This read st_mtime_ns, and the
    deploy copies the tree with `cp -R` (see .cpanel.yml), which writes a fresh
    mtime on every file whether or not it changed. So the token moved on every
    single deploy and threw away the stylesheet cache of everybody who had ever
    visited - the exact opposite of the sentence above it, and the reason this
    was worth fixing on a host where the server already answers in 8 to 27
    seconds against an application that takes 25 to 46 milliseconds.

    Reading 231 KB of CSS and JS at import costs about a millisecond and
    happens once per process.
    """
    digest = hashlib.sha256()
    static_dir = ROOT / "app" / "static"
    for path in sorted(static_dir.glob("*.css")) + sorted(static_dir.glob("*.js")):
        try:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        except OSError:
            continue
    return digest.hexdigest()[:12]


ASSET_VERSION = _asset_version()
templates.env.globals["asset_version"] = ASSET_VERSION
# The picker filter and the sentence under it both come from the one tuple in
# core.upload_security, so neither can drift from what the server accepts.
templates.env.globals["fight_video_accept"] = FIGHT_VIDEO_ACCEPT
templates.env.globals["fight_video_label"] = FIGHT_VIDEO_LABEL
templates.env.globals["allowance_column"] = allowance_column
templates.env.globals["chunked_upload_enabled"] = SETTINGS.chunked_upload_enabled
# The owner's "analysis paused" notice (app/analysis_pause.py), read when a page
# shows it rather than passed through every route's context.
templates.env.globals["analysis_pause_notice"] = lambda: _analysis_pause_notice()
# "Sport · Date" or the event name, the library's own title (core/squad.py).
templates.env.filters["fight_title"] = fight_title
templates.env.globals["analysis_chip_label"] = lambda job: analysis_chip_label(job)
templates.env.globals["fight_video_extensions"] = sorted(FIGHT_VIDEO_EXTENSIONS)
# The pre-upload check compares footage against the same numbers the worker's
# probe uses, rather than a second set copied into JavaScript.
templates.env.globals["preflight_limits"] = json.dumps(client_thresholds())
# The long edge below which a video counts as small (_small_video), for the
# upload page to say so when the file is chosen, before it is sent.
templates.env.globals["low_resolution_edge"] = int(SETTINGS.low_resolution_edge)
# One name, one definition and one reference per measurement, so the report
# cannot call the same number three things in three sections.
templates.env.globals["metric_catalog"] = METRIC_CATALOG
# One label for every measurement not yet checked against labelled clips
# (core/metric_catalog.py experimental; audit 2026-10-14, #5).
templates.env.globals["experimental_badge"] = Markup(
    '<span class="badge-experimental" title="Not yet checked against hand-labelled fight clips">Experimental</span>')
templates.env.globals["experimental_note"] = EXPERIMENTAL_NOTE
# The movement comparison is decided at render time, so reports saved with a
# "10-10" movement scorecard are shown without one (core/generalship.py).
templates.env.globals["movement_comparison"] = movement_comparison
# Why a coaching card is empty, in one place (core/coaching.py coaching_gaps).
templates.env.globals["coaching_gaps"] = coaching_gaps
# The report's top card: the one fault, its moment and its drill (core/report.py).
templates.env.globals["fix_first"] = fix_first
templates.env.globals["more_training"] = more_training
templates.env.filters["faq_entities"] = lambda pairs: [
    {"@type": "Question", "name": q, "acceptedAnswer": {"@type": "Answer", "text": a}} for q, a in pairs]
templates.env.globals["invite_info"] = lambda request: _invite_info(_account(request))
templates.env.globals["personalize_drill"] = personalize


def _sender_address() -> str:
    """The address our mail comes from, for "add us to your contacts"."""
    from email.utils import parseaddr

    configured = os.getenv("WARRIORIQ_EMAIL_FROM", "").strip() or os.getenv("WARRIORIQ_SMTP_USERNAME", "").strip()
    return parseaddr(configured)[1] or "noreply@warrioriq.eu"


templates.env.globals["sender_address"] = _sender_address
templates.env.globals["scout"] = scout
templates.env.globals["fight_lab"] = build_fight_lab
templates.env.globals["did_well"] = did_well
# Missing measurements, each reason once (core/metric_catalog.py).
templates.env.globals["evidence_limitations"] = evidence_limitations
# What is switched on, for every page that describes the product
# (core/features.py): marketing, meta description, pricing and reports.
templates.env.globals["features"] = feature_status()
templates.env.filters["metric_readings"] = metric_readings
# Pressure 0-100, centre as a percentage, footwork in body lengths a second:
# the units the report and Progress already use. See core.squad.movement_value.
templates.env.filters["movement_value"] = squad_movement_value

# Every page pulled eight separate stylesheets, so a phone opening WarriorIQ
# made eight blocking round trips to a shared host before it could paint
# anything. They are concatenated here instead, at import, with no build step.
#
# Two bundles rather than one, because base.html puts {% block head %} between
# these groups: a page's own stylesheet has to land after the first group and
# before the second, or the cascade changes and pages restyle themselves. Two
# requests instead of eight keeps the order identical.
CSS_BUNDLES: dict[str, tuple[str, ...]] = {
    "base": ("style.css", "navigation.css", "fixes.css", "product.css", "system.css"),
    # a11y.css is last, and has to stay last: it sets floor values for tap
    # targets and control font size that must win over whatever a component
    # asked for, and load order is how they do that without !important.
    # glass.css is the 2026-10-28 look: it restyles what comes before it.
    # walkthrough.css (2026-11-16) adjusts spacing and alignment on top of glass.
    # interaction.css (2026-11-24): the one button and motion layer, after
    # everything it replaces.
    # corner.css (2026-11-25): the home page's "Corner Light" look on every
    # page - Archivo headings, a flat navy ground with no glow.
    "shell": ("premium.css", "motion.css", "redesign.css", "glass.css", "walkthrough.css", "corner.css",
              "interaction.css", "a11y.css"),
}


def _build_css_bundle(names: tuple[str, ...]) -> str:
    parts = []
    for name in names:
        path = ROOT / "app" / "static" / name
        try:
            parts.append(f"/* {name} */\n{path.read_text(encoding='utf-8')}")
        except OSError:
            LOGGER.warning("css_bundle_missing file=%s", name)
    # Concatenated, then squeezed. Both happen once, at import: 216 KB of
    # stylesheet reached every page on a site whose heaviest page carries
    # one image. The files stay readable on disk; only what goes over the
    # wire is shrunk, and core/css_minify.py is deliberately timid about
    # what it will touch.
    joined = "\n".join(parts)
    return minify_css(joined) if SETTINGS.css_minify_enabled else joined


CSS_BUNDLE_TEXT = {key: _build_css_bundle(names) for key, names in CSS_BUNDLES.items()}
executor = ThreadPoolExecutor(max_workers=1)
try:
    init_db()
except Exception:                                                       # noqa: BLE001
    # A locked or briefly unreachable database must not stop the process from
    # starting: every query calls init_db() again, so the first request after
    # the lock clears migrates as usual. Failing here took every page down,
    # static ones included (walkthrough, 2026-11-16; app/startup_guard.py).
    logging.getLogger("warrioriq").exception("startup_db_init_failed: will retry on first query")

SESSION_COOKIE = "warrioriq_session"
GUEST_COOKIE = "warrioriq_guest"
ACTIVE_ANALYSIS_COOKIE = "warrioriq_active_analysis"
ACTIVE_SPORT_COOKIE = "warrioriq_sport"
LAST_COMPLETED_ANALYSIS_COOKIE = "warrioriq_last_completed_analysis"
COOKIE_PREFERENCES_COOKIE = "warrioriq_cookie_preferences"
CSRF_COOKIE = "warrioriq_csrf"
# Routes that a browser never posts to, and that therefore cannot carry a
# token: the worker authenticates with a bearer token compared in constant
# time, and Stripe signs its webhook body. Both are checked before anything
# happens, so a forged request from a browser fails there instead. Exempting
# them is not a hole; requiring a cookie-derived token from a machine client
# that has no cookies would simply break them.
CSRF_EXEMPT_PREFIXES = ("/api/worker/", "/stripe/")
# The OAuth callback is a cross-site POST *by design*: providers using the
# form_post response mode post the result straight from their own origin, so it
# can never carry a token of ours. It has the defence the OAuth spec prescribes
# instead - a `state` value signed into the session cookie, matched against the
# provider and refused after 600 seconds, all before anything happens. This is
# an exact path, not a prefix, because /auth/{provider}/start posts from our
# own form and must stay protected.
CSRF_EXEMPT_PATHS = ("/auth/{provider}/callback",)
_last_guest_cleanup = 0.0
_last_saved_video_cleanup = 0.0
_rate_windows: dict[str, list[float]] = {}
MAX_FIGHT_BYTES = SETTINGS.max_fight_bytes
MAX_PROFILE_PHOTO_BYTES = 15 * 1024 * 1024
MAX_PROFILE_VIDEO_BYTES = 500 * 1024 * 1024
limit_upload_route("/profile", MAX_PROFILE_PHOTO_BYTES + MAX_PROFILE_VIDEO_BYTES)
_progress_report_cache: dict[str, tuple[int, dict]] = {}
LOGGER = logging.getLogger("warrioriq")


def _configure_logging() -> None:
    """Give the application's warnings somewhere to land.

    Every logger here was created and none was ever given a handler, so Python
    fell back to writing warnings at stderr - which under Passenger goes to a
    log this host has not written to since August. The result was that the one
    line naming why a sign-in failed, or why an email was not sent, existed in
    the code and was visible nowhere, and every failure had to be reverse
    engineered from outside the server.

    Writes beside the database, which is by definition a directory this account
    can write to. A failure to open the file must never take the site down with
    it: no log is bad, no site is worse.
    """
    logger = logging.getLogger("warrioriq")
    logger.setLevel(logging.INFO)
    if any(getattr(handler, "_warrioriq_file", False) for handler in logger.handlers):
        return
    target = os.getenv("WARRIORIQ_LOG_FILE", "").strip()
    path = Path(target) if target else DATA_ROOT / "warrioriq.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    except OSError as exc:
        logging.getLogger().warning("warrioriq_log_unavailable path=%s error=%s", path, type(exc).__name__)
        return
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    handler._warrioriq_file = True
    logger.addHandler(handler)
    logger.propagate = False


_configure_logging()

# Every page that may be indexed, and - because sitemap_xml is built from this
# same tuple - every page offered to a crawler. They were two hand-maintained
# lists with the same contents, which is how /analyze came to be missing from
# both: the sport setup pages carry a unique title, description and body per
# sport and are the natural landing page for "kickboxing fight analysis", but
# they were served noindex,nofollow with no canonical URL and were absent from
# the sitemap. One list, so a page cannot be offered to a crawler that the
# page itself then refuses.
PUBLIC_INDEX_ROUTES = (
    "/", "/pricing", "/privacy", "/legal", "/terms", "/cookies",
    "/acceptable-use", "/refunds", "/video-upload-policy", "/sports-medical-disclaimer",
    "/eula", "/dmca", "/accessibility", "/ai-transparency", "/security",
    "/subprocessors", "/contact", "/kickboxing-fight-analysis", "/k1-fight-analysis",
    "/fight-video-analysis-for-coaches", "/how-to-record-a-fight-for-analysis",
    "/muay-thai-fight-analysis", "/mma-fight-analysis",
    "/boxing-fight-analysis", "/taekwondo-fight-analysis", "/ai-sparring-analysis",
    "/keep-your-guard-up-drill", "/balance-after-kicking-drill", "/ring-centre-control-drill",
    "/forward-pressure-drill", "/footwork-drill-for-fighters",
    "/how-to-analyse-a-fight-video", "/how-fights-are-scored", "/fight-pace-drill", "/cut-angles-drill",
    "/analyze", "/analyze/kickboxing", "/analyze/boxing", "/analyze/muay_thai",
    "/analyze/taekwondo", "/analyze/mma", "/scorer",
)
# Pages where the sport chip is noise rather than navigation. Kept next to the
# other route groupings so it is obvious there are three of them. Plans,
# Progress and Coach used to be listed too, which made the header change shape
# between the main workspace tabs - the chip appeared on Analyze and the fight
# library and vanished on the three tabs beside them.
# Empty: the header is the same on every page (D8, QA 2026-10-11). Hiding the
# sport selector on /profile and /settings made the menu jump between pages.
# Kept as a setting rather than deleted so the mechanism stays in one place.
SPORT_IRRELEVANT_PREFIXES: tuple[str, ...] = ()
PRIVATE_ROUTE_PREFIXES = (
    "/api/", "/frame/", "/select/", "/pending/", "/progress/", "/result/", "/replay/", "/review/",
    "/media/", "/fighter-portrait/", "/selection-image/", "/live-frame/", "/dashboard", "/history",
    "/compare", "/coach", "/camp", "/profile", "/validation", "/s/", "/share/", "/shares/",
    "/account/", "/settings/", "/admin", "/checkout/", "/stripe/", "/purchase/",
    "/auth/", "/guardian",
    # Pages whose address carries a secret token, and the gym pages
    # (2026-11-15): a counted path is stored in page_views and shown on /admin.
    "/gym", "/reset-password/", "/verify-email/",
)
# The only pages the Google tag may load on (QA, 2026-10-07: it loaded on every
# page, private reports included, and its Google Ads destination sent the full
# report URL in a page-view ping before any consent). Public marketing pages
# only - no sign-in, account, upload, report, share or legal page - and only
# after the visitor accepts analytics (google_tag_allowed).
GOOGLE_TAG_PATHS = frozenset({
    "/", "/pricing", "/kickboxing-fight-analysis", "/k1-fight-analysis",
    "/fight-video-analysis-for-coaches", "/how-to-record-a-fight-for-analysis",
})


def google_tag_allowed(path: str, cookie_preferences: dict) -> bool:
    """Whether this response may load the Google tag at all."""
    if not (SETTINGS.analytics_measurement_id or SETTINGS.gtm_container_id):
        return False
    if path.startswith(PRIVATE_ROUTE_PREFIXES) or path not in GOOGLE_TAG_PATHS:
        return False
    return bool((cookie_preferences or {}).get("analytics"))


# Private areas robots.txt does not name. Listing them there advertised the
# admin console, validation tooling and payment webhook to anyone who reads the
# file (QA, 2026-09); they are kept out of search by the X-Robots-Tag header
# every private response carries instead (_apply_response_headers).
UNADVERTISED_PRIVATE_PREFIXES = ("/admin", "/validation", "/stripe/")

SEARCH_GUIDES = {
    "kickboxing-fight-analysis": {
        "title": "Kickboxing Fight Analysis for Athletes & Coaches | WarriorIQ",
        "description": "Learn how WarriorIQ turns kickboxing fight video into evidence-linked replay, measured performance insights and practical training priorities.",
        "eyebrow": "Kickboxing fight analysis",
        "heading": "Turn a full fight into a clearer next session.",
        "intro": "WarriorIQ helps kickboxers and coaches review what the footage can actually support. It follows both selected fighters, separates measured observations from uncertain action labels, and links useful findings back to the video.",
        "sections": [
            {"title": "What a useful fight review should answer", "body": "A good review should show where the athlete was effective, where position or timing broke down, and which moments deserve another look. WarriorIQ keeps fighter identity, round context and evidence coverage visible so a number never appears without context.", "items": ["Movement, guard and balance observations", *(["Ruleset-aware supported actions"] if feature_is_on("strike_counts") else []), "Round-by-round performance context", "Evidence replay and fighter-specific training priorities"]},
            {"title": "What happens when the footage is unclear", "body": "Fast exchanges, camera movement, obstructions and low light can limit any video model. WarriorIQ does not invent strikes to fill a report. Unsupported claims are withheld or presented as review candidates, while tracking and pose coverage remain visible."},
            {"title": "Built for training, not official judging", "body": (
                "The scorecard is an evidence-gated training estimate. It is designed to help athletes and coaches structure review; it does not replace licensed officials or the governing rules of an event."
                if feature_is_on("scoring") else
                "WarriorIQ does not score fights yet: score estimates are coming once strikes can be counted accurately. When they arrive they will be training estimates, not a replacement for licensed officials or the governing rules of an event.")},
        ],
        "faqs": [
            {"question": "Can WarriorIQ analyse sparring as well as competition footage?", "answer": "Yes. Sparring and competition footage are analysed the same way."},
            {"question": "Does WarriorIQ analyse both fighters?", "answer": "Yes. Both fighters are tracked for identity and fight context, while the selected focus fighter receives the deeper coaching report and training plan."},
        ],
        "related": [("K-1 fight analysis", "/k1-fight-analysis"), ("Record better analysis footage", "/how-to-record-a-fight-for-analysis")],
    },
    "k1-fight-analysis": {
        "title": "K-1 Fight Analysis and Video Review | WarriorIQ",
        "description": ("Review K-1 fight video with ruleset-aware evidence, fighter tracking, round context, coaching priorities"
                        + (" and replayable key moments." if feature_is_on("key_moments") else " and a skeleton replay.")),
        "eyebrow": "K-1 video review",
        "heading": "Review a K-1 fight with the ruleset in view.",
        "intro": "K-1 review needs more than a generic strike counter. WarriorIQ keeps punches, kicks and permitted knee actions in the selected ruleset context while suppressing unsupported contact and scoring claims.",
        "sections": [
            {"title": "Ruleset-aware evidence", "body": ("Select K-1 before analysis so " + ("legality checks and " if feature_is_on("illegal_moves") else "") + "report wording use the correct style. The event promoter or federation remains the authority for the exact rules used in a particular bout."), "items": ["Separate fighter attribution", *(["Outcome labels only when supported"] if feature_is_on("strike_counts") else []), "Round and interruption context", *(["Illegal-action review kept separate from supported scoring evidence"] if feature_is_on("illegal_moves") else ["Illegal-move flags are coming"])]},
            {"title": "A replay your coach can use", "body": (
                "Supported moments link back to the contact time and replay begins just before the event, giving the coach enough context to see the setup, defensive response and exit."
                if feature_is_on("key_moments") else
                "The replay draws both fighters' skeletons over the video, and coaching points link to the seconds they were measured at. Strike-by-strike key moments are coming.")},
            {"title": "Honest limits", "body": "A high tracking percentage is observation coverage, not proof that every action label is correct. WarriorIQ shows the difference and withholds a score when the available evidence is not strong enough."},
        ],
        "faqs": [
            {"question": "Does the analysis replace a K-1 judge?", "answer": "No. It is a training and video-review tool, not an official judging system."},
            {"question": "What camera angle works best?", "answer": "Use a stable, elevated ringside angle that keeps both fighters fully visible with minimal obstruction."},
        ],
        "related": [("Kickboxing fight analysis", "/kickboxing-fight-analysis"), ("Fight analysis for coaches", "/fight-video-analysis-for-coaches")],
    },
    # The page for coaches and gyms (owner, 2026-12-05, from the positioning
    # review: gym plans deserve their own pitch). Every line is something the
    # product does now; the plans section is added per request from PLANS
    # (_coach_plans_section), so prices cannot drift from /pricing.
    "fight-video-analysis-for-coaches": {
        "title": "Fight Video Analysis for Coaches and Gyms | WarriorIQ",
        "description": "Keep every fighter's fights on one roster, add your own drills and assignments, share reports privately, and onboard junior athletes with guardian approval.",
        "eyebrow": "For coaches and gyms",
        "heading": "Every fighter's fights, in one corner.",
        "intro": "WarriorIQ keeps your team's fights on one roster. Each fight is analysed for both fighters, each athlete gets a training plan from their own rounds, and you add your own drills and assignments on top, without pretending uncertain detections are facts.",
        "sections": [
            {"title": "One roster for the team", "body": "Add each fighter once and file every fight under the right one. The squad view shows each fighter's trends, fight by fight, so you can see who is improving and where to spend the next session.", "items": ["A roster of your fighters", "Each fight filed under the right fighter", "Squad view and per-fighter trends", "Saved-fight progress for every athlete"]},
            {"title": "From report to session plan", "body": "The focused athlete receives coaching priorities and a training plan built from that fight's supported weaknesses. The plan is not copied between fighters, and you adapt it to the athlete's level, health and competition calendar.", "items": ["Evidence-linked review moments", "Fighter-specific strengths and priorities", "Practical drill prescriptions"]},
            {"title": "Your drills and assignments", "body": "Add your own drills to a fighter's training, next to the ones from their report, and set assignments they work through between sessions. Athletes with their own account can link it to you, so their fights reach you without passing videos around.", "items": ["Your own drills on a fighter's plan", "Assignments between sessions", "Athletes link their accounts to their coach", "Notes and objectives per athlete"]},
            {"title": "Junior athletes", "body": f"Accounts are open to every age. Under {SETTINGS.minimum_account_age}, a parent or guardian approves the account by email before any fight is uploaded. Footage of junior athletes needs the uploader to hold the rights to it and the parent or guardian's permission, and footage with anyone under 18 in it is never used to train WarriorIQ."},
            {"title": "Share carefully", "body": "Saved reports are private by default. On Coach and Gym plans you can share time-limited report links; a shared link shows the report summary without the video, the filename or the fighters' names."},
        ],
        "faqs": [
            {"question": "Can I compare an athlete across fights?", "answer": "Yes, when the fights are filed under the same fighter: their progress view follows them fight by fight, as far as each fight's observations allow."},
            {"question": "Will every report contain a scorecard?", "answer": (
                "No. A scorecard is withheld when both fighters were not analysed or the evidence gates are not met."
                if feature_is_on("scoring") else
                "Not yet. Score estimates are coming once strikes can be counted accurately; reports show measured movement, guard, balance and coaching until then.")},
        ],
        "related": [("Kickboxing fight analysis", "/kickboxing-fight-analysis"), ("Record better analysis footage", "/how-to-record-a-fight-for-analysis"), ("See the plans", "/pricing")],
    },
    # Muay Thai and MMA (owner's brief, 2026-11-14: SEO pages, limited to what
    # the analysis does). What is not observed comes from core.sport_policy
    # (sport_unobserved); tests/test_seo_guides.py keeps the two in step.
    "muay-thai-fight-analysis": {
        "title": "Muay Thai Fight Analysis from Video | WarriorIQ",
        "description": "Upload a Muay Thai fight or sparring video. WarriorIQ follows both fighters and measures movement, guard, balance and pressure, round by round, with honest limits on what video can show.",
        "eyebrow": "Muay Thai fight analysis",
        "heading": "Review a Muay Thai fight with the evidence in view.",
        "intro": "WarriorIQ follows both fighters through the whole video and measures how each one moved: ring position, pressure, guard and balance, round by round. It says plainly what it cannot see in Muay Thai yet, instead of filling the gap with guesses.",
        "sections": [
            {"title": "What is measured", "body": "Both fighters are tracked from one tap on each at the start. The detailed report goes to the fighter you choose, with the opponent kept as context.", "items": ["Movement and ring-centre position", "Pressure: who walks forward and who gets backed up", "Guard (experimental) and post-action balance", *(["Punches, kicks and knees, as rough estimates"] if feature_is_on("strike_counts") else []), "A four-week training plan from your own numbers"]},
            {"title": "What it does not see yet", "body": "Elbow strikes, clinch dominance and sweeps are not observed, so professional stadium-style scoring, where the clinch and sweeps carry weight, is not judged. The report says so rather than estimating them."},
            {"title": "Training, not judging", "body": "Everything is for review and training. WarriorIQ is not an official judge, and any score estimate is a training estimate, never an event result."},
        ],
        "faqs": [
            {"question": "Does it work on sparring and pad rounds?", "answer": "Sparring is analysed like a fight. For pad work or shadowboxing with one person, choose Solo session to get movement, guard and balance for that person only."},
            {"question": "What footage works best?", "answer": "A stable, wide view with both fighters head to feet. Film from outside the ropes at chest height or higher, and avoid zooming and panning."},
        ],
        "related": [("Kickboxing fight analysis", "/kickboxing-fight-analysis"), ("Record better analysis footage", "/how-to-record-a-fight-for-analysis")],
    },
    "mma-fight-analysis": {
        "title": "MMA Fight Analysis from Video | WarriorIQ",
        "description": "Upload an MMA fight or sparring video. WarriorIQ follows both fighters and measures stand-up movement, pressure and time on the ground, round by round, with honest limits on what it cannot see yet.",
        "eyebrow": "MMA fight analysis",
        "heading": "Review the stand-up and the time on the ground.",
        "intro": "WarriorIQ follows both fighters through an MMA fight and measures the stand-up: movement, pressure, guard and balance. It also measures how much of each round was spent on the ground. What happens on the ground, takedowns included, is not judged yet, and the report says so.",
        "sections": [
            {"title": "What is measured", "body": "Both fighters are tracked from one tap on each at the start; the detailed report goes to the fighter you choose.", "items": ["Stand-up movement, ring position and pressure", "Guard (experimental) and balance", "Time on the ground, round by round", *(["Punches, kicks and knees on the feet, as rough estimates"] if feature_is_on("strike_counts") else []), "A four-week training plan from your own numbers"]},
            {"title": "What it does not see yet", "body": "Takedowns and takedown defence, who controls the ground, ground-and-pound, submission attempts, elbow strikes and damage are not observed. Those decide many MMA rounds, so a round is never judged on what the video cannot show."},
            {"title": "Training, not judging", "body": "Everything is for review and training. WarriorIQ is not an official judge, and any score estimate is a training estimate, never an event result."},
        ],
        "faqs": [
            {"question": "Can it tell the fighters apart on the ground?", "answer": "It keeps following both fighters, and when it cannot be sure who is who after they tangle up, it asks you to point them out again rather than guessing."},
            {"question": "What footage works best?", "answer": "A stable, elevated view of the whole cage or ring with both fighters head to feet. Fence and net mesh in front of the lens make tracking harder."},
        ],
        "related": [("Kickboxing fight analysis", "/kickboxing-fight-analysis"), ("Record better analysis footage", "/how-to-record-a-fight-for-analysis")],
    },
    # Boxing, taekwondo and "AI sparring analysis" (owner, 2026-11-26: the
    # competitor teardown found no WarriorIQ page for these searches). Same
    # rule as above: only what the analysis does, and what it does not see.
    "boxing-fight-analysis": {
        "title": "Boxing Fight Analysis from Video | WarriorIQ",
        "description": "Upload a boxing fight or sparring video. WarriorIQ follows both boxers and measures footwork, ring position, pressure, guard and balance, round by round, with a training plan from your own numbers.",
        "eyebrow": "Boxing fight analysis",
        "heading": "Review a boxing fight round by round.",
        "intro": "WarriorIQ follows both boxers through the whole video and measures how each one moved: footwork, who held the centre of the ring, who walked forward, when the guard came down and how steady each stance stayed. The fighter you choose gets the detailed report and a four-week plan.",
        "sections": [
            {"title": "What is measured", "body": "One tap on each boxer at the start, then both are followed to the final bell. Every number is tied to the round it came from.", "items": ["Footwork, distance covered and ring-centre time", "Pressure: who walks forward and who gets backed up", "Guard (experimental) and balance after punching", *(["Punches thrown, as rough estimates"] if feature_is_on("strike_counts") else []), "A four-week training plan from your own numbers"]},
            {"title": "Ten-point must, in context", "body": (
                "Choose boxing before analysis and any score estimate follows the ten-point must system. It is a training estimate for review, never an official result."
                if feature_is_on("scoring") else
                "WarriorIQ does not score boxing rounds yet: score estimates are coming once punches can be counted accurately. When they arrive they will follow the ten-point must system as training estimates, not official results.")},
            {"title": "Honest limits", "body": "Punch counts from a single camera are rough, and the report labels them that way. Fast exchanges, the referee or the ropes between the camera and the boxers make any count less certain; the accuracy page shows how far off they can be."},
        ],
        "faqs": [
            {"question": "Does it work on sparring as well as fights?", "answer": "Yes. Sparring is analysed exactly like a bout. For bag or pad work with one person in view, choose Solo session."},
            {"question": "What footage works best?", "answer": "A stable, wide view from outside the ring at chest height or higher, with both boxers head to feet. Avoid zooming and panning."},
        ],
        "related": [("AI sparring analysis", "/ai-sparring-analysis"), ("Record better analysis footage", "/how-to-record-a-fight-for-analysis")],
    },
    "taekwondo-fight-analysis": {
        "title": "Taekwondo Sparring Analysis from Video (WT and ITF) | WarriorIQ",
        "description": "Upload a taekwondo sparring or match video. WarriorIQ follows both athletes and measures movement, distance, pressure, guard and balance under World Taekwondo or ITF rules, round by round.",
        "eyebrow": "Taekwondo analysis",
        "heading": "Review taekwondo sparring under your federation's rules.",
        "intro": "Choose World Taekwondo or ITF, tap each athlete once, and WarriorIQ follows both through the match. It measures movement, distance management, pressure, guard and balance, round by round, and says plainly which parts of taekwondo scoring a video cannot read.",
        "sections": [
            {"title": "What is measured", "body": "Both athletes are tracked; the one you choose gets the detailed report and a four-week plan built from their own numbers.", "items": ["Movement and distance management", "Pressure: who drives forward and who gives ground", "Guard (experimental) and balance after kicking", *(["Kicks and punches, as rough estimates"] if feature_is_on("strike_counts") else []), "World Taekwondo or ITF context for the report"]},
            {"title": "What it does not see", "body": "Electronic body and head protector scoring is not read from video, and neither are points awarded from penalties against the opponent. Jumping and spinning bonuses that some national bodies use, but the ITF championship rules do not, are not added either. The report says so instead of guessing."},
            {"title": "Training, not judging", "body": "Everything is for review and training. WarriorIQ is not an official referee or scoring system, and any score estimate is a training estimate, never a match result."},
        ],
        "faqs": [
            {"question": "Can junior athletes use it?", "answer": "Yes, with a parent or guardian: accounts under 18 are approved by a parent or guardian by email before any video is uploaded, and the uploader must have permission for everyone filmed."},
            {"question": "What footage works best?", "answer": "A stable side view of the whole mat with both athletes head to feet, filmed at chest height or higher, without zooming or panning."},
        ],
        "related": [("AI sparring analysis", "/ai-sparring-analysis"), ("Record better analysis footage", "/how-to-record-a-fight-for-analysis")],
    },
    "ai-sparring-analysis": {
        "title": "AI Sparring Analysis: Track Both Fighters from One Video | WarriorIQ",
        "description": "Film a sparring round on your phone and get AI analysis of both fighters: movement, pressure, guard and balance round by round, a real skeleton replay and a four-week plan. Kickboxing, boxing, Muay Thai, taekwondo and MMA.",
        "eyebrow": "AI sparring analysis",
        "heading": "Film a sparring round. See both fighters clearly.",
        "intro": "Most sparring footage is watched once and forgotten. WarriorIQ follows both fighters through every round with pose tracking, draws the skeleton it tracked on the replay, and turns the round into measurements and one clear thing to train next.",
        "sections": [
            {"title": "Both fighters, the whole round", "body": "Tap each fighter once. WarriorIQ keeps track of who is who through exchanges and clinches, and when it cannot be sure it asks you to point them out again instead of guessing.", "items": ["Movement, ring-centre time and distance", "Pressure: who walks forward and who gets backed up", "Guard (experimental) and balance after you throw", "A skeleton replay drawn from the real tracking", "A four-week training plan from your own numbers"]},
            {"title": "Built for your sport's rules", "body": "Kickboxing (K-1, Low Kick, Kick Light, Point Fighting), boxing, Muay Thai, taekwondo (World Taekwondo and ITF) and MMA. Each report says what that sport's video can and cannot show."},
            {"title": "Honest about accuracy", "body": "The measurements are checked against hand-marked footage. Strike counts are labelled as estimates wherever they appear, and anything the video cannot support is left out of the report."},
            {"title": "Free to start", "body": f"A free account gives one analysis a day, with no card. Your videos stay private and are deleted after {SETTINGS.saved_video_retention_days} days unless you choose otherwise."},
        ],
        "faqs": [
            {"question": "Do I need special cameras or sensors?", "answer": "No. One phone filming from outside the ring, both fighters head to feet, is enough."},
            {"question": "Can it analyse a coach holding pads or one person on the bag?", "answer": "Yes: choose Solo session to get movement, guard and balance for the one person in view."},
        ],
        "related": [("Boxing fight analysis", "/boxing-fight-analysis"), ("Kickboxing fight analysis", "/kickboxing-fight-analysis"), ("Taekwondo analysis", "/taekwondo-fight-analysis")],
    },
    "how-to-record-a-fight-for-analysis": {
        "title": "How to Record a Kickboxing Fight for Video Analysis | WarriorIQ",
        "description": "Record clearer kickboxing footage for fighter tracking and fight analysis with practical advice on angle, lighting, framing and video quality.",
        "eyebrow": "Better footage guide",
        "heading": "Give fight analysis a clear view of both athletes.",
        "intro": "The best analysis starts before upload. A stable view of both full bodies makes fighter identity, footwork, guard and contact timing easier to observe throughout the fight.",
        "sections": [
            {"title": "Use one stable, wide angle", "body": "Place the camera high enough to see the floor around both fighters and far enough back to keep heads, gloves and feet in frame. Avoid digital zoom and rapid panning.", "items": ["Keep both full bodies visible", "Use landscape orientation", "Prefer 1080p at 30 fps or higher", "Avoid filming through ropes, spectators or the referee when possible"]},
            {"title": "Light and focus matter", "body": "Fast strikes need short exposure and clear focus. Use the brightest practical venue position, clean the lens and tap to focus on the ring before recording."},
            {"title": "Choose a clear selection frame", "body": "After upload, pick a frame where Fighter A and Fighter B are separated and fully visible. Draw each box tightly around the complete athlete, not a referee or corner person."},
        ],
        "faqs": [
            {"question": "Can I upload phone video?", "answer": "Yes. MP4 and MOV phone recordings are supported when the resolution, duration and file size stay within the upload limits."},
            {"question": "Should I crop the video first?", "answer": "Only if the crop keeps both fighters visible for the entire analysed segment. Cutting out feet or exits can weaken tracking and movement evidence."},
        ],
        "related": [("Kickboxing fight analysis", "/kickboxing-fight-analysis"), ("K-1 fight analysis", "/k1-fight-analysis")],
    },
    # Pages that answer what people ask search engines and AI assistants
    # (owner, 2026-12-03: "make it more visible for search engines and AI
    # chatbots"). General method and rules, said plainly; what WarriorIQ does
    # is said only as far as the analysis does it.
    "how-to-analyse-a-fight-video": {
        "title": "How to Analyse Your Own Fight or Sparring Video | WarriorIQ",
        "description": ("A step-by-step way to review your own boxing, kickboxing, Muay Thai, taekwondo or MMA "
                        "footage: what to watch, what to write down, and how to turn it into one thing to train."),
        "eyebrow": "Fight video review",
        "heading": "How to analyse your own fight video.",
        "intro": ("Most fighters watch their footage once, wince, and change nothing. A useful review is slower and "
                  "narrower: one round at a time, a few questions asked the same way every time, and one thing to "
                  "train at the end. This is the method, by hand - and where WarriorIQ does the measuring for you."),
        "sections": [
            {"title": "Watch it once without stopping", "body": (
                "Watch the whole fight or round once at normal speed and write down only your overall feeling: "
                "who controlled it, and when that changed. Do not pause yet. This first pass stops you judging "
                "the whole fight on one exchange you remember.")},
            {"title": "Then go round by round, with the same questions", "body": (
                "Watch each round again and answer the same questions every time, so two fights can be compared."),
             "items": [
                "Where did I stand? Centre of the ring, or with my back near the ropes?",
                "Who walked forward, and who gave ground?",
                "Did my hands come back to my face after each combination?",
                "Was I balanced after kicking or punching, or falling out of position?",
                "Did I stand still for long stretches, or keep moving?",
                "Did my pace drop in the last round compared with the first?",
            ]},
            {"title": "Count, do not guess", "body": (
                "Feelings about a fight are unreliable; counts are not. Count how often one thing happened - "
                "hands dropping after a combination, or being on the ropes - with the time it happened. A "
                "number you can watch again is something a coach can act on; \"I was sloppy\" is not.")},
            {"title": "Pick one thing and one drill", "body": (
                "End the review with a single priority - the mistake that showed most, or cost you most - and one "
                "drill for it. Train it for two to four weeks, then film the same kind of round again and check "
                "whether the count moved. Changing five things at once usually changes none of them.")},
            {"title": "Where WarriorIQ helps", "body": (
                "WarriorIQ does the counting and measuring on the video. It follows both fighters and measures "
                "where each stood and moved, pressure, time in the centre, guard and balance, round by round. "
                "The report names the first thing to fix, shows the moments it happened, and gives a drill set "
                "for your level. You still make the call; it gives you the numbers to make it with.")},
        ],
        "faqs": [
            {"question": "How often should I review my fight footage?", "answer": (
                "After every competition, and once every two to four weeks of sparring is a practical rhythm: "
                "often enough to see whether a drill is working, not so often that you chase noise from one round.")},
            {"question": "Should I review my opponent too?", "answer": (
                "Yes. What you did only makes sense next to what they did: backing up is a choice against a "
                "pressure fighter and a problem against a counter-puncher. WarriorIQ measures both fighters for "
                "this reason.")},
        ],
        "related": [("Record better analysis footage", "/how-to-record-a-fight-for-analysis"),
                    ("AI sparring analysis", "/ai-sparring-analysis"),
                    ("How fights are scored", "/how-fights-are-scored")],
    },
    "how-fights-are-scored": {
        "title": "How Boxing, Kickboxing, Muay Thai, MMA and Taekwondo Are Scored | WarriorIQ",
        "description": ("The scoring systems of boxing, kickboxing and K-1, Muay Thai, MMA and taekwondo explained "
                        "simply: the 10-point must system, what judges look for, and how taekwondo's electronic points work."),
        "eyebrow": "Combat sports scoring",
        "heading": "How fights are scored, sport by sport.",
        "intro": ("Most striking sports use the same base - the 10-point must system - but each asks its judges to "
                  "value different things. Taekwondo is the exception, with points per technique. This is the "
                  "general picture; the exact rules belong to each organisation and event, so check the rules of "
                  "the competition you are entering."),
        "sections": [
            {"title": "The 10-point must system", "body": (
                "Used in boxing, kickboxing and K-1, Muay Thai and MMA. Each judge scores every round on its own: "
                "the fighter who won the round gets 10 points and the other 9 or fewer. A round won clearly, or "
                "with a knockdown, can be scored 10-8. At the end each judge adds up their rounds, and the "
                "judges' cards decide the winner if nobody is stopped.")},
            {"title": "Boxing", "body": (
                "Judges look for clean, effective punches that land, effective aggression, ring generalship "
                "(controlling where the fight happens) and defence. A knockdown usually costs the fighter who "
                "went down a point in that round.")},
            {"title": "Kickboxing and K-1", "body": (
                "Punches, kicks and, under K-1 rules, knees all score. Judges look for clean, effective strikes "
                "and damage, knockdowns, and who controlled the fight. Many K-1-style events also stop a fight "
                "after a set number of knockdowns in one round.")},
            {"title": "Muay Thai", "body": (
                "Kicks, knees, elbows and punches score, and clinch work counts. Judges favour techniques that "
                "visibly affect the opponent, balance and composure, and clear dominance; a strike that knocks a "
                "fighter off balance is valued more than one that lands with no effect.")},
            {"title": "MMA", "body": (
                "Under the Unified Rules, judges look first at effective striking and grappling - what had "
                "impact. Only if that is even do they look at effective aggressiveness, and then at cage control.")},
            {"title": "Taekwondo", "body": (
                "Olympic-style (World Taekwondo) taekwondo is scored by points per technique, with electronic "
                "body protectors and head gear registering kicks: punches to the body score least, kicks to the "
                "head more than kicks to the body, and spinning kicks earn extra. Penalties give the opponent a "
                "point. ITF taekwondo is scored by judges instead.")},
            {"title": "What WarriorIQ's score estimate is", "body": (
                "WarriorIQ estimates a round-by-round score under the rules of the sport you choose, from what "
                "it measured on the video. It is a training estimate, to help you see how a round might have "
                "been read - not an official decision and not a replacement for licensed judges."
                if feature_is_on("scoring") else
                "WarriorIQ does not score fights yet: score estimates are coming once strikes can be counted "
                "accurately. When they arrive they will be training estimates, not official decisions.")},
        ],
        "faqs": [
            {"question": "What does 10-9 mean in a fight?", "answer": (
                "It is one judge's score for one round under the 10-point must system: the fighter who won the "
                "round gets 10 and the other 9. A 10-8 round means a clearly dominant round, often with a knockdown.")},
            {"question": "Why do judges disagree?", "answer": (
                "Each judge scores each round alone, from their own seat, and close rounds come down to what "
                "each judge saw as more effective. A split decision means the judges' cards pointed to different winners.")},
        ],
        "related": [("How to analyse your own fight video", "/how-to-analyse-a-fight-video"),
                    ("Kickboxing fight analysis", "/kickboxing-fight-analysis"),
                    ("Boxing fight analysis", "/boxing-fight-analysis")],
    },
}

# One page per coaching drill (owner, 2026-11-29), from the same step-by-step
# text the report's "Fix this first" card shows (core/drills.py), so a page and
# a report never disagree. What each page says triggers the drill is the
# measurement core/coaching.py prescribes it for.
DRILL_PAGES = {
    "keep-your-guard-up-drill": ("Guard-return audit", "guard_index",
        "Keep Your Guard Up: Guard-Return Drill for Kickboxing and Boxing | WarriorIQ",
        "A partner drill for fighters whose hands drop after punching: set up, the clean rep and the reset, plus a solo version.",
        "Bring both hands home after every combination."),
    "balance-after-kicking-drill": ("Balanced-finish rounds", "balance_index",
        "Balance After Kicking and Punching: Balanced-Finish Drill | WarriorIQ",
        "A drill for fighters who lose their balance after throwing: finish every technique in stance, hold, then move.",
        "Finish every technique back in stance."),
    "ring-centre-control-drill": ("Centre-line movement rounds", "ring_center_control",
        "Ring Centre Control Drill: Stop Getting Pushed to the Ropes | WarriorIQ",
        "A movement drill for fighters who drift to the ropes: leave every exchange at an angle and win the centre back.",
        "Leave at an angle and take the centre back."),
    "forward-pressure-drill": ("Forward-pressure rounds", "pressure_index",
        "Forward Pressure Drill for Kickboxing, Muay Thai and Boxing | WarriorIQ",
        "A partner drill for fighters who get backed up: take the space back every time your partner steps away.",
        "Take the space back every time they step away."),
    "footwork-drill-for-fighters": ("Step-count rounds", "footwork_body_lengths_per_second",
        "Footwork Drill for Fighters: Never Flat-Footed for Three Strikes | WarriorIQ",
        "A footwork drill for fighters who stand still while striking: two strikes, then move, every exchange.",
        "Two strikes, then move."),
}


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _drill_guide(slug: str, drill: str, metric: str, title: str, description: str, heading: str) -> dict:
    how = drill_steps(drill) or {"steps": [], "stance": "", "solo": ""}
    label = next(row[1] for row in POSE_DIMENSIONS if row[0] == metric).replace(" (experimental)", "")
    prescription = next(row[4] for row in POSE_DIMENSIONS if row[0] == metric)
    others = [(DRILL_PAGES[other][0], f"/{other}") for other in DRILL_PAGES if other != slug]
    return {
        "title": title, "description": description, "eyebrow": f"Drill · {drill}", "heading": heading,
        "intro": (f"{drill} is one of the drills WarriorIQ's fight reports give when a fighter's "
                  f"{label.lower()} measures behind. The rounds: {prescription}"),
        "sections": [
            {"title": "The drill, step by step", "body": "Four steps, the same in every sport the drill fits.",
             "items": [f"{step['label']}: {step['text']}" for step in how["steps"]]},
            {"title": "Orthodox or southpaw", "body": how["stance"]},
            {"title": "No partner today", "body": _sentence(how["solo"].removeprefix("No partner today: "))},
            {"title": "When a WarriorIQ report gives you this drill", "body": (
                f"WarriorIQ follows both fighters through a fight video and measures {label.lower()} for each. "
                "When yours is clearly behind your opponent's, or below what fight footage usually shows, the "
                "report's \"Fix this first\" card names it, shows the moments it happened on the skeleton replay, "
                "and gives you this drill.")},
        ],
        "faqs": [
            {"question": "Which sports is this drill for?", "answer": (
                "Kickboxing, Muay Thai, boxing and the stand-up in MMA. In taekwondo the hands are carried low by "
                "design, so WarriorIQ never gives the guard drill there." if metric == "guard_index" else
                "Kickboxing, Muay Thai, boxing, taekwondo and the stand-up in MMA.")},
            {"question": "How do I know if I need it?", "answer": (
                "Film a sparring round with both fighters in view, head to feet, and analyse it. The report says "
                "whether this is the thing to fix first, and when it showed.")},
        ],
        "related": others[:4],
    }


SEARCH_GUIDES.update({slug: _drill_guide(slug, *spec) for slug, spec in DRILL_PAGES.items()})


# Pages for the movement drills (owner, 2026-12-03), given since 2026-11-30
# when the plain fight numbers cross a line (core/coaching.py
# _movement_findings). Steps and rounds from core/drills.py; the line each
# page names is the one the analysis uses.
def _movement_drill_guide(slug: str, drill: str, title: str, description: str, heading: str,
                          trigger: str) -> dict:
    from core.drills import LEVEL_ROUNDS

    how = drill_steps(drill)
    rounds = LEVEL_ROUNDS[drill]
    return {
        "title": title, "description": description, "eyebrow": f"Drill · {drill}", "heading": heading,
        "intro": f"{drill} is one of the drills WarriorIQ's fight reports give {trigger}",
        "sections": [
            {"title": "The drill, step by step", "body": "Four steps, the same in every sport the drill fits.",
             "items": [f"{step['label']}: {step['text']}" for step in how["steps"]]},
            {"title": "Three levels", "body": (
                "Reports set the level from how far the fight was from the line: Foundation when it was far, "
                "Sharpen when it was close. The next fight moves you up or down."),
             "items": [f"{level}: {text}" for level, text in rounds.items()]},
            {"title": "Orthodox or southpaw", "body": how["stance"]},
            {"title": "No partner today", "body": _sentence(how["solo"].removeprefix("No partner today: "))},
        ],
        "faqs": [
            {"question": "Which sports is this drill for?",
             "answer": "Kickboxing, Muay Thai, boxing, taekwondo and the stand-up in MMA."},
            {"question": "How do I know if I need it?", "answer": (
                "Film a sparring round or fight with both fighters in view, head to feet, and analyse it. The "
                "report gives this drill only when the numbers show it, and says what they were.")},
        ],
        "related": [("Footwork drill", "/footwork-drill-for-fighters"),
                    ("Ring centre control drill", "/ring-centre-control-drill"),
                    ("How to analyse your own fight video", "/how-to-analyse-a-fight-video")],
    }


MOVEMENT_DRILL_PAGES = {
    "fight-pace-drill": ("Pace rounds",
        "Fight Pace Drill: Stop Fading in the Last Round | WarriorIQ",
        "A conditioning drill for fighters who slow down late: the last 20 seconds of every round as busy as the first.",
        "Keep the same pace to the bell.",
        f"when a fighter's movement in the last part of a fight dropped by {abs(PACE_FADE_LINE)}% or more "
        "from the start."),
    "cut-angles-drill": ("Angle rounds",
        "Cut Angles Drill: Stop Backing Up in a Straight Line | WarriorIQ",
        "A footwork drill for fighters who retreat straight back: step off to the side and pivot every time they come in.",
        "Step off and pivot, never straight back.",
        f"when a fighter gave ground for at least {BACKING_MIN_SECONDS:.0f} seconds but spent under "
        f"{CIRCLING_LINE * 100:.0f}% of the time they were seen circling."),
}
SEARCH_GUIDES.update({slug: _movement_drill_guide(slug, *spec) for slug, spec in MOVEMENT_DRILL_PAGES.items()})


def _coach_plans_section() -> dict:
    """The coach and gym plans on sale, in /pricing's own words (core/payments.py)."""
    plans = [plan for key, plan in offered_plans().items() if plan.get("audience") == "coach"]
    starter = PLANS["free"]
    body = (f"Start free on Starter ({starter['limit_label'].lower()}, no card), then move the team over "
            "when it is worth it. Every coach plan has the complete report for every fighter.")
    if not SETTINGS.payments_enabled:
        body += " Billing is not open yet, so paid plans cannot be bought today."
    return {"title": "Plans for coaches and gyms", "body": body,
            "items": [f"{plan['label']}: {plan['price']} {plan['period']}, {plan['limit_label'].lower()}"
                      for plan in plans]}


def common_guide_faqs() -> list[dict]:
    """The questions every guide answers the same way (owner, 2026-12-03).

    What people ask a search engine or an AI assistant before trying a fight
    analysis app: what it costs, whether the video stays private, what is
    needed to film, which sports. Read from the settings and plans on each
    request, so the answers cannot drift from the site.
    """
    plans = [plan["label"] for key, plan in offered_plans().items() if key != "free"]
    starter = PLANS["free"]
    cost = (f"Starting is free: the Starter plan gives {starter['limit_label'].lower()}, with no card. "
            f"Paid plans ({', '.join(plans)}) add more analyses and fuller reports.")
    if not SETTINGS.payments_enabled:
        cost += " Billing is not open yet, so paid plans cannot be bought today."
    return [
        {"question": "How much does WarriorIQ cost?", "answer": cost},
        {"question": "Is my fight video private?", "answer": (
            "Yes. A fight is private to your account unless you share it. Uploaded videos are deleted after "
            f"{SETTINGS.saved_video_retention_days} days, and you can export or delete your data at any time.")},
        {"question": "What do I need to film a fight for analysis?", "answer": (
            "A phone is enough. Film from one steady, wide angle with both fighters in view from head to feet, "
            "in landscape, in the best light you have.")},
        {"question": "Which sports does WarriorIQ analyse?", "answer": (
            "Kickboxing (including K-1 rules), boxing, Muay Thai, taekwondo (WT and ITF) and MMA, for sparring "
            "and competition footage.")},
    ]


class StartPayload(BaseModel):
    fighter_a_box: list[float]
    # Not sent for a solo session, which follows one person (core/solo.py).
    fighter_b_box: list[float] | None = None
    solo: bool = False
    focus_fighter: str | None = None
    analysis_target: str | None = None
    # Which corner Fighter A is in, as the person drawing the boxes says it.
    # Optional so older clients keep working; None means "not said", and the
    # report then names no corner rather than guessing red for A.
    fighter_a_corner: str | None = None
    # How each box was made: dragged by hand, or a tap on a person the
    # detector found. A box drawn by hand is never refused for overlapping
    # the other (core/selection_check.py, audit 2026-10-14 #11). Optional so
    # older clients keep working.
    fighter_a_drawn: bool = False
    fighter_b_drawn: bool = False
    both_detected: bool = False
    # Trim before analysis (audit 2026-10-14, #20): analyse only this part of
    # the video. Either may be left out; None keeps what the upload asked for.
    trim_start_seconds: float | None = None
    trim_end_seconds: float | None = None
    # Sent only after a "No person was found inside the box" refusal, when the
    # person says someone really is there (admin funnel, 2026-11-29: a solo
    # trainee was refused and gave up). The light detector misses people in a
    # dark gym or bent over a bag; the analysis's own seed check still stops a
    # box with nobody in it, and the report says so. Older clients never send it.
    confirm_person_in_box: bool = False


class PairCheckPayload(BaseModel):
    fighter_a_box: list[float]
    fighter_b_box: list[float]


class DeletePayload(BaseModel):
    confirm: bool = False


class SelectionFramePayload(BaseModel):
    seconds: float


class AnnotationPayload(BaseModel):
    event_time: float
    contact_time: float | None = None
    predicted: dict
    fighter: str
    technique: str
    target: str
    outcome: str
    manual: bool = False


class SportCheckPayload(BaseModel):
    sport: str
    frames: list[str]


class StrikeMarksPayload(BaseModel):
    marks: list
    covered_seconds: float = 0.0
    playback_rate: float = 1.0


class StrikeCheckPayload(BaseModel):
    seconds: float
    fighter: str
    family: str
    verdict: str


# What a fighter can say about one counted strike, in one tap. "punch", "kick"
# and "knee" mean it was a strike of that type rather than the one counted.
STRIKE_CHECK_VERDICTS = ("right", "not_a_strike", "wrong_fighter", "punch", "kick", "knee")


class DownCheckPayload(BaseModel):
    seconds: float
    verdict: str


# Who went down at a moment core.ground found: the analysis cannot tell, so
# the owner says. "nobody" means nobody went down there.
DOWN_CHECK_VERDICTS = ("A", "B", "nobody")
# Annotations are one row per fight and time. Strike answers are stored at
# the strike's time rounded to the millisecond, so a down answer is stored
# half a millisecond later and can never overwrite one at the same instant.
DOWN_CHECK_TIME_OFFSET = 0.0005


class WorkerIdentityPayload(BaseModel):
    worker_id: str
    # core/build_info.ANALYSIS_VERSION of the worker's code. Absent from
    # workers built before it existed, which are older by definition.
    analysis_version: int | None = None
    # core/build_info.analysis_fingerprint of the worker's code: must equal the
    # web app's. Absent from workers built before it, which are refused.
    analysis_fingerprint: str | None = None
    # core/build_info.analysis_file_hashes of the worker's code, so a mismatch
    # names its files. Absent from workers built before it.
    analysis_files: dict[str, str] | None = None


class WorkerProgressPayload(WorkerIdentityPayload):
    analysis_run_id: str
    patch: dict


class WorkerFailurePayload(WorkerIdentityPayload):
    analysis_run_id: str
    error_code: str = "analysis_failed"


def _analyze(req: AnalysisRequest, progress_callback):
    """Import the heavy vision stack only after a user starts analysis."""
    from core.analyzer import analyze

    return analyze(req, progress_callback)


def _get_pose_tracker():
    """Lazy model access for optional selection-page candidate detection."""
    from core.analyzer import get_pose_tracker

    return get_pose_tracker()


def _forwarded_header(request: Request, name: str, fallback: str) -> str:
    return request.headers.get(name, fallback).split(",", 1)[0].strip()


def _external_scheme(request: Request) -> str:
    return _forwarded_header(request, "x-forwarded-proto", request.url.scheme).lower()


def _external_origin(request: Request) -> str:
    scheme = _external_scheme(request)
    host = _forwarded_header(request, "x-forwarded-host", request.headers.get("host", request.url.netloc))
    return f"{scheme}://{host}".lower()


def _trusted_request_host(value: str) -> bool:
    if not value or any(char in value for char in "/\\@?#, \t\r\n"):
        return False
    try:
        parsed = urlsplit(f"//{value}")
        _ = parsed.port
        host = (parsed.hostname or "").lower()
    except ValueError:
        return False
    public_host = urlsplit(SETTINGS.public_base_url).hostname
    allowed = {"localhost", "127.0.0.1", "::1", *SETTINGS.allowed_hosts}
    if public_host:
        allowed.update({public_host.lower(), f"www.{public_host.lower()}"})
    if host in allowed:
        return True
    # Infrastructure reaches the application by address, not by name: a shared
    # host's health check, a local probe, a container gateway. Rejecting those
    # takes the whole site down for a header nobody chose, and an address
    # cannot do the damage this check exists to prevent - every URL WarriorIQ
    # emits is pinned by _public_base, so a Host header can never decide where
    # a password-reset or OAuth token is sent.
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


# Paths that carry a secret: the token in them is a password for one action
# (resetting a password, approving an account, reading a shared report,
# accepting a coach's invitation). Never written to the log (2026-11-15).
_SECRET_PATH = re.compile(
    r"^(/(?:reset-password|verify-email|guardian/approve|settings/email/confirm|s|f|coaching/invite|gym/invite)/)[^/]+")


def _loggable_path(path: str) -> str:
    return _SECRET_PATH.sub(r"\1[token]", path)


def _public_base(request: Request) -> str:
    """Never let an incoming Host header choose where account tokens are sent."""
    configured = SETTINGS.public_base_url
    if configured:
        parsed = urlsplit(configured)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise HTTPException(503, "The site's public address needs configuration.")
        return configured
    # Local development has no public origin. Host validation runs before routes.
    if request.url.hostname in {"localhost", "127.0.0.1", "::1"}:
        return str(request.base_url).rstrip("/")
    return "https://warrioriq.eu"


def _request_is_secure(request: Request) -> bool:
    return _external_scheme(request) == "https"


def _public_analysis_error(exc: Exception) -> str:
    """Return a useful status without leaking model names or server paths."""
    if isinstance(exc, (FileNotFoundError, ImportError, ModuleNotFoundError)):
        return "The analysis engine is unavailable on this server. Your upload and fighter selections are preserved."
    if type(exc).__name__ == "UnreadableVideo":
        return ("The analysis machine could not decode this video's format, so nothing was analysed. "
                "Your upload and fighter selections are preserved; exporting the video as MP4 "
                "(H.264) and uploading that copy will work.")
    if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
        return "This analysis exceeded the server's available memory. Your upload and fighter selections are preserved."
    # The upload finished and the video was decoded here well enough to cut a
    # fighter-selection frame, so a file the analysis machine cannot open means
    # the copy to that machine stopped early rather than that the footage is
    # bad. Saying "could not analyse your video" sends people off to re-export
    # a file that was never the problem; starting again is what actually works.
    detail = str(exc).lower()
    if "could not open" in detail or "stopped early" in detail or "could not read" in detail:
        return (
            "The video did not reach the analysis machine in one piece, so nothing was analysed. "
            "Your upload and fighter selections are preserved - start the analysis again."
        )
    return "WarriorIQ could not finish this analysis. Your upload and fighter selections are preserved so you can try again."


def _worker_failure_message(error_code: str | None) -> str:
    """What a worker's failure means to the person waiting, by its cause."""
    if str(error_code or "") == "UnreadableVideo":
        return _public_analysis_error(type("UnreadableVideo", (RuntimeError,), {})())
    return "WarriorIQ could not finish this analysis. Your upload and fighter selections are preserved so you can try again."


def _account(request: Request) -> dict | None:
    return getattr(request.state, "account", None)


def _profile_id(request: Request) -> int | None:
    account = _account(request)
    return int(account["profile_id"]) if account else None


def _request_plan(request: Request) -> dict:
    account = _account(request)
    if not account:
        return plan_for_key("free")
    return plan_for_key(effective_plan_key(
        account.get("plan"), account.get("plan_override"), account.get("email"),
        account.get("plan_override_until"),
    ))


def _owner_key(request: Request) -> str:
    account = _account(request)
    return f"account:{account['id']}" if account else f"guest:{request.state.guest_id}"


# A fight that has not moved in this long is not being analysed any more. The
# worker reports progress continuously and its lease is three minutes, so
# silence for hours means the run died - the machine slept, the worker was
# killed, the process crashed. Without this the job sat in the top bar for ever:
# one real user carried "Analysis paused" at 39.9% from days earlier and had no
# way to clear it.
_STALE_PROCESSING_SECONDS = 2 * 60 * 60


def _is_live_processing_job(job: dict) -> bool:
    if job.get("status") not in {"queued", "running", "interrupted"}:
        return False
    updated = float(job.get("updated_at_epoch", 0) or 0)
    if updated <= 0:
        return False
    return (time.time() - updated) <= _STALE_PROCESSING_SECONDS


# How old the job listing behind the top-bar chip may be. Every request used
# to call list_jobs(), which opens, file-locks and parses every session file
# under outputs/ - hundreds on the live host, phantom jobs included - and it ran
# for static files too. Measured with 300 stored jobs: 34 ms of pure scanning
# per request against 5 ms without, before the shared host's 8-12x slowdown,
# so one person opening pages quickly was enough to saturate the account.
#
# A write in this process invalidates the snapshot at once (state_generation),
# so an upload or a start shows up on the very next page. Only changes made by
# another process - an external worker moving a job on - can be up to this
# many seconds late, and the chip's own poll reads the job directly.
_NAVIGATION_SNAPSHOT_SECONDS = 5.0
_navigation_snapshot: tuple[int, float, list[tuple[str, dict]]] | None = None
_navigation_snapshot_lock = threading.Lock()


def _navigation_jobs() -> list[tuple[str, dict]]:
    """list_jobs(), reused for a few seconds unless this process changed a job."""
    global _navigation_snapshot
    with _navigation_snapshot_lock:
        cached = _navigation_snapshot
        now = time.monotonic()
        if (cached is not None and cached[0] == state_generation()
                and now - cached[1] < _NAVIGATION_SNAPSHOT_SECONDS):
            return cached[2]
        generation = state_generation()
        jobs = list_jobs()
        # Stamped with the generation from before the scan: a write that lands
        # during it leaves the snapshot already stale, which is the safe side.
        _navigation_snapshot = (generation, time.monotonic(), jobs)
        return jobs


def _active_job_for_owner(owner_key: str) -> dict | None:
    jobs = [
        {"job_id": job_id, **job}
        for job_id, job in _navigation_jobs()
        if job.get("owner_key") == owner_key and _is_live_processing_job(job)
    ]
    if not jobs:
        return None
    jobs.sort(key=lambda job: (
        {"running": 3, "queued": 2, "interrupted": 1}.get(job.get("status"), 0),
        float(job.get("updated_at_epoch", 0) or 0),
        float(job.get("percent", 0)),
    ), reverse=True)
    return jobs[0]


def _owned_job(owner_key: str, job_id: str | None, statuses: set[str]) -> dict | None:
    if not job_id:
        return None
    job = get_job(job_id)
    if not job or job.get("owner_key") != owner_key or job.get("status") not in statuses:
        return None
    return {"job_id": job_id, **job}


def analysis_chip_label(job: dict) -> str:
    """The header badge for a running analysis, in the progress page's own terms.

    The badge said "Analysing 45%" (the whole job) beside a page saying 17%
    (the current step), walkthrough 2026-10-19. Both now say the step and that
    step's percentage.
    """
    view = stage_view(job, float(job.get("video_duration") or 0.0))
    percent = view.get("percent")
    label = f"Analysing step {view['step']}/{view['steps']}"
    return label if percent is None else f"{label} · {int(max(0.0, min(99.0, float(percent))))}%"


def _analysis_navigation_state(
    owner_key: str,
    active_job_id: str | None,
    completed_job_id: str | None,
) -> dict:
    """Keep the processing pointer and completed-result pointer independent.

    A stale cookie that names a completed fight must never hide a currently
    processing fight. The completed pointer is retained only as the exact
    result destination once no processing job owns the top-bar position.
    """
    processing_statuses = {"queued", "running", "interrupted"}
    active = _owned_job(owner_key, active_job_id, processing_statuses)
    if active is not None and not _is_live_processing_job(active):
        active = None
    # The fallback scans every job on disk. A signed-out visitor without the
    # active-analysis cookie cannot own a running job - starting one sets that
    # cookie in this browser - so for them, which is most public page views,
    # the scan is skipped. It was the bulk of a public page's first byte on a
    # host with a few hundred fights (audit 2026-10-14, #4).
    if active is None and (active_job_id or not owner_key.startswith("guest:")):
        active = _active_job_for_owner(owner_key)

    completed = _owned_job(owner_key, completed_job_id, {"complete"})
    if completed is None:
        # Backward-compatible migration for browsers that only have the older
        # active-analysis cookie after that exact job completed.
        completed = _owned_job(owner_key, active_job_id, {"complete"})

    return {
        "active": active,
        "last_completed": completed,
        "display": active or completed,
    }


def _analysis_navigation_job(owner_key: str, preferred_job_id: str | None) -> dict | None:
    """Compatibility wrapper for callers that need only the displayed job."""
    return _analysis_navigation_state(owner_key, preferred_job_id, None)["display"]


def _analysis_navigation_url(job: dict) -> str:
    job_id = job["job_id"]
    return f"/result/{job_id}" if job.get("status") == "complete" else f"/progress/{job_id}"


def _safe_next(value: str | None, fallback: str = "/camp") -> str:
    r"""Only ever redirect to a path on this site.

    "starts with / and not //" is the usual rule and it is not enough. A
    browser normalises the backslash in "/\evil.example" to a forward slash
    before resolving it, so that value passes the test and then leaves the
    site - the classic bypass. Control characters can be used the same way,
    to smuggle something past a check that reads only the first two.
    """
    value = (value or "").strip()
    if not value.startswith("/") or value.startswith("//"):
        return fallback
    if chr(92) in value:                      # any backslash at all
        return fallback
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        return fallback
    return value


def _is_admin(request: Request) -> bool:
    account = _account(request)
    return bool(account and account.get("email", "").lower() in SETTINGS.admin_emails)


async def require_csrf(request: Request) -> None:
    """Refuse a state-changing request that cannot echo the visitor's token.

    Applied per route rather than in middleware, deliberately. Checking this in
    middleware means reading the request body before the endpoint does, and
    getting that wrong silently empties uploads; a dependency runs inside the
    normal request lifecycle, and FastAPI hands the endpoint the same parsed
    form it hands this. `test_every_browser_mutation_requires_a_csrf_token`
    is what makes "per route" safe - it walks the route table and fails if any
    unsafe route is missing this, so a new endpoint cannot quietly skip it.

    The header is checked first so that fetch callers never pay for form
    parsing. For a JSON body `request.form()` returns empty without touching
    the stream, because Starlette dispatches on the content type - so asking
    for the field costs nothing on those routes and cannot consume the body.
    """
    submitted = request.headers.get("x-csrf-token")
    if not submitted:
        form = await request.form()
        submitted = form.get("csrf_token")
    expected = usable_csrf_token(request.cookies.get(CSRF_COOKIE))
    if csrf_tokens_match(expected, submitted if isinstance(submitted, str) else None):
        return
    record_security_event(
        "csrf_token_rejected", severity="warning",
        resource_type="route", resource_id=_loggable_path(request.url.path)[:200],
    )
    # 403 rather than 400: the request was understood and refused. The wording
    # has to be usable by somebody who simply left a tab open overnight, which
    # is the common cause by a wide margin - not an attack.
    raise HTTPException(403, "This form expired or came from another site. Reload the page and try again.")


def _peer_is_routable(host: str) -> bool:
    """Is this an address a visitor could actually have reached us from?

    `is_global` is exactly the question: it is false for loopback, private and
    link-local ranges - the addresses a reverse proxy on this machine connects
    from - and also for the documentation ranges, which nobody browses from
    either. Anything true here reached us directly, so the socket is the truth.
    """
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return False


def _client_ip(request: Request) -> str:
    """The visitor's address, as far as it can be trusted.

    This matters more than it looks. The rate limiter used `request.client.host`
    directly, and warrioriq.eu runs behind Apache and Passenger - so every
    visitor arrives from 127.0.0.1 and shares **one** bucket. One person
    failing to sign in thirty times would lock every other visitor out of the
    login page for five minutes, and no per-visitor limit was ever really in
    force. That is worse than having no limiter.

    `X-Forwarded-For` cannot simply be believed either: anyone can send it, and
    trusting it turns every limit into an opt-out. The rule here is to believe
    the socket whenever the connection came from a public address - an attacker
    on the internet cannot make their own connection appear to come from
    loopback - and to read the header only when the peer is a local proxy.

    The **rightmost** entry is used, not the leftmost. A proxy appends the
    address it actually saw to the end of the chain, so the right-hand end is
    the nearest hop's own observation; everything to the left of it is whatever
    the client chose to send. `_forwarded_header` takes the leftmost for host
    and scheme, which is the convention for those and the wrong one here.
    """
    peer = request.client.host if request.client else ""
    if peer and _peer_is_routable(peer):
        return peer
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        nearest = forwarded.rsplit(",", 1)[-1].strip()
        if nearest:
            return nearest[:64]
    return peer or "unknown"


# How many rate-limit buckets to keep. Each is a scope plus a client address,
# and the dict never used to drop any of them - a process serving a month of
# traffic accumulated an entry per address per endpoint and never freed one.
# Passenger keeps a worker alive for a long time, so this was a slow leak.
MAX_RATE_WINDOWS = 20000


def _prune_rate_windows(now: float) -> None:
    """Drop buckets whose newest timestamp is older than any window in use."""
    stale = [key for key, stamps in _rate_windows.items() if not stamps or now - stamps[-1] > 3600]
    for key in stale:
        _rate_windows.pop(key, None)
    if len(_rate_windows) > MAX_RATE_WINDOWS:
        # Still too many: drop the least recently touched. Losing a bucket
        # forgives requests already counted, which is the safe direction to
        # fail - it can let somebody through, never lock somebody out.
        for key in sorted(_rate_windows, key=lambda k: _rate_windows[k][-1])[:len(_rate_windows) - MAX_RATE_WINDOWS]:
            _rate_windows.pop(key, None)


# When each bucket last wrote a rate_limit_exceeded event. One event per
# window is the evidence; one per refused request turned a flood into a stream
# of database writes on exactly the occasion the server could least afford them.
_rate_limit_reported: dict[str, float] = {}


class RateLimited(Exception):
    """A request refused by a rate limit, with how long until it would pass."""

    def __init__(self, retry_after: int, detail: str):
        super().__init__(detail)
        self.retry_after = max(1, int(retry_after))
        self.detail = detail


LOGIN_ATTEMPTS_PER_ACCOUNT = 10
LOGIN_ACCOUNT_WINDOW_SECONDS = 900


def _take_rate_slot(scope: str, client: str, limit: int, window_seconds: int) -> int | None:
    """Count one request. Returns None if it may proceed, else seconds to wait."""
    now = time.monotonic()
    key = f"{scope}:{client}"
    recent = [stamp for stamp in _rate_windows.get(key, []) if now - stamp < window_seconds]
    if len(recent) >= limit:
        _rate_windows[key] = recent
        return math.ceil(window_seconds - (now - recent[0])) if recent else window_seconds
    recent.append(now)
    _rate_windows[key] = recent
    if len(_rate_windows) > MAX_RATE_WINDOWS:
        _prune_rate_windows(now)
    return None


def _report_rate_limit_once(scope: str, client: str, window_seconds: int) -> None:
    key = f"{scope}:{client}"
    now = time.monotonic()
    if now - _rate_limit_reported.get(key, -1e9) < window_seconds:
        return
    _rate_limit_reported[key] = now
    if len(_rate_limit_reported) > MAX_RATE_WINDOWS:
        _rate_limit_reported.clear()
    record_security_event(
        "rate_limit_exceeded", severity="warning", resource_type="route", resource_id=scope,
        metadata={"client": client},
    )


def _enforce_rate_limit(request: Request, scope: str, limit: int, window_seconds: int) -> None:
    """Small single-process safety limit; production should add an edge/shared limiter too.

    Always answered as a 429 with Retry-After, never by dropping the request.
    """
    client = _client_ip(request)
    wait = _take_rate_slot(scope, client, limit, window_seconds)
    if wait is None:
        return
    _report_rate_limit_once(scope, client, window_seconds)
    raise HTTPException(
        429, _rate_limit_detail(wait), headers={"Retry-After": str(max(1, wait))},
    )


def _rate_limit_detail(wait_seconds: int) -> str:
    wait_seconds = max(1, int(wait_seconds))
    if wait_seconds < 60:
        when = f"{wait_seconds} second{'s' if wait_seconds != 1 else ''}"
    else:
        minutes = math.ceil(wait_seconds / 60)
        when = f"{minutes} minute{'s' if minutes != 1 else ''}"
    return f"That was a lot of requests in a short time. Wait about {when} and try again - nothing you saved is lost."


# Segments that are an identifier rather than a page: all digits, or hex long
# enough to be a job id. Written to match those and nothing else, because a
# guide slug like /how-to-record-a-fight-for-analysis is long too, and folding
# it into ":id" would throw away the one number worth having - which page.
_IDENTIFIER_SEGMENT = re.compile(r"^(?:[0-9]+|[0-9a-f]{8,}|[0-9a-f-]{32,})$", re.IGNORECASE)

# Read from the user agent, never stored. Keeping the string would make this a
# record about a visitor instead of a count of pages, which is the whole
# distinction that lets it run without a consent banner.
_ROBOT_MARKERS = (
    "bot", "crawler", "spider", "slurp", "facebookexternalhit", "embedly",
    "headlesschrome", "python-requests", "curl/", "wget", "httpx", "axios",
    "lighthouse", "pagespeed", "pingdom", "uptimerobot", "monitoring", "preview",
)


def _counted_path(path: str) -> str:
    """The page a request is for, with identifiers folded away.

    Without this, one report per visitor is one row per visitor, and a table
    of a thousand paths seen once each answers nothing.
    """
    parts = [segment for segment in path.split("/") if segment]
    if not parts:
        return "/"
    return "/" + "/".join(
        ":id" if _IDENTIFIER_SEGMENT.match(segment) else segment[:40]
        for segment in parts[:4])


def _is_counted_page_view(request: Request, response) -> bool:
    """Whether this request was a person opening a public page.

    HTML only, which is what excludes assets, JSON polling and redirects
    without having to list them. Private routes are left out on purpose: the
    question this answers is whether anyone is finding the site, and counting
    the workspace would mostly count the owner using their own product.
    """
    if request.method != "GET" or response.status_code != 200:
        return False
    if not response.headers.get("content-type", "").lower().startswith("text/html"):
        return False
    if request.url.path.startswith(PRIVATE_ROUTE_PREFIXES):
        return False
    agent = request.headers.get("user-agent", "").lower()
    if not agent or any(marker in agent for marker in _ROBOT_MARKERS):
        return False
    return True


def _cookie_preferences(request: Request) -> dict:
    """Read the stored cookie choice, and whether it still applies.

    The choice is stored as "<choice>:<policy version>". A choice made
    against a superseded policy version is treated as undecided, which is
    what re-opens the banner - previously the cookie recorded only the
    choice, so bumping WARRIORIQ_POLICY_VERSION re-prompted nobody.

    A cookie with no version was written before this and is honoured as it
    stands. Those visitors did answer the question; re-asking all of them
    once to backfill a version would be a worse reading of "re-prompt when
    the policy changes" than simply recording it from here on.
    """
    raw = request.cookies.get(COOKIE_PREFERENCES_COOKIE, "")
    raw, _, version = raw.partition(":")
    if version and version != SETTINGS.policy_version:
        return {"decided": False, "analytics": False}
    if raw == "all":
        return {"decided": True, "analytics": True}
    if raw == "custom-analytics":
        return {"decided": True, "analytics": True}
    # "custom-marketing" is a value this no longer writes: marketing storage was
    # offered as a choice while nothing acted on it, so the control is gone.
    # Cookies already carrying it are still read rather than treated as
    # undecided, because those visitors did answer - they declined analytics,
    # and re-asking them would be re-asking a question they settled.
    if raw == "custom-marketing":
        return {"decided": True, "analytics": False}
    if raw == "essential":
        return {"decided": True, "analytics": False}
    return {"decided": False, "analytics": False}


def _queue_transactional_notice(
    account_id: int,
    message_type: str,
    recipient: str,
    subject: str,
    body: str,
    payload: dict,
) -> int:
    message_id = queue_outbound_message(account_id, message_type, recipient, payload)
    try:
        if send_transactional_email(recipient, subject, body):
            mark_outbound_message_sent(message_id)
    except Exception as exc:
        # The durable queued record lets the production delivery worker retry.
        LOGGER.warning(
            "transactional_notice_deferred message_id=%s type=%s error=%s",
            message_id, message_type, type(exc).__name__,
        )
    return message_id


def _authorized_job(request: Request, job_id: str) -> dict | None:
    if not plausible_job_id(job_id):
        return None
    job = get_job(job_id)
    if job:
        return job if job.get("owner_key") == _owner_key(request) else None
    fight = get_fight(job_id)
    profile_id = _profile_id(request)
    if fight and profile_id is not None and int(fight["profile_id"]) == profile_id:
        return fight
    if not _account(request) and guest_job_valid(job_id, request.state.guest_id):
        return {"job_id": job_id, "guest": True}
    return None


def _analysed_seconds(job: dict, req) -> float | None:
    """How much video this analysis covers, after any trim (#51: minutes plans)."""
    try:
        start = float(getattr(req, "start_seconds", None) or 0.0)
        end = getattr(req, "end_seconds", None)
        end = float(end) if end else float(job.get("video_duration") or 0.0)
    except (TypeError, ValueError):
        return None
    return max(0.0, end - start) if end else None


def _job_page_refused(request: Request) -> RedirectResponse:
    """A fight page this visitor may not open (audit 2026-10-14 #49).

    Signed out: the sign-in page, which comes back here afterwards. That
    happens for every id, existing or not, so it says nothing about which
    ids exist. Signed in: 404, the same as a fight that does not exist.
    """
    if _account(request) is None:
        target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        return RedirectResponse(f"/login?next={quote(target, safe='/')}", status_code=303)
    raise HTTPException(404)


def _full_progress_report(path: Path) -> dict | None:
    """The fields Progress needs from a full report, identity gate re-applied.

    Cached by modification time, so each report is parsed once per process.
    """
    try:
        modified = path.stat().st_mtime_ns
        cached = _progress_report_cache.get(str(path))
        if cached and cached[0] == modified:
            return cached[1]
        full_report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    trimmed = {
        key: full_report.get(key, {})
        for key in ("video", "setup", "integrity", "metrics", "coaching",
                    "training_plan", "tracking")
    }
    attach_plausibility(trimmed, path.parent / "tracking.jsonl")
    report = refresh_identity_integrity(trimmed)
    _progress_report_cache[str(path)] = (modified, report)
    return report


def _previous_fights_excluding_copies(profile_id: int, job_id: str) -> list[dict]:
    """Every saved fight except other analyses of this same video."""
    fights = list_fights(profile_id)
    current = next((fight for fight in fights if fight.get("job_id") == job_id), None)
    digest = _fight_digest(current) if current else (get_job(job_id) or {}).get("source_video_sha256")
    return _without_duplicate_videos([fight for fight in fights if fight.get("job_id") == job_id
                                      or not digest or _fight_digest(fight) != digest])


def _same_video_elsewhere(request: Request, job_id: str, job: dict) -> dict | None:
    """An earlier saved fight made from this exact file, for the selection page."""
    digest = job.get("source_video_sha256")
    profile_id = _profile_id(request)
    if not digest or profile_id is None:
        return None
    for fight in list_fights(profile_id):
        if fight.get("job_id") != job_id and _fight_digest(fight) == digest:
            return {"job_id": fight["job_id"], "created_at": fight.get("created_at"),
                    "report_available": _report_available(fight["job_id"])}
    return None


def _fight_digest(fight: dict) -> str | None:
    """The SHA-256 of the video a saved fight was made from, when known.

    Stored in the fight's summary since 2026-10-11; older fights still have it
    on their job session, which upload has always written."""
    digest = (fight.get("summary") or {}).get("source_video_sha256")
    if not digest:
        digest = (get_job(str(fight.get("job_id") or "")) or {}).get("source_video_sha256")
    return str(digest) if digest else None


def _without_duplicate_videos(fights: list[dict]) -> list[dict]:
    """Newest-first fights with later copies of the same video dropped.

    The same file uploaded three times was compared against itself under
    "Since your last fight" and counted three times in progress (C6, QA
    2026-10-11). The newest analysis of a video stands for it."""
    seen: set[str] = set()
    kept = []
    for fight in fights:
        digest = _fight_digest(fight)
        if digest and digest in seen:
            continue
        if digest:
            seen.add(digest)
        kept.append(fight)
    return kept


def _reports_for_profile(profile_id: int) -> list[dict]:
    records = []
    fights = _without_duplicate_videos(list_fights(profile_id))
    newest_legacy_ids = {fight["job_id"] for fight in fights[:2]}
    for fight in reversed(fights):
        base = {"job_id": fight["job_id"], "created_at": fight["created_at"],
                "fighter_id": fight.get("fighter_id"), "fighter_name": fight.get("fighter_name")}
        compact = (fight.get("summary") or {}).get("progress_report")
        if isinstance(compact, dict):
            # The snapshot's integrity was stored at analysis time, before the
            # "fighters look too alike" check counted - so a fight whose report
            # page says "not safe to use" was still charted here. The gate is
            # re-applied: from the snapshot's own tracking fields when it has
            # them, from the full report (read once, cached) when it predates
            # them.
            if compact.get("tracking"):
                snapshot = deepcopy(compact)
                attach_plausibility(snapshot, Path(fight["report_path"]).parent / "tracking.jsonl")
                report = refresh_identity_integrity(snapshot)
            else:
                full = _full_progress_report(Path(fight["report_path"]))
                report = compact if full is None else {
                    **compact, "integrity": full.get("integrity", compact.get("integrity", {})),
                    "coaching": full.get("coaching", compact.get("coaching", {})),
                    "training_plan": full.get("training_plan", compact.get("training_plan", {})),
                }
            records.append({**base, "report": report})
            continue
        if fight["job_id"] not in newest_legacy_ids:
            summary = fight.get("summary") or {}
            # Legacy rows predate compact progress snapshots. Their stored
            # observation coverage is still real, so keep it in history while
            # loading full detail only for the two newest legacy fights needed
            # for the current value and trend.
            target = fight.get("analysis_target") or "BOTH"
            minimal = {
                "video": {"analysis_target": target, "focus_fighter": target if target in {"A", "B"} else None},
                "setup": {"ruleset": fight.get("ruleset", "K1")},
                "integrity": {"action_metrics_trusted": False},
                "metrics": {
                    "A": {"pose_coverage": summary.get("fighter_A_coverage")},
                    "B": {"pose_coverage": summary.get("fighter_B_coverage")},
                },
                "coaching": {}, "training_plan": {},
            }
            records.append({**base, "report": minimal})
            continue
        # The identity gate is re-applied, as the report page does, so a fight
        # the report now withholds is not charted here.
        report = _full_progress_report(Path(fight["report_path"]))
        if report is None:
            continue
        records.append({**base, "report": report})
    return records


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _analysed_span_summary(report: dict) -> dict | None:
    """Which part of the video the report describes, in words.

    Silent truncation was the bug: a frame picked at 0:30 of a 1:56 video
    produced a report of 1:26 that called itself the fight. Every report now
    says what it covers. Reports made before the analysed span was recorded
    still started at their selection frame, and say so from setup.start_seconds.
    """
    span = (report.get("video") or {}).get("analysed_span")
    if span:
        start = float(span.get("start_seconds") or 0.0)
        end = float(span.get("end_seconds") or 0.0)
        duration = float(span.get("video_duration_seconds") or end)
        reason = span.get("excluded_reason_text")
    else:
        setup = report.get("setup") or {}
        start = float(setup.get("start_seconds") or 0.0)
        rounds = report.get("rounds") or []
        end = max([float(r.get("end_seconds") or 0.0) for r in rounds] or [start])
        duration = float((report.get("performance") or {}).get("segment_duration_seconds") or 0.0) + start
        duration = max(duration, end)
        # Named, not "older reports": the stale worker made a report like this
        # three days before QA (2026-10-07). The whole video is analysed from v2.
        reason = f"it was made by {engine_name(report)}, which started at the frame chosen for fighter selection"
    if duration <= 0 or end <= start:
        return None
    whole = start < 1.0 and duration - end < 1.0
    label = (f"Whole video · {_clock(duration)}" if whole
             else f"{_clock(start)}–{_clock(end)} of {_clock(duration)}")
    note = None
    if start >= 1.0:
        note = (f"The first {_clock(start)} of the video is not in this report"
                + (f": {reason}." if reason else ".")
                + " Every number below describes " + f"{_clock(start)}–{_clock(end)} only.")
    elif duration - end >= 1.0:
        note = f"The last {_clock(duration - end)} of the video is not in this report."
    return {"label": label, "note": note, "whole": whole,
            "start_seconds": start, "end_seconds": end, "duration_seconds": duration}


def _numbers_state(report: dict) -> dict:
    """Whether the numbers on a report may be shown, and as what.

    "ok": shown as the selected fighter's own. "unverified": the identity check
    failed, so the numbers may include other people - shown greyed out, never
    as "you", and nothing is shared or posted from them. "no_fight": too little
    of the video was usable fight footage to measure anything, so no numbers
    are shown at all, and the report says why.
    """
    footage = (report.get("video") or {}).get("fight_footage") or {}
    integrity = report.get("integrity") or {}
    if footage and (integrity.get("fight_footage_sufficient") is False or footage.get("sufficient") is False):
        fight = float(footage.get("fight_seconds") or 0.0)
        excluded = float(footage.get("excluded_seconds") or 0.0)
        why = footage.get("main_exclusion_text")
        if excluded >= 1.0 and why:
            message = (f"Only {_clock(fight)} of this video could be used as fight footage; the other "
                       f"{_clock(excluded)} was left out because {why}. That is too little to measure, "
                       "so this report shows no numbers.")
        else:
            message = (f"Only {_clock(fight)} of footage was analysed, which is too little to measure, "
                       "so this report shows no numbers.")
        return {"state": "no_fight", "message": message,
                "share_reason": "There are no numbers in this report, so there is nothing to put on a story card."}
    if not integrity.get("identity_evidence_trusted", True):
        return {"state": "unverified", "message": None,
                "share_reason": ("WarriorIQ could not confirm who was who in this fight, so the numbers on "
                                 "this page are unverified and may include other people. They cannot go on "
                                 "a story card; a coach link shows your coach the report without them.")}
    implausible = not_a_fight(report)
    if implausible:
        # Measured movement only (core/fight_presence.py plausibility).
        return {"state": "movement_only",
                "message": (f"{not_a_fight_reason(implausible)} The movement measured is shown below; "
                            "coaching, the training plan, key moments and any score are withheld."),
                "share_reason": "This clip was not recognised as a fight, so there is nothing to put on a story card."}
    return {"state": "ok", "message": None, "share_reason": None}


def _recording_warnings(report: dict, job: dict | None) -> list[str]:
    """What was wrong with the recording, for the top of the report.

    QA, 2026-10-07: a 160x90 copy of a fight was analysed and its report
    carried no warning, though the check that runs before the analysis had
    measured it as too small (tracking.recording, core/preflight.py) and the
    upload had warned about it. Those findings were only in the downloadable
    report. The upload's own warnings (a sideways video it could not turn)
    are on the job. Both are shown, each once.
    """
    recording = (report.get("tracking") or {}).get("recording") or {}
    found = [str(text) for text in list(recording.get("blocking") or []) + list(recording.get("warnings") or [])
             if text]
    orientation = (job or {}).get("orientation") or {}
    if orientation.get("warning"):
        found.insert(0, str(orientation["warning"]))
    seen: set[str] = set()
    return [text for text in found if not (text in seen or seen.add(text))]


def _fight_footage_summary(report: dict) -> dict | None:
    """"Fight footage analysed: X of Y", and what was left out and why."""
    footage = (report.get("video") or {}).get("fight_footage")
    if not footage:
        return None
    span = (report.get("video") or {}).get("analysed_span") or {}
    duration = float(span.get("video_duration_seconds") or footage.get("analysed_seconds") or 0.0)
    fight = float(footage.get("fight_seconds") or 0.0)
    excluded = float(footage.get("excluded_seconds") or 0.0)
    note = None
    if excluded >= 1.0 and footage.get("main_exclusion_text"):
        note = (f"{_clock(excluded)} of the analysed footage was left out of every number because "
                f"{footage['main_exclusion_text']}.")
    return {"label": f"{_clock(fight)} of {_clock(duration)}", "note": note,
            "fight_seconds": fight, "duration_seconds": duration}


def _analysed_label(span: dict | None, footage: dict | None) -> str | None:
    """One "Analysed" figure for the report header.

    The header printed "Analysed: Whole video · 0:20" and "Fight footage
    analysed: 0:20 of 0:20" side by side (QA, 2026-10-07): two summaries of
    the same footage, built separately. The fight-footage figure is added only
    when it says something the span does not - that part of it was not fight.
    """
    if not span:
        return footage["label"] if footage else None
    label = span["label"]
    if footage:
        covered = float(span["end_seconds"]) - float(span["start_seconds"])
        fight = float(footage.get("fight_seconds") or 0.0)
        if covered - fight >= 1.0:
            label += f" · {_clock(fight)} of it fight footage"
    return label


def _moment_fighters(report: dict) -> list[str]:
    """Whose coaching moments the replay shows: the focus fighter, or both."""
    video = report.get("video") or {}
    focus = video.get("focus_fighter") or video.get("analysis_target") or "BOTH"
    return [focus] if focus in {"A", "B"} else ["A", "B"]


def _compare_graphs(reports: list) -> dict | None:
    if len(reports) != 2 or not all(reports):
        return None
    sides = compare_movement(reports)
    failed = sides.get("identity_failed") or [False, False]
    return movement_graphs_compare(reports, [_visual_focus(r) for r in reports], list(failed))


def _visual_focus(report: dict) -> str:
    """Whose round the visual sections are about.

    The same choice the vitals strip at the top of the page makes, so the two
    cannot disagree about which fighter "you" means.
    """
    video = report.get("video") or {}
    focus = str(video.get("focus_fighter") or video.get("analysis_target") or "A")
    return focus if focus in ("A", "B") else "A"


def _analysis_quality_summary(report: dict) -> dict:
    """Summarize evidence quality without pretending coverage is accuracy."""
    video = report.get("video", {})
    focus = video.get("focus_fighter") or video.get("analysis_target", "BOTH")
    if focus not in {"A", "B"}:
        focus = "A"
    metrics = report.get("metrics", {})
    integrity = report.get("integrity", {})
    # The same verdict the score, the numbers and the coaching read
    # (core.report.identity_verdict), so this box cannot call the evidence
    # good or the identity stable beside a section that says otherwise.
    verdict = identity_verdict(report)
    coverage = verdict["coverage"]
    pose = max(0.0, min(1.0, float(metrics.get(focus, {}).get("pose_coverage", 0.0) or 0.0)))
    stable = verdict["trusted"]
    if not stable:
        label, tone = "Needs another fighter selection", "bad"
    elif not_a_fight(report):
        # Coverage says somebody was followed, not that it was a fight.
        label, tone = "Not recognised as a fight", "bad"
    elif not verdict["followed_enough_to_score"]:
        # The score section says "we lost sight of a fighter too often".
        label, tone = "Partial observation evidence", "review"
    elif pose >= .80:
        label, tone = "Strong observation evidence", "strong"
    elif pose >= .55:
        label, tone = "Good observation evidence", "good"
    else:
        label, tone = "Partial observation evidence", "review"
    return {
        "focus": focus,
        "label": label,
        "tone": tone,
        "coverage": coverage,
        "pose_coverage": pose,
        "identity_stable": stable,
        "action_trusted": bool(integrity.get("action_metrics_trusted", False)),
    }


def _save_upload_limited(upload: UploadFile, destination: Path, limit: int) -> str:
    free_before = shutil.disk_usage(destination.parent).free
    reserve = int(SETTINGS.minimum_free_storage_gb * 1024**3)
    if free_before <= reserve:
        raise HTTPException(507, "Fight uploads are temporarily paused while storage capacity is restored.")
    total = 0
    digest = hashlib.sha256()
    try:
        with destination.open("wb") as handle:
            while chunk := upload.file.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, "The uploaded file exceeds the maximum allowed size.")
                if free_before - total <= reserve or shutil.disk_usage(destination.parent).free - len(chunk) <= reserve:
                    raise HTTPException(507, "This upload would exceed WarriorIQ's private storage safety reserve.")
                handle.write(chunk)
                digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        destination.unlink(missing_ok=True)
        raise


async def _admit_fight_upload(request: Request, call_next):
    account = _account(request)
    if not account:
        return JSONResponse({"detail": "Create a free account or sign in to analyse a fight."}, status_code=401)
    job_id = uuid.uuid4().hex[:12]
    account_id = int(account["id"])
    accepted = False
    reserved = False
    try:
        _enforce_rate_limit(request, "fight-upload", 12, 600)
        await run_in_threadpool(reserve_upload_storage, account_id, job_id, min(MAX_FIGHT_BYTES, SETTINGS.max_upload_bytes))
        reserved = await run_in_threadpool(reserve_analysis, account_id, job_id)
        if not reserved:
            held = _upload_holding_analysis(request)
            if held:
                return JSONResponse({"detail": (
                    f"Your analysis is being held by {held['name']}, which is still waiting for you to pick "
                    "the fighters. Pick the fighters to analyse it, or cancel it in your Fight library to "
                    "upload a different video.")}, status_code=429)
            return JSONResponse({"detail": "Your analysis allowance is used for this period. It will reset automatically."}, status_code=429)
        request.state.upload_job_id = job_id
        response = await call_next(request)
        accepted = response.status_code in {201, 303}
        return response
    except UploadCapacityError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)
    except HTTPException as exc:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
    finally:
        # Nothing in here is awaited, deliberately. This is the finally of an
        # async function, so every await is a point where a cancelled request -
        # a phone that hung up mid-transfer, a shutdown - can skip the rest of
        # the cleanup. A storage lease that outlives its request is not a leaked
        # row: with max_pending_uploads at 2, two abandoned uploads lock the
        # account out of uploading until the lease expires half an hour later.
        # Both releases are single indexed deletes, so they cost less than the
        # await they replace. Orphaned files are the one thing left best-effort,
        # and cleanup_abandoned_processing_files already sweeps those.
        if reserved and not accepted:
            release_analysis(account_id, job_id)
            # This ID was generated for this request; never touch a prior fight.
            for path in UPLOADS.glob(f"{job_id}*"):
                if path.is_file() and path.resolve().parent == UPLOADS.resolve():
                    path.unlink(missing_ok=True)
            job_dir = OUTPUTS / job_id
            if job_dir.exists() and job_dir.resolve().parent == OUTPUTS.resolve():
                shutil.rmtree(job_dir)
            delete_job(job_id)
            delete_legal_acceptances_for_resource(job_id)
        release_upload_storage(job_id)


# When this process began serving, for the uptime reported by /health.
PROCESS_STARTED_AT = time.time()


def _resident_megabytes() -> float | None:
    """This process's resident memory, or None where it cannot be read.

    Never raises and never becomes a dependency: psutil is not required by this
    project, and a health probe that fails because a diagnostic is unavailable
    would be worse than one that simply says less.
    """
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:                                               # noqa: BLE001
        pass
    try:
        # Linux, where the host actually runs. /proc is read directly so the
        # answer does not depend on a package being installed there.
        with open("/proc/self/statm", encoding="ascii") as handle:
            pages = int(handle.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024), 1)
    except Exception:                                               # noqa: BLE001
        return None


# Requests that never render a page, read an account or need the job list:
# assets, probes and the two crawler files. They skip the per-visitor context
# entirely - a stylesheet has no use for the visitor's session or analysis
# chip, and paying for both on every asset multiplied the cost of a page view
# by the number of files on it.
_HEALTH_PATHS = frozenset({"/health", "/healthz"})
_LIGHTWEIGHT_PATHS = _HEALTH_PATHS | {"/favicon.ico", "/robots.txt", "/sitemap.xml", "/llms.txt", "/indexnow-key.txt"}
_LIGHTWEIGHT_PREFIXES = ("/static/", "/assets/")


def _is_lightweight_request(path: str) -> bool:
    return path in _LIGHTWEIGHT_PATHS or path.startswith(_LIGHTWEIGHT_PREFIXES)


def _wants_json(request: Request) -> bool:
    return request.url.path.startswith(("/api/", "/stripe/")) or "application/json" in request.headers.get("accept", "")


def _rate_limited_response(request: Request, wait_seconds: int):
    """The 429 for the site-wide limit, built without touching the database.

    A standalone page rather than error.html: the limiter answers before the
    session is read, precisely so a flood costs as little as possible, and the
    full layout needs that session. It is still a page a person can read, with
    the wait spelled out, and the connection is always answered.
    """
    detail = _rate_limit_detail(wait_seconds)
    headers = {"Retry-After": str(max(1, int(wait_seconds))), "Cache-Control": "no-store"}
    if _wants_json(request):
        return JSONResponse({"detail": detail}, status_code=429, headers=headers)
    return templates.TemplateResponse(
        request=request, name="rate_limited.html",
        context={"request": request, "detail": detail, "retry_after": max(1, int(wait_seconds))},
        status_code=429, headers=headers,
    )


def account_display(account: dict | None) -> dict:
    """The name and avatar letter the header shows for an account.

    Audit 2026-10-14 (#44): the letter came from the email ("S") rather than
    the athlete's name ("T"). The display name is used once the athlete has
    set one; the placeholder every new profile starts with ("My Athlete") is
    not a name, so until then the email stands in.
    """
    if not account:
        return {"label": "", "initial": "", "has_username": False}
    name = " ".join(str(account.get("display_name") or "").split())
    if not name or name == SETTINGS.default_profile_name:
        name = ""
    # The bar shows the username, then the name, and never the email
    # (owner, 2026-10-28): it is on screen whenever the page is, in every
    # screenshot and screen share. Without either, the bar asks for a username.
    handle = str(account.get("handle") or "")
    label = f"@{handle}" if handle else name
    initial = next((ch for ch in (handle or name or str(account.get("email") or "")) if ch.isalnum()), "?").upper()
    # No email in here (2026-11-23): nothing shows it, and a page printed this dict by accident.
    return {"label": label, "initial": initial, "has_username": bool(handle)}


def _load_viewer_state(request: Request) -> None:
    """Who is asking and what they have running: the per-page context.

    Reads the session from the database and the job listing from disk, so it
    runs on a worker thread rather than on the event loop. Called inline from
    the async middleware, it used to stall every other request this process
    was serving for as long as one visitor's lookups took.
    """
    request.state.account = resolve_session(request.cookies.get(SESSION_COOKIE))
    request.state.account_display = account_display(request.state.account)
    # Signed in, but the email is not confirmed yet: base.html asks for it.
    request.state.email_unconfirmed = bool(
        request.state.account and SETTINGS.require_email_verification
        and not request.state.account.get("email_verified_at"))
    request.state.analysis_navigation = _analysis_navigation_state(
        _owner_key(request),
        request.cookies.get(ACTIVE_ANALYSIS_COOKIE),
        request.cookies.get(LAST_COMPLETED_ANALYSIS_COOKIE),
    )
    request.state.active_analysis = request.state.analysis_navigation["display"]
    chosen_sport = (request.cookies.get(ACTIVE_SPORT_COOKIE) or "").strip().lower()
    request.state.active_sport = sport_identity(chosen_sport) if chosen_sport in SPORTS else None
    # Where naming a sport means nothing. The chip is a switcher for the
    # analysis flow; on the price list, the workspace overview and a coach's
    # squad it is a control that changes nothing on the page it sits on, which
    # invites a click that navigates away from what the reader came for.
    request.state.sport_switch_hidden = request.url.path.startswith(
        SPORT_IRRELEVANT_PREFIXES)
    # The switcher is a real menu now, so it needs something to list. It
    # looked like a dropdown - bordered pill, chevron - and was a plain link
    # to /analyze, so pressing it left whatever the reader was in the middle
    # of to show them a page of five sports.
    request.state.sports = [sport_identity(key) for key in SPORTS]
    request.state.launch = launch_readiness()
    request.state.legal_is_draft = SETTINGS.legal_is_draft
    request.state.minimum_account_age = SETTINGS.minimum_account_age
    request.state.oauth_providers = SOCIAL_AUTH.provider_buttons
    # Sign-in-only providers. /signup never offers these; /login shows a quiet
    # recovery line so an account created through one is not stranded.
    request.state.legacy_oauth_providers = SOCIAL_AUTH.legacy_provider_buttons
    request.state.cookie_preferences = _cookie_preferences(request)
    request.state.analytics_measurement_id = SETTINGS.analytics_measurement_id
    request.state.site_verification_token = SETTINGS.site_verification_token
    request.state.bing_verification_token = os.getenv("WARRIORIQ_BING_VERIFICATION", "").strip()
    request.state.gtm_container_id = SETTINGS.gtm_container_id
    request.state.google_tag_allowed = google_tag_allowed(request.url.path, request.state.cookie_preferences)
    request.state.external_ai_available = bool(os.getenv("OPENAI_API_KEY", "").strip())
    request.state.is_admin = _is_admin(request)
    request.state.noindex = (
        not SETTINGS.public_base_url
        or request.url.path.startswith(PRIVATE_ROUTE_PREFIXES)
        or request.url.path not in PUBLIC_INDEX_ROUTES
    )
    request.state.canonical_url = (
        f"{SETTINGS.public_base_url}{request.url.path}"
        if SETTINGS.public_base_url and request.url.path in PUBLIC_INDEX_ROUTES else ""
    )
    request.state.site_url = SETTINGS.public_base_url
    request.state.social_image_url = (
        # A 1200x630 card, not the square logo: previews drew a small
        # thumbnail (QA, 2026-10-07). Redraw with tools/make_social_card.py.
        f"{SETTINGS.public_base_url}/static/warrioriq-social-card.png" if SETTINGS.public_base_url else ""
    )


_maintenance_lock = threading.Lock()


_plausibility_warmed = False


def _warm_plausibility_verdicts() -> int:
    """Once per process: save the fight-plausibility verdict beside every fight that lacks one.

    Fight Camp and the library check each fight against its frame-by-frame
    tracking.jsonl. The verdict is kept on disk once worked out
    (core/fight_presence.py), so doing it here, in the background sweep that
    runs after a restart, means no visitor waits for it (owner, 2026-11-22:
    Fight Camp took 13 seconds). Returns how many fights were checked.
    """
    from core.db import list_fight_report_paths
    from core.fight_presence import plausibility_from_tracking

    checked = 0
    for report_path in list_fight_report_paths():
        tracking = Path(report_path).parent / "tracking.jsonl"
        if tracking.exists() and not tracking.with_name(tracking.name + ".plausibility.json").exists():
            plausibility_from_tracking(tracking)
            checked += 1
    return checked


def _resume_interrupted_analyses() -> int:
    """Queue every interrupted analysis again, once each, while an analysis machine can take it."""
    if SETTINGS.analysis_worker_mode == "inprocess":
        online = True
    else:
        online = _worker_connected() and not recent_worker_refusal()
    if not online:
        return 0
    resumed = 0
    for job_id, job in list_jobs():
        if job.get("status") != "interrupted":
            continue
        run_id = resume_interrupted_job(job_id, {"message": "Restarting your analysis: the analysis computer stopped part-way"})
        if run_id is None:
            continue
        resumed += 1
        LOGGER.info("analysis_auto_resumed job=%s", job_id)
        if SETTINGS.analysis_worker_mode == "inprocess":
            fresh = get_job(job_id) or job
            req = _analysis_request(job_id, fresh, fresh["fighter_a_box"], fresh.get("fighter_b_box") or [],
                                    fresh.get("focus_fighter") or "A")
            executor.submit(_run_job, job_id, req, run_id)
        else:
            _wake_analysis_worker(job_id)
    return resumed


def _run_periodic_maintenance(now: float | None = None) -> None:
    """Expire guest jobs, retained videos and abandoned processing files.

    Used to run inline in the request middleware, on the event loop, in
    whichever request happened to arrive after the timer ran out - deleting
    directories while that visitor, and everyone queued behind them, waited.
    It now runs on a background thread (see _schedule_maintenance); calling it
    directly is still the way to run it synchronously, as the tests do.
    """
    global _last_guest_cleanup, _last_saved_video_cleanup, _plausibility_warmed
    now = time.monotonic() if now is None else now
    if not _plausibility_warmed:
        _plausibility_warmed = True
        try:
            started = time.monotonic()
            warmed = _warm_plausibility_verdicts()
            if warmed:
                LOGGER.info("plausibility_verdicts_saved fights=%s seconds=%.1f", warmed, time.monotonic() - started)
        except Exception:                                               # noqa: BLE001
            LOGGER.exception("plausibility_warm_failed")
    # Fights waiting with no analysis PC connected: the owner is emailed
    # (core/worker_alerts.py). This was checked only while a customer's
    # progress page was open, and the page now tells people they can close it
    # (2026-11-22), so the sweep that runs on any visit checks too.
    if SETTINGS.worker_alert_seconds and SETTINGS.admin_emails:
        try:
            online = _worker_connected() and not recent_worker_refusal()
            for _, waiting in list_jobs():
                if waiting.get("status") == "queued" and worker_alerts.check_waiting_fight(
                        waiting, worker_online=online, outputs=OUTPUTS, recipients=SETTINGS.admin_emails,
                        threshold_seconds=SETTINGS.worker_alert_seconds, send=send_transactional_email):
                    break                                                # one email covers every waiting fight
        except Exception:                                               # noqa: BLE001
            LOGGER.exception("worker_alert_sweep_failed")
    # An analysis the PC stopped mid-way (switched off, power cut, or
    # update-worker.bat) starts again by itself once the PC is back, instead
    # of waiting for its owner to press restart (owner, 2026-12-11).
    try:
        _resume_interrupted_analyses()
    except Exception:                                               # noqa: BLE001
        LOGGER.exception("interrupted_resume_failed")
    if now - _last_guest_cleanup > 600:
        jobs_before_cleanup = dict(list_jobs())
        cutoff = time.time() - SETTINGS.failed_upload_retention_hours * 3600
        protected = {
            job_id for job_id, job in jobs_before_cleanup.items()
            if job.get("status") in {"queued", "running"}
            or (job.get("status") == "complete" and job.get("history_saved") is False and job.get("persist_result"))
            or (job.get("status") == "selecting" and float(job.get("updated_at_epoch", 0)) > cutoff)
        }
        for job_id in cleanup_expired_guest_jobs(protected):
            delete_legal_acceptances_for_resource(job_id)
            delete_job(job_id)
        # Chunked uploads whose page went away: give back their lease, their
        # reserved analysis and their partial file without waiting for the
        # same person to try again.
        release_idle_chunked_sessions()
        _last_guest_cleanup = now
    if now - _last_saved_video_cleanup > 3600:
        for fight in list_expired_fight_videos():
            video = Path(fight.get("video_path") or "missing").resolve()
            if video.parent == UPLOADS.resolve():
                video.unlink(missing_ok=True)
                # And its browser-playable copy: the fight stays saved, so
                # the abandoned-file sweep protects that copy for ever.
                remove_derivative(video)
                mark_fight_video_deleted(fight["job_id"], int(fight["profile_id"]))
                record_security_event(
                    "video_retention_deleted", account_id=None, resource_type="fight",
                    resource_id=fight["job_id"], metadata={"scheduled": True},
                )
        jobs_before_cleanup = dict(list_jobs())
        cutoff = time.time() - SETTINGS.failed_upload_retention_hours * 3600
        protected = {
            job_id for job_id, job in jobs_before_cleanup.items()
            if job.get("status") in {"queued", "running"}
            or (job.get("status") == "complete" and job.get("history_saved") is False and job.get("persist_result"))
            or (job.get("status") == "selecting" and float(job.get("updated_at_epoch", 0)) > cutoff)
        }
        saved = {item["job_id"] for item in list_all_fight_storage()}
        for abandoned_job_id in cleanup_abandoned_processing_files(
            protected, saved, older_than_hours=SETTINGS.failed_upload_retention_hours,
        ):
            abandoned = jobs_before_cleanup.get(abandoned_job_id, {})
            if abandoned.get("usage_reserved") and abandoned.get("account_id"):
                release_analysis(int(abandoned["account_id"]), abandoned_job_id)
            delete_legal_acceptances_for_resource(abandoned_job_id)
            delete_job(abandoned_job_id)
            record_security_event(
                "abandoned_processing_files_deleted", resource_type="fight", resource_id=abandoned_job_id,
            )
        # Plans given from the admin page for a set time: the resolver already
        # ignores an ended one; this keeps the stored row honest.
        clear_expired_plan_overrides()
        _last_saved_video_cleanup = now
        # Bounce reports in noreply@ and support@ (core/bounces.py): read before
        # the emails below, so none goes to an address just found undeliverable.
        try:
            found = check_bounce_mailboxes(record_email_bounce)
            # For the admin page's Email health (app/admin_overview.py).
            _last_bounce_check.update(found, at=datetime.now(timezone.utc).isoformat())
            if found["bounces"]:
                LOGGER.info("bounce_check mailboxes=%s bounces=%s recorded=%s",
                            found["mailboxes"], found["bounces"], found["recorded"])
        except Exception:                                               # noqa: BLE001
            LOGGER.exception("bounce_check_failed")
        # A reminder to confirm the email address, once per unconfirmed account.
        try:
            _send_verification_reminders(datetime.now(timezone.utc))
        except Exception:                                               # noqa: BLE001
            LOGGER.exception("verification_reminder_sweep_failed")
        # The first-video email (app/first_video_email.py), once per new account.
        try:
            _send_first_video_emails(datetime.now(timezone.utc))
        except Exception:                                               # noqa: BLE001
            LOGGER.exception("first_video_email_sweep_failed")
        # The weekly progress email (app/weekly_email.py), a week after each signup and weekly from there.
        try:
            _send_weekly_emails(datetime.now(timezone.utc))
        except Exception:                                               # noqa: BLE001
            LOGGER.exception("weekly_email_sweep_failed")
        # Points for invites whose partner has now analysed a fight (core/referrals.py).
        try:
            _reward_referrals(datetime.now(timezone.utc))
        except Exception:                                               # noqa: BLE001
            LOGGER.exception("referral_reward_sweep_failed")
        # The training notes that bring people back (app/comeback_email.py) and
        # the second first-video note: after the weekly email, so they yield to it.
        try:
            _send_second_first_video_emails(datetime.now(timezone.utc))
            _send_comeback_emails(datetime.now(timezone.utc))
        except Exception:                                               # noqa: BLE001
            LOGGER.exception("comeback_email_sweep_failed")
        # The daily database backup (app/site_backup.py): the host has no
        # shell, so no cron job can run tools/backup_runtime.py.
        try:
            backup = site_backup.daily_backup_if_due()
        except Exception:                                           # noqa: BLE001
            LOGGER.exception("scheduled_backup_failed")
            backup = {"outcome": "failed", "error": "unexpected error"}
        if backup and backup["outcome"] in {"done", "failed"}:
            record_security_event(
                "database_backup_created" if backup["outcome"] == "done" else "database_backup_failed",
                severity="info" if backup["outcome"] == "done" else "warning", resource_type="backup",
                resource_id=backup.get("name", ""), metadata={"scheduled": True, **{
                    key: backup[key] for key in ("bytes", "error", "removed") if key in backup}},
            )


# The last time the bounce mailboxes were read, and what was found (admin page).
_last_bounce_check: dict = {}


def _undeliverable(account: dict) -> bool:
    """An address mail is known not to reach (core/bounces.py): no optional email
    goes to it - sending more would only hurt the site's standing with mail
    providers. Codes and password resets the person asks for are still tried."""
    return account.get("email_bounce_kind") in {"invalid", "blocked"}


def _send_first_video_emails(now: datetime) -> int:
    """Email new accounts that agreed to product emails and have not chosen a video yet."""
    base = SETTINGS.public_base_url or "https://warrioriq.eu"
    sent = 0
    for account_id in new_account_ids_between(*first_video_email.window(now)):
        marker = str(account_id)
        if has_security_event_for(first_video_email.EVENT, marker):
            continue
        account = get_account(account_id) or {}
        if (not account.get("email") or social.is_minor_account(account) or _undeliverable(account)
                or (SETTINGS.require_email_verification and not account.get("email_verified_at"))):
            continue
        profile_id = int(account.get("profile_id") or 0)
        uploaded = bool(profile_id and list_fights(profile_id)) or any(
            _job_account_id(job) == account_id for _, job in list_jobs())
        if uploaded:
            continue
        delivered = send_transactional_email(account["email"], first_video_email.SUBJECT, first_video_email.body(base),
                                             optional=True)
        record_security_event(first_video_email.EVENT, account_id=account_id, resource_type="account",
                              resource_id=marker, metadata={"email_delivery": "sent" if delivered else "unavailable"})
        sent += int(bool(delivered))
    return sent


# Every optional email (owner, 2026-12-01: more of them, but never a flood):
# the new ones below wait until three days after the last of these.
OPTIONAL_EMAIL_EVENTS = (first_video_email.EVENT, first_video_email.SECOND_EVENT, weekly_email.EVENT,
                         *comeback_email.EVENTS.values())


def _recently_emailed(account_id: int, now: datetime) -> bool:
    last = last_security_event_at(account_id, OPTIONAL_EMAIL_EVENTS)
    if not last:
        return False
    try:
        moment = datetime.fromisoformat(str(last))
    except ValueError:
        return False
    moment = moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    return now - moment < comeback_email.OPTIONAL_GAP


def _send_second_first_video_emails(now: datetime) -> int:
    """A week after sign-up, one more note to consenting accounts still without a video."""
    base = SETTINGS.public_base_url or "https://warrioriq.eu"
    sent = 0
    for account_id in new_account_ids_between(*first_video_email.second_window(now)):
        marker = str(account_id)
        if has_security_event_for(first_video_email.SECOND_EVENT, marker) or _recently_emailed(account_id, now):
            continue
        account = get_account(account_id) or {}
        if (not account.get("email") or social.is_minor_account(account) or _undeliverable(account)
                or (SETTINGS.require_email_verification and not account.get("email_verified_at"))):
            continue
        profile_id = int(account.get("profile_id") or 0)
        if (profile_id and list_fights(profile_id)) or any(_job_account_id(job) == account_id for _, job in list_jobs()):
            continue
        delivered = send_transactional_email(account["email"], first_video_email.SECOND_SUBJECT,
                                             first_video_email.second_body(base), optional=True)
        record_security_event(first_video_email.SECOND_EVENT, account_id=account_id, resource_type="account",
                              resource_id=marker, metadata={"email_delivery": "sent" if delivered else "unavailable"})
        sent += int(bool(delivered))
    return sent


def _send_comeback_emails(now: datetime) -> int:
    """A week, then three weeks, after someone's last fight or session (app/comeback_email.py)."""
    base = SETTINGS.public_base_url or "https://warrioriq.eu"
    sent = 0
    for account_id in weekly_email_account_ids():
        account = get_account(account_id) or {}
        if (not account.get("email") or _undeliverable(account)
                or (SETTINGS.require_email_verification and not account.get("email_verified_at"))):
            continue
        profile_id = int(account.get("profile_id") or 0)
        if not profile_id:
            continue
        fights = list_fights(profile_id)
        if not fights:
            continue
        sessions = list_training_sessions(profile_id)
        last = comeback_email.last_activity(fights, sessions)
        step = comeback_email.step_due(last, now)
        if step is None:
            continue
        marker = f"{account_id}:{step}:{last.date().isoformat()}"
        if has_security_event_for(comeback_email.EVENTS[step], marker) or _recently_emailed(account_id, now):
            continue
        default_fighter = (get_profile(profile_id) or {}).get("default_fighter", "A")
        records = [{"job_id": r["job_id"], "created_at": r.get("created_at"), "report": r["report"],
                    "fighter": _camp_fighter(r["report"], default_fighter)}
                   for r in reversed(_reports_for_profile(profile_id))]
        message = comeback_email.build(records, step, base, invite_link=_invite_link(account))
        delivered = bool(message) and send_transactional_email(account["email"], *message, optional=True)
        record_security_event(comeback_email.EVENTS[step], account_id=account_id, resource_type="account",
                              resource_id=marker, metadata={"email_delivery": "sent" if delivered else "unavailable"})
        sent += int(bool(delivered))
    return sent


def _send_weekly_emails(now: datetime) -> int:
    """Send the weekly progress email to everyone due one. Returns how many went.

    Each person's week runs from their own signup time, so the sends spread
    across the week instead of all landing on Monday morning.
    """
    base = SETTINGS.public_base_url or "https://warrioriq.eu"
    sent = 0
    for account_id in weekly_email_account_ids():
        if sent >= weekly_email.PER_SWEEP:
            break
        account = get_account(account_id) or {}
        week = weekly_email.cycle(account.get("created_at"), now)
        if not week:
            continue
        marker = f"{account_id}:c{week}"
        if has_security_event_for(weekly_email.EVENT, marker):
            continue
        if (not account.get("email") or _undeliverable(account)
                or (SETTINGS.require_email_verification and not account.get("email_verified_at"))):
            continue
        profile_id = int(account.get("profile_id") or 0)
        if not profile_id:
            continue
        if weekly_email.recent(last_security_event_at(account_id, (weekly_email.EVENT,)), now):
            # Had one under six days ago (the old Monday send): skip this week, not shift it.
            record_security_event(weekly_email.EVENT, account_id=account_id, resource_type="account",
                                  resource_id=marker, metadata={"email_delivery": "too_soon"})
            continue
        default_fighter = (get_profile(profile_id) or {}).get("default_fighter", "A")
        records = [{"job_id": r["job_id"], "created_at": r.get("created_at"), "report": r["report"],
                    "fighter": _camp_fighter(r["report"], default_fighter)}
                   for r in reversed(_reports_for_profile(profile_id))]
        message = weekly_email.build(records, list_training_sessions(profile_id), now, base,
                                     invite_link=_invite_link(account))
        # Recorded either way, so an account with nothing to say is not
        # re-read every hour of its send day.
        delivered = bool(message) and send_transactional_email(account["email"], *message, optional=True)
        record_security_event(weekly_email.EVENT, account_id=account_id, resource_type="account", resource_id=marker,
                              metadata={"email_delivery": "sent" if delivered else ("nothing" if not message else "unavailable")})
        sent += int(bool(delivered))
    return sent


def _schedule_maintenance() -> None:
    """Start the periodic sweep in the background when one is due.

    Single-flight: if a sweep is already running, a request never starts a
    second one and never waits for the first.
    """
    now = time.monotonic()
    if now - _last_guest_cleanup <= 600 and now - _last_saved_video_cleanup <= 3600:
        return
    if not _maintenance_lock.acquire(blocking=False):
        return

    def sweep() -> None:
        try:
            _run_periodic_maintenance()
        except Exception:                                           # noqa: BLE001
            LOGGER.exception("periodic_maintenance_failed")
        finally:
            _maintenance_lock.release()

    try:
        threading.Thread(target=sweep, name="warrioriq-maintenance", daemon=True).start()
    except Exception:                                               # noqa: BLE001
        _maintenance_lock.release()
        raise


# Public pages that read the same for every signed-out visitor: the legal
# pages, the guides and the homepage. Cached in the visitor's own browser for
# a few minutes (audit 2026-10-14, #4). "private", not "public": each page
# carries a per-response CSP nonce and the visitor's CSRF token, which a
# shared cache must never hand to somebody else.
STATIC_PUBLIC_PAGES = frozenset({
    "/", "/legal", "/terms", "/cookies", "/acceptable-use", "/refunds", "/video-upload-policy",
    "/sports-medical-disclaimer", "/eula", "/dmca", "/accessibility", "/ai-transparency", "/security",
    "/subprocessors", "/contact", "/kickboxing-fight-analysis", "/k1-fight-analysis",
    "/fight-video-analysis-for-coaches", "/how-to-record-a-fight-for-analysis",
})
STATIC_PUBLIC_MAX_AGE = 300


def _cacheable_public_page(request: Request, response) -> bool:
    """A signed-out GET of a static public page, with nothing of the visitor's own on it."""
    return bool(
        request.method == "GET"
        and response.status_code == 200
        and request.url.path in STATIC_PUBLIC_PAGES
        and not request.url.query
        and getattr(request.state, "account", None) is None
        and not request.cookies.get(ACTIVE_ANALYSIS_COOKIE)
        and not request.cookies.get(LAST_COMPLETED_ANALYSIS_COOKIE)
        and response.headers.get("content-type", "").lower().startswith("text/html"))


def _apply_response_headers(request: Request, response) -> None:
    """Security and caching headers every response carries, page or asset."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    response.headers.setdefault("X-Permitted-Cross-Domain-Policies", "none")
    if request.url.path.startswith(PRIVATE_ROUTE_PREFIXES):
        response.headers.setdefault("X-Robots-Tag", "noindex, nofollow")
    # Google's hosts are named only on a response that loads the Google tag:
    # a public marketing page, after the visitor accepted analytics
    # (google_tag_allowed). It used to load - and the policy to allow it - on
    # every page so Google's own tag detection could see the install; that put
    # private report URLs in a Google Ads page-view ping before any consent
    # (QA, 2026-10-07). An install that is only visible after consent is the
    # price of not doing that.
    analytics_allowed = bool(getattr(request.state, "google_tag_allowed", False))
    # A per-response nonce rather than 'unsafe-inline': an injected <script>
    # cannot know the value, so it does not run. Inline on*= attributes cannot
    # carry a nonce, which is why the templates have none (see base.html).
    script_src = f"'self' 'nonce-{request.state.csp_nonce}'"
    connect_src = "'self'"
    img_src = "'self' data:"
    # Tag Manager's noscript fallback is an iframe, which default-src would
    # block, so frame-src is only widened when a container is actually loaded.
    frame_src = "'self'"
    if analytics_allowed:
        script_src += " https://www.googletagmanager.com"
        # GA4 falls back to www.google.com/g/collect, and the Ads destination
        # sends its (non-personalised) page view to pagead2.googlesyndication
        # .com/ccm/collect. Both were refused by this policy after consent, so
        # those events never arrived (E4, QA 2026-10-11, checked in Chromium).
        # Google's documented origins for GA4 with Ads, and only here.
        google_ads = (" https://pagead2.googlesyndication.com https://googleads.g.doubleclick.net"
                      " https://www.google.com https://google.com")
        connect_src += (" https://*.google-analytics.com https://*.analytics.google.com"
                        " https://*.googletagmanager.com" + google_ads)
        img_src += " https://*.google-analytics.com https://*.googletagmanager.com" + google_ads
        if SETTINGS.gtm_container_id:
            frame_src += " https://www.googletagmanager.com"
    # Sign-in forms redirect to the provider, and form-action is enforced across
    # that redirect: with 'self' alone every social button is blocked by the
    # browser before it leaves the page. Only the pages carrying those forms
    # need the provider origins, so they are added on those pages only.
    form_action = " ".join(["'self'", *SOCIAL_AUTH.form_action_origins_for(request.url.path)])
    # The replay CDN, only when one is configured (SETTINGS.media_cdn_base_url).
    media_src = "'self' blob:"
    if SETTINGS.media_cdn_base_url and SETTINGS.media_signing_key:
        cdn = urlsplit(SETTINGS.media_cdn_base_url)
        if cdn.scheme == "https" and cdn.netloc:
            media_src += f" https://{cdn.netloc}"
    # blob: in media-src is the fight the visitor just chose, played from their
    # own device while it uploads. A blob: URL names something this page itself
    # created from a file the person picked - it cannot address anything remote
    # - so it widens nothing an attacker can reach, and without it the browser
    # refuses to play the file its owner is sitting in front of.
    response.headers.setdefault(
        "Content-Security-Policy",
        f"default-src 'self' data:; script-src {script_src}; style-src 'self' 'unsafe-inline'; "
        f"img-src {img_src}; media-src {media_src}; connect-src {connect_src}; frame-src {frame_src}; "
        f"frame-ancestors 'none'; form-action {form_action}",
    )
    if _cacheable_public_page(request, response):
        response.headers.setdefault("Cache-Control", f"private, max-age={STATIC_PUBLIC_MAX_AGE}")
        # Signing in changes the cookie, and with it which copy may be used.
        response.headers["Vary"] = ", ".join(
            filter(None, [response.headers.get("Vary"), "Cookie"]))
    elif request.url.path.startswith(("/result/", "/replay/", "/media/", "/api/", "/profile", "/history", "/dashboard", "/coach", "/camp", "/s/", "/f/",
                                         # The deletion link (2026-11-16).
                                         "/settings", "/account/")):
        # setdefault, so a route that has already chosen keeps its value.
        # /media/ does exactly that: a fight video is private but not
        # volatile, and re-sending 101 MB on every seek is not privacy.
        response.headers.setdefault("Cache-Control", "no-store")
    elif request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", _static_cache_control(request))
    if _request_is_secure(request):
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")


# Where new accounts stop (owner, 2026-11-22: of 8 accounts made in a week,
# 2 analysed a fight, and nothing said where the other 6 stopped). Each step
# is recorded once per account in security_events - no new table - and every
# refusal on the way is recorded each time, with the reason the person was
# shown. The admin page reads them back (app/admin_overview.py onboarding).
# Nothing is stored but the step, a status code and that server-written reason.
JOURNEY_ONCE = ("journey_upload_page", "journey_video_chosen", "journey_upload_started",
                "journey_video_uploaded", "journey_fighter_picker", "journey_fighters_picked")


def _journey_failed(job: dict | None, reason: str, job_id: str = "") -> None:
    """An analysis that started and failed, against the account that started it; and an email to say so."""
    if job_id:
        _email_analysis_outcome(job_id, job, ready=False)
    owner = str((job or {}).get("owner_key") or "")
    if not owner.startswith("account:"):
        return
    try:
        record_security_event("journey_analysis_failed", account_id=int(owner.split(":", 1)[1]),
                              severity="warning", resource_type="fight", resource_id=job_id or None,
                              metadata={"reason": reason[:120]})
    except Exception:                                                   # noqa: BLE001
        LOGGER.exception("journey_record_failed")


def _journey_event(method: str, path: str, status: int) -> str | None:
    refused = status >= 400
    if method == "GET" and status == 200 and (path == "/analyze" or path.startswith("/analyze/")):
        return "journey_upload_page"
    if method == "GET" and status == 200 and path.startswith("/select/"):
        return "journey_fighter_picker"
    if method == "POST" and (path == "/upload" or path == "/api/upload/begin"
                             or (path.startswith("/api/upload/") and path.endswith("/finish"))):
        if refused:
            return "journey_upload_refused"
        # Begun is its own step (2026-11-24): of the people who open the upload
        # page and never upload, it says whether they pressed Upload at all.
        return "journey_video_uploaded" if path != "/api/upload/begin" else "journey_upload_started"
    if method == "POST" and path == "/api/journey/video-chosen" and not refused:
        return "journey_video_chosen"
    if method == "POST" and path.startswith("/api/start/"):
        return "journey_start_refused" if refused else "journey_fighters_picked"
    return None


@app.post("/api/journey/video-chosen", status_code=204, include_in_schema=False,
          dependencies=[Depends(require_csrf)])
def journey_video_chosen(request: Request) -> Response:
    """The upload page says a video was picked on this device (2026-11-24).

    Nothing about the video is sent: the step is the whole record, written by
    the journey middleware like every other step, once per account. It splits
    "opened the upload page" from "chose a video", which the server cannot see
    because a file stays on the phone until Upload is pressed.
    """
    return Response(status_code=204)


def _json_detail(response) -> str:
    """The "detail" of a JSON refusal built in a middleware (its body is at hand), else ""."""
    body = getattr(response, "body", None)
    if not body or response.status_code < 400:
        return ""
    try:
        return str(json.loads(body).get("detail") or "")
    except (ValueError, AttributeError, TypeError):
        return ""


def _refusal(request: Request, detail: str, status_code: int, **extra) -> JSONResponse:
    """A JSON refusal whose words reach the admin funnel (owner, 2026-12-05).

    Refusals answered as JSON from a route, rather than raised, were recorded
    as a bare "HTTP 400" or "HTTP 429" in "Where new accounts stop".
    """
    request.state.journey_reason = detail
    return JSONResponse({"detail": detail, **extra}, status_code=status_code)


def _record_journey(account_id: int, event: str, status: int, reason: str) -> None:
    if event in JOURNEY_ONCE and has_security_event(account_id, event):
        return
    metadata = {"status": int(status)}
    if reason:
        metadata["reason"] = reason[:200]
    record_security_event(event, account_id=account_id,
                          severity="warning" if event.endswith("_refused") else "info", metadata=metadata)


# Pages an account behind on its policies can still open (2026-11-25): the
# policies themselves and the legal documents, everything about its own data
# (download or delete it without accepting anything new), and signing out.
_POLICY_GATE_OPEN = ("/policies", "/logout", "/legal", "/privacy", "/settings", "/account", "/auth/",
                     "/forgot-password", "/password-reset", "/verify", "/static/", "/api/", "/healthz")


def _policy_gate(request: Request) -> str | None:
    """Where to send a signed-in account whose accepted policy version is behind.

    After sign-in it was sent to /policies once, but any other page still
    opened, so the "I accept" could simply be skipped (owner, 2026-11-25:
    "fix them"). Only page views are sent there - a GET asking for HTML - so
    images, data requests and the analysis worker are never redirected.
    """
    if request.method not in {"GET", "HEAD"} or "text/html" not in request.headers.get("accept", ""):
        return None
    account = getattr(request.state, "account", None)
    if not account or not policies_outdated(account):
        return None
    path = request.url.path
    if path.startswith(_POLICY_GATE_OPEN) or path.strip("/") in LEGAL_DOCUMENTS:
        return None
    target = path + (f"?{request.url.query}" if request.url.query else "")
    return f"/policies?next={quote(_safe_next(target), safe='')}"


@app.middleware("http")
async def viewer_context(request: Request, call_next):
    rejected_host = next(
        (
            candidate for candidate in (
                request.headers.get("host", ""),
                _forwarded_header(request, "x-forwarded-host", "") if request.headers.get("x-forwarded-host") else None,
            )
            if candidate is not None and not _trusted_request_host(candidate)
        ),
        None,
    )
    if rejected_host is not None:
        # Name the host that was refused. Without this a deployment reached
        # under a hostname nobody listed in WARRIORIQ_ALLOWED_HOSTS is a blank
        # 400 with nothing to act on. Logged rather than recorded as a security
        # event, so an unauthenticated request cannot drive a database write.
        LOGGER.warning("untrusted_request_host host=%r path=%s", rejected_host[:120], _loggable_path(request.url.path))
        return JSONResponse({"detail": "Unrecognized website address."}, status_code=400)
    request_started = time.perf_counter()
    request_id = request.headers.get("x-request-id", "").strip()[:64] or uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    forwarded_scheme = _external_scheme(request)
    public_host = urlsplit(SETTINGS.public_base_url).netloc.lower()
    forwarded_host = _forwarded_header(
        request, "x-forwarded-host", request.headers.get("host", request.url.netloc)
    ).lower()
    if public_host and forwarded_host == f"www.{public_host}":
        target = f"{SETTINGS.public_base_url}{request.url.path}"
        if request.url.query:
            target += f"?{request.url.query}"
        return RedirectResponse(target, status_code=308)
    # Render may call the health probe over its private HTTP network. Keep that
    # endpoint directly reachable while redirecting public browser traffic.
    if request.url.path not in _HEALTH_PATHS and SETTINGS.public_base_url.startswith("https://") and forwarded_scheme != "https":
        target = f"{SETTINGS.public_base_url}{request.url.path}"
        if request.url.query:
            target += f"?{request.url.query}"
        return RedirectResponse(target, status_code=308)
    # One unpredictable value per response, carried by every <script> the
    # templates emit, so the policy can name it instead of 'unsafe-inline'.
    request.state.csp_nonce = secrets.token_urlsafe(18)
    if _is_lightweight_request(request.url.path):
        response = await call_next(request)
        response.headers.setdefault("X-Request-ID", request_id)
        response.headers.setdefault(
            "Server-Timing", f"app;dur={(time.perf_counter() - request_started) * 1000.0:.1f}")
        _apply_response_headers(request, response)
        return response
    if SETTINGS.request_rate_limit_per_minute:
        client = _client_ip(request)
        wait = _take_rate_slot("site", client, SETTINGS.request_rate_limit_per_minute, 60)
        if wait is not None:
            LOGGER.warning("site_rate_limited path=%s retry_after=%s", _loggable_path(request.url.path), wait)
            response = _rate_limited_response(request, wait)
            _apply_response_headers(request, response)
            return response
    guest_id = request.cookies.get(GUEST_COOKIE)
    new_guest = not guest_id or len(guest_id) < 24 or len(guest_id) > 96
    request.state.guest_id = session_token() if new_guest else guest_id
    # The CSRF token is per visitor, not per form, and is issued to signed-out
    # visitors too - the login and signup posts are exactly the ones that need
    # it, and neither has an account yet. A cookie of the wrong shape counts as
    # absent and is replaced, so a stale value cannot lock somebody out.
    existing_csrf = usable_csrf_token(request.cookies.get(CSRF_COOKIE))
    new_csrf = existing_csrf is None
    request.state.csrf_token = issue_csrf_token() if new_csrf else existing_csrf
    await run_in_threadpool(_load_viewer_state, request)
    oauth_callback = request.url.path.startswith("/auth/") and request.url.path.endswith("/callback")
    if (
        request.method in {"POST", "PUT", "PATCH", "DELETE"}
        and request.url.path != "/stripe/webhook"
        and not oauth_callback
    ):
        expected_origin = _external_origin(request)
        source = request.headers.get("origin") or request.headers.get("referer")
        if source:
            parsed = urlsplit(source)
            source_origin = f"{parsed.scheme}://{parsed.netloc}".lower()
            if source_origin != expected_origin:
                return JSONResponse({"detail": "Cross-site request blocked."}, status_code=403)
        if request.headers.get("sec-fetch-site", "").lower() == "cross-site":
            return JSONResponse({"detail": "Cross-site request blocked."}, status_code=403)
    _schedule_maintenance()
    policy_page = _policy_gate(request)
    if policy_page is not None:
        response = RedirectResponse(policy_page, status_code=303)
    elif is_fight_upload(request.scope):
        response = await _admit_fight_upload(request, call_next)
    else:
        response = await call_next(request)
    duration_ms = (time.perf_counter() - request_started) * 1000.0
    journey_account = getattr(request.state, "account", None)
    journey = _journey_event(request.method, request.url.path, response.status_code) if journey_account else None
    if journey:
        try:
            await run_in_threadpool(_record_journey, int(journey_account["id"]), journey, response.status_code,
                                    str(getattr(request.state, "journey_reason", "") or "")
                                    or _json_detail(response))
        except Exception:                                               # noqa: BLE001 - never costs the page
            LOGGER.exception("journey_record_failed")
    response.headers.setdefault("X-Request-ID", request_id)
    response.headers.setdefault("Server-Timing", f"app;dur={duration_ms:.1f}")
    LOGGER.info(
        "request_complete request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
        request_id, request.method, _loggable_path(request.url.path), response.status_code, duration_ms,
    )
    if _is_counted_page_view(request, response):
        try:
            # Off the event loop: the batch flush is a database write, and on
            # the event loop it held every other request until it finished.
            await run_in_threadpool(record_page_view, _counted_path(_loggable_path(request.url.path)))
        except Exception:  # pragma: no cover - counting must never cost a page
            # A visitor came for the page, not for the statistic. If the write
            # fails the page still has to be served, so this swallows rather
            # than raises, and says so in the log instead.
            LOGGER.warning("page_view_not_counted path=%s", _loggable_path(request.url.path))
    _apply_response_headers(request, response)
    if new_guest:
        response.set_cookie(
            GUEST_COOKIE, request.state.guest_id, max_age=60 * 60 * 24,
            httponly=True, samesite="lax", secure=_request_is_secure(request),
        )
    if new_csrf:
        # httponly on purpose. The usual double-submit recipe makes this
        # readable so scripts can copy it, which hands the token to any
        # injected script as well; the page carries the value instead, from
        # server state. See core/csrf.py.
        response.set_cookie(
            CSRF_COOKIE, request.state.csrf_token, max_age=60 * 60 * 24 * 30,
            httponly=True, samesite="lax", secure=_request_is_secure(request),
        )
    return response


@app.exception_handler(StarletteHTTPException)
async def http_error_page(request: Request, exc: StarletteHTTPException):
    request.state.journey_reason = str(exc.detail or "")
    if _wants_json(request):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)
    if exc.status_code == 405 and request.method in {"GET", "HEAD"}:
        # A browser opening an action address (/share/<id>, /story/<id>, a
        # cancel or revoke) as a link: those answer only to their form, so
        # there is no page here. It read "405 Method Not Allowed" (QA,
        # 2026-10-07); a visitor gets the ordinary not-found page instead.
        exc = StarletteHTTPException(404)
    if not hasattr(request.state, "account"):
        # An asset or probe request: the page layout needs the visitor context
        # those requests deliberately skip, so the refusal is plain text.
        return PlainTextResponse(str(exc.detail or ""), status_code=exc.status_code, headers=exc.headers)
    title = {
        400: "That request needs attention",
        403: "This area is private",
        404: "That page left the ring",
        410: "This link has expired",
        413: "That file is too large",
        # Every 429 that reaches this page is a request-rate limit; the
        # analysis allowance answers as JSON on the upload routes instead.
        429: "Slow down for a moment",
        503: "This feature is not launch-ready",
        507: "Storage is temporarily full",
    }.get(exc.status_code, "WarriorIQ could not complete that request")
    detail = str(exc.detail or "")
    try:
        from http import HTTPStatus

        # "Not Found" under the headline is the raw status phrase, not a
        # sentence (walkthrough, 2026-11-16): the page's own wording is used.
        if detail == HTTPStatus(exc.status_code).phrase:
            detail = ""
    except ValueError:
        pass
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context={"request": request, "status_code": exc.status_code, "error_title": title, "error_detail": detail},
        status_code=exc.status_code,
        headers=exc.headers,
    )


INVALID_REQUEST_DETAIL = ("Some information in that request was missing or not valid. "
                          "Reload the page and try again.")


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    """A request whose fields did not validate, said in a sentence.

    FastAPI's own answer puts a list of objects in `detail`, and every page
    shows `detail` as text: the selection page read "[object Object],[object
    Object]" (walkthrough, 2026-11-09). The list stays available as `errors`.
    """
    if _wants_json(request) or request.url.path.startswith("/api/"):
        return JSONResponse({"detail": INVALID_REQUEST_DETAIL, "errors": jsonable_encoder(exc.errors())},
                            status_code=422)
    return await http_error_page(request, StarletteHTTPException(400, INVALID_REQUEST_DETAIL))


@app.exception_handler(Exception)
async def unexpected_error_page(request: Request, exc: Exception):
    request.state.journey_reason = "unexpected server error"
    LOGGER.exception("Unhandled request failure", exc_info=exc)
    detail = "WarriorIQ could not complete this request. Please try again."
    if _wants_json(request):
        return JSONResponse({"detail": detail}, status_code=500)
    if not hasattr(request.state, "account"):
        # No page context to render error.html with: the standalone branded
        # page instead of bare text.
        from app.startup_guard import branded_page

        return HTMLResponse(branded_page(
            "Something went wrong.",
            'WarriorIQ could not complete this request. Please try again, or <a href="/">go to the homepage</a>.'),
            status_code=500, headers={"Cache-Control": "no-store"})
    try:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context={
                "request": request,
                "status_code": 500,
                "error_title": "WarriorIQ hit a technical problem",
                "error_detail": detail,
            },
            status_code=500,
        )
    except Exception:                                                   # noqa: BLE001
        # The layout itself failed (it reads the same state that just broke).
        LOGGER.exception("error_page_render_failed")
        from app.startup_guard import branded_page

        return HTMLResponse(branded_page("Something went wrong.", html.escape(detail)), status_code=500,
                            headers={"Cache-Control": "no-store"})


ANNOTATION_TECHNIQUES = (
    "none",
    "jab", "cross", "left_hook", "right_hook", "left_uppercut", "right_uppercut",
    "backfist", "spinning_backfist", "left_low_kick", "right_low_kick",
    "left_body_kick", "right_body_kick", "left_head_kick", "right_head_kick",
    "left_front_kick", "right_front_kick", "left_push_kick", "right_push_kick",
    "left_knee", "right_knee",
)


def _event_prediction(event: dict) -> dict:
    return {
        "fighter": event.get("fighter", "A"),
        "technique": event.get("technique", "none"),
        "target": event.get("target"),
        "outcome": event.get("outcome", "uncertain"),
        "family": event.get("family", "punch"),
        "limb": event.get("limb", "hand"),
    }


def _prediction_at(report: dict, event_time: float) -> dict | None:
    candidates = report.get("events") or (report.get("key_moments", []) + report.get("illegal_moves", []))
    if not candidates:
        return None
    closest = min(candidates, key=lambda event: abs(float(event.get("peak_time", -1)) - event_time))
    if abs(float(closest.get("peak_time", -1)) - event_time) > 0.02:
        return None
    return _event_prediction(closest)


def _strike_from_dict(event: dict) -> StrikeEvent:
    fighter = str(event.get("fighter", "A")).upper()
    return StrikeEvent(
        fighter=fighter,
        opponent="B" if fighter == "A" else "A",
        round_number=event.get("round_number"),
        start_frame=int(event.get("start_frame", 0)),
        peak_frame=int(event.get("peak_frame", 0)),
        end_frame=int(event.get("end_frame", 0)),
        start_time=float(event.get("start_time", event.get("peak_time", 0))),
        peak_time=float(event.get("peak_time", 0)),
        end_time=float(event.get("end_time", event.get("peak_time", 0))),
        technique=str(event.get("technique", "none")),
        family=str(event.get("family", "punch")),
        limb=str(event.get("limb", "hand")),
        outcome=str(event.get("outcome", "uncertain")),
        target=event.get("target"),
        confidence=1.0 if event.get("human_verified") else float(event.get("confidence", 0)),
        contact_confidence=1.0 if event.get("human_verified") else float(event.get("contact_confidence", 0)),
        model_source="human_ground_truth" if event.get("human_verified") else str(event.get("model_source", "temporal_rules")),
        # Rebuilding an event without its evidence quietly changes what it
        # means. Scoring reads foot_lift_torsos from here to tell a kick from a
        # step, so dropping it made every kick in a saved report unscoreable -
        # a different answer from the same fight depending on whether it came
        # from the analysis or from disk.
        evidence=dict(event.get("evidence") or {}),
    )


def _round_number_at(report: dict, event_time: float) -> int | None:
    for item in report.get("rounds", []):
        if float(item.get("start_seconds", 0)) <= event_time <= float(item.get("end_seconds", 0)):
            return item.get("number")
    return None


def _confirmed_metrics(report: dict, events: list[StrikeEvent]) -> dict:
    """Replace action-derived fields with human labels while retaining pose measurements."""
    metrics = deepcopy(report.get("metrics", {}))
    duration_minutes = max(1 / 60, float(report.get("performance", {}).get("segment_duration_seconds", 0)) / 60)
    for fighter in ("A", "B"):
        own = metrics.setdefault(fighter, {})
        fighter_events = [event for event in events if event.fighter == fighter]
        landed = [event for event in fighter_events if event.outcome == "clean"]
        attempts = len(fighter_events)
        techniques: dict[str, int] = {}
        families: dict[str, int] = {}
        targets: dict[str, int] = {}
        for event in fighter_events:
            techniques[event.technique] = techniques.get(event.technique, 0) + 1
            families[event.family] = families.get(event.family, 0) + 1
        for event in landed:
            if event.target:
                targets[event.target] = targets.get(event.target, 0) + 1
        own["attacks"] = {
            "attempts": attempts,
            "landed": len(landed),
            "clean": len(landed),
            "likely_landed": 0,
            "blocked": sum(event.outcome == "blocked" for event in fighter_events),
            "checked": sum(event.outcome == "checked" for event in fighter_events),
            "missed": sum(event.outcome == "missed" for event in fighter_events),
            "uncertain": sum(event.outcome == "uncertain" for event in fighter_events),
            "accuracy": len(landed) / attempts if attempts else None,
            "techniques": techniques,
            "families": families,
            "targets_landed": targets,
        }
        own["strongest_weapon"] = max(
            (event.technique for event in landed),
            key=lambda technique: sum(item.technique == technique for item in landed),
            default=None,
        )
        ordered = sorted(fighter_events, key=lambda event: event.peak_time)
        combo_times = [ordered[index].peak_time for index in range(1, len(ordered)) if ordered[index].peak_time - ordered[index - 1].peak_time <= 1.25]
        own["combinations"] = {"count": len(combo_times), "max_length": 2 if combo_times else 0, "times": combo_times[:12]}
        own["counters"] = {"count": 0, "times": []}
        own["defenses"] = {}
        vulnerabilities: dict[str, int] = {}
        for event in events:
            if event.fighter != fighter and event.outcome == "clean" and event.target:
                vulnerabilities[event.target] = vulnerabilities.get(event.target, 0) + 1
        own["vulnerability_targets"] = vulnerabilities
        dashboard = own.setdefault("dashboard", {})
        dashboard["activity_attempts_per_minute"] = attempts / duration_minutes
        dashboard["combinations_per_minute"] = len(combo_times) / duration_minutes
        dashboard["technique_execution_confidence"] = len(landed) / attempts if attempts else None
        dashboard["defense_response_rate"] = None
    return metrics


def _counted_strikes(report: dict, families: tuple[str, ...]) -> list[dict]:
    """Every strike behind the counts on the page, so a fighter can check them.

    Built from the same list and the same duplicate rule as the statistics
    block (fight_stats._deduplicate over event_feed), and filtered to the same
    families, so the list and the number above it cannot disagree.
    """
    feed = report.get("event_feed") or []
    rows = []
    for item in _deduplicate_strikes(feed):
        family = item.get("family")
        if family not in families or item.get("fighter") not in {"A", "B"}:
            continue
        try:
            seconds = float(item.get("time_seconds", item.get("peak_time")))
        except (TypeError, ValueError):
            continue
        rows.append({"fighter": item["fighter"], "family": family, "seconds": seconds,
                     "round": item.get("round_number"),
                     "clock": "%d:%04.1f" % (int(seconds // 60), seconds % 60)})
    return sorted(rows, key=lambda row: row["seconds"])


def _with_checks(job_id: str, rows: list[dict]) -> list[dict]:
    """The owner's earlier one-tap answers, so the page shows what they said."""
    checks = _strike_checks(job_id)
    for row in rows:
        row["check"] = checks.get((row["fighter"], round(row["seconds"], 3)))
    return rows


QUICK_CHECK_POOL = 12      # moments sent to the page; it asks three at a time


def _owns_fight(request: Request, job_id: str) -> bool:
    """The signed-in person's own fight: not a coach's or a gym's view of someone else's."""
    fight = get_fight(job_id)
    profile_id = _profile_id(request)
    return bool(fight and profile_id is not None and int(fight["profile_id"]) == profile_id)


def _may_check_strikes(request: Request, job_id: str) -> bool:
    """Who may give one-tap answers on a fight's counted strikes.

    Administrators, as before, and since 2026-11-24 the fight's own owner
    (owner: no more hand labelling, so the answers come from the people whose
    fights they are, one tap at a time). Never an under-18 account, as with
    the training opt-in.
    """
    if not _account(request) or not _authorized_job(request, job_id):
        return False
    if _is_admin(request):
        return True
    return _owns_fight(request, job_id) and not social.is_minor_account(_account(request))


def _quick_check(request: Request, job_id: str, report: dict, families: tuple[str, ...],
                 identity_trusted: bool, names: dict) -> dict | None:
    """"Did WarriorIQ get these right?": a few counted strikes for the owner to answer.

    Only where an answer means something: the person may answer, who is who
    held (a strike credited to the wrong person is not a question about the
    strike), the video is still here to watch, and something was counted.
    The moments are spread across the fight, the unanswered ones only.
    """
    if not identity_trusted or report.get("video_removed") or not families:
        return None
    if not _may_check_strikes(request, job_id):
        return None
    rows = _with_checks(job_id, _counted_strikes(report, families))
    open_rows = [row for row in rows if not row.get("check")]
    if not open_rows:
        return None
    if len(open_rows) > QUICK_CHECK_POOL:
        step = len(open_rows) / QUICK_CHECK_POOL
        open_rows = [open_rows[int(i * step)] for i in range(QUICK_CHECK_POOL)]
    return {"items": [{"seconds": round(row["seconds"], 3), "fighter": row["fighter"], "family": row["family"],
                       "clock": row["clock"]} for row in open_rows],
            "answered": len(rows) - len([row for row in rows if not row.get("check")]),
            "names": {"A": names.get("A", "Fighter A"), "B": names.get("B", "Fighter B")}}


def _wrong_sport(report: dict, job: dict) -> dict | None:
    """An MMA video analysed as a striking sport, told plainly (core.ground.looks_like_grappling).

    Worked out from the fight itself, so it costs nothing and needs no AI
    service. It can tell ground fighting from stand-up, and nothing finer:
    kickboxing against taekwondo against boxing is not separable this way.
    """
    sport = (report.get("scorecard") or {}).get("sport") or _job_sport(job)
    if sport not in STRIKING_SPORTS:
        return None
    grappling = looks_like_grappling(report.get("went_down"))
    if grappling is None:
        return None
    return {**grappling, "chosen": RULESET_SPORTS.get(sport, sport)}


def _ground_time_view(report: dict) -> dict | None:
    """Time on the ground for an MMA report (core/ground_time.py), or None.

    Shown only where the analysis read it: MMA, with a fitted head, and
    enough seconds read. It is time on the ground, not who controlled it.
    """
    ground = report.get("ground_time") or {}
    read = int(ground.get("read_seconds") or 0)
    if read < 10:
        return None
    rounds = []
    for number, line in sorted((ground.get("rounds") or {}).items(), key=lambda kv: str(kv[0])):
        seen = int(line.get("read_seconds") or 0)
        if seen:
            rounds.append({"round": number, "clock": _clock(int(line.get("ground_seconds") or 0)),
                           "share": round(100 * int(line.get("ground_seconds") or 0) / seen)})
    seconds = int(ground.get("ground_seconds") or 0)
    return {"clock": _clock(seconds), "read_clock": _clock(read), "share": round(100 * seconds / read),
            "rounds": rounds if len(rounds) > 1 else []}


def _went_down(job_id: str, report: dict) -> list[dict]:
    """The moments someone went down (core.ground), with the owner's answers.

    Not attributed to a fighter, so shown whether or not identity held: it
    only says that someone was down at that second.
    """
    answers = _down_checks(job_id)
    rows = []
    for moment in (report.get("went_down") or {}).get("moments") or []:
        try:
            seconds = float(moment["seconds"])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append({"seconds": seconds, "round": moment.get("round"),
                     "down_seconds": int(moment.get("down_seconds") or 0),
                     "clock": "%d:%02d" % (int(seconds // 60), int(seconds % 60)),
                     "check": answers.get(round(seconds, 3))})
    return rows


def _estimate_score_withheld_for_punches(report: dict) -> None:
    """Give a stored report the estimated score it would get today.

    Reports analysed while punch counts were withheld stored the status
    "punch_counting_unavailable" and no score. That status is only reached
    after the identity and coverage checks passed, so rebuilding the
    scorecard from the stored events changes nothing but that one decision.
    Rebuilt on read, never written back.
    """
    if not STRIKE_COUNTS_PUBLISHED or STRIKE_COUNTS_PRECISION_VALIDATED:
        return
    scorecard = report.get("scorecard") or {}
    if scorecard.get("status") != "punch_counting_unavailable":
        return
    report["scorecard"] = build_preliminary_scorecard(
        [_strike_from_dict(item) for item in report.get("events", [])],
        scorecard.get("ruleset") or report.get("setup", {}).get("ruleset", "K1"),
        [int(item["number"]) for item in report.get("rounds", []) if item.get("selected", True)],
        report.get("tracking", {}),
        report.get("video", {}).get("analysis_target", "BOTH"),
    )


def _keep_plausibility_verdict(statistics: dict, previous: dict) -> dict:
    """A rebuilt statistics block keeps an earlier "impossible counts" verdict.

    Rebuilds here have no analysed duration to judge a rate against, so they
    cannot repeat the check (core/count_plausibility.py) - and must not undo it.
    """
    earlier = (previous or {}).get("plausibility") or {}
    if earlier.get("implausible"):
        statistics["plausibility"] = earlier
        statistics["attempt_counts_available"] = False
        statistics["action_labels_available"] = False
    return statistics


def _withhold_score_while_counts_are_off(report: dict) -> None:
    """No estimated score while strike counts are switched off.

    The estimated score is built from the same automatic strike counts the
    flag withholds (core.report.STRIKE_COUNTS_PUBLISHED), so a report stored
    while counts were on loses its score on read too. Never written back.
    """
    implausible = counts_implausible(report)
    # Shown only while this fight's strike numbers are, by the one rule every
    # page uses (core.report.strike_numbers_shown): a score built from counts
    # the page withholds would be the same numbers in another form (audit
    # 2026-10-14, #7).
    counts_on = bool(strike_numbers_shown(report))
    # The score's own switch too (core/features.py): marketing, pricing and
    # the report all read it, so a score is shown only while it is on.
    if counts_on and feature_is_on("scoring") and not implausible:
        return
    scorecard = report.get("scorecard") or {}
    if scorecard.get("available") or scorecard.get("status") == "punch_counting_unavailable":
        # A score built from counts no real fight could produce is withheld
        # too (core/count_plausibility.py).
        report["scorecard"] = {
            **scorecard, "available": False, "totals": {"A": None, "B": None}, "rounds": [],
            "winner_estimate": None,
            "status": ("strike_counts_implausible" if implausible
                       else "strike_counts_off" if not counts_on else "scoring_off"),
        }


def _withhold_unverified_action_report(report: dict, reason: str) -> None:
    ruleset = report.get("setup", {}).get("ruleset", "K1")
    round_numbers = [int(item["number"]) for item in report.get("rounds", []) if item.get("selected", True)]
    candidate_events = [_strike_from_dict(item) for item in report.get("events", [])]
    report["scorecard"] = build_preliminary_scorecard(
        candidate_events,
        ruleset,
        round_numbers,
        report.get("tracking", {}),
        report.get("video", {}).get("analysis_target", "BOTH"),
    )
    empty = {"strengths": [], "improvements": [], "drills": [], "note": reason}
    report["coaching"] = {"A": dict(empty), "B": dict(empty)}
    report["sport_coaching"] = {"A": None, "B": None}
    report["training_plan"] = {"A": [], "B": []}
    report["training_progression"] = {"A": [], "B": []}
    for fighter in ("A", "B"):
        own = report.get("metrics", {}).get(fighter)
        if not own:
            continue
        own["attacks"] = {
            "attempts": 0, "landed": 0, "clean": 0, "likely_landed": 0,
            "blocked": 0, "checked": 0, "missed": 0, "uncertain": 0,
            "accuracy": None, "techniques": {}, "families": {}, "targets_landed": {},
        }
        own["strongest_weapon"] = None
        own["combinations"] = {"count": 0, "max_length": 0, "times": []}
        own["counters"] = {"count": 0, "times": []}
        own["defenses"] = {}
        own["vulnerability_targets"] = {}
        dashboard = own.setdefault("dashboard", {})
        dashboard.update({
            "technique_execution_confidence": None,
            "defense_response_rate": None,
            "activity_attempts_per_minute": 0.0,
            "combinations_per_minute": 0.0,
        })


def _apply_human_scorecard(report: dict, confirmed_events: list[StrikeEvent]) -> None:
    if report.get("video", {}).get("analysis_target", "BOTH") != "BOTH":
        report.setdefault("scorecard", {}).update({
            "available": False,
            "totals": {"A": None, "B": None},
            "rounds": [],
            "winner_estimate": None,
            "status": "both_fighters_required",
            "disclaimer": "To receive an estimated scorecard, choose Analyse both fighters. A one-fighter analysis does not count the opponent's points.",
        })
        return
    ruleset = report.get("setup", {}).get("ruleset", "K1")
    round_numbers = [int(item["number"]) for item in report.get("rounds", []) if item.get("selected", True)]
    report["scorecard"] = score_fight(confirmed_events, ruleset, round_numbers, [], reliable=True)
    report["scorecard"].update({
        "status": "human_reviewed",
        "disclaimer": "Human-reviewed training estimate based only on actions confirmed while watching the video; it is not an official judges' score.",
        "evidence": {
            "verified_scoring_actions": int(report["scorecard"].get("verified_actions_counted", len(confirmed_events))),
            "fighter_A_tracking_coverage": float(report.get("tracking", {}).get("fighter_A_coverage", 0)),
            "fighter_B_tracking_coverage": float(report.get("tracking", {}).get("fighter_B_coverage", 0)),
            "evidence_source": "human_ground_truth",
        },
    })


def _apply_report_annotations(
    report: dict,
    annotations: list[dict],
    human_review_complete: bool = False,
    review_status: str | None = None,
) -> None:
    """Expose only validated-model or human-confirmed actions as fight evidence."""
    trust = report_evidence_trust(report)
    automated_trusted = bool(trust["automated_evidence_trusted"]) and all(
        accepted_model_event(event) for event in report.get("events", [])
    )
    integrity = report.setdefault("integrity", {})
    integrity.update(trust)
    status = review_status or ("complete" if human_review_complete else "in_progress")
    full_review_complete = status == "complete"
    scorecard_review_complete = status in {"scorecard_complete", "complete"}
    integrity["human_review_complete"] = full_review_complete
    integrity["scorecard_human_review_complete"] = scorecard_review_complete
    integrity["review_status"] = status

    displayed: dict[str, dict] = {}
    if automated_trusted:
        for source in (report.get("key_moments", []), report.get("illegal_moves", [])):
            for event in source:
                key = f"{float(event.get('peak_time', 0)):.3f}"
                if not accepted_model_event(event):
                    continue
                item = dict(event)
                item["original_prediction"] = _event_prediction(event)
                item["evidence_source"] = "validated_model"
                displayed[key] = item

    raw_events = report.get("events", [])
    for annotation in annotations:
        event_time = float(annotation["event_time"])
        key = f"{event_time:.3f}"
        corrected_time = float(annotation["corrected"].get("contact_time", event_time))
        corrected_key = f"{corrected_time:.3f}"
        closest = min(raw_events, key=lambda event: abs(float(event.get("peak_time", -999)) - event_time), default=None)
        if closest is None or abs(float(closest.get("peak_time", -999)) - event_time) > 0.04:
            closest = {
                "fighter": annotation["corrected"].get("fighter", "A"),
                "round_number": _round_number_at(report, event_time),
                "start_frame": 0, "peak_frame": 0, "end_frame": 0,
                "start_time": event_time, "peak_time": event_time, "end_time": event_time,
            }
        item = dict(closest)
        original_peak_time = float(item.get("peak_time", event_time))
        time_shift = corrected_time - original_peak_time
        item["original_prediction"] = annotation["predicted"]
        item.update(annotation["corrected"])
        item["peak_time"] = corrected_time
        item["start_time"] = max(0.0, float(item.get("start_time", original_peak_time)) + time_shift)
        item["end_time"] = max(corrected_time, float(item.get("end_time", original_peak_time)) + time_shift)
        item["round_number"] = _round_number_at(report, corrected_time) or item.get("round_number")
        item["human_verified"] = True
        item["evidence_source"] = "human_ground_truth"
        item["is_corrected"] = annotation["predicted"] != annotation["corrected"]
        item["confidence"] = 1.0
        item["contact_confidence"] = 1.0
        if item.get("technique") == "none":
            displayed.pop(key, None)
        else:
            displayed.pop(key, None)
            displayed[corrected_key] = item

    legal_moments: list[dict] = []
    illegal_moments: list[dict] = []
    ruleset = report.get("setup", {}).get("ruleset", "K1")
    for item in displayed.values():
        legal, reason = event_legality(_strike_from_dict(item), ruleset)
        if legal:
            item.pop("legality_reason", None)
            legal_moments.append(item)
        else:
            item["legality_reason"] = reason
            illegal_moments.append(item)
    report["key_moments"] = sorted(legal_moments, key=lambda item: float(item.get("peak_time", 0)))
    report["illegal_moves"] = sorted(illegal_moments, key=lambda item: float(item.get("peak_time", 0)))
    integrity["human_confirmed_events"] = sum(item.get("human_verified", False) for item in displayed.values())

    if automated_trusted:
        integrity["action_metrics_trusted"] = True
        return

    reason = trust["action_evidence_reason"]
    if trust["automated_evidence_trusted"]:
        reason = "Some action candidates lacked an accepted model decision; action facts were withheld."
    integrity["action_metrics_trusted"] = False
    _withhold_unverified_action_report(report, reason)
    feed = report.get("event_feed") or []
    previous_stats = report.get("statistics") or {}
    if feed or previous_stats:
        if previous_stats.get("action_labels_available") or any(
            item.get("verification") != "observed" for item in feed
        ):
            statistics = summarize_fight_events(feed, None, 0, False)
            for fighter in ("A", "B"):
                previous = (previous_stats.get("fighters") or {}).get(fighter) or {}
                statistics["fighters"][fighter]["observation_coverage"] = previous.get("observation_coverage", 0.0)
            report["statistics"] = _keep_plausibility_verdict(statistics, previous_stats)
        for item in feed:
            item.update({"verification": "observed", "technique": None, "limb": None,
                         "target": None, "outcome": "unclassified"})
    confirmed_events = [_strike_from_dict(item) for item in displayed.values() if item.get("human_verified")]
    if scorecard_review_complete:
        _apply_human_scorecard(report, confirmed_events)
    if not full_review_complete:
        return

    confirmed_feed = [{
        "fighter": event.fighter, "family": event.family, "limb": event.limb,
        "technique": event.technique, "target": event.target,
        "outcome": normalize_outcome(event.outcome), "round_number": event.round_number,
        "time_seconds": event.peak_time, "confidence": 1.0, "verification": "verified",
    } for event in confirmed_events]
    report["event_feed"] = confirmed_feed
    previous_stats = report.get("statistics") or {}
    statistics = summarize_fight_events(confirmed_feed, None, 0, True,
                                        ruleset=(report.get("scorecard") or {}).get("ruleset"))
    for fighter in ("A", "B"):
        previous = (previous_stats.get("fighters") or {}).get(fighter) or {}
        statistics["fighters"][fighter]["observation_coverage"] = previous.get("observation_coverage", 0.0)
    report["statistics"] = _keep_plausibility_verdict(statistics, previous_stats)

    report["metrics"] = _confirmed_metrics(report, confirmed_events)
    report["coaching"] = {
        fighter: build_coaching(fighter, report["metrics"], confirmed_events)
        for fighter in ("A", "B")
    }
    report["training_plan"] = {
        fighter: build_training_plan(report["coaching"][fighter], fighter, report["metrics"][fighter])
        for fighter in ("A", "B")
    }
    integrity["action_metrics_trusted"] = True
    _apply_human_scorecard(report, confirmed_events)


def _save_fighter_portrait(job_id: str, fighter: str, box: list[float]) -> None:
    """Save the exact A/B selection as a small identity-reference portrait."""
    selection = cv2.imread(str(OUTPUTS / job_id / "selection.jpg"))
    if selection is None:
        return
    h, w = selection.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, x2 = max(0, min(w - 1, x1)), max(1, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(1, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return
    crop = selection[y1:y2, x1:x2]
    if crop.size:
        cv2.imwrite(str(OUTPUTS / job_id / f"fighter_{fighter.upper()}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])


def _parse_rounds(text: str, count: int) -> list[int] | None:
    text = (text or "").strip()
    if not text or text.upper() == "ALL":
        return None
    values = []
    for part in text.split(","):
        try:
            number = int(part.strip())
        except ValueError:
            continue
        if 1 <= number <= count:
            values.append(number)
    return sorted(set(values)) or None


def _analysis_request(job_id: str, job: dict, fighter_a_box: list[float], fighter_b_box: list[float], focus_fighter: str) -> AnalysisRequest:
    return AnalysisRequest(
        video_path=job["video_path"],
        fighter_a_box=fighter_a_box,
        fighter_b_box=list(fighter_b_box or []),
        original_name=job.get("original_name"),
        analysis_target="A" if job.get("solo") else "BOTH",
        solo=bool(job.get("solo")),
        focus_fighter=focus_fighter,
        fight_type=job["fight_type"],
        ruleset=job["ruleset"],
        # The whole video unless a start was explicitly requested; the boxes
        # belong to the selection frame. A job stored before the two were
        # separated has only start_seconds, which was the selection frame.
        start_seconds=float(job.get("requested_start_seconds", 0.0) or 0.0),
        selection_seconds=float(job.get("selection_seconds", job.get("start_seconds", 0.0)) or 0.0),
        round_count=job["round_count"],
        round_duration_seconds=job["round_duration_seconds"],
        break_duration_seconds=job["break_duration_seconds"],
        selected_rounds=job.get("selected_rounds"),
        end_seconds=job.get("end_seconds"),
        job_id=job_id,
        profile_id=job.get("profile_id", 1),
        persist_result=bool(job.get("persist_result", False)),
        openai_identity_recovery=bool(job.get("openai_identity_recovery") and job.get("external_ai_opted_in")),
        fighter_id=job.get("fighter_id"),
        rotate_clockwise=quarter_turn(job.get("rotate_clockwise")),
        sideways=_job_still_sideways(job),
        identity_anchors=list(job.get("identity_anchors") or []) or None,
    )


def _attach_orientation(report: dict, job: dict | None) -> dict:
    """A report saved before it recorded its orientation takes the job's.

    QA, 2026-10-07 (/result/f5f685f3b5cc): "filmed sideways, could not turn
    it" at upload, then guard 39% on the report. The job still holds what the
    upload found, so that report is corrected without being re-run.
    """
    video = report.setdefault("video", {})
    if not isinstance(video.get("orientation"), dict) and job:
        video["orientation"] = {"rotated_clockwise": quarter_turn(job.get("rotate_clockwise")),
                                "sideways": _job_still_sideways(job)}
    return report


def _job_still_sideways(job: dict) -> bool:
    """Whether this upload's frames still look sideways after every turn.

    Set by the upload (core/orientation.py) and re-checked whenever the person
    turns the video on the selection page. A job stored before the check
    recorded it has only the upload's warning, which meant exactly this.
    """
    orientation = (job or {}).get("orientation") or {}
    if "sideways" in orientation:
        return bool(orientation["sideways"])
    return bool(orientation.get("warning")) and not quarter_turn(job.get("rotate_clockwise"))


def _run_job(job_id: str, req: AnalysisRequest, analysis_run_id: str):
    worker_id = f"inprocess-{os.getpid()}-{analysis_run_id[:8]}"
    try:
        def cb(patch: dict):
            if not update_job_for_worker(job_id, worker_id, analysis_run_id, patch):
                raise AnalysisRunLost(f"Analysis run {analysis_run_id} no longer owns {job_id}")

        if not start_job_run(job_id, worker_id, analysis_run_id):
            LOGGER.warning("analysis_run_not_started job_id=%s run_id=%s", job_id, analysis_run_id)
            return
        output_dir = analysis_run_directory(job_id, analysis_run_id)
        report = _analyze(replace(req, output_dir=str(output_dir), persist_result=False), cb)
        artifacts = {name: output_dir / name for name in ("tracking.jsonl", "events.json", "report.html") if (output_dir / name).is_file()}
        if not finalize_job_from_worker(job_id, worker_id, analysis_run_id, report, artifacts):
            LOGGER.warning("analysis_completion_discarded job_id=%s run_id=%s", job_id, analysis_run_id)
            return
        _save_remote_fight(job_id, get_job(job_id), report)
    except AnalysisRunLost:
        # A newer run or recovery now owns this job. Never overwrite its state
        # or refund its already-reserved account allowance.
        LOGGER.warning("analysis_run_ownership_lost job_id=%s run_id=%s", job_id, analysis_run_id)
    except Exception as exc:
        job = get_job(job_id)
        still_owns_run = bool(job and job.get("analysis_run_id") == analysis_run_id)
        if still_owns_run and job.get("usage_reserved") and job.get("account_id"):
            release_analysis(int(job["account_id"]), job_id)
            update_job(job_id, {"usage_reserved": False})
        LOGGER.exception("Analysis job %s failed", job_id, exc_info=exc)
        if still_owns_run:
            _journey_failed(job, type(exc).__name__, job_id)
            update_job(job_id, {
                "status": "error", "message": _public_analysis_error(exc),
                "worker_lease_expires_epoch": None,
            })


def _wake_expectation() -> str:
    """How long this fight will actually wait, from what the machine has done before.

    The analysis GPU sleeps between fights. A magic packet may or may not cross
    the visitor's router, so the honest promise is the scheduled drain - the one
    mechanism that cannot fail - narrowed to the real median once the machine
    has answered enough wakes to have a track record.
    """
    observed = wake_status()
    seconds = observed["median_seconds"] if observed["observations"] >= 3 else None
    if seconds is None:
        seconds = SETTINGS.wake_drain_interval_seconds
        basis = "at the latest"
    else:
        basis = "usually"
    if seconds < 90:
        window = f"{max(10, int(round(seconds / 10) * 10))} seconds"
    else:
        window = f"{max(1, int(round(seconds / 60)))} minutes"
    return f"starts {basis} within {window}"


def _analysis_pause_notice() -> str | None:
    from app import analysis_pause

    try:
        return analysis_pause.notice(analysis_pause.get(OUTPUTS), bool(worker_status().get("available")))
    except Exception:                                               # noqa: BLE001
        LOGGER.exception("analysis_pause_notice_failed")
        return None


def _deferred_analysis_message() -> str:
    # Said instead of "being woken now" when the owner has paused analysis:
    # the PC is off on purpose and will not wake (owner, 2026-12-11).
    paused = _analysis_pause_notice()
    if paused:
        return paused
    # The email is real since 2026-11-22 (_email_analysis_outcome), so the
    # page can say so: the wait has once run to 46 hours.
    return (
        "The analysis machine is asleep and is being woken now. Your fight is "
        f"saved and {_wake_expectation()}. You can close this page: we email you "
        "when your report is ready."
    )


def _analysis_queue_decision() -> dict:
    """Decide whether a fight can be queued now, later, or not at all.

    A detached worker keeps queued work on disk, so a fight can wait for the
    analysis machine to reconnect instead of being refused. A server that is
    misconfigured or missing the vision stack would never process the fight,
    so those cases must still be refused rather than queued forever.
    """
    status = worker_status()
    if status.get("available"):
        return {"accepted": True, "deferred": False}
    deferrable = (
        SETTINGS.accept_deferred_analysis
        and SETTINGS.analysis_worker_mode in {"external", "remote"}
        and status.get("reason") == "worker_heartbeat_missing"
    )
    return {"accepted": deferrable, "deferred": deferrable}


def _require_analysis_capacity() -> dict:
    decision = _analysis_queue_decision()
    if not decision["accepted"]:
        raise HTTPException(
            503,
            "The fight-analysis worker is temporarily unavailable. Your video and fighter selection are preserved.",
        )
    return decision


def _wake_analysis_worker(job_id: str) -> None:
    """Rouse the analysis machine in the background, never blocking the upload.

    Two mechanisms, either or both: a webhook that starts a scale-to-zero GPU,
    and a Wake-on-LAN packet for a machine that sleeps between fights. Both are
    accelerators only -- the fight is queued durably either way.
    """
    if not SETTINGS.worker_wake_url and not (SETTINGS.wol_mac and SETTINGS.wol_host):
        return

    update_job(job_id, {"wake_requested_at_epoch": time.time()})

    def run() -> None:
        from core.worker_client import send_magic_packet, wake_remote_worker

        if SETTINGS.wol_mac and SETTINGS.wol_host:
            # Sent twice: a card waking from a cold sleep routinely misses the
            # first packet, and a duplicate costs 102 bytes.
            sent = any(
                send_magic_packet(SETTINGS.wol_mac, SETTINGS.wol_host, SETTINGS.wol_port)
                for _ in range(2)
            )
            LOGGER.info("analysis_worker_wol job_id=%s sent=%s", job_id, sent)
        if SETTINGS.worker_wake_url:
            woken = wake_remote_worker(SETTINGS.worker_wake_url, SETTINGS.worker_token, job_id)
            LOGGER.info("analysis_worker_wake job_id=%s delivered=%s", job_id, woken)

    threading.Thread(target=run, name=f"wiq-wake-{job_id}", daemon=True).start()


def _looks_alike_message(similarity: float, kit: dict | None = None) -> str:
    """The selection-page warning, naming the actual cause.

    It used to say "look N% alike, where a bout we can read is usually nearer
    60%" for every cause - a number from a histogram that could not tell black
    from white - and on black-and-white footage that is simply what the film
    is, not something a better frame changes.
    """
    reason = kit_alike_reason(kit)
    if reason == "black_and_white":
        return ("This footage has no colour, so WarriorIQ cannot use kit to tell these two apart. "
                "It will still analyse the fight and follow each fighter by position and movement; "
                "the report will say if it ever could not tell them apart.")
    if reason == "small":
        return ("The fighters are small in this picture, so their kit is only a few pixels and "
                "cannot be compared. WarriorIQ will follow them by position and movement; filming "
                "closer gives it more to work with.")
    return (f"Their kit matches closely ({similarity:.0%} alike, comparing head, top and shorts). "
            "WarriorIQ will still analyse the fight and follow each fighter by position and movement, "
            "and the report will say if it ever could not tell them apart. If their kit differs "
            "anywhere - headgear, gloves, shorts - pick a frame where that difference is visible.")


def _analysis_started_response(request: Request, job_id: str, deferred: bool = False,
                              looks_alike: float | None = None,
                              on_official: dict | None = None,
                              kit: dict | None = None) -> JSONResponse:
    response = JSONResponse({
        "ok": True,
        "progress_url": f"/progress/{job_id}",
        "deferred": deferred,
        **({"notice": _deferred_analysis_message()} if deferred else {}),
        **({"fighters_look_alike": {
            "similarity": round(float(looks_alike), 3),
            "message": _looks_alike_message(float(looks_alike), kit),
        }} if looks_alike is not None else {}),
        **({"seed_looks_like_official": on_official} if on_official else {}),
    })
    response.set_cookie(
        ACTIVE_ANALYSIS_COOKIE, job_id, max_age=60 * 60 * 24 * 30,
        httponly=True, samesite="lax", secure=_request_is_secure(request),
    )
    return response


def _auth_page(request: Request, mode: str, error: str = "", next_path: str = "/camp", email: str = "",
               notice: str = "", account_exists: bool = False, field_errors: dict | None = None,
               under_age_open: bool = False):
    # email refills the form after a refusal, so a typo is fixed, not retyped.
    # field_errors puts each reason under its own field (walkthrough, 2026-11-16).
    return templates.TemplateResponse(
        request=request,
        name="auth.html",
        context={"request": request, "mode": mode, "error": error, "next_path": _safe_next(next_path),
                 "email": email.strip()[:254], "notice": notice, "account_exists": account_exists,
                 "field_errors": field_errors or {},
                 # Reopens "Under 18?" when the guardian route needs fixing.
                 "under_age_open": under_age_open,
                 # The same lists the server refuses, for the live hint.
                 "password_rules": common_passwords.page_rules() if mode == "signup" else None,
                 # The same list the server refuses, for the live "Did you mean" hint.
                 "email_typos": TYPO_DOMAINS if mode == "signup" else None},
        status_code=400 if error or account_exists else 200,
    )


def _oauth_redirect_uri(request: Request, provider: str) -> str:
    base = _public_base(request)
    return f"{base}/auth/{provider}/callback"


async def _oauth_callback_state(request: Request) -> str:
    if request.method == "GET":
        return str(request.query_params.get("state") or "")
    form = await request.form()
    return str(form.get("state") or "")


def _social_auth_error(request: Request, intent: dict | None, message: str):
    intent = intent or {}
    return _auth_page(
        request,
        str(intent.get("mode") or "login"),
        message,
        str(intent.get("next_path") or "/camp"),
    )


@app.post("/auth/{provider}/start", dependencies=[Depends(require_csrf)])
async def social_auth_start(
    request: Request,
    provider: str,
    mode: str = Form("login"),
    next_path: str = Form("/camp"),
    accept_terms: bool = Form(False),
    age_confirmed: bool = Form(False),
    accept_policies: bool = Form(False),
    marketing_consent: bool = Form(False),
    age_group: str = Form(""),
):
    _enforce_rate_limit(request, "social-auth-start", 30, 300)
    group = age_group.strip().lower() or ("adult" if age_confirmed else "")
    if mode == "signup" and group == "minor":
        # The guardian's details are asked on the email form, so that is the
        # way in for someone under the minimum age.
        return _auth_page(
            request, "signup",
            f"Under {SETTINGS.minimum_account_age}? Create your account with your email below, so WarriorIQ can "
            "ask your parent or guardian to approve it.",
            next_path,
        )
    age_confirmed = group == "adult"
    if _account(request):
        return RedirectResponse(_safe_next(next_path), status_code=303)
    if mode not in {"signup", "login"}:
        raise HTTPException(400, "Choose sign in or account creation.")
    client = SOCIAL_AUTH.client(provider)
    if not client:
        raise HTTPException(404, "This sign-in provider is not configured.")
    # No checkbox gate before the provider (owner, 2026-11-23): the notice under
    # the button says continuing confirms the age and accepts the Terms, and an
    # account created this way records that acceptance (social_auth_callback).
    # Signing in is not the moment to collect consent: see login(). An account
    # whose accepted version is behind is asked once, after it is known.
    authorize_options = {"response_mode": "form_post"} if provider == "apple" else {}
    try:
        response = await client.authorize_redirect(
            request, _oauth_redirect_uri(request, provider), **authorize_options,
        )
    except Exception as exc:                            # noqa: BLE001
        # Starting an OIDC sign-in makes this server fetch the provider's
        # discovery document first. When that call cannot complete - a shared
        # host with outbound HTTPS blocked, a provider having a bad day - the
        # button used to spin for ever because nothing ever answered the POST.
        # Say so instead. The client timeout keeps this to a few seconds.
        LOGGER.error(
            "social_auth_start_failed provider=%s error=%s", provider, type(exc).__name__,
        )
        return _auth_page(
            request, mode,
            f"WarriorIQ could not reach {provider.title()} to start sign-in. "
            "Please try again, or use your email and password.",
            next_path,
        )
    state = str((parse_qs(urlsplit(response.headers.get("location", "")).query).get("state") or [""])[0])
    if not state:
        LOGGER.error("social_auth_state_missing provider=%s", provider)
        return _auth_page(request, mode, "Secure sign-in could not start. Please try again.", next_path)
    request.session[f"wiq_social_intent:{state}"] = {
        "provider": provider,
        "mode": mode,
        "next_path": _safe_next(next_path),
        "marketing_consent": bool(marketing_consent),
        "created_at_epoch": time.time(),
    }
    return response


def _link_verified_identity(identity) -> dict | None:
    """Let an existing account sign in with a provider for the first time.

    Someone who signed up with a password and later presses Continue with
    Google has no linked identity, so the callback refused them and pointed at
    Create account - which then refused too, because the email is already
    taken. Settings has no connect button either, so there was no way through
    at all: the advice to "sign in with its password first" led nowhere.

    Linking is allowed only on an address the provider has verified. Without
    that check, registering a victim's address at any provider would be enough
    to walk into their account, so an unverified email is treated as no email.
    """
    email = (identity.email or "").strip().lower()
    if not identity.email_verified or not email or not valid_email(email):
        return None
    account = get_account_by_email(email)
    if not account or account.get("account_status") != "active":
        return None
    link_oauth_identity(identity.provider, identity.subject, int(account["id"]), email)
    record_security_event(
        "oauth_identity_linked", account_id=int(account["id"]),
        metadata={"provider": identity.provider},
    )
    return get_account_for_oauth_identity(identity.provider, identity.subject)


@app.api_route("/auth/{provider}/callback", methods=["GET", "POST"])
async def social_auth_callback(request: Request, provider: str):
    _enforce_rate_limit(request, "social-auth-callback", 40, 300)
    state = await _oauth_callback_state(request)
    intent = request.session.pop(f"wiq_social_intent:{state}", None) if state else None
    if (
        not isinstance(intent, dict)
        or intent.get("provider") != provider
        or time.time() - float(intent.get("created_at_epoch", 0.0) or 0.0) > 600
    ):
        return _social_auth_error(
            request, intent, "This secure sign-in attempt expired or was already used. Please start again."
        )
    client = SOCIAL_AUTH.client(provider)
    if not client:
        return _social_auth_error(request, intent, "This sign-in provider is not available.")
    try:
        token = await client.authorize_access_token(request)
        identity = await SOCIAL_AUTH.identity_from_token(provider, client, token)
    except (OAuthError, ValueError) as exc:
        # "OAuthError" alone cannot be acted on: a wrong client secret, a reused
        # code and a mismatched redirect URI are one class and three different
        # fixes. authlib carries the provider's own error code and description,
        # neither of which contains a token or a secret, so both are recorded.
        LOGGER.warning(
            "social_auth_rejected provider=%s error=%s code=%s detail=%s",
            provider, type(exc).__name__,
            getattr(exc, "error", "") or "unknown",
            (getattr(exc, "description", "") or str(exc))[:200],
        )
        return _social_auth_error(request, intent, "The identity provider could not verify this sign-in.")
    except Exception as exc:
        LOGGER.warning("social_auth_unavailable provider=%s error=%s", provider, type(exc).__name__)
        return _social_auth_error(request, intent, "Secure sign-in is temporarily unavailable. Please try again.")

    account = get_account_for_oauth_identity(identity.provider, identity.subject)
    created = False
    if not account:
        account = _link_verified_identity(identity)
    if not account:
        # Someone new is signed up, from either page (owner, 2026-11-23: "Choose
        # Create account first" was one more wall). Both pages say under the
        # button that continuing confirms the minimum age and accepts the Terms
        # and Privacy Policy, and that is recorded below like a sign-up form.
        if not identity.email or not valid_email(identity.email):
            return _social_auth_error(
                request, intent,
                "The identity provider did not share a usable email address. Allow email access or use email signup.",
            )
        try:
            account = create_oauth_account(
                identity.provider,
                identity.subject,
                identity.email,
                hash_password(session_token() + session_token()),
                identity.display_name,
            )
        except ValueError as exc:
            return _social_auth_error(request, intent, str(exc))
        created = True
        record_account_signup_acceptance(
            int(account["id"]),
            terms_version=SETTINGS.policy_version,
            privacy_version=SETTINGS.policy_version,
            marketing_consent=bool(intent.get("marketing_consent")),
        )
        for kind, status in (
            ("terms_acceptance", "accepted"),
            ("privacy_acknowledgement", "accepted"),
            ("age_18_plus_confirmation", "accepted"),
            ("marketing_consent", "accepted" if intent.get("marketing_consent") else "declined"),
        ):
            record_legal_acceptance(
                kind,
                SETTINGS.policy_version,
                profile_id=int(account["profile_id"]),
                metadata={
                    "source": "social_signup",
                    "consent": "continue_button_notice",
                    "provider": identity.provider,
                    "enabled": bool(intent.get("marketing_consent")) if kind == "marketing_consent" else True,
                },
                current_status=status,
            )
        record_security_event(
            "account_created",
            account_id=int(account["id"]),
            metadata={"policy_version": SETTINGS.policy_version, "provider": identity.provider},
        )
        _attach_referral(request, account)
    elif not policies_outdated(account):
        # Recorded only when this account has accepted the current version.
        # It used to be written on every social sign-in, so an account behind
        # on its policies carried a record of accepting a version it was never
        # shown - and was never sent to /policies, as an email sign-in is.
        record_legal_acceptance(
            "account_signin_policies",
            SETTINGS.policy_version,
            profile_id=int(account["profile_id"]),
            metadata={"source": "social_login", "provider": identity.provider},
        )
    if identity.email_verified and not account.get("email_verified_at"):
        mark_email_verified(int(account["id"]))
        account = get_account(int(account["id"])) or account
    if SETTINGS.require_email_verification and not account.get("email_verified_at"):
        # Sent, but no longer a wall (owner, 2026-11-22): the person signs in
        # and can upload; a banner asks them to confirm (base.html).
        delivered = _send_verification_email(request, account)
        record_security_event(
            "email_verification_requested", account_id=int(account["id"]),
            metadata={"email_delivery": "sent" if delivered else "unavailable", "provider": identity.provider},
        )
    record_security_event(
        "social_login_succeeded",
        account_id=int(account["id"]),
        metadata={"provider": identity.provider, "created": created},
    )
    destination = _safe_next(str(intent.get("next_path")))
    # As after an email sign-in: an account behind on its policies is asked
    # once, on /policies, before it carries on (2026-11-24).
    if not created and policies_outdated(account):
        destination = f"/policies?next={quote(destination, safe='')}"
    response = RedirectResponse(destination, status_code=303)
    response.set_cookie(
        SESSION_COOKIE,
        issue_session(int(account["id"]), device_label=_device_label(request)),
        max_age=60 * 60 * 24 * 30,
        httponly=True,
        samesite="lax",
        secure=_request_is_secure(request),
    )
    return response


def _send_verification_email(request: Request, account: dict) -> bool:
    return _send_verification_link(_public_base(request), account)


def _send_verification_link(base: str, account: dict, *, reminder: bool = False,
                            no_fight_yet: bool = False) -> bool:
    """A fresh 24-hour confirmation code and link; ``reminder`` for the next-day nudge.

    Owner, 2026-11-29: people did not know an email was coming or what to do
    with it. A 6-digit code, typed on the page that is already open, is what
    most apps ask for; it is in the subject line, so the phone's notification
    shows it. The link stays, for the email opened on another device.
    """
    token = session_token()
    code = f"{secrets.randbelow(10 ** 6):06d}"
    expires = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()
    save_email_verification_token(int(account["id"]), token_digest(token), expires,
                                  code_hash=_verification_code_hash(int(account["id"]), code))
    verify_url = f"{base.rstrip('/')}/verify-email/{token}"
    if reminder:
        subject = f"{code} is your WarriorIQ code - one step left"
        body = ("Your WarriorIQ account is not confirmed yet. Until it is, WarriorIQ cannot email you when "
                f"your fight report is ready.\n\nYour code: {code}\n\nEnter it on WarriorIQ, or open this "
                f"link:\n\n{verify_url}\n\nBoth work for 24 hours.")
        if no_fight_yet:
            # The one email an unconfirmed account gets, so it also asks for
            # the first fight (owner's funnel, 2026-12-05: of six people who
            # opened the upload page and never chose a video, four had not
            # confirmed, and the first-video emails go to confirmed addresses only).
            body += ("\n\nYou have not analysed a fight yet. Any sparring round filmed on a phone works: both "
                     "fighters in view from head to feet, from one steady angle. Upload it and you get a report "
                     f"on how both of you moved, and the first thing to fix.\nAnalyse your first fight: {base.rstrip('/')}/analyze")
        body += "\n\nIf you did not create this account, ignore this message."
    else:
        subject = f"{code} is your WarriorIQ code"
        body = (f"Your WarriorIQ code: {code}\n\nType it on the WarriorIQ page that is open on your screen. "
                f"On another device? Open this link instead:\n\n{verify_url}\n\n"
                "Both work for 24 hours. If you did not create this account, ignore this message.")
    try:
        return send_transactional_email(account["email"], subject, body)
    except Exception:
        return False


# --- Invite a training partner (core/referrals.py, 2026-12-01) ----------------

def _invite_link(account: dict) -> str:
    base = (SETTINGS.public_base_url or "https://warrioriq.eu").rstrip("/")
    return f"{base}/invite/{referrals.make_code(int(account['id']), _session_secret())}"


def _invite_info(account: dict | None) -> dict | None:
    """The invite card's link and counts, for a signed-in account."""
    if not account:
        return None
    invited = referred_accounts(int(account["id"]))
    link = _invite_link(account)
    return {"link": link, "share_text": referrals.share_text(link), "points": referrals.INVITE_POINTS,
            "joined": len(invited), "analysed": sum(1 for row in invited if row["has_fight"])}


def _attach_referral(request: Request, account: dict) -> None:
    """At sign-up: remember who invited this new account, from the invite cookie."""
    inviter_id = referrals.read_code(request.cookies.get(referrals.COOKIE, ""), _session_secret())
    if inviter_id is None or not set_referred_by(int(account["id"]), inviter_id):
        return
    record_security_event(referrals.JOINED_EVENT, account_id=int(account["id"]), resource_type="account",
                          resource_id=str(inviter_id))


def _reward_referrals(now: datetime) -> int:
    """Points to inviters whose partner has a confirmed email and a saved fight."""
    since = (now - timedelta(days=30)).isoformat()
    given = 0
    for inviter_id in referral_inviter_ids():
        inviter = get_account(inviter_id) or {}
        profile_id = int(inviter.get("profile_id") or 0)
        if not profile_id or inviter.get("account_status", "active") != "active":
            continue
        for row in referred_accounts(inviter_id):
            if not row["has_fight"] or row.get("account_status", "active") != "active":
                continue
            if SETTINGS.require_email_verification and not row.get("email_verified_at"):
                continue
            if points_since(profile_id, referrals.REWARD_REASON, since) >= referrals.MAX_REWARDS_PER_30_DAYS:
                break
            if award_points(profile_id, referrals.INVITE_POINTS, referrals.REWARD_REASON, str(row["id"])):
                record_security_event(referrals.REWARDED_EVENT, account_id=inviter_id, resource_type="account",
                                      resource_id=str(row["id"]))
                given += 1
    return given


@app.get("/invite/{code}", response_class=HTMLResponse)
def invite_page(request: Request, code: str):
    """Where an invite link lands: who invited you, and the way in."""
    inviter_id = referrals.read_code(code, _session_secret())
    inviter = get_account(inviter_id) if inviter_id is not None else None
    if not inviter or inviter.get("account_status", "active") != "active":
        # Say so rather than drop the person on the home page with no word
        # (QA, 2026-12-12). No cookie: there is nobody to credit.
        if _account(request):
            return RedirectResponse("/camp", status_code=303)
        return templates.TemplateResponse(request=request, name="invite.html", status_code=404, context={
            "request": request, "inviter_name": None, "signed_in": False, "invalid": True})
    if _account(request):
        # Already has an account: an invite is for someone new.
        return RedirectResponse("/camp", status_code=303)
    name = " ".join(str((get_profile(int(inviter.get("profile_id") or 0)) or {}).get("display_name") or "").split())
    if name == SETTINGS.default_profile_name:
        name = ""   # the placeholder every profile starts with is not a name
    response = templates.TemplateResponse(request=request, name="invite.html", context={
        "request": request, "inviter_name": name[:40] or None, "signed_in": False})
    response.set_cookie(referrals.COOKIE, code[:40], max_age=60 * 60 * 24 * referrals.COOKIE_DAYS,
                        httponly=True, samesite="lax", secure=_request_is_secure(request))
    return response


def _verification_code_hash(account_id: int, code: str) -> str:
    """Keyed, per account: six digits alone are too few to store as a plain hash."""
    return hmac.new(_session_secret().encode("utf-8"), f"verify:{int(account_id)}:{code}".encode("utf-8"),
                    "sha256").hexdigest()


VERIFY_REMINDER_EVENT = "email_verification_reminder_sent"


def _send_verification_reminders(now: datetime) -> int:
    """One reminder, a day to three after sign-up, to accounts that never confirmed their email.

    Owner's funnel, 2026-11-29: unconfirmed accounts get none of WarriorIQ's
    emails (report ready, weekly, tips), because those only go to a confirmed
    address. An account email about the account itself, so it needs no
    marketing consent; once per account.
    """
    if not SETTINGS.require_email_verification:
        return 0
    base = SETTINGS.public_base_url or "https://warrioriq.eu"
    since, until = (now - timedelta(days=3)).isoformat(), (now - timedelta(hours=20)).isoformat()
    sent = 0
    for account_id in unverified_account_ids_between(since, until):
        if has_security_event_for(VERIFY_REMINDER_EVENT, str(account_id)):
            continue
        account = get_account(account_id) or {}
        if not account.get("email") or account.get("email_verified_at") or _undeliverable(account):
            continue
        delivered = _send_verification_link(base, account, reminder=True,
                                            no_fight_yet=not list_fights(int(account.get("profile_id") or 0)))
        record_security_event(VERIFY_REMINDER_EVENT, account_id=account_id, resource_type="account",
                              resource_id=str(account_id),
                              metadata={"email_delivery": "sent" if delivered else "unavailable"})
        sent += int(bool(delivered))
    return sent


# Accounts for people under the minimum age (SETTINGS.minimum_account_age).
#
# Sign-up used to be adults only. A fighter under 18 can now have an account,
# with a parent or guardian's approval: sign-up asks for their name and email,
# WarriorIQ emails them a link, and until they approve the account can look
# around but not upload a fight - footage is the personal data that matters
# here. The approval is a signed link (no new table): it names the account and
# the guardian address it was sent to, and expires.
GUARDIAN_PENDING = "pending_guardian"
GUARDIAN_APPROVED = "guardian_approved"
GUARDIAN_DECLINED = "guardian_declined"
GUARDIAN_LINK_DAYS = 14


def _guardian_signer():
    from itsdangerous import URLSafeTimedSerializer

    return URLSafeTimedSerializer(_session_secret(), salt="warrioriq-guardian-approval")


def _guardian_hold(account: dict | None) -> str | None:
    """Why this account may not upload yet, or None."""
    status = str((account or {}).get("guardian_approval_status") or "not_applicable")
    if status == GUARDIAN_PENDING:
        return ("Your parent or guardian has not approved your account yet. Fight videos can be uploaded "
                "once they open the link WarriorIQ emailed them. You can send it again from /guardian.")
    if status == GUARDIAN_DECLINED:
        return "Your parent or guardian did not approve this account, so it cannot upload fight videos."
    return None


def _guardian_request(account: dict) -> dict | None:
    """The guardian named at sign-up, from the consent record."""
    for record in list_legal_acceptances(profile_id=int(account["profile_id"])):
        if record.get("kind") == "guardian_consent" and record["metadata"].get("guardian_email"):
            return record["metadata"]
    return None


def _send_guardian_email(request: Request, account: dict, guardian_name: str, guardian_email: str) -> bool:
    token = _guardian_signer().dumps({"a": int(account["id"]), "g": token_digest(guardian_email.lower())})
    approve_url = f"{_public_base(request)}/guardian/approve/{token}"
    body = (
        f"Hello {guardian_name},\n\n"
        f"Someone signing up to WarriorIQ as {account['email']} said they are under "
        f"{SETTINGS.minimum_account_age} and named you as their parent or guardian.\n\n"
        "WarriorIQ analyses fight videos for combat-sports training. Until you approve, the account cannot "
        "upload any video. To read what it does with footage and approve or decline, open this link within "
        f"{GUARDIAN_LINK_DAYS} days:\n\n{approve_url}\n\n"
        "If you do not know this person, ignore this message and nothing will be uploaded."
    )
    try:
        return send_transactional_email(guardian_email, "Approve a WarriorIQ account", body)
    except Exception:                                                   # noqa: BLE001
        return False


@app.get("/signup", response_class=HTMLResponse)
def signup_page(request: Request, next: str = "/camp"):
    if _account(request):
        return RedirectResponse(_safe_next(next), status_code=303)
    return _auth_page(request, "signup", next_path=next)


@app.post("/signup", dependencies=[Depends(require_csrf)])
def signup(
    request: Request,
    email: str = Form(""),
    password: str = Form(""),
    next_path: str = Form("/camp"),
    accept_terms: bool = Form(False),
    age_confirmed: bool = Form(False),
    marketing_consent: bool = Form(False),
    # "adult" or "minor". age_confirmed=true (the old checkbox) still means adult.
    age_group: str = Form(""),
    guardian_name: str = Form(""),
    guardian_email: str = Form(""),
):
    _enforce_rate_limit(request, "signup", 20, 300)
    # One box confirms the minimum age and the policies (owner, 2026-11-23). The
    # guardian route is "Under 18?" on the form; filled-in guardian details mean
    # it too, so it works without JavaScript.
    group = age_group.strip().lower()
    if group not in {"adult", "minor"}:
        group = "adult" if (age_confirmed or accept_terms) else ""
    if guardian_name.strip() or guardian_email.strip():
        group = "minor"
    # Every missing answer at once, each beside its field: an empty form used
    # to jump to the top with nothing said (walkthrough, 2026-11-16).
    field_errors = {}
    if not valid_email(email):
        field_errors["email"] = "Enter your email address, like name@example.com."
    elif email_typo_suggestion(email):
        # A provider misspelling no mail can reach (core/email_typos.py).
        field_errors["email"] = (f"Did you mean {email_typo_suggestion(email)}? Check the address: your "
                                 "confirmation link and reports are sent to it.")
    password_problem = new_password_problem(password)
    if password_problem:
        field_errors["password"] = password_problem
    if not accept_terms:
        field_errors["accept_terms"] = "Accept the Terms of Service and Privacy Policy to create an account."
    if field_errors:
        return _auth_page(
            request, "signup",
            "Fix the highlighted fields to create your account." if len(field_errors) > 1 else
            next(iter(field_errors.values())),
            next_path, email=email, field_errors=field_errors, under_age_open=group == "minor",
        )
    minor = group == "minor"
    guardian_name = " ".join(guardian_name.split())[:80]
    guardian_email = guardian_email.strip()
    if minor and (not guardian_name or not valid_email(guardian_email)
                  or normalize_email(guardian_email) == normalize_email(email)):
        return _auth_page(
            request, "signup",
            f"Under {SETTINGS.minimum_account_age}, a parent or guardian has to approve your account. Enter their "
            "name and their own email address - not yours.",
            next_path, email=email, under_age_open=True,
        )
    try:
        account = register(email, password)
    except ValueError as exc:
        # Signing up with an address that already has an account re-showed
        # the sign-up form, cleared, with the reason below the fold on a phone
        # (2026-10-28). What that person wants is to sign in, so they are
        # shown the sign-in form with their address already in it.
        if get_account_by_email(normalize_email(email)):
            # Its own screen, not a grey line above a sign-in form (owner,
            # 2026-11-16: a friend on an iPhone could not make out what it
            # said). One button, Sign in, to the sign-in page with the address
            # filled in; Forgot password is there if they need it. The address
            # rides in a short-lived cookie, never in the web address.
            response = _auth_page(request, "signup", "", next_path, account_exists=True)
            response.set_cookie(PREFILL_COOKIE, normalize_email(email)[:254], max_age=600, httponly=True,
                                samesite="lax", secure=_request_is_secure(request))
            return response
        return _auth_page(request, "signup", str(exc), next_path, email=email)
    record_account_signup_acceptance(
        int(account["id"]), terms_version=SETTINGS.policy_version,
        privacy_version=SETTINGS.policy_version, marketing_consent=bool(marketing_consent),
        guardian_approval_status=GUARDIAN_PENDING if minor else "not_applicable",
    )
    age_record = ("age_under_minimum_declared" if minor else "age_18_plus_confirmation", "accepted")
    for kind, status in (
        ("terms_acceptance", "accepted"),
        ("privacy_acknowledgement", "accepted"),
        age_record,
        ("marketing_consent", "accepted" if marketing_consent else "declined"),
    ):
        record_legal_acceptance(
            kind, SETTINGS.policy_version, profile_id=int(account["profile_id"]),
            metadata={"source": "signup", "enabled": bool(marketing_consent) if kind == "marketing_consent" else True},
            current_status=status,
        )
    record_security_event("account_created", account_id=int(account["id"]), metadata={"policy_version": SETTINGS.policy_version})
    _attach_referral(request, account)
    if minor:
        record_legal_acceptance(
            "guardian_consent", SETTINGS.policy_version, profile_id=int(account["profile_id"]),
            metadata={"guardian_name": guardian_name, "guardian_email": guardian_email},
            current_status="requested",
        )
        delivered = _send_guardian_email(request, account, guardian_name, guardian_email)
        record_security_event(
            "guardian_approval_requested", account_id=int(account["id"]),
            metadata={"email_delivery": "sent" if delivered else "unavailable"},
        )
        next_path = "/guardian"
    if SETTINGS.require_email_verification:
        # The confirmation link is sent, and the person goes straight on,
        # signed in, to upload a fight (owner, 2026-11-22). Holding them on a
        # "check your email" page until they confirmed lost 9 of 32 new
        # accounts in two weeks, one of them to a mistyped address the link
        # could never reach. A banner asks them to confirm (base.html), and the
        # report-ready email waits for a confirmed address.
        delivered = _send_verification_email(request, account)
        record_security_event(
            "email_verification_requested", account_id=int(account["id"]),
            metadata={"email_delivery": "sent" if delivered else "unavailable"},
        )
    else:
        mark_email_verified(int(account["id"]))
    # Straight to the code page (owner, 2026-11-29), which can be skipped, so
    # nobody is held back as on 2026-11-22; with no confirmation required,
    # straight on as before.
    destination = _safe_next(next_path)
    if SETTINGS.require_email_verification:
        destination = f"/verify-email/code?next={quote(destination, safe='')}"
    response = RedirectResponse(destination, status_code=303)
    response.set_cookie(
        SESSION_COOKIE, issue_session(int(account["id"]), device_label=_device_label(request)), max_age=60 * 60 * 24 * 30,
        httponly=True, samesite="lax", secure=_request_is_secure(request),
    )
    return response


def _masked_email(address: str) -> str:
    local, _, domain = address.partition("@")
    return f"{local[:1]}{'*' * max(2, len(local) - 1)}@{domain}" if domain else address


@app.get("/guardian", response_class=HTMLResponse)
def guardian_status_page(request: Request, sent: str = ""):
    """Where an account under the minimum age waits for its guardian."""
    account = _account(request)
    if account is None:
        return RedirectResponse("/login?next=/guardian", status_code=303)
    status = str(account.get("guardian_approval_status") or "not_applicable")
    if status in {"not_applicable", GUARDIAN_APPROVED}:
        return RedirectResponse("/camp", status_code=303)
    named = _guardian_request(account) or {}
    return templates.TemplateResponse(
        request=request, name="guardian.html",
        context={"request": request, "mode": "pending", "status": status, "sent": sent == "1",
                 "guardian_email": _masked_email(str(named.get("guardian_email") or "")),
                 "minimum_age": SETTINGS.minimum_account_age},
    )


@app.post("/guardian/resend", dependencies=[Depends(require_csrf)])
def guardian_resend(request: Request):
    _enforce_rate_limit(request, "guardian-resend", 5, 3600)
    account = _account(request)
    if account is None:
        return RedirectResponse("/login?next=/guardian", status_code=303)
    named = _guardian_request(account)
    if str(account.get("guardian_approval_status")) == GUARDIAN_PENDING and named:
        delivered = _send_guardian_email(request, account, str(named.get("guardian_name") or ""),
                                         str(named["guardian_email"]))
        record_security_event("guardian_approval_requested", account_id=int(account["id"]),
                              metadata={"email_delivery": "sent" if delivered else "unavailable", "resend": True})
    return RedirectResponse("/guardian?sent=1", status_code=303)


def _guardian_link(token: str) -> tuple[dict | None, dict | None]:
    """(account, guardian request) a still-valid approval link names."""
    from itsdangerous import BadSignature

    try:
        payload = _guardian_signer().loads(token, max_age=GUARDIAN_LINK_DAYS * 86400)
        account = get_account(int(payload["a"]))
    except (BadSignature, KeyError, TypeError, ValueError):
        return None, None
    named = _guardian_request(account) if account else None
    # The link only works for the address it was sent to: a guardian named
    # later replaces the earlier one.
    if not named or token_digest(str(named["guardian_email"]).lower()) != payload.get("g"):
        return None, None
    return account, named


@app.get("/guardian/approve/{token}", response_class=HTMLResponse)
def guardian_approve_page(request: Request, token: str):
    account, named = _guardian_link(token)
    if account is None:
        raise HTTPException(404, "This approval link has expired or is not valid. Ask for a new one to be sent.")
    return templates.TemplateResponse(
        request=request, name="guardian.html",
        context={"request": request, "mode": "approve", "token": token, "child_email": account["email"],
                 "guardian_name": named.get("guardian_name") or "", "minimum_age": SETTINGS.minimum_account_age,
                 "status": str(account.get("guardian_approval_status") or ""),
                 "retention_days": SETTINGS.saved_video_retention_days},
    )


@app.post("/guardian/approve/{token}", response_class=HTMLResponse, dependencies=[Depends(require_csrf)])
def guardian_approve(request: Request, token: str, decision: str = Form(""),
                     guardian_confirmed: bool = Form(False)):
    _enforce_rate_limit(request, "guardian-approve", 20, 3600)
    account, named = _guardian_link(token)
    if account is None:
        raise HTTPException(404, "This approval link has expired or is not valid. Ask for a new one to be sent.")
    approve = decision == "approve"
    if approve and not guardian_confirmed:
        return templates.TemplateResponse(
            request=request, name="guardian.html", status_code=400,
            context={"request": request, "mode": "approve", "token": token, "child_email": account["email"],
                     "guardian_name": named.get("guardian_name") or "", "minimum_age": SETTINGS.minimum_account_age,
                     "status": str(account.get("guardian_approval_status") or ""),
                     "retention_days": SETTINGS.saved_video_retention_days,
                     "error": "Tick the box to confirm you are their parent or guardian."},
        )
    status = GUARDIAN_APPROVED if approve else GUARDIAN_DECLINED
    set_guardian_approval_status(int(account["id"]), status)
    record_legal_acceptance(
        "guardian_consent", SETTINGS.policy_version, profile_id=int(account["profile_id"]),
        metadata={"guardian_name": named.get("guardian_name"), "guardian_email": named.get("guardian_email"),
                  "decision": "approved" if approve else "declined"},
        current_status="accepted" if approve else "declined",
    )
    record_security_event("guardian_approval_" + ("granted" if approve else "declined"),
                          account_id=int(account["id"]))
    return templates.TemplateResponse(
        request=request, name="guardian.html",
        context={"request": request, "mode": "done", "approved": approve, "child_email": account["email"],
                 "minimum_age": SETTINGS.minimum_account_age},
    )


_LOGIN_NOTICES = {
    "verified": "Your email is confirmed. Sign in to continue.",
    "reset": "Your password has been changed. Sign in with the new one.",
}


PREFILL_COOKIE = "warrioriq_prefill"


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, next: str = "/camp", verified: str = "", reset: str = ""):
    if _account(request):
        return RedirectResponse(_safe_next(next), status_code=303)
    notice = _LOGIN_NOTICES["verified"] if verified else _LOGIN_NOTICES["reset"] if reset else ""
    prefill = request.cookies.get(PREFILL_COOKIE, "")
    response = _auth_page(request, "login", next_path=next, notice=notice,
                          email=prefill if valid_email(prefill) else "")
    if prefill:
        response.delete_cookie(PREFILL_COOKIE)                  # filled in once
    return response


def _device_label(request: Request) -> str:
    """"Chrome on Windows": a coarse label for the signed-in devices list.

    From the user agent, and only as a label: the raw string and the address
    are never stored, so the list says enough to spot a stranger and no more.
    """
    agent = request.headers.get("user-agent", "")
    browser = next((name for needle, name in (
        ("Edg/", "Edge"), ("OPR/", "Opera"), ("Firefox/", "Firefox"), ("Chrome/", "Chrome"), ("Safari/", "Safari"),
    ) if needle in agent), "Browser")
    system = next((name for needle, name in (
        ("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"), ("Windows", "Windows"),
        ("Mac OS X", "Mac"), ("Linux", "Linux"),
    ) if needle in agent), "")
    return f"{browser} on {system}" if system else browser


# Two-step sign-in with an authenticator app was removed (owner, 2026-11-23):
# "we're not a banking app". Signing in is email and password, or Google. The
# stored authenticator rows are left alone and nothing reads them. An old
# /login/2fa link or bookmark goes back to sign-in.
@app.get("/login/2fa", include_in_schema=False)
def two_factor_login_retired():
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie("warrioriq_2fa")
    return response


@app.post("/login", dependencies=[Depends(require_csrf)])
def login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    next_path: str = Form("/camp"),
):
    """Sign in.

    This asked for the Terms, Privacy Policy and Acceptable Use Policy to be
    accepted on every sign-in. Acceptance belongs at signup; re-accepting on
    each login records nothing new and is asked of everybody because at the
    form nobody has been identified yet. The account row carries the version
    it accepted, so the question is now asked after authentication, only of
    the accounts whose version is behind - see /policies.
    """
    _enforce_rate_limit(request, "login", 30, 300)
    # And per account, so guesses spread over many addresses still meet a
    # limit (walkthrough, 2026-11-09). Counted for any email, registered or
    # not, so the limit says nothing about which accounts exist.
    account_key = token_digest(email.strip().lower())[:32]
    wait = _take_rate_slot("login-account", account_key, LOGIN_ATTEMPTS_PER_ACCOUNT, LOGIN_ACCOUNT_WINDOW_SECONDS)
    if wait is not None:
        _report_rate_limit_once("login-account", account_key, LOGIN_ACCOUNT_WINDOW_SECONDS)
        raise HTTPException(429, _rate_limit_detail(wait), headers={"Retry-After": str(max(1, wait))})
    account = authenticate(email, password)
    if not account:
        record_security_event("login_failed", severity="warning", metadata={"email_hash": token_digest(email.strip().lower())[:16]})
        return _auth_page(request, "login", "The email or password is incorrect.", next_path, email=email)
    # An unconfirmed email no longer stops sign-in (owner, 2026-11-22); the
    # banner in base.html asks for it, with a link to send it again.
    destination = _safe_next(next_path)
    if policies_outdated(account):
        destination = f"/policies?next={quote(destination, safe='')}"
    response = RedirectResponse(destination, status_code=303)
    record_security_event("login_succeeded", account_id=int(account["id"]))
    response.set_cookie(
        SESSION_COOKIE, issue_session(int(account["id"]), device_label=_device_label(request)), max_age=60 * 60 * 24 * 30,
        httponly=True, samesite="lax", secure=_request_is_secure(request),
    )
    return response


@app.get("/verify-email", response_class=HTMLResponse)
def verify_email_page(request: Request):
    # Nothing from the address is shown on this page (security review, PR #236).
    return _verify_email_response(request)


def _verify_email_response(request: Request, message: str = "", error: str = "", status_code: int = 200):
    # The error and status are set only by the server, never from the address.
    return templates.TemplateResponse(
        request=request, name="verify_email.html",
        context={"request": request, "message": message, "error": error,
                 "waiting": bool(_waiting_row(request, "verify"))},
        status_code=status_code,
    )


def _after_code(next_path: str) -> str:
    """Where a confirmed new account goes: on to analyse, with the first-analysis tour."""
    destination = _safe_next(next_path or "/analyze")
    if destination.split("?", 1)[0].startswith("/analyze"):
        destination += ("&" if "?" in destination else "?") + "welcome=1"
    return destination


def _reload_account(request: Request, account: dict) -> dict:
    """The account as stored now, also for the page banner (base.html)."""
    stored = get_account(int(account["id"])) or {}
    fresh = {**account, **{key: stored.get(key) for key in ("email", "email_verified_at", "email_bounce_kind")
                           if key in stored}}
    request.state.account = fresh
    return fresh


# Said when a code cannot reach the address (owner, 2026-12-21: a new account
# typed its address wrong, tried twice, never got a code and was lost).
WRONG_EMAIL_HINT = "You have probably entered the wrong email address. Check it below and fix it if it is wrong."


def _code_page(request: Request, account: dict, next_path: str, *, error: str = "", message: str = "",
               status_code: int = 200, email_error: str = ""):
    # The whole address, not masked: a typo in the hidden part could never be
    # seen. The page is only shown to the signed-in owner of the account.
    bounce = account.get("email_bounce_kind")
    if not error and bounce in {"invalid", "blocked"}:
        error = (f"Our email to this address did not arrive. {WRONG_EMAIL_HINT}" if bounce == "invalid" else
                 "Your email provider refused our email. Check the address below, or use a different one.")
    return templates.TemplateResponse(request=request, name="verify_code.html", status_code=status_code, context={
        "request": request, "email": str(account.get("email") or ""),
        "next_path": _safe_next(next_path or "/analyze"), "error": error, "message": message,
        "email_error": email_error, "fix_open": bool(email_error) or bounce in {"invalid", "blocked"}
                                                or WRONG_EMAIL_HINT in error,
        "has_password": bool((get_account(int(account["id"])) or {}).get("password_login_enabled", 1)),
        "attempts_left": code_attempts_left(int(account["id"]))})


@app.get("/verify-email/code", response_class=HTMLResponse)
def verify_code_page(request: Request, next: str = "/analyze"):
    """Type the 6-digit code from the email (owner, 2026-11-29)."""
    account = _account(request)
    if account is None:
        return RedirectResponse(f"/login?next={quote('/verify-email/code', safe='')}", status_code=303)
    if account.get("email_verified_at"):
        return RedirectResponse(_safe_next(next or "/analyze"), status_code=303)
    return _code_page(request, account, next)


# Why new accounts stay unconfirmed (owner, 2026-12-03: "six of our last 10
# accounts have not confirmed their email, check why"). The code page's "Skip
# for now" and a code that did not work are recorded, so the admin page can
# say which it was for each account (app/admin_overview.py onboarding).
CODE_SKIPPED_EVENT = "email_code_skipped"
CODE_PROBLEM_EVENT = "email_code_problem"


@app.get("/verify-email/code/skip")
def verify_code_skip(request: Request, next: str = "/analyze"):
    account = _account(request)
    if account is not None and not account.get("email_verified_at"):
        record_security_event(CODE_SKIPPED_EVENT, account_id=int(account["id"]), resource_type="account",
                              resource_id=str(account["id"]))
    return RedirectResponse(_safe_next(next or "/analyze"), status_code=303)


@app.post("/verify-email/code", response_class=HTMLResponse, dependencies=[Depends(require_csrf)])
def verify_code_submit(request: Request, code: str = Form(""), next: str = Form("/analyze")):
    _enforce_rate_limit(request, "verify-code", 20, 600)
    account = _account(request)
    if account is None:
        return RedirectResponse("/login", status_code=303)
    if account.get("email_verified_at"):
        return RedirectResponse(_after_code(next), status_code=303)
    digits = "".join(ch for ch in code if ch.isdigit())
    if len(digits) != 6:
        return _code_page(request, account, next, error="Enter the 6 digits from the email.", status_code=400)
    outcome = check_email_verification_code(int(account["id"]), _verification_code_hash(int(account["id"]), digits))
    if outcome == "ok":
        record_security_event("email_verified", account_id=int(account["id"]), metadata={"via": "code"})
        finish_auth_waits(int(account["id"]), "verify")
        return RedirectResponse(_after_code(next), status_code=303)
    record_security_event(CODE_PROBLEM_EVENT, account_id=int(account["id"]), resource_type="account",
                          resource_id=str(account["id"]), metadata={"outcome": outcome})
    if outcome == "wrong":
        left = code_attempts_left(int(account["id"]))
        return _code_page(request, account, next, status_code=400,
                          error=f"That code is not right. {left} tr{'y' if left == 1 else 'ies'} left.")
    return _code_page(request, account, next, status_code=400,
                      error=("Too many wrong tries for that code. Send a new one below." if outcome == "locked" else
                             "That code has expired. Send a new one below."))


@app.post("/verify-email/code/resend", response_class=HTMLResponse, dependencies=[Depends(require_csrf)])
def verify_code_resend(request: Request, next: str = Form("/analyze")):
    _enforce_rate_limit(request, "email-verification", 5, 3600)
    account = _account(request)
    if account is None:
        return RedirectResponse("/login", status_code=303)
    if account.get("email_verified_at"):
        return RedirectResponse(_after_code(next), status_code=303)
    delivered = _send_verification_email(request, account)
    record_security_event("email_verification_resent", account_id=int(account["id"]),
                          metadata={"email_delivery": "sent" if delivered else "unavailable", "via": "code_page"})
    account = _reload_account(request, account)   # a refusal while sending is recorded on the account
    if not delivered:
        return _code_page(request, account, next, status_code=502,
                          error=f"We could not send a code to {account.get('email')}. {WRONG_EMAIL_HINT}")
    return _code_page(request, account, next,
                      message="A new code is on its way. Use the newest email: it replaces the old code. "
                              "Still nothing after a few minutes? You have probably entered the wrong email "
                              "address - check it below.")


@app.post("/verify-email/code/email", response_class=HTMLResponse, dependencies=[Depends(require_csrf)])
def verify_code_fix_email(request: Request, new_email: str = Form(""), reauth_password: str = Form(""),
                          next: str = Form("/analyze")):
    """Correct a mistyped address from the code page, and send the code there.

    Only for an account that has never confirmed an address; the password is
    asked so a borrowed signed-in browser cannot move the account elsewhere.
    """
    _enforce_rate_limit(request, "email-verification", 5, 3600)
    account = _account(request)
    if account is None:
        return RedirectResponse("/login", status_code=303)
    if account.get("email_verified_at"):
        return RedirectResponse(_after_code(next), status_code=303)
    email = normalize_email(new_email)
    problem = ""
    if not valid_email(email):
        problem = "Enter your email address, like name@example.com."
    elif email_typo_suggestion(email):
        problem = f"Did you mean {email_typo_suggestion(email)}? Check the address."
    elif email == normalize_email(account.get("email") or ""):
        problem = "That is the address the code was sent to. Check each letter, or send a new code."
    elif (get_account(int(account["id"])) or {}).get("password_login_enabled", 1) and \
            not _current_password_ok(int(account["id"]), reauth_password):
        problem = "Your password was not right. Nothing was changed."
    elif not correct_unverified_email(int(account["id"]), email):
        problem = "That email address cannot be used. Choose another one."
    if problem:
        record_security_event("email_correction_refused", account_id=int(account["id"]))
        return _code_page(request, account, next, email_error=problem, status_code=400)
    record_security_event("email_corrected_before_confirming", account_id=int(account["id"]))
    account = _reload_account(request, account)
    delivered = _send_verification_email(request, account)
    record_security_event("email_verification_requested", account_id=int(account["id"]),
                          metadata={"email_delivery": "sent" if delivered else "unavailable", "via": "email_fix"})
    account = _reload_account(request, account)
    if not delivered:
        return _code_page(request, account, next, status_code=502,
                          error=f"We could not send a code to {email} either. {WRONG_EMAIL_HINT}")
    return _code_page(request, account, next, message=f"Your address is now {email}. A new code is on its way there.")


@app.get("/verify-email/{token}")
def verify_email_token(request: Request, token: str):
    account_id = consume_email_verification_token(token_digest(token))
    if account_id is None:
        # A page that says what to do, not a bare error: the usual reason is
        # that a newer link was sent, which replaces this one.
        return _verify_email_response(
            request, error="This link has expired or a newer one was sent. Use the newest WarriorIQ email, "
                           "or send a new link below.", status_code=410)
    record_security_event("email_verified", account_id=account_id)
    # Any browser that signed up and is waiting (another device, usually)
    # moves on by itself. This one goes on too if it is that browser.
    finish_auth_waits(account_id, "verify")
    mine = _waiting_row(request, "verify")
    if mine and mine.get("account_id") == account_id:
        return _finish_waiting(request, mine) or RedirectResponse("/login?verified=1", status_code=303)
    return templates.TemplateResponse(request=request, name="auth_done.html", context={
        "request": request, "title": "Email confirmed",
        "lead": "Your email is confirmed.",
        "other_device": "If you signed up on another device, it carries on by itself where you left off.",
        "here_url": "/login?verified=1", "here_label": "Sign in on this device"})


@app.post("/verify-email", response_class=HTMLResponse, dependencies=[Depends(require_csrf)])
def resend_verification_email(request: Request, email: str = Form(...)):
    _enforce_rate_limit(request, "email-verification", 5, 3600)
    account = get_account_by_email(email.strip().lower()) if valid_email(email) else None
    if account and not account.get("email_verified_at"):
        delivered = _send_verification_email(request, account)
        record_security_event(
            "email_verification_resent", account_id=int(account["id"]),
            metadata={"email_delivery": "sent" if delivered else "unavailable"},
        )
    return _verify_email_response(
        request,
        "If an unverified account exists, a fresh verification link has been sent.",
    )


@app.post("/logout", dependencies=[Depends(require_csrf)])
def logout(request: Request):
    end_session(request.cookies.get(SESSION_COOKIE))
    # The homepage says so (base.html, a fixed message chosen by this code).
    response = RedirectResponse("/?signed_out=1", status_code=303)
    response.delete_cookie(SESSION_COOKIE)
    return response


@app.get("/forgot-password", response_class=HTMLResponse)
def forgot_password_page(request: Request, next: str = "/camp", email: str = ""):
    # The address typed on Sign in comes along (walkthrough, 2026-11-16); only
    # a well-formed address is put back in the box.
    email = email.strip()[:254]
    return templates.TemplateResponse(
        request=request, name="password_reset.html",
        context={"request": request, "token": "", "message": "", "next_path": _safe_next(next),
                 "email": email if valid_email(email) else ""},
    )


@app.post("/forgot-password", response_class=HTMLResponse, dependencies=[Depends(require_csrf)])
def request_password_reset(request: Request, email: str = Form(...), next_path: str = Form("/camp")):
    _enforce_rate_limit(request, "password-reset", 8, 900)
    account = get_account_by_email(email.strip().lower()) if valid_email(email) else None
    link_hash = None
    if account and account.get("account_status", "active") == "active":
        token = session_token()
        link_hash = token_digest(token)
        expires = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
        # Replaces only the link this same browser asked for before.
        earlier = _waiting_row(request, "reset")
        save_password_reset_token(
            int(account["id"]), link_hash, expires,
            supersedes=earlier.get("link_hash") if earlier and earlier.get("account_id") == int(account["id"]) else None)
        reset_url = f"{_public_base(request)}/reset-password/{token}"
        failure = None
        try:
            deliver_email(
                account["email"], "Reset your WarriorIQ password",
                f"Use this one-time link within 30 minutes:\n\n{reset_url}\n\nIf you did not request this, ignore this message.",
            )
        except EmailNotSent as reason:
            failure = str(reason)
            LOGGER.error("password_reset_email_not_sent account_id=%s reason=%s", account["id"], failure)
        record_security_event(
            "password_reset_requested", account_id=int(account["id"]),
            severity="warning" if failure else "info",
            metadata={"email_delivery": "sent" if failure is None else "failed", "reason": failure},
        )
    # The same page whether or not the address has an account, so it says
    # nothing about who has one. This browser waits for the link to be used
    # on any device, then moves on to sign-in (never signed in by itself:
    # whoever asked for the link is not proof of who chose the password).
    response = templates.TemplateResponse(
        request=request, name="password_reset.html",
        context={"request": request, "token": "", "sent_to": email.strip()[:254] if valid_email(email) else "",
                 "sender": _sender_address(), "next_path": _safe_next(next_path), "waiting": True,
                 "message": ""},
    )
    # Bound to this one link: the wait finishes only when this link is used.
    _start_auth_wait(request, response, "reset", int(account["id"]) if link_hash else None, next_path,
                     link_hash=link_hash)
    return response


# What a refused new password may say, by a fixed code in the address: the
# page never prints text taken from the address (security review, PR #236).
_RESET_PAGE_NOTICES = {
    "short": "Password must contain between 10 and 1,024 characters.",
    "common": COMMON_PASSWORD_MESSAGE,
    "mismatch": "The two passwords do not match.",
}


@app.get("/reset-password/{token}", response_class=HTMLResponse)
def reset_password_page(request: Request, token: str, error: str = ""):
    if not password_reset_token_usable(token_digest(token)):
        # Said before a new password is typed, not after (walkthrough, 2026-11-16).
        return templates.TemplateResponse(
            request=request, name="password_reset.html", status_code=410,
            context={"request": request, "token": "", "message": "", "next_path": "/camp", "email": "",
                     "error": "This link has expired or was already used. Links work once, for 30 minutes. "
                              "Ask for a new one below."})
    return templates.TemplateResponse(
        request=request, name="password_reset.html",
        context={"request": request, "token": token, "message": "", "error": _RESET_PAGE_NOTICES.get(error, ""),
                 "next_path": "/camp"},
    )


@app.post("/reset-password/{token}", dependencies=[Depends(require_csrf)])
def reset_password(request: Request, token: str, password: str = Form(...), confirm_password: str | None = Form(None)):
    # /forgot-password is limited, but consuming the token was not - so the
    # token itself could be guessed at without limit. It is 32 random bytes
    # and not realistically guessable, which is a reason to keep the limit
    # loose rather than a reason to have none.
    _enforce_rate_limit(request, "password-reset-complete", 15, 900)
    problem = new_password_problem(password)
    # confirm_password since 2026-11-16; a page opened before it has no
    # second box, and is not refused for that.
    if not problem and confirm_password is not None and confirm_password != password:
        problem = "mismatch"
    if problem:
        # Back to the form with the reason, rather than a 400 page over it.
        # The token stays in the path, so the link is still usable - which a
        # 400 page made look untrue at the moment it mattered most.
        code = {"mismatch": "mismatch", COMMON_PASSWORD_MESSAGE: "common"}.get(problem, "short")
        return RedirectResponse(
            "/reset-password/%s?%s" % (quote(token, safe=""), urlencode({"error": code})),
            status_code=303)
    account_id = consume_password_reset_token(token_digest(token))
    if account_id is None or not update_password_hash(account_id, hash_password(password)):
        return templates.TemplateResponse(
            request=request, name="password_reset.html", status_code=410,
            context={"request": request, "token": "", "message": "", "next_path": "/camp",
                     "error": "This link has expired or was already used. Links work once, for 30 minutes. "
                              "Ask for a new one below."})
    record_security_event("password_reset_completed", account_id=account_id)
    # The browser that asked for this link, on whatever device, moves on to
    # sign-in where it was heading; no other browser learns of it.
    finish_auth_waits(account_id, "reset", link_hash=token_digest(token))
    mine = _waiting_row(request, "reset")
    if mine and mine.get("account_id") == account_id:
        response = _finish_waiting(request, mine)
    else:
        response = templates.TemplateResponse(request=request, name="auth_done.html", context={
            "request": request, "title": "Password changed",
            "lead": "Your password has been changed.",
            "other_device": "If you asked for the link on another device, it has moved on to sign in, "
                            "where you left off.",
            "here_url": "/login?reset=1", "here_label": "Sign in on this device"})
    response.delete_cookie(SESSION_COOKIE)
    return response


# A browser waiting for an email link to be used on another device (owner,
# 2026-11-16: "if I accept it on my phone, I want to continue on my PC where I
# left off"). The browser holds a random value in an HTTP-only cookie; the
# database keeps only its digest (core/db.py auth_waits). The page polls
# /auth/wait; once the link is used it moves on:
#   verify - signed in and sent where it was heading. It is the browser that
#            just created the account with its password, so this is no more
#            than signing in, done for it.
#   reset  - sent to sign-in, never signed in: asking for a reset link proves
#            nothing about who then chose the new password.
AUTH_WAIT_COOKIE = "warrioriq_wait"


def _start_auth_wait(request: Request, response, kind: str, account_id: int | None, next_path: str,
                     link_hash: str | None = None) -> None:
    token = session_token()
    create_auth_wait(kind, token_digest(token), account_id, _safe_next(next_path), link_hash=link_hash)
    response.set_cookie(AUTH_WAIT_COOKIE, token, max_age=3600, httponly=True, samesite="lax",
                        secure=_request_is_secure(request))


def _waiting_row(request: Request, kind: str) -> dict | None:
    token = request.cookies.get(AUTH_WAIT_COOKIE)
    row = auth_wait(token_digest(token)) if token else None
    return row if row and row.get("kind") == kind else None


def _finish_waiting(request: Request, row: dict):
    """Where a finished wait goes, as a redirect; None if it cannot be used (already used)."""
    claimed = claim_auth_wait(row["wait_hash"])
    if claimed is None:
        return None
    destination = _safe_next(claimed.get("next_path") or "/camp")
    if claimed["kind"] == "reset":
        response = RedirectResponse(f"/login?reset=1&next={quote(destination, safe='')}", status_code=303)
    else:
        account = get_account(int(claimed["account_id"])) if claimed.get("account_id") else None
        if not account or account.get("account_status", "active") != "active":
            response = RedirectResponse(f"/login?verified=1&next={quote(destination, safe='')}", status_code=303)
        else:
            if policies_outdated(account):
                destination = f"/policies?next={quote(destination, safe='')}"
            response = RedirectResponse(destination, status_code=303)
            record_security_event("login_succeeded", account_id=int(account["id"]),
                                  metadata={"via": "email_verified"})
            response.set_cookie(
                SESSION_COOKIE, issue_session(int(account["id"]), device_label=_device_label(request)),
                max_age=60 * 60 * 24 * 30, httponly=True, samesite="lax", secure=_request_is_secure(request))
    response.delete_cookie(AUTH_WAIT_COOKIE)
    return response


@app.get("/auth/wait")
def auth_wait_status(request: Request):
    """Polled by the waiting page: has the email link been used yet?"""
    _enforce_rate_limit(request, "auth-wait", 240, 600)
    token = request.cookies.get(AUTH_WAIT_COOKIE)
    row = auth_wait(token_digest(token)) if token else None
    if row is None:
        return JSONResponse({"state": "none"}, headers={"Cache-Control": "no-store"})
    if not row.get("done_at"):
        return JSONResponse({"state": "waiting"}, headers={"Cache-Control": "no-store"})
    return JSONResponse({"state": "done", "go": "/auth/continue"}, headers={"Cache-Control": "no-store"})


@app.get("/auth/continue")
def auth_continue(request: Request):
    """The waiting page's next step once the link was used: a real navigation, so cookies land."""
    token = request.cookies.get(AUTH_WAIT_COOKIE)
    row = auth_wait(token_digest(token)) if token else None
    if row and row.get("done_at"):
        response = _finish_waiting(request, row)
        if response is not None:
            return response
    return RedirectResponse("/login", status_code=303)


def _sender_address() -> str:
    """The address WarriorIQ's emails come from, for "look for an email from ..."."""
    from email.utils import parseaddr
    try:
        from core.notifications import _from_header
        return parseaddr(_from_header(os.getenv("WARRIORIQ_EMAIL_FROM", ""),
                                      os.getenv("WARRIORIQ_SMTP_USERNAME", "")))[1]
    except Exception:                                               # noqa: BLE001
        return ""


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    profile_id = _profile_id(request)
    profile = get_profile(profile_id) if profile_id is not None else None
    account = _account(request)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "request": request,
            "sports": RULESET_SPORTS,
            "sport_unobserved": {sport: sport_unobserved(sport) for sport in SPORTS},
            "profile": profile,
            "version": SETTINGS.version,
            "allowance": analysis_allowance(int(account["id"])) if account else None,
            "video_retention_days": SETTINGS.saved_video_retention_days,
            **_home_sections(),
        },
    )


def _home_sections() -> dict:
    """What the homepage's measured, accuracy and plans sections read (#55)."""
    measured = {}
    for sport in SPORTS:
        policy = counting_policy(sport, published=STRIKE_COUNTS_PUBLISHED,
                                 validated=STRIKE_COUNTS_PRECISION_VALIDATED)
        measured[sport] = {"label": RULESET_SPORTS.get(sport, sport.replace("_", " ").title()),
                           "counted": _prose_list(policy.counted), "unobserved": _prose_list(sport_unobserved(sport))}
    athlete = [(key, {**plan, "allowance": allowance_text(plan)}) for key, plan in offered_plans().items()
               if plan.get("audience") == "athlete"]
    coach_prices = [plan["price"] for plan in offered_plans().values() if plan.get("audience") != "athlete"]
    return {"measured": measured, "summary_plans": athlete, "coach_from": coach_prices[0] if coach_prices else None,
            "payments_enabled": SETTINGS.payments_enabled}


def _reported_strike_families(sport: str) -> dict:
    """The strike families a report for this sport will actually count.

    `sport_counted_families` is what the sport scores. The report publishes
    less: while STRIKE_COUNTS_PRECISION_VALIDATED is False only kicks are
    shown, because the punch count was measured overstated and the knee bucket
    was measured to contain punches (core/report.py observed_summary).
    """
    # Every sentence about counting comes from core.sport_policy, so the upload
    # page, live view, report, replay and share card cannot drift apart again.
    policy = counting_policy(sport, published=STRIKE_COUNTS_PUBLISHED,
                             validated=STRIKE_COUNTS_PRECISION_VALIDATED)
    return {
        "reported_families": _prose_list(policy.counted),
        "withheld_families": _prose_list(policy.withheld),
        "no_strike_counts": not policy.counted,
        "counts_are_estimates": policy.estimates,
        "estimate_note": policy.estimate_note,
        "counting_policy": policy.as_dict(),
    }


def _sport_coverage_badge(sport: str) -> dict:
    """The one-line coverage badge on a sport's chooser card.

    Boxing's card said "Full scoring coverage" while every boxing report
    withheld punches, the only thing boxing scores. The badge now describes
    what a report will count, not what the detector proposes.
    """
    reported = _reported_strike_families(sport)
    policy = reported["counting_policy"]
    # MMA is decided on the ground as much as on the feet, and none of
    # takedowns, control or submissions is read yet.
    covered = "no" if (reported["no_strike_counts"] or reported["withheld_families"]
                       or sport == "mma") else "yes"
    label = policy["badge"]
    # "Strikes only, no grappling yet" (core/sport_policy.py) was written before
    # MMA reports showed time on the ground (core/ground_time.py, shown where its
    # fitted head is installed). Said here rather than in core/ so the wording
    # does not change the analysis-code fingerprint (2026-11-25).
    if sport == "mma" and not reported["no_strike_counts"] and _ground_time_head_installed():
        label = "Strikes and time on the ground"
    return {"covered": covered, "label": label}


def _ground_time_head_installed() -> bool:
    from core import ground_time

    return ground_time.HEAD_PATH.exists()


def _prose_list(items) -> str:
    """"a, b and c" - built here rather than with a chain of template filters."""
    items = [str(item) for item in items if item]
    if len(items) <= 1:
        return items[0] if items else ""
    return f"{', '.join(items[:-1])} and {items[-1]}"


# The format each sport is usually fought at, as (rounds, seconds per round).
#
# A default, not an assertion: the upload form preselects it and the athlete
# changes it, and anyone who does not know picks "use the whole video". These
# are the amateur/most-common formats rather than the championship ones - a
# five-round title fight is rarer than a three-round club bout, and the person
# with the title fight is the one who will notice the field and change it.
SPORT_ROUND_DEFAULTS: dict[str, tuple[int, int]] = {
    "kickboxing": (3, 180),     # K-1 3x3
    "boxing": (3, 180),
    "muay_thai": (5, 180),      # the full-rules bout is five threes
    "taekwondo": (3, 120),
    "mma": (3, 300),
}


def _sport_context(request: Request, sport: str) -> dict:
    """Everything a single sport's setup page needs to describe itself."""
    account = _account(request)
    keys = SPORTS[sport]
    default_rounds, default_seconds = SPORT_ROUND_DEFAULTS.get(sport, (3, 180))
    return {
        "request": request,
        # Under-18 accounts are not offered "Help WarriorIQ get better".
        "minor_account": social.is_minor_account(account),
        "sport": sport,
        "sport_label": RULESET_SPORTS[sport],
        # "a MMA bout" read wrong: the article follows the sound, and MMA
        # starts with "em".
        "sport_article": "an" if RULESET_SPORTS[sport].startswith(("MMA", "A", "E", "I", "O", "U")) else "a",
        # Preselected on the round pickers. See SPORT_ROUND_DEFAULTS.
        "default_round_count": default_rounds,
        "default_round_seconds": default_seconds,
        # The smaller of what WarriorIQ allows and what the host will carry, so
        # a file that cannot possibly arrive is refused here instead of after a
        # minute of uploading.
        "upload_limit_bytes": min(MAX_FIGHT_BYTES, SETTINGS.max_upload_bytes),
        "identity": sport_identity(sport),
        "sports": RULESET_SPORTS,
        # Boxing and MMA each have exactly one ruleset, so asking which one is a
        # question with a single answer. The page drops the field and posts the
        # key instead of showing a select the reader cannot get wrong.
        "rulesets": [(key, RULESET_LABELS[key]) for key in keys],
        # What each one means, in a line, for whoever does not know (2026-10-20).
        "ruleset_hints": {key: ruleset_hint(key) for key in keys},
        "only_ruleset": keys[0] if len(keys) == 1 else None,
        # The workspace roster, so a fight can be filed against the person it
        # was actually about. Empty for a guest, who has no workspace.
        "roster": (
            list_fighters(int(_account(request)["profile_id"]))
            if _account(request) else []
        ),
        # A workspace with one seat has one fighter, so it is told rather than
        # asked which one this fight is about.
        "single_fighter": (_request_plan(request) or {}).get("roster_limit") == 1,
        # Pre-selected in "Which fighter?" (audit 2026-10-14, #16).
        "main_fighter_id": _main_fighter_id(request),
        # Filled into "Who is fighting?" from the account's own name, when it
        # has one (walkthrough, 2026-11-29: Next stayed grey on an empty box).
        "suggested_fighter_name": (
            str((get_profile(int(_account(request)["profile_id"])) or {}).get("display_name") or "").strip()[:80]
            if _account(request) else ""),
        "unobserved": sport_unobserved(sport),
        # Only offered when a provider is configured; see core/sport_check.py.
        "sport_check_enabled": sport_check.provider() is not None,
        "sport_labels": {key: RULESET_SPORTS[key] for key in SPORTS},
        # What this sport can actually score, rather than a fixed sentence.
        "counted_families": _prose_list(sport_counted_families(sport)),
        # What the *report* will show, which is narrower. Punch and knee counts
        # are withheld until their precision is validated, so "We count
        # punches, kicks and knees" was a promise every report then broke - and
        # a boxing report has no strike numbers at all. Said before upload.
        **_reported_strike_families(sport),
        # True when every ruleset in the sport shares the same blind spot. When
        # only one does - jumping-kick bonuses exist in Point Fighting and
        # nowhere else in kickboxing - the page has to say "depending on the
        # rules" instead of blaming the whole sport.
        "unobserved_is_sport_wide": all(
            set(RULESETS[key].unobserved) == set(sport_unobserved(sport))
            for key in SPORTS[sport]
        ),
        "version": SETTINGS.version,
        "allowance": analysis_allowance(int(account["id"])) if account else None,
        # Fights already waiting (picking fighters or being analysed) and the
        # plan's ceiling, shown before a file is picked: the 429 used to be the
        # first anyone heard of the cap (QA, 2026-10-11).
        "pending_uploads": pending_upload_status(int(account["id"])) if account else None,
        # An upload still waiting for its fighters holds the analysis it will
        # use; with that the allowance's last one, the page says which and
        # how to get it back (walkthrough 2026-10-19).
        "held_upload": _upload_holding_analysis(request) if account else None,
    }


def _upload_holding_analysis(request: Request) -> dict | None:
    """This visitor's newest upload that is waiting for fighters and holds an analysis."""
    for job_id, job in list_jobs():
        if (job.get("owner_key") == _owner_key(request) and job.get("status") == "selecting"
                and job.get("usage_reserved")):
            return {"job_id": job_id, "url": f"/select/{job_id}",
                    "name": str(job.get("original_name") or "your last video")[:80]}
    return None


def _ruleset_summary(sport: str) -> list[str]:
    """Short ruleset names for a chooser card.

    Kickboxing has six disciplines and taekwondo two federations with long
    formal names; a card five across cannot carry either in full. The complete
    names are on the sport's own page, where the choice is actually made.
    """
    keys = SPORTS[sport]
    if len(keys) == 1 and RULESET_LABELS[keys[0]] == RULESET_SPORTS[sport]:
        # Boxing's one ruleset is named after the sport, so listing it says
        # nothing. Say what is true of the sport instead.
        return ["One unified ruleset"]
    names = [RULESET_SHORT.get(key, RULESET_LABELS[key]) for key in keys]
    if len(names) > 3:
        names = names[:3] + [f"+{len(names) - 3} more"]
    return names


@app.get("/analyze", response_class=HTMLResponse)
def choose_sport(request: Request):
    """The five sports, as the first real decision in the flow.

    Rules, legal targets and what the analysis can observe all follow from the
    sport, so it is asked first and asked on its own rather than as one field
    among ten on a form the reader has already started filling in.

    An analysis needs an account: /upload answers 401 to a signed-out visitor,
    and that is the only place a job is ever created. So a signed-out visitor
    is told here, before choosing a sport and picking a file, rather than being
    bounced to /login or finding out after the upload.

    This page used to say the analysis would be "deleted after two hours"
    instead. GUEST_RETENTION_HOURS and cleanup_expired_guest_jobs are both
    still real, but nothing can reach them - a guest job cannot be created at
    all - so the sentence described a path that does not exist and implied a
    guest mode this product does not have.

    This route used to redirect while /dashboard, /history, /coach, /profile
    and /compare all answered 200 with the same signed-out shell, so someone
    who bookmarked one of the six got a sales page and someone who bookmarked
    this one got a login form. The shell is the better of the two: the page
    keeps its address, and its call to action carries the destination.
    """
    account = _account(request)
    return templates.TemplateResponse(
        request=request,
        name="sports.html",
        context={
            "request": request,
            # An exhausted allowance is worth knowing before a sport is picked
            # and a video chosen, not two pages later.
            "allowance": analysis_allowance(int(account["id"])) if account else None,
            "signed_in": account is not None,
            "sports": RULESET_SPORTS,
            # Boxing's single ruleset is named after the sport, so listing it
            # tells the reader nothing; say what is actually true instead.
            "sport_rulesets": {s: _ruleset_summary(s) for s in SPORTS},
            "identities": SPORT_IDENTITIES,
            "sport_unobserved": {sport: sport_unobserved(sport) for sport in SPORTS},
            "sport_coverage": {sport: _sport_coverage_badge(sport) for sport in SPORTS},
            "version": SETTINGS.version,
        },
    )


@app.get("/analyze/{sport}", response_class=HTMLResponse)
def sport_setup(request: Request, sport: str):
    key = (sport or "").strip().lower()
    if key not in SPORTS:
        raise HTTPException(status_code=404, detail="Unknown sport")
    # The nav chip is rendered from request.state, which the middleware filled
    # in from the *incoming* cookie - the sport of the previous visit. The
    # cookie for this request is only set on the response below, so without
    # this line the page reads "Set up your Boxing fight." under a nav chip
    # that still says Taekwondo. The URL is what the visitor asked for, so it
    # wins over the cookie for this render.
    request.state.active_sport = sport_identity(key)
    # Nothing is saved here (audit 2026-10-14, #43): opening a sport's setup
    # page - a link, a preview, a crawler - changed the sport shown in the
    # header and on the profile. A GET never changes state; choosing a sport
    # is POST /sport, and uploading a fight saves its sport.
    return templates.TemplateResponse(
        request=request, name="analyze.html", context=_sport_context(request, key),
    )


def _remember_sport(request: Request, response, key: str) -> None:
    """Save the sport this visitor chose: the header chip and where they land next time."""
    response.set_cookie(
        ACTIVE_SPORT_COOKIE, key, max_age=60 * 60 * 24 * 180,
        httponly=False, samesite="lax", secure=_request_is_secure(request),
    )


@app.post("/sport", dependencies=[Depends(require_csrf)])
def choose_sport(request: Request, sport: str = Form(...), next_path: str = Form("")):
    """An explicit choice of sport from the header's switcher (#43)."""
    key = (sport or "").strip().lower()
    if key not in SPORTS:
        raise HTTPException(400, "Unknown sport.")
    response = RedirectResponse(_safe_next(next_path, f"/analyze/{key}"), status_code=303)
    _remember_sport(request, response, key)
    return response


def _record_shot_profile(job_id: str, video_path: Path) -> None:
    """Note whether an upload looks like an edited reel. Runs after the response.

    A sixty-second file in this project's own library is an event reel -
    announcer, crowd, a table of medals, a fight-card poster - and it went
    through the pipeline without complaint, producing a confident report of a
    tracker that spent part of the run following a photograph of a man on a
    poster. Worth knowing about, which is why this exists.

    Not worth making somebody wait for, which is why it is here. It never
    influenced the selection frame or anything else the next page reads, and
    scanning the whole file for cuts is the single most expensive thing in the
    upload handler.

    Everything is swallowed on purpose. This is telemetry about a file that has
    already been accepted, and there is no caller left to return an error to.
    """
    try:
        shots = detect_shot_changes(video_path)
        if not shots.get("looks_edited"):
            return
        LOGGER.info(
            "upload_looks_edited job_id=%s cuts=%s longest_shot=%.1fs of %.1fs",
            job_id, shots["cut_count"], shots["longest_shot_seconds"],
            shots["duration_seconds"])
        record_security_event(
            "upload_looks_edited", severity="info",
            resource_type="fight", resource_id=job_id,
            metadata={"cuts": shots["cut_count"],
                      "longest_shot_seconds": shots["longest_shot_seconds"]})
    except Exception:                                            # noqa: BLE001
        LOGGER.warning("shot_profile_failed job_id=%s", job_id, exc_info=True)


@app.post("/upload", dependencies=[Depends(require_csrf)])
async def upload(
    request: Request,
    background: BackgroundTasks,
    video: UploadFile = File(...),
    fight_type: str = Form("competition"),
    analysis_target: str = Form("BOTH"),
    ruleset: str = Form("K1"),
    start_seconds: float = Form(0.0),
    end_seconds: str = Form(""),
    round_count: int = Form(3),
    # 0 means "the whole video, however long it is". A number here was a
    # standard round length, and there is no such thing: rounds run two
    # minutes, three, five, and a fight can be one continuous span. The real
    # structure is read from the footage by RoundDetector afterwards.
    round_duration_seconds: float = Form(0.0),
    break_duration_seconds: float = Form(60.0),
    selected_rounds: str = Form("ALL"),
    openai_identity_recovery: bool = Form(False),
    external_ai_guardian_permission: bool = Form(False),
    # "Help WarriorIQ get better" (2026-10-27): optional, off unless ticked.
    training_consent: bool = Form(False),
    # Which fighter this bout is about. Either an existing roster id, or a new
    # name typed on the setup page - a coach adding a fighter should not have
    # to go somewhere else first.
    fighter_id: str = Form(""),
    fighter_name: str = Form(""),
    # Optional names for the library card and the report (audit 2026-10-14, #30).
    event_name: str = Form(""),
    opponent_name: str = Form(""),
    rights_confirmed: bool = Form(False),
    people_permissions_confirmed: bool = Form(False),
    minor_permission_status: str = Form(""),
):
    minor_permission_status = minor_permission_status.strip().lower()
    # "Help WarriorIQ get better": never for footage with anyone under 18, and
    # never from an under-18 account, whose own fight shows them (security
    # review, 2026-11-25; quick checks and coaching already leave them out).
    may_train = bool(training_consent and minor_permission_status == "no_minors"
                     and not social.is_minor_account(_account(request)))
    if (
        not rights_confirmed
        or not people_permissions_confirmed
        or minor_permission_status not in {"no_minors", "guardian_authorized"}
    ):
        raise HTTPException(
            400,
            "Confirm your footage rights, permission for people shown, and the minor/guardian status before upload.",
        )
    account = _account(request)
    if not account:
        # Analysis is account-only. Fight footage carries identifiable athletes
        # and a per-plan allowance, neither of which can be attached to an
        # anonymous browser session; the 401 lets the upload form send the
        # visitor to sign-in without losing what they filled in.
        raise HTTPException(401, "Create a free account or sign in to analyse a fight.")
    if hold := _guardian_hold(account):
        raise HTTPException(403, hold)
    if openai_identity_recovery and not request.state.external_ai_available:
        raise HTTPException(400, "Optional external identity recovery is unavailable.")
    if openai_identity_recovery and minor_permission_status == "guardian_authorized" and not external_ai_guardian_permission:
        raise HTTPException(400, "Parent or guardian permission is also needed before selected frames of minors can be sent to OpenAI.")
    if not video.filename:
        raise HTTPException(400, "Choose a fight video.")
    job_id = getattr(request.state, "upload_job_id", None)
    if not job_id:
        # Admission control assigns this id after reserving the account's
        # allowance and its storage lease. Reaching the handler without one
        # means the two never ran, so accepting the video here would take
        # footage nobody has capacity for. Refuse rather than proceed.
        LOGGER.error("fight_upload_admission_skipped path=%s root_path=%r",
                     request.url.path, request.scope.get("root_path", ""))
        raise HTTPException(500, "WarriorIQ could not start this upload. Please try again.")
    suffix = Path(video.filename).suffix.lower() or ".mp4"
    if suffix not in FIGHT_VIDEO_EXTENSIONS:
        raise HTTPException(400, f"Unsupported video format. WarriorIQ reads {FIGHT_VIDEO_LABEL}.")

    if isinstance(video, StoredUpload):
        # A chunked upload assembled this file already. Everything below -
        # the container check, the scanner, the normaliser, the decoder, the
        # limits, the job row - is identical for both paths and runs here
        # rather than being duplicated into a second route where the two could
        # drift. Only the copy is skipped, because copying would mean writing
        # a second half-gigabyte file on a shared host to move it a few inches.
        video_path = video.path
        video_digest = await run_in_threadpool(video.digest)
    else:
        video_path = UPLOADS / f"{job_id}{suffix}"
        # UploadFile uses a spooled file. Keep the blocking disk copy outside the
        # event loop so one large phone upload cannot freeze every other request.
        video_digest = await run_in_threadpool(_save_upload_limited, video, video_path, min(MAX_FIGHT_BYTES, SETTINGS.max_upload_bytes))

    # Before the scanner and before the decoder: the suffix is chosen by
    # whoever names the file, so it says nothing about what is inside it.
    # An eleven-byte text file called fight.mp4 was accepted this far.
    if not await run_in_threadpool(looks_like_video, video_path):
        video_path.unlink(missing_ok=True)
        raise HTTPException(
            400,
            "That file is not a video. The name ends in a video extension but the "
            f"contents are not {FIGHT_VIDEO_LABEL}. Pick the clip straight "
            "from your camera roll.",
        )

    # The real file type, read by ffprobe (core.video.has_video_stream): the
    # first bytes can look right with no picture behind them. None (no probe
    # tool on this host) leaves the decision to the checks below.
    if SETTINGS.upload_stream_probe and await run_in_threadpool(has_video_stream, video_path) is False:
        video_path.unlink(missing_ok=True)
        raise HTTPException(
            400,
            "That file has no video in it. Pick the clip straight from your camera roll.",
        )

    scan = await run_in_threadpool(scan_upload, video_path)
    if not scan["clean"]:
        video_path.unlink(missing_ok=True)
        if scan["status"] == "infected":
            record_security_event("malware_upload_blocked", severity="warning")
            raise HTTPException(400, "This file did not pass the upload safety scan.")
        raise HTTPException(503, "Fight uploads are paused because the safety scanner is unavailable.")

    # Copy the streams into a standard MP4 when the container is not one a
    # browser expects. Measured at 0.20 s on a 101 MB iPhone upload, because
    # nothing is re-encoded: the streams inside are already H.264 and AAC.
    # Footage that genuinely needs re-encoding is left alone here rather than
    # spending minutes of shared-host CPU on a request somebody is waiting on.
    await run_in_threadpool(normalize_container, video_path)

    try:
        info = await run_in_threadpool(get_video_info, video_path)
    except HTTPException:
        video_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        video_path.unlink(missing_ok=True)
        LOGGER.info("upload_not_decodable job_id=%s reason=%s", job_id, type(exc).__name__)
        raise HTTPException(
            400,
            "WarriorIQ could not read this file as a video. It may be corrupted, "
            "still uploading, or saved in a format WarriorIQ cannot read. "
            "Try MP4 or MOV exported straight from your phone or camera.",
        ) from exc

    try:
        if info.duration > SETTINGS.max_video_duration_seconds:
            raise HTTPException(413, "This video is longer than the configured analysis limit.")
        if info.width * info.height > SETTINGS.max_video_pixels:
            raise HTTPException(413, "This video's resolution exceeds the configured processing limit.")
        if info.duration <= 0 or info.fps <= 0:
            raise HTTPException(400, "This video has no readable playing time. Please re-export it and try again.")
        if info.width <= 0 or info.height <= 0 or info.frame_count <= 0:
            # A container this build cannot decode still opens: OpenCV reports
            # 0x0 pixels and -1 frames rather than refusing. Nothing checked
            # for that, so the upload passed every guard above - a zero pixel
            # count is not "too large" - and died much later on the selection
            # frame, telling the uploader WarriorIQ could not prepare their
            # video. Reading frames from such a file can also block, so this
            # has to come before inspect_video_quality touches it.
            LOGGER.info(
                "upload_undecodable_stream job_id=%s size=%sx%s frames=%s",
                job_id, info.width, info.height, info.frame_count,
            )
            raise HTTPException(
                400,
                "WarriorIQ could not decode the video track in this file. "
                "Please upload the original MP4 or MOV from your phone or camera "
                "rather than a converted or re-wrapped copy.",
            )
        # One read of the opening answers both questions this asks - is the
        # footage usable, and where should the fighter picker open - because
        # both come from the same frames. Asking them separately meant seeking
        # through the file twice, which is cheap on an MP4 and ruinous on a
        # WebM: measured 78 s of an upload on a sixty-second 1080p WebM, all
        # of it after the last byte had arrived.
        probed_frame, quality_samples = await run_in_threadpool(probe_upload, video_path, info)
        quality = await run_in_threadpool(
            inspect_video_quality, video_path, info, quality_samples)
        # An analysis assumes one continuous view of one bout, and until now
        # nothing checked. A sixty-second file in this project's own library is
        # an edited event reel - announcer, crowd, a table of medals, a
        # fight-card poster - and it went through the pipeline without
        # complaint, producing a confident report of a tracker that spent part
        # of the run following a photograph of a man on a poster.
        #
        # Reported, not refused. The thresholds are fitted against five files
        # of which exactly one is edited, which is not a basis for rejecting
        # somebody's fight; see core/video.py.
    except Exception:
        video_path.unlink(missing_ok=True)
        raise
    # Where the analysed span starts: the beginning of the video unless the
    # caller explicitly asked for later. Not where the selection frame is -
    # that frame only says who is who (core/backtrack.py).
    requested_start = max(0.0, min(float(start_seconds), max(0.0, info.duration - 0.001)))
    start = requested_start
    end = None if not end_seconds.strip() else max(start, min(float(end_seconds), info.duration))
    count = max(1, min(20, int(round_count)))
    # Frame 0 is where a round starts, which is where the referee stands
    # between the fighters with both arms out - the biggest, most central,
    # highest-confidence person on the mat. Seeding there picks the referee,
    # which is exactly the "it analysed the referee" failure people report. So
    # when no explicit start was asked for, open the picker on a moment where
    # the two are actually working. The uploader can still scrub anywhere.
    # Shot detection runs AFTER the response, not before it.
    #
    # It scans the whole file, and measured on a 5 minute 640x480 upload it is
    # 2.44s of the 2.80s a user spends staring at a finished progress bar -
    # every other post-upload step together is 0.36s. What it buys is a log
    # line and a security event. It does not choose the selection frame; that
    # comes from probe_upload, which costs 0.32s and stays on the critical
    # path. So the uploader was waiting two and a half seconds for telemetry
    # about their own file.
    #
    # Deferring it changes nothing a user sees and nothing a later step reads.
    # It does change one thing worth stating: a failure in here no longer
    # deletes the upload. It never should have - the comment above says this is
    # "reported, not refused", and a crash while counting cuts is not a reason
    # to throw away somebody's fight.
    background.add_task(_record_shot_profile, job_id, video_path)
    selection_frame_index = int(round(start * info.fps))
    if start <= 0.0:
        selection_frame_index = probed_frame
    job_dir = OUTPUTS / job_id
    selection_path = job_dir / "selection.jpg"
    # A real fight is never refused for the frame it opens on. The picker frame
    # is tried at several moments, with OpenCV and then ffmpeg, skipping black
    # frames (core.video.selection_frame). If nothing decodes on this host -
    # an AV1 WebM, which this build of OpenCV cannot read at all - the upload
    # is still kept, and the frame picker lets the browser, which can play it,
    # choose the frame. The analysis machine converts the file before reading.
    server_decodes = await run_in_threadpool(opencv_decodes, video_path)
    try:
        chosen_index, frame = await run_in_threadpool(selection_frame, video_path, info, selection_frame_index)
    except Exception as exc:
        LOGGER.warning("upload_selection_frame_unreadable job_id=%s error=%s", job_id, type(exc).__name__)
        chosen_index, frame = None, None
    # Filmed sideways with no rotation tag: turn it upright before anything
    # reads it, so the analysis, the replay and the "left / right" words on the
    # selection page all see the people where they really are (core/orientation.py).
    orientation = {"turned_clockwise": 0, "warning": None, "sideways": False}
    if frame is not None and server_decodes:
        turn = await run_in_threadpool(needed_turn, frame, detect_people_in_frame)
        if turn:
            if await run_in_threadpool(tag_rotation, video_path, turn, _ffmpeg_exe()):
                orientation["turned_clockwise"] = turn
                info = await run_in_threadpool(get_video_info, video_path)
                try:
                    chosen_index, frame = await run_in_threadpool(
                        selection_frame, video_path, info, selection_frame_index)
                except Exception as exc:                                # noqa: BLE001
                    LOGGER.warning("upload_rotated_frame_unreadable job_id=%s error=%s", job_id, type(exc).__name__)
                    chosen_index, frame = None, None
            else:
                orientation["warning"] = SIDEWAYS_UPLOAD_WARNING
                orientation["sideways"] = True
    if frame is not None:
        # Failing to *save* a frame that decoded is this server's disk, not the
        # video, and the browser's frame would fail to save the same way.
        try:
            job_dir.mkdir(parents=True, exist_ok=True)
            if not await run_in_threadpool(cv2.imwrite, str(selection_path), frame):
                raise OSError("OpenCV could not save the fighter-selection frame")
        except Exception as exc:
            video_path.unlink(missing_ok=True)
            shutil.rmtree(job_dir, ignore_errors=True)
            LOGGER.warning("upload_selection_frame_failed job_id=%s error=%s", job_id, type(exc).__name__)
            raise HTTPException(
                422,
                "WarriorIQ could not save this video's fighter-selection frame on the server, so the upload "
                "was not kept. Nothing is wrong with your video - try the upload again in a minute.",
            ) from exc
    selection_pending = frame is None
    if selection_pending:
        LOGGER.info("upload_selection_frame_deferred_to_browser job_id=%s", job_id)
        selection_frame_index = 0
    else:
        selection_frame_index = int(chosen_index)
    selection_seconds = selection_frame_index / info.fps if info.fps > 0 else 0.0
    if not server_decodes:
        # Nothing this host could sample, so no brightness or sharpness verdict
        # is honest. The analysis measures the footage after converting it.
        quality = {"status": "unmeasured", "score": None, "notes": [
            "This file's format is converted before analysis, so its picture quality is checked then."]}

    profile_id = int(account["profile_id"]) if account else 0
    # A guest has no workspace to hold a roster, so their fight simply has no
    # fighter attached rather than a half-made one.
    chosen_fighter = None
    if account:
        if fighter_name.strip():
            # The seat count is what a coach's plan sells, so it is checked
            # here rather than described on the pricing page. An existing name
            # is not a new seat: create_fighter resolves it to the same person.
            roster = list_fighters(profile_id)
            already = next((f for f in roster if f["name"].lower() == " ".join(fighter_name.split()).lower()), None)
            if already is None:
                capacity = roster_capacity(_request_plan(request), len(roster))
                if not capacity["can_add"]:
                    video_path.unlink(missing_ok=True)
                    shutil.rmtree(OUTPUTS / job_id, ignore_errors=True)
                    raise HTTPException(
                        402,
                        f"This plan holds {capacity['limit']} "
                        f"fighter{'s' if capacity['limit'] != 1 else ''} and they are all in use. "
                        "Archive one you no longer coach, or move to a plan with more room.",
                    )
            chosen_fighter = create_fighter(profile_id, fighter_name)
        elif fighter_id.strip().isdigit():
            chosen_fighter = get_fighter(profile_id, int(fighter_id))
    create_job(
        job_id,
        {
            "video_path": str(video_path),
            "source_video_sha256": video_digest,
            "original_name": video.filename,
            "fight_type": fight_type.lower(),
            "analysis_target": analysis_target.upper(),
            "ruleset": normalize_ruleset(ruleset),
            # The selection frame's time. Kept under its old name because
            # the frame picker and older workers read it; the analysis start
            # is requested_start_seconds.
            "start_seconds": selection_seconds,
            "selection_seconds": selection_seconds,
            "requested_start_seconds": requested_start,
            # True when no frame could be decoded here; the frame picker then
            # takes it from the browser (selection_frame_image).
            "selection_pending": selection_pending,
            # Who chose the selection frame: "auto" (picked here from motion,
            # nobody has confirmed two fighters are in it), "requested" (the
            # uploader asked for a start time), later "auto_pair", "chosen" or
            # "recheck" (_seek_selection_frame). The selection page says which,
            # so the frame-choice step is never skipped without a word.
            "selection_source": "requested" if requested_start > 0 else "auto",
            "server_decodes": bool(server_decodes),
            "end_seconds": end,
            "round_count": count,
            "round_duration_seconds": (
                float(round_duration_seconds) if round_duration_seconds > 0 else float(info.duration)
            ),
            "break_duration_seconds": float(break_duration_seconds),
            "selected_rounds": _parse_rounds(selected_rounds, count),
            "video_width": info.width,
            "video_height": info.height,
            # Quarter turns applied to a sideways upload, and the warning when
            # one was needed but could not be applied.
            "orientation": orientation,
            "video_duration": info.duration,
            "selection_frame": selection_frame_index,
            "profile_id": profile_id,
            "account_id": int(account["id"]) if account else None,
            "usage_reserved": True,
            "persist_result": bool(account),
            "owner_key": _owner_key(request),
            "quality": quality,
            "upload_scan_status": scan["status"],
            "openai_identity_recovery": bool(openai_identity_recovery),
            "external_ai_opted_in": bool(openai_identity_recovery),
            # Never for footage with minors in it, whatever was ticked.
            "training_consent": may_train,
            "fighter_id": chosen_fighter["id"] if chosen_fighter else None,
            "event_name": clean_fight_name(event_name),
            "opponent_name": clean_fight_name(opponent_name),
        },
    )
    acceptance_owner = {"profile_id": int(account["profile_id"])} if account else {"guest_id": request.state.guest_id}
    record_legal_acceptance(
        "fight_video_upload_permission", SETTINGS.policy_version,
        resource_id=job_id,
        metadata={
            # What was actually submitted, not a literal. The guard above means
            # these are both true by the time we get here, but a consent record
            # that hardcodes the answer stops being evidence of consent.
            "rights_confirmed": bool(rights_confirmed),
            "people_permissions_confirmed": bool(people_permissions_confirmed),
            "minor_permission_status": minor_permission_status,
            "ruleset": normalize_ruleset(ruleset),
            "external_ai_enabled": bool(openai_identity_recovery),
            "private_by_default": True,
        },
        **acceptance_owner,
    )
    record_security_event(
        "fight_video_uploaded", account_id=int(account["id"]) if account else None,
        resource_type="fight", resource_id=job_id,
        metadata={"guest": not bool(account), "minor_permission_status": minor_permission_status},
    )
    if may_train:
        record_legal_acceptance(
            "fight_training_consent", SETTINGS.policy_version,
            resource_id=job_id,
            metadata={"purpose": "improve_strike_detection", "explicit_opt_in": True,
                      "kept_until": "the fight, its video or the account is deleted"},
            **acceptance_owner,
        )
    if openai_identity_recovery:
        record_legal_acceptance(
            "external_ai_frame_processing", SETTINGS.policy_version,
            resource_id=job_id,
            metadata={"provider": "OpenAI", "purpose": "fighter_identity_recovery",
                      "explicit_opt_in": True, "guardian_permission": bool(external_ai_guardian_permission),
                      "minor_permission_status": minor_permission_status},
            **acceptance_owner,
        )
    # Straight to the fighters: the clear moment is found on that page
    # (core/person_detect.py), not scrubbed for by hand - unless there is no
    # frame yet, in which case the browser picks one first.
    next_url = f"/frame/{job_id}" if selection_pending else f"/select/{job_id}"
    if "application/json" in request.headers.get("accept", ""):
        response = JSONResponse({"job_id": job_id, "next_url": next_url}, status_code=201)
    else:
        response = RedirectResponse(next_url, status_code=303)
    response.set_cookie(
        ACTIVE_ANALYSIS_COOKIE, job_id, max_age=60 * 60 * 24 * 30,
        httponly=True, samesite="lax", secure=_request_is_secure(request),
    )
    # Uploading a fight is an explicit choice of its sport (#43).
    try:
        uploaded_sport = sport_of(ruleset)
    except (KeyError, ValueError):
        uploaded_sport = None
    if uploaded_sport in SPORTS:
        _remember_sport(request, response, uploaded_sport)
    return response


@app.get("/frame/{job_id}", response_class=HTMLResponse)
def frame_page(request: Request, job_id: str):
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    _pin_sport_to_fight(request, _job_sport(job))
    return templates.TemplateResponse(request=request, name="frame.html", context={"request": request, "job_id": job_id, "job": job})


def _small_video(job: dict) -> dict | None:
    """The video's size, when it is below the size the analysis treats as low resolution.

    Owner, 2026-11-14: a 480x220 fight lost a fighter among the people at the
    ringside and the report came back with who-is-who unverified. Such a video
    is analysed at a larger inference size already (SETTINGS.low_resolution_edge),
    but small fighters are still harder to keep apart, and the person may have
    the original file. Said before analysing, rather than after a failed report.
    """
    width, height = int(job.get("video_width") or 0), int(job.get("video_height") or 0)
    if width <= 0 or height <= 0 or max(width, height) >= SETTINGS.low_resolution_edge:
        return None
    return {"width": width, "height": height}


@app.get("/select/{job_id}", response_class=HTMLResponse)
def select_page(request: Request, job_id: str, seconds: float | None = None):
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    if job.get("selection_pending") and not (OUTPUTS / job_id / "selection.jpg").exists():
        # No frame could be decoded on the server yet; the browser picks one.
        return RedirectResponse(f"/frame/{job_id}", status_code=303)
    # Arriving with a timestamp means the analysis asked to be told who is who,
    # and named the moment it lost track. Land on that frame rather than making
    # somebody scrub for it - they are here because we already failed once.
    if seconds is not None:
        try:
            _seek_selection_frame(job_id, job, float(seconds), source="recheck")
        except Exception:                                           # noqa: BLE001
            LOGGER.warning("recheck_seek_failed job=%s seconds=%s", job_id, seconds)
    # Which fighter gets the detailed report is a per-fight choice, made on this
    # page, and it already is one - the radio posts focus_fighter with the boxes
    # and the job stores it. What it was not doing is starting from the answer
    # the account already gave: "My identity in reports" on /profile drove the
    # progress dashboard while this page hardcoded Fighter A, so an athlete who
    # had said they were Fighter B had to say it again on every single upload
    # and silently got the wrong report whenever they forgot.
    #
    # The profile value is the DEFAULT only. Which corner somebody is in changes
    # from fight to fight, so the per-fight radio still wins and nothing here
    # writes back to the profile.
    profile_id = _profile_id(request)
    profile = get_profile(profile_id) if profile_id is not None else None
    default_focus = str((profile or {}).get("default_fighter") or "A").upper()
    if default_focus not in {"A", "B"}:
        default_focus = "A"
    # The fighter this upload was filed against on the setup page. It used to
    # vanish here, so "Who are you training?" asked about "Fighter A / B" when
    # the athlete had already said "Theodoulos" one step earlier.
    _pin_sport_to_fight(request, _job_sport(job))
    fighter = None
    if profile_id is not None and str(job.get("fighter_id") or "").isdigit():
        fighter = get_fighter(profile_id, int(job["fighter_id"]))
    return templates.TemplateResponse(
        request=request, name="select.html",
        context={"request": request, "job_id": job_id, "job": job,
                 "default_focus": default_focus,
                 "frame_source": job.get("selection_source"),
                 "frame_clock": _clock(float(job.get("selection_seconds", job.get("start_seconds")) or 0.0)),
                 "fighter_name": (fighter or {}).get("name"),
                 # The opponent's name from the upload form, so this page says
                 # "Nikos" rather than "Opponent" (walkthrough 2026-10-19).
                 "opponent_name": clean_fight_name(job.get("opponent_name")),
                 # A fresh upload (still waiting for its fighters, nothing
                 # saved) is discarded by "Upload a different video"; it used
                 # to stay pending and two of them locked uploads out with 429
                 # (QA, 2026-10-11). Re-selection on a saved fight keeps it.
                 "can_discard_upload": job.get("status") == "selecting" and not get_fight(job_id),
                 # The same file was analysed before (C6): said before analysing.
                 "duplicate_of": _same_video_elsewhere(request, job_id, job),
                 "small_video": _small_video(job),
                 "reselecting": bool(get_fight(job_id)) or seconds is not None,
                 "back_url": f"/analyze/{_job_sport(job)}" if _job_sport(job) in SPORTS else "/analyze",
                 "default_corner": job.get("fighter_a_corner") or ""})


@app.get("/selection-image/{job_id}")
def selection_image(request: Request, job_id: str):
    if not _authorized_job(request, job_id):
        raise HTTPException(404)
    path = OUTPUTS / job_id / "selection.jpg"
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/live-frame/{job_id}")
def live_frame(request: Request, job_id: str, t: float = 0.0):
    """One frame of the fight as a JPEG, for the live page on a browser that
    cannot play the upload (HEVC phone footage in Chrome). The page asks for
    the frame of the newest observation, so the skeletons drawn on it were
    measured on this exact picture."""
    # The page asks about once a second and a half while it is open.
    _enforce_rate_limit(request, "live-frame", 300, 300)
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    path = Path(job["video_path"])
    if not path.exists():
        raise HTTPException(404)
    info = get_video_info(str(path))
    seconds = max(0.0, min(float(t), max(0.0, info.duration - 0.001)))
    frame = read_frame(str(path), int(round(seconds * info.fps)))
    if frame is None:
        raise HTTPException(404)
    # Skeletons from a turned analysis are in the turned frame's pixels.
    frame = rotate_frame(frame, job.get("rotate_clockwise"))
    height, width = frame.shape[:2]
    if width > 960:
        frame = cv2.resize(frame, (960, max(1, int(round(height * 960 / width)))))
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise HTTPException(500, "Could not prepare this frame.")
    return Response(encoded.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=3600"})


SIDEWAYS_UPLOAD_WARNING = (
    "This video looks like it was filmed sideways, and WarriorIQ could not turn it. "
    "Use \"Rotate 90°\" below until the fighters stand upright, or rotate it on your phone and "
    "upload it again.")
SIDEWAYS_STILL_WARNING = (
    "The fighters still look sideways in this frame. Use \"Rotate 90°\" again until they stand "
    "upright. Until then, guard and balance will not be measured.")


def _seek_selection_frame(job_id: str, job: dict, seconds: float, source: str = "chosen") -> tuple[float, int]:
    """Point this job's selection frame at a moment in the video.

    ``source`` records who chose it: "chosen" (the person, on the frame
    picker), "recheck" (the analysis asked to be shown who is who there) or
    "auto_pair" (the automatic pick found two whole people in it).
    """
    seconds = max(0.0, min(seconds, max(0.0, float(job["video_duration"]) - 0.001)))
    info = get_video_info(job["video_path"])
    frame_number = int(round(seconds * info.fps))
    try:
        frame = read_frame(job["video_path"], frame_number)
    except Exception:                                               # noqa: BLE001
        frame = None
    if frame is None:
        # OpenCV cannot decode some formats at all (AV1 WebM); ffmpeg can.
        frame = ffmpeg_frame(job["video_path"], seconds)
    if frame is None:
        # Nothing on this host decodes it. The frame picker answers this by
        # capturing the frame in the browser (selection_frame_image).
        raise HTTPException(422, "This moment cannot be decoded on the server; your browser will capture it instead.")
    # The turn the person chose on this page: the fighters are boxed upright.
    frame = rotate_frame(frame, job.get("rotate_clockwise"))
    (OUTPUTS / job_id).mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(OUTPUTS / job_id / "selection.jpg"), frame):
        raise HTTPException(500, "Could not save the selected fighter frame.")
    # A moment somebody chose (or the analysis asked for) is never replaced by
    # the automatic pick.
    # Only who-is-who moves with it: the analysis still covers the whole video.
    update_job(job_id, {"selection_frame": frame_number, "start_seconds": seconds,
                        "selection_seconds": seconds, "auto_frame_done": True,
                        "selection_pending": False, "selection_source": source})
    return seconds, frame_number


# A browser-captured frame is one picture: a 4K PNG is under 25 MB, a JPEG far
# less. Anything bigger is not what the frame picker sends.
MAX_SELECTION_IMAGE_BYTES = 25 * 1024 * 1024


@app.post("/api/selection-frame/{job_id}/image", dependencies=[Depends(require_csrf)])
async def selection_frame_image(request: Request, job_id: str, seconds: float = 0.0):
    """Take the fighter-selection frame from the browser.

    For a file nothing on the web host can decode - an AV1 WebM, which this
    build of OpenCV cannot read and the host may have no ffmpeg for. The
    browser that plays the video captures the paused frame and sends it here,
    so the upload is kept instead of refused. The analysis machine converts
    the video itself before reading it (core.analyzer).
    """
    _enforce_rate_limit(request, "selection-frame", 90, 300)
    job = _authorized_job(request, job_id)
    if not job or "video_path" not in job:
        raise HTTPException(404)
    declared = int(request.headers.get("content-length") or 0)
    if declared > MAX_SELECTION_IMAGE_BYTES:
        raise HTTPException(413, "That frame is larger than a single picture should be.")
    body = await request.body()
    if not body or len(body) > MAX_SELECTION_IMAGE_BYTES:
        raise HTTPException(400, "No frame arrived. Pause the video on a clear moment and try again.")
    image = await run_in_threadpool(cv2.imdecode, np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "That is not a picture. Pause the video on a clear moment and try again.")
    width, height = int(job.get("video_width") or 0), int(job.get("video_height") or 0)
    got_height, got_width = image.shape[:2]
    if width > 0 and height > 0 and (got_width, got_height) != (width, height):
        # The browser reports the picture size it decoded; it must be this
        # video's shape, or the fighter boxes would land on the wrong pixels.
        if abs(got_width / max(1, got_height) - width / max(1, height)) > 0.02:
            raise HTTPException(400, "That frame is not the shape of this video.")
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    # The browser plays the file as filmed; the turn chosen here is applied.
    image = rotate_frame(image, job.get("rotate_clockwise"))
    duration = float(job.get("video_duration") or 0.0)
    seconds = max(0.0, min(float(seconds), max(0.0, duration - 0.001)))
    fps = float(get_video_info(job["video_path"]).fps or 0.0) or 30.0
    (OUTPUTS / job_id).mkdir(parents=True, exist_ok=True)
    if not await run_in_threadpool(cv2.imwrite, str(OUTPUTS / job_id / "selection.jpg"), image):
        raise HTTPException(500, "Could not save the selected fighter frame.")
    update_job(job_id, {"selection_frame": int(round(seconds * fps)), "start_seconds": seconds,
                        "selection_seconds": seconds, "auto_frame_done": True,
                        "selection_pending": False, "selection_from_browser": True,
                        "selection_source": "chosen"})
    return {"ok": True, "seconds": seconds}


_auto_frame_locks: dict[str, threading.Lock] = {}
_auto_frame_locks_guard = threading.Lock()


def _auto_pick_selection_frame(job_id: str) -> list[dict] | None:
    """Move a fresh upload's selection frame to its clearest early moment.

    Runs once per job, on the first candidate request from the selection page,
    so the upload itself never waits on it. Returns the people found in the
    chosen frame, or None when nothing was moved (no detector, no clear
    moment, or already decided).
    """
    with _auto_frame_locks_guard:
        lock = _auto_frame_locks.setdefault(job_id, threading.Lock())
    with lock:
        job = get_job(job_id)
        if not job or job.get("auto_frame_done"):
            return None
        if quarter_turn(job.get("rotate_clockwise")):
            # The automatic pick reads the file as filmed; its boxes would be
            # on the wrong pixels of a turned frame.
            update_job(job_id, {"auto_frame_done": True})
            return None
        try:
            moment = find_clear_moment(job["video_path"])
        except Exception as exc:                                    # noqa: BLE001
            LOGGER.warning("auto_frame_failed job=%s error=%s", job_id, type(exc).__name__)
            moment = None
        if moment is None:
            update_job(job_id, {"auto_frame_done": True})
            return None
        try:
            _seek_selection_frame(job_id, job, float(moment["seconds"]), source="auto_pair")
        except Exception as exc:                                    # noqa: BLE001
            LOGGER.warning("auto_frame_seek_failed job=%s error=%s", job_id, type(exc).__name__)
            update_job(job_id, {"auto_frame_done": True})
            return None
        return moment["people"]


@app.post("/api/selection-frame/{job_id}", dependencies=[Depends(require_csrf)])
def set_selection_frame(request: Request, job_id: str, payload: SelectionFramePayload):
    # Each call seeks and decodes a frame from the uploaded video. Cheap
    # once, not cheap in a loop, and it is reachable before any analysis
    # allowance is spent. Generous enough to scrub through a round.
    _enforce_rate_limit(request, "selection-frame", 90, 300)
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    seconds, frame_number = _seek_selection_frame(job_id, job, float(payload.seconds))
    return {"ok": True, "seconds": seconds, "frame": frame_number}


class RotatePayload(BaseModel):
    clockwise: int = 90


@app.post("/api/selection-frame/{job_id}/rotate", dependencies=[Depends(require_csrf)])
async def rotate_selection(request: Request, job_id: str, payload: RotatePayload):
    """Turn a sideways video a quarter at a time, before the analysis starts.

    QA, 2026-10-07: the upload said "filmed sideways, could not turn it" and
    offered nothing but uploading again. The turn is stored on the job and
    applied to every frame as it is decoded (core/video.py decoding_rotation),
    the fighter boxes are drawn on the turned frame, and whether it still
    looks sideways is checked again on that frame.
    """
    _enforce_rate_limit(request, "selection-frame", 90, 300)
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    if job.get("status") in {"queued", "running"}:
        raise HTTPException(409, "The analysis has already started, so the video can no longer be turned.")
    step = quarter_turn(payload.clockwise)
    if not step:
        raise HTTPException(400, "Turn by 90, 180 or 270 degrees.")
    path = OUTPUTS / job_id / "selection.jpg"
    frame = await run_in_threadpool(cv2.imread, str(path))
    if frame is None:
        raise HTTPException(409, "The selected frame is unavailable. Choose another frame.")
    frame = rotate_frame(frame, step)
    if not await run_in_threadpool(cv2.imwrite, str(path), frame):
        raise HTTPException(500, "Could not save the turned frame.")
    turn = quarter_turn(quarter_turn(job.get("rotate_clockwise")) + step)
    # Still sideways? Asked of the turned frame, by the check the upload used.
    still = bool(await run_in_threadpool(needed_turn, frame, detect_people_in_frame))
    orientation = dict(job.get("orientation") or {})
    orientation.update({"sideways": still, "turned_by_person": turn,
                        "warning": SIDEWAYS_STILL_WARNING if still else None})
    # Fresh boxes are drawn on the turned frame; the automatic pick reads the
    # file as filmed and is not run on a turned one.
    update_job(job_id, {"rotate_clockwise": turn, "orientation": orientation, "auto_frame_done": True})
    return {"ok": True, "rotate_clockwise": turn, "sideways": still,
            "warning": orientation["warning"]}


@app.get("/api/detect/{job_id}")
def detect_people(request: Request, job_id: str):
    """Return optional person candidates without blocking manual selection."""
    job = _authorized_job(request, job_id)
    path = OUTPUTS / job_id / "selection.jpg"
    if not job or not path.exists():
        raise HTTPException(404)
    # The light detector (core/person_detect.py: 3.8 MB, OpenCV only) is the
    # one built for the web host, so it always runs. WARRIORIQ_SELECTION_DETECTION
    # governs only the pose-model fallback further down. It used to switch both
    # off, and it is off on Render: no candidate box was ever drawn and no
    # clear moment ever found there, while the page said WarriorIQ boxes the
    # people for you (QA, 2026-09).
    moved = _auto_pick_selection_frame(job_id)
    job = get_job(job_id) or job
    frame = cv2.imread(str(path))
    if frame is None:
        raise HTTPException(500, "Could not read selection image")
    # How this frame was chosen, for the page to say so: an automatic pick is
    # only presented as a good one when two whole people were found in it.
    about_frame = {
        "frame_moved": moved is not None,
        "seconds": float(job.get("selection_seconds", job.get("start_seconds")) or 0.0),
        "frame_source": job.get("selection_source"),
    }
    people = moved if moved is not None else detect_people_in_frame(frame)
    if people is not None:
        # Small figures are crowd, not fighters, and too small to tap.
        tall = [p for p in people if p["box"][3] - p["box"][1] >= 0.10 * frame.shape[0]]
        return {
            "people": tall, "width": job["video_width"], "height": job["video_height"],
            "availability": "candidates_ready",
            "pair_found": pair_score(tall, frame.shape[0])[1] is not None, **about_frame,
        }
    if not SETTINGS.selection_detection_enabled:
        return {
            "people": [], "width": job["video_width"], "height": job["video_height"],
            "availability": "manual_only", "pair_found": False, **about_frame,
        }
    try:
        tracker = _get_pose_tracker()
        results = tracker.predict_selection(frame)
    except Exception as exc:
        LOGGER.warning("Selection candidate detection unavailable: %s", type(exc).__name__)
        return {
            "people": [], "width": job["video_width"], "height": job["video_height"],
            "availability": "manual_only", "pair_found": False, **about_frame,
        }
    boxes = []
    result = results[0]
    if result.boxes is not None:
        # Same tensor's attributes, so equal length by construction - strict
        # says so, and would complain loudly if a future ultralytics ever
        # returned them mismatched instead of quietly dropping detections.
        for box, conf in zip(
            result.boxes.xyxy.detach().cpu().numpy(),
            result.boxes.conf.detach().cpu().numpy(),
            strict=True,
        ):
            boxes.append({"box": [float(x) for x in box], "confidence": float(conf)})
    return {
        "people": boxes, "width": job["video_width"], "height": job["video_height"],
        "availability": "candidates_ready",
        "pair_found": pair_score(boxes, frame.shape[0])[1] is not None, **about_frame,
    }


def _validated_fighter_box(box: list[float], width: float, height: float, label: str,
                           frame=None) -> list[float]:
    """A drawn box, checked, and fixed where the fix cannot cost anything.

    Owner's funnel, 2026-11-29: two people picked their fighters and were
    turned away - one box poked slightly out of the picture, one was drawn
    too small. Now:
    - a box partly outside the picture is trimmed to it, when most of it is
      inside: the part outside has no pixels to analyse anyway;
    - a box too small to analyse, drawn on a person the selection frame's
      detector finds at a usable size (``frame``), becomes that person's
      whole-body box. A fighter who is really too small in the frame is
      still refused, with what to do about it: analysis quality decides.
    """
    if len(box) != 4 or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in box
    ):
        raise HTTPException(400, f"{label} needs four valid coordinates.")
    x1, y1, x2, y2 = (float(value) for value in box)
    if x2 <= x1 or y2 <= y1:
        raise HTTPException(400, f"Draw the {label} box from one corner to the opposite corner.")
    drawn_area = (x2 - x1) * (y2 - y1)
    cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(width, x2), min(height, y2)
    inside = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if inside < 0.5 * drawn_area:
        raise HTTPException(400, f"Most of the {label} box is outside the picture. Draw it around the fighter inside the video.")
    x1, y1, x2, y2 = cx1, cy1, cx2, cy2
    minimum_width = max(16.0, width * 0.025)
    minimum_height = max(32.0, height * 0.10)
    if x2 - x1 < minimum_width or y2 - y1 < minimum_height:
        snapped = _snap_to_person([x1, y1, x2, y2], frame, width, height, minimum_width, minimum_height)
        if snapped is None:
            raise HTTPException(400, (
                f"The {label} box is too small to analyse. Draw it from head to feet around the whole fighter; "
                "if they are this small in the picture, pick a moment where they are closer to the camera."))
        return snapped
    return [x1, y1, x2, y2]


def _snap_to_person(box: list[float], frame, width: float, height: float,
                    minimum_width: float, minimum_height: float) -> list[float] | None:
    """The whole-body box of the detected person a too-small drawn box sits on, if big enough."""
    if frame is None or width <= 0 or height <= 0:
        return None
    frame_height, frame_width = frame.shape[:2]
    # Only on the same picture the box was drawn on (a turned video's saved
    # frame may not be turned): same shape, or nothing is guessed.
    if abs(frame_width / max(1, frame_height) - width / height) > 0.02:
        return None
    people = detect_people_in_frame(frame, min_confidence=CANDIDATE_CONFIDENCE, limit=50)
    if not people:
        return None
    sx, sy = frame_width / width, frame_height / height
    drawn = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
    drawn_area = max(1.0, (drawn[2] - drawn[0]) * (drawn[3] - drawn[1]))
    best, best_share = None, 0.0
    for person in people:
        p = person["box"]
        inter = (max(0.0, min(p[2], drawn[2]) - max(p[0], drawn[0]))
                 * max(0.0, min(p[3], drawn[3]) - max(p[1], drawn[1])))
        share = inter / drawn_area
        if share > best_share:
            best, best_share = p, share
    if best is None or best_share < 0.6:
        return None
    snapped = [max(0.0, best[0] / sx), max(0.0, best[1] / sy), min(width, best[2] / sx), min(height, best[3] / sy)]
    if snapped[2] - snapped[0] < minimum_width or snapped[3] - snapped[1] < minimum_height:
        return None
    return snapped


def _person_inside(person: list[float], drawn: list[float]) -> bool:
    """Whether a detected person is what a drawn box is around.

    Most of the person has to be inside the box, and they have to fill a fair
    part of it: a box drawn around a punch bag beside its holder, or around a
    blank title card with a small figure in a corner, is not a box around a
    fighter.
    """
    inter = (max(0.0, min(person[2], drawn[2]) - max(person[0], drawn[0]))
             * max(0.0, min(person[3], drawn[3]) - max(person[1], drawn[1])))
    person_area = max(1.0, (person[2] - person[0]) * (person[3] - person[1]))
    drawn_area = max(1.0, (drawn[2] - drawn[0]) * (drawn[3] - drawn[1]))
    return inter / person_area >= 0.5 and inter / drawn_area >= 0.2


# How sure the selection-page detector must be that a person is inside a box
# the user drew themselves. Lower than the bar for the boxes it offers
# (core.person_detect.MIN_CONFIDENCE, 0.35): on 2026-10-11 a fighter in a
# small, blurry WAKO hall video scored 0.30, was not offered and then had his
# own box refused, with no way to start the analysis. Measured on 400 frames
# of the Combat Sports Dataset gym videos: at 0.35 the detector found 84% of
# the people labelled there and accepted 8% of boxes drawn around a punch bag
# alone; at 0.20, 95% and 25%. A bag that gets through is still refused by
# the analysis's own seed check (core.report.identity_failure, "could not
# find ... where the box was drawn"); a real fighter refused here cannot be
# analysed at all.
DRAWN_BOX_CONFIDENCE = 0.20


def _boxes_without_a_person(frame, boxes: dict[str, list[float]], width: float, height: float) -> list[str]:
    """The labels of drawn boxes that hold no detected person.

    QA, 2026-10-04: a punch bag and a blank title card were both accepted as
    fighters. Checked on the selection frame with the same light detector the
    page uses to offer candidates (core/person_detect.py). When that detector
    cannot run, nothing can be checked here and nothing is refused; the
    analysis's own seed check still stops a box with nobody in it from being
    followed as a fighter.
    """
    if frame is None:
        return []
    people = detect_people_in_frame(frame, min_confidence=DRAWN_BOX_CONFIDENCE, limit=50)
    if people is None:
        LOGGER.info("selection_person_check_unavailable")
        return []
    scale_x = frame.shape[1] / max(1.0, float(width))
    scale_y = frame.shape[0] / max(1.0, float(height))
    missing = []
    for label, box in boxes.items():
        scaled = [box[0] * scale_x, box[1] * scale_y, box[2] * scale_x, box[3] * scale_y]
        if not any(_person_inside(person["box"], scaled) for person in people):
            missing.append(label)
    return missing


# The bar the selection page's own candidates use (core.person_detect
# MIN_CONFIDENCE). A box accepted only between DRAWN_BOX_CONFIDENCE and this is
# one the light detector barely saw a person in - and the analysis, with a
# different model, may not find anybody there at all: QA 2026-10-11 saw boxes
# drawn on both fighters of a clip whose analysis then said "nobody was in
# shot". The page says so before Start rather than the report after.
CANDIDATE_CONFIDENCE = 0.35


def _faint_boxes(frame, boxes: dict[str, list[float]], width: float, height: float) -> dict[str, float]:
    """Boxes whose best person is under CANDIDATE_CONFIDENCE: label -> that confidence."""
    if frame is None:
        return {}
    people = detect_people_in_frame(frame, min_confidence=DRAWN_BOX_CONFIDENCE, limit=50)
    if people is None:
        return {}
    scale_x = frame.shape[1] / max(1.0, float(width))
    scale_y = frame.shape[0] / max(1.0, float(height))
    faint = {}
    for label, box in boxes.items():
        scaled = [box[0] * scale_x, box[1] * scale_y, box[2] * scale_x, box[3] * scale_y]
        best = max((float(p.get("confidence") or 0.0) for p in people if _person_inside(p["box"], scaled)),
                   default=0.0)
        if best < CANDIDATE_CONFIDENCE:
            faint[label] = round(best, 2)
    return faint


_WORKER_PROGRESS_FIELDS = {
    "percent", "message", "stage", "elapsed_seconds", "eta_seconds",
    "processed_video_seconds", "video_duration_seconds", "fighter_a_confidence",
    "fighter_b_confidence", "current_round", "quality_mode", "live_event_mode",
    "live_events", "provisional_stats", "latest_observation",
    "stage_fraction", "tracked_video_seconds", "eta_scope", "crossing_questions",
}
_WORKER_ARCHIVE_FILES = {"report.json", "tracking.jsonl", "events.json"}
_WORKER_REPORT_KEYS = {
    "video", "setup", "performance", "tracking", "classifier", "metrics",
    "scorecard", "coaching", "training_plan", "integrity", "statistics",
}


def _require_remote_worker(request: Request) -> None:
    if SETTINGS.analysis_worker_mode != "remote" or not SETTINGS.worker_token:
        raise HTTPException(503, "Remote analysis workers are not configured.")
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token, SETTINGS.worker_token):
        raise HTTPException(401, "Worker authentication failed.", headers={"WWW-Authenticate": "Bearer"})


def _validated_worker_id(value: str) -> str:
    worker_id = str(value or "").strip()
    if not 3 <= len(worker_id) <= 128 or any(
        not (character.isalnum() or character in "-_.") for character in worker_id
    ):
        raise HTTPException(400, "Invalid worker identity.")
    return worker_id


def _owned_worker_job(job_id: str, worker_id: str, analysis_run_id: str) -> dict:
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Analysis job not found.")
    if (
        job.get("status") != "running"
        or job.get("worker_id") != worker_id
        or job.get("analysis_run_id") != analysis_run_id
    ):
        raise HTTPException(409, "This worker no longer owns the analysis generation.")
    return job


def _remote_job_payload(job_id: str, job: dict) -> dict:
    return {
        "job_id": job_id,
        "analysis_run_id": str(job.get("analysis_run_id") or ""),
        "video_extension": Path(str(job.get("video_path") or "fight.mp4")).suffix.lower() or ".mp4",
        "fighter_a_box": list(job["fighter_a_box"]),
        "fighter_b_box": list(job.get("fighter_b_box") or []),
        "solo": bool(job.get("solo")),
        "analysis_target": "A" if job.get("solo") else "BOTH",
        "focus_fighter": job.get("focus_fighter") or "A",
        "fight_type": job["fight_type"],
        "ruleset": job["ruleset"],
        # A worker that predates requested_start_seconds reads start_seconds as
        # where to start; such a worker is now refused at claim time (see
        # remote_worker_claim), so this only keeps the payload readable. A
        # current one analyses from requested_start and seeds identity at
        # selection_seconds.
        "start_seconds": float(job.get("selection_seconds", job.get("start_seconds", 0.0)) or 0.0),
        "selection_seconds": float(job.get("selection_seconds", job.get("start_seconds", 0.0)) or 0.0),
        "requested_start_seconds": float(job.get("requested_start_seconds", 0.0) or 0.0),
        "end_seconds": job.get("end_seconds"),
        "round_count": int(job.get("round_count", 1)),
        "round_duration_seconds": float(job.get("round_duration_seconds", 120.0)),
        "break_duration_seconds": float(job.get("break_duration_seconds", 60.0)),
        "selected_rounds": job.get("selected_rounds"),
        "openai_identity_recovery": bool(job.get("openai_identity_recovery") and job.get("external_ai_opted_in")),
        "external_ai_opted_in": bool(job.get("external_ai_opted_in")),
        # The person's "tap your fighter" answers (core/crossings.py).
        "identity_anchors": list(job.get("identity_anchors") or []),
        # The turn the boxes were drawn under, and whether it is still sideways.
        "rotate_clockwise": quarter_turn(job.get("rotate_clockwise")),
        "sideways": _job_still_sideways(job),
    }


def _prepare_worker_archive(archive_path: Path, job_dir: Path, analysis_run_id: str) -> tuple[dict, dict[str, Path]]:
    staged: dict[str, Path] = {}
    try:
        with zipfile.ZipFile(archive_path) as bundle:
            files = [info for info in bundle.infolist() if not info.is_dir()]
            names = [info.filename for info in files]
            if len(names) != len(set(names)) or set(names) - _WORKER_ARCHIVE_FILES:
                raise ValueError("The worker archive contains unsupported files.")
            if not {"report.json", "tracking.jsonl"}.issubset(names):
                raise ValueError("The worker archive is missing the report or skeleton tracking data.")
            if sum(info.file_size for info in files) > SETTINGS.worker_artifact_max_bytes:
                raise ValueError("The worker archive expands beyond the configured safety limit.")
            report = json.loads(bundle.read("report.json"))
            if not isinstance(report, dict) or not _WORKER_REPORT_KEYS.issubset(report):
                raise ValueError("The worker report is incomplete.")
            for name in ("tracking.jsonl", "events.json"):
                if name not in names:
                    continue
                destination = job_dir / f"{name}.{analysis_run_id}.worker"
                with bundle.open(name) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                staged[name] = destination
        return report, staged
    except Exception:
        for path in staged.values():
            path.unlink(missing_ok=True)
        raise


def _save_remote_fight(job_id: str, job: dict, report: dict) -> None:
    persist_completed_job(job_id, str(job.get("analysis_run_id") or ""))
    _email_analysis_outcome(job_id, job, ready=True)


# Tell the person when their analysis is done (owner, 2026-11-22). The
# analysis runs on the owner's own computer, so a fight can wait - once for
# 46 hours - and nobody waits on a page that long. One email per analysis,
# ready or failed, sent off the request (a slow mail server must not hold up
# the worker's upload). Tests switch the thread off.
_EMAIL_IN_BACKGROUND = True


def _job_account_id(job: dict | None) -> int | None:
    owner = str((job or {}).get("owner_key") or "")
    if owner.startswith("account:") and owner.split(":", 1)[1].isdigit():
        return int(owner.split(":", 1)[1])
    account_id = (job or {}).get("account_id")
    return int(account_id) if str(account_id or "").isdigit() else None


def _email_analysis_outcome(job_id: str, job: dict | None, ready: bool) -> None:
    account_id = _job_account_id(job)
    if account_id is None:
        return
    event = "report_ready_emailed" if ready else "analysis_failed_emailed"

    def send() -> None:
        try:
            if has_security_event_for(event, job_id):
                return
            account = get_account(account_id) or {}
            if not account.get("email") or account.get("account_status", "active") != "active":
                return
            # Only to an address its owner has confirmed: an unconfirmed one may
            # be mistyped, or someone else's.
            if SETTINGS.require_email_verification and not account.get("email_verified_at"):
                return
            base = SETTINGS.public_base_url or "https://warrioriq.eu"
            if ready:
                subject = "Your WarriorIQ fight report is ready"
                body = (f"Your fight has been analysed. Open your report:\n\n{base}/result/{job_id}\n\n"
                        "It is private to your account.")
                # The quick check is how accuracy is measured now (owner, 2026-11-24:
                # no hand labelling), so the email says it is there. Never to an
                # under-18 account, who is not asked (_may_check_strikes).
                if not social.is_minor_account(account):
                    # Worded as the privacy policy has it (version 2026-11-25).
                    body += ("\n\nYour report may ask about a few strikes it counted, one tap each. "
                             "Your answers show how accurate WarriorIQ's strike counts are, and help it count better.")
            else:
                subject = "WarriorIQ could not finish analysing your fight"
                body = ("The analysis of your fight stopped before it finished, and it has not used up any of "
                        f"your analyses. Open your fight library to see what went wrong and try again:\n\n"
                        f"{base}/history")
            delivered = send_transactional_email(account["email"], subject, body)
            record_security_event(event, account_id=account_id, resource_type="fight", resource_id=job_id,
                                  metadata={"email_delivery": "sent" if delivered else "unavailable"})
        except Exception:                                               # noqa: BLE001 - never costs the result
            LOGGER.exception("analysis_outcome_email_failed job_id=%s", job_id)

    if _EMAIL_IN_BACKGROUND:
        threading.Thread(target=send, name="warrioriq-outcome-email", daemon=True).start()
    else:
        send()


@app.post("/api/worker/heartbeat", dependencies=[Depends(_require_remote_worker)])
def remote_worker_heartbeat(request: Request, payload: WorkerIdentityPayload):
    _require_remote_worker(request)
    worker_id = _validated_worker_id(payload.worker_id)
    record_worker_heartbeat(worker_id)
    return {"ok": True}


@app.post("/api/worker/claim", dependencies=[Depends(_require_remote_worker)])
def remote_worker_claim(request: Request, payload: WorkerIdentityPayload):
    _require_remote_worker(request)
    worker_id = _validated_worker_id(payload.worker_id)
    record_worker_heartbeat(worker_id)
    worker_alerts.note_worker_connected(outputs=OUTPUTS, recipients=SETTINGS.admin_emails,
                                        send=send_transactional_email)
    if payload.analysis_version is None or payload.analysis_version < ANALYSIS_VERSION:
        # QA, 2026-10-04: a GPU worker deployed from an older checkout kept
        # analysing from the fighter-selection frame for days after the web
        # app had the fix, and its reports said "Analysis complete". A worker
        # older than this server gets no work; the fight stays queued for one
        # that is current, and the log says exactly what to redeploy.
        LOGGER.error(
            "worker_outdated worker_id=%s analysis_version=%s required=%s - redeploy the worker "
            "(run deploy/update-worker.ps1 on the GPU worker PC to bring it to the current code)",
            worker_id, payload.analysis_version, ANALYSIS_VERSION)
        record_worker_refusal(worker_id, "worker_outdated")
        worker_alerts.note_version_mismatch(outputs=OUTPUTS, recipients=SETTINGS.admin_emails,
                                            send=send_transactional_email, worker_id=worker_id,
                                            reason="worker_outdated")
        return {"job": None, "refused": "worker_outdated", "required_analysis_version": ANALYSIS_VERSION}
    differences = code_differences(payload.analysis_files) if payload.analysis_files else None
    # Files only the worker has are strays left in its folder: code that is the
    # same as this web app's never imports them, so they are no reason to refuse.
    same_code = (payload.analysis_fingerprint == analysis_fingerprint()
                 or (differences is not None and not differences["changed"]
                     and not differences["missing_on_worker"]))
    if not same_code:
        # Same version number, different code: the check above cannot see it,
        # and a worker run from a stale copy produced reports for days that way
        # (2026-10-13). The fight stays queued until both run the same code.
        LOGGER.error(
            "worker_code_differs worker_id=%s worker_fingerprint=%s web_fingerprint=%s differences=%s - update "
            "the worker and the website to the same commit", worker_id, payload.analysis_fingerprint,
            analysis_fingerprint(), differences)
        record_worker_refusal(worker_id, "worker_code_differs")
        worker_alerts.note_version_mismatch(outputs=OUTPUTS, recipients=SETTINGS.admin_emails,
                                            send=send_transactional_email, worker_id=worker_id,
                                            reason="worker_code_differs")
        return {"job": None, "refused": "worker_code_differs",
                "required_analysis_version": ANALYSIS_VERSION, "required_fingerprint": analysis_fingerprint(),
                "differences": differences}
    clear_worker_refusal()
    worker_alerts.clear_version_mismatch(OUTPUTS)
    claimed = claim_next_job(worker_id)
    if not claimed:
        return {"job": None}
    job_id, job = claimed
    record_worker_heartbeat(worker_id, job_id)
    return {"job": _remote_job_payload(job_id, job)}


@app.get("/api/worker/analysis-code", dependencies=[Depends(_require_remote_worker)])
def remote_worker_analysis_code(request: Request):
    """This web app's core/*.py, for a worker it refuses for running other code.

    2026-10-19: every website deploy that touched core/ paused all analyses
    until someone ran update-worker on the GPU PC, and the PC was often updated
    from a different commit or not at all. The worker now fetches exactly the
    code it is compared against (worker.py _sync_analysis_code), so the two
    cannot stay apart. Only the worker token can read it.
    """
    _require_remote_worker(request)
    root = Path(__file__).resolve().parents[1]
    core = root / "core"
    payload = {"analysis_version": ANALYSIS_VERSION, "fingerprint": analysis_fingerprint(),
               "files": {path.name: path.read_text(encoding="utf-8") for path in sorted(core.glob("*.py"))}}
    # worker.py too (2026-10-26): only core/ was sent, so the owner's PC ran
    # a worker.py from a week before, whose progress reports waited on the
    # website - 26 minutes of one 29-minute analysis.
    worker_file = root / "worker.py"
    if worker_file.is_file():
        text = worker_file.read_text(encoding="utf-8")
        payload["worker"] = {"text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return payload


@app.get("/api/worker/jobs/{job_id}/video", dependencies=[Depends(_require_remote_worker)])
def remote_worker_video(request: Request, job_id: str, worker_id: str, analysis_run_id: str):
    _require_remote_worker(request)
    worker_id = _validated_worker_id(worker_id)
    job = _owned_worker_job(job_id, worker_id, analysis_run_id)
    video_path = Path(str(job.get("video_path") or ""))
    if not video_path.is_file() or video_path.parent.resolve() != UPLOADS.resolve():
        raise HTTPException(404, "Fight video not found.")
    record_worker_heartbeat(worker_id, job_id)
    return FileResponse(video_path, filename=f"{job_id}{video_path.suffix.lower()}", media_type="video/mp4")


@app.post("/api/worker/dataset/backfill", dependencies=[Depends(_require_remote_worker)])
def remote_worker_dataset_backfill(request: Request):
    """Write the pose windows for labels that were saved without one.

    The label endpoint only exports a training sequence when the owning profile
    has allow_model_training switched on, which is off by default and correct -
    nobody's fights should train a model unasked. The cost is that turning it on
    afterwards leaves earlier labels as verdicts with no data attached, and a
    labelling session is thirty minutes of someone's evening.

    This regenerates them from the tracking file the worker uploaded, for
    annotations whose owner has since consented. It can only fill gaps: a label
    with a sequence already is left alone, and a fight whose tracking file has
    aged out simply cannot be recovered and is reported as skipped.
    """
    _require_remote_worker(request)

    filled = skipped_no_consent = skipped_no_tracking = already = 0
    for annotation in list_annotations():
        if is_strike_check(annotation) or is_down_check(annotation) or is_guard_check(annotation):
            continue      # one-tap answers, not a technique: never a training label
        if annotation.get("sequence_path"):
            already += 1
            continue
        job_id = annotation["job_id"]
        fight = get_fight(job_id)
        profile = get_profile(int(fight["profile_id"])) if fight else None
        if not profile or not profile.get("allow_model_training"):
            skipped_no_consent += 1
            continue
        corrected = annotation.get("corrected") or {}
        directory = completed_artifact_directory(job_id)
        if directory is None:
            skipped_no_tracking += 1
            continue
        path = export_sequence(
            job_id, int(annotation["id"]), corrected, float(annotation["event_time"]),
            tracking_path=directory / "tracking.jsonl",
            source_fight_id=(get_job(job_id) or {}).get("source_video_sha256"),
        )
        if path:
            set_annotation_sequence(int(annotation["id"]), path)
            filled += 1
        else:
            skipped_no_tracking += 1

    return {
        "filled": filled,
        "already_had_sequences": already,
        "skipped_without_consent": skipped_no_consent,
        "skipped_tracking_missing": skipped_no_tracking,
    }


@app.get("/api/worker/dataset", dependencies=[Depends(_require_remote_worker)])
def remote_worker_dataset(request: Request):
    """Hand the labelled training set to the machine that does the training.

    Labels are made in the browser and land on the web server; the model is
    trained on the GPU box. Nothing connected the two, so a labelling session
    was stranded server-side with no way to reach the trainer short of a file
    manager this host does not provide.

    Worker token, not a login: the puller runs on the same machine as the
    worker and already holds it, and it keeps a training corpus off a
    cookie-authenticated path.
    """
    _require_remote_worker(request)
    folder = DATASET / "sequences"
    files = sorted(folder.glob("*.npz")) if folder.exists() else []
    if not files:
        raise HTTPException(404, "No labelled sequences have been recorded yet.")

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in files:
            bundle.write(path, arcname=path.name)
    payload = buffer.getvalue()
    return Response(
        content=payload,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="warrioriq-dataset.zip"',
            "X-WarriorIQ-Sequence-Count": str(len(files)),
        },
    )


@app.get("/api/worker/quick-check-training", dependencies=[Depends(_require_remote_worker)])
def remote_worker_quick_check_training(request: Request):
    """Quick-check answers that may train strike counting, for the training machine (2026-11-25).

    Worker token only. Each answer comes with both fighters' boxes and
    keypoints within a second of the moment, never the video, and only where
    app/quick_check_training.py allows it: given under policy version
    2026-11-25 or later, not an under-18 account, not turned off in Settings.
    """
    _require_remote_worker(request)
    from app import quick_check_training

    return {"since": quick_check_training.TRAINING_SINCE, "answers": quick_check_training.training_rows(OUTPUTS)}


@app.get("/api/worker/consented", dependencies=[Depends(_require_remote_worker)])
def remote_worker_consented(request: Request):
    """The fights their owners shared to improve the analysis, for the training machine.

    Worker token only, like the labelled dataset above. Lists what is kept;
    each file comes from the route below.
    """
    _require_remote_worker(request)
    return {"fights": training_consent.kept()}


@app.get("/api/worker/consented/{job_id}/{name}", dependencies=[Depends(_require_remote_worker)])
def remote_worker_consented_file(request: Request, job_id: str, name: str):
    _require_remote_worker(request)
    path = training_consent.kept_file(job_id, name)
    if path is None:
        raise HTTPException(404)
    return FileResponse(path, filename=f"{job_id}-{name}")


@app.post("/api/worker/jobs/{job_id}/progress", dependencies=[Depends(_require_remote_worker)])
def remote_worker_progress(request: Request, job_id: str, payload: WorkerProgressPayload):
    _require_remote_worker(request)
    worker_id = _validated_worker_id(payload.worker_id)
    _owned_worker_job(job_id, worker_id, payload.analysis_run_id)
    if len(json.dumps(payload.patch, separators=(",", ":"))) > 2 * 1024 * 1024:
        raise HTTPException(413, "Worker progress payload is too large.")
    patch = {key: value for key, value in payload.patch.items() if key in _WORKER_PROGRESS_FIELDS}
    if "percent" in patch:
        patch["percent"] = max(0.0, min(99.9, float(patch["percent"])))
    if not update_job_for_worker(job_id, worker_id, payload.analysis_run_id, patch):
        raise HTTPException(409, "This worker no longer owns the analysis generation.")
    record_worker_heartbeat(worker_id, job_id)
    return {"ok": True}


@app.post("/api/worker/jobs/{job_id}/complete", status_code=201, dependencies=[Depends(_require_remote_worker)])
async def remote_worker_complete(
    request: Request,
    job_id: str,
    archive: UploadFile = File(...),
    worker_id: str = Form(...),
    analysis_run_id: str = Form(...),
):
    _require_remote_worker(request)
    worker_id = _validated_worker_id(worker_id)
    existing = get_job(job_id)
    if (
        existing
        and existing.get("status") == "complete"
        and existing.get("worker_id") == worker_id
        and existing.get("analysis_run_id") == analysis_run_id
        and completed_artifact_directory(job_id, existing) is not None
        and (completed_artifact_directory(job_id, existing) / "report.json").is_file()
    ):
        # A worker may retry after the web server committed the result but the
        # success response was lost. Treat that exact generation as complete;
        # never re-run it or turn a successful analysis into an error.
        persist_completed_job(job_id, analysis_run_id)
        record_worker_heartbeat(worker_id)
        return {"ok": True, "job_id": job_id, "already_complete": True}
    job = _owned_worker_job(job_id, worker_id, analysis_run_id)
    job_dir = OUTPUTS / job_id
    archive_path = job_dir / f"worker-result.{analysis_run_id}.zip"
    try:
        await run_in_threadpool(
            _save_upload_limited, archive, archive_path, SETTINGS.worker_artifact_max_bytes,
        )
        try:
            report, staged = await run_in_threadpool(
                _prepare_worker_archive, archive_path, job_dir, analysis_run_id,
            )
        except (OSError, ValueError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
            raise HTTPException(400, str(exc) or "Invalid worker artifact archive.") from exc
        build = result_check(report)
        if build["outdated"]:
            # Claimed before this server was deployed, by a worker that has not
            # been. Its report may cover less of the video than this code
            # promises, so it is not stored; the run's lease lapses and a
            # current worker analyses the fight again.
            LOGGER.error("worker_result_outdated job_id=%s worker_id=%s analysis_version=%s required=%s",
                         job_id, worker_id, build["analysis_version"], ANALYSIS_VERSION)
            raise HTTPException(409, "This result came from an outdated analysis worker and was not stored.")
        if not finalize_job_from_worker(job_id, worker_id, analysis_run_id, report, staged):
            for path in staged.values():
                path.unlink(missing_ok=True)
            raise HTTPException(409, "This worker no longer owns the analysis generation.")
        try:
            _save_remote_fight(job_id, job, report)
        except Exception as exc:
            LOGGER.exception("remote_worker_fight_persist_failed job_id=%s", job_id, exc_info=exc)
        record_worker_heartbeat(worker_id)
        record_security_event(
            "remote_analysis_completed", account_id=job.get("account_id"),
            resource_type="fight", resource_id=job_id,
        )
        return {"ok": True, "job_id": job_id}
    finally:
        archive_path.unlink(missing_ok=True)


MAX_AUTO_RETRIES = 1
NO_RETRY_FAILURES = frozenset({"UnreadableVideo", "SeedCheckFailed"})


@app.post("/api/worker/jobs/{job_id}/failed", dependencies=[Depends(_require_remote_worker)])
def remote_worker_failed(request: Request, job_id: str, payload: WorkerFailurePayload):
    _require_remote_worker(request)
    worker_id = _validated_worker_id(payload.worker_id)
    job = _owned_worker_job(job_id, worker_id, payload.analysis_run_id)
    error_code = str(payload.error_code or "analysis_failed")[:80]
    # One automatic second try (owner's funnel, 2026-12-05: an analysis that
    # failed on the PC was never retried, and that person got no report).
    # Not for a failure that would only happen again: a video the PC cannot
    # decode, or boxes with nobody in them.
    if error_code not in NO_RETRY_FAILURES and int(job.get("auto_retries") or 0) < MAX_AUTO_RETRIES:
        retried = requeue_failed_run(job_id, worker_id, payload.analysis_run_id, {
            "auto_retries": int(job.get("auto_retries") or 0) + 1,
            "last_failure_code": error_code,
            "message": "The analysis hit a problem on our side, so it is starting again by itself. "
                       "Nothing for you to do.",
            "wake_requested_at_epoch": None,
        })
        if retried:
            record_worker_heartbeat(worker_id)
            LOGGER.warning("analysis_auto_retry job=%s code=%s", job_id, error_code)
            return {"ok": True, "retried": True}
    if job.get("usage_reserved") and job.get("account_id"):
        release_analysis(int(job["account_id"]), job_id)
        update_job(job_id, {"usage_reserved": False})
    if not update_job_for_worker(job_id, worker_id, payload.analysis_run_id, {
        "status": "error",
        "message": _worker_failure_message(payload.error_code),
        "worker_lease_expires_epoch": None,
        "worker_error_code": str(payload.error_code or "analysis_failed")[:80],
    }, renew_lease=False):
        raise HTTPException(409, "This worker no longer owns the analysis generation.")
    record_worker_heartbeat(worker_id)
    _journey_failed(job, str(payload.error_code or "analysis_failed")[:80], job_id)
    return {"ok": True}


@app.post("/api/pair-check/{job_id}", dependencies=[Depends(require_csrf)])
def pair_check(request: Request, job_id: str, payload: PairCheckPayload):
    """Do the two boxed fighters look alike? Asked as soon as both are drawn.

    The same comparison /api/start makes, moved to the moment it can still
    change anything. It used to be answered only after Start, as a toast on
    the way to the progress page - so two fighters in the same kit were found
    out two or three minutes later, when the report withheld everything. Here
    the person who can pick a better frame is still looking at this one.
    """
    _enforce_rate_limit(request, "pair-check", 60, 600)
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    chosen_frame = cv2.imread(str(OUTPUTS / job_id / "selection.jpg"))
    if chosen_frame is None:
        return {"checked": False}
    height, width = chosen_frame.shape[:2]
    fighter_a_box = _validated_fighter_box(payload.fighter_a_box, width, height, "Fighter A", chosen_frame)
    fighter_b_box = _validated_fighter_box(payload.fighter_b_box, width, height, "Fighter B", chosen_frame)
    faint = _faint_boxes(chosen_frame, {"A": fighter_a_box, "B": fighter_b_box}, width, height)
    faint_message = None
    if faint:
        who = " and ".join(f"Fighter {label}" for label in sorted(faint))
        faint_message = (f"WarriorIQ can barely make out a person in the {who} box on this picture. "
                         "The analysis uses a stronger check and may not find them at all, which would "
                         "leave the report empty. A moment where the fighters are bigger, sharper and "
                         "better lit is much more likely to work.")
    # Asked here too, not only after Start: a box on the referee has to be
    # caught while the person who drew it is still looking at the frame.
    on_official = _seed_official_warning(chosen_frame, fighter_a_box, fighter_b_box)
    official = {"official": on_official["fighters"], "official_message": on_official["message"]} if on_official else {}
    kit = kit_similarity(chosen_frame, fighter_a_box, fighter_b_box)
    if kit is None:
        return {"checked": bool(faint) or bool(official), "looks_alike": False, **official,
                **({"faint": sorted(faint), "faint_message": faint_message} if faint else {})}
    alike = kit["similarity"]
    looks_alike = float(alike) >= SETTINGS.max_kit_similarity
    return {
        **official,
        **({"faint": sorted(faint), "faint_message": faint_message} if faint else {}),
        "checked": True,
        "similarity": round(float(alike), 3),
        "looks_alike": looks_alike,
        "cause": kit_alike_reason(kit) if looks_alike else None,
        **({"message": _looks_alike_message(float(alike), kit)} if looks_alike else {}),
    }


@app.post("/api/start/{job_id}", dependencies=[Depends(require_csrf)])
def start(request: Request, job_id: str, payload: StartPayload):
    _enforce_rate_limit(request, "analysis-start", 12, 600)
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    if job.get("status") in {"queued", "running"}:
        return _analysis_started_response(request, job_id)
    capacity = _require_analysis_capacity()
    video_width = float(job.get("video_width") or 0)
    video_height = float(job.get("video_height") or 0)
    if quarter_turn(job.get("rotate_clockwise")) in (90, 270):
        # The boxes were drawn on the turned frame.
        video_width, video_height = video_height, video_width
    if video_width <= 0 or video_height <= 0:
        selection = cv2.imread(str(OUTPUTS / job_id / "selection.jpg"))
        if selection is None:
            raise HTTPException(409, "The selected frame is unavailable. Choose another frame.")
        video_height, video_width = selection.shape[:2]
    selection_frame = cv2.imread(str(OUTPUTS / job_id / "selection.jpg"))
    fighter_a_box = _validated_fighter_box(payload.fighter_a_box, video_width, video_height, "Fighter A",
                                           selection_frame)
    job = _apply_trim(job_id, job, payload.trim_start_seconds, payload.trim_end_seconds)
    if payload.solo:
        return _start_solo(request, job_id, job, fighter_a_box, video_width, video_height, capacity,
                           confirm_person_in_box=payload.confirm_person_in_box)
    if payload.fighter_b_box is None:
        raise HTTPException(400, "Draw a box around Fighter B too, or choose a solo session for a video of one person.")
    fighter_b_box = _validated_fighter_box(payload.fighter_b_box, video_width, video_height, "Fighter B",
                                           selection_frame)
    # Two close fighters overlap; only two boxes that are nearly the same box
    # are refused, and never a box drawn by hand (core/selection_check.py).
    overlap = pair_verdict(fighter_a_box, fighter_b_box, a_drawn=payload.fighter_a_drawn,
                           b_drawn=payload.fighter_b_drawn, both_detected=payload.both_detected)
    if overlap["verdict"] == "block":
        raise HTTPException(400, overlap["message"])

    # Asked here, on one frame, in a few milliseconds - because it decides
    # whether anything the analysis says afterwards about *which* fighter did
    # what can be believed, and because this is the last moment the person who
    # can actually answer it is still looking at the screen.
    chosen_frame = cv2.imread(str(OUTPUTS / job_id / "selection.jpg"))
    empty = _boxes_without_a_person(
        chosen_frame, {"Fighter A": fighter_a_box, "Fighter B": fighter_b_box}, video_width, video_height)
    if empty and payload.confirm_person_in_box:
        LOGGER.info("selection_person_check_overridden job=%s boxes=%s", job_id, ",".join(empty))
    elif empty:
        question = (f"Is there a fighter in the {empty[0]} box? Our quick check could not see one"
                    if len(empty) == 1 else
                    "Are there fighters in the Fighter A and Fighter B boxes? Our quick check could not see them")
        return _no_person_refusal(
            request,
            f"{question} - a dark or small picture can hide a fighter from it. If they are there, press "
            "Start anyway. If a box is around a bag, a title card or empty floor, redraw it around the "
            "fighter's whole body.",
            boxes=[label.removeprefix("Fighter ") for label in empty])
    kit = kit_similarity(chosen_frame, fighter_a_box, fighter_b_box)
    alike = None if kit is None else kit["similarity"]
    # Warned, never refused. Most footage is not shot for us, and a user with a
    # phone video of two fighters in the same club kit still deserves an
    # analysis - they just deserve to be told which parts of it to trust. The
    # results carry the same finding through to the report.
    looks_alike = (
        alike is not None and alike >= SETTINGS.max_kit_similarity
    )
    if looks_alike:
        LOGGER.info("fighters_look_alike job=%s similarity=%.3f", job_id, float(alike))
    # Asked in the same breath and for the same reason: the seed decides who
    # the report is about, and this is the last moment the person who knows is
    # still looking at the frame.
    on_official = _seed_official_warning(chosen_frame, fighter_a_box, fighter_b_box)
    if on_official:
        LOGGER.info("seed_looks_like_official job=%s fighters=%s probability=%.3f",
                    job_id, ",".join(on_official["fighters"]), on_official["probability"])
    # A/B is the report focus, not a tracking shortcut. WarriorIQ always
    # analyzes both selected fighters so identity context and the scorecard do
    # not disappear when the user asks for a detailed report on one athlete.
    focus_fighter = (payload.focus_fighter or payload.analysis_target or "A").upper()
    if focus_fighter not in {"A", "B"}:
        raise HTTPException(400, "Choose Fighter A or Fighter B for the detailed report.")
    fighter_a_corner = (payload.fighter_a_corner or "").strip().lower() or None
    if fighter_a_corner not in {None, "red", "blue"}:
        raise HTTPException(400, "Choose the red corner, the blue corner, or no corners for Fighter A.")

    _save_fighter_portrait(job_id, "A", fighter_a_box)
    _save_fighter_portrait(job_id, "B", fighter_b_box)

    req = _analysis_request(job_id, job, fighter_a_box, fighter_b_box, focus_fighter)
    if job.get("account_id") and not job.get("usage_reserved"):
        if not reserve_analysis(int(job["account_id"]), job_id, video_seconds=_analysed_seconds(job, req)):
            plan = _request_plan(request)
            raise HTTPException(429, f"Your {plan['label']} plan includes {allowance_text(plan).lower()}. Your allowance will reset automatically.")
        update_job(job_id, {"usage_reserved": True})
    try:
        analysis_run_id = prepare_job_run(job_id, {
            "analysis_target": "BOTH", "focus_fighter": focus_fighter,
            "fighter_a_box": fighter_a_box, "fighter_b_box": fighter_b_box,
            "fighter_a_corner": fighter_a_corner,
            **({"message": _deferred_analysis_message()} if capacity["deferred"] else {}),
        })
    except AnalysisStateNotPersisted as exc:
        if job.get("account_id") and get_job(job_id).get("usage_reserved"):
            release_analysis(int(job["account_id"]), job_id)
            update_job(job_id, {"usage_reserved": False})
        LOGGER.error("analysis_queue_not_persisted job_id=%s", job_id, exc_info=exc)
        raise HTTPException(
            503,
            "WarriorIQ could not queue this analysis. Your video and fighter selection are preserved.",
        ) from exc
    if SETTINGS.analysis_worker_mode == "inprocess":
        executor.submit(_run_job, job_id, req, analysis_run_id)
    else:
        _wake_analysis_worker(job_id)
    return _analysis_started_response(request, job_id, capacity["deferred"],
                                      looks_alike=float(alike) if looks_alike else None,
                                      on_official=on_official, kit=kit)


def _apply_trim(job_id: str, job: dict, start: float | None, end: float | None) -> dict:
    """Store the part of the video to analyse, and return the job as updated.

    The analysis already honours requested_start_seconds and end_seconds
    (core/analyzer.py), in process and on a remote worker alike; until now
    nothing on the page could set them. The picture the fighters were tapped
    on has to lie inside the kept part, since identity starts there.
    """
    if start is None and end is None:
        return job
    duration = float(job.get("video_duration") or 0.0)
    begin = max(0.0, float(start or 0.0))
    finish = None if end is None else float(end)
    if duration > 0:
        begin = min(begin, max(0.0, duration - 0.001))
        if finish is not None:
            finish = min(finish, duration)
    from core.preflight_client import MIN_USABLE_SECONDS

    # The same minimum the upload page holds a clip to.
    minimum = float(MIN_USABLE_SECONDS)
    if finish is not None and finish - begin < minimum:
        raise HTTPException(400, f"Keep at least {minimum:g} seconds of video: the end has to be after the start.")
    chosen = float(job.get("selection_seconds", job.get("start_seconds", 0.0)) or 0.0)
    if chosen < begin - 0.05 or (finish is not None and chosen > finish + 0.05):
        raise HTTPException(400, (
            f"The picture you tapped the fighters on is at {_clock(chosen)}, outside the part you kept "
            f"({_clock(begin)}-{_clock(finish if finish is not None else duration)}). Pick a moment inside "
            "it, or widen the trim."))
    patch = {"requested_start_seconds": begin, "end_seconds": finish}
    update_job(job_id, patch)
    return {**job, **patch}


def _no_person_refusal(request: Request, message: str, boxes: list[str] | None = None) -> JSONResponse:
    """The box-has-nobody refusal, with the way past it when the detector is wrong.

    ``start_anyway`` tells the select page to offer "Start anyway", which
    resends with ``confirm_person_in_box``; ``boxes`` names the boxes the
    check saw nobody in ("A", "B"), so the page can offer to redraw just
    those. A plain 400 with ``detail``, so a client that does not know the
    flags still shows the message as before.

    Asked as a question since 2026-12-12 (owner's funnel: about 6 of 47 new
    accounts in two weeks met it, some 3-5 times, and one gave up there -
    each had boxed a real fighter the light detector missed). The analysis's
    own seed check still stops a box with nobody in it.
    """
    return _refusal(request, message, 400, start_anyway=True, boxes=boxes or ["A"])


def _start_solo(request: Request, job_id: str, job: dict, fighter_a_box: list[float],
                video_width: float, video_height: float, capacity: dict,
                confirm_person_in_box: bool = False):
    """Queue a solo session: one person, movement and guard only, no scoring."""
    chosen_frame = cv2.imread(str(OUTPUTS / job_id / "selection.jpg"))
    if _boxes_without_a_person(chosen_frame, {"person": fighter_a_box}, video_width, video_height):
        if confirm_person_in_box:
            LOGGER.info("selection_person_check_overridden job=%s boxes=person", job_id)
        else:
            return _no_person_refusal(
                request,
                "Is there a person in the box? Our quick check could not see one - a dark or small "
                "picture can hide someone from it. If they are there, press Start anyway. If the box is "
                "around a bag or empty floor, redraw it around the whole body of the person training.",
                boxes=["A"])
    _save_fighter_portrait(job_id, "A", fighter_a_box)
    req = _analysis_request(job_id, {**job, "solo": True}, fighter_a_box, [], "A")
    if job.get("account_id") and not job.get("usage_reserved"):
        if not reserve_analysis(int(job["account_id"]), job_id, video_seconds=_analysed_seconds(job, req)):
            plan = _request_plan(request)
            raise HTTPException(429, f"Your {plan['label']} plan includes {allowance_text(plan).lower()}. Your allowance will reset automatically.")
        update_job(job_id, {"usage_reserved": True})
    try:
        analysis_run_id = prepare_job_run(job_id, {
            "analysis_target": "A", "focus_fighter": "A", "solo": True,
            "fighter_a_box": fighter_a_box, "fighter_b_box": None, "fighter_a_corner": None,
            **({"message": _deferred_analysis_message()} if capacity["deferred"] else {}),
        })
    except AnalysisStateNotPersisted as exc:
        if job.get("account_id") and get_job(job_id).get("usage_reserved"):
            release_analysis(int(job["account_id"]), job_id)
            update_job(job_id, {"usage_reserved": False})
        LOGGER.error("analysis_queue_not_persisted job_id=%s", job_id, exc_info=exc)
        raise HTTPException(
            503, "WarriorIQ could not queue this analysis. Your video and selection are preserved.",
        ) from exc
    if SETTINGS.analysis_worker_mode == "inprocess":
        executor.submit(_run_job, job_id, req, analysis_run_id)
    else:
        _wake_analysis_worker(job_id)
    return _analysis_started_response(request, job_id, capacity["deferred"])


@app.post("/api/restart/{job_id}", dependencies=[Depends(require_csrf)])
def restart_interrupted_analysis(request: Request, job_id: str):
    # Restarting queues GPU work. Without a cap one account can fill the
    # analysis queue by holding a key down, and the machine doing the work
    # is a single RTX 5060 - there is no second one to absorb it.
    _enforce_rate_limit(request, "analysis-restart", 12, 600)
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    if job.get("status") in {"queued", "running"}:
        return _analysis_started_response(request, job_id)
    capacity = _require_analysis_capacity()
    if job.get("status") != "interrupted":
        raise HTTPException(409, "Only an analysis interrupted by a server restart can be resumed here.")
    fighter_a_box = job.get("fighter_a_box")
    fighter_b_box = job.get("fighter_b_box")
    focus_fighter = job.get("focus_fighter") or "A"
    b_box_ok = bool(job.get("solo")) or (isinstance(fighter_b_box, list) and len(fighter_b_box) == 4)
    if not isinstance(fighter_a_box, list) or len(fighter_a_box) != 4 or not b_box_ok:
        raise HTTPException(409, "The saved session predates resumable analysis. Return to fighter selection once; your video is still available.")
    req = _analysis_request(job_id, job, fighter_a_box, fighter_b_box, focus_fighter)
    try:
        analysis_run_id = prepare_job_run(job_id, {
            "message": _deferred_analysis_message() if capacity["deferred"] else "Restarting the preserved analysis session",
        })
    except AnalysisStateNotPersisted as exc:
        LOGGER.error("analysis_queue_not_persisted job_id=%s", job_id, exc_info=exc)
        raise HTTPException(
            503,
            "WarriorIQ could not queue this analysis. Your video and fighter selection are preserved.",
        ) from exc
    if SETTINGS.analysis_worker_mode == "inprocess":
        executor.submit(_run_job, job_id, req, analysis_run_id)
    else:
        _wake_analysis_worker(job_id)
    return _analysis_started_response(request, job_id, capacity["deferred"])


@app.get("/progress/{job_id}", response_class=HTMLResponse)
def progress_page(request: Request, job_id: str):
    authorized = _authorized_job(request, job_id)
    if not authorized:
        return _job_page_refused(request)
    job = get_job(job_id) or authorized
    # QA, 2026-10-07: opened before the fighters were picked it showed
    # "Analysis running 0.0% - Loading the analysis models" forever, and a
    # finished one waited for the page's own polling to move on. Neither has
    # anything to show here.
    status = job.get("status")
    if status == "selecting":
        return RedirectResponse(f"/select/{job_id}", status_code=303)
    if status == "complete":
        return RedirectResponse(f"/result/{job_id}", status_code=303)
    _pin_sport_to_fight(request, _job_sport(job))
    return templates.TemplateResponse(request=request, name="progress.html", context={
        "request": request, "job_id": job_id, "initial_status": _public_job_status(job_id, job),
        # A turned analysis draws its skeletons on turned frames, which the
        # browser's video is not; the page shows turned stills instead.
        "live_turned": bool(quarter_turn(job.get("rotate_clockwise"))),
        "fighter_names": _fighter_names(request, {**job, "job_id": job_id}, {}),
        # The same counting policy as the upload page and the report, so the
        # live view cannot claim "leg strikes only" above a feed of punches.
        "live_counting_note": counting_policy(_job_sport(job)).live_note,
        "strike_counts_published": STRIKE_COUNTS_PUBLISHED,
        # The feed of individual strike moments (core/features.py key_moments).
        "live_moments": feature_is_on("key_moments"),
        # The families this sport's report counts, so the boxing live page
        # does not list kick statistics.
        "live_families": published_families(_job_sport(job)),
        # A solo session follows one person; Fighter B's panel is hidden.
        "solo": bool(job.get("solo")),
        # The live scoreboard puts each fighter's count on the side of the
        # screen they stood on when picked (owner, 2026-10-28).
        "board_sides": _board_sides(job),
        # The corner each fighter is in, as the selection page was told, so
        # the live colours match the report (owner, 2026-11-10).
        "a_red_corner": (_corner_labels(job).get("A") or "").startswith("Red"),
    })


def _board_sides(job: dict) -> list[str]:
    """["A", "B"] when A was picked on the left of the frame, else ["B", "A"]."""
    boxes = [job.get("fighter_a_box"), job.get("fighter_b_box")]
    if not all(isinstance(box, list) and len(box) == 4 for box in boxes):
        return ["A", "B"]
    a_centre, b_centre = ((float(box[0]) + float(box[2])) / 2 for box in boxes)
    return ["A", "B"] if a_centre <= b_centre else ["B", "A"]


def _public_job_status(job_id: str, job: dict) -> dict:
    public_fields = {
        "job_id", "status", "percent", "message", "stage", "elapsed_seconds", "eta_seconds",
        "processed_video_seconds", "video_duration_seconds", "fighter_a_confidence",
        "fighter_b_confidence", "current_round", "quality_mode", "live_event_mode",
        "live_events", "provisional_stats", "latest_observation", "focus_fighter", "analysis_run_id",
        "eta_scope", "crossing_questions", "identity_answers",
    }
    payload = {key: value for key, value in job.items() if key in public_fields}
    if not feature_is_on("key_moments"):
        # The live strike feed is a list of individual counted moments, which
        # are not reliable (core/features.py key_moments); the live score and
        # totals below still come through.
        payload["live_events"] = []
    if not STRIKE_COUNTS_PUBLISHED:
        # No strike counts on the live page while they are switched off: no
        # event feed, and of the provisional statistics only how much of each
        # fighter was observed. Done here, not in the page, so the numbers are
        # not sent at all.
        payload["live_events"] = []
        stats = payload.get("provisional_stats") or {}
        payload["provisional_stats"] = {
            "attempt_counts_available": False, "action_labels_available": False,
            "fighters": {
                fighter: {"observation_coverage": (item or {}).get("observation_coverage")}
                for fighter, item in (stats.get("fighters") or {}).items()
            },
        }
    payload.setdefault("job_id", job_id)
    payload.setdefault("video_duration_seconds", job.get("video_duration", 0.0))
    # Where the analysed span actually starts: reported by the run once it
    # knows (it can begin later than requested if the fighters could not be
    # followed back that far), else the requested start.
    start_seconds = float(job.get("analysed_from_seconds", job.get("requested_start_seconds", 0.0)) or 0.0)
    full_duration = float(job.get("video_duration", payload.get("video_duration_seconds", 0.0)) or 0.0)
    scheduled_duration = (
        float(job.get("round_count", 1) or 1) * float(job.get("round_duration_seconds", full_duration) or full_duration)
        + max(0, int(job.get("round_count", 1) or 1) - 1) * float(job.get("break_duration_seconds", 0.0) or 0.0)
    )
    end_seconds = float(job.get("end_seconds") or min(full_duration, start_seconds + scheduled_duration))
    payload["analysis_start_seconds"] = start_seconds
    payload["analysis_duration_seconds"] = max(0.0, end_seconds - start_seconds)
    payload["video_url"] = f"/media/{job_id}"
    payload["result_url"] = f"/result/{job_id}" if job.get("status") == "complete" else None
    payload["restart_url"] = f"/api/restart/{job_id}" if job.get("status") == "interrupted" else None
    # Seconds since Start was pressed, whatever the worker has reported yet.
    queued_at = job.get("queued_at_epoch")
    payload["since_start_seconds"] = (round(max(0.0, time.time() - float(queued_at)), 1)
                                      if queued_at and job.get("status") in {"queued", "running"} else None)
    # Before the first frame is analysed the analysis computer is starting:
    # loading models on a machine that was asleep. Said as that, not as an
    # analysis "running" at 0.9% with an ETA "calculating" (QA, 2026-10-11).
    # The worker is there but refused for running other code than this site:
    # the fight waits until both are updated, and the page says so.
    # QA, 2026-10-14: this used to sit under "Warming up the analysis
    # computer" with a timer that kept counting, which promised a start that
    # was not coming. Now the page says the analysis is paused for an update
    # and stops counting; the owner has already been alerted (claim route).
    paused = bool(job.get("status") == "queued" and recent_worker_refusal())
    payload["paused_for_update"] = paused
    payload["worker_refused"] = (
        "Analysis is paused for an update. The analysis computer and this website are being "
        "brought to the same version; your fight is saved and keeps its place in the queue."
        if paused else None)
    # Queued with no analysis computer connected at all: said as that, rather
    # than as a warm-up with a timer that has nothing to wait for (2026-10-19).
    offline = bool(not paused and job.get("status") == "queued" and not _worker_connected())
    payload["worker_offline"] = offline
    payload["warming_up"] = bool(not paused and not offline and job.get("status") in {"queued", "running"}
                                 and job.get("stage") in {None, "queued", "preparing", "loading", "models"}
                                 and not float(job.get("processed_video_seconds") or 0.0))
    payload["stage_view"] = stage_view(job, payload["analysis_duration_seconds"], paused=paused)
    payload["chip_label"] = analysis_chip_label(job)
    return payload


def _worker_connected() -> bool:
    """Is an analysis worker heartbeating? Cheap: one small file read."""
    if SETTINGS.analysis_worker_mode == "inprocess":
        return True
    age = worker_status_heartbeat_age()
    return age is not None and age <= SETTINGS.worker_stale_seconds


@app.get("/api/status/{job_id}")
def status(request: Request, response: Response, job_id: str):
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    if job.get("status") == "queued" and SETTINGS.worker_alert_seconds:
        # Someone is waiting on this fight right now: if no worker is there to
        # take it, tell the owner (core/worker_alerts.py).
        worker_alerts.check_waiting_fight(
            job, worker_online=_worker_connected() and not recent_worker_refusal(), outputs=OUTPUTS,
            recipients=SETTINGS.admin_emails, threshold_seconds=SETTINGS.worker_alert_seconds,
            send=send_transactional_email)
    if job.get("status") == "complete":
        response.set_cookie(
            LAST_COMPLETED_ANALYSIS_COOKIE, job_id, max_age=60 * 60 * 24 * 30,
            httponly=True, samesite="lax", secure=_request_is_secure(request),
        )
        if request.cookies.get(ACTIVE_ANALYSIS_COOKIE) == job_id:
            response.delete_cookie(ACTIVE_ANALYSIS_COOKIE, httponly=True, samesite="lax")
    return _public_job_status(job_id, job)


@app.get("/api/active-analysis")
def active_analysis(request: Request):
    navigation = _analysis_navigation_state(
        _owner_key(request),
        request.cookies.get(ACTIVE_ANALYSIS_COOKIE),
        request.cookies.get(LAST_COMPLETED_ANALYSIS_COOKIE),
    )
    job = navigation["display"]
    if not job:
        return {
            "active": False,
            "processing": False,
            "active_analysis_id": None,
            "last_completed_analysis_id": None,
        }
    return {
        "active": True,
        "processing": navigation["active"] is not None,
        "active_analysis_id": navigation["active"]["job_id"] if navigation["active"] else None,
        "last_completed_analysis_id": (
            navigation["last_completed"]["job_id"] if navigation["last_completed"] else None
        ),
        "job_id": job["job_id"],
        "status": job.get("status"),
        "percent": float(job.get("percent", 0.0)),
        "chip_label": analysis_chip_label(job),
        "url": _analysis_navigation_url(job),
    }


def _detected_match(people, box) -> list[float] | None:
    """The detected person a drawn box is around, if one overlaps it well."""
    from core.identity import box_iou

    import numpy as np

    best, best_iou = None, 0.3
    for person in people or []:
        iou = box_iou(np.asarray(person["box"], dtype=np.float32), np.asarray(box, dtype=np.float32))
        if iou > best_iou:
            best, best_iou = [float(v) for v in person["box"]], iou
    return best


def _seed_official_warning(image, fighter_a_box, fighter_b_box) -> dict | None:
    """Is either selection on an official rather than on a competitor?

    The seed decides everything downstream, and seeding the referee does not
    produce a slightly worse report - it produces a confident report about the
    wrong person. It is also easy to do by accident: the referee stands between
    the fighters, so on a small frame their box is a few pixels from a
    fighter's, and on a paused video the fighters move between the moment a
    frame is chosen and the moment the boxes are drawn.

    Measured 2026-09-15 across three bouts, scoring boxes whose subject was
    known because the frames had been rendered and looked at:

        known referee        median 0.993   p10 0.657
        119 fighter samples  median 0.007-0.044   max 0.084   none above 0.5

    So `min_referee_probability` (0.5) separates them with a wide margin, and
    the classifier never called a fighter an official on any footage here.

    **Warned, never refused**, the same as the look-alike check beside it. The
    margin is wide but it is three bouts, and the lesson of the last two days
    is that a number measured on narrow footage does not transfer - see
    core/config.py on the release threshold. A false refusal would block a
    legitimate upload with no way round it; a false warning costs a sentence.
    """
    import numpy as np

    from core.referee import referee_probabilities

    if image is None:
        return None
    try:
        scores = referee_probabilities(
            image, np.asarray([fighter_a_box, fighter_b_box], dtype=np.float32))
        # Also read on the detected person each box is around. A hand-drawn box
        # that starts below the collar cuts off the white shirt the probe reads:
        # 2026-10-13, Light Contact, Athens - the referee seeded as Fighter A
        # scored 0.20 on the drawn box and 0.79 on the detector's box around
        # the same man, and the whole report followed the referee.
        people = detect_people_in_frame(image, min_confidence=DRAWN_BOX_CONFIDENCE, limit=50) or []
        matched = [_detected_match(people, box) for box in (fighter_a_box, fighter_b_box)]
        if any(box is not None for box in matched):
            again = referee_probabilities(
                image, np.asarray([box or drawn for box, drawn in zip(matched, (fighter_a_box, fighter_b_box))],
                                  dtype=np.float32))
            scores = [max((v for v in (first, second) if v is not None), default=None)
                      for first, second in zip(list(scores), list(again))]
    except Exception:                                               # noqa: BLE001
        # A seed check must never be the reason a fight cannot be analysed.
        return None
    flagged = [
        (name, float(score)) for name, score in zip(("A", "B"), list(scores) + [None, None])
        if score is not None and score >= SETTINGS.min_referee_probability
    ]
    # **Exactly one, never both.** The score is not an absolute reading of
    # "official"; it is a reading of uniform brightness against the room, and
    # on footage it was not calibrated for it can say "official" about
    # everybody. Tried on 1947 black-and-white boxing, where the print is
    # desaturated and every person is pale against a dark ring: the two boxers
    # scored 0.997 and the white-clad referee 0.989, so the absolute test
    # flagged the correct selection more confidently than the wrong one.
    #
    # The signal that survives is relative. One of two boxes looking like an
    # official while the other does not is informative; both looking like one
    # means the classifier has no discrimination on this footage and the honest
    # thing is to say nothing. A warning that fires on every upload is worse
    # than no warning, because it teaches the user to dismiss it - and the one
    # time it is right is the time it is dismissed.
    if len(flagged) != 1:
        return None
    which = " and ".join(f"Fighter {name}" for name, _ in flagged)
    return {
        "fighters": [name for name, _ in flagged],
        "probability": round(max(score for _, score in flagged), 3),
        "message": (
            f"The box drawn for {which} looks like an official rather than a "
            "competitor - the kit reads as a referee's. We will still analyse it, "
            "but if that is the referee the whole report will describe the wrong "
            "person, and it will look confident while doing it. Worth picking again."
        ),
    }


def _appearance_observation(image, box):
    """Wrap a selection box so it can be compared the way the analysis will.

    Deliberately the same descriptor the identity manager uses. A check that
    measured similarity differently from the thing it is predicting would be
    worse than no check at all.
    """
    from core.identity import appearance_hist
    from core.types import PersonObservation

    import numpy as np

    if image is None or box is None:
        return None
    return PersonObservation(
        track_id=None, box=np.asarray(box, dtype=np.float32), confidence=1.0,
        appearance=appearance_hist(image, box),
    )


def _identity_lost_to_camera(report: dict) -> bool:
    """The identity check failed for a reason re-picking the fighters cannot fix.

    The name is historical: it began as "the camera kept losing them". It now
    covers every such cause (core.report.identity_failure), so every "pick
    them again" on the page gives way to the one recommendation that applies.
    """
    cause = _identity_failure(report)
    if cause is not None:
        return not cause["repick"]
    from core.report import identity_churned

    return any(identity_churned((report or {}).get("tracking") or {}).values())


def _identity_failure(report: dict) -> dict | None:
    """The one cause and recommendation for a failed identity check."""
    tracking = (report or {}).get("tracking") or {}
    target = ((report or {}).get("video") or {}).get("analysis_target", "BOTH")
    required = ("A", "B") if target == "BOTH" else (target,)
    return identity_failure(tracking, required)


def _identity_withheld(report: dict, cause: dict, job_id: str | None) -> dict:
    """The score box for a failed identity check, from the shared cause."""
    tracking = report.get("tracking") or {}
    withheld = {
        "reason": f"{cause['headline']} Rather than guess, no strike is credited to either name.",
        "fix": cause["advice"],
    }
    if cause["repick"] and job_id:
        # Land them on the moment we lost track, when we know one; otherwise
        # on the frame they picked.
        recheck = f"/select/{job_id}"
        moment = tracking.get("last_identity_confusion_frame")
        fps = float((report.get("video") or {}).get("fps") or 0) or 30.0
        if moment:
            recheck += f"?seconds={max(0.0, float(moment) / fps):.2f}"
        withheld["action"] = {"label": "Show me who is who", "url": recheck}
    return withheld


def _score_withheld(report: dict, job_id: str | None = None) -> dict | None:
    """Why this fight has no score, in words a fighter can act on.

    The page used to say "Strike scoring needs the action model", which names
    an internal component rather than a reason and is usually not even the
    right one - a score is withheld far more often because a fighter was lost
    on camera. The accurate explanation existed all along in the scorecard's
    disclaimer, buried inside the deep-dive section at the bottom of the
    report, where someone looking at "Not scored" never saw it.
    """
    scorecard = report.get("scorecard") or {}
    if scorecard.get("available"):
        return None
    tracking = report.get("tracking") or {}
    status = scorecard.get("status")

    def _pct(key: str) -> str:
        try:
            return f"{float(tracking.get(key, 0)) * 100:.0f}%"
        except (TypeError, ValueError):
            return "an unknown share"

    if status in {"fighters_not_separable", "identity_integrity_failed"}:
        if status == "fighters_not_separable" and "fighters_separable" not in tracking:
            # The status is the record of the verdict; an older report may
            # carry it without the field the resolver reads.
            report = {**report, "tracking": {**tracking, "fighters_separable": False}}
        cause = _identity_failure(report)
        if cause is not None:
            return _identity_withheld(report, cause, job_id)
    if status == "both_fighters_required":
        return {
            "reason": "You analysed one fighter, so there is no opponent to score against.",
            "fix": "Run it again and choose Analyse both fighters.",
        }
    # Withheld because strike counting is not validated, not because of the
    # footage. A boxing report said "Tracking was not steady enough" at 89%
    # coverage, and a taekwondo report said "None were clear enough" above a
    # panel counting 28 kicks - both sending the athlete to redo a selection
    # or refilm a bout that was fine.
    if status == "scoring_off":
        coming = FEATURES["scoring"].coming
        return {"reason": coming,
                "fix": "Nothing to redo - this is not about your video.",
                "disclaimer": f"No score is shown. {coming}"}
    if status == "strike_counts_off":
        return {
            "reason": ("A score is built from counted strikes, and WarriorIQ does not count strikes "
                       "until its counting is accurate enough."),
            "fix": "Nothing to redo - this is not about your video.",
            "disclaimer": ("No score is shown. A score is built from counted strikes, and automatic "
                           "strike counting is switched off until it is accurate enough. Movement, "
                           "guard, balance, centre and pressure below are unaffected."),
        }
    if status == "strike_counts_implausible":
        return {
            "reason": ("The strike counts for this fight came out impossible for a real fight, "
                       "so neither they nor a score built from them are shown."),
            "fix": ("Usually the fighters were mixed up or lost for part of the video. A steadier, "
                    "wider shot with both fighters in frame helps."),
            "disclaimer": ("No score is shown: the strike counts failed a check against real fight "
                           "statistics. Movement, guard, balance, centre and pressure below are unaffected."),
        }
    if status == "punch_counting_unavailable":
        return {
            "reason": (
                "Boxing is scored on punches, and WarriorIQ cannot count punches accurately yet, "
                "so there is nothing fair to score."
                if scorecard.get("sport") == "boxing" else
                "Scoring a round needs punches counted as well as kicks, and WarriorIQ cannot "
                "count punches accurately yet."
            ),
            "fix": "Nothing to redo - this is not about your video.",
            "disclaimer": (
                "No score is shown. Boxing is scored on punches, and WarriorIQ's punch counting "
                "is not accurate enough yet - checked against video, the punch count was "
                "overstated. Movement, guard, balance and coverage below are unaffected."
                if scorecard.get("sport") == "boxing" else
                "No score is shown. Scoring a round needs punches counted as well as kicks, and "
                "WarriorIQ's punch counting is not accurate enough yet - checked against video, "
                "the kick count came out right and the punch count was overstated. Movement, "
                "guard, balance and the kick count below are unaffected."
            ),
        }
    if (status == "insufficient_scoring_actions"
            and not (report.get("integrity") or {}).get("action_metrics_trusted", False)):
        return {
            "reason": (
                "Scoring needs to know which strikes landed, and WarriorIQ cannot tell that "
                "reliably yet, so no strike is counted towards a score."
            ),
            "fix": "Nothing to redo - this is not about your video.",
            "disclaimer": (
                "No score is shown. A score needs to know which strikes landed, and WarriorIQ "
                "cannot tell that reliably yet, so no strike is counted towards one. Movement, "
                "guard, balance and coverage below are unaffected."
            ),
        }
    if status == "insufficient_observation_coverage":
        required = f"{SETTINGS.min_tracking_coverage_for_score * 100:.0f}%"
        return {
            "reason": (
                f"We lost sight of a fighter too often. We followed Fighter A for "
                f"{_pct('fighter_A_coverage')} of the fight and Fighter B for "
                f"{_pct('fighter_B_coverage')}, and a fair score needs {required} of each."
            ),
            # When the recording itself is the cause - a 220-pixel copy sent
            # through a messaging app - re-picking the fighters changes nothing.
            # The preflight check already says what would; it was only shown
            # in the downloadable report, and here the page told a fighter who
            # had picked two people standing well apart to pick them apart.
            "fix": (((report.get("tracking") or {}).get("recording") or {}).get("advice") or [None])[0]
                   or "Pick both fighters again on a frame where they are clearly apart, then re-run.",
        }
    if status == "insufficient_scoring_actions":
        counted = (scorecard.get("evidence") or {}).get("scoring_action_candidates")
        seen = f"Only {counted} were clear enough." if counted else "None were clear enough."
        return {
            "reason": f"Too few strikes could be counted with confidence. {seen}",
            "fix": "Footage shot closer, steadier or from the side usually reads far better.",
        }
    return {
        "reason": "Tracking was not steady enough for a fair score.",
        "fix": "Pick both fighters again on a clearer frame, then re-run.",
    }


def _pin_sport_to_fight(request: Request, sport: str | None) -> None:
    """Name the fight's own sport in the header on a page about one fight.

    The chip came from a cookie that /analyze/<sport> writes, so opening the
    Muay Thai setup in another tab relabelled a kickboxing result "Muay Thai".
    The cookie is a remembered preference for the analysis flow; a page about
    one fight is about that fight's sport, whatever the last tab chose.
    """
    if sport in SPORTS:
        request.state.active_sport = sport_identity(sport)


def _job_sport(job: dict) -> str | None:
    try:
        return sport_of(str(job.get("ruleset") or ""))
    except (KeyError, ValueError):
        return None


def _fighter_names(request: Request, job: dict, report: dict) -> dict:
    """What the report calls each side.

    The fighter the upload was filed under (the roster entry chosen on the
    setup page) is the report's focus: the selection page asks "which one is
    <name>?" and that answer is the focus fighter. So that side carries the
    name, and the other side is the opponent. The report said "Fighter A /
    Fighter B" while the library already showed the name (QA, 2026-10-04).
    Without a filed fighter, the letters stay.
    """
    names = {"A": "Fighter A", "B": "Fighter B"}
    video = report.get("video") or {}
    focus = str(job.get("focus_fighter") or video.get("focus_fighter") or "A")
    if focus not in names:
        return names
    other = "B" if focus == "A" else "A"
    # The opponent's name when the athlete gave one (audit 2026-10-14, #30/#31),
    # whether or not the fight was filed against a roster fighter.
    opponent = job.get("opponent_name")
    if opponent is None and job.get("job_id"):
        opponent = (get_fight(str(job["job_id"])) or {}).get("opponent_name")
    opponent = clean_fight_name(opponent)
    if opponent:
        names[other] = opponent
    profile_id = _profile_id(request)
    if profile_id is None or not str(job.get("fighter_id") or "").isdigit():
        return names
    fighter = get_fighter(profile_id, int(job["fighter_id"]))
    name = " ".join(str((fighter or {}).get("name") or "").split())
    if not name:
        return names
    names[focus] = name
    names[other] = opponent or "Opponent"
    return names


def _name_the_fighters(report: dict, names: dict) -> None:
    """Put the names into the coaching text, which was written as "Fighter A".

    core/coaching.py writes its sentences at analysis time with the letters;
    the page swaps them for what _fighter_names calls each side. Only the
    coaching and training text - nothing that is matched or stored - and never
    written back.
    """
    swaps = {f"Fighter {side}": name for side, name in names.items() if name != f"Fighter {side}"}
    if not swaps:
        return

    def rename(value):
        if isinstance(value, str):
            for letter, name in swaps.items():
                value = value.replace(letter, name)
            return value
        if isinstance(value, list):
            return [rename(item) for item in value]
        if isinstance(value, dict):
            return {key: rename(item) for key, item in value.items()}
        return value

    for key in ("coaching", "training_plan", "training_progression"):
        if key in report:
            report[key] = rename(report[key])


def _corner_labels(job: dict) -> dict:
    """The corner each fighter was in, as the person who drew the boxes said.

    This was hard-coded - Fighter A was always "Red corner" - and A is simply
    whoever was boxed first, so on a WAKO clip where the blue fighter was
    drawn first the report put the wrong colour over both of them. A corner
    nobody stated is not named at all.
    """
    corner = str(job.get("fighter_a_corner") or "").lower()
    if corner not in {"red", "blue"}:
        return {"A": None, "B": None}
    other = "blue" if corner == "red" else "red"
    return {"A": f"{corner.title()} corner", "B": f"{other.title()} corner"}


def _sharing_state(request: Request, job_id: str, profile_id: int | None) -> dict:
    """What the athlete can see about their coach links.

    Creating a link is the only moment its address exists in readable form, so
    that one arrives as a query parameter and is shown once. Everything after
    that is a count and an expiry date, which is what makes revoking visible:
    without it the button redirected to an identical page and looked dead.
    """
    empty = {"links": [], "new_link": None, "new_link_expires": None, "revoked": None}
    if profile_id is None:
        return empty
    links = [dict(link) for link in list_active_report_shares(job_id, profile_id)]
    for link in links:
        link["expires_label"] = _friendly_date(link.get("expires_at"))
    token = (request.query_params.get("share") or "").strip()
    new_link = f"{_public_base(request)}/s/{token}" if token else None
    revoked_raw = request.query_params.get("revoked")
    try:
        revoked = int(revoked_raw) if revoked_raw is not None else None
    except ValueError:
        revoked = None
    return {
        "links": links,
        "new_link": new_link,
        "new_link_expires": links[-1]["expires_label"] if (new_link and links) else None,
        "revoked": revoked,
    }


def _friendly_date(value: str | None) -> str:
    """An ISO timestamp as a date a person would say out loud."""
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value).strftime("%d %b %Y")
    except ValueError:
        return ""


def _require_completed_artifact(job_id: str, name: str) -> Path:
    directory = completed_artifact_directory(job_id)
    if directory is None or not (directory / name).is_file():
        raise HTTPException(404, "This analysis has no completed result yet.")
    return directory / name


def _score_and_identity_as_shown(report: dict) -> None:
    """Decide, on read, whether the score may be shown and whose numbers are whose.

    The result page's rules, kept in one place because the public fight link
    (story_page) must show exactly what the owner's own page shows.
    """
    coverage_ok = min(float(report.get("tracking", {}).get("fighter_A_coverage", 0)), float(report.get("tracking", {}).get("fighter_B_coverage", 0))) >= SETTINGS.min_tracking_coverage_for_score
    report.setdefault("scorecard", {})["available"] = bool(report.get("scorecard", {}).get("available", coverage_ok) and coverage_ok)
    if report.get("video", {}).get("analysis_target", "BOTH") != "BOTH":
        report["scorecard"]["available"] = False
        report["scorecard"]["disclaimer"] = "To receive an estimated scorecard, choose Analyse both fighters. A one-fighter analysis does not count the opponent's points."
    # Customer reports are fully automatic. Human annotations remain isolated
    # in the model-validation lab and never become required report work.
    _apply_report_annotations(report, [])
    refresh_identity_integrity(report)


def _result_opened(request: Request, response, job_id: str):
    """The result has been seen: the menu stops saying "Results ready".

    Every kind of report (a Solo session included, which returned before this
    ran) clears the finished-job pointer. The active-analysis cookie also
    stands in for a finished job (_analysis_navigation_state's fallback), so it
    is cleared unless it names one still running (D7, QA 2026-10-11).
    """
    response.delete_cookie(LAST_COMPLETED_ANALYSIS_COOKIE, httponly=True, samesite="lax")
    active_cookie = request.cookies.get(ACTIVE_ANALYSIS_COOKIE)
    if active_cookie and (active_cookie == job_id or not _owned_job(
            _owner_key(request), active_cookie, {"queued", "running", "interrupted"})):
        response.delete_cookie(ACTIVE_ANALYSIS_COOKIE, httponly=True, samesite="lax")
    return response


@app.get("/result/{job_id}", response_class=HTMLResponse)
def result_page(request: Request, job_id: str):
    job = _authorized_job(request, job_id)
    if not job:
        return _job_page_refused(request)
    if job.get("history_saved") is False:
        persist_completed_job(job_id, str(job.get("analysis_run_id") or ""))
    path = _require_completed_artifact(job_id, "report.json")
    if not path.exists():
        raise HTTPException(404)
    report = json.loads(path.read_text(encoding="utf-8"))
    # Read by the notes that would otherwise say "re-run the analysis".
    report["video_removed"] = _video_removed(job_id)
    # Saved before the "is this a fight?" check: run it on the saved track.
    attach_plausibility(report, path.parent / "tracking.jsonl")
    _attach_orientation(report, job)
    if report.get("mode") == "solo":
        # One person, no opponent and no strikes (core/solo.py): its own page,
        # since every section of the fight report is about two fighters.
        reconcile_report_guard(report)
        # Fight reports get this in refresh_identity_integrity; a solo page
        # does not go through it.
        withhold_for_sideways(report)
        solo_name = _fighter_names(request, job, report)["A"]
        return _result_opened(request, templates.TemplateResponse(request=request, name="solo_result.html", context={
            "request": request, "job_id": job_id, "report": report,
            "recording_warnings": _recording_warnings(report, job),
            "analysed_span": _analysed_span_summary(report),
            "analysis_build": result_check(report),
            "subject_name": None if solo_name == "Fighter A" else solo_name,
        }), job_id)
    if "key_moments" not in report:
        report["key_moments"] = [e for e in report.get("events", []) if e.get("outcome") in {"clean", "likely_landed"} and float(e.get("confidence", 0)) >= .72 and float(e.get("contact_confidence", 0)) >= .62][:18]
    _score_and_identity_as_shown(report)
    report_access = _request_plan(request)
    # Opening the exact completed report acknowledges its one-time notification.
    # Without this reset, the green "Results ready" chip was written back on
    # every report view and could appear indefinitely before a new analysis.
    displayed = request.state.active_analysis
    if displayed and displayed.get("job_id") == job_id and displayed.get("status") == "complete":
        request.state.analysis_navigation["last_completed"] = None
        request.state.analysis_navigation["display"] = request.state.analysis_navigation.get("active")
        request.state.active_analysis = request.state.analysis_navigation.get("active")
    # The athlete's half of the split: one comparison against their last fight,
    # so the page answers "am I better than last time" without becoming the
    # coach's squad view. See core/squad.py.
    _profile = _profile_id(request)
    _earlier = _previous_fights_excluding_copies(_profile, job_id) if _profile is not None else []
    progress_since_last = (
        compare_with_previous(report, _earlier, job_id)
        if _profile is not None else {"available": False}
    )
    # The drill made for this fighter (owner, 2026-11-30): their training
    # profile, their coach's own drills, and how the drill's number moved
    # since their last fight of the same sport (core/drills.py personalize).
    _this_fight = next((f for f in _earlier if f.get("job_id") == job_id), None) or {}
    _fighter_id = _this_fight.get("fighter_id")
    fighter_setup = _training_setup(_profile, _fighter_id)
    coach_drills = list_coach_drills(_profile, int(_fighter_id)) if _profile is not None and _fighter_id else []
    drill_progress_by_metric = {}
    _previous_id = progress_since_last.get("previous_job_id") if progress_since_last.get("available") else None
    _previous_fight = next((f for f in _earlier if f.get("job_id") == _previous_id), None) if _previous_id else None
    if _previous_fight:
        try:
            _previous_report = json.loads(Path(str(_previous_fight.get("report_path") or "")).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _previous_report = None
        for _metric in ("guard_index", "balance_index"):
            found = drill_progress(report, _previous_report, _metric, COACHING_MIN_EFFECT.get(_metric))
            if found:
                drill_progress_by_metric[_metric] = found
    # No coach link for a report that did not work (C3, QA 2026-10-11).
    can_share = bool(_account(request) and report_access.get("can_share")
                     and _numbers_state(report)["state"] not in FAILED_NUMBER_STATES)
    # Every per-fighter strike block is an attribution. When identity failed
    # the page has already said it cannot tell whose strikes were whose, so
    # the per-fighter kick cards, the "You hit / You got hit" visuals and the
    # kick-minimum table are not built at all, and one unattributed total is
    # given instead. See core.report.unattributed_kick_total.
    identity_trusted = bool((report.get("integrity") or {}).get("identity_evidence_trusted", True))
    numbers = _numbers_state(report)
    # A coach link is allowed whatever the numbers' state: the coach's page
    # (shared.html) withholds unverified or absent numbers and says why, so the
    # link carries the explanation with it. Only the public story card, which
    # posts numbers as the fighter's own, stays off until they are verified.
    _pin_sport_to_fight(request, report.get("scorecard", {}).get("sport") or _job_sport(job))
    _estimate_score_withheld_for_punches(report)
    _withhold_score_while_counts_are_off(report)
    names = _fighter_names(request, job, report)
    _name_the_fighters(report, names)
    score_withheld = _score_withheld(report, job_id)
    # The scorecard box prints the disclaimer stored when the fight was
    # analysed. For a score withheld because strike counting is not validated,
    # that stored text could say "this analysis verified 4" and point at an
    # "action timeline below" the page no longer shows, beside a reason at the
    # top saying no strike is counted. The current wording replaces it, so
    # reports analysed before this change say the same thing top and bottom.
    if score_withheld and score_withheld.get("disclaimer"):
        report["scorecard"]["disclaimer"] = score_withheld["disclaimer"]
    # The sport panel's counting sentence was stored with the report, so
    # reports written under an older policy kept saying "punches are not
    # shown" beside punch counts. It is re-read from the one policy instead.
    for coaching in (report.get("sport_coaching") or {}).values():
        if isinstance(coaching, dict) and coaching.get("sport"):
            coaching["report_frame"] = counting_policy(coaching["sport"]).report_frame
    # Written at analysis time too, and the stored copy blamed the whole sport
    # for a ruleset-only gap; see core.scoring.coverage_note.
    try:
        report["scorecard"]["coverage_note"] = coverage_note(report["scorecard"]["ruleset"])
    except (KeyError, ValueError):
        pass
    response = templates.TemplateResponse(request=request, name="result.html", context={
        "request": request, "job_id": job_id, "report": report,
        "corners": _corner_labels(job),
        "names": names,
        "fight_format": _fight_format(report),
        "analysed_span": _analysed_span_summary(report),
        "analysis_build": result_check(report),
        "recording_warnings": _recording_warnings(report, job),
        "fight_footage": _fight_footage_summary(report),
        "analysed_label": _analysed_label(_analysed_span_summary(report), _fight_footage_summary(report)),
        "numbers": numbers,
        "camera_lost": _identity_lost_to_camera(report),
        "identity_failure": _identity_failure(report),
        # "Tap your fighter" after the crossings the analysis was least sure
        # about, the answers given so far, and how many earlier answers this
        # report was built with (core/crossings.py; owner, 2026-11-13).
        "crossing_questions": _crossing_questions(job_id, job),
        "identity_answers": dict(job.get("identity_answers") or {}),
        # Boxes drawn on the live page: frame -> whether it corrects who is who.
        "drawn_corrections": {str(anchor["frame"]): anchor["swapped"] for anchor in _identity_anchors(
            _crossing_questions(job_id, job), dict(job.get("identity_answers") or {})) if anchor.get("drawn")},
        "identity_anchor_count": len(job.get("identity_anchors") or []),
        # "Why this score" (core.scoring.score_explanation; audit 2026-10-14, #7).
        "score_reasons": score_explanation(report.get("scorecard"), names),
        # "Punches and knees are not counted" on taekwondo, which awards no
        # knees - the note names only what this sport actually scores.
        "withheld_families": _reported_strike_families(
            (report.get("scorecard") or {}).get("sport") or _job_sport(job) or "kickboxing"
        )["withheld_families"],
        "progress_since_last": progress_since_last,
        "fighter_setup": fighter_setup,
        "coach_drills": coach_drills,
        "drill_progress": drill_progress_by_metric,
        "moment_count": len(coaching_moments(
            report, _moment_fighters(report),
            str(report_access.get("report_tier") or ""), report_access.get("coaching_items"))),
        "identity": sport_identity(report.get("scorecard", {}).get("sport", "kickboxing")),
        "report_access": report_access,
        "analysis_quality": _analysis_quality_summary(report),
        # Built at render time rather than stored in the report, so every
        # analysis already on disk gains these sections without being re-run.
        "visuals": (report_visuals(
            report, _visual_focus(report),
            outcomes_counted=(bool((report.get("statistics") or {}).get("action_labels_available"))
                              and STRIKE_COUNTS_PUBLISHED),
        ) if identity_trusted else None),
        # The movement graphs (core/movement_graphs.py), under the same gate:
        # each one is about one named fighter.
        "graphs": movement_graphs(report, _visual_focus(report)) if identity_trusted else None,
        "can_share": can_share,
        "sharing": _sharing_state(request, job_id, _profile) if can_share else None,
        "score_withheld": score_withheld,
        "observed": (observed_summary(report)
                     if identity_trusted and not (report.get("scorecard") or {}).get("available")
                     else None),
        "kick_total": None if identity_trusted else unattributed_kick_total(report),
        # The global switch, or this sport's accuracy exam for the model that
        # made the report (core/strike_exam.py): published_families says both.
        # The one rule every page uses (core.report.strike_numbers_shown).
        "strike_counts_published": bool(published_families(
            (report.get("scorecard") or {}).get("sport") or _job_sport(job), report)),
        # Listed only while individual strike moments are published
        # (core/features.py key_moments): the totals are close, the moments are not.
        "counted_strikes": (_with_checks(job_id, _counted_strikes(report, strike_numbers_shown(
            report, (report.get("scorecard") or {}).get("sport") or _job_sport(job))))
            if feature_is_on("key_moments") else []),
        # The full "Was this right?" list and "Who went down?" stay internal
        # (owner, 2026-10-20). Customers get the short quick check below
        # instead (owner, 2026-11-24: no more hand labelling).
        "can_check_strikes": _is_admin(request),
        "quick_check": _quick_check(request, job_id, report, strike_numbers_shown(
            report, (report.get("scorecard") or {}).get("sport") or _job_sport(job)), identity_trusted, names),
        "went_down": _went_down(job_id, report),
        "ground_time": _ground_time_view(report),
        "wrong_sport": _wrong_sport(report, job),
        # Kicks or knees found in a boxing upload: a suggestion only (#19).
        "kicks_in_boxing": None if _wrong_sport(report, job) else sport_check.kicks_in_boxing(report),
        # Stats-only story card for Instagram, TikTok, WhatsApp and the rest:
        # an image made in the browser, no link and no video, so every plan.
        "share_card": _with_share_poses(share_card(report), path.parent / "tracking.jsonl") if _account(request) else None,
        # Why there is no card, so the button can say so instead of vanishing.
        "share_card_missing": (
            "account" if not _account(request)
            else "identity" if not identity_trusted
            else "no_fight" if numbers["state"] in ("no_fight", "movement_only")
            else "stats"),
        # The fight's live public links, one per fighter (story_page).
        "story_links": [
            {"side": link["side"], "name": link["name"], "url": f"{_public_base(request)}/f/{link['token']}",
             "on_profile": bool(link.get("on_profile_at"))}
            for link in (list_story_shares(job_id, _profile) if _profile is not None and _account(request) else [])
        ],
        "went_down_note": (report.get("went_down") or {}).get("note"),
        "estimate_note": counting_policy(
            (report.get("scorecard") or {}).get("sport") or _job_sport(job), report=report).estimate_note,
        "families_shown": published_families(
            (report.get("scorecard") or {}).get("sport") or _job_sport(job), report),
        # The head-to-head stat sheet and its two graphs (core/stat_sheet.py).
        # Strike rows only when the fighters were told apart and this sport's
        # counts are published - the same rule as every other count here.
        "stat_sheet": build_stat_sheet(
            report, published_families((report.get("scorecard") or {}).get("sport") or _job_sport(job), report),
            identity_trusted),
        # Only Full Contact has an obligatory kick count, so this is None for
        # every other discipline and the block simply does not render.
        "kick_minimum": kick_minimum_check(report) if identity_trusted else None,
    })
    return _result_opened(request, response, job_id)


class IdentityAnswersPayload(BaseModel):
    # ask_frame (as text) -> "A" when the box the analysis called A was the
    # person's fighter A, "B" when that box was the other fighter, or the box
    # [x1, y1, x2, y2] the person drew around their fighter A on the plain
    # still (the live page, owner 2026-11-15).
    answers: dict[str, str | list[float]]


def _box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _drawn_box(value) -> list[float] | None:
    """A box the person drew, if `value` is a sane one in picture pixels."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) and 0 <= v <= 20000 for v in (x1, y1, x2, y2)):
        return None
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


# A drawn box this close to the box the analysis called A agrees with it.
_DRAWN_AGREES_IOU = 0.5


def _identity_anchors(questions: list[dict], answers: dict) -> list[dict]:
    """Identity anchors from the person's answers, tapped letters or drawn boxes.

    A drawn box is fighter A itself; fighter B is whichever of the analysis's
    two boxes overlaps it less. It counts as a correction ("swapped": the
    analysis is re-run) unless it closely matches the box the analysis called
    A and matches it better than B's.
    """
    letters = {frame: answer for frame, answer in answers.items() if isinstance(answer, str)}
    anchors = anchors_from_answers(questions, letters)
    for question in questions:
        drawn = _drawn_box(answers.get(str(question.get("ask_frame"))))
        if drawn is None or question.get("a_box") is None or question.get("b_box") is None:
            continue
        overlap_a, overlap_b = _box_iou(drawn, question["a_box"]), _box_iou(drawn, question["b_box"])
        anchors.append({"seconds": float(question["ask_seconds"]), "frame": int(question["ask_frame"]),
                        "a_box": drawn,
                        "b_box": list(question["b_box"] if overlap_a >= overlap_b else question["a_box"]),
                        "swapped": not (overlap_a >= _DRAWN_AGREES_IOU and overlap_a > overlap_b),
                        "drawn": True})
    return sorted(anchors, key=lambda anchor: anchor["frame"])


def _crossing_questions(job_id: str, job: dict | None = None) -> list[dict]:
    """The "tap your fighter" questions for this fight, in time order.

    The finished report's, the ones the live page is asking while the
    analysis runs, and any the person already answered - an answer given
    live stays usable when the final list ranks that crossing differently.
    """
    job = job if job is not None else (get_job(job_id) or {})
    found: list = []
    if job.get("status") == "complete":
        try:
            report = json.loads(_require_completed_artifact(job_id, "report.json").read_text(encoding="utf-8"))
            found += ((report.get("tracking") or {}).get("crossings") or {}).get("questions") or []
        except (HTTPException, OSError, ValueError):
            pass
    else:
        found += job.get("crossing_questions") or []
    found += job.get("asked_questions") or []
    questions: dict[str, dict] = {}
    for question in found:
        if isinstance(question, dict) and question.get("ask_frame") is not None:
            questions.setdefault(str(question["ask_frame"]), question)
    return sorted(questions.values(), key=lambda q: float(q.get("ask_seconds") or 0.0))


@app.get("/result/{job_id}/crossing/{frame}.jpg", include_in_schema=False)
def crossing_still(request: Request, job_id: str, frame: int, plain: bool = False):
    """The picture a "tap your fighter" question is asked on, with A and B boxed.

    `plain` leaves the boxes off, for the live page, where the person draws
    their own box around their fighter (owner, 2026-11-15: the analysis's
    own boxes were often the thing that was wrong).

    Owner, 2026-11-13: fighters in the same kit were mixed up at crossings.
    The person who can see says which box is their fighter (core/crossings.py).
    """
    # Each still is a seek, a decode and a JPEG encode. A report shows at most
    # six (core/crossings.py MAX_QUESTIONS) and the live page one at a time,
    # so 60 in five minutes leaves room for reloads and stops a loop.
    _enforce_rate_limit(request, "crossing-still", 60, 300)
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    question = next((q for q in _crossing_questions(job_id, job) if int(q["ask_frame"]) == int(frame)), None)
    video_path = job.get("video_path")
    if question is None or not video_path or not Path(video_path).is_file():
        raise HTTPException(404)
    image = rotate_frame(read_frame(video_path, int(frame)), job.get("rotate_clockwise"))
    if image is None:
        raise HTTPException(404)
    red_a = (_corner_labels(job).get("A") or "").startswith("Red")
    colours = {"A": (112, 100, 255) if red_a else (255, 160, 90), "B": (255, 160, 90) if red_a else (112, 100, 255)}
    thickness = max(2, round(image.shape[0] / 240))
    scale = max(0.6, image.shape[0] / 420)
    for name, key in (() if plain else (("A", "a_box"), ("B", "b_box"))):
        x1, y1, x2, y2 = (int(round(v)) for v in question[key])
        cv2.rectangle(image, (x1, y1), (x2, y2), colours[name], thickness)
        # A filled tag with the letter, readable on a phone-sized picture.
        (text_w, text_h), base = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        tag_y = y1 + text_h + 2 * base + thickness
        cv2.rectangle(image, (x1, y1), (x1 + text_w + 4 * thickness, tag_y), colours[name], -1)
        cv2.putText(image, name, (x1 + 2 * thickness, tag_y - base - thickness), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), thickness)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(500)
    response = Response(content=data.tobytes(), media_type="image/jpeg")
    response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.post("/api/identity-answers/{job_id}", dependencies=[Depends(require_csrf)])
def save_identity_answers(request: Request, job_id: str, payload: IdentityAnswersPayload):
    """Keep the person's "tap your fighter" answers for this fight."""
    _enforce_rate_limit(request, "identity-answers", 60, 300)
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    questions = {str(q["ask_frame"]): q for q in _crossing_questions(job_id, job)}
    asked = set(questions)
    answers = dict(job.get("identity_answers") or {})
    kept = {str(q["ask_frame"]): q for q in (job.get("asked_questions") or [])}
    for frame, answer in payload.answers.items():
        if str(frame) not in asked:
            continue
        value = _drawn_box(answer) if isinstance(answer, list) else str(answer).upper()
        if value is None or (isinstance(value, str) and value not in {"A", "B"}):
            continue
        answers[str(frame)] = value
        kept[str(frame)] = questions[str(frame)]
    update_job(job_id, {"identity_answers": answers, "asked_questions": list(kept.values())})
    swapped = sum(anchor["swapped"] for anchor in _identity_anchors(
        [questions[frame] for frame in answers if frame in questions], answers))
    return {"answers": answers, "answered": len([f for f in answers if f in asked]), "asked": len(asked),
            "swapped": swapped}


@app.post("/api/identity-fix/{job_id}", dependencies=[Depends(require_csrf)])
def fix_identity(request: Request, job_id: str):
    """Analyse the fight again with the person's answers pinned in.

    Each answer re-locks A and B at that moment (core/crossings.py
    anchors_from_answers, IdentityManager.apply_person_assignment). Not
    charged again: it is the same fight, corrected.
    """
    _enforce_rate_limit(request, "analysis-restart", 12, 600)
    job = _authorized_job(request, job_id)
    if not job:
        raise HTTPException(404)
    if job.get("status") in {"queued", "running"}:
        return _analysis_started_response(request, job_id)
    if job.get("status") != "complete":
        raise HTTPException(409, "This fight has no finished report to correct yet.")
    questions = _crossing_questions(job_id, job)
    new = _identity_anchors(questions, dict(job.get("identity_answers") or {}))
    if not any(anchor["swapped"] for anchor in new):
        return {"rerun": False, "message": "Every answer agreed with the analysis, so there is nothing to fix."}
    fighter_a_box, fighter_b_box = job.get("fighter_a_box"), job.get("fighter_b_box")
    if not isinstance(fighter_a_box, list) or len(fighter_a_box) != 4 or not isinstance(fighter_b_box, list) \
            or len(fighter_b_box) != 4:
        raise HTTPException(409, "This fight's fighter selection is not stored, so it cannot be corrected here.")
    capacity = _require_analysis_capacity()
    # Earlier answers stay pinned; an answer about the same frame replaces it.
    kept = [anchor for anchor in (job.get("identity_anchors") or [])
            if int(anchor.get("frame", -1)) not in {anchor_new["frame"] for anchor_new in new}]
    anchors = sorted(kept + new, key=lambda anchor: int(anchor["frame"]))
    update_job(job_id, {"identity_anchors": anchors, "identity_answers": {}, "asked_questions": []})
    job = get_job(job_id) or job
    req = _analysis_request(job_id, job, fighter_a_box, fighter_b_box, job.get("focus_fighter") or "A")
    try:
        prepare_job_run(job_id, {
            "message": _deferred_analysis_message() if capacity["deferred"] else "Fixing who is who with your answers",
        })
    except AnalysisStateNotPersisted as exc:
        LOGGER.error("analysis_queue_not_persisted job_id=%s", job_id, exc_info=exc)
        raise HTTPException(503, "WarriorIQ could not queue the correction. Your answers are kept.") from exc
    analysis_run_id = str((get_job(job_id) or {}).get("analysis_run_id") or "")
    if SETTINGS.analysis_worker_mode == "inprocess":
        executor.submit(_run_job, job_id, req, analysis_run_id)
    else:
        _wake_analysis_worker(job_id)
    record_security_event("identity_fix_requested", account_id=(job.get("account_id") or None),
                          metadata={"anchors": len(anchors), "swapped": sum(a["swapped"] for a in anchors)})
    return {"rerun": True, "progress_url": f"/progress/{job_id}"}


@app.get("/result/{job_id}/report.json", include_in_schema=False)
def download_report_json(request: Request, job_id: str):
    """Hand the owner their own analysis, as the file the analyser wrote.

    Everything measured about a fight already exists as one JSON document on
    disk - it is what the report page renders from - and there was no way to
    get a copy of it. That matters in three ways, in increasing order of how
    often it comes up:

      * it is the reader's own data, and an account export exists for the
        account but not for the analyses inside it;
      * a coach who wants the numbers in a spreadsheet has to retype them off
        a page that deliberately shows fewer of them than it holds;
      * and when an analysis comes out wrong, the report is the evidence. Not
        being able to send it means describing it instead, which is how
        "tracking was bad on the red corner" ends up standing in for four
        hundred frames of measurement.

    Owner only, through the same check the report page uses, and no-store:
    this is somebody's footage measured, not a public document.
    """
    if not _authorized_job(request, job_id):
        raise HTTPException(404)
    path = _require_completed_artifact(job_id, "report.json")
    if not path.exists():
        raise HTTPException(404, "Fight report not found")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(404, "Fight report not found") from None
    return Response(
        json.dumps(_without_hardware(report), indent=1), media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="warrioriq-{job_id}.json"',
            "Cache-Control": "no-store",
        },
    )


def _without_hardware(report: dict) -> dict:
    """The owner's report without the machine it ran on.

    Which graphics card analysed a fight, and where its model files sit on
    that machine, is operations detail: it stays in the worker's logs and the
    stored report, and is not handed out. Only whether a graphics card was used
    is kept, because that is what explains the speed.
    """
    performance = report.get("performance")
    if isinstance(performance, dict):
        gpu = performance.pop("gpu", None)
        if gpu is not None:
            performance["compute"] = "processor" if str(gpu).upper() == "CPU" else "graphics card"
        model = performance.get("pose_model")
        if isinstance(model, str):
            performance["pose_model"] = Path(model).name
        performance.pop("vram_free_at_start", None)
    return report


@app.post("/api/sport-check", dependencies=[Depends(require_csrf)])
def check_sport(request: Request, payload: SportCheckPayload):
    """Name the sport in three frames from the chosen video, before upload.

    Advisory and off unless a provider is configured (core/sport_check.py).
    The frames are forwarded to that provider and never stored here.
    """
    if sport_check.provider() is None:
        return {"available": False}
    if not _account(request):
        raise HTTPException(401, "Sign in first")
    _enforce_rate_limit(request, "sport_check", 20, 600)
    if payload.sport not in SPORTS:
        raise HTTPException(400, "Unknown sport")
    try:
        images = sport_check.decode_frames(payload.frames)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, "Invalid frames") from exc
    result = sport_check.verdict(payload.sport, sport_check.detect_sport(images))
    if result.get("detected"):
        result["detected_label"] = RULESET_SPORTS[result["detected"]]
        result["chosen_label"] = RULESET_SPORTS[payload.sport]
    return {"available": True, **result}


@app.post("/api/strike-check/{job_id}", dependencies=[Depends(require_csrf)])
def check_counted_strike(request: Request, job_id: str, payload: StrikeCheckPayload):
    """One tap on a counted strike: right, not a strike, or another type.

    Stored in the annotations table beside full corrections - one row per
    fight and moment, no new schema - marked source "strike_check" so it can
    be told apart. Administrators, and since 2026-11-24 the fight's owner
    through the report's quick check (_may_check_strikes): these answers are
    how accuracy is measured without anyone labelling by hand. They never
    change the report. From policy version 2026-11-25 they may also train
    strike counting, within app/quick_check_training.py's rules.
    """
    _enforce_rate_limit(request, "strike_checks", 300, 300)
    if not _may_check_strikes(request, job_id):
        raise HTTPException(403, "Not available.")
    fighter = payload.fighter.upper()
    family = payload.family.lower()
    verdict = payload.verdict.lower()
    if (not math.isfinite(payload.seconds) or payload.seconds < 0
            or fighter not in {"A", "B"} or family not in {"punch", "kick", "knee"}
            or verdict not in STRIKE_CHECK_VERDICTS):
        raise HTTPException(400, "Invalid answer")
    report_path = _require_completed_artifact(job_id, "report.json")
    if not report_path.exists():
        raise HTTPException(404, "Fight report not found")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    counted = [row for row in _counted_strikes(report, (family,))
               if row["fighter"] == fighter and abs(row["seconds"] - payload.seconds) <= 0.05]
    if not counted:
        raise HTTPException(404, "No counted strike at that moment")
    seconds = round(counted[0]["seconds"], 3)
    if verdict == "right":
        truth = family
    elif verdict in {"punch", "kick", "knee"}:
        truth = verdict
    else:
        truth = "none"
    predicted = {"fighter": fighter, "family": family, "technique": family}
    corrected = {"fighter": fighter, "family": truth, "technique": truth,
                 "verdict": verdict, "source": "strike_check"}
    save_annotation(job_id, seconds, report.get("setup", {}).get("ruleset", "K1"), predicted, corrected)
    return {"saved": True, "seconds": seconds, "verdict": verdict}


def _strike_checks(job_id: str) -> dict[tuple[str, float], str]:
    """This fight's one-tap answers, keyed by (fighter, seconds)."""
    out = {}
    for item in get_annotations(job_id):
        corrected = item.get("corrected") or {}
        if corrected.get("source") == "strike_check":
            out[(corrected.get("fighter"), round(float(item["event_time"]), 3))] = corrected.get("verdict")
    return out


@app.post("/api/down-check/{job_id}", dependencies=[Depends(require_csrf)])
def check_went_down(request: Request, job_id: str, payload: DownCheckPayload):
    """One tap on a moment someone went down: fighter A, fighter B, or nobody.

    The analysis finds these moments but cannot yet tell who went down (see
    core/ground.py), so the owner's answer is the only attribution there is.
    Stored like a strike check, marked source "down_check".
    """
    _enforce_rate_limit(request, "down_checks", 120, 300)
    if not _account(request) or not _authorized_job(request, job_id) or not _is_admin(request):
        raise HTTPException(403, "Not available.")
    verdict = payload.verdict if payload.verdict in {"A", "B"} else payload.verdict.lower()
    if not math.isfinite(payload.seconds) or payload.seconds < 0 or verdict not in DOWN_CHECK_VERDICTS:
        raise HTTPException(400, "Invalid answer")
    report_path = _require_completed_artifact(job_id, "report.json")
    if not report_path.exists():
        raise HTTPException(404, "Fight report not found")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    found = [row for row in _went_down(job_id, report) if abs(row["seconds"] - payload.seconds) <= 0.05]
    if not found:
        raise HTTPException(404, "No moment at that time")
    seconds = round(found[0]["seconds"], 3)
    save_annotation(job_id, seconds + DOWN_CHECK_TIME_OFFSET, report.get("setup", {}).get("ruleset", "K1"),
                    {"event": "went_down"}, {"went_down": verdict, "source": "down_check"})
    return {"saved": True, "seconds": seconds, "verdict": verdict}


def _down_checks(job_id: str) -> dict[float, str]:
    """This fight's answers on who went down, keyed by the moment's seconds."""
    out = {}
    for item in get_annotations(job_id):
        if is_down_check(item):
            out[round(float(item["event_time"]) - DOWN_CHECK_TIME_OFFSET, 3)] = item["corrected"].get("went_down")
    return out


@app.post("/api/annotations/{job_id}", dependencies=[Depends(require_csrf)])
def annotate_event(request: Request, job_id: str, payload: AnnotationPayload):
    # Every correction writes an .npz sequence to disk, so this is the one
    # authenticated endpoint that grows storage without an upload. The cap
    # is deliberately high: labelling a round legitimately means dozens of
    # saves in a few minutes, and blocking that would cost real data.
    _enforce_rate_limit(request, "annotations", 300, 300)
    if not _account(request) or not _authorized_job(request, job_id) or not _request_plan(request).get("can_correct"):
        raise HTTPException(403, "Evidence corrections are available with a complete-report plan.")
    report_path = _require_completed_artifact(job_id, "report.json")
    if not report_path.exists():
        raise HTTPException(404, "Fight report not found")
    fighter = payload.fighter.upper()
    target = payload.target.lower()
    outcome = payload.outcome.lower()
    technique = payload.technique.lower().strip().replace(" ", "_")
    contact_time = payload.event_time if payload.contact_time is None else payload.contact_time
    if (
        not math.isfinite(payload.event_time) or payload.event_time < 0
        or not math.isfinite(contact_time) or contact_time < 0
        or fighter not in {"A", "B"}
        or target not in {"head", "body", "leg", "none"}
        or outcome not in {"clean", "blocked", "checked", "missed", "uncertain"}
        or technique not in ANNOTATION_TECHNIQUES
    ):
        raise HTTPException(400, "Invalid correction")
    if technique == "none":
        family, limb, target, outcome = "none", "none", "none", "uncertain"
    else:
        family = "knee" if "knee" in technique else "kick" if "kick" in technique else "punch"
        side = "left" if technique.startswith("left_") else "right" if technique.startswith("right_") else ""
        limb = f"{side + '_' if side else ''}{'knee' if family == 'knee' else 'leg' if family == 'kick' else 'hand'}"
    corrected = {"fighter": fighter, "technique": technique, "target": None if target == "none" else target,
                 "outcome": outcome, "family": family, "limb": limb, "contact_time": float(contact_time)}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    refresh_identity_integrity(report)
    if not report.get("integrity", {}).get("identity_evidence_trusted", True):
        raise HTTPException(409, "Choose the fighters again before correcting action evidence.")
    predicted = _prediction_at(report, payload.event_time)
    if predicted is None and not payload.manual:
        raise HTTPException(404, "No analysed action exists at that time")
    segment_end = float(report.get("setup", {}).get("end_seconds") or (
        float(report.get("setup", {}).get("start_seconds", 0))
        + float(report.get("performance", {}).get("segment_duration_seconds", 0))
    ))
    if contact_time > segment_end + 0.05:
        raise HTTPException(400, "The exact contact time is outside the analysed segment")
    if predicted is None:
        if payload.event_time > segment_end + 0.05:
            raise HTTPException(400, "The label time is outside the analysed segment")
        predicted = {"fighter": fighter, "technique": "none", "target": None,
                     "outcome": "uncertain", "family": "none", "limb": "none"}
    annotation_id = save_annotation(job_id, payload.event_time, report.get("setup", {}).get("ruleset", "K1"), predicted, corrected)
    profile = get_profile(_profile_id(request))
    training_consent = bool(profile and profile.get("allow_model_training"))
    # Never from footage with anyone under 18, as the upload's own training
    # box already is (2026-11-15: the homepage promises it). Only a fight
    # uploaded as "all 18 or over" is exported; an unknown answer is not.
    job_state = get_job(job_id) or {}
    adults_only = job_state.get("minor_permission_status") == "no_minors"
    sequence_path = export_sequence(
        job_id, annotation_id, corrected, contact_time,
        tracking_path=report_path.parent / "tracking.jsonl",
        source_fight_id=job_state.get("source_video_sha256"),
    ) if training_consent and adults_only else None
    set_annotation_sequence(annotation_id, sequence_path)
    return {
        "ok": True, "annotation_id": annotation_id,
        "sequence_exported": bool(sequence_path), "training_consent": training_consent,
        "corrected": corrected,
    }


def _review_candidates(report: dict, mode: str = "dataset") -> list[dict]:
    """Collapse burst duplicates while retaining every distinct action hypothesis."""
    if mode == "scorecard":
        ruleset = report.get("setup", {}).get("ruleset", "K1")
        scoring_events: list[StrikeEvent] = []
        for item in report.get("events", []):
            try:
                event_time = float(item.get("peak_time"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(event_time) or event_time < 0 or item.get("technique") == "none":
                continue
            event = _strike_from_dict(item)
            if is_verified_scoring_event(event, ruleset):
                scoring_events.append(event)
        deduplicated, _ = deduplicate_scoring_events(scoring_events)
        return [event.to_dict() for event in deduplicated]

    selected: list[dict] = []
    for event in sorted(report.get("events", []), key=lambda item: float(item.get("peak_time", 0))):
        try:
            event_time = float(event.get("peak_time"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(event_time) or event_time < 0 or event.get("technique") == "none":
            continue
        item = dict(event)
        if selected and item.get("fighter") == selected[-1].get("fighter") and event_time - float(selected[-1].get("peak_time", 0)) < 0.30:
            current_score = float(item.get("confidence", 0)) + float(item.get("contact_confidence", 0))
            kept_score = float(selected[-1].get("confidence", 0)) + float(selected[-1].get("contact_confidence", 0))
            if current_score > kept_score:
                selected[-1] = item
            continue
        selected.append(item)
    # Highest confidence first. The page shows 40 at a time, and chronological
    # order made that a random-quality sample - on a real session 27 of 30 were
    # rejected. Confidence only became worth sorting on once it stopped
    # saturating at 0.94 for nearly every candidate; now it spreads across
    # 0.44-0.91, so the strongest hypotheses get the labelling time.
    def _rank(item: dict) -> float:
        # A null confidence is not a zero-confidence event, it is an event
        # nobody scored - a manually added label carries no confidence at all.
        # float(None) raised here and took the whole labelling page with it.
        total = 0.0
        for key in ("confidence", "contact_confidence"):
            try:
                value = item.get(key)
                total += float(value) if value is not None else 0.0
            except (TypeError, ValueError):
                continue
        return total

    selected.sort(key=_rank, reverse=True)
    return selected


@app.get("/review/{job_id}", response_class=HTMLResponse)
def review_evidence_page(request: Request, job_id: str, page: int = 1, mode: str = "scorecard"):
    if not _account(request) or not _authorized_job(request, job_id) or not _request_plan(request).get("can_correct"):
        raise HTTPException(403, "Evidence review is available with a complete-report plan.")
    report_path = _require_completed_artifact(job_id, "report.json")
    if not report_path.exists():
        raise HTTPException(404)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    refresh_identity_integrity(report)
    if not report.get("integrity", {}).get("identity_evidence_trusted", True):
        return RedirectResponse(f"/select/{job_id}", status_code=303)
    mode = "dataset" if mode == "dataset" else "scorecard"
    all_candidates = _review_candidates(report, mode)
    annotations = [item for item in get_annotations(job_id) if not is_down_check(item) and not is_guard_check(item)]
    annotation_map = {f"{float(item['event_time']):.3f}": item for item in annotations}
    per_page = 40
    page_count = max(1, math.ceil(len(all_candidates) / per_page))
    current_page = max(1, min(int(page), page_count))
    start = (current_page - 1) * per_page
    reviewed_total = len({key for key in annotation_map if any(abs(float(key) - float(item.get('peak_time', -999))) <= .02 for item in all_candidates)})
    return templates.TemplateResponse(request=request, name="review.html", context={
        "request": request,
        "job_id": job_id,
        "report": report,
        "candidates": all_candidates[start:start + per_page],
        "candidate_total": len(all_candidates),
        "reviewed_total": reviewed_total,
        "remaining_total": max(0, len(all_candidates) - reviewed_total),
        "annotations": annotation_map,
        "annotation_techniques": ANNOTATION_TECHNIQUES,
        "page": current_page,
        "page_count": page_count,
        "mode": mode,
        "review": get_fight_review(job_id),
    })


@app.post("/review/{job_id}/complete", dependencies=[Depends(require_csrf)])
def complete_evidence_review(
    request: Request,
    job_id: str,
    complete: bool = Form(False),
    mode: str = Form("dataset"),
):
    account = _account(request)
    fight = get_fight(job_id)
    if not account or not fight or int(fight["profile_id"]) != int(account["profile_id"]) or not _request_plan(request).get("can_correct"):
        raise HTTPException(403)
    if complete:
        mode = "dataset" if mode == "dataset" else "scorecard"
        report_path = _require_completed_artifact(job_id, "report.json")
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        refresh_identity_integrity(report)
        if not report.get("integrity", {}).get("identity_evidence_trusted", True):
            return RedirectResponse(f"/select/{job_id}", status_code=303)
        candidates = _review_candidates(report, mode)
        reviewed_times = [float(item["event_time"]) for item in get_annotations(job_id)
                          if not is_down_check(item) and not is_guard_check(item)]
        remaining = [item for item in candidates if not any(abs(float(item["peak_time"]) - value) <= .02 for value in reviewed_times)]
        if remaining:
            raise HTTPException(409, f"Review the remaining {count_of(len(remaining), 'candidate')} before completing the fight.")
    current_status = get_fight_review(job_id).get("status", "in_progress")
    if not complete:
        next_status = "in_progress"
    elif mode == "dataset" or current_status == "complete":
        next_status = "complete"
    else:
        next_status = "scorecard_complete"
    set_fight_review_status(job_id, int(account["profile_id"]), next_status)
    return RedirectResponse(f"/result/{job_id}", status_code=303)


@app.get("/validation", response_class=HTMLResponse)
def validation_page(request: Request):
    """Model-validation counts, for whoever is building this.

    Not linked from anywhere in the site. It reports label counts, dataset
    splits and whether the action model is release ready - true things, and
    meaningless to a fighter, who reads "0 labels, not release ready" as a
    verdict on the product they are being asked to pay for. Signing in is the
    gate rather than an admin role, because no such role exists here and
    inventing one to hide a page would be the wrong way round.
    """
    if not _account(request):
        raise HTTPException(404)
    profile_id = _profile_id(request)
    owned_jobs = {fight["job_id"] for fight in list_fights(profile_id)} if profile_id is not None else set()
    annotations = [item for item in list_annotations()
                   if item["job_id"] in owned_jobs and not is_strike_check(item) and not is_down_check(item)
                   and not is_guard_check(item)]
    dataset = audit_dataset_split(DATASET / "sequences", DATASET / "untouched_test")
    summary = accuracy_summary(annotations)
    end_to_end = assess_end_to_end_validation(end_to_end_metadata(summary))
    return templates.TemplateResponse(request=request, name="validation.html", context={
        "request": request,
        "summary": summary,
        "annotations": annotations,
        "dataset": dataset,
        "end_to_end": end_to_end,
    })


def _build_replay_chapters(
    report: dict,
    focus: str,
    fighter_filter: str | None = None,
    family_filter: str | None = None,
    outcome_filter: str | None = None,
) -> tuple[list[dict], str]:
    """Build useful replay navigation without turning candidates into facts."""
    focus = focus if focus in {"A", "B", "BOTH"} else "BOTH"
    fighter_filter = fighter_filter if fighter_filter in {"A", "B"} else None
    family_filter = family_filter if family_filter in {"punch", "kick"} else None
    outcome_filter = outcome_filter if outcome_filter in {"landed", "missed", "blocked", "evaded"} else None
    filtered = any((fighter_filter, family_filter, outcome_filter))
    source_events = report.get("event_feed", []) if filtered else report.get("key_moments", [])
    verified = []
    for event in source_events:
        if filtered and event.get("verification") != "verified":
            continue
        if fighter_filter and event.get("fighter") != fighter_filter:
            continue
        if family_filter and event.get("family") != family_filter:
            continue
        if outcome_filter and event.get("outcome") != outcome_filter:
            continue
        if not fighter_filter and focus != "BOTH" and event.get("fighter") != focus:
            continue
        try:
            event_time = float(event.get("time_seconds", event.get("peak_time")))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(event_time) or event_time < 0:
            continue
        technique = str(event.get("technique") or "verified action").replace("_", " ").title()
        outcome = str(event.get("outcome") or "verified").replace("_", " ").title()
        verified.append({
            "time": round(event_time, 3),
            "lead_seconds": 1.0,
            "label": f"{event_time:.2f}s · Fighter {event.get('fighter', focus)} · {technique}",
            "detail": outcome,
            "kind": "verified_action",
        })
    if verified:
        return verified[:8], "verified_actions"

    setup = report.get("setup", {})
    performance = report.get("performance", {})
    start = float(setup.get("start_seconds", 0.0) or 0.0)
    end_value = setup.get("end_seconds")
    end = float(end_value) if isinstance(end_value, (int, float)) else start + float(performance.get("segment_duration_seconds", 0.0) or 0.0)
    if not math.isfinite(end) or end <= start:
        end = start + 1.0

    chapters: list[dict] = []
    labels = ("Opening", "Early section", "Middle section", "Closing section")
    fractions = (0.0, .25, .50, .75)
    # strict, because these two must stay the same length: adding a fifth
    # label and forgetting a fifth fraction would silently drop a chapter
    # rather than say anything.
    for label, fraction in zip(labels, fractions, strict=True):
        moment = start + (end - start) * fraction
        if chapters and moment - chapters[-1]["time"] < 2.0:
            continue
        chapters.append({
            "time": round(moment, 3),
            "lead_seconds": 0.0,
            "label": f"{label} · {moment:.1f}s",
            "detail": f"Fighter {focus} skeleton chapter" if focus != "BOTH" else "Skeleton replay chapter",
            "kind": "movement_chapter",
        })
    return chapters, "movement_chapters"


@app.get("/replay/{job_id}", response_class=HTMLResponse)
def replay_page(
    request: Request,
    job_id: str,
    fighter: str | None = None,
    family: str | None = None,
    outcome: str | None = None,
):
    if not _authorized_job(request, job_id):
        return _job_page_refused(request)
    path = _require_completed_artifact(job_id, "report.json")
    if not path.exists():
        raise HTTPException(404)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["video_removed"] = _video_removed(job_id)
    if "key_moments" not in report:
        report["key_moments"] = [e for e in report.get("events", []) if e.get("outcome") in {"clean", "likely_landed"} and float(e.get("confidence", 0)) >= .72 and float(e.get("contact_confidence", 0)) >= .62][:18]
    _apply_report_annotations(report, [])
    refresh_identity_integrity(report)
    identity_safe = bool(report.get("integrity", {}).get("identity_evidence_trusted", True))
    focus = report.get("video", {}).get("focus_fighter") or report.get("video", {}).get("analysis_target", "BOTH")
    replay_chapters, replay_mode = _build_replay_chapters(
        report, focus,
        fighter.upper() if fighter else None,
        family.lower() if family else None,
        outcome.lower() if outcome else None,
    )
    sport = (report.get("scorecard") or {}).get("sport") or _job_sport(_authorized_job(request, job_id) or {})
    policy = counting_policy(sport, report=report)
    if replay_mode == "movement_chapters" and strike_numbers_shown(report, sport) and feature_is_on("key_moments"):
        # The report lists every counted strike ("Watch every counted strike")
        # while this page said no action had passed. The same list is offered
        # here, labelled as what it is: automatic counts, estimates.
        counted = _counted_strikes(report, published_families(sport, report))
        replay_names = _fighter_names(request, _authorized_job(request, job_id) or {}, report)
        if fighter and fighter.upper() in {"A", "B"}:
            counted = [row for row in counted if row["fighter"] == fighter.upper()]
        if family and family.lower() in {"punch", "kick", "knee"}:
            counted = [row for row in counted if row["family"] == family.lower()]
        if counted:
            replay_chapters = [{
                "time": round(row["seconds"], 3), "lead_seconds": 1.0,
                "label": f"{row['clock']} · {replay_names.get(row['fighter'], 'Fighter ' + row['fighter'])} · {row['family'].title()}",
                "detail": "Counted automatically (estimate)", "kind": "counted_strike",
            } for row in counted[:200]]
            replay_mode = "counted_strikes"
    _pin_sport_to_fight(request, (report.get("scorecard") or {}).get("sport"))
    plan = _request_plan(request)
    return templates.TemplateResponse(
        request=request,
        name="replay.html",
        context={
            "request": request, "job_id": job_id, "report": report,
            "identity_safe": identity_safe,
            # A removed video gets a sentence, not an empty player with a
            # media error (QA, 2026-10-11).
            "video_removed": report["video_removed"],
            "video_retention_days": SETTINGS.saved_video_retention_days,
            # The turn the analysis decoded the video with: its skeletons are
            # in the turned frame, the browser plays the file as filmed.
            "replay_turn": quarter_turn(((report.get("video") or {}).get("orientation") or {}).get(
                "rotated_clockwise", (_authorized_job(request, job_id) or {}).get("rotate_clockwise"))),
            "replay_chapters": replay_chapters,
            "replay_mode": replay_mode,
            # Totals are in the report even while the moments are not listed.
            "strike_totals_shown": bool(strike_numbers_shown(report, sport)),
            # The report's coaching points that carry moments, as cards beside
            # the skeleton video. Same identity and plan rules as the report.
            "moments": coaching_moments(report, _moment_fighters(report),
                                        str(plan.get("report_tier") or ""), plan.get("coaching_items")),
            "names": _fighter_names(request, _authorized_job(request, job_id) or {}, report),
            # Skeleton colours follow the corners, as on the report.
            "corners": _corner_labels(_authorized_job(request, job_id) or {}),
            # The strike-marking tool is internal (admins only, 2026-10-20).
            "can_mark_strikes": _is_admin(request),
            "counting_policy": policy.as_dict(),
            "evidence_filter": " · ".join(
                value.replace("_", " ").title()
                for value in (fighter, family, outcome) if value
            ),
        },
    )


STRIKE_MARKS_FILE = "strike_marks.json"


def _strike_marks_path(job_id: str) -> Path:
    """The fight's own folder, not one analysis run: re-running the analysis
    keeps the marks, and deleting the fight removes them with the folder."""
    directory = (OUTPUTS / job_id).resolve()
    if directory.parent != OUTPUTS.resolve():
        raise HTTPException(404)
    return directory / STRIKE_MARKS_FILE


def _read_strike_marks(job_id: str) -> dict:
    try:
        stored = json.loads(_strike_marks_path(job_id).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"marks": [], "covered_seconds": 0.0}
    return stored if isinstance(stored, dict) else {"marks": [], "covered_seconds": 0.0}


def _strike_marks_comparison(report: dict, stored: dict) -> dict:
    # Every family, published or not: this page measures the detector itself,
    # so the owner sees everything it counted, labelled as automatic.
    return strike_marks.compare(stored.get("marks") or [], _counted_strikes(report, strike_marks.FAMILIES),
                                float(stored.get("covered_seconds") or 0.0))


@app.get("/mark/{job_id}", response_class=HTMLResponse)
def strike_marks_page(request: Request, job_id: str):
    """Watch the fight and tap each strike as it is thrown (2026-10-20).

    The person's marks are the answer the strike counter is measured against:
    how many counted strikes are real, and how many real ones it missed.

    Internal: WarriorIQ's own admins, on fights they own. The owner,
    2026-10-20: the product a customer gets does no manual work, so no
    customer is ever asked to mark anything. Anyone else gets the same answer
    as a fight that is not theirs.
    """
    if not _account(request) or not _authorized_job(request, job_id) or not _is_admin(request):
        return _job_page_refused(request)
    report = json.loads(_require_completed_artifact(job_id, "report.json").read_text(encoding="utf-8"))
    stored = _read_strike_marks(job_id)
    span = _analysed_span_summary(report) or {}
    return templates.TemplateResponse(request=request, name="mark.html", context={
        "request": request, "job_id": job_id,
        "names": _fighter_names(request, _authorized_job(request, job_id) or {}, report),
        "video_removed": _video_removed(job_id),
        "start_seconds": float(span.get("start_seconds") or 0.0),
        "marks": stored.get("marks") or [],
        "covered_seconds": float(stored.get("covered_seconds") or 0.0),
        "comparison": _strike_marks_comparison(report, stored),
    })


@app.post("/api/strike-marks/{job_id}", dependencies=[Depends(require_csrf)])
def save_strike_marks(request: Request, job_id: str, payload: StrikeMarksPayload):
    """Every mark on this fight, saved whole after each tap, and the comparison."""
    _enforce_rate_limit(request, "strike_marks", 600, 300)
    if not _account(request) or not _authorized_job(request, job_id) or not _is_admin(request):
        raise HTTPException(403, "Not available.")
    report = json.loads(_require_completed_artifact(job_id, "report.json").read_text(encoding="utf-8"))
    span = _analysed_span_summary(report) or {}
    try:
        marks = strike_marks.clean_marks(payload.marks, span.get("duration_seconds"))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    if not (math.isfinite(payload.covered_seconds) and math.isfinite(payload.playback_rate)):
        raise HTTPException(400, "Invalid answer")
    previous = _read_strike_marks(job_id)
    stored = {
        "marks": marks,
        # Only ever grows: going back to re-watch does not shrink what was seen.
        "covered_seconds": round(max(float(previous.get("covered_seconds") or 0.0),
                                     max(0.0, payload.covered_seconds),
                                     max((mark["t"] for mark in marks), default=0.0)), 2),
        "playback_rate": round(min(4.0, max(0.1, payload.playback_rate)), 2),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path = _strike_marks_path(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(stored), encoding="utf-8")
    os.replace(staged, path)
    return {"saved": len(marks), "comparison": _strike_marks_comparison(report, stored)}


def _tracking_response_chunks(path: Path):
    """Keep server memory bounded instead of rebuilding an entire replay array."""
    yield b'{"frames":['
    chunks = []
    size = 0
    first = True
    with path.open("rb") as handle:
        for line in handle:
            try:
                json.loads(line)
            except (ValueError, UnicodeError):
                continue
            chunk = (b"" if first else b",") + line.strip()
            first = False
            chunks.append(chunk)
            size += len(chunk)
            if size >= 64 * 1024:
                yield b"".join(chunks)
                chunks.clear()
                size = 0
    if chunks:
        yield b"".join(chunks)
    yield b"]}"


@app.get("/api/tracking/{job_id}")
def tracking_data(request: Request, job_id: str, run: str | None = None):
    if not _authorized_job(request, job_id):
        raise HTTPException(404)
    path = _require_completed_artifact(job_id, "tracking.jsonl")
    if run and path.parent.name != run:
        raise HTTPException(409, "This fight has a newer analysis. Open its current report to replay it.")
    return StreamingResponse(_tracking_response_chunks(path), media_type="application/json")


@app.get("/fighter-portrait/{job_id}/{fighter}")
def fighter_portrait(request: Request, job_id: str, fighter: str):
    if not _authorized_job(request, job_id):
        raise HTTPException(404)
    fighter = fighter.upper()
    if fighter not in {"A", "B"}:
        raise HTTPException(404)
    path = OUTPUTS / job_id / f"fighter_{fighter}.jpg"
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg")


def _video_path_for(job_id: str) -> Path:
    """Where this fight's original video is, or would be (same as /media)."""
    job = get_job(job_id)
    if job and job.get("video_path"):
        return Path(job["video_path"])
    fight = get_fight(job_id)
    return Path(fight["video_path"]) if fight and fight.get("video_path") else Path("missing")


def _video_removed(job_id: str) -> bool:
    """True when the video behind this report is gone: removed after the
    retention period, deleted by its owner, or missing from disk. The report
    survives; the replay and anything that needs the video cannot."""
    fight = get_fight(job_id)
    if fight and fight.get("video_deleted_at"):
        return True
    try:
        return not _video_path_for(job_id).is_file()
    except OSError:
        return True


def _media_signature(job_id: str, expires: int) -> str:
    message = f"{job_id}:{int(expires)}".encode("utf-8")
    return hmac.new(SETTINGS.media_signing_key.encode("utf-8"), message, hashlib.sha256).hexdigest()[:32]


def _signed_media_url(job_id: str, now: float | None = None) -> str | None:
    """A CDN address for this fight's video, or None when no CDN is configured."""
    if not (SETTINGS.media_cdn_base_url and SETTINGS.media_signing_key):
        return None
    period = max(60, int(SETTINGS.media_url_seconds))
    now = time.time() if now is None else now
    # Rounded up to the next whole period, plus one: the URL is the same for
    # every request in a period (so the CDN copy is reused) and never has less
    # than one period left to run.
    expires = (int(now) // period + 2) * period
    return (f"{SETTINGS.media_cdn_base_url}/media-signed/{quote(job_id)}"
            f"?exp={expires}&sig={_media_signature(job_id, expires)}")


def _media_path(job_id: str) -> Path:
    job = get_job(job_id)
    if job:
        path = Path(job["video_path"])
    else:
        fight = get_fight(job_id)
        path = Path(fight["video_path"]) if fight else Path("missing")
    if not path.exists():
        raise HTTPException(404)
    return playback_file(path)


@app.get("/media-signed/{job_id}", include_in_schema=False)
def media_signed(job_id: str, exp: int = 0, sig: str = ""):
    """The video behind a signed CDN address (_signed_media_url).

    No session: a CDN pulling it has none. The signature and the expiry are
    the authorisation, checked in constant time; anything else is a 404, so an
    address cannot be probed for whether a fight exists.
    """
    if not (SETTINGS.media_cdn_base_url and SETTINGS.media_signing_key):
        raise HTTPException(404)
    if int(exp) < time.time() or not hmac.compare_digest(str(sig), _media_signature(job_id, int(exp))):
        raise HTTPException(404)
    path = _media_path(job_id)
    # Public, because the address itself is the secret and it expires; the CDN
    # may keep it until then and serve every seek from its edge.
    remaining = max(0, int(exp) - int(time.time()))
    return FileResponse(path, headers={"Cache-Control": f"public, max-age={remaining}, immutable",
                                       "X-Robots-Tag": "noindex, nofollow"})


@app.get("/media/{job_id}")
def media(request: Request, job_id: str):
    if not _authorized_job(request, job_id):
        raise HTTPException(404)
    signed = _signed_media_url(job_id)
    if signed:
        return RedirectResponse(signed, status_code=302, headers={"Cache-Control": "private, no-store"})
    job = get_job(job_id)
    if job:
        path = Path(job["video_path"])
    else:
        fight = get_fight(job_id)
        path = Path(fight["video_path"]) if fight else Path("missing")
    if not path.exists():
        raise HTTPException(404)
    # A QuickTime upload has a browser-friendly copy beside it; the original
    # stays on disk because reprocessing reads it, and is what the replay
    # page offers for download when playback fails.
    path = playback_file(path)
    # no-store meant every seek re-downloaded the whole file. Measured at about
    # 460 KB/s, a 101 MB replay is three and a half minutes, paid again on every
    # scrub and every revisit - on footage the viewer has already been sent once.
    #
    # `private` keeps it out of shared caches; the URL is account-scoped by
    # _authorized_job above and the prefix is robots-disallowed, so the copy
    # lives in the one browser that was already allowed to see it.
    #
    # Set here rather than in the middleware, which uses setdefault: this wins,
    # while a 404 on the same prefix still falls through to no-store.
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})


@app.get("/profile", response_class=HTMLResponse)
def profile_page(request: Request, error: str = ""):
    profile_id = _profile_id(request)
    return templates.TemplateResponse(
        request=request,
        name="profile.html",
        context={
            "request": request, "error": error[:200],
            "profile": get_profile(profile_id) if profile_id is not None else None,
            "fights": list_fights(profile_id) if profile_id is not None else [],
            "display_name": (_display_name(get_profile(profile_id), list_fights(profile_id))
                             if profile_id is not None else None),
            "minor": social.is_minor_account(_account(request)),
        },
    )


# ---------------------------------------------------------------------------
# Public athlete profiles and follows. The rules live in core/social.py.
# ---------------------------------------------------------------------------

# Public athlete pages are off (owner, 2026-12-12: "remove public profiles for
# now"). The stored usernames, bios and posts are kept, unused, so they can come
# back without anyone losing anything.
PUBLIC_PROFILES = False


def _social_target(handle: str) -> tuple[dict, bool]:
    profile = get_profile_by_handle(handle.strip().lstrip("@").lower()) if handle else None
    if not profile:
        raise HTTPException(404)
    return profile, social.is_minor_account(get_account_by_profile(int(profile["id"])))


@app.post("/profile/public", dependencies=[Depends(require_csrf)])
def save_public_profile(request: Request, handle: str = Form(""), visibility: str = Form("private"),
                        bio: str = Form(""), gym: str = Form(""), show_email: bool = Form(False)):
    if not PUBLIC_PROFILES:
        raise HTTPException(404)
    profile_id = _profile_id(request)
    account = _account(request)
    if profile_id is None or not account:
        return RedirectResponse("/login?next=/profile", status_code=303)
    try:
        clean = social.normalize_handle(handle)
    except ValueError as reason:
        return RedirectResponse("/profile?" + urlencode({"error": str(reason)}) + "#public-profile", status_code=303)
    minor = social.is_minor_account(get_account(int(account["id"])) or account)
    wanted = visibility if visibility in social.VISIBILITIES else "private"
    if wanted == "public" and (minor or not clean):
        wanted = "private"
    try:
        # Never for an account under the minimum age, whatever the box says.
        set_public_profile(profile_id, clean, wanted, " ".join(bio.split())[:280], " ".join(gym.split())[:80],
                           show_email=bool(show_email) and not minor)
    except HandleTaken:
        return RedirectResponse("/profile?" + urlencode({"error": "That username is taken. Choose another."})
                                + "#public-profile", status_code=303)
    record_security_event("profile_visibility_changed", account_id=int(account["id"]),
                          resource_type="profile", resource_id=str(profile_id), metadata={"visibility": wanted})
    return RedirectResponse("/profile#public-profile", status_code=303)


@app.get("/athlete/{handle}", response_class=HTMLResponse)
def athlete_page(request: Request, handle: str):
    if not PUBLIC_PROFILES:
        raise HTTPException(404)
    profile, minor = _social_target(handle)
    viewer = _profile_id(request)
    if not social.is_discoverable(viewer_profile_id=viewer, profile=profile, minor=minor):
        raise HTTPException(404)
    # Following was removed (owner, 2026-11-30): it grants nothing any more,
    # so a private profile is its owner's alone.
    follow = None
    visible = social.can_view(viewer_profile_id=viewer, profile=profile, minor=minor, follow=follow)
    standing = None
    fights_analysed = 0
    posts = []
    if visible:
        # Fights the athlete posted: their public stats-only links (story_page),
        # so nothing here is more than anyone holding the link already sees.
        for share in list_profile_posts(int(profile["id"]), limit=9):
            card = _story_card(share["job_id"])
            if card is None:
                continue
            me = card["fighters"][share["side"]]
            posts.append({"url": f"/f/{share['token']}", "image": f"/f/{share['token']}/card.png",
                          "sport": card["sport"], "total": me.get("total"), "posted_at": share["on_profile_at"],
                          "job_id": share["job_id"], "side": share["side"]})
        standing = camp_standing(list_points(int(profile["id"])), list_training_sessions(int(profile["id"])),
                                 datetime.now(timezone.utc).date())
        fights_analysed = len(list_fights(int(profile["id"])))
    return templates.TemplateResponse(
        request=request, name="athlete.html",
        context={
            "request": request, "athlete": profile, "visible": visible, "minor": minor,
            "is_owner": viewer is not None and int(viewer) == int(profile["id"]),
            "follow": None, "can_follow": False,
            "signed_in": viewer is not None, "standing": standing, "fights_analysed": fights_analysed,
            "posts": posts,
            "counts": count_follows(int(profile["id"])),
            "public": social.effective_visibility(profile, minor) == "public",
            "reported": request.query_params.get("reported") == "1",
            # Only when the athlete chose to show it, and never for a minor.
            "public_email": ((get_account_by_profile(int(profile["id"])) or {}).get("email")
                             if visible and not minor and profile.get("show_email") else None),
        },
    )


FEED_ITEMS = 40
FEED_POSTS_PER_ATHLETE = 5


def _athlete_search(viewer: int, query: str) -> list[dict]:
    """Athletes by username, for following (D10, QA 2026-10-11: the Feed had
    no way to find anybody). The same rules as an athlete's own page: a
    minor's profile is never listed to others, and a private profile shows its
    username only."""
    text = (query or "").strip().lstrip("@").lower()
    if len(text) < 2 or not re.fullmatch(r"[a-z0-9_.-]+", text):
        return []
    found = []
    for profile in search_profiles_by_handle(text, limit=10):
        if int(profile["id"]) == int(viewer):
            continue
        minor = social.is_minor_account(get_account_by_profile(int(profile["id"])))
        if not social.is_discoverable(viewer_profile_id=viewer, profile=profile, minor=minor):
            continue
        visible = social.can_view(viewer_profile_id=viewer, profile=profile, minor=minor, follow=None)
        found.append({"handle": profile["handle"],
                      "name": (profile.get("display_name") if visible else None)})
    return found


@app.get("/feed")
def feed_page(request: Request):
    """The Feed was removed (owner, 2026-11-30: nobody used following); old links go to Fight Camp."""
    return RedirectResponse("/camp", status_code=301)


@app.post("/athlete/{handle}/follow", dependencies=[Depends(require_csrf)])
@app.post("/athlete/{handle}/unfollow", dependencies=[Depends(require_csrf)])
@app.post("/profile/followers/{follower_id}/{action}", dependencies=[Depends(require_csrf)])
def following_removed(request: Request):
    """Following was removed (owner, 2026-11-30). Stored follows are kept, unused."""
    raise HTTPException(404)


@app.post("/athlete/{handle}/report", dependencies=[Depends(require_csrf)])
def report_athlete(request: Request, handle: str, reason: str = Form("")):
    """Anyone can report a profile; it lands in the admin moderation queue."""
    if not PUBLIC_PROFILES:
        raise HTTPException(404)
    _enforce_rate_limit(request, "profile-report", 10, 3600)
    profile, _ = _social_target(handle)
    account = _account(request)
    report_id = create_moderation_report(
        "profile", (account or {}).get("email", "anonymous"), " ".join(reason.split())[:2000] or "No reason given",
        f"profile:{profile['id']}:@{profile['handle']}")
    record_security_event("profile_reported", resource_type="moderation_report", resource_id=str(report_id))
    return RedirectResponse(f"/athlete/{quote(profile['handle'])}?reported=1", status_code=303)


# Settings helpers also used outside the settings routes (account deletion),
# so they stay here; the routes live in app/settings_routes.py.


# Which card a refusal belongs beside. A message for one of these is shown in
# that card, under its fields, rather than in a banner at the top of the page
# (walkthrough, 2026-11-16: a wrong 2FA code reloaded the page, jumped it, and
# opened "Change password or email" as a side effect).
SETTINGS_AREAS = frozenset({"sign-in", "export", "delete", "devices"})


def _settings_response(request: Request, account: dict, section: str = "privacy", *, notice: str = "",
                       error: str = "", area: str = "", status_code: int = 200):
    """The Settings page, optionally with a message beside the card it is about."""
    account = get_account(int(account["id"])) or account
    return templates.TemplateResponse(
        request=request,
        name="settings.html",
        status_code=status_code,
        context={
            "request": request,
            "section": section,
            "notice": notice[:200],
            "error": error[:200],
            "area": area if area in SETTINGS_AREAS else "",
            "delete_phrase": ACCOUNT_DELETE_PHRASE,
            "account": account,
            "profile": get_profile(int(account["profile_id"])) or {},
            "fights": list_fights(int(account["profile_id"])),
            "display_name": _display_name(get_profile(int(account["profile_id"])),
                                          list_fights(int(account["profile_id"]))),
            "video_retention_days": SETTINGS.saved_video_retention_days,
            # The same resolver /pricing uses (effective_plan_key): reading
            # plan_override or plan by hand missed a granted plan, and Billing
            # said "Starter, €0 forever" while /pricing said Gym (QA, 2026-10-11).
            "plan": plan_for_key(effective_plan_key(
                account.get("plan"), account.get("plan_override"), account.get("email"),
                account.get("plan_override_until"))),
            "pending_email": pending_email_change(int(account["id"])),
            "subscription_actions": list_subscription_actions(int(account["id"])),
            # Settings > Consent controls (app/quick_check_training.py).
            "quick_check_training_on": not _quick_check_objected(account),
            "weekly_email_on": bool(int((account or {}).get("weekly_email", 1) or 0)),
            "minor_account": social.is_minor_account(account),
            "device_sessions": list_account_sessions(
                int(account["id"]), token_digest(request.cookies.get(SESSION_COOKIE) or "") if request.cookies.get(SESSION_COOKIE) else None),
        },
    )


def _quick_check_objected(account: dict) -> bool:
    from app import quick_check_training

    return quick_check_training.objected(int(account["profile_id"]))


def _current_password_ok(account_id: int, password: str) -> bool:
    full = get_account(int(account_id)) or {}
    return bool(full.get("password_login_enabled", 1)) and verify_password(password or "", full.get("password_hash") or "")


# Settings routes live in app/settings_routes.py (2026-11-23).
settings_routes = _register_routes_from("app.settings_routes")




@app.post("/profile", dependencies=[Depends(require_csrf)])
async def save_profile(
    request: Request,
    display_name: str = Form(...),
    notes: str = Form(""),
    default_fighter: str = Form("A"),
    allow_model_training: bool = Form(False),
    account_type: str = Form("athlete"),
    photo: UploadFile | None = File(None),
    profile_video: UploadFile | None = File(None),
):
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login?next=/profile", status_code=303)
    current_profile = get_profile(profile_id) or {}
    default_fighter = default_fighter.upper()
    if default_fighter not in {"A", "B"}:
        return _form_refusal("Default fighter must be A or B.", "/profile", "/profile")
    # Anything unexpected settles on athlete, which is the narrower of the two:
    # it never grants roster room nobody paid for.
    set_account_type(profile_id, account_type)
    photo_path = None
    profile_video_path = None
    if photo and photo.filename:
        folder = PROFILE_MEDIA
        folder.mkdir(parents=True, exist_ok=True)
        suffix = Path(photo.filename).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
            return _form_refusal("Profile photo must be JPG, PNG or WEBP.", "/profile", "/profile")
        file_path = folder / f"profile_{profile_id}{suffix}"
        await run_in_threadpool(_save_upload_limited, photo, file_path, MAX_PROFILE_PHOTO_BYTES)
        if await run_in_threadpool(cv2.imread, str(file_path)) is None:
            file_path.unlink(missing_ok=True)
            return _form_refusal("The profile photo could not be decoded as a safe image.",
                                 "/profile", "/profile")
        photo_path = f"/profile-media/{file_path.name}"
        if current_profile.get("photo_path") != photo_path:
            _remove_profile_file(current_profile.get("photo_path"))
    if profile_video and profile_video.filename:
        folder = PROFILE_MEDIA
        folder.mkdir(parents=True, exist_ok=True)
        suffix = Path(profile_video.filename).suffix.lower()
        if suffix not in {".mp4", ".mov", ".m4v", ".webm"}:
            raise HTTPException(400, "Profile video must be MP4, MOV, M4V or WEBM.")
        file_path = folder / f"profile_video_{profile_id}{suffix}"
        await run_in_threadpool(_save_upload_limited, profile_video, file_path, MAX_PROFILE_VIDEO_BYTES)
        try:
            await run_in_threadpool(get_video_info, file_path)
        except Exception:
            file_path.unlink(missing_ok=True)
            raise HTTPException(400, "The profile video could not be decoded as a supported video.")
        profile_video_path = f"/profile-media/{file_path.name}"
        if current_profile.get("video_path") != profile_video_path:
            _remove_profile_file(current_profile.get("video_path"))
    update_profile(
        profile_id, display_name.strip()[:80] or SETTINGS.default_profile_name,
        photo_path, profile_video_path, notes.strip()[:2000], default_fighter, allow_model_training,
    )
    record_legal_acceptance(
        "ai_training_consent", SETTINGS.policy_version,
        profile_id=profile_id,
        metadata={"enabled": bool(allow_model_training), "source": "profile"},
        current_status="accepted" if allow_model_training else "withdrawn",
    )
    return RedirectResponse("/profile", status_code=303)


def _athlete_name(profile: dict, fights: list[dict]) -> str:
    """Whose progress this is, by the name the fights were filed under.

    The page printed the workspace display name, which starts as "My Athlete"
    for everyone, while every fight in the library was filed under the actual
    fighter. The fighter most fights were filed against wins; the display name
    is the fallback for a workspace that never named one.
    """
    names = Counter(str(fight.get("fighter_name")).strip()
                    for fight in fights if str(fight.get("fighter_name") or "").strip())
    if names:
        return names.most_common(1)[0][0]
    return str(profile.get("display_name") or SETTINGS.default_profile_name)


def _display_name(profile: dict | None, fights: list[dict]) -> str:
    """The one name the account's own pages use for its athlete.

    QA, 2026-10-11: "My Athlete" on /profile and /settings, "Theodoulos" in
    Fight Camp, for the same person. A name the user typed wins; while the
    profile still has the starting placeholder, the fighter the fights are
    filed under is the name, as Fight Camp already showed.
    """
    own = " ".join(str((profile or {}).get("display_name") or "").split())
    if own and own != SETTINGS.default_profile_name:
        return own
    filed = Counter(" ".join(str(fight.get("fighter_name")).split())
                    for fight in fights if str(fight.get("fighter_name") or "").strip())
    if filed:
        return filed.most_common(1)[0][0]
    return own or SETTINGS.default_profile_name


def _main_fighter_id(request: Request) -> int | None:
    """The profile's main fighter: the roster entry named like the profile, else
    the one most fights are filed under (the athlete Fight Camp follows)."""
    account = _account(request)
    if not account:
        return None
    profile_id = int(account["profile_id"])
    roster = list_fighters(profile_id)
    if not roster:
        return None
    profile = get_profile(profile_id) or {}
    # The fighter pinned to the top of Fight Camp (2026-11-30) comes first.
    pinned = profile.get("pinned_fighter_id")
    if pinned is not None and any(int(f["id"]) == int(pinned) for f in roster):
        return int(pinned)
    own = " ".join(str(profile.get("display_name") or "").split()).casefold()
    named = next((f for f in roster if own and " ".join(str(f.get("name") or "").split()).casefold() == own), None)
    if named:
        return int(named["id"])
    most = _athlete_fighter_id(list_fights(profile_id))
    if most is not None and any(int(f["id"]) == int(most) for f in roster):
        return int(most)
    return int(roster[0]["id"]) if len(roster) == 1 else None


def _fighter_tabs(profile_id: int, fights: list[dict], requested: str = "", *,
                 default_all: bool = False) -> dict | None:
    """One tab per roster fighter, the pinned one first (owner, 2026-11-30).

    None with fewer than two fighters: one person needs no tabs. `requested`
    is the ?fighter= value ("all" for every fighter where that is allowed);
    a fighter not on this roster is ignored, never shown.
    """
    roster = list_fighters(int(profile_id))
    if len(roster) < 2:
        return None
    pinned = (get_profile(int(profile_id)) or {}).get("pinned_fighter_id")
    counts = Counter(f.get("fighter_id") for f in fights)
    ids = {int(f["id"]) for f in roster}
    pinned = int(pinned) if pinned is not None and int(pinned) in ids else None
    chosen = None
    if requested.isdigit() and int(requested) in ids:
        chosen = int(requested)
    elif requested != "all" and not default_all:
        chosen = pinned if pinned is not None else _athlete_fighter_id(fights)
    ordered = sorted(roster, key=lambda f: (int(f["id"]) != pinned, str(f.get("name") or "").casefold()))
    return {"selected": chosen, "pinned": pinned,
            "fighters": [{"id": int(f["id"]), "name": f.get("name") or "Fighter", "fights": counts.get(int(f["id"]), 0),
                          "pinned": int(f["id"]) == pinned, "selected": int(f["id"]) == chosen} for f in ordered]}


@app.post("/fighters/{fighter_id}/pin", dependencies=[Depends(require_csrf)])
def pin_fighter(request: Request, fighter_id: int, next: str = Form("/camp")):
    """Put one roster fighter at the top of Fight Camp and the Fight library."""
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login", status_code=303)
    if fighter_id not in {int(f["id"]) for f in list_fighters(profile_id)}:
        raise HTTPException(404)
    set_pinned_fighter(profile_id, fighter_id)
    return RedirectResponse(_safe_next(next or "/camp"), status_code=303)


@app.post("/fighters/{fighter_id}/archive", dependencies=[Depends(require_csrf)])
def archive_roster_fighter(request: Request, fighter_id: int, next: str = Form("/camp#roster")):
    """Take a fighter off the roster (QA, 2026-12-12: there was no way to).

    Archived, not deleted (core.db.archive_fighter): their fights stay in the
    library, and adding a fighter with the same name brings them back.
    """
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login", status_code=303)
    if fighter_id not in {int(f["id"]) for f in list_fighters(profile_id)}:
        raise HTTPException(404)
    archive_fighter(profile_id, fighter_id)
    if int((get_profile(profile_id) or {}).get("pinned_fighter_id") or 0) == fighter_id:
        set_pinned_fighter(profile_id, None)
    # The tab of the fighter just removed is gone, so drop any ?fighter=.
    return RedirectResponse(_safe_next(next, "/camp#roster"), status_code=303)


@app.post("/fighters/{fighter_id}/training", dependencies=[Depends(require_csrf)])
def save_fighter_training(request: Request, fighter_id: int, stance: str = Form(""),
                          experience: str = Form(""), trains_with: str = Form(""),
                          sessions_per_week: str = Form(""), next: str = Form("/camp")):
    """A fighter's training profile: how WarriorIQ's drills are put to them (core/drills.py)."""
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login", status_code=303)
    if get_fighter(profile_id, fighter_id) is None:
        raise HTTPException(404)
    update_fighter_training(profile_id, fighter_id, clean_setup(stance, experience, trains_with, sessions_per_week))
    return RedirectResponse(_safe_next(next or "/camp"), status_code=303)


@app.post("/fighters/{fighter_id}/coach-drills", dependencies=[Depends(require_csrf)])
def add_fighter_coach_drill(request: Request, fighter_id: int, title: str = Form(""),
                            instructions: str = Form(""), next: str = Form("/camp")):
    """A drill the account owner writes for one fighter; shown before WarriorIQ's own."""
    _enforce_rate_limit(request, "coach-drill", 30, 600)
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login", status_code=303)
    # Any plan (owner, 2026-11-30): one person owns the workspace, and the
    # drills are theirs - written for themselves, or for a fighter they coach.
    if get_fighter(profile_id, fighter_id) is None:
        raise HTTPException(404)
    add_coach_drill(profile_id, fighter_id, title, instructions)
    return RedirectResponse(_safe_next(next or "/camp"), status_code=303)


@app.post("/coach-drills/{drill_id}/remove", dependencies=[Depends(require_csrf)])
def remove_fighter_coach_drill(request: Request, drill_id: int, next: str = Form("/camp")):
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login", status_code=303)
    if not remove_coach_drill(profile_id, drill_id):
        raise HTTPException(404)
    return RedirectResponse(_safe_next(next or "/camp"), status_code=303)


def _training_setup(profile_id: int | None, fighter_id) -> dict:
    """The fighter's saved training profile, or no answers."""
    fighter = get_fighter(profile_id, int(fighter_id)) if profile_id is not None and fighter_id is not None else None
    if not fighter:
        return clean_setup()
    return clean_setup(fighter.get("stance"), fighter.get("experience"),
                       fighter.get("trains_with"), fighter.get("sessions_per_week"))


def _athlete_fighter_id(fights: list[dict]) -> int | None:
    """The roster fighter this page follows: the one most fights are filed under."""
    ids = Counter(fight["fighter_id"] for fight in fights if fight.get("fighter_id") is not None)
    return ids.most_common(1)[0][0] if ids else None


def _fight_format(report: dict) -> dict | None:
    """Rounds and their length, from the one place both the report header and
    the library card read: the rounds the analysis used (found in the footage
    by core/round_detect.py, or the whole video as one). Only reports with no
    round list fall back to the format typed in at upload. The library card
    said "3 rounds" (typed in) while the report said "1 round · 2:00" (found)
    for the same fight (QA, 2026-10-11)."""
    rounds = [r for r in (report.get("rounds") or []) if isinstance(r, dict)]
    if rounds:
        total = sum(max(0.0, float(r.get("end_seconds") or 0) - float(r.get("start_seconds") or 0)) for r in rounds)
        each = int(total / len(rounds))
        count = len(rounds)
        label = (f"{count} round{'' if count == 1 else 's'} · {'about ' if count > 1 else ''}"
                 f"{each // 60}:{each % 60:02d}{' each' if count > 1 else ''}")
        return {"count": count, "each_seconds": each, "label": label}
    setup = report.get("setup") or {}
    try:
        count = int(setup.get("round_count") or 0)
        secs = int(float(setup.get("round_duration_seconds") or 0))
    except (TypeError, ValueError):
        return None
    if count <= 0:
        return None
    length = f"{secs // 60} min" if secs >= 60 and secs % 60 == 0 else f"{secs}s"
    return {"count": count, "each_seconds": secs, "label": f"{count} × {length}"}


# A library card reads its report through the same gates as the report page,
# once per report file version: re-reading every report on every library view
# would be the slow part of the page.
_LIBRARY_CARD_CACHE: dict[str, tuple[float, dict]] = {}

# Report states that mean the analysis did not produce a usable report: the
# library says "Needs attention" rather than "Report ready" (C2), and sharing
# is not offered (C3).
FAILED_NUMBER_STATES = frozenset({"no_fight", "unverified", "movement_only"})


def _report_failed(job_id: str) -> bool:
    """Whether the saved report is one that did not work, read through the same
    gates as the report page (attach_plausibility, then the identity gate)."""
    try:
        path = _require_completed_artifact(job_id, "report.json")
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                                # noqa: BLE001
        return False
    if report.get("mode") == "solo":
        return False
    attach_plausibility(report, path.parent / "tracking.jsonl")
    _score_and_identity_as_shown(report)
    return _numbers_state(report)["state"] in FAILED_NUMBER_STATES


def _library_card(job_id: str) -> dict:
    """What a library card may say about a saved report: its state, its format
    and a score only when the report page itself would show one."""
    try:
        directory = completed_artifact_directory(job_id)
        path = directory / "report.json" if directory is not None else None
        if path is None or not path.is_file():
            return {"available": False}
        stamp = path.stat().st_mtime
        cached = _LIBRARY_CARD_CACHE.get(str(path))
        if cached and cached[0] == stamp:
            return cached[1]
        report = json.loads(path.read_text(encoding="utf-8"))
        solo = report.get("mode") == "solo"
        if not solo:
            _score_and_identity_as_shown(report)
            _estimate_score_withheld_for_punches(report)
            _withhold_score_while_counts_are_off(report)
        state = "ok" if solo else _numbers_state(report)["state"]
        scorecard = report.get("scorecard") or {}
        score = None
        if (not solo and scorecard.get("available") and scorecard.get("winner_estimate")
                and feature_is_on("scoring")):
            score = {"totals": scorecard.get("totals") or {}, "winner": scorecard.get("winner_estimate")}
        # Each fighter's strike total for the card's split bar: the report's own
        # "Strikes thrown" row (core/stat_sheet.py), so it appears only when the
        # report would show it - counts published, fighters told apart.
        strikes = None
        if not solo and state not in FAILED_NUMBER_STATES:
            trusted = bool((report.get("integrity") or {}).get("identity_evidence_trusted", True))
            sheet = build_stat_sheet(report, published_families(scorecard.get("sport"), report), trusted)
            row = next((r for r in sheet["strikes"] if r["label"] == "Strikes thrown"), None)
            if row:
                strikes = {"A": int(row["a"]), "B": int(row["b"]), "share_a": row["share_a"]}
        card = {"available": True, "numbers_state": state, "failed": state in FAILED_NUMBER_STATES,
                "format": _fight_format(report), "score": score, "strikes": strikes}
        _LIBRARY_CARD_CACHE[str(path)] = (stamp, card)
        return card
    except Exception:                                                # noqa: BLE001
        LOGGER.warning("library_card_unreadable job=%s", job_id)
        return {"available": _report_available(job_id)}


def _report_available(job_id: str) -> bool:
    """Whether /result/{job_id} would find a report to show.

    The library listed every saved fight and linked each one, so a fight
    whose report files were gone - a moved data folder, a lost disk - was a
    link to "page not found". The card says so instead, and can still be
    deleted. Never raises: a card is not worth an error page.
    """
    try:
        directory = completed_artifact_directory(job_id)
        return directory is not None and (directory / "report.json").is_file()
    except Exception:  # noqa: BLE001
        return False


# What the fight library's "Pending" section lists: everything somebody has
# uploaded that is not a finished report yet. Analyses in progress never
# appeared in /history at all, and an upload waiting for its fighters could
# only be found again through the top-bar chip - which shows one job - so the
# "finish your pending fights" refusal pointed at things nobody could see.
PENDING_LIBRARY_STATUSES = ("selecting", "queued", "running", "interrupted", "error")
_PENDING_LABELS = {
    "selecting": "Waiting for you to pick the fighters",
    "queued": "Waiting for the analysis machine",
    "running": "Being analysed",
    "interrupted": "Paused - open it to restart",
    "error": "Did not finish - open it for the reason",
}


def _pending_jobs_for_owner(owner_key: str) -> list[dict]:
    """This person's unfinished fights, newest first. Saved fights are not
    pending - they are already in the library below."""
    pending = []
    for job_id, job in list_jobs():
        status = job.get("status")
        if job.get("owner_key") != owner_key or status not in PENDING_LIBRARY_STATUSES:
            continue
        if get_fight(job_id):
            continue
        label = _PENDING_LABELS[status]
        if status == "running":
            # The progress page's own step and percentage. The whole-job
            # percent read "Being analysed - 0%" beside a progress page at 36%
            # while both fighters were followed back to the start (live
            # walkthrough, 2026-10-26).
            label = analysis_chip_label(job).replace("Analysing", "Being analysed:", 1)
        pending.append({
            "job_id": job_id,
            "status": status,
            "label": label,
            "continue_url": f"/select/{job_id}" if status == "selecting" else f"/progress/{job_id}",
            "continue_label": "Pick the fighters" if status == "selecting" else "Open",
            "original_name": str(job.get("original_name") or "Fight video")[:80],
            "ruleset": job.get("ruleset"),
            "created_at": datetime.fromtimestamp(
                float(job.get("created_at_epoch") or job.get("updated_at_epoch") or time.time()),
                tz=timezone.utc).isoformat(),
            "sort_key": float(job.get("created_at_epoch") or 0.0),
        })
    pending.sort(key=lambda item: item["sort_key"], reverse=True)
    return pending


def _discard_pending_job(job_id: str, job: dict) -> None:
    """Remove an unfinished fight and give back everything it held.

    Deleting the session first is what stops an analysis in flight: a worker
    claims and reports progress only against a session it can read, so its
    next progress report is refused and it abandons the run.
    """
    delete_job(job_id)
    if job.get("usage_reserved") and job.get("account_id"):
        release_analysis(int(job["account_id"]), job_id)
    video = Path(job.get("video_path") or "missing").resolve()
    if video.parent == UPLOADS.resolve():
        remove_derivative(video)
        video.unlink(missing_ok=True)
    job_dir = (OUTPUTS / job_id).resolve()
    if job_dir.parent == OUTPUTS.resolve() and job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    delete_legal_acceptances_for_resource(job_id)


@app.post("/pending/{job_id}/cancel", dependencies=[Depends(require_csrf)])
def cancel_pending_job(request: Request, job_id: str, next_path: str = Form("")):
    """Cancel an upload waiting for its fighters, or an analysis not finished."""
    owner = _owner_key(request)
    job = get_job(job_id)
    if (not job or job.get("owner_key") != owner
            or job.get("status") not in PENDING_LIBRARY_STATUSES or get_fight(job_id)):
        raise HTTPException(404)
    _discard_pending_job(job_id, job)
    account = _account(request)
    record_security_event(
        "pending_fight_cancelled", account_id=int(account["id"]) if account else None,
        resource_type="fight", resource_id=job_id, metadata={"status": job.get("status")},
    )
    if "application/json" in request.headers.get("accept", ""):
        return {"cancelled": True}
    # "Upload a different video" on the selection page goes back to the upload
    # form. Only a local /analyze path is followed.
    if next_path == "/analyze" or re.fullmatch(r"/analyze/[a-z_]+", next_path or ""):
        return RedirectResponse(next_path, status_code=303)
    # Said on arrival: the item just vanished, and when it was the last one
    # the whole Pending section went with it (QA, 2026-10-07).
    return RedirectResponse("/history?cancelled=1#library-notice", status_code=303)


def _is_solo_fight(fight: dict) -> bool:
    """Whether a saved analysis was a solo session (one person, core/solo.py)."""
    summary = fight.get("summary") or {}
    setup = (summary.get("progress_report") or {}).get("setup") or {}
    return setup.get("mode") == "solo"


@app.get("/history", response_class=HTMLResponse)
def history_page(request: Request, cancelled: str = "", deleted: str = "", fighter: str = ""):
    profile_id = _profile_id(request)
    fights = list_fights(profile_id) if profile_id is not None else []
    for fight in fights:
        fight["card"] = _library_card(fight["job_id"])
        fight["report_available"] = bool(fight["card"].get("available"))
        # "3.mp4" was the title (audit 2026-10-14, #30): the event the athlete
        # named, else "Sport · Date".
        fight["title"] = fight_title(fight)
        fight["names"] = _library_names(fight)
        fight["sport"] = _ruleset_sport(fight.get("ruleset"))
        fight["sport_mark"] = sport_identity(fight["sport"]).mark if fight["sport"] in SPORT_IDENTITIES else ""
    # Two fights from the same file, ruleset and minute are almost always one
    # upload sent twice (walkthrough, 2026-11-16: 74 fights, many alike). Each
    # job is saved once (fights.job_id is unique), so nothing is merged or
    # deleted here: the later copies are labelled so they can be told apart.
    seen_uploads: dict[tuple, int] = {}
    for fight in sorted(fights, key=lambda f: str(f.get("created_at") or "")):
        key = (fight.get("original_name"), fight.get("ruleset"), str(fight.get("created_at") or "")[:16])
        fight["duplicate_number"] = seen_uploads.get(key, 0) + 1
        seen_uploads[key] = fight["duplicate_number"]
    pending = _pending_jobs_for_owner(_owner_key(request)) if profile_id is not None else []
    # Fighter tabs (owner, 2026-11-30): "All fighters" by default, the pinned
    # fighter's tab first.
    tabs = _fighter_tabs(profile_id, fights, fighter, default_all=True) if profile_id is not None else None
    if tabs and tabs["selected"] is not None:
        fights = [f for f in fights if f.get("fighter_id") == tabs["selected"]]
    return templates.TemplateResponse(
        request=request, name="history.html",
        context={"request": request, "fights": fights, "pending": pending,
                 "cancelled_notice": (cancelled == "1" and profile_id is not None),
                 "deleted_count": int(deleted) if deleted.isdigit() and profile_id is not None else None,
                 # Library filters (#33): the sports and rulesets actually present.
                 "filter_rulesets": sorted({f.get("ruleset") for f in fights if f.get("ruleset")}),
                 "filter_sports": sorted({_ruleset_sport(f.get("ruleset")) for f in fights if f.get("ruleset")}),
                 "signed_in": profile_id is not None, "roster_tabs": tabs},
    )


def _ruleset_sport(ruleset: str | None) -> str:
    from core.scoring import RULESETS, normalize_ruleset

    try:
        return RULESETS[normalize_ruleset(ruleset or "K1")].sport
    except (KeyError, ValueError):
        return "kickboxing"


def _library_names(fight: dict) -> dict:
    """What a library card calls each side: the filed fighter and the named
    opponent, on the side the fight was analysed for (#31)."""
    focus = str(fight.get("analysis_target") or "A")
    focus = focus if focus in ("A", "B") else "A"
    other = "B" if focus == "A" else "A"
    opponent = fight.get("opponent_name")
    if not fight.get("fighter_name"):
        return {focus: f"Fighter {focus}", other: opponent or f"Fighter {other}", "focus": focus}
    return {focus: fight["fighter_name"], other: opponent or "Opponent", "focus": focus}


@app.post("/fights/{job_id}/details", dependencies=[Depends(require_csrf)])
def fight_details(request: Request, job_id: str, event_name: str = Form(""), opponent_name: str = Form("")):
    """Name a saved fight's event and opponent from its library card (#30)."""
    profile_id = _profile_id(request)
    if profile_id is None or not set_fight_details(job_id, profile_id, event_name, opponent_name):
        raise HTTPException(404)
    _LIBRARY_CARD_CACHE.pop(job_id, None)
    return RedirectResponse(f"/history#fight-{job_id}", status_code=303)


def _remove_fight_files(fight: dict) -> None:
    training_consent.forget(fight["job_id"])
    job_dir = (OUTPUTS / fight["job_id"]).resolve()
    if job_dir.parent == OUTPUTS.resolve() and job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    video = Path(fight["video_path"]).resolve()
    if video.parent == UPLOADS.resolve():
        remove_derivative(video)
        video.unlink(missing_ok=True)


def _remove_profile_file(value: str | None) -> None:
    """Delete a stored profile photo or video, wherever it was saved."""
    if not value or not (value.startswith("/static/profile/") or value.startswith("/profile-media/")):
        return
    name = value.rsplit("/", 1)[-1]
    if not _PROFILE_MEDIA_NAME.match(name):
        return
    for folder in (PROFILE_MEDIA, LEGACY_PROFILE_MEDIA):
        path = (folder / name).resolve()
        if path.parent == folder.resolve():
            path.unlink(missing_ok=True)


@app.get("/profile-media/{name}", include_in_schema=False)
def profile_media(request: Request, name: str):
    """A profile photo or video, for whoever may see that profile.

    The same rule as /athlete/{handle}: the owner always; anyone else only if
    the profile has a handle, is not a minor's, and is public or followed with
    an accepted request. Anything else is a 404, as if there were no file.
    """
    match = _PROFILE_MEDIA_NAME.match(name)
    if not match:
        raise HTTPException(404)
    profile_id = int(match.group(2))
    profile = get_profile(profile_id)
    field = "video_path" if match.group(1) else "photo_path"
    stored = (profile or {}).get(field) or ""
    if not profile or stored.rsplit("/", 1)[-1] != name:
        raise HTTPException(404)
    viewer = _profile_id(request)
    if viewer is None or int(viewer) != profile_id:
        minor = social.is_minor_account(get_account_by_profile(profile_id))
        follow = None                      # following removed, 2026-11-30
        if not (social.is_discoverable(viewer_profile_id=viewer, profile=profile, minor=minor)
                and social.can_view(viewer_profile_id=viewer, profile=profile, minor=minor, follow=follow)):
            raise HTTPException(404)
    for folder in (PROFILE_MEDIA, LEGACY_PROFILE_MEDIA):
        path = folder / name
        if path.is_file():
            return FileResponse(path, headers={"Cache-Control": "private, no-store",
                                               "X-Content-Type-Options": "nosniff"})
    raise HTTPException(404)


def _delete_own_fight(request: Request, profile_id: int, job_id: str) -> bool:
    """Delete one of this profile's fights, its files and its video. False when it is not theirs."""
    existing = get_fight(job_id)
    if not existing or int(existing["profile_id"]) != profile_id:
        return False
    fight = delete_fight(job_id)
    if fight:
        _remove_fight_files(fight)
        account = _account(request)
        record_security_event(
            "fight_analysis_deleted", account_id=int(account["id"]) if account else None,
            resource_type="fight", resource_id=job_id,
        )
    return True


@app.post("/delete/{job_id}", dependencies=[Depends(require_csrf)])
def delete_fight_route(request: Request, job_id: str):
    profile_id = _profile_id(request)
    if profile_id is None or not _delete_own_fight(request, profile_id, job_id):
        raise HTTPException(404)
    return RedirectResponse("/history", status_code=303)


BULK_DELETE_LIMIT = 100


@app.post("/history/delete", dependencies=[Depends(require_csrf)])
async def bulk_delete_fights(request: Request):
    """Delete several fights at once from the library (audit 2026-10-14, #33).

    The same deletion as one fight, one by one, and only this account's own:
    an id that is not theirs is skipped without saying whether it exists.
    """
    profile_id = _profile_id(request)
    if profile_id is None:
        raise HTTPException(404)
    _enforce_rate_limit(request, "bulk-delete", 10, 600)
    form = await request.form()
    job_ids = [str(value) for value in form.getlist("job_id")][:BULK_DELETE_LIMIT]
    deleted = 0
    for job_id in dict.fromkeys(job_ids):
        if await run_in_threadpool(_delete_own_fight, request, profile_id, job_id):
            deleted += 1
    return RedirectResponse(f"/history?deleted={deleted}", status_code=303)


def _fight_identity_failed(fight: dict) -> bool:
    """Did this saved fight fail the identity check? Read from its stored
    summary, so the picker needs no report file opened per fight."""
    summary = fight.get("summary") or {}
    if isinstance(summary, str):
        try:
            summary = json.loads(summary)
        except ValueError:
            summary = {}
    integrity = ((summary.get("progress_report") or {}).get("integrity") or {})
    return integrity.get("identity_evidence_trusted") is False


@app.get("/compare", response_class=HTMLResponse)
def compare_page(request: Request, a: str = "", b: str = "", include_failed: str = ""):
    profile_id = _profile_id(request)
    fights = list_fights(profile_id) if profile_id is not None else []
    # Only offer fights that can actually be compared. The row outlives its
    # report - retention removes the outputs, and a failed or cleaned-up job
    # leaves the row behind - and both halves of this page need a readable
    # report for each side. Offering the rest meant a reader could pick two
    # fights, submit, and get a page with no comparison and no movement
    # table, still captioned "Choose two different saved fights" as though
    # they had not chosen. It also makes the "two fights required" gate above
    # count what it is actually gating on.
    fights = [f for f in fights if completed_artifact_directory(f["job_id"]) is not None
              and (completed_artifact_directory(f["job_id"]) / "report.json").is_file()
              # A solo session (core/solo.py) has no opponent and no Fighter
              # B, so set against a fight it read as "tracked at 0% coverage".
              and not _is_solo_fight(f)]
    for fight in fights:
        # Every option read "Fight analysis · <date>", so a reader with six
        # fights on one day was choosing between six identical lines.
        fight["choice_label"] = fight_choice_label(
            fight.get("ruleset"), fight.get("created_at"), fight.get("fight_type"),
            fight.get("fighter_name"))
        fight["choice_stamp"] = fight_choice_stamp(fight.get("created_at"))
        # The picker (audit 2026-10-14, #37): title, thumbnail, score, status.
        fight["title"] = fight_title(fight)
        fight["card"] = _library_card(fight["job_id"])
        # A fight that failed the identity check is marked and left out unless
        # asked for (#34): its numbers may be the wrong person's.
        fight["identity_failed"] = _fight_identity_failed(fight) or bool(fight["card"].get("failed"))
    allowed = {fight["job_id"] for fight in fights}
    failed_picked = [job_id for job_id in (a, b)
                     if any(f["job_id"] == job_id and f["identity_failed"] for f in fights)]
    allow_failed = include_failed == "1"
    if failed_picked and not allow_failed:
        allowed = allowed - set(failed_picked)
    # A solo session picked by its address (it is not offered in the picker)
    # was answered "Choose two different saved fights", which says the reader
    # did something they did not (QA, 2026-10-07).
    all_fights = list_fights(profile_id) if profile_id is not None else []
    solo_ids = {f["job_id"] for f in all_fights if f["job_id"] in (a, b) and _is_solo_fight(f)}
    reports = []
    for job_id in (a, b):
        report = None
        if job_id in allowed:
            path = _require_completed_artifact(job_id, "report.json")
            report = json.loads(path.read_text(encoding="utf-8"))
        if report is not None:
            _apply_report_annotations(report, [])
            refresh_identity_integrity(report)
        reports.append(report)
    return templates.TemplateResponse(
        request=request,
        name="compare.html",
        context={
            "request": request, "fights": fights, "a": a, "b": b, "reports": reports,
            # Strike numbers by the same rule as the report, replay and Fight
            # Camp (core.report.strike_numbers_shown; audit 2026-10-14, #8).
            "strikes_shown": [bool(strike_numbers_shown(report)) if report else False for report in reports],
            "estimate_note": ESTIMATE_NOTE,
            # Each card is headed with its fight, not "Fight analysis 1" - and
            # the page can say when the two are different fighters.
            "picked": [next((f for f in fights if f["job_id"] == job_id), None) for job_id in (a, b)],
            # Two analyses of the one video file (C6): said, not presented as two fights.
            "same_video": bool(a and b and a != b and a in allowed and b in allowed
                               and _fight_digest(next(f for f in fights if f["job_id"] == a))
                               and _fight_digest(next(f for f in fights if f["job_id"] == a))
                               == _fight_digest(next(f for f in fights if f["job_id"] == b))),
            "signed_in": profile_id is not None,
            "solo_picked": bool(solo_ids),
            "failed_picked": failed_picked if not allow_failed else [],
            "include_failed": allow_failed,
            # The address of this comparison, to share with the owner's own
            # devices; it opens only for this account (#36).
            "share_url": (f"{SETTINGS.public_base_url}/compare?a={quote(a)}&b={quote(b)}"
                          + ("&include_failed=1" if allow_failed else "")) if a and b else "",
            # The page promised a movement comparison "below" and rendered
            # nothing. These are the numbers that survive the strike gate.
            "movement": compare_movement(reports),
            # The report's movement graphs for both fights, side by side
            # (core/movement_graphs.py), with the same identity gate as the
            # movement table.
            "compare_graphs": _compare_graphs(reports),
        },
    )


# Coaching and gyms routes live in app/coaching_routes.py (2026-11-24).
coaching_routes = _register_routes_from("app.coaching_routes")




@app.get("/coach")
def coach_redirect(request: Request):
    """/coach and /dashboard were one page at two addresses, sold on the home
    page as two different things (D3, QA 2026-10-11). /coach now forwards to
    Fight Camp; old links and bookmarks keep working, query string included
    (the browser carries a #squad fragment across the redirect itself)."""
    # full=1: /coach means the roster tools, never the first-report steps.
    query = "&".join(part for part in (request.url.query, "full=1") if part)
    return RedirectResponse(f"/camp?{query}", status_code=308)


@app.get("/dashboard")
def dashboard_redirect(request: Request):
    """/dashboard served the same page as /camp at a second address (audit
    2026-10-14, #42). It now moves there for good - 301, so bookmarks and
    search engines update - with the query string kept."""
    query = request.url.query
    return RedirectResponse("/camp" + (f"?{query}" if query else ""), status_code=301)


def _first_report_page(request: Request):
    """Until an account has its first report, Fight Camp is this one job (owner, 2026-11-22).

    New accounts landed on a Fight Camp built for regular users - a "My
    Athlete" placeholder, 0 fights, Rookie points, Compare and Share - and
    only 2 of 8 analysed a fight. This shows the four steps to a first report
    and where this account is in them, from the analyses it has waiting.
    """
    pending = _pending_jobs_for_owner(_owner_key(request))
    waiting = next((item for item in pending if item["status"] in {"queued", "running", "interrupted"}), None)
    picking = next((item for item in pending if item["status"] == "selecting"), None)
    failed = next((item for item in pending if item["status"] == "error"), None)
    step = 3 if waiting else 2 if picking else 1
    return templates.TemplateResponse(request=request, name="first_report.html", context={
        "request": request, "step": step, "waiting": waiting, "picking": picking, "failed": failed,
        "upload_limit_bytes": min(MAX_FIGHT_BYTES, SETTINGS.max_upload_bytes),
    })


@app.get("/camp", response_class=HTMLResponse)
def fight_camp_page(request: Request, error: str = "", name: str = "", session: str = "", redeem: str = "",
                    full: str = "", fighter: str = "", at: str = ""):
    """Fight Camp: missions from the latest fight, progress, and the squad.

    Progress (/dashboard) and the coach portal (/coach) were two pages about
    the same thing - what this athlete should work on and whether it is
    working. They are one page now. Both old addresses still answer, with the
    same page, because sign-in lands on /dashboard and the coach forms return
    to /coach#squad and /coach#assignments.
    """
    profile_id = _profile_id(request)
    if profile_id is None:
        return templates.TemplateResponse(
            request=request, name="camp.html",
            context={"request": request, "profile": None, "signed_in": False, "progress": None,
                     "assignments": [], "camp": None},
        )
    profile = get_profile(profile_id) or {}
    fights = list_fights(profile_id)
    # A brand-new account - nothing analysed, no roster, no assignments - gets
    # the first-report steps; anyone who has started using Fight Camp keeps it.
    # Coaches (by account type, or arriving at the old /coach address for the
    # roster tools) always get the full page: their first job is the roster.
    coach_tools = profile.get("account_type") == "coach"
    if (not fights and full != "1" and not error and not coach_tools
            and not list_fighters(profile_id, include_archived=True) and not list_assignments(profile_id)
            and not list_points(profile_id)):
        return _first_report_page(request)
    for fight in fights:
        # The saved-evidence list printed the raw ruleset enum beside every
        # entry: "Fight analysis · KICK_LIGHT".
        fight["choice_label"] = fight_choice_label(
            fight.get("ruleset"), fight.get("created_at"), fight.get("fight_type"),
            fight.get("fighter_name"))
    # One athlete's progress. The page is headed with one fighter's name, and
    # it charted every fight in the workspace: a teammate's 40% guard became
    # the athlete's "last fight" and the headline read -18 points. Fights with
    # no roster fighter (analysed before the roster existed) stay in.
    # One tab per roster fighter (owner, 2026-11-30): the one asked for, else
    # the one pinned to the top, else the one most fights are filed under.
    tabs = _fighter_tabs(profile_id, fights, fighter)
    athlete_id = (tabs["selected"] if tabs and tabs["selected"] is not None
                  else _athlete_fighter_id(fights))
    records = [record for record in _reports_for_profile(profile_id)
               if athlete_id is None or record.get("fighter_id") in (None, athlete_id)]
    default_fighter = profile.get("default_fighter", "A")
    progress = build_progress(records, default_fighter)
    # Whether each left-out fight can still be fixed: choosing the fighters
    # again needs the video, which is removed after the retention period.
    for item in progress.get("identity_failed_fights") or []:
        item["fixable"] = not _video_removed(str(item.get("job_id") or ""))
        fight = next((f for f in fights if f.get("job_id") == item.get("job_id")), None)
        item["label"] = (fight or {}).get("choice_label") or "Fight"
    other_fights = sum(1 for fight in fights
                       if athlete_id is not None and fight.get("fighter_id") not in (None, athlete_id))
    assignments = list_assignments(profile_id)

    newest_first = [{"job_id": r["job_id"], "created_at": r.get("created_at"), "report": r["report"],
                     "fighter": _camp_fighter(r["report"], default_fighter)} for r in reversed(records)]
    camp = fight_camp_missions(newest_first, assignments)
    # Faults named in two or more of the last five fights (core/camp.py).
    recurring = recurring_faults(newest_first)
    # The big award: a fight after the mission was taken shows its number
    # moved. Checked here, where the fights are already loaded; award_points
    # gives it once however often the page is opened.
    results = {}
    linked = {}
    for mission in list_camp_missions(profile_id):
        linked[mission["assignment_id"]] = mission
        later = [r for r in reversed(newest_first)
                 if r["job_id"] != mission["job_id"] and str(r.get("created_at") or "") > mission["created_at"]]
        result = mission_result(mission, later)
        if result is not None:
            results[mission["assignment_id"]] = result
            if result["improved"]:
                award_points(profile_id, IMPROVED_POINTS, "improved", str(mission["assignment_id"]))
    sessions = list_training_sessions(profile_id)
    counted = {}
    for item in sessions:
        if item["verdict"] == "counted" and item["assignment_id"] is not None:
            counted[item["assignment_id"]] = counted.get(item["assignment_id"], 0) + 1
    today = datetime.now(timezone.utc).date()
    board = mission_board(camp, assignments, linked, results, counted)
    # The selected fighter's training profile and their coach's drills
    # (owner, 2026-11-30): new missions are the drill made for this fighter.
    # Before any fight is filed, the pinned fighter or the only one on the
    # roster: a new athlete fills in their profile before their first report.
    training_id = athlete_id
    if training_id is None:
        roster_now = list_fighters(profile_id)
        training_id = (profile.get("pinned_fighter_id")
                       if any(f["id"] == profile.get("pinned_fighter_id") for f in roster_now)
                       else roster_now[0]["id"] if len(roster_now) == 1 else None)
    training_fighter = get_fighter(profile_id, int(training_id)) if training_id is not None else None
    fighter_setup = _training_setup(profile_id, training_id)
    camp_sport = next((((r["report"] or {}).get("scorecard") or {}).get("sport")
                       for r in newest_first if r["job_id"] == camp.get("job_id")), None)
    for card in board:
        how = drill_steps(card["title"], camp_sport)
        if card.get("stage") == "new" and card.get("detail"):
            made = personalize({"name": card["title"], "prescription": card["detail"], "level": card.get("level"),
                                "level_why": card.get("level_why"), "how": how}, fighter_setup)
            card.update(detail=made["prescription"], level=made.get("level"), how=made.get("how"),
                        notes=([made["level_why"]] if made.get("level_why") else []) + (made.get("notes") or []))
        elif how:
            # Already taken: the rounds stay as they were taken; the steps say how.
            card["how"] = personalize({"name": card["title"], "how": how}, fighter_setup).get("how")
    points = list_points(profile_id)
    return templates.TemplateResponse(
        request=request, name="camp.html",
        context={
            "request": request, "profile": profile, "signed_in": True, "progress": progress,
            "video_retention_days": SETTINGS.saved_video_retention_days,
            # The open tab's fighter, when there are tabs (2026-11-30).
            "athlete_name": (next((f["name"] for f in tabs["fighters"] if f["selected"]), None)
                             if tabs else None) or _athlete_name(profile, fights),
            "other_fighter_fights": other_fights,
            "assignments": assignments,
            "camp": camp,
            "recurring": recurring,
            "roster_tabs": tabs,
            "training_fighter": training_fighter,
            "fighter_setup": fighter_setup,
            "coach_drills": list_coach_drills(profile_id, int(training_fighter["id"])) if training_fighter else [],
            "can_write_drills": training_fighter is not None,
            "setup_choices": {"stance": STANCES, "experience": EXPERIENCE, "trains_with": TRAINS_WITH},
            "standing": camp_standing(points, sessions, today),
            # The last 30, 60 and 90 days (app/progress_periods.py).
            "periods": period_summary(progress.get("points") or [], sessions),
            "points_history": points_history(points),
            # The stats-only Fight Camp story card (static/camp_share.js).
            "camp_card": {
                "improved": sum(1 for result in results.values() if result["improved"]),
                "sessions": sum(counted.values()),
            },
            # One card per mission at whatever stage it is, and the one thing
            # to do next at the top. See core/camp.py.
            "board": board,
            "today": next_step(camp, board, paid_sessions_on(sessions, today), bool(fights)),
            "session_message": TRAINING_VERDICT_MESSAGES.get(session, "").format(
                points=SESSION_POINTS, cap=DAILY_COUNTED_SESSIONS),
            # For the pop-up: only a session that just earned points.
            "session_points": SESSION_POINTS if session == "counted" else 0,
            "points_rules": {"session": SESSION_POINTS, "daily": DAILY_COUNTED_SESSIONS,
                             "done": MISSION_DONE_POINTS, "improved": IMPROVED_POINTS,
                             "redeem_cost": REDEEM_COST, "redeem_per_month": REDEEM_PER_MONTH},
            "redeem_message": REDEEM_MESSAGES.get(redeem, "").format(cost=REDEEM_COST, cap=REDEEM_PER_MONTH),
            "extra_analyses": (analysis_allowance(int(account["id"]))["bonus_remaining"]
                               if (account := _account(request)) else 0),
            "fights": fights,
            # A coach triages a squad; an athlete fixes one thing. This is the
            # coach half - every fight in order and which way the numbers are
            # moving. See core/squad.py.
            "squad": build_squad_view(fights),
            # The roster is what the per-row assign control offers.
            "roster": list_fighters(profile_id),
            # A rejected roster addition comes back here rather than as a 400
            # page, so the coach keeps the squad they were looking at. The
            # typed name comes back with it - being told the name was wrong
            # and then having to retype it is two punishments for one slip.
            "roster_error": error[:200],
            "roster_name": name[:80],
            # Which add-a-fighter form was refused: the one at the top of the
            # page (at=top) or the one in the squad tools.
            "roster_at_top": at == "top",
        },
    )


def _form_refusal(message: str, next_path: str, fallback: str) -> RedirectResponse:
    """Send a refused submission back to the page it came from, with the reason.

    Raising HTTPException renders the error page over whatever the visitor was
    doing. For a genuinely broken request that is right; for a mistyped
    password or an unticked box it throws away the page, every other field on
    it, and any idea of where they were. These refusals belong beside the
    field.

    The message rides in ?error= rather than in a session, because there is no
    session store to put it in and the page reading it is the page they were
    already on. _safe_next keeps the destination on this site; anything else
    falls back.
    """
    split = urlsplit(_safe_next(next_path, fallback))
    query = parse_qs(split.query)
    query["error"] = [message]
    return RedirectResponse(
        urlunsplit(split._replace(query=urlencode(query, doseq=True))), status_code=303)


def _roster_refusal(message: str, typed: str, *, at_top: bool = False) -> RedirectResponse:
    """Send a rejected roster addition back to Fight Camp, message and name intact.

    at_top: it came from the fighter bar at the top of the page, so the
    message goes back there rather than into the squad tools below.
    """
    fields = {"error": message, "name": " ".join(typed.split())[:80]}
    if at_top:
        fields["at"] = "top"
    return RedirectResponse(f"/camp?{urlencode(fields)}#{'fighters' if at_top else 'squad'}", status_code=303)


@app.post("/coach/fighters", dependencies=[Depends(require_csrf)])
def add_coach_fighter(request: Request, name: str = Form(...), next_path: str = Form("/camp#squad")):
    """Add someone to the roster without having to analyse a fight first.

    Filing an old fight needs a fighter to file it against, and until now the
    only way to create one was to upload a new fight and type a name on the
    setup page - so a workspace with fights but no roster had no way out of it.
    """
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login?next=/coach", status_code=303)
    roster = list_fighters(profile_id)
    cleaned = " ".join(name.split())
    at_top = next_path.startswith("/camp#fighters")
    # Both refusals return to /coach with the message instead of raising, which
    # rendered a full-page 400 and threw away the squad view. required= on the
    # input catches an empty box but not a box holding only spaces, so this is
    # reachable by typing one space, and it was the whole page for that.
    if not cleaned:
        return _roster_refusal("A fighter needs a name.", name, at_top=at_top)
    if not any(f["name"].lower() == cleaned.lower() for f in roster):
        capacity = roster_capacity(_request_plan(request), len(roster))
        if not capacity["can_add"]:
            return _roster_refusal(
                f"This plan holds {capacity['limit']} "
                f"fighter{'s' if capacity['limit'] != 1 else ''} and they are all in use. "
                "Archive one you no longer coach, or move to a plan with more room.",
                name, at_top=at_top,
            )
    create_fighter(profile_id, cleaned)
    return RedirectResponse(_safe_next(next_path, "/camp#squad"), status_code=303)


@app.post("/coach/fights/{job_id}/fighter", dependencies=[Depends(require_csrf)])
def assign_fight_to_fighter(
    request: Request,
    job_id: str,
    fighter_id: str = Form(""),
    next_path: str = Form("/camp#squad"),
):
    """File a past fight against a fighter.

    Fights analysed before the roster existed have no owner, so they produce no
    comparison and no trend. Rather than guess one for them - which is the bug
    the roster replaced - they are listed as unfiled and assigned here.
    """
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login?next=/coach", status_code=303)
    chosen = int(fighter_id) if fighter_id.strip().isdigit() else None
    if not assign_fighter_to_fight(profile_id, job_id, chosen):
        raise HTTPException(404, "That fight or fighter is not in this workspace.")
    return RedirectResponse(_safe_next(next_path, "/camp#squad"), status_code=303)


@app.post("/coach/assignments", dependencies=[Depends(require_csrf)])
def create_coach_assignment(
    request: Request,
    title: str = Form(...),
    detail: str = Form(""),
    next_path: str = Form("/camp#assignments"),
):
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login?next=/coach", status_code=303)
    title, detail = title.strip()[:100], detail.strip()[:600]
    if not title:
        raise HTTPException(400, "Assignment title is required.")
    add_assignment(profile_id, title, detail)
    return RedirectResponse(_safe_next(next_path, "/camp#assignments"), status_code=303)


@app.post("/coach/assignments/{assignment_id}/toggle", dependencies=[Depends(require_csrf)])
def update_coach_assignment(
    request: Request,
    assignment_id: int,
    next_path: str = Form("/camp#assignments"),
):
    profile_id = _profile_id(request)
    if profile_id is None or not toggle_assignment(assignment_id, profile_id):
        raise HTTPException(404)
    # Finishing something you trained for: once per item, and only with at
    # least one counted session behind it, so ticking a box alone earns nothing.
    done = any(item["id"] == assignment_id and item["status"] == "complete"
               for item in list_assignments(profile_id))
    trained = any(session["assignment_id"] == assignment_id and session["verdict"] == "counted"
                  for session in list_training_sessions(profile_id))
    if done and trained:
        award_points(profile_id, MISSION_DONE_POINTS, "mission_done", str(assignment_id))
    return RedirectResponse(_safe_next(next_path, "/camp#assignments"), status_code=303)


@app.post("/camp/missions", dependencies=[Depends(require_csrf)])
def take_camp_mission(request: Request, job_id: str = Form(...), index: int = Form(...)):
    """Take on a mission: it joins the list, remembering the number it is for.

    The mission is rebuilt from the fight's own report rather than read from
    the form, so the number a later fight is compared with is the measured
    one and not whatever a request says it was.
    """
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login?next=/camp", status_code=303)
    fight = get_fight(job_id)
    if not fight or int(fight["profile_id"]) != profile_id:
        raise HTTPException(404)
    report = json.loads(Path(fight["report_path"]).read_text(encoding="utf-8"))
    attach_plausibility(report, Path(fight["report_path"]).parent / "tracking.jsonl")
    refresh_identity_integrity(report)
    fighter = _camp_fighter(report, (get_profile(profile_id) or {}).get("default_fighter", "A"))
    missions = missions_from_report(report, fighter)["missions"]
    if not 0 <= index < len(missions):
        raise HTTPException(404)
    mission = missions[index]
    detail = (mission["exercise"] or "") + (f" Target: {mission['target']}" if mission["target"] else "")
    assignment_id = add_assignment(profile_id, mission["title"][:100], detail.strip()[:600])
    if mission.get("metric") and mission.get("measured") is not None:
        link_camp_mission(assignment_id, profile_id, job_id, fighter, mission["metric"], mission["measured"])
    return RedirectResponse("/camp#missions", status_code=303)


# Training clips are checked and deleted inside the request, so they have to
# fit one: under the host's ~134 MiB request ceiling (core/chunked_upload.py).
TRAINING_UPLOAD_BYTES = 120 * 1024 * 1024
limit_upload_route("/camp/sessions/", TRAINING_UPLOAD_BYTES)
TRAINING_VERDICT_MESSAGES = {
    "counted": "Session counted: +{points} points.",
    "daily_cap": "Session counted, but you have had today's {cap} sessions' points. It still counts for your streak.",
    "duplicate": "That clip was already uploaded, so it was not counted again.",
    "too_short": "That clip is under a minute. Film at least one minute of the drill.",
    "too_long": "That clip is over 20 minutes. Upload one drill at a time.",
    "no_movement": "Nothing was moving in most of that clip. Film yourself doing the drill.",
    "unreadable": "That file could not be read as a video.",
    "too_large": "That video's resolution is too high to check. Film at 1080p or lower.",
}


REDEEM_MESSAGES = {
    "bought": "Done: you have an extra analysis. It is used when your plan's own analyses run out.",
    "not_enough_points": "Not enough points yet: a free analysis costs {cost}.",
    "monthly_cap": "You have had this month's {cap} free analyses. More next month.",
}


@app.post("/camp/redeem", dependencies=[Depends(require_csrf)])
def redeem_camp_points(request: Request):
    """Spend Fight Camp points on one extra analysis (core.db.redeem_points_for_analysis)."""
    _enforce_rate_limit(request, "camp_redeem", 10, 3600)
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login?next=/camp", status_code=303)
    outcome = redeem_points_for_analysis(profile_id, REDEEM_COST, REDEEM_PER_MONTH,
                                         datetime.now(timezone.utc).strftime("%Y-%m"))
    if outcome == "bought":
        account = _account(request)
        record_security_event("points_redeemed_for_analysis",
                              account_id=int(account["id"]) if account else None,
                              resource_type="points", resource_id=str(REDEEM_COST))
    return RedirectResponse(f"/camp?redeem={outcome}", status_code=303)


@app.post("/camp/sessions/{assignment_id}", dependencies=[Depends(require_csrf)])
def upload_training_session(request: Request, assignment_id: int, video: UploadFile = File(...)):
    """One training clip for one item on the list: checked, scored, deleted.

    Only the clip's fingerprint and what the check found are kept
    (training_sessions); the video is removed before the response, whatever
    the verdict. See core/training_check.py for what the check can and cannot
    tell.
    """
    _enforce_rate_limit(request, "training_sessions", 12, 3600)
    profile_id = _profile_id(request)
    if profile_id is None:
        return RedirectResponse("/login?next=/camp", status_code=303)
    if not any(item["id"] == assignment_id for item in list_assignments(profile_id)):
        raise HTTPException(404)
    folder = UPLOADS / "training"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.video"
    try:
        digest = _save_upload_limited(video, path, TRAINING_UPLOAD_BYTES)
        # The same two gates as a fight, before any decoder sees the file: the
        # bytes have to be a video container, and the malware scan has to pass.
        if not looks_like_video(path):
            found = {"verdict": "unreadable", "duration_seconds": None, "moving_share": None}
            earlier = []
        else:
            scan = scan_upload(path)
            if not scan["clean"]:
                if scan["status"] == "infected":
                    record_security_event("malware_upload_blocked", severity="warning")
                    raise HTTPException(400, "This file did not pass the upload safety scan.")
                raise HTTPException(503, "Uploads are paused because the safety scanner is unavailable.")
            earlier = list_training_sessions(profile_id)
            if any(session["video_sha256"] == digest for session in earlier):
                found = {"verdict": "duplicate", "duration_seconds": None, "moving_share": None}
            else:
                found = check_training_video(str(path))
    finally:
        path.unlink(missing_ok=True)
    verdict, points = found["verdict"], 0
    if verdict == "counted":
        if paid_sessions_on(earlier, datetime.now(timezone.utc).date()) < DAILY_COUNTED_SESSIONS:
            points = SESSION_POINTS
    session_id = record_training_session(profile_id, assignment_id, digest, found["duration_seconds"],
                                         found["moving_share"], verdict, points)
    if points:
        award_points(profile_id, points, "session", str(session_id))
    shown = "daily_cap" if verdict == "counted" and not points else verdict
    return RedirectResponse(f"/camp?session={shown}#today", status_code=303)


def _camp_fighter(report: dict, default_fighter: str) -> str:
    """The fighter a report follows for this athlete."""
    video = report.get("video") or {}
    fighter = video.get("focus_fighter") or video.get("analysis_target")
    return fighter if fighter in {"A", "B"} else default_fighter


@app.get("/privacy", response_class=HTMLResponse)
def privacy_page(request: Request):
    return templates.TemplateResponse(
        request=request, name="privacy.html",
        context={
            "request": request, "guest_retention_hours": GUEST_RETENTION_HOURS,
            "video_retention_days": SETTINGS.saved_video_retention_days,
            "minimum_account_age": SETTINGS.minimum_account_age,
            "launch": launch_readiness(), "policy_version": SETTINGS.policy_version,
        },
    )


@app.post("/cookie-preferences", dependencies=[Depends(require_csrf)])
def save_cookie_preferences(
    request: Request,
    choice: str = Form(...),
    next_path: str = Form("/"),
    analytics: bool = Form(False),
):
    if choice == "all":
        analytics = True
        value = "all"
    elif choice == "essential":
        analytics = False
        value = "essential"
    elif choice == "custom":
        value = "custom-analytics" if analytics else "essential"
    else:
        raise HTTPException(400, "Choose a valid cookie preference.")
    account = _account(request)
    owner = {"profile_id": int(account["profile_id"])} if account else {"guest_id": request.state.guest_id}
    if account:
        update_cookie_preferences(int(account["id"]), analytics=analytics, marketing=False)
    record_legal_acceptance(
        "cookie_preferences", SETTINGS.policy_version, metadata={"analytics": analytics},
        current_status="accepted" if analytics else "declined", **owner,
    )
    response = RedirectResponse(_safe_next(next_path, "/"), status_code=303)
    response.set_cookie(
        COOKIE_PREFERENCES_COOKIE, f"{value}:{SETTINGS.policy_version}",
        max_age=60 * 60 * 24 * 365,
        httponly=True, samesite="lax", secure=_request_is_secure(request),
    )
    if not analytics:
        _clear_analytics_cookies(request, response)
    return response


def _clear_analytics_cookies(request: Request, response: Response) -> None:
    """Withdrawing consent also removes the Google Analytics cookies already set
    (QA, 2026-12-12: _ga and _ga_<id> stayed after "off" was saved). gtag sets
    them on the site's own domain (".warrioriq.eu"), so they are expired both
    there and on the exact host."""
    host = (request.url.hostname or "").lower()
    site = host[4:] if host.startswith("www.") else host
    for name in request.cookies:
        if name in {"_ga", "_gid", "_gat"} or name.startswith(("_ga_", "_gat_")):
            response.delete_cookie(name, path="/")
            if site and "." in site:
                response.delete_cookie(name, path="/", domain=f".{site}")


@app.get("/policies", response_class=HTMLResponse)
def policies_updated(request: Request, next: str = "/camp"):
    """Ask an account whose accepted policy version is behind the current one.

    Reached only after authentication, so there is an account to compare
    against - which is what /login could never do, and why it asked everybody
    on every sign-in instead.
    """
    account = _account(request)
    if account is None:
        return RedirectResponse("/login", status_code=303)
    if not policies_outdated(account):
        return RedirectResponse(_safe_next(next), status_code=303)
    return templates.TemplateResponse(
        request=request, name="policies.html",
        context={
            "request": request, "next_path": _safe_next(next),
            "accepted_version": account["terms_version"],
            "policy_version": SETTINGS.policy_version,
        },
    )


@app.post("/policies", dependencies=[Depends(require_csrf)])
def accept_updated_policies(
    request: Request,
    next_path: str = Form("/camp"),
    accept_policies: bool = Form(False),
):
    account = _account(request)
    if account is None:
        return RedirectResponse("/login", status_code=303)
    if not accept_policies:
        return templates.TemplateResponse(
            request=request, name="policies.html",
            context={
                "request": request, "next_path": _safe_next(next_path),
                "accepted_version": account["terms_version"],
                "policy_version": SETTINGS.policy_version,
                "error": "Accept the updated policies to continue.",
            },
            status_code=400,
        )
    record_policy_reacceptance(int(account["id"]))
    record_legal_acceptance(
        "account_policy_reacceptance", SETTINGS.policy_version,
        profile_id=int(account["profile_id"]),
        metadata={"previous_version": account["terms_version"]},
    )
    return RedirectResponse(_safe_next(next_path), status_code=303)


@app.get("/legal", response_class=HTMLResponse)
def legal_center(request: Request):
    return templates.TemplateResponse(
        request=request, name="legal.html",
        context={
            "request": request, "documents": LEGAL_DOCUMENTS,
            "launch": launch_readiness(), "policy_version": SETTINGS.policy_version,
            "launch_checklist_visible": SETTINGS.show_launch_checklist,
        },
    )


@app.get("/terms", response_class=HTMLResponse)
@app.get("/cookies", response_class=HTMLResponse)
@app.get("/acceptable-use", response_class=HTMLResponse)
@app.get("/refunds", response_class=HTMLResponse)
@app.get("/video-upload-policy", response_class=HTMLResponse)
@app.get("/sports-medical-disclaimer", response_class=HTMLResponse)
@app.get("/eula", response_class=HTMLResponse)
@app.get("/dmca", response_class=HTMLResponse)
@app.get("/accessibility", response_class=HTMLResponse)
@app.get("/ai-transparency", response_class=HTMLResponse)
@app.get("/security", response_class=HTMLResponse)
@app.get("/subprocessors", response_class=HTMLResponse)
@app.get("/contact", response_class=HTMLResponse)
def legal_document(request: Request):
    slug = request.url.path.strip("/")
    # resolve_document, not a raw LEGAL_DOCUMENTS lookup: /contact names the
    # address for each purpose inline, and the placeholders are filled per
    # request so a changed setting needs only a restart.
    document = resolve_document(slug)
    if document is None:
        raise HTTPException(404)
    return templates.TemplateResponse(
        request=request, name="legal_document.html",
        context={
            "request": request, "document": document, "slug": slug,
            "launch": launch_readiness(), "policy_version": SETTINGS.policy_version,
        },
    )


@app.get("/copyright-report", response_class=HTMLResponse)
def copyright_report_page(request: Request):
    return templates.TemplateResponse(
        request=request, name="copyright_report.html",
        context={"request": request, "submitted": False, "reference": None,
                 "error": "", "form": {}},
    )


@app.post("/copyright-report", response_class=HTMLResponse, dependencies=[Depends(require_csrf)])
def submit_copyright_report(
    request: Request,
    email: str = Form(...),
    details: str = Form(...),
    resource_id: str = Form(""),
    good_faith: bool = Form(False),
):
    _enforce_rate_limit(request, "copyright-report", 6, 3600)
    if not valid_email(email) or len(details.strip()) < 40 or not good_faith:
        # Raising here replaced the page with a 400 and threw the report away.
        # The browser's own minlength counts raw characters while this counts
        # stripped ones, so a padded report passes the form and fails here -
        # reachable by ordinary typing, and it cost the visitor everything
        # they had written.
        return templates.TemplateResponse(
            request=request, name="copyright_report.html",
            context={
                "request": request, "submitted": False, "reference": None,
                "error": "Provide a valid email, a detailed good-faith report "
                         "and the required confirmation.",
                "form": {"email": email, "details": details, "resource_id": resource_id,
                         "good_faith": good_faith},
            },
            status_code=400,
        )
    report_id = create_moderation_report("copyright", email.strip().lower(), details.strip(), resource_id.strip())
    record_security_event("copyright_report_received", resource_type="moderation_report", resource_id=str(report_id))
    return templates.TemplateResponse(
        request=request, name="copyright_report.html",
        context={"request": request, "submitted": True, "reference": report_id},
    )


# The admin control room's routes live in app/admin_routes.py (2026-11-23).
admin_routes = _register_routes_from("app.admin_routes")



# A year, for a stylesheet or script whose ?v= is the current ASSET_VERSION
# (Lighthouse, 2026-11-22). That token is a hash of exactly these files, so a
# changed file is a new URL and a year-long copy can never be stale. Images and
# fonts are not in the hash, so they keep the week: a replaced photo would not
# change its URL.
_IMMUTABLE_CACHE = "public, max-age=31536000, immutable"
_WEEK_CACHE = "public, max-age=604800"


def _static_cache_control(request: Request) -> str:
    path = request.url.path
    hashed = path.count("/") == 2 and path.endswith((".css", ".js"))     # /static/<file>, what the hash reads
    return _IMMUTABLE_CACHE if hashed and request.query_params.get("v") == ASSET_VERSION else _WEEK_CACHE


@app.get("/assets/{bundle}.css", include_in_schema=False)
def css_bundle(bundle: str, request: Request):
    """Serve one concatenated stylesheet instead of several.

    Served from memory rather than written into app/static, because the web
    host's application directory is not somewhere to be generating files at
    import time. The version token in the URL is the same asset hash the
    individual stylesheets used, so a deploy still busts the cache.
    """
    text = CSS_BUNDLE_TEXT.get(bundle)
    if text is None:
        raise HTTPException(404)
    return Response(
        content=text,
        media_type="text/css",
        headers={"Cache-Control": _IMMUTABLE_CACHE if request.query_params.get("v") == ASSET_VERSION else _WEEK_CACHE},
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Serve the icon from the site root.

    Search engines request /favicon.ico directly rather than reading the page's
    <link rel="icon">, so a 404 here is why WarriorIQ showed a blank icon in
    search results even though the logo was declared in the template.
    """
    return FileResponse(
        ROOT / "app" / "static" / "favicon.ico",
        media_type="image/x-icon",
        headers={"Cache-Control": "public, max-age=604800"},
    )


@app.get("/robots.txt", response_class=PlainTextResponse)
def robots_txt():
    if not SETTINGS.public_base_url:
        return PlainTextResponse("User-agent: *\nDisallow: /\n")
    disallowed = "\n".join(f"Disallow: {prefix}" for prefix in PRIVATE_ROUTE_PREFIXES
                            if prefix not in UNADVERTISED_PRIVATE_PREFIXES)
    return PlainTextResponse(
        f"User-agent: *\nAllow: /\n{disallowed}\nSitemap: {SETTINGS.public_base_url}/sitemap.xml\n"
    )


@app.get("/llms.txt", response_class=PlainTextResponse, include_in_schema=False)
def llms_txt():
    """A plain description of WarriorIQ for AI tools (app/discovery.py, 2026-11-25)."""
    from app import discovery

    return PlainTextResponse(discovery.llms_txt(SETTINGS.public_base_url or ""),
                             media_type="text/plain; charset=utf-8")


@app.get("/indexnow-key.txt", response_class=PlainTextResponse, include_in_schema=False)
def indexnow_key_file():
    """The IndexNow key, where the protocol looks for it (app/discovery.py)."""
    from app import discovery

    key = discovery.indexnow_key(DATA_ROOT)
    if not key:
        raise HTTPException(404)
    return PlainTextResponse(key)


def _deployed_commit() -> str:
    """Read the commit stamped into the app root at deploy time.

    Environment variables and code are deployed by separate cPanel steps, so a
    restart can pick up new settings while still running old code. Reporting
    the deployed commit makes that mismatch visible instead of leaving it to be
    inferred from which routes happen to 404.
    """
    try:
        return (ROOT / "DEPLOYED_COMMIT").read_text(encoding="utf-8").strip()[:40] or "unknown"
    except OSError:
        return "unknown"


# What this process started with, captured once at import.
#
# /health used to read the file on every request, so it reported whatever the
# last deploy had written even when the worker serving that request was still
# running the previous code. A deploy that copied every file but never recycled
# the process therefore looked perfectly healthy. This constant can only move
# when the process itself is replaced, which is the whole point of it.
RUNNING_COMMIT = _deployed_commit()


# --------------------------------------------------------------------------
# Chunked upload
#
# A phone films 1080p at 8-17 Mbps, so two minutes of fight is 140-260 MB,
# and a single POST of that has nothing to resume from. The same path to the
# live host measured 183 KiB/s and 3.5 MiB/s within an hour - twenty-three
# minutes and seventy seconds for the same file - and neither sample came
# from a phone on mobile data at a venue. That spread is the argument: a
# dropped connection costs one chunk here rather than the whole fight.
#
# /upload is untouched and stays the fallback. See core/chunked_upload.py.
# --------------------------------------------------------------------------


def _chunked_enabled() -> None:
    """404 when the path is switched off, before anything else runs.

    As an inline check at the top of each handler this ran *after*
    require_csrf, so a caller with no token got 403 - which says the route
    exists. Live, that is what /api/upload/probe answered while disabled. A
    switched-off endpoint should be indistinguishable from one that was never
    built, and dependencies run in order, so the gate goes first.
    """
    if not SETTINGS.chunked_upload_enabled:
        raise HTTPException(404)


def _probe_enabled() -> None:
    """The same, for the diagnostic endpoint - which matters more, because it
    exists to absorb large bodies."""
    if not SETTINGS.upload_probe_enabled:
        raise HTTPException(404)


def _chunked_failure(error: ChunkedUploadError) -> JSONResponse:
    payload = {"detail": error.detail}
    if error.offset is not None:
        payload["offset"] = error.offset
    return JSONResponse(payload, status_code=error.status)


def _release_chunked(account_id: int, job_id: str) -> None:
    """Give back everything begin took."""
    discard_chunked(job_id)
    release_analysis(account_id, job_id)
    release_upload_storage(job_id)


@app.post("/api/upload/begin", dependencies=[Depends(_chunked_enabled), Depends(require_csrf)])
async def chunked_upload_begin(request: Request):
    """Reserve capacity and open a session, before any bytes are sent.

    Admission is the part that changes shape. _admit_fight_upload reserves and
    then releases in a `finally` unless the response was a 201 - which is right
    for one request that carries the whole fight, and wrong here, where the
    reservation has to outlive this response and cover every chunk that
    follows. So this reserves, and the release moves to finish, abort, and the
    lease sweep as the backstop.

    The consent answers arrive here too, which is stricter than the single
    request path rather than looser: not one byte of somebody's footage is
    accepted before they have said they have the right to upload it.
    """
    account = _account(request)
    if not account:
        return JSONResponse(
            {"detail": "Create a free account or sign in to analyse a fight."},
            status_code=401)
    if hold := _guardian_hold(account):
        return _refusal(request, hold, 403)
    account_id = int(account["id"])
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001 - a malformed body is a 400, not a 500
        raise HTTPException(400, "Malformed request.") from None
    if not isinstance(payload, dict):
        raise HTTPException(400, "Malformed request.")

    form = {key: value for key, value in payload.items()
            if key not in {"filename", "size"}}
    if not (form.get("rights_confirmed") and form.get("people_permissions_confirmed")):
        raise HTTPException(400, "Confirm you have the right to upload this video.")
    if str(form.get("minor_permission_status") or "") not in {"no_minors", "guardian_authorized"}:
        raise HTTPException(400, "Answer whether anyone in the video is under 18.")

    job_id = uuid.uuid4().hex[:12]
    reserved = False
    ceiling = min(MAX_FIGHT_BYTES, SETTINGS.max_chunked_upload_bytes)
    try:
        declared = int(payload.get("size") or 0)
    except (TypeError, ValueError):
        declared = 0
    try:
        _enforce_rate_limit(request, "fight-upload", 12, 600)
        # Reserve what this file says it is, not the largest file allowed. The
        # declared size is enforced chunk by chunk (append refuses anything
        # past it), so it is a real bound; reserving the 512 MB ceiling three
        # times over for a 40 MB clip made two unfinished uploads look like a
        # full account.
        await run_in_threadpool(
            reserve_upload_storage, account_id, job_id,
            min(declared, ceiling) if declared > 0 else ceiling)
        reserved = await run_in_threadpool(reserve_analysis, account_id, job_id)
        if not reserved:
            release_upload_storage(job_id)
            # The same explanation as the form upload above: the live page
            # uploads in chunks, and said only "allowance used" while an
            # upload waiting for its fighters held the analysis (live
            # walkthrough, 2026-10-26).
            held = _upload_holding_analysis(request)
            if held:
                return _refusal(request, (
                    f"Your analysis is being held by {held['name']}, which is still waiting for you to pick "
                    "the fighters. Pick the fighters to analyse it, or cancel it in your Fight library to "
                    "upload a different video."), 429)
            return _refusal(request, "Your analysis allowance is used for this period. "
                                     "It will reset automatically.", 429)
        session = await run_in_threadpool(
            begin_chunked, job_id, account_id,
            filename=str(payload.get("filename") or "fight.mp4"),
            declared_bytes=int(payload.get("size") or 0), form=form)
    except UploadCapacityError as exc:
        _unwind_chunked(account_id, job_id, reserved)
        return _refusal(request, str(exc), exc.status)
    except ChunkedUploadError as exc:
        _unwind_chunked(account_id, job_id, reserved)
        return _chunked_failure(exc)
    except Exception:
        _unwind_chunked(account_id, job_id, reserved)
        raise
    return JSONResponse({
        "job_id": session.job_id,
        "chunk_size": SETTINGS.upload_chunk_bytes,
        "offset": 0,
        "expires_in": SETTINGS.upload_timeout_seconds,
    }, status_code=201)


def _unwind_chunked(account_id: int, job_id: str, reserved: bool) -> None:
    """Undo exactly as much of begin as actually happened."""
    if reserved:
        _release_chunked(account_id, job_id)
    else:
        discard_chunked(job_id)
        release_upload_storage(job_id)


@app.put("/api/upload/{job_id}/chunk", dependencies=[Depends(_chunked_enabled), Depends(require_csrf)])
async def chunked_upload_chunk(request: Request, job_id: str, offset: int = 0):
    """Append one piece, if it continues where the file currently ends."""
    account = _account(request)
    if not account:
        raise HTTPException(401, "Sign in to continue this upload.")
    try:
        session = await run_in_threadpool(load_chunked, job_id, int(account["id"]))
        body = await request.body()
        received = await run_in_threadpool(append_chunk, session, offset, body)
    except ChunkedUploadError as exc:
        return _chunked_failure(exc)
    # Every piece pushes the expiry out. Without this the sweep reclaims an
    # upload that is still arriving, which is exactly the slow transfer this
    # path exists to carry.
    await run_in_threadpool(extend_lease, job_id)
    return JSONResponse({"offset": received, "declared": session.declared_bytes,
                         "complete": received >= session.declared_bytes})


@app.get("/api/upload/{job_id}/status", dependencies=[Depends(_chunked_enabled)])
async def chunked_upload_status(request: Request, job_id: str):
    """Where to resume. Lets a reloaded page pick up an upload in progress."""
    account = _account(request)
    if not account:
        raise HTTPException(401, "Sign in to continue this upload.")
    try:
        session = await run_in_threadpool(load_chunked, job_id, int(account["id"]))
    except ChunkedUploadError as exc:
        return _chunked_failure(exc)
    return JSONResponse({"offset": session.received_bytes,
                         "declared": session.declared_bytes,
                         "complete": session.complete})


# A frame the browser captured while the upload runs is a picture, not a video:
# far smaller than the selection-frame ceiling, which also allows huge stills.
MAX_EARLY_FRAME_BYTES = 4 * 1024 * 1024


@app.post("/api/upload/{job_id}/people", dependencies=[Depends(_chunked_enabled), Depends(require_csrf)])
async def chunked_upload_people(request: Request, job_id: str):
    """The people in a frame the browser took from the video still uploading.

    2026-10-27: a 3-minute phone video took 11 minutes to upload at 0.5 MB/s,
    and picking the fighters only began after it. The upload page now shows a
    frame from the file on the phone and lets them be tapped while the bytes
    are still travelling; this finds the people to tap. Nothing is stored -
    once the upload finishes, the page sends the chosen frame to
    /api/selection-frame and the boxes to /api/start like the fighter page.
    """
    account = _account(request)
    if not account:
        raise HTTPException(401, "Sign in to continue this upload.")
    _enforce_rate_limit(request, "early-people", 60, 300)
    try:
        await run_in_threadpool(load_chunked, job_id, int(account["id"]))
    except ChunkedUploadError as exc:
        return _chunked_failure(exc)
    body = await request.body()
    if not body or len(body) > MAX_EARLY_FRAME_BYTES:
        raise HTTPException(400, "No usable picture arrived.")
    frame = await run_in_threadpool(cv2.imdecode, np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "That is not a picture.")
    people = await run_in_threadpool(detect_people_in_frame, frame)
    if people is None:
        return {"people": [], "score": 0.0, "pair_found": False, "availability": "manual_only"}
    height, width = frame.shape[:2]
    # Small figures are crowd, not fighters, and too small to tap - as on the
    # fighter page (detect_people).
    tall = [p for p in people if p["box"][3] - p["box"][1] >= 0.10 * height]
    for person in tall:
        person["referee_like"] = looks_like_referee(frame, person["box"])
        person["cut_at_side"] = cut_at_side(person["box"], width)
    score, pair = pair_score(tall, height)
    return {"people": [{"box": p["box"], "confidence": p["confidence"]} for p in tall],
            "score": float(score), "pair_found": pair is not None,
            "suggested": list(pair) if pair is not None else None,
            "availability": "candidates_ready"}


@app.post("/api/upload/{job_id}/abort", dependencies=[Depends(_chunked_enabled), Depends(require_csrf)])
async def chunked_upload_abort(request: Request, job_id: str):
    """Give the capacity back rather than waiting for the sweep.

    max_pending_uploads is 2, so two abandoned sessions lock an account out of
    uploading until their leases expire. Somebody who changes their mind
    should not have to wait fifteen minutes.
    """
    account = _account(request)
    if not account:
        raise HTTPException(401, "Sign in to continue this upload.")
    account_id = int(account["id"])
    try:
        await run_in_threadpool(load_chunked, job_id, account_id)
    except ChunkedUploadError as exc:
        return _chunked_failure(exc)
    await run_in_threadpool(_release_chunked, account_id, job_id)
    return JSONResponse({"released": True})


@app.post("/api/upload/{job_id}/finish", dependencies=[Depends(_chunked_enabled), Depends(require_csrf)])
async def chunked_upload_finish(request: Request, job_id: str):
    """Hand the assembled file to the pipeline the single-request path uses.

    Everything after the bytes land is identical for both paths - the
    container check, the malware scan, the container normalisation, the
    decode, the duration and pixel limits, the selection frame, the job row -
    so it is called rather than copied. A second implementation of two hundred
    lines of upload handling is a second implementation to keep in step, and
    the one thing worse than an upload path with a bug is two of them with
    different bugs.

    The form answers were captured at `begin`, before any footage was
    accepted, and are replayed here.
    """
    account = _account(request)
    if not account:
        raise HTTPException(401, "Sign in to continue this upload.")
    account_id = int(account["id"])
    try:
        session = await run_in_threadpool(load_chunked, job_id, account_id)
        video_path = await run_in_threadpool(finalise_chunked, session)
    except ChunkedUploadError as exc:
        return _chunked_failure(exc)

    form = session.form

    def text(name: str, fallback: str = "") -> str:
        value = form.get(name)
        return fallback if value is None else str(value)

    def number(name: str, fallback: float) -> float:
        try:
            return float(form.get(name))
        except (TypeError, ValueError):
            return fallback

    def flag(name: str) -> bool:
        value = form.get(name)
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    # The handler reads the job id off request.state, because for /upload the
    # admission middleware puts it there. Here admission happened at `begin`,
    # so the same slot is filled from the session rather than re-reserved.
    request.state.upload_job_id = session.job_id
    # The handler renders the frame page unless the caller asked for JSON, and
    # the caller here is always a script. Forcing it makes finish's contract
    # its own rather than a consequence of what the client happened to send -
    # and the first run of this returned a 200 HTML page, which the success
    # check below then read as a failure and handed the reservation back
    # underneath a fight that had actually uploaded.
    request.scope["headers"] = [
        (name, value) for name, value in request.scope["headers"]
        if name != b"accept"
    ] + [(b"accept", b"application/json")]
    # Starlette memoises request.headers on first read, and require_csrf has
    # already read it by the time this runs - so rewriting the scope alone
    # changed nothing and the handler went on rendering HTML.
    request.__dict__.pop("_headers", None)
    background = BackgroundTasks()
    try:
        response = await upload(
            request=request,
            background=background,
            video=StoredUpload(video_path, session.original_name),
            fight_type=text("fight_type", "competition"),
            analysis_target=text("analysis_target", "BOTH"),
            ruleset=text("ruleset", "K1"),
            start_seconds=number("start_seconds", 0.0),
            end_seconds=text("end_seconds"),
            round_count=int(number("round_count", 3)),
            round_duration_seconds=number("round_duration_seconds", 0.0),
            break_duration_seconds=number("break_duration_seconds", 60.0),
            selected_rounds=text("selected_rounds", "ALL"),
            openai_identity_recovery=flag("openai_identity_recovery"),
            external_ai_guardian_permission=flag("external_ai_guardian_permission"),
            training_consent=flag("training_consent"),
            fighter_id=text("fighter_id"),
            fighter_name=text("fighter_name"),
            # Left out until 2026-10-20: upload() then got its Form("") default
            # object, and the report named the opponent "annotation=str ...".
            event_name=text("event_name"),
            opponent_name=text("opponent_name"),
            rights_confirmed=flag("rights_confirmed"),
            people_permissions_confirmed=flag("people_permissions_confirmed"),
            minor_permission_status=text("minor_permission_status", "no_minors"),
        )
    except HTTPException as exc:
        # The pipeline refused the file - not a video, would not decode, too
        # long. The reservation has to go back, exactly as the single-request
        # path's `finally` would have returned it.
        await run_in_threadpool(_release_chunked, account_id, job_id)
        raise exc
    except Exception:
        await run_in_threadpool(_release_chunked, account_id, job_id)
        raise

    # Any refusal, however it is spelled. Listing the success codes instead
    # meant a response nobody anticipated was treated as a failure.
    if response.status_code >= 400:
        await run_in_threadpool(_release_chunked, account_id, job_id)
        return response
    # The job owns the reservation now; only the storage lease is handed back,
    # because the fight row is what accounts for the bytes from here on.
    await run_in_threadpool(release_upload_storage, job_id)
    # upload() collects deferred work - the shot profile scan - on the
    # BackgroundTasks it was handed. Calling it directly means attaching them
    # to the response ourselves, or they are silently dropped.
    response.background = background
    return response


@app.put("/api/upload/probe", include_in_schema=False,
         dependencies=[Depends(_probe_enabled), Depends(require_csrf)])
async def upload_probe(request: Request):
    """Measure what this host accepts in one request body, and how.

    The 130 MiB ceiling WarriorIQ enforces is attributed to the web host, and
    that attribution is doubtful. The recorded symptom - refused at exactly
    130 MiB with a 500 rather than a 413 - is exactly what this application's
    own UploadBodyLimitMiddleware does when a body arrives with no
    Content-Length to pre-check, and 130 MiB is exactly the default of
    SETTINGS.max_upload_bytes. Asked directly, the live host returns
    100 Continue for a declared 200 MiB, so Apache is not refusing on size
    before the body.

    Designing a chunked upload around a ceiling nobody has measured would be
    building on the same guess. So this measures three things a local test
    cannot:

      * the largest body this host will carry into the application;
      * whether it arrives streamed or buffered, which decides chunk size;
      * how long it is allowed to take, which is a separate wall from size.

    It writes nothing. The body is counted and discarded, so a probe cannot
    fill the disk or leave an orphan. Off by default, admin only, and it
    deliberately bypasses no limit - the point is to find out where they are.
    """
    if not _is_admin(request):
        raise HTTPException(404)
    _enforce_rate_limit(request, "upload-probe", 20, 600)
    declared = request.headers.get("content-length")
    started = time.perf_counter()
    received = 0
    pieces = 0
    largest = 0
    # Streamed, never read(): the question is partly whether this host hands
    # the body over in pieces at all, and request.body() would hide that by
    # buffering it first.
    async for chunk in request.stream():
        received += len(chunk)
        if chunk:
            pieces += 1
            largest = max(largest, len(chunk))
    elapsed = time.perf_counter() - started
    LOGGER.info("upload_probe received=%d declared=%s pieces=%d seconds=%.2f",
                received, declared, pieces, elapsed)
    return JSONResponse({
        "received_bytes": received,
        "received_mib": round(received / 1048576, 2),
        "declared_content_length": declared,
        # More than one piece means the body streamed. One piece the size of
        # the whole body means something upstream buffered it, and a chunk
        # size has to be chosen against that rather than against the wire.
        "pieces": pieces,
        "largest_piece_bytes": largest,
        "streamed": pieces > 1,
        "seconds": round(elapsed, 2),
        "app_limit_mib": round(min(SETTINGS.max_fight_bytes, SETTINGS.max_upload_bytes) / 1048576, 1),
    })


@app.get("/health", include_in_schema=False)
def health_check(request: Request):
    """Minimal deployment probe with no account, model or filesystem details.

    "commit" is the code actually running. "deployed" only appears when the
    files on disk are newer than the process serving them, which means a deploy
    copied its files without restarting the application.
    """
    # "fingerprint" is the analysis code's (core/build_info.py): a worker must
    # report the same one or it gets no fights, so it can be checked from
    # outside without a worker token. A hash says nothing about the code.
    payload = {"status": "ok", "service": "WarriorIQ", "commit": RUNNING_COMMIT,
               "fingerprint": analysis_fingerprint(), "release": release_version()}
    # The probe skips the per-visitor context (see _is_lightweight_request), so
    # the session is read here, and only when there is one to read.
    if not hasattr(request.state, "account") and request.cookies.get(SESSION_COOKIE):
        request.state.account = resolve_session(request.cookies.get(SESSION_COOKIE))
    # How long THIS process has been alive, and how much memory it is holding.
    #
    # Added to answer a question nothing else could. Measured from outside, the
    # site was taking 34 and 82 seconds to send a first byte while reporting 50
    # to 90 ms of its own work on the very same requests - and fast requests
    # were interleaved with the slow ones under continuous load. That shape is
    # not a slow application; it is requests waiting on a process that is
    # starting up, and `import app.main` alone costs 3.3s on a development
    # machine against a host measured 8 to 12 times slower.
    #
    # If successive calls to this endpoint report an uptime that keeps resetting
    # then the application is being recycled and every recycle is a stall for
    # whoever is browsing. If it climbs steadily, the wait is somewhere in front
    # of the application and no amount of work in here will shorten it. Two
    # numbers, one answer, and no way to get it from outside without them.
    # Shown only to a signed-in administrator. The probe is deliberately
    # minimal for everybody else - no account, model, path or worker detail -
    # and that decision has a test guarding it, so this adds nothing to what
    # the public sees.
    if _is_admin(request):
        payload["uptime_seconds"] = round(time.time() - PROCESS_STARTED_AT, 1)
        payload["pid"] = os.getpid()
        resident = _resident_megabytes()
        if resident is not None:
            payload["rss_mb"] = resident
    on_disk = _deployed_commit()
    if on_disk != RUNNING_COMMIT:
        payload["deployed"] = on_disk
        payload["restart_required"] = True
    return payload


@app.api_route("/healthz", methods=["GET", "HEAD"], include_in_schema=False)
def healthz():
    """The cheapest possible liveness answer, for an uptime monitor.

    No database, no disk, no session, no template: if this does not answer,
    the process is not serving at all, or something in front of it - the host,
    its firewall, a bot-challenge layer - is not letting the request through.
    /health adds the running commit; /ready checks the database, storage and
    worker and is the one to alert on for "analyses will not run".
    """
    return Response('{"status":"ok"}', media_type="application/json",
                    headers={"Cache-Control": "no-store"})


@app.get("/ready", include_in_schema=False)
def readiness_check():
    """Operational readiness: database, private storage and analysis worker."""
    from core.readiness import operational_readiness

    readiness = operational_readiness(worker_status())
    readiness["wake"] = {
        **wake_status(),
        "drain_interval_seconds": SETTINGS.wake_drain_interval_seconds,
        "magic_packet_configured": bool(SETTINGS.wol_mac and SETTINGS.wol_host),
    }
    return JSONResponse(readiness, status_code=200 if readiness["ready"] else 503)


@app.get("/sitemap.xml")
def sitemap_xml():
    base = SETTINGS.public_base_url
    # The same tuple the noindex rule reads, rather than a second copy of it.
    urls = "" if not base else "".join(
        f"<url><loc>{html.escape(base + path)}</loc></url>" for path in PUBLIC_INDEX_ROUTES
    )
    return Response(
        f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>',
        media_type="application/xml",
    )


@app.get("/accuracy", include_in_schema=False)
def accuracy_page() -> RedirectResponse:
    """Removed (owner, 2026-12-05: "Accuracy page. We don't want it."). Old
    links and search results land on the homepage instead of a 404."""
    return RedirectResponse("/", status_code=301)


class RingsidePayload(BaseModel):
    ruleset: str
    rounds: list[dict] = []


@app.get("/scorer", response_class=HTMLResponse)
def ringside_scorer_page(request: Request):
    """The free Ringside Scorer (owner, 2026-11-02; +1 / +2 and a deduction per
    corner since 2026-11-09): scored by core/ringside.py under the rules picked.
    Works with no upload and no analysis computer."""
    from core import ringside

    sports = [{"key": sport, "label": RULESET_SPORTS[sport],
               "rulesets": [{"key": key, "label": RULESET_LABELS[key],
                             "summary": ringside.rules_summary(key),
                             "ten_point_must": RULESETS[key].ten_point_must} for key in keys]}
              for sport, keys in SPORTS.items()]
    return templates.TemplateResponse(request=request, name="ringside.html", context={
        "request": request, "scorer_sports": sports})


@app.post("/api/ringside/score", dependencies=[Depends(require_csrf)])
def ringside_score(request: Request, payload: RingsidePayload):
    from core import ringside

    _enforce_rate_limit(request, "ringside", 1200, 600)
    try:
        return ringside.score(payload.ruleset, payload.rounds)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/kickboxing-fight-analysis", response_class=HTMLResponse)
@app.get("/k1-fight-analysis", response_class=HTMLResponse)
@app.get("/muay-thai-fight-analysis", response_class=HTMLResponse)
@app.get("/mma-fight-analysis", response_class=HTMLResponse)
@app.get("/boxing-fight-analysis", response_class=HTMLResponse)
@app.get("/taekwondo-fight-analysis", response_class=HTMLResponse)
@app.get("/ai-sparring-analysis", response_class=HTMLResponse)
@app.get("/keep-your-guard-up-drill", response_class=HTMLResponse)
@app.get("/balance-after-kicking-drill", response_class=HTMLResponse)
@app.get("/ring-centre-control-drill", response_class=HTMLResponse)
@app.get("/forward-pressure-drill", response_class=HTMLResponse)
@app.get("/footwork-drill-for-fighters", response_class=HTMLResponse)
@app.get("/fight-video-analysis-for-coaches", response_class=HTMLResponse)
@app.get("/how-to-record-a-fight-for-analysis", response_class=HTMLResponse)
@app.get("/how-to-analyse-a-fight-video", response_class=HTMLResponse)
@app.get("/how-fights-are-scored", response_class=HTMLResponse)
@app.get("/fight-pace-drill", response_class=HTMLResponse)
@app.get("/cut-angles-drill", response_class=HTMLResponse)
def search_guide_page(request: Request):
    slug = request.url.path.strip("/")
    page = SEARCH_GUIDES.get(slug)
    if page is None:
        raise HTTPException(404)
    base = SETTINGS.public_base_url
    if slug == "fight-video-analysis-for-coaches":
        page = {**page, "sections": [*page["sections"], _coach_plans_section()]}
    if sample_report_job():
        page = {**page, "related": [*page["related"], ("See a real sample report", "/sample-report")]}
    asked = {item["question"] for item in page["faqs"]}
    page = {**page, "faqs": page["faqs"] + [item for item in common_guide_faqs() if item["question"] not in asked]}
    schema = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "Article",
                "headline": page["heading"],
                "name": page["title"].removesuffix(" | WarriorIQ"),
                "description": page["description"],
                "inLanguage": "en-GB",
                "mainEntityOfPage": f"{base}/{slug}",
                "author": {"@type": "Organization", "name": "WarriorIQ", "url": f"{base}/"},
                "publisher": {"@type": "Organization", "name": "WarriorIQ", "url": f"{base}/",
                              "logo": {"@type": "ImageObject", "url": f"{base}/static/warrioriq-logo-192.png"}},
                "image": f"{base}/static/warrioriq-social-card.png",
            },
            {
                "@type": "BreadcrumbList",
                "itemListElement": [
                    {"@type": "ListItem", "position": 1, "name": "WarriorIQ", "item": f"{base}/"},
                    {"@type": "ListItem", "position": 2, "name": page["eyebrow"], "item": f"{base}/{slug}"},
                ],
            },
            {
                "@type": "FAQPage",
                "mainEntity": [
                    {
                        "@type": "Question",
                        "name": item["question"],
                        "acceptedAnswer": {"@type": "Answer", "text": item["answer"]},
                    }
                    for item in page["faqs"]
                ],
            },
        ],
    }
    return templates.TemplateResponse(
        request=request,
        name="search_guide.html",
        context={"request": request, "page": page, "schema": schema},
    )


@app.get("/pricing", response_class=HTMLResponse)
def pricing_page(request: Request):
    """Every plan on one page.

    This was split into an athlete tab and a coach tab, on the theory that each
    side should only see what applies to them. In practice a coach had to find
    a tab before finding a plan, and anyone landing on the wrong one concluded
    the other plans did not exist. The seat count on each card already says who
    it is for.
    """
    account = _account(request)
    return templates.TemplateResponse(
        request=request,
        name="pricing.html",
        context={
            "request": request, "plans": offered_plans(),
            # Four cards since 2026-11-30 (owner); retired plans stay valid
            # for whoever holds them, but are not sold.
            "plan_comparison": plan_comparison(),
            # So a plan too small for this roster says so on the card, rather
            # than failing after somebody has committed to buying it.
            "roster_held": len(list_fighters(int(account["profile_id"]))) if account else 0,
            "payments_enabled": SETTINGS.payments_enabled, "account": account,
            "allowance": analysis_allowance(int(account["id"])) if account else None,
            # The strip read analysis_allowance (which resolves through
            # effective_plan_key) while the card badge compared
            # plan_override or plan by hand - a second copy of the same
            # lookup, missing its complimentary-grant branch. So an account
            # holding a granted plan was told "Your current plan: Gym" above
            # a Starter card badged "Current plan". One resolver, both places.
            "current_plan_key": effective_plan_key(
                account.get("plan"), account.get("plan_override"), account.get("email"),
                account.get("plan_override_until"),
            ) if account else None,
            "plans_wanted": plans_wanted_by(int(account["id"])) if account else set(),
        },
    )


@app.post("/plan-interest/{plan_key}", dependencies=[Depends(require_csrf)])
def register_plan_interest(request: Request, plan_key: str, next_path: str = Form("/pricing")):
    """Record that somebody wants a paid plan that is not open yet.

    Every button on a paid card opened the workspace the visitor already had,
    so during early access there was no way to say which plan you actually
    wanted and no way to find out afterwards that anybody had.
    """
    account = _account(request)
    if not account:
        return RedirectResponse("/login?next=/pricing", status_code=303)
    if plan_key not in PLANS or plan_key == "free":
        raise HTTPException(404, "Unknown plan.")
    _enforce_rate_limit(request, "plan-interest", 30, 3600)
    record_plan_interest(int(account["id"]), plan_key)
    return RedirectResponse(f"{_safe_next(next_path, '/pricing')}#plan-{plan_key}", status_code=303)


@app.post("/share/{job_id}", dependencies=[Depends(require_csrf)])
def share_report(request: Request, job_id: str):
    _enforce_rate_limit(request, "report-share", 20, 3600)
    profile_id = _profile_id(request)
    fight = get_fight(job_id)
    if profile_id is None or not _request_plan(request).get("can_share"):
        raise HTTPException(403, "Private report sharing is available on Athlete, Pro, Coach and Gym plans.")
    if not fight or int(fight["profile_id"]) != profile_id:
        raise HTTPException(404)
    # A report that did not work is not sent to a coach (C3, QA 2026-10-11):
    # the button was offered on a failed analysis.
    if _report_failed(job_id):
        raise HTTPException(409, "This analysis did not work, so there is nothing to send to a coach. "
                                 "Fix it or analyse another video first.")
    token = session_token()
    expires = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()
    save_report_share(job_id, profile_id, token_digest(token), expires)
    # The link is only ever readable at this moment: the database keeps a digest,
    # not the token. Sending the coach's own view back here would strand the
    # athlete on a page with no address to copy, so return to the report with the
    # one-time link in hand.
    return RedirectResponse(f"/result/{job_id}?share={token}", status_code=303)


@app.get("/s/{token}", response_class=HTMLResponse)
def shared_report(request: Request, token: str):
    # The person holding the link is a coach, not the athlete: a bare "Not
    # Found" with "Start an analysis" told them nothing about what happened.
    gone = "This coach link has expired or was turned off. Ask the athlete to send a new one."
    share = get_report_share(token_digest(token))
    if not share:
        raise HTTPException(404, gone)
    return _read_only_report(request, share["job_id"], gone, expires_at=share["expires_at"])


# ---- Sample report ------------------------------------------------------------
#
# One real report anyone can read without an account (owner, 2026-12-05, from
# the positioning review). The owner picks one of their own fights on /admin;
# it is shown as a coach's share link shows a report - the summary only, with
# no video, filename or names. Nothing is public until the owner picks one.
# Kept as a small file beside the database, so no table changes for one value.

SAMPLE_REPORT_GONE = "There is no sample report at the moment."


def _sample_report_file() -> Path:
    return DB_PATH.parent / "sample_report.json"


def sample_report_job() -> str | None:
    """The fight shown at /sample-report, while it still exists and is finished."""
    try:
        job_id = str(json.loads(_sample_report_file().read_text(encoding="utf-8")).get("job_id") or "")
    except (OSError, ValueError, AttributeError):
        return None
    if not job_id or not get_fight(job_id) or completed_artifact_directory(job_id) is None:
        return None
    return job_id


def set_sample_report(job_id: str | None, account_id: int) -> None:
    path = _sample_report_file()
    if not job_id:
        path.unlink(missing_ok=True)
        return
    staged = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    staged.write_text(json.dumps({"job_id": job_id, "set_by": int(account_id),
                                  "set_at": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
    staged.replace(path)


@app.get("/sample-report", response_class=HTMLResponse, include_in_schema=False)
def sample_report_page(request: Request):
    """The sample the owner picked; with none picked, the homepage, as before.

    From 2026-11-02 to 2026-12-05 this address only led home (owner then: "no
    sample reports should exist" - the old sample was not a real fight). A
    temporary redirect now, not 301, so browsers do not remember it once a
    real fight is picked.
    """
    job_id = sample_report_job()
    if not job_id:
        return RedirectResponse("/", status_code=307)
    return _read_only_report(request, job_id, SAMPLE_REPORT_GONE, sample=True)


def _read_only_report(request: Request, job_id: str, gone: str, *, expires_at: str | None = None,
                      coach_view: dict | None = None, sample: bool = False):
    """A report as a coach reads it: a share link's page, or a linked coach's."""
    path = _require_completed_artifact(job_id, "report.json")
    if not path.exists():
        raise HTTPException(404, gone)
    report = json.loads(path.read_text(encoding="utf-8"))
    attach_plausibility(report, path.parent / "tracking.jsonl")
    _apply_report_annotations(report, [])
    refresh_identity_integrity(report)
    _withhold_score_while_counts_are_off(report)
    return templates.TemplateResponse(
        request=request, name="shared.html",
        context={"request": request, "report": report, "expires_at": expires_at,
                 "expires_label": _friendly_date(expires_at) if expires_at else None,
                 "coach_view": coach_view, "sample": sample,
                 # The same verdicts the athlete's page shows, so a coach sees
                 # no number the athlete was told not to trust.
                 "numbers": _numbers_state(report),
                 "identity_cause": identity_failure(report.get("tracking") or {})},
    )


@app.post("/shares/{job_id}/revoke", dependencies=[Depends(require_csrf)])
def revoke_shares(request: Request, job_id: str):
    profile_id = _profile_id(request)
    fight = get_fight(job_id)
    if profile_id is None or not fight or int(fight["profile_id"]) != profile_id:
        raise HTTPException(404)
    revoked = revoke_report_shares(job_id, profile_id)
    return RedirectResponse(f"/result/{job_id}?revoked={revoked}", status_code=303)


# ---- Fight links ------------------------------------------------------------
#
# A public page for one fight's stats-only card (warrioriq.eu/f/<token>), made
# by the fight's owner to post. Its link preview carries the card as a picture
# (core/share_image.py), so on WhatsApp, Facebook and Messenger the post is the
# stats with warrioriq.eu under them, and tapping it opens the page. Only what
# core.report.share_card allows is on it: no video, and no opponent's name.

STORY_NAME_CHARS = 40
STORY_GONE = "This fight link was turned off by the fighter who shared it."


def _with_share_poses(card: dict | None, tracking_path: Path) -> dict | None:
    """Each fighter's clearest tracked pose, as a bare skeleton for the card (core/share_pose.py)."""
    if card is None:
        return None
    card["poses"] = {side: best_pose(tracking_path, side) for side in card.get("fighters") or {}}
    return card


def _story_card(job_id: str) -> dict | None:
    """The fight's share card, built by the same steps as its result page."""
    try:
        report_path = _require_completed_artifact(job_id, "report.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (HTTPException, OSError, json.JSONDecodeError):
        return None
    attach_plausibility(report, report_path.parent / "tracking.jsonl")
    _score_and_identity_as_shown(report)
    _estimate_score_withheld_for_punches(report)
    # As the result page does: no score on a card while scoring is off.
    _withhold_score_while_counts_are_off(report)
    return share_card(report)


def _story_name(value: str) -> str | None:
    """The owner's name for the page: printable characters, one space apart, kept short."""
    cleaned = " ".join("".join(ch for ch in value if ch.isprintable()).split())
    return cleaned[:STORY_NAME_CHARS] or None


@app.post("/story/{job_id}", dependencies=[Depends(require_csrf)])
def create_story_link(request: Request, job_id: str, side: str = Form(...), name: str = Form("")):
    """Make (or reuse) the public link for one fight and one fighter."""
    _enforce_rate_limit(request, "story-link", 20, 3600)
    profile_id = _profile_id(request)
    fight = get_fight(job_id)
    if profile_id is None or not fight or int(fight["profile_id"]) != profile_id:
        raise HTTPException(404)
    if side not in {"A", "B"}:
        raise HTTPException(400, "Choose which fighter you were.")
    if _story_card(job_id) is None:
        raise HTTPException(409, "This fight has no stats that can be shared.")
    job = _authorized_job(request, job_id) or {}
    corner = str(job.get("fighter_a_corner") or "").lower()
    if corner in {"red", "blue"} and side == "B":
        corner = "blue" if corner == "red" else "red"
    token = story_share(job_id, profile_id, side, corner if corner in {"red", "blue"} else None,
                        _story_name(name))
    return {"url": f"{_public_base(request)}/f/{token}"}


@app.post("/story/{job_id}/profile", dependencies=[Depends(require_csrf)])
def post_story_to_profile(request: Request, job_id: str, side: str = Form(...), name: str = Form(""),
                          posted: str = Form("1"), next_path: str = Form("")):
    """Put this fight's stats-only link on the owner's athlete page, or take it off.

    The page shows the same card as the link itself, to whoever may see the
    profile (core/social.py): private profiles to approved followers only.
    """
    if not PUBLIC_PROFILES:
        raise HTTPException(404)
    _enforce_rate_limit(request, "story-link", 20, 3600)
    profile_id = _profile_id(request)
    fight = get_fight(job_id)
    if profile_id is None or not fight or int(fight["profile_id"]) != profile_id:
        raise HTTPException(404)
    if side not in {"A", "B"}:
        raise HTTPException(400, "Choose which fighter you were.")
    wanted = posted == "1"
    existing = next((link for link in list_story_shares(job_id, profile_id) if link["side"] == side), None)
    if wanted:
        if _story_card(job_id) is None:
            raise HTTPException(409, "This fight has no stats that can be shared.")
        job = _authorized_job(request, job_id) or {}
        corner = str(job.get("fighter_a_corner") or "").lower()
        if corner in {"red", "blue"} and side == "B":
            corner = "blue" if corner == "red" else "red"
        token = story_share(job_id, profile_id, side, corner if corner in {"red", "blue"} else None,
                            _story_name(name))
    else:
        token = existing["token"] if existing else None
    if token:
        set_story_on_profile(token, profile_id, wanted)
    handle = (get_profile(profile_id) or {}).get("handle")
    if next_path == "athlete" and handle:
        return RedirectResponse(f"/athlete/{quote(handle)}#posts", status_code=303)
    return {"url": f"{_public_base(request)}/f/{token}" if token else None, "posted": wanted and bool(token),
            "profile_url": f"/athlete/{quote(handle)}" if handle else None}


@app.post("/story/{job_id}/revoke", dependencies=[Depends(require_csrf)])
def revoke_story_links(request: Request, job_id: str):
    profile_id = _profile_id(request)
    fight = get_fight(job_id)
    if profile_id is None or not fight or int(fight["profile_id"]) != profile_id:
        raise HTTPException(404)
    return {"revoked": revoke_story_shares(job_id, profile_id)}


def _live_story(token: str) -> tuple[dict, dict]:
    share = get_story_share(token)
    card = _story_card(share["job_id"]) if share else None
    if not share or card is None:
        raise HTTPException(404, STORY_GONE)
    return share, card


@app.get("/f/{token}", response_class=HTMLResponse)
def story_page(request: Request, token: str):
    share, card = _live_story(token)
    side = share["side"]
    fight = get_fight(share["job_id"]) or {}
    base = _public_base(request)
    # Not cached (the middleware's no-store for /f/): turning a link off has to
    # take effect for the next person who opens it.
    return templates.TemplateResponse(request=request, name="story.html", context={
        "request": request, "card": card, "side": side, "other": "B" if side == "A" else "A",
        "corner": share.get("corner"), "name": share.get("name"),
        "fought_at": fight.get("created_at"),
        "page_url": f"{base}/f/{token}", "image_url": f"{base}/f/{token}/card.png",
    })


@app.get("/f/{token}/card.png")
def story_preview(token: str):
    share, card = _live_story(token)
    return Response(story_preview_png(card, share["side"], share.get("corner")), media_type="image/png",
                    headers={"Cache-Control": "public, max-age=600"})


@app.post("/account/export", dependencies=[Depends(require_csrf)])
def export_account_data(request: Request, export_password: str = Form(""), password: str = Form(""),
                        next_path: str = Form("/settings/privacy")):
    # export_password since 2026-11-16 (a name Chrome does not take for the
    # sign-in form and autofill); password is the earlier name.
    _enforce_rate_limit(request, "account-export", 5, 3600)
    account = _account(request)
    if not account:
        raise HTTPException(403)
    if not authenticate(account["email"], export_password or password):
        # The password is not carried back, for the obvious reason.
        record_security_event("account_export_refused", account_id=int(account["id"]))
        return _settings_response(request, account, "privacy", area="export", status_code=403,
                                  error="That password is not right. Nothing was downloaded.")
    profile_id = int(account["profile_id"])
    profile = dict(get_profile(profile_id) or {})
    profile["has_photo"] = bool(profile.pop("photo_path", None))
    profile["has_profile_video"] = bool(profile.pop("video_path", None))
    fights = []
    annotations = {}
    for saved_fight in list_fights(profile_id):
        fight = dict(saved_fight)
        fight.pop("video_path", None)
        fight.pop("report_path", None)
        fights.append(fight)
        safe_annotations = []
        for saved_annotation in get_annotations(fight["job_id"]):
            annotation = dict(saved_annotation)
            annotation["training_sequence_exported"] = bool(annotation.pop("sequence_path", None))
            safe_annotations.append(annotation)
        annotations[fight["job_id"]] = safe_annotations
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "policy_version": SETTINGS.policy_version,
        "account": {
            "email": account["email"], "plan": account.get("plan"),
            "plan_override": account.get("plan_override"), "created_at": account.get("created_at"),
            "account_status": account.get("account_status"),
            "terms_version": account.get("terms_version"),
            "privacy_version": account.get("privacy_version"),
            "policies_accepted_at": account.get("policies_accepted_at"),
            "marketing_consent": bool(account.get("marketing_consent")),
            "marketing_consent_at": account.get("marketing_consent_at"),
            "cookie_preferences": {
                "analytics": bool(account.get("cookie_analytics")),
                "marketing": bool(account.get("cookie_marketing")),
            },
            "subscription_status": account.get("subscription_status"),
            "subscription_period_end": account.get("subscription_period_end"),
        },
        "profile": profile,
        "fights": fights,
        "annotations": annotations,
        "follows": {
            "followers": list_follows(profile_id, direction="followers"),
            "following": list_follows(profile_id, direction="following"),
            "pending_requests": list_follows(profile_id, direction="followers", status="pending"),
        },
        "coach_assignments": list_assignments(profile_id),
        # Coaches who can see this account's fights, athletes who let this
        # account see theirs, and coaches' notes on this athlete.
        "gyms": {
            "member_of": memberships_of(profile_id),
            "owned": organisation_owned_by(profile_id),
        },
        "coaching": {
            "my_coaches": [{k: v for k, v in link.items() if k != "token_hash"}
                           for link in coach_links_for_athlete(profile_id)],
            "my_athletes": [{k: v for k, v in link.items() if k != "token_hash"}
                            for link in coach_links_for_coach(profile_id)],
            "notes_about_me": list_coach_notes(profile_id),
        },
        # Fight Camp: missions taken, training sessions (the check's findings
        # and a fingerprint - the clips themselves are never kept) and points.
        "fight_camp": {
            "missions": list_camp_missions(profile_id),
            "training_sessions": list_training_sessions(profile_id),
            "points": list_points(profile_id),
        },
        "fight_links": list_profile_story_shares(profile_id),
        "connected_sign_in_identities": list_oauth_identities(int(account["id"])),
        "legal_acceptances": list_legal_acceptances(profile_id=profile_id),
    }
    return JSONResponse(
        payload,
        headers={"Content-Disposition": 'attachment; filename="warrioriq-account-data.json"', "Cache-Control": "no-store"},
    )


ACCOUNT_DELETE_PHRASE = "DELETE"
ACCOUNT_DELETE_LINK_MINUTES = 30


def _account_delete_signer():
    from itsdangerous import URLSafeTimedSerializer

    return URLSafeTimedSerializer(_session_secret(), salt="warrioriq-account-delete")


def _account_delete_fingerprint(account: dict) -> str:
    """Ties an emailed deletion link to this account as it is now.

    A link for an account that was since deleted and recreated with the same
    address, or whose email changed, stops working. The link is spent by being
    used: the account it names no longer exists afterwards.
    """
    return token_digest(f"{account.get('id')}|{account.get('email')}|{account.get('created_at')}")[:32]


def _delete_refusal(request: Request, account: dict, message: str, status_code: int):
    """The Settings page again, the reason under the deletion fields, nothing deleted."""
    return _settings_response(request, account, "privacy", error=message, area="delete", status_code=status_code)


@app.post("/account/delete", dependencies=[Depends(require_csrf)])
def delete_account_route(request: Request, confirm_phrase: str = Form(""), delete_password: str = Form(""),
                         next_path: str = Form("/settings/privacy"),
                         # The field names before 2026-11-16, still accepted
                         # so a page open across the deploy keeps working.
                         confirmation: str = Form(""), password: str = Form("")):
    """Permanently delete the signed-in account.

    Every check is here, on the server, before any deletion work starts: the
    phrase DELETE exactly (capitals, surrounding spaces ignored) and the current
    password. An account with no password (signed up with Google) gets an emailed
    confirmation link instead; it is never deleted without one of the two.
    """
    # Takes a password, so it is a place to guess one. Nobody deletes their
    # account five times an hour - per address, and per account.
    _enforce_rate_limit(request, "account-delete", 5, 3600)
    account = _account(request)
    if not account:
        raise HTTPException(403)
    account = get_account(int(account["id"])) or account
    account_id = int(account["id"])
    wait = _take_rate_slot("account-delete-account", str(account_id), 5, 3600)
    if wait is not None:
        raise HTTPException(429, _rate_limit_detail(wait), headers={"Retry-After": str(max(1, wait))})
    phrase = (confirm_phrase or confirmation).strip()
    if phrase != ACCOUNT_DELETE_PHRASE:
        return _delete_refusal(request, account, "Type DELETE in capital letters to confirm. Nothing was deleted.", 400)
    if not bool(account.get("password_login_enabled", 1)):
        return _send_account_delete_link(request, account)
    secret = delete_password or password
    if not secret:
        return _delete_refusal(request, account, "Enter your current password. Nothing was deleted.", 400)
    if not _current_password_ok(account_id, secret):
        record_security_event("account_deletion_refused", account_id=account_id, severity="warning",
                              metadata={"reason": "password"})
        return _delete_refusal(request, account, "That password is not right. Nothing was deleted.", 403)
    return _delete_account_now(request, account)


def _send_account_delete_link(request: Request, account: dict):
    """No password to check: confirm by a one-time link sent to the account's own email."""
    token = _account_delete_signer().dumps({"a": int(account["id"]), "f": _account_delete_fingerprint(account)})
    url = f"{_public_base(request)}/account/delete/confirm/{token}"
    delivered = False
    try:
        delivered = send_transactional_email(
            account["email"], "Confirm deleting your WarriorIQ account",
            f"Someone signed in to your WarriorIQ account asked to delete it. To delete the account and every "
            f"saved fight for good, open this link within {ACCOUNT_DELETE_LINK_MINUTES} minutes, in the browser "
            f"you are signed in with:\n\n{url}\n\nIf this was not you, ignore this message: nothing is deleted.")
    except Exception:                                                    # noqa: BLE001
        LOGGER.warning("account_delete_link_not_sent account=%s", account["id"])
    record_security_event("account_deletion_link_requested", account_id=int(account["id"]),
                          metadata={"email_delivery": "sent" if delivered else "unavailable"})
    if not delivered:
        return _delete_refusal(request, account,
                               "The confirmation email could not be sent right now. Nothing was deleted.", 503)
    return _settings_response(
        request, account, "privacy", area="delete",
        notice=f"Check {account['email']}: open the link in it within {ACCOUNT_DELETE_LINK_MINUTES} minutes "
               "to finish deleting the account. Nothing is deleted until you do.")


def _account_from_delete_link(request: Request, token: str) -> dict | None:
    from itsdangerous import BadSignature

    account = _account(request)
    if not account:
        return None
    try:
        payload = _account_delete_signer().loads(token, max_age=ACCOUNT_DELETE_LINK_MINUTES * 60)
    except (BadSignature, TypeError, ValueError):
        return None
    account = get_account(int(account["id"])) or account
    # The link only works signed in as the account it was sent to.
    if not isinstance(payload, dict) or payload.get("a") != int(account["id"]) \
            or payload.get("f") != _account_delete_fingerprint(account):
        return None
    return account


@app.get("/account/delete/confirm/{token}", response_class=HTMLResponse)
def account_delete_link_page(request: Request, token: str):
    """Opening the link shows a button; it never deletes by itself (mail scanners open links)."""
    if not _account(request):
        return RedirectResponse(f"/login?next={quote('/account/delete/confirm/' + token, safe='')}", status_code=303)
    account = _account_from_delete_link(request, token)
    if account is None:
        raise HTTPException(410, "This deletion link has expired, was already used, or belongs to another "
                                 "account. Nothing was deleted. Ask for a new one in Settings.")
    response = templates.TemplateResponse(request=request, name="account_delete_confirm.html", context={
        "request": request, "token": token, "email": account["email"]})
    # no-store comes from the middleware's /account/ prefix.
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.post("/account/delete/confirm/{token}", dependencies=[Depends(require_csrf)])
def account_delete_link_confirm(request: Request, token: str):
    _enforce_rate_limit(request, "account-delete", 5, 3600)
    account = _account_from_delete_link(request, token)
    if account is None:
        raise HTTPException(410, "This deletion link has expired, was already used, or belongs to another "
                                 "account. Nothing was deleted.")
    return _delete_account_now(request, account)


def _delete_account_now(request: Request, account: dict):
    """Deletion itself, only ever reached after the checks above."""
    if any(
        job.get("owner_key") == f"account:{account['id']}" and job.get("status") in {"queued", "running"}
        for _, job in list_jobs()
    ):
        return _delete_refusal(request, account,
                               "Wait for the running analysis to finish before deleting the account.", 409)
    if account.get("stripe_subscription_id"):
        try:
            cancellation = cancel_subscription_at_period_end(str(account["stripe_subscription_id"]))
        except Exception as exc:
            raise HTTPException(
                503,
                f"Account deletion is paused because subscription cancellation was not confirmed: {exc}",
            )
        if not cancellation.get("cancel_at_period_end"):
            raise HTTPException(503, "Account deletion is paused because subscription cancellation was not confirmed.")
    record_security_event("account_deletion_requested", account_id=int(account["id"]), severity="warning")
    removed = delete_account(int(account["id"]))
    if removed:
        for fight in removed["fights"]:
            _remove_fight_files(fight)
        profile = removed.get("profile") or {}
        for field in ("photo_path", "video_path"):
            _remove_profile_file(profile.get(field))
    response = RedirectResponse("/?deleted=1", status_code=303)
    response.delete_cookie(SESSION_COOKIE)
    return response


@app.post("/checkout/{plan_key}", dependencies=[Depends(require_csrf)])
def checkout(request: Request, plan_key: str, billing_acceptance: bool = Form(False)):
    account = _account(request)
    if not account:
        return RedirectResponse("/login?next=/pricing", status_code=303)
    if not billing_acceptance:
        raise HTTPException(400, "Confirm the recurring price, renewal and cancellation terms before checkout.")
    from core.readiness import release_readiness

    readiness = release_readiness(worker_status())
    if not readiness["release_ready"]:
        raise HTTPException(503, "Paid checkout is blocked until WarriorIQ's real operator identity, email verification, storage, and analysis worker are ready.")
    if plan_key not in PLANS or plan_key == "free":
        raise HTTPException(400, "Choose a valid paid plan.")
    # A plan with fewer seats than the roster already holds is refused here
    # rather than sold and reconciled afterwards. The alternative is archiving
    # fighters on somebody's behalf to make the numbers fit, and quietly
    # removing people from a coach's squad because of a billing change is not
    # something this should ever do.
    target_seats = PLANS[plan_key].get("roster_limit")
    if target_seats is not None:
        held = len(list_fighters(int(account["profile_id"])))
        if held > int(target_seats):
            raise HTTPException(
                409,
                f"{PLANS[plan_key]['label']} holds {target_seats} "
                f"fighter{'s' if int(target_seats) != 1 else ''}, and this workspace has {held}. "
                f"Archive {held - int(target_seats)} you no longer coach first - "
                "WarriorIQ will not remove anyone for you.",
            )
    record_legal_acceptance(
        "recurring_billing_terms", SETTINGS.policy_version,
        profile_id=int(account["profile_id"]), resource_id=plan_key,
        metadata={"price": PLANS[plan_key]["price"], "period": PLANS[plan_key]["period"]},
    )
    base = _public_base(request)
    try:
        url = create_checkout(
            plan_key, f"{base}/purchase/confirmation?session_id={{CHECKOUT_SESSION_ID}}", f"{base}/pricing?cancelled=1",
            int(account["id"]), account["email"],
        )
    except Exception as exc:
        raise HTTPException(400, str(exc))
    return RedirectResponse(url, status_code=303)


@app.get("/purchase/confirmation", response_class=HTMLResponse)
def purchase_confirmation(request: Request):
    account = _account(request)
    if not account:
        return RedirectResponse("/login?next=/purchase/confirmation", status_code=303)
    receipt = next(
        (message for message in list_outbound_messages(int(account["id"])) if message["message_type"] == "purchase_confirmation"),
        None,
    )
    return templates.TemplateResponse(
        request=request, name="purchase_confirmation.html",
        context={"request": request, "account": account, "receipt": receipt},
    )


@app.post("/stripe/webhook")
async def stripe_webhook(request: Request):
    payload = await request.body()
    try:
        event = verify_webhook(payload, request.headers.get("stripe-signature", ""))
    except Exception as exc:
        raise HTTPException(400, str(exc))
    if event.get("type") == "checkout.session.completed":
        session = event["data"]["object"]
        metadata = session.get("metadata") or {}
        account_id = metadata.get("warrioriq_account_id")
        plan_key = metadata.get("warrioriq_plan")
        plan = PLANS.get(plan_key)
        if account_id and plan and session.get("payment_status") in {"paid", "no_payment_required"}:
            recorded = apply_checkout_event(
                str(event.get("id", "")), str(event.get("type", "")), int(account_id),
                plan_key, int(plan.get("credits", 0)),
                customer_id=str(session.get("customer") or "") or None,
                subscription_id=str(session.get("subscription") or "") or None,
                subscription_status="active",
            )
            if recorded:
                account = get_account(int(account_id)) or {}
                currency = str(session.get("currency") or "eur").upper()
                amount = int(session.get("amount_total") or 0) / 100
                tax = int((session.get("total_details") or {}).get("amount_tax") or 0) / 100
                payment_date = datetime.fromtimestamp(int(session.get("created") or time.time()), tz=timezone.utc).isoformat()
                receipt_payload = {
                        "plan": plan["label"], "amount": f"{amount:.2f} {currency}",
                        "tax": f"{tax:.2f} {currency}", "payment_date": payment_date,
                        "renewal": f"Automatically renews {plan['period']} until cancelled",
                        "cancellation_path": "/settings/billing", "terms_path": "/terms",
                        "refunds_path": "/refunds",
                    }
                _queue_transactional_notice(
                    int(account_id), "purchase_confirmation", account.get("email", ""),
                    f"WarriorIQ {plan['label']} purchase confirmation",
                    f"Plan: {plan['label']}\nAmount: {amount:.2f} {currency}\nTax: {tax:.2f} {currency}\nPayment date: {payment_date}\nRenewal: automatically renews {plan['period']} until cancelled.\nCancel: /settings/billing\nRefunds and withdrawal: /refunds\nTerms: /terms",
                    receipt_payload,
                )
                record_security_event("purchase_confirmed", account_id=int(account_id), resource_type="plan", resource_id=plan_key)
        return {"received": True}
    # Everything after checkout: renewals, failed cards, cancellations taking
    # effect, plan changes, full refunds and chargebacks. See
    # core.payments.subscription_change for what each one does.
    change = subscription_change(event)
    if change is not None:
        changed = apply_subscription_change(str(event.get("id", "")), str(event.get("type", "")), change)
        if changed is not None and change.get("plan") == "free":
            record_security_event(f"plan_ended_{change['status']}", account_id=changed,
                                  severity="warning" if change["status"] == "disputed" else "info",
                                  resource_type="plan", resource_id="free")
    return {"received": True}
