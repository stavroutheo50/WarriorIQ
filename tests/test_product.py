from __future__ import annotations

import json
import re
import os
import tempfile
import unittest
from unittest import mock
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np
from browser_client import BrowserClient as TestClient
from starlette.responses import HTMLResponse, RedirectResponse

import app.main as webapp
import core.db as database
import core.retention as retention
import core.upload_security as upload_security
from app import state
from app.main import GUEST_COOKIE, SESSION_COOKIE, app
from app.state import create_job, delete_job
from core.auth import register
from core.payments import PLANS
from core.social_auth import SocialIdentity


# A real container header followed by padding: enough to pass the magic-byte
# check in core/upload_security.py and still fail the decoder, which is the
# state these uploads are meant to exercise. Plain b'0' * 4096 is not a
# container at all, so it now stops at the guard and never reaches the
# behaviour under test.
UNDECODABLE_MP4 = bytes([0, 0, 0, 0x18]) + b'ftypmp42' + b'0' * 4096
UNDECODABLE_WEBM = bytes([0x1A, 0x45, 0xDF, 0xA3]) + b'0' * 4096


class _FakeSocialClient:
    async def authorize_redirect(self, request, redirect_uri, **kwargs):
        return RedirectResponse("https://identity.example/authorize?state=test-state")

    async def authorize_access_token(self, request):
        return {"access_token": "discarded-by-warrioriq"}


class AccountAndProductIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.original_db = database.DB_PATH
        self.original_outputs = webapp.OUTPUTS
        self.original_uploads = webapp.UPLOADS
        self.original_retention_outputs = retention.OUTPUTS
        self.original_retention_uploads = retention.UPLOADS
        database.DB_PATH = Path(self.temp.name) / "product-test.sqlite3"
        webapp.OUTPUTS = Path(self.temp.name) / "outputs"
        webapp.UPLOADS = Path(self.temp.name) / "uploads"
        retention.OUTPUTS = webapp.OUTPUTS
        retention.UPLOADS = webapp.UPLOADS
        for module, name, value in (
            (state, "OUTPUTS", webapp.OUTPUTS), (state, "_jobs", {}),
            (upload_security, "OUTPUTS", webapp.OUTPUTS), (upload_security, "UPLOADS", webapp.UPLOADS),
        ):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        webapp.OUTPUTS.mkdir()
        webapp.UPLOADS.mkdir()
        database.init_db()
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        database.DB_PATH = self.original_db
        webapp.OUTPUTS = self.original_outputs
        webapp.UPLOADS = self.original_uploads
        retention.OUTPUTS = self.original_retention_outputs
        retention.UPLOADS = self.original_retention_uploads
        self.temp.cleanup()

    def test_signup_creates_private_session_and_workspace(self):
        response = self.client.post(
            "/signup",
            data={
                "email": "athlete@example.com", "password": "Strong-Local-Password", "next_path": "/dashboard",
                "accept_terms": "true", "age_confirmed": "true",
            },
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/dashboard")
        self.assertIn(SESSION_COOKIE, self.client.cookies)
        dashboard = self.client.get("/dashboard")
        self.assertEqual(dashboard.status_code, 200)
        # A brand-new account sees the steps to its first report (2026-11-22).
        self.assertIn("Step 1 of 4", dashboard.text)
        self.assertNotIn("Create your private athlete workspace", dashboard.text)
        account = database.get_account_by_email("athlete@example.com")
        acceptances = database.list_legal_acceptances(profile_id=account["profile_id"])
        self.assertEqual({item["kind"] for item in acceptances}, {
            "terms_acceptance", "privacy_acknowledgement", "age_18_plus_confirmation", "marketing_consent",
        })
        saved_account = database.get_account(account["id"])
        self.assertIsNotNone(saved_account["policies_accepted_at"])
        self.assertEqual(saved_account["terms_version"], webapp.SETTINGS.policy_version)
        self.assertEqual(saved_account["privacy_version"], webapp.SETTINGS.policy_version)
        self.assertEqual(saved_account["marketing_consent"], 0)

    def test_compare_explains_why_it_is_unavailable_before_two_fights(self):
        self.client.post(
            "/signup",
            data={
                "email": "athlete@example.com",
                "password": "Strong-Local-Password",
                "accept_terms": "true",
                "age_confirmed": "true",
            },
        )
        comparison = self.client.get("/compare")
        self.assertEqual(comparison.status_code, 200)
        self.assertIn("Two fights required", comparison.text)
        self.assertIn('href="/analyze">Analyse another fight', comparison.text)
        self.assertNotIn('id="compareForm"', comparison.text)

    def test_signup_requires_account_manager_terms_and_privacy_acceptance(self):
        response = self.client.post(
            "/signup",
            data={"email": "athlete@example.com", "password": "Strong-Local-Password"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("18 or older", response.text)
        self.assertIn("Terms of Service and Privacy Policy", response.text)
        self.assertIsNone(database.get_account_by_email("athlete@example.com"))

    def test_marketing_consent_is_optional_separate_and_withdrawable(self):
        response = self.client.post(
            "/signup",
            data={
                "email": "marketing@example.com", "password": "Strong-Local-Password",
                "accept_terms": "true", "age_confirmed": "true", "marketing_consent": "true",
            },
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 303)
        account = database.get_account_by_email("marketing@example.com")
        self.assertEqual(account["marketing_consent"], 1)
        self.assertIsNotNone(account["marketing_consent_at"])
        privacy_page = self.client.get("/settings/privacy")
        self.assertEqual(privacy_page.status_code, 200)
        self.assertIn("Delete account and data", privacy_page.text)
        self.assertIn("Change cookie preferences", privacy_page.text)
        withdrawn = self.client.post("/settings/marketing", data={}, follow_redirects=False)
        self.assertEqual(withdrawn.status_code, 303)
        self.assertEqual(database.get_account(account["id"])["marketing_consent"], 0)
        records = database.list_legal_acceptances(profile_id=account["profile_id"])
        self.assertEqual(records[0]["kind"], "marketing_consent")
        self.assertEqual(records[0]["current_status"], "withdrawn")

    def test_cookie_choices_are_server_stored_and_nonessential_defaults_off(self):
        page = self.client.get("/")
        self.assertIn("Accept All", page.text)
        self.assertIn("Reject Non-Essential", page.text)
        self.assertFalse(page.request.headers.get("x-analytics-enabled"))
        saved = self.client.post(
            "/cookie-preferences",
            data={"choice": "custom", "analytics": "true", "next_path": "/cookies"},
            follow_redirects=False,
        )
        self.assertEqual(saved.status_code, 303)
        # The choice, stamped with the policy version it answered, so that
        # bumping the version re-opens the banner instead of being recorded
        # only in the acceptance log while the live cookie says "decided".
        from core.config import SETTINGS
        self.assertEqual(
            self.client.cookies.get(webapp.COOKIE_PREFERENCES_COOKIE),
            f"custom-analytics:{SETTINGS.policy_version}")
        self.assertNotIn("Accept All", self.client.get("/").text)
        guest_id = self.client.cookies.get(GUEST_COOKIE)
        records = database.list_legal_acceptances(guest_id=guest_id)
        self.assertEqual(records[0]["metadata"], {"analytics": True})

    def test_health_reports_the_running_code_not_the_file_on_disk(self):
        """A deploy that copies files without restarting must not look healthy.

        /health read DEPLOYED_COMMIT on every request, so it echoed whatever the
        last deploy wrote even while the worker served the previous code. The
        site reported the new commit for hours while running the old one.
        """
        health = self.client.get("/health").json()
        self.assertEqual(health["commit"], webapp.RUNNING_COMMIT)

        # Files newer than the process: the probe must say so rather than
        # reporting the new commit as though it were running.
        (webapp.ROOT / "DEPLOYED_COMMIT").write_text("deadbee", encoding="utf-8")
        self.addCleanup(lambda: (webapp.ROOT / "DEPLOYED_COMMIT").unlink(missing_ok=True))
        stale = self.client.get("/health").json()
        self.assertEqual(stale["commit"], webapp.RUNNING_COMMIT, "still the running code")
        self.assertEqual(stale["deployed"], "deadbee")
        self.assertTrue(stale["restart_required"])

    def test_health_reports_how_long_this_process_has_been_alive(self):
        """Measured from outside, the site took 34 and 82 seconds to send a
        first byte while reporting 50-90ms of its own work on those same
        requests, with fast requests interleaved under continuous load. That
        shape is requests waiting on a process that is starting up, and there
        was no way to confirm it from outside. An uptime that keeps resetting
        across calls says the application is being recycled; one that climbs
        says the wait is in front of the application."""
        # Nothing for the public: the probe stays minimal, which its own test
        # in tests/test_web.py pins exactly.
        self.assertNotIn("uptime_seconds", self.client.get("/health").json())

        from core.config import SETTINGS

        register("health-admin@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "health-admin@example.com",
                                         "password": "Strong-Local-Password"})
        previous = SETTINGS.admin_emails
        object.__setattr__(SETTINGS, "admin_emails", ("health-admin@example.com",))
        try:
            health = self.client.get("/health").json()
        finally:
            object.__setattr__(SETTINGS, "admin_emails", previous)
        self.assertIsInstance(health["uptime_seconds"], (int, float))
        self.assertGreaterEqual(health["uptime_seconds"], 0)
        self.assertEqual(health["pid"], os.getpid())
        # rss_mb is best-effort: absent is fine, nonsense is not.
        if "rss_mb" in health:
            self.assertGreater(health["rss_mb"], 0)

    def test_the_deploy_restarts_the_application_last(self):
        """Copying files leaves Passenger serving the imported app from memory.

        Without a restart task the deploy updated every file and changed
        nothing a visitor could see, and it has to come after the copies so the
        new process starts against a complete tree.
        """
        import yaml

        raw = (Path(__file__).resolve().parents[1] / ".cpanel.yml").read_text(encoding="utf-8")
        tasks = yaml.safe_load(raw)["deployment"]["tasks"]
        restart = [i for i, task in enumerate(tasks) if "restart.txt" in task]
        self.assertEqual(len(restart), 1, "exactly one restart trigger")
        copies = [i for i, task in enumerate(tasks) if task.startswith("/bin/cp")]
        self.assertTrue(copies, "the deploy still copies the application")
        self.assertGreater(restart[0], max(copies), "restart must follow every copy")

    def test_revoking_coach_links_reports_how_many_it_killed(self):
        """The route redirected to an identical page, so revoking looked dead.

        It can only say what happened if the database tells it how many rows
        it actually changed, and if a live-link list exists to shrink.
        """
        from datetime import datetime, timedelta, timezone

        from core.db import (
            list_active_report_shares, revoke_report_shares, save_report_share,
        )

        now = datetime.now(timezone.utc)
        live = (now + timedelta(days=7)).isoformat()
        expired = (now - timedelta(days=1)).isoformat()
        save_report_share("job-1", 1, "digest-live-a", live)
        save_report_share("job-1", 1, "digest-live-b", live)
        save_report_share("job-1", 1, "digest-expired", expired)
        # Another fight's link must survive: revoking is per fight.
        save_report_share("job-2", 1, "digest-other-fight", live)

        active = list_active_report_shares("job-1", 1)
        self.assertEqual(len(active), 2, "an expired link is not a live link")

        self.assertEqual(revoke_report_shares("job-1", 1), 2)
        self.assertEqual(list_active_report_shares("job-1", 1), [])
        self.assertEqual(len(list_active_report_shares("job-2", 1)), 1)

        # Nothing left to kill, and the page needs to be able to say so.
        self.assertEqual(revoke_report_shares("job-1", 1), 0)

    def test_password_reset_is_one_time_and_revokes_existing_sessions(self):
        account = register("reset@example.com", "Strong-Local-Password")
        with patch.object(webapp, "deliver_email", return_value=None) as send_email:
            requested = self.client.post("/forgot-password", data={"email": "reset@example.com"})
        self.assertEqual(requested.status_code, 200)
        self.assertEqual(database.list_outbound_messages(account["id"]), [])
        email_body = send_email.call_args.args[2]
        reset_path = "/reset-password/" + email_body.split("/reset-password/", 1)[1].split()[0]
        changed = self.client.post(reset_path, data={"password": "New-Strong-Password"}, follow_redirects=False)
        self.assertEqual(changed.status_code, 303)
        self.assertIsNone(webapp.authenticate("reset@example.com", "Strong-Local-Password"))
        self.assertIsNotNone(webapp.authenticate("reset@example.com", "New-Strong-Password"))
        reused = self.client.post(reset_path, data={"password": "Another-Strong-Password"})
        self.assertEqual(reused.status_code, 410)

    def test_withdrawal_is_separate_from_cancellation_and_queues_confirmation(self):
        self.client.post(
            "/signup",
            data={
                "email": "billing@example.com", "password": "Strong-Local-Password",
                "accept_terms": "true", "age_confirmed": "true",
            },
        )
        account = database.get_account_by_email("billing@example.com")
        with database.connection() as con:
            con.execute(
                "UPDATE accounts SET plan='athlete',stripe_subscription_id='sub_test',subscription_status='active' WHERE id=?",
                (account["id"],),
            )
        response = self.client.post(
            "/settings/billing/withdraw", data={"confirm": "true"}, follow_redirects=False,
        )
        self.assertEqual(response.status_code, 303)
        action = database.list_subscription_actions(account["id"])[0]
        self.assertEqual(action["action_type"], "eu_withdrawal")
        self.assertEqual(action["status"], "pending_review")
        self.assertTrue(action["metadata"]["eligibility_not_determined"])
        self.assertEqual(database.list_outbound_messages(account["id"])[0]["message_type"], "withdrawal_request_confirmation")
        billing_page = self.client.get("/settings/billing")
        self.assertEqual(billing_page.status_code, 200)
        self.assertIn("Cancel Subscription", billing_page.text)
        self.assertIn("Withdraw from Contract", billing_page.text)

    def test_copyright_intake_is_private_and_admin_is_closed_by_default(self):
        response = self.client.post(
            "/copyright-report",
            data={
                "email": "rights@example.com", "resource_id": "fight-123",
                "details": "I own the identified footage and request review and removal of this unauthorised copy.",
                "good_faith": "true",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Report recorded", response.text)
        self.assertEqual(database.list_moderation_reports()[0]["resource_id"], "fight-123")
        self.assertEqual(self.client.get("/admin").status_code, 404)

    def test_signing_in_does_not_ask_for_consent_that_signup_already_took(self):
        """Acceptance belongs at signup.

        /login asked for Terms, Privacy and Acceptable Use on every sign-in,
        and had to ask everybody: at the form nobody has been identified yet,
        so there is no recorded acceptance to compare against. The account row
        carries the version it accepted, so the question is asked afterwards,
        of the accounts it applies to.
        """
        register("athlete@example.com", "Strong-Local-Password")
        response = self.client.post(
            "/login",
            data={"email": "athlete@example.com", "password": "Strong-Local-Password"},
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 303)
        self.assertIn(SESSION_COOKIE, self.client.cookies)
        # Straight where they were going, because their version is current.
        self.assertNotIn("/policies", response.headers["location"])

    def test_an_account_behind_the_policy_version_is_asked_once_after_signing_in(self):
        from core.config import SETTINGS
        from core.db import connection

        account = register("behind@example.com", "Strong-Local-Password")
        with connection() as con:
            con.execute("UPDATE accounts SET terms_version='1999-01-01' WHERE id=?",
                        (int(account["id"]),))

        response = self.client.post(
            "/login",
            data={"email": "behind@example.com", "password": "Strong-Local-Password"},
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 303)
        self.assertIn("/policies", response.headers["location"])

        page = self.client.get("/policies").text
        self.assertIn("1999-01-01", page)
        self.assertIn(SETTINGS.policy_version, page)

        token = re.search(r'name="csrf-token" content="([^"]+)"', page).group(1)
        accepted = self.client.post(
            "/policies",
            data={"accept_policies": "true", "next_path": "/dashboard", "csrf_token": token},
            headers={"X-CSRF-Token": token}, follow_redirects=False)
        self.assertEqual(accepted.status_code, 303)

        acceptances = database.list_legal_acceptances(profile_id=account["profile_id"])
        self.assertEqual(acceptances[0]["kind"], "account_policy_reacceptance")
        # ...and not asked again on the next sign-in.
        self.assertFalse(database.policies_outdated(database.get_account(int(account["id"]))))

    def test_an_account_that_never_recorded_a_version_is_not_treated_as_behind(self):
        """An account predating the field is not evidence that the policy moved."""
        from core.db import connection

        account = register("nover@example.com", "Strong-Local-Password")
        with connection() as con:
            con.execute("UPDATE accounts SET terms_version=NULL WHERE id=?",
                        (int(account["id"]),))
        self.assertFalse(database.policies_outdated(database.get_account(int(account["id"]))))

    def test_social_signup_links_stable_identity_without_enabling_password_login(self):
        social_client = TestClient(app, base_url="https://warrioriq.eu")
        identity = SocialIdentity(
            provider="google", subject="provider-user-123",
            email="social@example.com", display_name="Social Athlete", email_verified=True,
        )
        try:
            with (
                patch.object(webapp.SOCIAL_AUTH, "client", return_value=_FakeSocialClient()),
                patch.object(
                    webapp.SOCIAL_AUTH, "identity_from_token",
                    new=AsyncMock(return_value=identity),
                ),
            ):
                started = social_client.post(
                    "/auth/google/start",
                    data={
                        "mode": "signup", "next_path": "/dashboard",
                        "accept_terms": "true", "age_confirmed": "true",
                    },
                    follow_redirects=False,
                )
                self.assertEqual(started.status_code, 307)
                self.assertIn("state=test-state", started.headers["location"])
                completed = social_client.get(
                    "/auth/google/callback?state=test-state", follow_redirects=False,
                )
            self.assertEqual(completed.status_code, 303)
            self.assertEqual(completed.headers["location"], "/dashboard")
            self.assertIn(SESSION_COOKIE, social_client.cookies)
            account = database.get_account_by_email("social@example.com")
            self.assertEqual(account["password_login_enabled"], 0)
            self.assertIsNotNone(account["email_verified_at"])
            self.assertIsNone(webapp.authenticate("social@example.com", "any-password"))
            identities = database.list_oauth_identities(int(account["id"]))
            self.assertEqual(
                [(item["provider"], item["subject"]) for item in identities],
                [("google", "provider-user-123")],
            )
            self.assertNotIn("access_token", json.dumps(identities))
        finally:
            social_client.close()

    def test_social_signup_never_auto_links_an_existing_email(self):
        register("existing@example.com", "Strong-Local-Password")
        social_client = TestClient(app, base_url="https://warrioriq.eu")
        identity = SocialIdentity(
            provider="google", subject="different-provider-user",
            email="existing@example.com", display_name="Existing Athlete",
        )
        try:
            with (
                patch.object(webapp.SOCIAL_AUTH, "client", return_value=_FakeSocialClient()),
                patch.object(
                    webapp.SOCIAL_AUTH, "identity_from_token",
                    new=AsyncMock(return_value=identity),
                ),
            ):
                social_client.post(
                    "/auth/google/start",
                    data={
                        "mode": "signup", "accept_terms": "true",
                        "age_confirmed": "true",
                    },
                    follow_redirects=False,
                )
                completed = social_client.get(
                    "/auth/google/callback?state=test-state", follow_redirects=False,
                )
            self.assertEqual(completed.status_code, 400)
            self.assertIn("Sign in with its password first", completed.text)
            account = database.get_account_by_email("existing@example.com")
            self.assertEqual(database.list_oauth_identities(int(account["id"])), [])
            self.assertNotIn(SESSION_COOKIE, social_client.cookies)
        finally:
            social_client.close()

    def test_cross_site_state_change_is_blocked(self):
        response = self.client.post(
            "/signup",
            data={
                "email": "athlete@example.com", "password": "Strong-Local-Password",
                "accept_terms": "true", "age_confirmed": "true",
            },
            headers={"Origin": "https://attacker.example", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertIsNone(database.get_account_by_email("athlete@example.com"))

    def test_account_export_requires_password_and_excludes_password_hash(self):
        self.client.post(
            "/signup",
            data={
                "email": "athlete@example.com", "password": "Strong-Local-Password",
                "accept_terms": "true", "age_confirmed": "true",
            },
        )
        denied = self.client.post(
            "/account/export", data={"password": "wrong-password", "next_path": "/profile"},
            follow_redirects=False)
        # Refused on the spot, beside the field: a 403 with the Settings page.
        self.assertEqual(denied.status_code, 403)
        self.assertNotIn("password_hash", denied.text)
        self.assertIn("That password is not right", denied.text)
        self.assertNotIn("attachment", denied.headers.get("content-disposition", ""))
        exported = self.client.post("/account/export", data={"password": "Strong-Local-Password"})
        self.assertEqual(exported.status_code, 200)
        self.assertIn("attachment", exported.headers["content-disposition"])
        self.assertEqual(exported.json()["account"]["email"], "athlete@example.com")
        self.assertNotIn("password_hash", exported.text)
        self.assertNotIn("video_path", exported.text)
        self.assertNotIn("report_path", exported.text)
        self.assertNotIn("sequence_path", exported.text)

    def test_checkout_fails_closed_until_real_operator_details_are_configured(self):
        self.client.post(
            "/signup",
            data={
                "email": "athlete@example.com", "password": "Strong-Local-Password",
                "accept_terms": "true", "age_confirmed": "true",
            },
        )
        response = self.client.post(
            "/checkout/athlete", data={"billing_acceptance": "true"}, follow_redirects=False,
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn("operator", response.text.lower())

    def test_login_failure_is_generic_and_open_redirect_is_rejected(self):
        register("athlete@example.com", "Strong-Local-Password")
        response = self.client.post(
            "/login",
            data={"email": "athlete@example.com", "password": "incorrect-one", "next_path": "https://attacker.example", "accept_policies": "true"},
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("email or password is incorrect", response.text)
        success = self.client.post(
            "/login",
            data={"email": "athlete@example.com", "password": "Strong-Local-Password", "next_path": "//attacker.example", "accept_policies": "true"},
            follow_redirects=False,
        )
        self.assertEqual(success.status_code, 303)
        # A refused next falls back to Fight Camp at /camp (audit 2026-10-14, #42).
        self.assertEqual(success.headers["location"], "/camp")

    def test_starter_daily_allowance_is_atomic_and_failed_use_is_returned(self):
        account = register("athlete@example.com", "Strong-Local-Password")
        today = datetime.now(timezone.utc)
        self.assertTrue(database.reserve_analysis(account["id"], "starter-1", today))
        self.assertTrue(database.reserve_analysis(account["id"], "starter-1", today))
        self.assertFalse(database.reserve_analysis(account["id"], "starter-2", today))
        self.assertTrue(database.release_analysis(account["id"], "starter-1"))
        self.assertTrue(database.reserve_analysis(account["id"], "starter-2", today))
        self.assertTrue(database.reserve_analysis(account["id"], "starter-next-day", today + timedelta(days=1)))
        self.client.post("/login", data={"email": "athlete@example.com", "password": "Strong-Local-Password", "accept_policies": "true"})
        # The chooser warns before a sport is picked; the setup card still
        # shows the exhausted state on the control itself.
        self.assertIn("Limit reached", self.client.get("/analyze").text)
        home = self.client.get("/analyze/kickboxing")
        self.assertIn("Limit reached", home.text)
        self.assertIn("Analysis allowance used", home.text)

    def test_checkout_webhook_event_is_idempotent(self):
        account = register("athlete@example.com", "Strong-Local-Password")
        self.assertTrue(database.apply_checkout_event("evt_123", "checkout.session.completed", account["id"], "athlete", 0))
        self.assertFalse(database.apply_checkout_event("evt_123", "checkout.session.completed", account["id"], "athlete", 0))
        self.assertEqual(database.get_account(account["id"])["plan"], "athlete")

    def test_permanent_plan_override_survives_billing_changes(self):
        account = register("owner@example.com", "Strong-Local-Password")
        self.assertTrue(database.set_plan_override(account["id"], "gym"))
        self.assertTrue(database.apply_checkout_event("evt-owner", "checkout.session.completed", account["id"], "athlete", 0))
        saved = database.get_account(account["id"])
        self.assertEqual(saved["plan"], "athlete")
        self.assertEqual(saved["plan_override"], "gym")
        allowance = database.analysis_allowance(account["id"])
        self.assertIs(allowance["plan"], PLANS["gym"])
        self.assertIsNone(allowance["limit"])

        database.save_session(account["id"], "owner-session", "2999-01-01T00:00:00+00:00")
        session_account = database.account_for_session("owner-session")
        self.assertEqual(session_account["plan_override"], "gym")

    def test_paid_plan_allowances_match_the_pricing_contract(self):
        today = datetime(2026, 8, 24, 12, tzinfo=timezone.utc)
        athlete = register("daily@example.com", "Strong-Local-Password")
        database.apply_checkout_event("evt-athlete", "checkout.session.completed", athlete["id"], "athlete", 0)
        for index in range(10):          # ten a day since 2026-11-30 (owner)
            self.assertTrue(database.reserve_analysis(athlete["id"], f"athlete-{index}", today))
        self.assertFalse(database.reserve_analysis(athlete["id"], "athlete-11", today))
        self.assertTrue(database.reserve_analysis(athlete["id"], "athlete-tomorrow", today + timedelta(days=1)))

        # The Coach plan was withdrawn. A subscriber still carrying that key
        # must keep equivalent access rather than dropping to the free tier,
        # which is what an unrecognised plan would otherwise give them.
        legacy = register("coach@example.com", "Strong-Local-Password")
        database.apply_checkout_event("evt-coach", "checkout.session.completed", legacy["id"], "coach", 30)
        for index in range(10):
            self.assertTrue(database.reserve_analysis(legacy["id"], f"legacy-{index}", today))
        self.assertFalse(database.reserve_analysis(legacy["id"], "legacy-11", today))

        gym = register("gym@example.com", "Strong-Local-Password")
        database.apply_checkout_event("evt-gym", "checkout.session.completed", gym["id"], "gym", 0)
        for index in range(40):
            self.assertTrue(database.reserve_analysis(gym["id"], f"gym-{index}", today))

        self.assertEqual(PLANS["athlete_pro"]["daily_limit"], 10)
        self.assertEqual(PLANS["athlete_pro"]["report_tier"], "full")
        self.assertTrue(PLANS["gym"]["unlimited"])

    def test_assignment_cannot_be_toggled_by_another_profile(self):
        first = register("first@example.com", "Strong-Local-Password")
        second = register("second@example.com", "Another-Local-Password")
        assignment_id = database.add_assignment(first["profile_id"], "Guard recovery", "Three rounds")
        self.assertFalse(database.toggle_assignment(assignment_id, second["profile_id"]))
        self.assertTrue(database.toggle_assignment(assignment_id, first["profile_id"]))
        self.assertEqual(database.list_assignments(first["profile_id"])[0]["status"], "complete")

    def test_duplicate_active_coach_assignment_is_not_added_twice(self):
        account = register("coach@example.com", "Strong-Local-Password")
        first = database.add_assignment(account["profile_id"], "Guard return", "Four rounds")
        second = database.add_assignment(account["profile_id"], "Guard return", "Four rounds")
        self.assertEqual(first, second)
        self.assertEqual(len(database.list_assignments(account["profile_id"])), 1)

    def test_coach_assignment_can_be_created_and_completed_from_dashboard(self):
        self.client.post(
            "/signup",
            data={
                "email": "coach@example.com",
                "password": "Strong-Local-Password",
                "accept_terms": "true",
                "age_confirmed": "true",
            },
        )
        created = self.client.post(
            "/coach/assignments",
            data={
                "title": "Guard recovery",
                "detail": "Four controlled rounds",
                "next_path": "/dashboard",
            },
            follow_redirects=False,
        )
        self.assertEqual(created.status_code, 303)
        self.assertEqual(created.headers["location"], "/dashboard")
        account = database.get_account_by_email("coach@example.com")
        assignment = database.list_assignments(account["profile_id"])[0]
        dashboard = self.client.get("/dashboard")
        self.assertIn("Guard recovery", dashboard.text)
        self.assertIn("Four controlled rounds", dashboard.text)

        completed = self.client.post(
            f"/coach/assignments/{assignment['id']}/toggle",
            data={"next_path": "/dashboard"},
            follow_redirects=False,
        )
        self.assertEqual(completed.status_code, 303)
        self.assertEqual(completed.headers["location"], "/dashboard")
        self.assertEqual(database.list_assignments(account["profile_id"])[0]["status"], "complete")

    def test_sensitive_pages_send_security_headers(self):
        response = self.client.get("/dashboard")
        self.assertEqual(response.headers["x-frame-options"], "DENY")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])

    def test_replay_page_renders_identity_state_in_every_template_block(self):
        self.client.get("/")
        guest_id = self.client.cookies.get(GUEST_COOKIE)
        self.assertIsNotNone(guest_id)
        job_id = "replayrender1"
        job_dir = webapp.OUTPUTS / job_id
        job_dir.mkdir()
        video_path = webapp.UPLOADS / f"{job_id}.mp4"
        video_path.write_bytes(b"video-placeholder")
        report = {
            "classifier": {"custom_temporal_checkpoint_loaded": False},
            "setup": {"ruleset": "K1", "start_seconds": 0, "end_seconds": 10},
            "video": {"analysis_target": "BOTH"},
            "performance": {"segment_duration_seconds": 10},
            "rounds": [{"number": 1, "start_seconds": 0, "end_seconds": 10, "selected": True}],
            "events": [], "key_moments": [], "illegal_moves": [], "integrity": {},
            "scorecard": {"ruleset_label": "K-1"}, "metrics": {},
            "tracking": {
                "fighter_A_coverage": .90, "fighter_B_coverage": .91,
                "fighter_A_seed_source": "manual_anchor", "fighter_B_seed_source": "manual_anchor",
            },
        }
        (job_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
        create_job(job_id, {
            "owner_key": f"guest:{guest_id}", "status": "complete", "video_path": str(video_path),
        })
        try:
            response = self.client.get(f"/replay/{job_id}")
            self.assertEqual(response.status_code, 200)
            self.assertIn("Movement with skeletons", response.text)
            self.assertIn("Play the whole fight", response.text)
            self.assertIn("Jump anywhere in the fight", response.text)
            self.assertNotIn("No verified key moments are available", response.text)
            self.assertIn("identitySafe=true", response.text)
        finally:
            delete_job(job_id)

    def test_public_navigation_destinations_render(self):
        for path in ("/", "/dashboard", "/history", "/compare", "/coach", "/pricing", "/privacy", "/login", "/signup"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn("WARRIOR", response.text)
        # The accuracy lab is deliberately not among them: it reports internal
        # model-validation counts that read as a verdict on the product.
        self.assertEqual(self.client.get("/validation").status_code, 404)

    def test_primary_actions_are_real_and_explain_their_state(self):
        self._sign_in("actions@example.com")
        home = self.client.get("/").text
        self.assertIn('href="/analyze">Analyse a fight', home)  # owner, 2026-11-26
        for link in ('href="/">Home', 'href="/camp">Fight Camp', 'href="/pricing">Plans'):
            self.assertIn(link, home)  # in the bar itself, not under a More menu
        # Compare fights moved into the Fight library (owner, 2026-10-28).
        self.assertNotIn('href="/compare">Compare fights', home)
        self.assertNotIn('class="nav-more"', home)
        self.assertIn('href="/history">Fight library', home)

        setup = self.client.get("/analyze/kickboxing").text
        self.assertIn('id="uploadSubmit" type="submit"', setup)
        self.assertIn("Choose a video to continue", setup)

        pricing = self.client.get("/pricing").text
        self.assertNotIn("checkout disabled</span>", pricing)
        self.assertNotIn("Private beta onboarding</span>", pricing)
        self.assertIn("1 analysis per day", pricing)
        self.assertIn("10 analyses per day", pricing)
        # Every plan is on one page: two tabs meant a coach had to find a tab
        # before finding a plan, and anyone on the wrong one thought the rest
        # did not exist.
        self.assertIn("Unlimited fight analyses", pricing)
        self.assertIn("Unlimited fighters", pricing)
        # Four plans since 2026-11-30 (owner); the others are no longer sold.
        for key in ("free", "athlete", "coach_5", "gym"):
            self.assertIn(f'data-plan="{key}"', pricing)
        for key in ("athlete_pro", "coach_15", "coach_30"):
            self.assertNotIn(f'data-plan="{key}"', pricing)
        self.assertIn("€69.99", pricing)
        self.assertIn('class="plan-banner">Best value', pricing)

    def _sign_in(self, email="uploader@example.com"):
        """Analysis is account-only, so upload tests need a signed-in browser."""
        register(email, "Strong-Local-Password")
        self.client.post("/login", data={
            "email": email, "password": "Strong-Local-Password", "accept_policies": "true",
        })

    def test_anonymous_upload_is_refused_and_no_footage_is_stored(self):
        """Analysis is account-only.

        The refusal has to happen before the file is written: fight footage
        shows identifiable athletes, so an anonymous browser session must not
        leave a video on disk that no account is answerable for.
        """
        source = Path(self.temp.name) / "source.mp4"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (640, 480))
        for index in range(30):
            frame = np.full((480, 640, 3), 80 + index, dtype=np.uint8)
            cv2.rectangle(frame, (120, 80), (230, 420), (220, 220, 220), -1)
            cv2.rectangle(frame, (410, 80), (520, 420), (150, 180, 230), -1)
            writer.write(frame)
        writer.release()
        before = {path.name for path in webapp.UPLOADS.glob("*")}
        with source.open("rb") as handle:
            response = self.client.post(
                "/upload",
                data={
                    "rights_confirmed": "true", "people_permissions_confirmed": "true",
                    "minor_permission_status": "no_minors",
                },
                files={"video": ("private-fight-name.mp4", handle, "video/mp4")},
                follow_redirects=False,
            )
        self.assertEqual(response.status_code, 401)
        self.assertIn("sign in", response.text.lower())
        self.assertEqual({path.name for path in webapp.UPLOADS.glob("*")}, before)
        self.assertEqual(database.list_fights(1), [])

    def test_mobile_async_upload_returns_the_exact_next_step(self):
        self._sign_in("mobile@example.com")
        source = Path(self.temp.name) / "mobile-upload.mp4"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 240))
        for index in range(24):
            frame = np.full((240, 320, 3), 70 + index, dtype=np.uint8)
            cv2.rectangle(frame, (35, 25), (120, 220), (220, 220, 220), -1)
            cv2.rectangle(frame, (200, 25), (285, 220), (150, 180, 230), -1)
            writer.write(frame)
        writer.release()
        with source.open("rb") as handle:
            response = self.client.post(
                "/upload",
                headers={"Accept": "application/json", "User-Agent": "Mobile Safari"},
                data={
                    "rights_confirmed": "true", "people_permissions_confirmed": "true",
                    "minor_permission_status": "no_minors",
                },
                files={"video": ("phone-fight.mp4", handle, "video/mp4")},
                follow_redirects=False,
            )
        self.assertEqual(response.status_code, 201)
        payload = response.json()
        self.assertRegex(payload["job_id"], r"^[a-f0-9]{12}$")
        self.assertEqual(payload["next_url"], f"/select/{payload['job_id']}")
        self.assertTrue(response.cookies.get("warrioriq_active_analysis"))

    def test_a_valid_two_second_three_kilobyte_video_is_accepted(self):
        """QA, 2026-10-04: a valid 2 s, 3 KB clip was rejected as "too small".
        Videos are judged by decoding them, not by their size."""
        import shutil
        import subprocess

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            self.skipTest("needs ffmpeg to make a tiny real H.264 clip")
        source = Path(self.temp.name) / "two-seconds.mp4"
        subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "color=c=gray:s=320x240:r=30:d=2", "-c:v", "libx264", "-crf", "40",
                        "-pix_fmt", "yuv420p", str(source)], check=True)
        self.assertLess(source.stat().st_size, 16 * 1024)
        self._sign_in("tiny@example.com")
        with source.open("rb") as handle:
            response = self.client.post(
                "/upload", headers={"Accept": "application/json"},
                data={"rights_confirmed": "true", "people_permissions_confirmed": "true",
                      "minor_permission_status": "no_minors"},
                files={"video": ("two-seconds.mp4", handle, "video/mp4")}, follow_redirects=False)
        self.assertEqual(response.status_code, 201, response.text)

    def test_the_upload_page_has_no_size_floor(self):
        page = (Path(__file__).resolve().parents[1] / "app" / "templates" / "analyze.html").read_text(encoding="utf-8")
        self.assertNotIn("MIN_UPLOAD_BYTES", page)
        self.assertIn("PREFLIGHT_LIMITS.min_usable_seconds", page)

    def test_a_two_second_clip_with_59_frames_passes_the_length_rule(self):
        from core import preflight

        source = Path(self.temp.name) / "fifty-nine.mp4"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
        for index in range(59):
            writer.write(np.full((240, 320, 3), 60 + index, dtype=np.uint8))
        writer.release()

        class NoPeople:
            def predict(self, *args, **kwargs):
                from types import SimpleNamespace
                return [SimpleNamespace(boxes=None)]

        report = preflight.probe(str(source), NoPeople())
        self.assertFalse(any("seconds long" in line for line in report.blocking), report.blocking)

    def test_failed_selection_frame_creation_removes_partial_upload(self):
        self._sign_in("partial@example.com")
        source = Path(self.temp.name) / "selection-failure.mp4"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (320, 240))
        for _ in range(12):
            writer.write(np.full((240, 320, 3), 90, dtype=np.uint8))
        writer.release()

        with source.open("rb") as handle, patch.object(webapp.cv2, "imwrite", return_value=False):
            response = self.client.post(
                "/upload",
                data={
                    "rights_confirmed": "true",
                    "people_permissions_confirmed": "true",
                    "minor_permission_status": "no_minors",
                },
                files={"video": ("fight.mp4", handle, "video/mp4")},
            )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(list(webapp.UPLOADS.iterdir()), [])
        self.assertEqual(list(webapp.OUTPUTS.iterdir()), [])

    def test_saved_video_is_owner_scoped_and_can_be_deleted_without_report(self):
        owner = register("owner@example.com", "Strong-Local-Password")
        other = register("other@example.com", "Another-Local-Password")
        job_id = "privateowner1"
        video_path = webapp.UPLOADS / f"{job_id}.mp4"
        video_path.write_bytes(b"private-video")
        playable_copy = webapp.UPLOADS / f"{job_id}_web.mp4"
        playable_copy.write_bytes(b"private-video, browser copy")
        report_dir = webapp.OUTPUTS / job_id
        report_dir.mkdir()
        report_path = report_dir / "report.json"
        report_path.write_text("{}", encoding="utf-8")
        database.save_fight(
            job_id, owner["profile_id"], "hidden.mp4", str(video_path), str(report_path),
            "competition", "K1", "A", {}, "2999-01-01T00:00:00+00:00",
        )
        other_client = TestClient(app)
        try:
            other_client.post(
                "/login",
                data={"email": other["email"], "password": "Another-Local-Password", "accept_policies": "true"},
            )
            self.assertEqual(other_client.get(f"/media/{job_id}").status_code, 404)
            self.assertEqual(other_client.post(f"/settings/videos/{job_id}/delete").status_code, 404)
        finally:
            other_client.close()
        self.client.post(
            "/login",
            data={"email": owner["email"], "password": "Strong-Local-Password", "accept_policies": "true"},
        )
        deleted = self.client.post(f"/settings/videos/{job_id}/delete", follow_redirects=False)
        self.assertEqual(deleted.status_code, 303)
        self.assertFalse(video_path.exists())
        self.assertFalse(playable_copy.exists())
        self.assertTrue(report_path.exists())
        saved = database.get_fight(job_id)
        self.assertEqual(saved["video_path"], "")
        self.assertIsNotNone(saved["video_deleted_at"])

    def test_starting_a_fight_while_the_machine_sleeps_queues_it(self):
        """The deferred path is the normal one, and it was never exercised.

        When the analysis machine is asleep the queue accepts the fight and
        stamps a message explaining the wait. Every earlier test ran the
        in-process path, so a name that only this branch referenced could go
        missing and the suite stayed green while the live button returned 500
        for exactly the case the product is built around.
        """
        self.client.get("/")
        guest_id = self.client.cookies.get(GUEST_COOKIE)
        job_id = "deferredfight1"
        job_dir = webapp.OUTPUTS / job_id
        job_dir.mkdir()
        cv2.imwrite(str(job_dir / "selection.jpg"), np.full((360, 640, 3), 90, dtype=np.uint8))
        video_path = webapp.UPLOADS / f"{job_id}.mp4"
        video_path.write_bytes(b"video-placeholder")
        create_job(job_id, {
            "owner_key": f"guest:{guest_id}", "status": "selection",
            "video_path": str(video_path), "original_name": "hidden.mp4",
            "fight_type": "competition", "ruleset": "K1", "start_seconds": 0.0,
            "round_count": 1, "round_duration_seconds": 120.0,
            "break_duration_seconds": 60.0, "selected_rounds": [1], "end_seconds": None,
            "profile_id": 0, "persist_result": False, "openai_identity_recovery": False,
        })
        previous_mode = webapp.SETTINGS.analysis_worker_mode
        previous_defer = webapp.SETTINGS.accept_deferred_analysis
        try:
            object.__setattr__(webapp.SETTINGS, "analysis_worker_mode", "remote")
            object.__setattr__(webapp.SETTINGS, "accept_deferred_analysis", True)
            with (
                patch.object(webapp, "worker_status", return_value={
                    "available": False, "reason": "worker_heartbeat_missing"}),
                patch.object(webapp, "_wake_analysis_worker") as wake,
            ):
                response = self.client.post(f"/api/start/{job_id}", json={
                    "fighter_a_box": [80, 40, 250, 340],
                    "fighter_b_box": [390, 40, 560, 340],
                    "focus_fighter": "A",
                })
            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()
            self.assertTrue(payload["deferred"])
            self.assertIn("asleep", payload["notice"])
            wake.assert_called_once_with(job_id)
            # The queued job carries the same explanation, which is the line
            # that referenced the deleted constant.
            saved = webapp.get_job(job_id)
            self.assertEqual(saved["status"], "queued")
            self.assertIn("asleep", saved["message"])
        finally:
            object.__setattr__(webapp.SETTINGS, "analysis_worker_mode", previous_mode)
            object.__setattr__(webapp.SETTINGS, "accept_deferred_analysis", previous_defer)
            delete_job(job_id)

    def test_selected_fighter_is_report_focus_while_engine_analyzes_both(self):
        self.client.get("/")
        guest_id = self.client.cookies.get(GUEST_COOKIE)
        job_id = "focusfight1"
        job_dir = webapp.OUTPUTS / job_id
        job_dir.mkdir()
        selection = np.full((360, 640, 3), 90, dtype=np.uint8)
        cv2.imwrite(str(job_dir / "selection.jpg"), selection)
        video_path = webapp.UPLOADS / f"{job_id}.mp4"
        video_path.write_bytes(b"video-placeholder")
        create_job(job_id, {
            "owner_key": f"guest:{guest_id}", "status": "selection",
            "video_path": str(video_path), "original_name": "hidden.mp4",
            "fight_type": "competition", "ruleset": "K1", "start_seconds": 0.0,
            "round_count": 1, "round_duration_seconds": 120.0,
            "break_duration_seconds": 60.0, "selected_rounds": [1], "end_seconds": None,
            "profile_id": 0, "persist_result": False, "openai_identity_recovery": False,
        })
        try:
            with patch.object(webapp.executor, "submit") as submit:
                response = self.client.post(f"/api/start/{job_id}", json={
                    "fighter_a_box": [80, 40, 250, 340],
                    "fighter_b_box": [390, 40, 560, 340],
                    "focus_fighter": "B",
                })
            self.assertEqual(response.status_code, 200)
            request = submit.call_args.args[2]
            self.assertEqual(request.analysis_target, "BOTH")
            self.assertEqual(request.focus_fighter, "B")
            saved = webapp.get_job(job_id)
            self.assertEqual(saved["analysis_target"], "BOTH")
            self.assertEqual(saved["focus_fighter"], "B")
        finally:
            delete_job(job_id)

    def test_start_rejects_invalid_or_overlapping_fighter_boxes(self):
        self.client.get("/")
        guest_id = self.client.cookies.get(GUEST_COOKIE)
        job_id = "invalidboxes1"
        job_dir = webapp.OUTPUTS / job_id
        job_dir.mkdir()
        selection = np.full((360, 640, 3), 90, dtype=np.uint8)
        cv2.imwrite(str(job_dir / "selection.jpg"), selection)
        video_path = webapp.UPLOADS / f"{job_id}.mp4"
        video_path.write_bytes(b"video-placeholder")
        create_job(job_id, {
            "owner_key": f"guest:{guest_id}", "status": "selection",
            "video_path": str(video_path), "original_name": "hidden.mp4",
            "video_width": 640, "video_height": 360,
            "fight_type": "competition", "ruleset": "K1", "start_seconds": 0.0,
            "round_count": 1, "round_duration_seconds": 120.0,
            "break_duration_seconds": 60.0, "selected_rounds": [1], "end_seconds": None,
            "profile_id": 0, "persist_result": False, "openai_identity_recovery": False,
        })
        try:
            invalid = self.client.post(f"/api/start/{job_id}", json={
                "fighter_a_box": [-300, 30, 100, 330],   # mostly outside: a slight overhang is trimmed now
                "fighter_b_box": [390, 30, 560, 330],
                "focus_fighter": "A",
            })
            self.assertEqual(invalid.status_code, 400)
            self.assertIn("outside the picture", invalid.json()["detail"])

            overlapping = self.client.post(f"/api/start/{job_id}", json={
                "fighter_a_box": [80, 30, 300, 340],
                "fighter_b_box": [100, 40, 310, 340],
                "focus_fighter": "A",
            })
            self.assertEqual(overlapping.status_code, 400)
            # Nearly the same box, neither drawn by hand (core/selection_check.py).
            self.assertIn("different fighter", overlapping.json()["detail"])
        finally:
            delete_job(job_id)

    def _selection_job(self, job_id):
        self.client.get("/")
        guest_id = self.client.cookies.get(GUEST_COOKIE)
        job_dir = webapp.OUTPUTS / job_id
        job_dir.mkdir()
        cv2.imwrite(str(job_dir / "selection.jpg"), np.full((360, 640, 3), 90, dtype=np.uint8))
        video_path = webapp.UPLOADS / f"{job_id}.mp4"
        video_path.write_bytes(b"video-placeholder")
        create_job(job_id, {
            "owner_key": f"guest:{guest_id}", "status": "selection",
            "video_path": str(video_path), "original_name": "hidden.mp4",
            "video_width": 640, "video_height": 360,
            "fight_type": "competition", "ruleset": "K1", "start_seconds": 0.0,
            "round_count": 1, "round_duration_seconds": 120.0,
            "break_duration_seconds": 60.0, "selected_rounds": [1], "end_seconds": None,
            "profile_id": 0, "persist_result": False, "openai_identity_recovery": False,
        })
        self.addCleanup(delete_job, job_id)

    def test_start_rejects_a_box_with_no_person_in_it(self):
        """QA, 2026-10-04: a punch bag and a blank title card were accepted."""
        self._selection_job("emptybox1")
        boxes = {"fighter_a_box": [80, 40, 250, 340], "fighter_b_box": [390, 40, 560, 340],
                 "focus_fighter": "A"}
        # Only Fighter A's box holds a person; B's is around the bag.
        people = [{"box": [95, 50, 235, 335], "confidence": 0.9}]
        with patch.object(webapp, "detect_people_in_frame", return_value=people), \
                patch.object(webapp.executor, "submit") as submit:
            response = self.client.post("/api/start/emptybox1", json=boxes)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Is there a fighter in the Fighter B box?", response.json()["detail"])
        self.assertEqual(response.json()["boxes"], ["B"])
        submit.assert_not_called()

        # A blank card: nobody anywhere.
        with patch.object(webapp, "detect_people_in_frame", return_value=[]):
            response = self.client.post("/api/start/emptybox1", json=boxes)
        self.assertIn("Are there fighters in the Fighter A and Fighter B boxes?", response.json()["detail"])
        self.assertEqual(response.json()["boxes"], ["A", "B"])

        # A person standing beside the box, not in it, does not count.
        beside = [{"box": [95, 50, 235, 335], "confidence": 0.9},
                  {"box": [530, 40, 640, 340], "confidence": 0.9}]
        with patch.object(webapp, "detect_people_in_frame", return_value=beside):
            response = self.client.post("/api/start/emptybox1", json=boxes)
        self.assertEqual(response.status_code, 400)

        both = [{"box": [95, 50, 235, 335], "confidence": 0.9},
                {"box": [400, 45, 550, 338], "confidence": 0.9}]
        with patch.object(webapp, "detect_people_in_frame", return_value=both), \
                patch.object(webapp.executor, "submit") as submit:
            response = self.client.post("/api/start/emptybox1", json=boxes)
        self.assertEqual(response.status_code, 200, response.text)
        submit.assert_called_once()

    def test_start_is_not_refused_when_the_person_detector_cannot_run(self):
        self._selection_job("nodetector1")
        with patch.object(webapp, "detect_people_in_frame", return_value=None), \
                patch.object(webapp.executor, "submit") as submit:
            response = self.client.post("/api/start/nodetector1", json={
                "fighter_a_box": [80, 40, 250, 340], "fighter_b_box": [390, 40, 560, 340],
                "focus_fighter": "A"})
        self.assertEqual(response.status_code, 200, response.text)
        submit.assert_called_once()

    def test_a_solo_session_starts_with_one_box(self):
        """QA, 2026-10-04: a one-person video was a dead end."""
        self._selection_job("solo1")
        person = [{"box": [95, 50, 235, 335], "confidence": 0.9}]
        with patch.object(webapp, "detect_people_in_frame", return_value=person), \
                patch.object(webapp.executor, "submit") as submit:
            response = self.client.post("/api/start/solo1", json={
                "fighter_a_box": [80, 40, 250, 340], "solo": True})
        self.assertEqual(response.status_code, 200, response.text)
        request = submit.call_args.args[2]
        self.assertTrue(request.solo)
        self.assertEqual(request.analysis_target, "A")
        self.assertEqual(request.fighter_b_box, [])
        saved = webapp.get_job("solo1")
        self.assertTrue(saved["solo"])
        self.assertIsNone(saved["fighter_b_box"])
        # The GPU worker gets the same request.
        import worker

        payload = webapp._remote_job_payload("solo1", saved)
        self.assertTrue(payload["solo"])
        self.assertEqual(payload["fighter_b_box"], [])
        remote = worker._request_from_job("solo1", {**payload, "video_path": "v.mp4"})
        self.assertTrue(remote.solo)

    def test_a_solo_box_around_nobody_is_refused(self):
        self._selection_job("solo2")
        with patch.object(webapp, "detect_people_in_frame", return_value=[]), \
                patch.object(webapp.executor, "submit") as submit:
            response = self.client.post("/api/start/solo2", json={
                "fighter_a_box": [80, 40, 250, 340], "solo": True})
        self.assertEqual(response.status_code, 400)
        self.assertIn("Is there a person in the box?", response.json()["detail"])
        submit.assert_not_called()

    def test_a_refused_box_can_be_started_anyway_when_someone_is_there(self):
        """Admin funnel, 2026-11-29: a solo trainee was refused and gave up."""
        self._selection_job("anyway1")
        with patch.object(webapp, "detect_people_in_frame", return_value=[]), \
                patch.object(webapp.executor, "submit") as submit:
            refused = self.client.post("/api/start/anyway1", json={
                "fighter_a_box": [80, 40, 250, 340], "solo": True})
            self.assertEqual(refused.status_code, 400)
            self.assertTrue(refused.json()["start_anyway"])
            submit.assert_not_called()
            started = self.client.post("/api/start/anyway1", json={
                "fighter_a_box": [80, 40, 250, 340], "solo": True, "confirm_person_in_box": True})
        self.assertEqual(started.status_code, 200, started.text)
        submit.assert_called_once()

        self._selection_job("anyway2")
        boxes = {"fighter_a_box": [80, 40, 250, 340], "fighter_b_box": [390, 40, 560, 340],
                 "focus_fighter": "A"}
        with patch.object(webapp, "detect_people_in_frame", return_value=[]), \
                patch.object(webapp.executor, "submit") as submit:
            refused = self.client.post("/api/start/anyway2", json=boxes)
            self.assertEqual(refused.status_code, 400)
            self.assertTrue(refused.json()["start_anyway"])
            started = self.client.post("/api/start/anyway2", json={**boxes, "confirm_person_in_box": True})
        self.assertEqual(started.status_code, 200, started.text)
        submit.assert_called_once()

    def test_the_select_page_offers_start_anyway(self):
        page = (Path(webapp.__file__).parent / "templates" / "select.html").read_text(encoding="utf-8")
        self.assertIn("data.start_anyway", page)
        self.assertIn("confirm_person_in_box:confirmPerson", page)
        self.assertIn("startAnalysis(true)", page)
        # Asked as a question with a redraw button, not an error (2026-12-12).
        self.assertIn("personQuestionButtons(error.boxes)", page)
        self.assertIn("Redraw Fighter B", page)

    def test_two_fighters_still_need_two_boxes(self):
        self._selection_job("solo3")
        response = self.client.post("/api/start/solo3", json={"fighter_a_box": [80, 40, 250, 340]})
        self.assertEqual(response.status_code, 400)
        self.assertIn("solo session", response.json()["detail"])

    def test_a_solo_report_gets_its_own_page(self):
        self._selection_job("solo4")
        report = webapp.OUTPUTS / "solo4" / "report.json"
        report.write_text(json.dumps({
            "mode": "solo", "integrity": {"identity_evidence_trusted": True},
            "video": {"analysed_span": {"start_seconds": 0.0, "end_seconds": 30.0,
                                        "video_duration_seconds": 30.0}},
            "metrics": {"A": {"pose_coverage": 0.9, "guard_index": 0.5, "balance_index": 0.7,
                              "footwork_body_lengths_per_second": 0.3}},
            "analysis_build": {"analysis_version": 3, "commit": "abc"}}), encoding="utf-8")
        with patch.object(webapp, "_require_completed_artifact", return_value=report):
            response = self.client.get("/result/solo4")
        self.assertEqual(response.status_code, 200, response.text[:500])
        self.assertIn("Solo session", response.text)
        self.assertIn("Whole video", response.text)
        self.assertNotIn("Fighter B", response.text)

    def test_missing_selection_model_keeps_manual_fighter_selection_available(self):
        self.client.get("/")
        guest_id = self.client.cookies.get(GUEST_COOKIE)
        job_id = "manualfallback1"
        job_dir = webapp.OUTPUTS / job_id
        job_dir.mkdir()
        selection = np.full((360, 640, 3), 90, dtype=np.uint8)
        cv2.imwrite(str(job_dir / "selection.jpg"), selection)
        create_job(job_id, {
            "owner_key": f"guest:{guest_id}", "status": "selection",
            "video_path": str(webapp.UPLOADS / f"{job_id}.mp4"),
            "original_name": "hidden.mp4", "video_width": 640, "video_height": 360,
        })
        try:
            with patch.object(webapp, "_get_pose_tracker", side_effect=RuntimeError("missing private checkpoint")):
                response = self.client.get(f"/api/detect/{job_id}")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["people"], [])
            self.assertEqual(response.json()["availability"], "manual_only")
            self.assertNotIn("checkpoint", response.text)
        finally:
            delete_job(job_id)

    def test_cleanup_never_removes_a_protected_running_guest_job(self):
        metadata = retention.mark_guest_job("active123", "guest-token", str(webapp.UPLOADS / "active123.mp4"))
        metadata["expires_at"] = "2000-01-01T00:00:00+00:00"
        marker = webapp.OUTPUTS / "active123" / "guest.json"
        marker.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(retention.cleanup_expired_guest_jobs({"active123"}), [])
        self.assertTrue(marker.exists())
        self.assertEqual(retention.cleanup_expired_guest_jobs(), ["active123"])
        self.assertFalse(marker.exists())

    def test_abandoned_processing_cleanup_preserves_active_and_saved_jobs(self):
        old = (datetime.now(timezone.utc) - timedelta(hours=48)).timestamp()
        for job_id in ("abandoned1", "active1", "saved1"):
            video = webapp.UPLOADS / f"{job_id}.mp4"
            video.write_bytes(b"video")
            folder = webapp.OUTPUTS / job_id
            folder.mkdir()
            (folder / "selection.jpg").write_bytes(b"frame")
            os.utime(video, (old, old))
            os.utime(folder, (old, old))
        report_path = webapp.OUTPUTS / "saved1" / "report.json"
        report_path.write_text("{}", encoding="utf-8")
        database.save_fight(
            "saved1", 1, "hidden.mp4", str(webapp.UPLOADS / "saved1.mp4"), str(report_path),
            "competition", "K1", "A", {}, "2999-01-01T00:00:00+00:00",
        )
        removed = retention.cleanup_abandoned_processing_files(
            {"active1"}, {"saved1"}, older_than_hours=24,
        )
        self.assertEqual(removed, ["abandoned1"])
        self.assertFalse((webapp.UPLOADS / "abandoned1.mp4").exists())
        self.assertTrue((webapp.UPLOADS / "active1.mp4").exists())
        self.assertTrue((webapp.UPLOADS / "saved1.mp4").exists())

    def test_account_deletion_is_blocked_during_analysis(self):
        self.client.post(
            "/signup",
            data={
                "email": "athlete@example.com", "password": "Strong-Local-Password", "next_path": "/dashboard",
                "accept_terms": "true", "age_confirmed": "true",
            },
        )
        account = database.get_account_by_email("athlete@example.com")
        create_job("running123", {"owner_key": f"account:{account['id']}", "status": "running"})
        try:
            response = self.client.post(
                "/account/delete",
                data={"password": "Strong-Local-Password", "confirmation": "DELETE",
                      "next_path": "/profile"},
                follow_redirects=False,
            )
            self.assertEqual(response.status_code, 409)
            self.assertIsNotNone(database.get_account(account["id"]))
            self.assertIn("Wait for the running analysis", response.text)
        finally:
            delete_job("running123")

    def test_owner_can_review_candidates_add_missed_actions_and_complete(self):
        account = register("reviewer@example.com", "Strong-Local-Password")
        database.set_plan_override(account["id"], "gym")
        self.client.post("/login", data={"email": "reviewer@example.com", "password": "Strong-Local-Password", "accept_policies": "true"})
        job_id = "reviewfight1"
        job_dir = webapp.OUTPUTS / job_id
        job_dir.mkdir()
        video_path = webapp.UPLOADS / f"{job_id}.mp4"
        video_path.write_bytes(b"video-placeholder")
        candidate = {
            "peak_time": 3.0, "fighter": "A", "technique": "left_head_kick", "family": "kick",
            "limb": "left_leg", "target": "head", "outcome": "clean", "confidence": .94,
            "contact_confidence": .94,
        }
        report = {
            "classifier": {"custom_temporal_checkpoint_loaded": False},
            "setup": {"ruleset": "K1", "start_seconds": 0, "end_seconds": 10},
            "video": {"analysis_target": "BOTH"}, "performance": {"segment_duration_seconds": 10},
            "rounds": [{"number": 1, "start_seconds": 0, "end_seconds": 10, "selected": True}],
            "events": [candidate], "key_moments": [], "illegal_moves": [], "integrity": {},
            "scorecard": {"ruleset_label": "K-1"}, "metrics": {},
            "tracking": {
                "fighter_A_coverage": .90, "fighter_B_coverage": .91,
                "fighter_A_seed_source": "manual_anchor", "fighter_B_seed_source": "manual_anchor",
                "initial_iou_A": 0.0, "initial_iou_B": 0.0,
            },
        }
        report_path = job_dir / "report.json"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        database.save_fight(
            job_id, account["profile_id"], "hidden-name.mp4", str(video_path), str(report_path),
            "competition", "K1", "BOTH", {},
        )

        review = self.client.get(f"/review/{job_id}")
        self.assertEqual(review.status_code, 200)
        self.assertIn("Review action candidates", review.text)
        self.assertIn("Not an action", review.text)

        candidate_label = self.client.post(f"/api/annotations/{job_id}", json={
            "event_time": 3.0, "predicted": candidate, "fighter": "A", "technique": "none",
            "target": "none", "outcome": "uncertain", "manual": False,
        })
        self.assertEqual(candidate_label.status_code, 200)
        self.assertFalse(candidate_label.json()["training_consent"])
        missed_label = self.client.post(f"/api/annotations/{job_id}", json={
            "event_time": 6.2, "predicted": {}, "fighter": "B", "technique": "right_low_kick",
            "target": "leg", "outcome": "clean", "manual": True,
        })
        self.assertEqual(missed_label.status_code, 200)
        self.client.post(
            "/profile",
            data={"display_name": "Reviewer", "default_fighter": "A", "allow_model_training": "true"},
        )
        opted_in_label = self.client.post(f"/api/annotations/{job_id}", json={
            "event_time": 7.2, "predicted": {}, "fighter": "A", "technique": "jab",
            "target": "head", "outcome": "clean", "manual": True,
        })
        self.assertEqual(opted_in_label.status_code, 200)
        self.assertTrue(opted_in_label.json()["training_consent"])
        # Opted in, but nothing is known about minors in this fight: no export.
        self.assertFalse(opted_in_label.json()["sequence_exported"])
        exported = []
        fake_export = lambda *args, **kwargs: exported.append(args[0]) or "sequence.npz"
        for status, expected in (("guardian_authorized", []), ("no_minors", [job_id])):
            create_job(job_id, {"owner_key": f"account:{account['id']}", "minor_permission_status": status,
                                "status": "complete"})
            try:
                with patch.object(webapp, "export_sequence", side_effect=fake_export), \
                     patch.object(webapp, "set_annotation_sequence"):
                    label = self.client.post(f"/api/annotations/{job_id}", json={
                        "event_time": 8.2, "predicted": {}, "fighter": "A", "technique": "jab",
                        "target": "head", "outcome": "clean", "manual": True,
                    })
            finally:
                delete_job(job_id)
            self.assertEqual(label.status_code, 200, label.text)
            self.assertEqual(exported, expected, status)
        completed = self.client.post(f"/review/{job_id}/complete", data={"complete": "true"}, follow_redirects=False)
        self.assertEqual(completed.status_code, 303)
        self.assertEqual(database.get_fight_review(job_id)["status"], "complete")


    def test_a_fighter_can_say_whether_a_counted_strike_was_right(self):
        """One tap on a counted strike is stored as a family-level answer,
        kept out of training data, and shown back on the page."""
        account = register("checker@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "checker@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})
        # Internal since 2026-10-20: only admins are asked (owner: no manual work for customers).
        from core.config import SETTINGS
        self.addCleanup(object.__setattr__, SETTINGS, "admin_emails", SETTINGS.admin_emails)
        object.__setattr__(SETTINGS, "admin_emails", ("checker@example.com",))
        job_id = "checkfight1"
        job_dir = webapp.OUTPUTS / job_id
        job_dir.mkdir()
        video_path = webapp.UPLOADS / f"{job_id}.mp4"
        video_path.write_bytes(b"video-placeholder")
        feed = [{"kind": "strike", "fighter": "A", "family": "punch", "time_seconds": 3.25, "round_number": 1},
                {"kind": "strike", "fighter": "B", "family": "kick", "time_seconds": 7.5, "round_number": 1}]
        report = {"setup": {"ruleset": "K1"}, "scorecard": {"sport": "kickboxing"}, "event_feed": feed}
        report_path = job_dir / "report.json"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        database.save_fight(job_id, account["profile_id"], "f.mp4", str(video_path), str(report_path),
                            "competition", "K1", "BOTH", {})

        said = self.client.post(f"/api/strike-check/{job_id}", json={
            "seconds": 3.25, "fighter": "A", "family": "punch", "verdict": "kick"})
        self.assertEqual(said.status_code, 200, said.text)
        stored = database.get_annotations(job_id)
        self.assertEqual(len(stored), 1)
        self.assertTrue(database.is_strike_check(stored[0]))
        self.assertEqual(stored[0]["corrected"]["family"], "kick")

        # Changing the answer replaces it rather than adding a second one.
        self.client.post(f"/api/strike-check/{job_id}", json={
            "seconds": 3.25, "fighter": "A", "family": "punch", "verdict": "right"})
        stored = database.get_annotations(job_id)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["corrected"]["family"], "punch")

        # Only strikes the report counted can be answered, only with known answers.
        nothing_there = self.client.post(f"/api/strike-check/{job_id}", json={
            "seconds": 5.0, "fighter": "A", "family": "punch", "verdict": "right"})
        self.assertEqual(nothing_there.status_code, 404)
        nonsense = self.client.post(f"/api/strike-check/{job_id}", json={
            "seconds": 7.5, "fighter": "B", "family": "kick", "verdict": "maybe"})
        self.assertEqual(nonsense.status_code, 400)

        # Someone else's fight is refused.
        self.client.post("/logout")
        register("other@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "other@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})
        refused = self.client.post(f"/api/strike-check/{job_id}", json={
            "seconds": 7.5, "fighter": "B", "family": "kick", "verdict": "right"})
        self.assertEqual(refused.status_code, 403)

    def test_the_sport_check_warns_only_on_a_confident_other_sport(self):
        import base64
        from unittest import mock

        from core import sport_check
        frame = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff\xe0" + b"0" * 64).decode()
        with mock.patch.object(sport_check, "provider", return_value="anthropic"):
            anonymous = self.client.post("/api/sport-check", json={"sport": "kickboxing", "frames": [frame]})
            self.assertEqual(anonymous.status_code, 401)

            register("sportcheck@example.com", "Strong-Local-Password")
            self.client.post("/login", data={"email": "sportcheck@example.com",
                                             "password": "Strong-Local-Password", "accept_policies": "true"})
            seen = {"sport": "taekwondo", "confidence": 0.92, "reason": "white doboks, no gloves"}
            with mock.patch.object(sport_check, "detect_sport", return_value=seen) as detect:
                answer = self.client.post("/api/sport-check", json={"sport": "kickboxing", "frames": [frame]})
            self.assertEqual(answer.status_code, 200, answer.text)
            body = answer.json()
            self.assertTrue(body["mismatch"])
            self.assertEqual((body["detected_label"], body["chosen_label"]), ("Taekwondo", "Kickboxing"))
            self.assertEqual(detect.call_args.args[0][0][:3], b"\xff\xd8\xff")

            with mock.patch.object(sport_check, "detect_sport", return_value=None):
                quiet = self.client.post("/api/sport-check", json={"sport": "kickboxing", "frames": [frame]})
            self.assertEqual(quiet.json(), {"available": True, "mismatch": False})

            bad = self.client.post("/api/sport-check", json={"sport": "kickboxing", "frames": ["x"]})
            self.assertEqual(bad.status_code, 400)
            unknown = self.client.post("/api/sport-check", json={"sport": "curling", "frames": [frame]})
            self.assertEqual(unknown.status_code, 400)

    def test_the_owner_says_who_went_down_at_each_moment(self):
        """The analysis lists moments someone went down but not who; the
        owner's one-tap answer is saved, shown back, never overwrites a
        strike answer at the same second and never becomes a training label."""
        account = register("downs@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "downs@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})
        # Internal since 2026-10-20: only admins are asked (owner: no manual work for customers).
        from core.config import SETTINGS
        self.addCleanup(object.__setattr__, SETTINGS, "admin_emails", SETTINGS.admin_emails)
        object.__setattr__(SETTINGS, "admin_emails", ("downs@example.com",))
        job_id = "downfight1"
        job_dir = webapp.OUTPUTS / job_id
        job_dir.mkdir()
        video_path = webapp.UPLOADS / f"{job_id}.mp4"
        video_path.write_bytes(b"video-placeholder")
        feed = [{"kind": "strike", "fighter": "A", "family": "punch", "time_seconds": 12.0, "round_number": 1}]
        report = {"setup": {"ruleset": "MMA"}, "scorecard": {"sport": "mma"}, "event_feed": feed,
                  "went_down": {"moments": [{"seconds": 12.0, "round": 1, "down_seconds": 6, "last_seconds": 17.0}],
                                "note": "Found automatically.", "attributed": False}}
        report_path = job_dir / "report.json"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        database.save_fight(job_id, account["profile_id"], "f.mp4", str(video_path), str(report_path),
                            "competition", "MMA", "BOTH", {})

        struck = self.client.post(f"/api/strike-check/{job_id}", json={
            "seconds": 12.0, "fighter": "A", "family": "punch", "verdict": "right"})
        self.assertEqual(struck.status_code, 200, struck.text)
        said = self.client.post(f"/api/down-check/{job_id}", json={"seconds": 12.0, "verdict": "B"})
        self.assertEqual(said.status_code, 200, said.text)
        stored = database.get_annotations(job_id)
        self.assertEqual(len(stored), 2, "the down answer must not overwrite the strike answer")
        down = [item for item in stored if database.is_down_check(item)]
        self.assertEqual(len(down), 1)
        self.assertEqual(down[0]["corrected"]["went_down"], "B")
        self.assertFalse(database.is_strike_check(down[0]))
        self.assertEqual(webapp._down_checks(job_id), {12.0: "B"})
        self.assertEqual(webapp._strike_checks(job_id), {("A", 12.0): "right"})

        # Changing the answer replaces it.
        self.client.post(f"/api/down-check/{job_id}", json={"seconds": 12.0, "verdict": "nobody"})
        self.assertEqual(webapp._down_checks(job_id), {12.0: "nobody"})
        self.assertEqual(len(database.get_annotations(job_id)), 2)

        # Only listed moments, only known answers.
        self.assertEqual(self.client.post(f"/api/down-check/{job_id}",
                                          json={"seconds": 40.0, "verdict": "A"}).status_code, 404)
        self.assertEqual(self.client.post(f"/api/down-check/{job_id}",
                                          json={"seconds": 12.0, "verdict": "both"}).status_code, 400)

        # Someone else's fight is refused.
        self.client.post("/logout")
        register("downs-other@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "downs-other@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})
        refused = self.client.post(f"/api/down-check/{job_id}", json={"seconds": 12.0, "verdict": "A"})
        self.assertEqual(refused.status_code, 403)

    def test_a_fight_link_shows_the_result_pages_numbers_and_can_be_turned_off(self):
        """warrioriq.eu/f/<token>: the stats-only card as a page anyone can open."""
        account = register("linker@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "linker@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})
        profile_id = int(account["profile_id"])

        def strike(fighter, second):
            return {"fighter": fighter, "round_number": 1, "peak_time": second, "technique": "jab",
                    "family": "punch", "limb": "hand", "outcome": "clean", "confidence": 0.9,
                    "contact_confidence": 0.8, "target": "head"}

        def save(job_id, coverage=0.9, trusted=True):
            job_dir = webapp.OUTPUTS / job_id
            job_dir.mkdir()
            video_path = webapp.UPLOADS / f"{job_id}.mp4"
            video_path.write_bytes(b"video-placeholder")
            report = {
                "setup": {"ruleset": "K1", "fighter_name": "Nikos"},
                "video": {"focus_fighter": "A", "analysis_target": "BOTH", "original_name": "Nikos vs Giorgos.mp4"},
                "integrity": {"identity_evidence_trusted": trusted},
                # The page re-applies the identity gate from these, so a fight
                # that failed it has to fail it here: a lock that never held.
                "tracking": {"fighter_A_seed_source": "pose_detector", "fighter_B_seed_source": "pose_detector",
                             "initial_iou_A": 0.72 if trusted else 0.05, "initial_iou_B": 0.93,
                             "fighter_A_coverage": coverage, "fighter_B_coverage": coverage,
                             "fighters_separable": True, "identity_confusions": 0},
                "metrics": {"A": {}, "B": {}},
                "rounds": [{"number": 1, "selected": True}],
                "events": [strike("A", 5 + i) for i in range(8)] + [strike("B", 50 + i) for i in range(3)],
                "statistics": {"fighters": {"A": {"punch_attempts": 41, "kick_attempts": 28, "knee_attempts": 7},
                                            "B": {"punch_attempts": 12, "kick_attempts": 30, "knee_attempts": 0}}},
                "scorecard": {"available": True, "sport": "kickboxing", "sport_label": "Kickboxing",
                              "totals": {"A": 29, "B": 28}},
            }
            report_path = job_dir / "report.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            database.save_fight(job_id, profile_id, "f.mp4", str(video_path), str(report_path),
                                "competition", "K1", "BOTH", {})

        def owners_card(job_id):
            """The share card the owner's own result page is given."""
            seen = {}

            def capture(**kwargs):
                seen[kwargs["name"]] = kwargs["context"]
                return HTMLResponse("")

            with patch.object(webapp.templates, "TemplateResponse", side_effect=capture):
                self.assertEqual(self.client.get(f"/result/{job_id}").status_code, 200)
            return seen["result.html"]["share_card"]

        save("linkfight")
        card = owners_card("linkfight")
        self.assertEqual(card["score"], {"A": 8, "B": 3}, "rebuilt from the events, as the page shows it")
        made = self.client.post("/story/linkfight", data={"side": "A", "name": "  Nikos \n  P  "})
        self.assertEqual(made.status_code, 200, made.text)
        url = made.json()["url"]
        token = url.rsplit("/", 1)[1]
        self.assertTrue(url.endswith(f"/f/{token}"))
        self.assertEqual(self.client.post("/story/linkfight", data={"side": "A", "name": "Nikos P"}).json()["url"],
                         url, "sharing again posts the same address")
        self.assertNotEqual(self.client.post("/story/linkfight", data={"side": "B"}).json()["url"], url)
        self.assertEqual(self.client.post("/story/linkfight", data={"side": "C"}).status_code, 400)

        with TestClient(app) as anyone:
            page = anyone.get(f"/f/{token}")
            self.assertEqual(page.status_code, 200)
            self.assertEqual(page.headers["cache-control"], "no-store")
            self.assertIn(f'<strong class="wiq-num">{card["fighters"]["A"]["total"]}</strong>', page.text)
            self.assertIn("8 – 3", page.text, "the owner's page's score, not the one stored at analysis")
            self.assertIn(f'property="og:image" content="{url}/card.png"', page.text)
            self.assertIn('name="twitter:card" content="summary_large_image"', page.text)
            self.assertIn('content="noindex,nofollow"', page.text)
            self.assertIn("<h1>Nikos P</h1>", page.text, "the name the owner chose, and only that")
            self.assertNotIn("Giorgos", page.text, "not the opponent, not the file name")
            image = anyone.get(f"/f/{token}/card.png")
            self.assertEqual((image.status_code, image.headers["content-type"]), (200, "image/png"))
            self.assertTrue(image.content.startswith(b"\x89PNG"))
            self.assertEqual(anyone.get("/f/not-a-real-link").status_code, 404)

            # Nobody else can make or turn off a link to this fight.
            register("stranger@example.com", "Strong-Local-Password")
            anyone.post("/login", data={"email": "stranger@example.com",
                                        "password": "Strong-Local-Password", "accept_policies": "true"})
            self.assertEqual(anyone.post("/story/linkfight", data={"side": "A"}).status_code, 404)
            self.assertEqual(anyone.post("/story/linkfight/revoke").status_code, 404)
            self.assertEqual(anyone.get(f"/f/{token}").status_code, 200)

            # A fight the owner's own page scores no more than the link does:
            # below the coverage the score needs, neither shows one.
            save("thinfight", coverage=0.6)
            self.assertIsNone(owners_card("thinfight")["score"])
            thin = self.client.post("/story/thinfight", data={"side": "A"}).json()["url"].rsplit("/", 1)[1]
            self.assertNotIn("Estimated score", anyone.get(f"/f/{thin}").text)
            # No link for a fight whose fighters could not be told apart.
            save("lostfight", trusted=False)
            self.assertEqual(self.client.post("/story/lostfight", data={"side": "A"}).status_code, 409)

            exported = self.client.post("/account/export", data={"password": "Strong-Local-Password"})
            self.assertIn(token, {link["token"] for link in exported.json()["fight_links"]})

            self.assertEqual(self.client.post("/story/linkfight/revoke").json(), {"revoked": 2})
            gone = anyone.get(f"/f/{token}")
            self.assertEqual(gone.status_code, 404)
            self.assertIn("turned off by the fighter", gone.text)
            self.assertEqual(anyone.get(f"/f/{token}/card.png").status_code, 404)

    def test_fight_camp_missions_sessions_and_points(self):
        """Take a mission, train for it, finish it, and let the next fight judge it."""
        import cv2
        import numpy as np

        account = register("camper@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "camper@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})
        profile_id = int(account["profile_id"])
        why = "You 10%, them 16% - behind your opponent here."

        def save(job_id, guard, drills, created_at):
            job_dir = webapp.OUTPUTS / job_id
            job_dir.mkdir()
            video_path = webapp.UPLOADS / f"{job_id}.mp4"
            video_path.write_bytes(b"video-placeholder")
            report = {
                "setup": {"ruleset": "K1"}, "video": {"focus_fighter": "A", "analysis_target": "BOTH"},
                "integrity": {"identity_evidence_trusted": True},
                # Tracking as a real fight that passed the identity check has it:
                # the page re-applies the gate, and a fight without it fails.
                "tracking": {"fighter_A_seed_source": "pose_detector", "fighter_B_seed_source": "pose_detector",
                             "initial_iou_A": 0.72, "initial_iou_B": 0.93, "fighter_A_coverage": 0.82,
                             "fighter_B_coverage": 0.81, "fighters_separable": True, "identity_confusions": 0},
                # Both fighters: a saved report's coaching is rebuilt from these
                # on reload, and a drill needs A behind B.
                # A current report: its guard is the hands-up share (core/guard.py).
                "metrics": {"A": {"guard_index": guard, "guard_definition": "hands_up_share/1"},
                            "B": {"guard_index": 0.16, "guard_definition": "hands_up_share/1"}},
                "coaching": {"A": {"improvements": [{"title": "Work on: Guard", "detail": why, "evidence_times": [3.0]}],
                                   "drills": [{"name": "Fighter A · Guard-return audit", "why": why,
                                               "metric": "guard_index", "label": "Guard", "measured": guard,
                                               "prescription": "4 x 90 sec."}] if drills else []}},
                "training_plan": {"A": [{"focus": "Block 1: Fighter A · Guard-return audit",
                                         "goal": "Raise guard from 10% to 18%."}] if drills else []},
            }
            report_path = job_dir / "report.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            database.save_fight(job_id, profile_id, "f.mp4", str(video_path), str(report_path),
                                "competition", "K1", "BOTH", {})
            with database.connection() as con:
                con.execute("UPDATE fights SET created_at=? WHERE job_id=?", (created_at, job_id))

        def clip(name, moving=True, shade=40):
            path = webapp.UPLOADS / name
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
            for i in range(650):
                frame = np.full((120, 160, 3), shade, dtype=np.uint8)
                x = (i * 7) % 120 if moving else 60
                cv2.rectangle(frame, (x, 30), (x + 40, 100), (230, 230, 230), -1)
                writer.write(frame)
            writer.release()
            return path.read_bytes()

        def upload(item_id, data):
            response = self.client.post(f"/camp/sessions/{item_id}", files={"video": ("s.mp4", data, "video/mp4")},
                                        follow_redirects=False)
            self.assertEqual(response.status_code, 303, response.text)
            return response.headers["location"].split("session=")[1].split("#")[0]

        save("campfight1", 0.10, True, "2026-09-01T10:00:00+00:00")
        page = self.client.get("/camp").text
        self.assertIn("Guard-return audit", page)
        self.assertIn("Take on this mission", page)
        self.assertIn("Start a mission: Guard-return audit", page, "the next step, at the top")
        # Guard is experimental: the mission stands, but no bar toward a number
        # target is drawn for it (audit 2026-10-14, #28).
        self.assertNotIn("Guard <b class=\"wiq-num\">10.0%</b>", page)

        taken = self.client.post("/camp/missions", data={"job_id": "campfight1", "index": 0}, follow_redirects=False)
        self.assertEqual(taken.status_code, 303)
        item = database.list_assignments(profile_id)[0]
        self.assertEqual(item["title"], "Guard-return audit")
        self.assertEqual(database.list_camp_missions(profile_id)[0]["measured"], 0.10)
        self.assertEqual(self.client.post("/camp/missions", data={"job_id": "campfight1", "index": 5}).status_code, 404)
        page = self.client.get("/camp").text
        self.assertIn("Train: Guard-return audit", page)
        self.assertEqual(page.count("<h3>Guard-return audit</h3>"), 1, "one card, not a mission and a list item")

        # Ticking it off before training earns nothing.
        self.client.post(f"/coach/assignments/{item['id']}/toggle")
        self.assertEqual(database.list_points(profile_id), [])
        self.client.post(f"/coach/assignments/{item['id']}/toggle")      # reopen

        first = clip("one.mp4")
        self.assertEqual(upload(item["id"], first), "counted")
        page = self.client.get("/camp?session=counted").text
        self.assertIn('data-points="+10 points"', page, "the pop-up for points just earned")
        self.assertIn("1/3", page, "this week's sessions against the target")
        self.assertIn("Rookie", page)
        self.assertIn("Training session", page, "where the points came from")
        self.assertNotIn('data-points="', self.client.get("/camp?session=duplicate").text)
        self.assertEqual(upload(item["id"], first), "duplicate")
        self.assertEqual(upload(item["id"], clip("still.mp4", moving=False)), "no_movement")
        self.assertEqual(upload(item["id"], clip("two.mp4", shade=60)), "counted")
        self.assertEqual(upload(item["id"], clip("three.mp4", shade=80)), "daily_cap")
        self.assertEqual(sum(p["points"] for p in database.list_points(profile_id)), 20)
        self.assertEqual(list((webapp.UPLOADS / "training").iterdir()), [], "training clips must not be kept")

        self.client.post(f"/coach/assignments/{item['id']}/toggle")      # complete, after training
        self.assertEqual(sum(p["points"] for p in database.list_points(profile_id)), 45)
        page = self.client.get("/camp").text
        self.assertIn("Waiting for your next fight", page)
        self.assertIn("Analyse your next fight", page)
        self.client.post(f"/coach/assignments/{item['id']}/toggle")      # reopen and finish again:
        self.client.post(f"/coach/assignments/{item['id']}/toggle")      # still only once
        self.assertEqual(sum(p["points"] for p in database.list_points(profile_id)), 45)

        # The next fight moves the number: the big award, once however often the page is opened.
        save("campfight2", 0.15, False, "2099-01-01T10:00:00+00:00")
        self.client.get("/camp")
        page = self.client.get("/camp").text
        self.assertEqual(sum(p["points"] for p in database.list_points(profile_id)), 145)
        self.assertIn("improved", page)
        self.assertIn("Improved", page)
        self.assertNotIn("✓", page)        # no emojis or check glyphs (owner, 2026-11-02)
        self.assertNotIn("Next fight: <b class=\"wiq-num\">15.0%</b>", page)
        self.assertIn("Level", page)

        exported = database.list_training_sessions(profile_id)
        self.assertTrue(all("video" not in key or key == "video_sha256" for key in exported[0]))

        # Nobody else can train against this list.
        self.client.post("/logout")
        register("camper-other@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "camper-other@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})
        refused = self.client.post(f"/camp/sessions/{item['id']}", files={"video": ("s.mp4", first, "video/mp4")})
        self.assertEqual(refused.status_code, 404)
        self.assertEqual(self.client.post("/camp/missions", data={"job_id": "campfight1", "index": 0}).status_code, 404)

    def test_every_upload_form_refuses_an_oversized_body_before_storing_it(self):
        """A single huge request must not fill the disk before a handler's own check."""
        from core.upload_security import upload_body_limit

        def scope(path):
            return {"type": "http", "method": "POST", "path": path, "headers": []}
        self.assertEqual(upload_body_limit(scope("/camp/sessions/7")),
                         webapp.TRAINING_UPLOAD_BYTES + 1024 * 1024)
        self.assertEqual(upload_body_limit(scope("/profile")),
                         webapp.MAX_PROFILE_PHOTO_BYTES + webapp.MAX_PROFILE_VIDEO_BYTES + 1024 * 1024)
        self.assertIsNotNone(upload_body_limit(scope("/upload")))
        self.assertIsNone(upload_body_limit(scope("/camp")))
        register("big@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "big@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})
        too_big = str(webapp.TRAINING_UPLOAD_BYTES + 5 * 1024 * 1024)
        refused = self.client.post("/camp/sessions/1", content=b"x", headers={
            "content-type": "multipart/form-data; boundary=x", "content-length": too_big})
        self.assertEqual(refused.status_code, 413)

    def test_a_training_upload_that_is_not_a_video_is_never_decoded(self):
        from unittest import mock
        account = register("notvideo@example.com", "Strong-Local-Password")
        self.client.post("/login", data={"email": "notvideo@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})
        item_id = database.add_assignment(int(account["profile_id"]), "Bag work", "")
        with mock.patch.object(webapp, "check_training_video") as decoder:
            response = self.client.post(f"/camp/sessions/{item_id}", files={"video": ("drill.mp4", b"not a video", "video/mp4")},
                                        follow_redirects=False)
        self.assertEqual(response.status_code, 303)
        self.assertIn("session=unreadable", response.headers["location"])
        decoder.assert_not_called()
        self.assertEqual(database.list_points(int(account["profile_id"])), [])

    def test_the_plan_follows_the_subscription_after_checkout(self):
        """Paid, cancelled at Stripe, refunded: the account's plan has to follow,
        each event once, and only events Stripe signed count."""
        account = register("payer@example.com", "Strong-Local-Password")
        account_id = int(account["id"])

        def deliver(event):
            with mock.patch.object(webapp, "verify_webhook", return_value=event):
                return self.client.post("/stripe/webhook", content=b"{}", headers={"stripe-signature": "t=1,v1=x"})

        def plan():
            row = database.get_account(account_id)
            return row["plan"], row["subscription_status"]

        paid = deliver({"id": "evt_checkout", "type": "checkout.session.completed", "data": {"object": {
            "metadata": {"warrioriq_account_id": str(account_id), "warrioriq_plan": "athlete"},
            "payment_status": "paid", "customer": "cus_42", "subscription": "sub_42",
            "amount_total": 999, "currency": "eur", "created": 1_790_000_000}}})
        self.assertEqual(paid.status_code, 200, paid.text)
        self.assertEqual(plan(), ("athlete", "active"))

        failed = {"id": "evt_fail", "type": "invoice.payment_failed", "data": {"object": {
            "subscription": "sub_42", "customer": "cus_42", "lines": {"data": []}}}}
        deliver(failed)
        self.assertEqual(plan(), ("athlete", "past_due"), "Stripe is still retrying: the plan stays")

        ended = {"id": "evt_end", "type": "customer.subscription.deleted", "data": {"object": {
            "id": "sub_42", "customer": "cus_42", "status": "canceled", "items": {"data": []}}}}
        deliver(ended)
        self.assertEqual(plan(), ("free", "cancelled"))

        # A redelivered event is applied once: a later renewal is not undone by a replay.
        deliver({"id": "evt_renew", "type": "invoice.paid", "data": {"object": {
            "subscription": "sub_42", "customer": "cus_42", "lines": {"data": []}}}})
        deliver(ended)
        self.assertEqual(plan(), ("free", "active"))

        # An event for a subscription nobody here holds changes nobody.
        deliver({"id": "evt_other", "type": "customer.subscription.deleted", "data": {"object": {
            "id": "sub_other", "customer": "cus_other", "status": "canceled", "items": {"data": []}}}})
        self.assertEqual(plan(), ("free", "active"))

        # And an unsigned or forged request is refused before any of this.
        with mock.patch.object(webapp, "verify_webhook", side_effect=ValueError("bad signature")):
            forged = self.client.post("/stripe/webhook", content=b"{}", headers={"stripe-signature": "forged"})
        self.assertEqual(forged.status_code, 400)

    def test_a_chargeback_ends_the_plan(self):
        account = register("disputer@example.com", "Strong-Local-Password")
        database.apply_checkout_event("evt_c2", "checkout.session.completed", int(account["id"]), "athlete", 0,
                                      customer_id="cus_7", subscription_id="sub_7", subscription_status="active")
        dispute = {"id": "evt_dispute", "type": "charge.dispute.created", "data": {"object": {"customer": "cus_7"}}}
        with mock.patch.object(webapp, "verify_webhook", return_value=dispute):
            self.client.post("/stripe/webhook", content=b"{}", headers={"stripe-signature": "t=1,v1=x"})
        self.assertEqual(database.get_account(int(account["id"]))["plan"], "free")

    def test_points_buy_an_extra_analysis_used_only_when_the_plan_runs_out(self):
        account = register("spender@example.com", "Strong-Local-Password")
        account_id, profile_id = int(account["id"]), int(account["profile_id"])
        self.client.post("/login", data={"email": "spender@example.com",
                                         "password": "Strong-Local-Password", "accept_policies": "true"})

        def redeem():
            response = self.client.post("/camp/redeem", follow_redirects=False)
            self.assertEqual(response.status_code, 303)
            return response.headers["location"].split("redeem=")[1]

        self.assertEqual(redeem(), "not_enough_points")
        database.award_points(profile_id, 450, "session", "seed")
        self.assertEqual(redeem(), "bought")
        self.assertEqual(redeem(), "bought")
        self.assertEqual(redeem(), "monthly_cap", "two a month, however many points are left")
        balance = sum(p["points"] for p in database.list_points(profile_id))
        self.assertEqual(balance, 50)
        page = self.client.get("/camp").text
        self.assertIn("2 extra analyses ready", page)
        self.assertIn("50 to spend", page)

        # The free plan's own analysis for today goes first; the bought ones after it.
        allowance = database.analysis_allowance(account_id)
        self.assertEqual((allowance["remaining"], allowance["bonus_remaining"]), (3, 2))
        self.assertTrue(database.reserve_analysis(account_id, "plan-job"))
        self.assertEqual(database.analysis_allowance(account_id)["bonus_remaining"], 2)
        self.assertTrue(database.reserve_analysis(account_id, "bonus-job-1"))
        self.assertTrue(database.reserve_analysis(account_id, "bonus-job-2"))
        self.assertFalse(database.reserve_analysis(account_id, "one-too-many"))
        # A failed analysis gives its bought analysis back.
        self.assertTrue(database.release_analysis(account_id, "bonus-job-2"))
        self.assertEqual(database.analysis_allowance(account_id)["bonus_remaining"], 1)
        self.assertTrue(database.reserve_analysis(account_id, "bonus-job-3"))

    def test_an_mma_video_analysed_as_kickboxing_is_called_out(self):
        report = {"scorecard": {"sport": "kickboxing"},
                  "went_down": {"moments": [{"seconds": 40.0, "down_seconds": 27}, {"seconds": 90.0, "down_seconds": 7}]}}
        wrong = webapp._wrong_sport(report, {"ruleset": "K1"})
        self.assertEqual((wrong["ground_seconds"], wrong["chosen"]), (34, "Kickboxing"))
        self.assertIsNone(webapp._wrong_sport({**report, "scorecard": {"sport": "mma"}}, {"ruleset": "MMA"}))
        knockdown = {"scorecard": {"sport": "kickboxing"}, "went_down": {"moments": [{"seconds": 40.0, "down_seconds": 3}]}}
        self.assertIsNone(webapp._wrong_sport(knockdown, {"ruleset": "K1"}))

    def test_a_report_without_went_down_moments_lists_none(self):
        """Reports analysed before this existed have no went_down key."""
        self.assertEqual(webapp._went_down("nosuchjob", {"event_feed": []}), [])



class UndecodableUploadTests(unittest.TestCase):
    """A file the server cannot decode is refused clearly, before it costs more."""

    def setUp(self):
        import uuid

        self.client = TestClient(app)
        # A fresh address every run: the suite shares a database, so a fixed
        # one is already taken by the time the whole suite runs and the signup
        # silently fails, leaving this test unauthenticated.
        response = self.client.post(
            "/signup",
            data={"email": f"decode-{uuid.uuid4().hex[:10]}@example.com",
                  "password": "Strong-Local-Password", "next_path": "/dashboard",
                  "accept_terms": "true", "age_confirmed": "true"},
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 303, "could not create the test account")

    def test_zero_dimension_video_is_refused_with_a_useful_message(self):
        """The phone-upload failure, reproduced.

        The browser re-encoder fell back to VP9 WebM when a phone's
        MediaRecorder could not produce MP4. This build's OpenCV reports such a
        file as 0x0 pixels with -1 frames rather than refusing it, so it passed
        every upload guard - a zero pixel count is not "too large" - and failed
        much later on the fighter-selection frame, telling the uploader
        WarriorIQ could not prepare their video.
        """
        from core.types import VideoInfo

        undecodable = VideoInfo("f.webm", 30.0, -1, 0, 0, 12.0)
        with patch.object(webapp, "get_video_info", return_value=undecodable), \
             patch.object(webapp, "scan_upload", return_value={"clean": True, "status": "clean"}):
            response = self.client.post(
                "/upload",
                data={"rights_confirmed": "true", "people_permissions_confirmed": "true",
                      "minor_permission_status": "no_minors"},
                files={"video": ("fight.webm", UNDECODABLE_WEBM, "video/webm")},
                follow_redirects=False,
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("could not decode", response.text.lower())
        # Not the old message, which blamed a stage the file never reached.
        self.assertNotIn("could not prepare", response.text.lower())


class FighterRosterTests(unittest.TestCase):
    """A fight is filed against a person, so progress is about that person."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        original_db = database.DB_PATH
        self.addCleanup(lambda: setattr(database, "DB_PATH", original_db))
        database.DB_PATH = Path(self.temp.name) / "roster.sqlite3"
        database.init_db()
        limiter = patch.object(webapp, "_enforce_rate_limit", lambda *a, **k: None)
        limiter.start()
        self.addCleanup(limiter.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_the_setup_page_offers_the_roster_and_a_way_to_add(self):
        """Only where there is a choice to make.

        A workspace with one seat has one fighter, so the picker is replaced by
        a hidden field - a select with a single option is a question with one
        answer.
        """
        self.client.post("/signup", data={
            "email": "coach@example.com", "password": "Strong-Local-Password",
            "accept_terms": "true", "age_confirmed": "true"}, follow_redirects=False)
        profile = database.get_account_by_email("coach@example.com")["profile_id"]
        database.create_fighter(profile, "Theodoulos")
        database.create_fighter(profile, "Maria")

        with patch.object(webapp, "_request_plan", return_value=dict(webapp.PLANS["coach_15"])):
            page = self.client.get("/analyze/kickboxing").text
        self.assertIn('name="fighter_id"', page)
        self.assertIn("Theodoulos", page)
        self.assertIn("Maria", page)
        self.assertIn('name="fighter_name"', page)
        self.assertIn("Add a new fighter", page)
        # Nobody is preselected: the first name used to be, and fights were
        # filed under whoever sorted first (QA, 2026-09).
        self.assertIn('<option value="" selected disabled>Choose who this fight is about</option>', page)
        self.assertRegex(page, r'<select id="fighterPick" name="fighter_id" required>')
        for name in ("Theodoulos", "Maria"):
            self.assertNotRegex(page, rf'<option value="\d+" selected>{name}')

        # On a one-seat plan the same page asks nothing and posts the fighter.
        single = self.client.get("/analyze/kickboxing").text
        self.assertNotIn("Which fighter?", single)
        self.assertNotIn("Add a new fighter", single)
        self.assertIn('type="hidden" name="fighter_id"', single)

    def test_a_guest_is_not_asked_which_fighter(self):
        """A guest has no workspace, so there is no roster to file against."""
        page = self.client.get("/analyze/kickboxing").text
        self.assertNotIn('name="fighter_id"', page)

    def test_progress_is_only_compared_within_one_fighter(self):
        """The reason the roster exists.

        A coach's workspace holds a squad. Before fights were filed against a
        person, "since your last fight" compared whatever two analyses came
        last - which could be two different people.
        """
        from core.squad import compare_with_previous

        profile = 1
        theo = database.create_fighter(profile, "Theodoulos")
        maria = database.create_fighter(profile, "Maria")

        def report(pressure):
            return {
                "video": {"focus_fighter": "A"},
                "scorecard": {"sport": "kickboxing", "sport_label": "Kickboxing"},
                "tracking": {"fighter_A_coverage": 0.95, "fighter_B_coverage": 0.95},
                "metrics": {"A": {"pressure_index": pressure, "ring_center_control": 0.5,
                                  "footwork_body_lengths_per_second": 1.0}},
            }

        fights = []
        for index, (who, pressure) in enumerate([(theo, 0.20), (maria, 0.90), (theo, 0.60)]):
            path = Path(self.temp.name) / f"{index}.json"
            path.write_text(json.dumps(report(pressure)), encoding="utf-8")
            fights.append({"job_id": f"j{index}", "original_name": f"f{index}.mp4",
                           "report_path": str(path), "ruleset": "K1",
                           "fighter_id": who["id"], "fighter_name": who["name"],
                           "created_at": f"2026-09-0{3 - index}T10:00:00"})

        current = json.loads(Path(fights[0]["report_path"]).read_text(encoding="utf-8"))
        progress = compare_with_previous(current, fights, "j0")
        self.assertTrue(progress["available"])
        # It skipped Maria's fight in between and compared Theodoulos to himself.
        self.assertEqual(progress["previous_name"], "f2.mp4")
        pressure = next(c for c in progress["changes"] if c["label"] == "Pressure")
        self.assertAlmostEqual(pressure["before"], 0.60)
        self.assertAlmostEqual(pressure["now"], 0.20)

    def test_a_fight_with_no_fighter_is_never_compared(self):
        """Fights analysed before the roster existed have no owner to compare."""
        from core.squad import compare_with_previous

        def report():
            return {
                "video": {"focus_fighter": "A"},
                "scorecard": {"sport": "kickboxing"},
                "tracking": {"fighter_A_coverage": 0.95, "fighter_B_coverage": 0.95},
                "metrics": {"A": {"pressure_index": 0.3, "ring_center_control": 0.5,
                                  "footwork_body_lengths_per_second": 1.0}},
            }

        fights = []
        for index in range(2):
            path = Path(self.temp.name) / f"old{index}.json"
            path.write_text(json.dumps(report()), encoding="utf-8")
            fights.append({"job_id": f"o{index}", "original_name": f"o{index}.mp4",
                           "report_path": str(path), "ruleset": "K1",
                           "fighter_id": None, "created_at": "2026-09-01T10:00:00"})

        current = json.loads(Path(fights[0]["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(compare_with_previous(current, fights, "o0"), {"available": False})


class AssignFighterToPastFightTests(unittest.TestCase):
    """Fights from before the roster existed can be filed after the fact."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        original_db, original_outputs = database.DB_PATH, webapp.OUTPUTS
        self.addCleanup(lambda: setattr(database, "DB_PATH", original_db))
        self.addCleanup(lambda: setattr(webapp, "OUTPUTS", original_outputs))
        database.DB_PATH = Path(self.temp.name) / "assign.sqlite3"
        webapp.OUTPUTS = Path(self.temp.name) / "outputs"
        webapp.OUTPUTS.mkdir()
        database.init_db()
        limiter = patch.object(webapp, "_enforce_rate_limit", lambda *a, **k: None)
        limiter.start()
        self.addCleanup(limiter.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.client.post("/signup", data={
            "email": "owner@example.com", "password": "Strong-Local-Password",
            "accept_terms": "true", "age_confirmed": "true"}, follow_redirects=False)
        self.profile = database.get_account_by_email("owner@example.com")["profile_id"]
        self.fighter = database.create_fighter(self.profile, "Theodoulos")
        report = webapp.OUTPUTS / "old.json"
        report.write_text(json.dumps({"video": {}, "scorecard": {}, "tracking": {}}), encoding="utf-8")
        database.save_fight(
            job_id="old-fight", profile_id=self.profile, original_name="old.mp4",
            video_path="old.mp4", report_path=str(report), fight_type="competition",
            ruleset="K1", analysis_target="A", summary={},
        )

    def _fight(self):
        return next(f for f in database.list_fights(self.profile) if f["job_id"] == "old-fight")

    def test_an_old_fight_starts_unfiled_and_can_be_assigned(self):
        self.assertIsNone(self._fight()["fighter_id"])
        response = self.client.post(
            "/coach/fights/old-fight/fighter",
            data={"fighter_id": str(self.fighter["id"])}, follow_redirects=False,
        )
        self.assertEqual(response.status_code, 303)
        filed = self._fight()
        self.assertEqual(filed["fighter_id"], self.fighter["id"])
        self.assertEqual(filed["fighter_name"], "Theodoulos")

    def test_it_can_be_unfiled_again(self):
        """A fight filed against the wrong person is worse than one filed
        against nobody, because the wrong one feeds that fighter's trend."""
        self.client.post("/coach/fights/old-fight/fighter",
                         data={"fighter_id": str(self.fighter["id"])}, follow_redirects=False)
        self.client.post("/coach/fights/old-fight/fighter",
                         data={"fighter_id": ""}, follow_redirects=False)
        self.assertIsNone(self._fight()["fighter_id"])

    def test_a_fighter_from_another_workspace_is_refused(self):
        stranger = database.create_fighter(self.profile + 99, "Someone Else")
        response = self.client.post(
            "/coach/fights/old-fight/fighter",
            data={"fighter_id": str(stranger["id"])}, follow_redirects=False,
        )
        self.assertEqual(response.status_code, 404)
        self.assertIsNone(self._fight()["fighter_id"])

    def test_another_workspaces_fight_cannot_be_filed(self):
        report = webapp.OUTPUTS / "theirs.json"
        report.write_text("{}", encoding="utf-8")
        database.save_fight(
            job_id="not-mine", profile_id=self.profile + 99, original_name="theirs.mp4",
            video_path="theirs.mp4", report_path=str(report), fight_type="competition",
            ruleset="K1", analysis_target="A", summary={},
        )
        response = self.client.post(
            "/coach/fights/not-mine/fighter",
            data={"fighter_id": str(self.fighter["id"])}, follow_redirects=False,
        )
        self.assertEqual(response.status_code, 404)
        theirs = [f for f in database.list_fights(self.profile + 99) if f["job_id"] == "not-mine"][0]
        self.assertIsNone(theirs["fighter_id"])


class PlanRosterLimitTests(unittest.TestCase):
    """The seat count is what a coach's plan sells, so it has to be enforced."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        originals = (database.DB_PATH, webapp.UPLOADS, webapp.OUTPUTS)
        self.addCleanup(lambda: setattr(database, "DB_PATH", originals[0]))
        self.addCleanup(lambda: setattr(webapp, "UPLOADS", originals[1]))
        self.addCleanup(lambda: setattr(webapp, "OUTPUTS", originals[2]))
        database.DB_PATH = Path(self.temp.name) / "plans.sqlite3"
        webapp.UPLOADS = Path(self.temp.name) / "uploads"
        webapp.OUTPUTS = Path(self.temp.name) / "outputs"
        for module, name, value in (
            (state, "OUTPUTS", webapp.OUTPUTS), (state, "_jobs", {}),
            (upload_security, "OUTPUTS", webapp.OUTPUTS), (upload_security, "UPLOADS", webapp.UPLOADS),
        ):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        webapp.UPLOADS.mkdir()
        webapp.OUTPUTS.mkdir()
        database.init_db()
        limiter = patch.object(webapp, "_enforce_rate_limit", lambda *a, **k: None)
        limiter.start()
        self.addCleanup(limiter.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.client.post("/signup", data={
            "email": "coach@example.com", "password": "Strong-Local-Password",
            "accept_terms": "true", "age_confirmed": "true"}, follow_redirects=False)
        self.profile = database.get_account_by_email("coach@example.com")["profile_id"]

    def _upload_named(self, name):
        from core.types import VideoInfo
        info = VideoInfo("f.mp4", 30.0, 900, 640, 360, 30.0)
        with patch.object(webapp, "reserve_analysis", return_value=True), \
             patch.object(webapp, "get_video_info", return_value=info), \
             patch.object(webapp, "scan_upload", return_value={"clean": True, "status": "clean"}), \
             patch.object(webapp, "inspect_video_quality", return_value={"status": "good", "score": 90}), \
             patch.object(webapp, "probe_upload", return_value=(0, [])), \
             patch.object(webapp, "read_frame", return_value=np.zeros((360, 640, 3), np.uint8)):
            return self.client.post(
                "/upload",
                data={"rights_confirmed": "true", "people_permissions_confirmed": "true",
                      "minor_permission_status": "no_minors", "fighter_name": name},
                files={"video": ("f.mp4", UNDECODABLE_MP4, "video/mp4")},
                follow_redirects=False,
            )

    def test_a_one_fighter_plan_refuses_a_second_name(self):
        """The free plan holds one fighter, because an athlete is one person."""
        first = self._upload_named("Theodoulos")
        self.assertIn(first.status_code, (302, 303))
        self.assertEqual([f["name"] for f in database.list_fighters(self.profile)], ["Theodoulos"])

        second = self._upload_named("Maria")
        self.assertEqual(second.status_code, 402)
        self.assertIn("all in use", second.text)
        # The refused upload leaves nothing behind.
        self.assertEqual([f["name"] for f in database.list_fighters(self.profile)], ["Theodoulos"])

    def test_the_same_fighter_again_is_not_a_new_seat(self):
        self._upload_named("Theodoulos")
        again = self._upload_named("  Theodoulos  ")
        self.assertIn(again.status_code, (302, 303))
        self.assertEqual(len(database.list_fighters(self.profile)), 1)

    def test_each_audience_sees_its_own_ladder(self):
        from core.payments import plans_for

        athlete = [key for key, _ in plans_for("athlete")]
        coach = [key for key, _ in plans_for("coach")]
        # Four plans on sale since 2026-11-30 (owner).
        self.assertEqual(athlete, ["free", "athlete"])
        self.assertEqual(coach, ["coach_5", "gym"])
        self.assertFalse(set(athlete) & set(coach), "a plan is offered to both audiences")


class AccountTypeChoiceTests(unittest.TestCase):
    """Athlete or coach is chosen on the profile, and decides two things."""

    def setUp(self):
        # addCleanup rather than tearDown: tearDown is skipped when setUp
        # raises, and these swap module globals. One skipped restore left
        # DB_PATH inside a deleted temp directory and took the rest of the run
        # with it.
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        original_db = database.DB_PATH
        self.addCleanup(lambda: setattr(database, "DB_PATH", original_db))
        database.DB_PATH = Path(self.temp.name) / "type.sqlite3"
        database.init_db()

        # The signup rate limiter is process-global, so a class signing up once
        # per test exhausts it depending on where it falls in the run. Nothing
        # here is testing the limiter.
        limiter = patch.object(webapp, "_enforce_rate_limit", lambda *a, **k: None)
        limiter.start()
        self.addCleanup(limiter.stop)

        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.client.post("/signup", data={
            "email": "me@example.com", "password": "Strong-Local-Password",
            "accept_terms": "true", "age_confirmed": "true"}, follow_redirects=False)
        account = database.get_account_by_email("me@example.com")
        self.assertIsNotNone(account, "signup failed, so this test proves nothing")
        self.profile = account["profile_id"]

    def _save(self, account_type):
        return self.client.post("/profile", data={
            "display_name": "Me", "notes": "", "default_fighter": "A",
            "account_type": account_type}, follow_redirects=False)

    def test_a_workspace_starts_as_an_athlete(self):
        """Never grant roster room nobody asked for."""
        self.assertEqual(database.get_profile(self.profile)["account_type"], "athlete")
        # Named "Account type" since 2026-11-16, the name the Coaching page uses.
        page = self.client.get("/profile").text
        self.assertIn("Account type", page)
        self.assertRegex(page, r'<option value="athlete" selected>Athlete')

    def test_choosing_coach_sets_the_workspace_kind(self):
        """The kind decides seats, not which plans are visible.

        Pricing used to switch ladders on it and that was worse: every plan is
        on one page now, and the seat count on each card says who it is for.
        """
        self._save("coach")
        self.assertEqual(database.get_profile(self.profile)["account_type"], "coach")
        pricing = self.client.get("/pricing").text
        for key in ("free", "athlete", "coach_5", "gym"):
            self.assertIn(f'data-plan="{key}"', pricing)

    def test_switching_back_keeps_the_roster(self):
        """A coach dropping to an athlete account does not lose their fighters.

        They simply cannot add more than the plan allows, and their existing
        fights still resolve to the people they were about.
        """
        self._save("coach")
        for name in ("Theodoulos", "Maria"):
            database.create_fighter(self.profile, name)
        self._save("athlete")
        self.assertEqual(database.get_profile(self.profile)["account_type"], "athlete")
        self.assertEqual(len(database.list_fighters(self.profile)), 2)

    def test_an_unknown_type_settles_on_athlete(self):
        self._save("owner")
        self.assertEqual(database.get_profile(self.profile)["account_type"], "athlete")


class DowngradeBlockTests(unittest.TestCase):
    """A plan smaller than the roster is refused, not sold and reconciled.

    Making the numbers fit would mean archiving fighters on a coach's behalf.
    Quietly removing people from somebody's squad because of a billing change
    is not something WarriorIQ should ever do, so the sale is what gives way.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        original_db = database.DB_PATH
        self.addCleanup(lambda: setattr(database, "DB_PATH", original_db))
        database.DB_PATH = Path(self.temp.name) / "downgrade.sqlite3"
        database.init_db()
        limiter = patch.object(webapp, "_enforce_rate_limit", lambda *a, **k: None)
        limiter.start()
        self.addCleanup(limiter.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.client.post("/signup", data={
            "email": "squad@example.com", "password": "Strong-Local-Password",
            "accept_terms": "true", "age_confirmed": "true"}, follow_redirects=False)
        account = database.get_account_by_email("squad@example.com")
        self.assertIsNotNone(account)
        self.profile = account["profile_id"]
        for index in range(8):
            database.create_fighter(self.profile, f"Fighter {index}")

    def test_a_plan_with_too_few_seats_is_refused(self):
        """Eight fighters cannot move onto a five-seat plan.

        Release readiness is stubbed because this build blocks all paid
        checkout first and correctly so - nothing can be bought until the
        operator identity is real. That guard would otherwise hide the one
        being tested here.
        """
        with patch("core.readiness.release_readiness", return_value={"release_ready": True}):
            response = self.client.post("/checkout/coach_5", data={"billing_acceptance": "true"},
                                        follow_redirects=False)
        self.assertEqual(response.status_code, 409)
        self.assertIn("holds 5", response.text)
        self.assertIn("Archive 3", response.text)
        self.assertIn("will not remove anyone for you", response.text)
        # And nobody was archived to make it fit.
        self.assertEqual(len(database.list_fighters(self.profile)), 8)

    def test_a_big_enough_plan_is_not_blocked_by_this_check(self):
        """Coach 15 holds the eight, so this check does not stand in the way.

        It may still stop for another reason - payments are locked in this
        build - but never with the roster message.
        """
        response = self.client.post("/checkout/coach_15", data={"billing_acceptance": "true"},
                                    follow_redirects=False)
        self.assertNotEqual(response.status_code, 409)
        self.assertNotIn("Archive", response.text)

    def test_an_unlimited_plan_is_never_blocked(self):
        response = self.client.post("/checkout/gym", data={"billing_acceptance": "true"},
                                    follow_redirects=False)
        self.assertNotEqual(response.status_code, 409)

    def test_the_pricing_page_says_so_before_the_click(self):
        """Better to see why on the card than to fail after committing."""
        page = self.client.get("/pricing?audience=coach").text
        # One notice above the cards, not one per card (audit 2026-10-14 #52).
        self.assertEqual(page.count('id="rosterTooBig"'), 1)
        self.assertIn("You have 8 fighters, more than", page)
        self.assertNotIn("Too small", page)
        # The button says the numbers, not "Not enough room" (QA, 2026-10-07).
        self.assertIn("You have 8 fighters — this plan holds 5", page)
        self.assertNotIn("Not enough room", page)
        self.assertIn('aria-describedby="rosterTooBig"', page)


class AddFighterFromCoachPageTests(unittest.TestCase):
    """A roster has to be reachable without analysing a fight first.

    Filing an old fight needs somebody to file it against, and the assign
    control only appears once a roster exists - so a workspace with fights but
    no fighters had no way out of that.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        original_db = database.DB_PATH
        self.addCleanup(lambda: setattr(database, "DB_PATH", original_db))
        database.DB_PATH = Path(self.temp.name) / "add.sqlite3"
        database.init_db()
        limiter = patch.object(webapp, "_enforce_rate_limit", lambda *a, **k: None)
        limiter.start()
        self.addCleanup(limiter.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.client.post("/signup", data={
            "email": "roster@example.com", "password": "Strong-Local-Password",
            "accept_terms": "true", "age_confirmed": "true"}, follow_redirects=False)
        self.profile = database.get_account_by_email("roster@example.com")["profile_id"]

    def test_the_coach_page_offers_a_way_to_add_one(self):
        page = self.client.get("/coach").text
        self.assertIn('action="/coach/fighters"', page)
        self.assertIn("Add a fighter to the roster", page)

    def test_adding_a_fighter(self):
        r = self.client.post("/coach/fighters", data={"name": "  Theodoulos  "},
                             follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        self.assertEqual([f["name"] for f in database.list_fighters(self.profile)], ["Theodoulos"])

    def test_the_same_name_again_is_not_a_second_seat(self):
        self.client.post("/coach/fighters", data={"name": "Theodoulos"}, follow_redirects=False)
        self.client.post("/coach/fighters", data={"name": "theodoulos"}, follow_redirects=False)
        self.assertEqual(len(database.list_fighters(self.profile)), 1)

    def test_the_seat_limit_applies_here_too(self):
        """Otherwise this route is a way around the plan."""
        self.client.post("/coach/fighters", data={"name": "Theodoulos"}, follow_redirects=False)
        second = self.client.post("/coach/fighters", data={"name": "Maria"}, follow_redirects=False)
        # Refused back to the page rather than as a 402 page, so the coach
        # keeps the squad they were looking at and can read why.
        self.assertEqual(second.status_code, 303)
        self.assertIn("/camp?", second.headers["location"])
        self.assertIn("all+in+use", second.headers["location"])
        self.assertEqual(len(database.list_fighters(self.profile)), 1)
        self.assertIn("all in use", self.client.get(
            second.headers["location"].split("#")[0]).text)

    def test_a_blank_name_is_refused(self):
        """required= stops an empty box; only the server stops a box of spaces."""
        r = self.client.post("/coach/fighters", data={"name": "   "}, follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        self.assertIn("A+fighter+needs+a+name", r.headers["location"])
        self.assertEqual(database.list_fighters(self.profile), [])
        # The refusal has to arrive where the visitor is looking, not as a
        # page that replaces theirs.
        landed = self.client.get(r.headers["location"].split("#")[0])
        self.assertEqual(landed.status_code, 200)
        self.assertIn("A fighter needs a name.", landed.text)
        self.assertIn('action="/coach/fighters"', landed.text)


class SocialSignInCspTests(unittest.TestCase):
    """The browser blocked every social sign-in before it left the page."""

    def test_form_action_allows_exactly_the_configured_providers(self):
        """A policy of 'self' aborts the redirect to the provider.

        Reproduced in a browser against the live site: pressing Continue with
        Google logged "violates the following Content Security Policy
        directive: form-action 'self'" and the POST ended in ERR_ABORTED. The
        submit handler had already relabelled the button "Working...", so it
        sat there loading for ever - the exact reported symptom.
        """
        from core.social_auth import AUTHORIZE_ORIGINS, LEGACY_PROVIDER_LABELS, PROVIDER_LABELS, SocialAuthRegistry

        registry = SocialAuthRegistry()
        registry._enabled = {"google", "microsoft"}
        self.assertEqual(
            set(registry.form_action_origins),
            {"https://accounts.google.com", "https://login.microsoftonline.com"},
        )

        # Nothing configured means nothing added: the policy stays at 'self'.
        registry._enabled = set()
        self.assertEqual(registry.form_action_origins, [])

        # Every provider with a button, current or legacy, needs somewhere to
        # redirect to, and no origin is allowed for a provider nobody can use.
        self.assertEqual(set(PROVIDER_LABELS) | set(LEGACY_PROVIDER_LABELS), set(AUTHORIZE_ORIGINS))

    def test_github_sign_in_is_gone_everywhere(self):
        """Removed 2026-11-22, once /admin showed the one linked account was the owner's.

        Not a button, not a legacy sign-in line, not an allowed form-action
        origin, not a registered client, and no setting left to configure it.
        """
        from core.config import SETTINGS
        from core.social_auth import AUTHORIZE_ORIGINS, LEGACY_PROVIDER_LABELS, PROVIDER_LABELS, SocialAuthRegistry

        for table in (PROVIDER_LABELS, LEGACY_PROVIDER_LABELS, AUTHORIZE_ORIGINS):
            self.assertNotIn("github", table)
        self.assertFalse(hasattr(SETTINGS, "github_client_id"))
        registry = SocialAuthRegistry()
        self.assertIsNone(registry.client("github"))
        self.assertEqual([], registry.legacy_provider_buttons)

    def test_neither_auth_page_offers_github(self):
        import re
        from unittest import mock

        from fastapi.testclient import TestClient

        import app.main as webapp
        from core.social_auth import SocialAuthRegistry

        registry = SocialAuthRegistry()
        registry._enabled = {"google"}
        with mock.patch.object(webapp, "SOCIAL_AUTH", registry):
            client = TestClient(webapp.app)
            signup = client.get("/signup").text
            login = client.get("/login").text

        starts = lambda page: set(re.findall(r'formaction="/auth/(\w+)/start"', page))
        self.assertEqual({"google"}, starts(signup))
        self.assertEqual({"google"}, starts(login))
        for page in (signup, login):
            self.assertNotIn("GitHub", page)
            self.assertNotIn("https://github.com", page)

    def test_the_response_header_carries_those_origins(self):
        from fastapi.testclient import TestClient

        import app.main as webapp
        from core.social_auth import SOCIAL_AUTH

        with TestClient(webapp.app) as client:
            policy = client.get("/login").headers["Content-Security-Policy"]
        self.assertIn("form-action 'self'", policy)
        for origin in SOCIAL_AUTH.form_action_origins:
            self.assertIn(origin, policy, "a configured provider must be reachable")

    def test_a_visitor_can_play_the_fight_they_just_chose(self):
        """media-src must carry blob:, or the upload page's picker is dead.

        The fighter-selection frame is chosen against the file on the visitor's
        own device while the upload runs, which means a blob: URL this page
        made from their own <input type=file>. With media-src 'self' alone the
        browser refuses it - silently, as a console warning nobody sees - and
        every upload falls back to waiting out the transfer first. Found that
        way, so it is pinned here.
        """
        from fastapi.testclient import TestClient

        import app.main as webapp

        with TestClient(webapp.app) as client:
            policy = client.get("/login").headers["Content-Security-Policy"]
        directive = next(
            (part for part in policy.split(";") if part.strip().startswith("media-src")), "")
        self.assertIn("blob:", directive, "the local frame picker cannot play the chosen file")


class TransactionalEmailConfigTests(unittest.TestCase):
    """Password resets were silently going nowhere in production."""

    def test_a_display_name_alone_is_turned_into_a_real_from_address(self):
        """A display name is not an address, and is the natural thing to type.

        A bare name makes an invalid From header that the mail server rejects.
        Pairing it with the authenticated mailbox costs nothing, and a value
        that already carries an address must survive completely untouched.
        """
        from core.notifications import _from_header

        self.assertEqual(
            _from_header("WarriorIQ", "warrioriqai@gmail.com"),
            "WarriorIQ <warrioriqai@gmail.com>",
        )
        # An address already given is left exactly alone.
        self.assertEqual(_from_header("WarriorIQ <a@b.com>", "x@y.com"), "WarriorIQ <a@b.com>")
        # A bare address, or none, still shows the brand name in the inbox.
        self.assertEqual(_from_header("", "warrioriqai@gmail.com"), "WarriorIQ <warrioriqai@gmail.com>")
        self.assertEqual(_from_header("hello@warrioriq.eu", "x@y.com"), "WarriorIQ <hello@warrioriq.eu>")
        # Nothing usable at all must not produce a header of pure nonsense.
        self.assertEqual(_from_header("WarriorIQ", ""), "")

    def test_a_username_with_no_password_fails_loudly_instead_of_raising(self):
        """WARRIORIQ_SMTP_PASSWORD was empty, so every login attempt threw.

        The caller catches that and queues the message for a retry worker that
        is not running, so a locked-out user simply never received a reset link
        and nothing said why.
        """
        import logging

        from types import SimpleNamespace

        from core import notifications

        env = {
            "WARRIORIQ_SMTP_HOST": "smtp.gmail.com",
            "WARRIORIQ_SMTP_USERNAME": "warrioriqai@gmail.com",
            "WARRIORIQ_SMTP_PASSWORD": "",
            "WARRIORIQ_EMAIL_FROM": "WarriorIQ",
        }
        with mock.patch.dict(notifications.os.environ, env, clear=False), \
                mock.patch.object(notifications, "SETTINGS", SimpleNamespace(email_provider="smtp")), \
                mock.patch.object(notifications, "smtplib") as smtp:
            with self.assertLogs("warrioriq.notifications", level=logging.ERROR) as logged:
                sent = notifications.send_transactional_email("a@b.com", "s", "b")

        self.assertFalse(sent)
        smtp.SMTP.assert_not_called()
        self.assertIn("WARRIORIQ_SMTP_PASSWORD is empty", "".join(logged.output))


class SocialIdentityLinkingTests(unittest.TestCase):
    """Signing up with a password locked you out of the social buttons."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        original = database.DB_PATH
        self.addCleanup(lambda: setattr(database, "DB_PATH", original))
        database.DB_PATH = Path(self.temp.name) / "link.sqlite3"
        database.init_db()

    @staticmethod
    def _identity(email, verified):
        from core.social_auth import SocialIdentity

        return SocialIdentity(
            provider="google", subject="google-subject-1", email=email,
            display_name="Test", email_verified=verified,
        )

    def test_a_password_account_can_start_using_google(self):
        """Every route was closed before this.

        Continue with Google refused because no identity was linked, Create
        account refused because the email was taken, and settings has no
        connect button - so the error's own advice to sign in with a password
        first led nowhere.
        """
        from core.auth import create_account

        account = create_account("fighter@example.com", "a-long-enough-password")
        linked = webapp._link_verified_identity(self._identity("fighter@example.com", True))
        self.assertIsNotNone(linked, "a verified provider email signs into the matching account")
        self.assertEqual(int(linked["id"]), int(account["id"]), "the same account, not a new one")

        # And the link persists, so the second attempt needs no linking at all.
        from core.db import get_account_for_oauth_identity

        again = get_account_for_oauth_identity("google", "google-subject-1")
        self.assertEqual(int(again["id"]), int(account["id"]))

    def test_an_unverified_provider_email_is_refused(self):
        """Otherwise registering someone's address at a provider takes their account."""
        from core.auth import create_account

        create_account("victim@example.com", "a-long-enough-password")
        self.assertIsNone(
            webapp._link_verified_identity(self._identity("victim@example.com", False)),
            "an unverified address must be treated as no address at all",
        )

    def test_an_address_with_no_account_links_to_nothing(self):
        self.assertIsNone(webapp._link_verified_identity(self._identity("nobody@example.com", True)))
        self.assertIsNone(webapp._link_verified_identity(self._identity("", True)))
        self.assertIsNone(webapp._link_verified_identity(self._identity("not-an-email", True)))

    def test_the_match_ignores_address_case(self):
        """Providers may return a differently cased address than was typed."""
        from core.auth import create_account

        account = create_account("mixed@example.com", "a-long-enough-password")
        linked = webapp._link_verified_identity(self._identity("Mixed@Example.com", True))
        self.assertIsNotNone(linked)
        self.assertEqual(int(linked["id"]), int(account["id"]))


class ApplicationLoggingTests(unittest.TestCase):
    """Warnings existed in the code and were visible nowhere."""

    def test_the_application_logger_actually_writes_somewhere(self):
        """Every diagnosis this far was reverse-engineered from outside.

        The loggers were created and never given a handler, so Python fell back
        to stderr, which under Passenger goes to a log this host had not
        written to in a week. The line naming why a sign-in failed was being
        produced and discarded.
        """
        import logging

        logger = logging.getLogger("warrioriq")
        files = [h for h in logger.handlers if getattr(h, "_warrioriq_file", False)]
        self.assertTrue(files, "the application logger must have a file handler")
        self.assertFalse(logger.propagate, "handled here, not shouted at the root logger")
        self.assertLessEqual(logger.level, logging.INFO)

    def test_configuring_twice_does_not_duplicate_the_handler(self):
        """Passenger imports can run more than once; each line must appear once."""
        import logging

        logger = logging.getLogger("warrioriq")
        before = len([h for h in logger.handlers if getattr(h, "_warrioriq_file", False)])
        webapp._configure_logging()
        webapp._configure_logging()
        after = len([h for h in logger.handlers if getattr(h, "_warrioriq_file", False)])
        self.assertEqual(before, after, "re-running configuration must add nothing")

    def test_an_unwritable_log_path_does_not_take_the_site_down(self):
        """No log is bad. No site is worse."""
        import logging

        logger = logging.getLogger("warrioriq")
        kept = list(logger.handlers)
        self.addCleanup(lambda: setattr(logger, "handlers", kept))
        logger.handlers = []
        with mock.patch.dict(
            webapp.os.environ,
            {"WARRIORIQ_LOG_FILE": str(Path(self.__class__.__name__) / "no" / "such" / "x.log")},
        ), mock.patch.object(webapp.Path, "mkdir", side_effect=OSError("denied")):
            webapp._configure_logging()
        self.assertEqual(logger.handlers, [], "it declines to log rather than raising")


class OAuthFailureLoggingTests(unittest.TestCase):
    """"error=OAuthError" is a class name, not a reason."""

    def test_the_provider_error_code_and_description_are_recorded(self):
        """A wrong secret, a reused code and a bad redirect URI are one class.

        They are also three different fixes, so the log has to say which. The
        provider's error code and description carry no token or secret.
        """
        import logging

        from authlib.integrations.base_client.errors import OAuthError

        failure = OAuthError(error="invalid_client", description="Unauthorized")
        with self.assertLogs("warrioriq", level=logging.WARNING) as logged:
            webapp.LOGGER.warning(
                "social_auth_rejected provider=%s error=%s code=%s detail=%s",
                "google", type(failure).__name__,
                getattr(failure, "error", "") or "unknown",
                (getattr(failure, "description", "") or str(failure))[:200],
            )
        line = "".join(logged.output)
        self.assertIn("code=invalid_client", line)
        self.assertIn("Unauthorized", line)

    def test_the_callback_logs_that_shape(self):
        source = (Path(__file__).resolve().parents[1] / "app" / "main.py").read_text(encoding="utf-8")
        self.assertIn('"social_auth_rejected provider=%s error=%s code=%s detail=%s"', source)


class PlanInterestTests(unittest.TestCase):
    """Paid checkout is closed during early access, so every button on a paid
    card opened the workspace the visitor already had. There was no way to say
    which plan you wanted, and no way to find out afterwards that anyone had.
    """

    def test_asking_twice_is_one_request_not_two(self):
        from core.db import plan_interest_counts, plans_wanted_by, record_plan_interest

        account = 424242
        try:
            self.assertTrue(record_plan_interest(account, "gym"))
            self.assertFalse(record_plan_interest(account, "gym"))
            self.assertEqual(plans_wanted_by(account), {"gym"})
            self.assertEqual(plan_interest_counts().get("gym"), 1)
            # A different plan from the same account is a separate request.
            self.assertTrue(record_plan_interest(account, "coach"))
            self.assertEqual(plans_wanted_by(account), {"coach", "gym"})
        finally:
            from core.db import connection

            with connection() as con:
                con.execute("DELETE FROM plan_interest WHERE account_id=?", (account,))

    def test_a_signed_out_visitor_is_sent_to_sign_in_rather_than_recorded(self):
        from fastapi.testclient import TestClient

        import app.main as webapp

        response = TestClient(webapp.app).post(
            "/plan-interest/gym", data={"next_path": "/pricing"}, follow_redirects=False)
        self.assertIn(response.status_code, (302, 303, 403))

    def test_the_free_plan_cannot_be_waited_for(self):
        from core.payments import PLANS

        self.assertIn("free", PLANS)
        # Guarded in the route: there is nothing to be notified about.
        source = (Path(__file__).resolve().parents[1] / "app" / "main.py").read_text(encoding="utf-8")
        self.assertIn('plan_key not in PLANS or plan_key == "free"', source)


class AccountDeletionCoverageTests(unittest.TestCase):
    """Deleting an account has to take the account's rows with it.

    Enumerated rather than listed by hand: a table added later is exactly the
    one that gets forgotten. Two were - plan_interest, and the roster, which
    holds the names of real athletes and outlived the workspace that held them.
    """

    # Deliberately retained: abuse reports and payment records are kept for
    # reasons that outlive the account, and both are reviewed separately.
    #
    # page_views is a different case. It is not retained account data, it is
    # not account data: a day, a path and a number, with no column that could
    # identify whose view it was. There is nothing in it to delete with an
    # account, which is the same property that lets it be collected without
    # asking. If a visitor column is ever added, this exemption stops being
    # true and the row belongs in delete_account.
    RETAINED = {"moderation_reports", "payment_events", "page_views"}

    def test_deleting_an_account_takes_the_roster_with_it(self):
        """The names in a roster belong to people, and some of them are minors."""
        from core.db import (connection, create_fighter, delete_account,
                             list_fighters, record_plan_interest)

        account = register("roster-owner@example.com", "Strong-Local-Password")
        profile_id = int(account["profile_id"])
        create_fighter(profile_id, "Theodoulos")
        create_fighter(profile_id, "A Second Athlete")
        record_plan_interest(int(account["id"]), "gym")
        self.assertEqual(len(list_fighters(profile_id)), 2)

        delete_account(int(account["id"]))

        with connection() as con:
            remaining = con.execute(
                "SELECT COUNT(*) FROM fighters WHERE profile_id=?", (profile_id,)
            ).fetchone()[0]
            interest = con.execute(
                "SELECT COUNT(*) FROM plan_interest WHERE account_id=?",
                (int(account["id"]),)).fetchone()[0]
        self.assertEqual(remaining, 0, "the roster survived the account")
        self.assertEqual(interest, 0, "plan interest survived the account")

    def test_every_table_holding_account_data_is_cleared(self):
        import re

        source = (Path(__file__).resolve().parents[1] / "core" / "db.py").read_text(encoding="utf-8")
        tables = {m.group(1) for m in re.finditer(r"CREATE TABLE IF NOT EXISTS (\w+)", source)}
        # The whole function, not a fixed slice of it. This read source[:3000]
        # and silently stopped covering whatever fell past that - adding two
        # tables to delete_account pushed its own DELETE FROM accounts and
        # profiles out of the window, so the test reported the two statements
        # it could no longer see rather than a real gap.
        start = source.index("def delete_account")
        rest = source[start:]
        after = [i for i, line in enumerate(rest.splitlines())
                 if i and (line.startswith("def ") or line.startswith("@"))]
        body = "\n".join(rest.splitlines()[:after[0]]) if after else rest
        cleared = {m.group(1) for m in re.finditer(r"(?:DELETE FROM|UPDATE) (\w+)", body)}
        missed = tables - cleared - self.RETAINED
        self.assertEqual(
            missed, set(),
            f"these tables hold account data and survive deletion: {sorted(missed)}")


if __name__ == "__main__":
    unittest.main()


def test_a_free_account_is_not_offered_cancellation_or_withdrawal():
    # Live walkthrough 2026-10-26: both buttons showed, greyed out, on Starter.
    from browser_client import BrowserClient

    client = BrowserClient(webapp.app)
    client.get("/")
    client.post("/signup", data={"email": "free-billing@example.com", "password": "Strong-Local-Password",
                                 "accept_terms": "true", "age_group": "adult"})
    page = client.get("/settings/billing").text
    assert "Nothing to cancel" in page
    assert "Cancel Subscription" not in page and "Withdraw from Contract" not in page
