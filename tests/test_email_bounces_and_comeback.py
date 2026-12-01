"""Emails that did not arrive, emails that bring people back, and how they look
(owner, 2026-12-01)."""

from __future__ import annotations

import dataclasses
import smtplib
import uuid
from datetime import datetime, timedelta, timezone

import app.main as web
from app import comeback_email
from browser_client import BrowserClient
from core import bounces, db, notifications
from core.auth import issue_session
from core.email_html import render_email_html

DSN = b"""From: Mail Delivery System <MAILER-DAEMON@mail.warrioriq.eu>
To: noreply@warrioriq.eu
Subject: Undelivered Mail Returned to Sender
MIME-Version: 1.0
Content-Type: multipart/report; report-type=delivery-status; boundary="B"

--B
Content-Type: text/plain

This is the mail system.
--B
Content-Type: message/delivery-status

Reporting-MTA: dns; mail.warrioriq.eu

Final-Recipient: rfc822; RECIPIENT
Action: failed
Status: STATUS
Diagnostic-Code: smtp; DIAGNOSTIC

--B
Content-Type: text/rfc822-headers

From: SENDER
Subject: 123456 is your WarriorIQ code
--B--
"""


def _dsn(recipient, status="5.1.1", diagnostic="550 5.1.1 user unknown", sender="WarriorIQ <noreply@warrioriq.eu>"):
    return (DSN.replace(b"RECIPIENT", recipient.encode()).replace(b"STATUS", status.encode())
            .replace(b"DIAGNOSTIC", diagnostic.encode()).replace(b"SENDER", sender.encode()))


def test_failures_are_sorted_into_wrong_address_blocked_or_full():
    assert bounces.classify("5.1.1", "550 5.1.1 user unknown") == "invalid"
    assert bounces.classify("5.1.2", "domain not found") == "invalid"
    assert bounces.classify("5.7.1", "message rejected as spam") == "blocked"
    assert bounces.classify("5.2.2", "mailbox full") == "full"
    assert bounces.classify(None, "Mailbox full", smtp_code=552) == "full"
    assert bounces.classify(None, "Blocked - see spamhaus", smtp_code=554) == "blocked"
    # Temporary failures are left to the mail server's own retries.
    assert bounces.classify("4.2.2", "over quota, try later") is None
    assert bounces.classify(None, "try again later", smtp_code=451) is None


def test_only_bounces_about_our_own_mail_count():
    ours = bounces.parse_bounce(_dsn("fighter@gmial.com"), {"warrioriq.eu"})
    assert ours == [("fighter@gmial.com", "invalid", "smtp; 550 5.1.1 user unknown")]
    # A fake bounce about someone else's mail cannot mark an address bad.
    assert bounces.parse_bounce(_dsn("fighter@gmial.com", sender="x <x@evil.example>"), {"warrioriq.eu"}) == []
    # A delayed (4.x.x) report is not a failure.
    assert bounces.parse_bounce(_dsn("fighter@gmial.com", status="4.4.1", diagnostic="delayed"), {"warrioriq.eu"}) == []
    # Ordinary mail in support@ is not a bounce.
    assert bounces.parse_bounce(b"From: a@b.example\nSubject: Hello\n\nHi there", {"warrioriq.eu"}) == []


def _account(email=None):
    account = db.create_account(email or f"bounce-{uuid.uuid4().hex[:8]}@example.test", "x")
    client = BrowserClient(web.app)
    client.cookies.set(web.SESSION_COOKIE, issue_session(account["id"]))
    return account, client


def test_a_wrong_address_is_said_on_the_website_until_it_changes():
    account, client = _account()
    assert "email-bounce-banner" not in client.get("/camp?full=1").text
    assert db.record_email_bounce(account["email"].upper(), "invalid", "550 5.1.1") == account["id"]
    page = client.get("/camp?full=1").text
    assert "email-bounce-banner" in page and "may be mistyped" in page and "Change email" in page
    db.record_email_bounce(account["email"], "blocked", "554 5.7.1")
    assert "refusing our emails" in client.get("/camp?full=1").text
    # "Full" is temporary and never replaces a firmer verdict.
    db.record_email_bounce(account["email"], "full", "552")
    assert db.get_account(account["id"])["email_bounce_kind"] == "blocked"
    db.clear_email_bounce(account["id"])
    assert "email-bounce-banner" not in client.get("/camp?full=1").text


def test_a_refusal_while_sending_is_recorded(monkeypatch):
    account, _ = _account()

    class Refusing:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self, **k):
            pass

        def login(self, *a):
            pass

        def send_message(self, message):
            raise smtplib.SMTPRecipientsRefused({account["email"]: (550, b"5.1.1 No such user here")})

    monkeypatch.setenv("WARRIORIQ_SMTP_HOST", "mail.example.test")
    monkeypatch.setenv("WARRIORIQ_EMAIL_FROM", "noreply@warrioriq.eu")
    monkeypatch.setattr(notifications, "SETTINGS", dataclasses.replace(notifications.SETTINGS, email_provider="smtp"))
    monkeypatch.setattr(notifications.smtplib, "SMTP", Refusing)
    assert notifications.send_transactional_email(account["email"], "Hello", "Body") is False
    assert db.get_account(account["id"])["email_bounce_kind"] == "invalid"


def test_mailbox_check_records_bounces_and_leaves_other_mail_unread(monkeypatch):
    stored = {b"1": _dsn("fighter@gmial.com"), b"2": b"From: fan@example.test\nSubject: Question\n\nHello"}
    flagged = []

    class Box:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def login(self, *a):
            pass

        def select(self, name):
            return "OK", [b"2"]

        def search(self, *criteria):
            return "OK", [b"1 2"]

        def fetch(self, number, what):
            assert "PEEK" in what
            return "OK", [(b"1", stored[number])]

        def store(self, number, op, flag):
            flagged.append(number)

    monkeypatch.setenv("WARRIORIQ_EMAIL_PROVIDER", "smtp")
    monkeypatch.setenv("WARRIORIQ_SMTP_HOST", "mail.example.test")
    monkeypatch.setenv("WARRIORIQ_SMTP_USERNAME", "noreply@warrioriq.eu")
    monkeypatch.setenv("WARRIORIQ_SMTP_PASSWORD", "not-a-real-password")
    monkeypatch.setattr(bounces.imaplib, "IMAP4_SSL", Box)
    recorded = []
    counts = bounces.check_mailboxes(lambda *args: recorded.append(args) or 1)
    assert recorded == [("fighter@gmial.com", "invalid", "smtp; 550 5.1.1 user unknown")]
    assert flagged == [b"1"] and counts["recorded"] == 1


def test_the_comeback_note_is_due_a_week_and_three_weeks_after_the_last_activity():
    now = datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
    assert comeback_email.step_due(now - timedelta(days=8), now) == "7"
    assert comeback_email.step_due(now - timedelta(days=22), now) == "21"
    assert comeback_email.step_due(now - timedelta(days=3), now) is None
    assert comeback_email.step_due(now - timedelta(days=40), now) is None
    last = comeback_email.last_activity([{"created_at": "2026-11-20T10:00:00+00:00"}],
                                        [{"created_at": "2026-11-24T10:00:00+00:00"}])
    assert last == datetime(2026, 11, 24, 10, tzinfo=timezone.utc)
    subject, body = comeback_email.build([], "7", "https://warrioriq.eu")
    assert subject == "Your training plan is waiting" and "https://warrioriq.eu/camp" in body


def test_optional_emails_wait_three_days_after_the_last_one():
    account, _ = _account()
    now = datetime.now(timezone.utc)
    assert not web._recently_emailed(account["id"], now)
    db.record_security_event(comeback_email.EVENTS["7"], account_id=account["id"], resource_type="account",
                             resource_id=f"{account['id']}:7:x")
    assert web._recently_emailed(account["id"], now)
    assert not web._recently_emailed(account["id"], now + timedelta(days=4))
    assert web._undeliverable({"email_bounce_kind": "invalid"}) and not web._undeliverable({})


def test_emails_look_like_a_company_wrote_them():
    page = render_email_html("Your training plan is waiting",
                             "It has been a week.\n\nhttps://warrioriq.eu/camp\n\n"
                             "You get training emails because you have a WarriorIQ account. Turn them off in Settings: "
                             "https://warrioriq.eu/settings/privacy", "https://warrioriq.eu")
    assert "The WarriorIQ team" in page and "Open your training plan" in page
    assert "support@warrioriq.eu" in page and "Manage your emails" in page
    assert 'display:none;max-height:0' in page and "It has been a week." in page
    # The opt-out sentence sits in the footer, not as the message's last paragraph.
    assert page.index("You get training emails") > page.index("The WarriorIQ team")


def test_the_admin_page_shows_email_health():
    from app import admin_overview
    from core.config import SETTINGS

    account, client = _account()
    db.record_security_event(comeback_email.EVENTS["7"], account_id=account["id"], resource_type="account",
                             resource_id=f"{account['id']}:7:health", metadata={"email_delivery": "sent"})
    db.record_security_event("weekly_email_sent", account_id=account["id"], resource_type="account",
                             resource_id=f"{account['id']}:health", metadata={"email_delivery": "unavailable"})
    db.record_email_bounce(account["email"], "invalid", "550 5.1.1 user unknown")
    health = admin_overview.email_health()
    kinds = {line["label"]: line for line in health["kinds"]}
    assert kinds["Training plan waiting (1 week)"]["week_sent"] >= 1
    assert kinds["Training plan waiting (1 week)"]["optional"] is True
    assert kinds["Weekly progress email"]["week_failed"] >= 1
    assert health["bounces"]["Wrong address (no such mailbox)"] >= 1
    assert any(b["account_id"] == account["id"] for b in health["recent_bounces"])
    previous = SETTINGS.admin_emails
    object.__setattr__(SETTINGS, "admin_emails", (account["email"].lower(),))
    try:
        page = client.get("/admin").text
    finally:
        object.__setattr__(SETTINGS, "admin_emails", previous)
    assert 'id="adminEmailHealth"' in page and "Are the emails getting through?" in page
    assert "550 5.1.1 user unknown" in page
