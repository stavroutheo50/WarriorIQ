"""Mail that did not arrive, and why (owner, 2026-12-01).

"If a mail we sent failed, probably they have blocked us. If they have not
blocked us, let's add it on the website that they have probably inserted a
wrong email. Make this automatic."

Two ways a failure reaches us:

* at once, when the receiving server refuses the address while we send
  (core/notifications.py hands the refusal here);
* later, as a bounce report (a DSN) delivered back to the sending mailbox -
  noreply@ - or to support@. ``check_mailboxes`` reads those over IMAP from
  the hourly sweep.

Each failure is sorted into one of three, from the SMTP status code first and
the server's own words second:

* ``invalid`` - no such mailbox or domain: the address was most likely
  mistyped. The website asks the person to check it (core/db.py stores it).
* ``blocked`` - the receiving server refused or filtered our mail (policy,
  spam, reputation). The website says so and asks them to allow us.
* ``full`` - the mailbox is full; temporary, said gently.

Temporary failures (4.x.x) are not recorded: the mail server retries them.
Only bounces about mail WarriorIQ sent count - a bounce whose returned
headers show another sender is ignored, so nobody can mark someone else's
address bad by mailing us a fake one. Only bounce messages are marked read;
real mail in support@ is left exactly as it was. Addresses are never logged.
"""

from __future__ import annotations

import email
import imaplib
import logging
import os
import re
import ssl
from datetime import datetime, timedelta, timezone
from email.message import Message
from email.utils import parseaddr

LOGGER = logging.getLogger("warrioriq.bounces")

_STATUS = re.compile(r"\b([245])\.(\d{1,3})\.(\d{1,3})\b")
_INVALID_WORDS = ("user unknown", "unknown user", "no such user", "does not exist", "doesn't exist",
                  "mailbox unavailable", "recipient not found", "address not found", "invalid recipient",
                  "invalid mailbox", "no mailbox", "unknown recipient", "not a valid", "address rejected",
                  "no such recipient", "unrouteable", "unroutable", "domain not found", "host not found",
                  "name or service not known", "nxdomain", "account disabled", "account has been disabled",
                  "mailbox is disabled", "inactive")
_BLOCKED_WORDS = ("spam", "blocked", "block list", "blocklist", "blacklist", "listed", "reputation",
                  "policy", "rejected due to", "not accepted", "refused", "denied", "abuse", "dmarc",
                  "spf", "dkim", "content rejected")
_FULL_WORDS = ("quota", "mailbox full", "mailbox is full", "over quota", "insufficient storage",
               "storage full")
MAX_MESSAGES = 200
LOOK_BACK_DAYS = 14


def classify(status: str | None = None, text: str = "", smtp_code: int | None = None) -> str | None:
    """invalid, blocked, full - or None for a temporary or unreadable failure."""
    words = str(text or "").lower()
    code = _STATUS.search(str(status or "")) or _STATUS.search(words)
    if code:
        klass, subject, detail = code.group(1), int(code.group(2)), int(code.group(3))
        if klass != "5":
            return None
        if subject == 7:
            return "blocked"
        if subject == 2 and detail == 2:
            return "full"
        if subject in (1,) or (subject == 2 and detail == 1):
            return "invalid"
    elif smtp_code is not None and not 500 <= int(smtp_code) < 600:
        return None
    if smtp_code == 552 or any(word in words for word in _FULL_WORDS):
        return "full"
    if any(word in words for word in _INVALID_WORDS):
        return "invalid"
    if any(word in words for word in _BLOCKED_WORDS):
        return "blocked"
    if code or smtp_code is not None:
        # A permanent failure that names no cause: the address cannot be
        # trusted, but nothing says we were blocked.
        return "invalid"
    return None


def _ours(message: Message, own_domains: set[str]) -> bool:
    """True when the bounced message, as returned, came from one of our addresses.

    No returned headers at all is accepted only for a standard bounce report
    (multipart/report), which every major mail server sends.
    """
    for part in message.walk():
        kind = part.get_content_type()
        if kind not in {"text/rfc822-headers", "message/rfc822"}:
            continue
        if kind == "message/rfc822":
            payload = part.get_payload()
            inner = payload[0] if isinstance(payload, list) and payload else None
            sender = str(inner.get("From", "")) if isinstance(inner, Message) else ""
        else:
            raw = part.get_payload(decode=True) or b""
            sender = str(email.message_from_bytes(raw).get("From", ""))
        domain = parseaddr(sender)[1].rpartition("@")[2].lower()
        return bool(domain) and domain in own_domains
    return message.get_content_type() == "multipart/report"


def parse_bounce(raw: bytes, own_domains: set[str]) -> list[tuple[str, str, str]]:
    """(recipient, kind, short reason) for each permanently failed recipient in one message."""
    message = email.message_from_bytes(raw)
    found: list[tuple[str, str, str]] = []
    if message.get_content_type() == "multipart/report":
        if not _ours(message, own_domains):
            return []
        for part in message.walk():
            if part.get_content_type() != "message/delivery-status":
                continue
            groups = part.get_payload()
            for group in groups if isinstance(groups, list) else []:
                if not isinstance(group, Message):
                    continue
                recipient = str(group.get("Final-Recipient") or group.get("Original-Recipient") or "")
                recipient = recipient.split(";", 1)[-1].strip().strip("<>").lower()
                if "@" not in recipient or str(group.get("Action", "")).strip().lower() != "failed":
                    continue
                diagnostic = " ".join(str(group.get("Diagnostic-Code", "")).split())
                kind = classify(str(group.get("Status", "")), diagnostic)
                if kind:
                    found.append((recipient, kind, (diagnostic or str(group.get("Status", "")))[:200]))
        return found
    # A non-standard bounce: only from a mailer daemon, about our own mail.
    sender = parseaddr(str(message.get("From", "")))[1].lower()
    subject = str(message.get("Subject", "")).lower()
    if not (sender.startswith(("mailer-daemon@", "postmaster@")) or "undeliver" in subject
            or "delivery status" in subject or "delivery failure" in subject or "returned mail" in subject):
        return []
    if not _ours(message, own_domains):
        return []
    text = " ".join(part.get_payload(decode=True).decode("utf-8", "replace")
                    for part in message.walk()
                    if part.get_content_type() == "text/plain" and part.get_payload(decode=True))
    status = _STATUS.search(text)
    if not status or status.group(1) != "5":
        return []
    for address in set(re.findall(r"[\w.+'-]+@[\w-]+(?:\.[\w-]+)+", text)):
        address = address.lower()
        if address.rpartition("@")[2] in own_domains:
            continue
        kind = classify(status.group(0), text)
        if kind:
            found.append((address, kind, status.group(0)))
    return found


def _mailboxes() -> list[tuple[str, str]]:
    """(username, password) for each mailbox to read: the sending one, and support@ if set."""
    boxes = []
    for user_key, pass_key in (("WARRIORIQ_SMTP_USERNAME", "WARRIORIQ_SMTP_PASSWORD"),
                               ("WARRIORIQ_SUPPORT_IMAP_USERNAME", "WARRIORIQ_SUPPORT_IMAP_PASSWORD")):
        username, password = os.getenv(user_key, "").strip(), os.getenv(pass_key, "")
        if username and password and username not in {box[0] for box in boxes}:
            boxes.append((username, password))
    return boxes


def own_domains() -> set[str]:
    domains = {"warrioriq.eu"}
    for key in ("WARRIORIQ_EMAIL_FROM", "WARRIORIQ_SMTP_USERNAME"):
        address = parseaddr(os.getenv(key, ""))[1] or os.getenv(key, "")
        if "@" in address:
            domains.add(address.rpartition("@")[2].lower().strip(">"))
    return domains


def check_mailboxes(record, now: datetime | None = None) -> dict:
    """Read recent unread bounce reports and record each failed recipient.

    ``record(address, kind, reason)`` stores one (core.db.record_email_bounce).
    Off unless email is sent over SMTP and WARRIORIQ_BOUNCE_CHECK is not "0".
    Returns counts; never raises.
    """
    counts = {"mailboxes": 0, "bounces": 0, "recorded": 0}
    if os.getenv("WARRIORIQ_EMAIL_PROVIDER", "").lower() != "smtp" or os.getenv("WARRIORIQ_BOUNCE_CHECK", "1") == "0":
        return counts
    host = os.getenv("WARRIORIQ_BOUNCE_IMAP_HOST", "").strip() or os.getenv("WARRIORIQ_SMTP_HOST", "").strip()
    if not host:
        return counts
    port = int(os.getenv("WARRIORIQ_BOUNCE_IMAP_PORT", "993"))
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=LOOK_BACK_DAYS)).strftime("%d-%b-%Y")
    domains = own_domains()
    for username, password in _mailboxes():
        try:
            with imaplib.IMAP4_SSL(host, port, ssl_context=ssl.create_default_context(), timeout=20) as box:
                box.login(username, password)
                box.select("INBOX")
                status, data = box.search(None, "UNSEEN", "SINCE", since)
                if status != "OK":
                    continue
                counts["mailboxes"] += 1
                for number in (data[0].split() if data and data[0] else [])[-MAX_MESSAGES:]:
                    # PEEK: reading a message does not mark it read; only a
                    # bounce we have dealt with is marked, below.
                    status, parts = box.fetch(number, "(BODY.PEEK[])")
                    raw = next((part[1] for part in parts or [] if isinstance(part, tuple)), None)
                    if status != "OK" or not raw:
                        continue
                    failures = parse_bounce(raw, domains)
                    if not failures:
                        continue
                    counts["bounces"] += 1
                    for address, kind, reason in failures:
                        if record(address, kind, reason) is not None:
                            counts["recorded"] += 1
                    box.store(number, "+FLAGS", "\\Seen")
        except (OSError, imaplib.IMAP4.error, ssl.SSLError) as exc:
            # The mailbox name and the reason; never the password.
            LOGGER.warning("bounce_check_failed mailbox=%s reason=%s", username.partition("@")[0][:3] + "***",
                           type(exc).__name__)
    return counts
