"""Invite a training partner (owner, 2026-12-01).

Fighters train with each other, so every user can bring a partner. Each
account has one invite link; whoever signs up through it is remembered as
invited by them (accounts.referred_by). When that partner finishes their own
first analysis, the inviter gets Fight Camp points - which buy extra analyses
(core/camp.py REDEEM_COST), so the reward is real.

The rules that keep it honest:
- the link is signed, so nobody can make a link that credits someone else;
- an account cannot invite itself, and only a brand-new account can be
  invited (the link does nothing for someone already signed in);
- points come only after the partner has a confirmed email and a finished,
  saved fight - signing up is not enough;
- at most MAX_REWARDS_PER_30_DAYS rewards in 30 days: one extra analysis'
  worth a month, so it is worth doing and not worth gaming.
"""

from __future__ import annotations

import hmac

INVITE_POINTS = 50
MAX_REWARDS_PER_30_DAYS = 4
REWARD_REASON = "invited"
COOKIE = "wiq_invite"
COOKIE_DAYS = 30
JOINED_EVENT = "referral_signed_up"
REWARDED_EVENT = "referral_rewarded"


def _signature(account_id: int, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), f"invite:{int(account_id)}".encode("utf-8"), "sha256").hexdigest()[:10]


def make_code(account_id: int, secret: str) -> str:
    """The account's invite code: its id and a signature, e.g. "2s-1f3a9c0b7e"."""
    return f"{_base36(int(account_id))}-{_signature(account_id, secret)}"


def read_code(code: str, secret: str) -> int | None:
    """The inviting account's id, or None for a code this site did not make."""
    head, _, signature = str(code or "").strip().lower().partition("-")
    if not head or not signature or len(head) > 12:
        return None
    try:
        account_id = int(head, 36)
    except ValueError:
        return None
    return account_id if hmac.compare_digest(signature, _signature(account_id, secret)) else None


def _base36(number: int) -> str:
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    out = ""
    while True:
        number, rest = divmod(number, 36)
        out = digits[rest] + out
        if not number:
            return out


def share_text(link: str) -> str:
    return (f"I analyse my fights on WarriorIQ - it follows both fighters and gives you a training plan "
            f"from what it sees. Analyse one of yours free: {link}")


def email_lines(link: str | None) -> list[str]:
    """The invite paragraph for the training emails: blank line, then two lines.

    The address shares its paragraph with the sentence, so core/email_html.py
    makes it a plain link rather than a second button under the email's own.
    """
    if not link:
        return []
    return ["", f"Train with someone? Send them your link. When they analyse their first fight you get "
                f"{INVITE_POINTS} Fight Camp points - four invites buy an extra analysis.",
            link]
