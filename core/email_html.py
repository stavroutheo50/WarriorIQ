"""The HTML version of WarriorIQ's emails (owner, 2026-11-15: "make them look
professional, with our logo").

Every message keeps its plain-text body (core/notifications.py sends both);
this builds the HTML alternative from that same text, so the two can never say
different things:

- the WarriorIQ logo and name in a dark header, the site's blue as the accent;
- each paragraph of the text as a paragraph;
- a link to the site on a line of its own as a button, labelled for what it
  does, with the address underneath for mail apps that block buttons. Only
  addresses on the site's own host become links: the text can include names
  people typed, and those must never turn into a WarriorIQ button;
- a footer with the site's address.

Table layout and inline styles only: that is what Gmail, Outlook and Apple
Mail all render. Every piece of text is escaped.
"""

from __future__ import annotations

import html
import re
from urllib.parse import urlsplit

_URL = re.compile(r"https?://[^\s<>\"']+")
BLUE = "#2f7cf6"
INK = "#101828"
MUTED = "#5b6577"

# What a button says, by the address it opens.
_BUTTON_LABELS = (
    ("/verify-email/", "Verify your email"),
    ("/reset-password/", "Reset your password"),
    ("/settings/email/confirm/", "Confirm your new email"),
    ("/guardian/approve/", "Review the account"),
    ("/coaching/invite/", "See the invitation"),
    ("/gym/invite/", "See the invitation"),
    ("/progress/", "Follow the analysis"),
    ("/result/", "Open the report"),
    ("/camp", "Open your training plan"),
    ("/analyze", "Analyse a fight"),
)


def _button_label(url: str) -> str:
    return next((label for marker, label in _BUTTON_LABELS if marker in url), "Open WarriorIQ")


def _is_own_url(url: str, host: str) -> bool:
    """True only for an address on the site's own host, with no user part.

    The text of an email can carry words people typed (a guardian's name at
    sign-up, for one), so a link or button is made only for addresses this
    service writes itself; anything else stays plain, escaped text.
    """
    try:
        parts = urlsplit(url)
        hostname = parts.hostname
    except ValueError:
        return False
    return (parts.scheme in {"http", "https"} and bool(host) and hostname == host
            and parts.username is None and parts.password is None)


def _linkify(text: str, host: str) -> str:
    """Escape a line and turn an address on our own site into a link."""
    out, last = [], 0
    for match in _URL.finditer(text):
        url = match.group(0).rstrip(".,;:)")
        if not _is_own_url(url, host):
            continue
        out.append(html.escape(text[last:match.start()]))
        out.append(f'<a href="{html.escape(url, quote=True)}" style="color:{BLUE};text-decoration:underline">'
                   f'{html.escape(url)}</a>')
        last = match.start() + len(url)
    out.append(html.escape(text[last:]))
    return "".join(out)


# The only "Label: address" lines WarriorIQ writes itself (coaching and gym
# invitations). Any other words before an address are not ours to put on a button.
_OWN_LABELS = frozenset({"See the invitation"})
_LABELLED_URL = re.compile(r"^(?P<label>[^\n:]{2,60}):\s*(?P<url>https?://[^\s<>\"']+)$")


def _block(paragraph: str, host: str) -> str:
    paragraph = paragraph.strip()
    # "See the invitation: https://..." on its own: a button with those words,
    # but only for our own address (see _is_own_url).
    labelled = _LABELLED_URL.match(paragraph)
    if labelled and labelled.group("label").strip() in _OWN_LABELS and _is_own_url(labelled.group("url"), host):
        return _button(labelled.group("url"), labelled.group("label").strip())
    if _URL.fullmatch(paragraph) and _is_own_url(paragraph, host):
        return _button(paragraph, _button_label(paragraph))
    lines = "<br>".join(_linkify(line, host) for line in paragraph.splitlines())
    return f'<p style="margin:0 0 16px;font-size:15px;line-height:1.6;color:{INK}">{lines}</p>'


def _button(address: str, label: str) -> str:
    """A link as a button, with the address underneath for mail apps that block buttons."""
    url = html.escape(address, quote=True)
    return (
        '<table role="presentation" cellpadding="0" cellspacing="0" border="0" style="margin:8px 0 22px">'
        f'<tr><td style="border-radius:999px;background:{BLUE}">'
        f'<a href="{url}" style="display:inline-block;padding:13px 26px;font-weight:700;font-size:15px;'
        f'color:#ffffff;text-decoration:none;border-radius:999px">{html.escape(label)}</a>'
        '</td></tr></table>'
        f'<p style="margin:0 0 18px;font-size:12px;line-height:1.5;color:{MUTED}">'
        'If the button does not work, copy this address into your browser:<br>'
        f'<a href="{url}" style="color:{MUTED};word-break:break-all">{html.escape(address)}</a></p>')


# The lines every optional email ends with ("You get this because ...") go in
# the footer, small, not in the body as if they were the message.
_FOOTNOTE = re.compile(r"^You get (this|these|training emails|this weekly note)\b", re.IGNORECASE)


def render_email_html(subject: str, body: str, base_url: str = "", support: str = "support@warrioriq.eu") -> str:
    """The HTML email for a plain-text `body`, branded, with the logo from `base_url`.

    2026-12-01 (owner: "make our emails way more professional"): a preview line
    for the inbox, a sign-off from the team, and a footer with the support
    address and where to manage emails.
    """
    base = (base_url or "https://warrioriq.eu").rstrip("/")
    logo = html.escape(f"{base}/static/warrioriq-logo-96.png", quote=True)
    site = html.escape(base.split("://", 1)[-1])
    paragraphs = [part for part in re.split(r"\n\s*\n", body.strip()) if part.strip()]
    footnotes = [part for part in paragraphs if _FOOTNOTE.match(part.strip())]
    paragraphs = [part for part in paragraphs if part not in footnotes]
    host = (urlsplit(base).hostname or "").lower()
    content = "".join(_block(part, host) for part in paragraphs)
    # The inbox shows this line beside the subject; hidden in the message itself.
    preview = html.escape(next((p.strip().splitlines()[0] for p in paragraphs if not _URL.fullmatch(p.strip())), ""))[:140]
    support_html = html.escape(support)
    note = "".join(f"{html.escape(part.strip().split(' Turn ')[0])}<br>" for part in footnotes)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>{html.escape(subject)}</title></head>
<body style="margin:0;padding:0;background:#eef1f6;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif">
<div style="display:none;max-height:0;overflow:hidden;opacity:0;color:#eef1f6">{preview}&#8203;&nbsp;&#8203;&nbsp;&#8203;&nbsp;</div>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="background:#eef1f6">
<tr><td align="center" style="padding:28px 12px">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="max-width:560px;background:#ffffff;border-radius:18px;overflow:hidden">
<tr><td style="background:#0b0f17;padding:22px 28px">
<table role="presentation" cellpadding="0" cellspacing="0" border="0"><tr>
<td style="vertical-align:middle"><img src="{logo}" width="40" height="40" alt="WarriorIQ" style="display:block;border:0;border-radius:10px"></td>
<td style="vertical-align:middle;padding-left:12px;font-size:19px;font-weight:800;letter-spacing:.04em;color:#ffffff">WARRIORIQ</td>
</tr></table></td></tr>
<tr><td style="height:3px;background:linear-gradient(90deg,#5aa9ff,#ff5d68);background-color:{BLUE};font-size:0;line-height:0">&nbsp;</td></tr>
<tr><td style="padding:30px 28px 12px">
<h1 style="margin:0 0 18px;font-size:21px;line-height:1.3;color:{INK}">{html.escape(subject)}</h1>
{content}
<p style="margin:8px 0 0;font-size:15px;line-height:1.6;color:{INK}">The WarriorIQ team</p>
</td></tr>
<tr><td style="padding:18px 28px 26px;border-top:1px solid #e6e9ef;font-size:12px;line-height:1.7;color:{MUTED}">
Questions? Just reply to this email, or write to <a href="mailto:{support_html}" style="color:{MUTED}">{support_html}</a>.<br>
{note}<a href="{html.escape(base, quote=True)}/settings/privacy#emails" style="color:{MUTED}">Manage your emails</a> &middot; <a href="{html.escape(base, quote=True)}" style="color:{MUTED}">{site}</a><br>
WarriorIQ &middot; fight video analysis for combat sports
</td></tr>
</table>
</td></tr></table>
</body></html>"""
