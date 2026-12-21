from __future__ import annotations

import atexit
import collections
import hmac
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core.config import DATASET, DB_PATH, SETTINGS
from core.payments import PLANS, allowance, effective_plan_key, plan_for_key

LOGGER = logging.getLogger("warrioriq.db")

# Whether WAL was actually accepted, so it is logged once rather than per
# connection. None until the first connection has tried.
_wal_state: bool | None = None


def _configure(con: sqlite3.Connection) -> None:
    """Make concurrent access survivable.

    WarriorIQ runs a web process and a worker against one file. The rollback
    journal takes an exclusive lock for the whole of a write, so a reader is
    blocked for its duration. WAL lets readers see the last committed state
    while a write is in progress, and only writers queue.

    Measured here, six writers making 25 writes each: 2.68s on the rollback
    journal against 1.84s on WAL. Neither produced a single failure, which is
    worth stating plainly - sqlite3.connect() already applies a five-second
    busy timeout when none is passed, so contention was being waited out
    rather than raised even before this. Setting busy_timeout explicitly
    changes no behaviour at the default; it makes the value configurable and
    stops it depending on a driver default that could change.

    WAL is attempted, not assumed. It needs a shared-memory file beside the
    database and is unreliable over a network filesystem, which a cheap shared
    host may be using. A refusal is logged and the old journal keeps working,
    because a slower database beats a broken one.
    """
    global _wal_state
    # Set first and unconditionally: it is what makes contention wait rather
    # than raise, and it is safe in every journal mode.
    con.execute("PRAGMA busy_timeout=%d" % int(SETTINGS.sqlite_busy_timeout_ms))
    if not SETTINGS.sqlite_wal:
        return
    try:
        mode = con.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    except sqlite3.Error as exc:
        if _wal_state is not False:
            LOGGER.warning("sqlite_wal_refused error=%s - staying on the rollback journal",
                           type(exc).__name__)
            _wal_state = False
        return
    accepted = str(mode).lower() == "wal"
    if _wal_state is None or _wal_state != accepted:
        LOGGER.info("sqlite_journal_mode=%s", mode)
        _wal_state = accepted
    if accepted:
        # Safe to relax only under WAL: a commit still survives a process
        # crash, and only an OS-level crash can lose the most recent commits.
        con.execute("PRAGMA synchronous=NORMAL")


@contextmanager
def connection():
    """The one place WarriorIQ opens a database connection.

    Every query in this module goes through here, which is what makes the
    engine a single decision rather than 155 of them. Moving to another engine
    means changing this function and the SQL dialect it serves - see
    docs/postgres-migration.md for what that involves and why it has not been
    done blind.
    """
    con = sqlite3.connect(DB_PATH, timeout=SETTINGS.sqlite_busy_timeout_ms / 1000.0)
    con.row_factory = sqlite3.Row
    _configure(con)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _remove_annotation_sequences(con: sqlite3.Connection, job_id: str) -> None:
    allowed = (DATASET / "sequences").resolve()
    rows = con.execute("SELECT sequence_path FROM annotations WHERE job_id=?", (job_id,)).fetchall()
    for row in rows:
        if not row[0]:
            continue
        path = Path(row[0]).resolve()
        if path.parent == allowed:
            path.unlink(missing_ok=True)


_schema_ready_for: tuple | None = None
_schema_lock = threading.Lock()


def _database_identity() -> tuple | None:
    try:
        stat = os.stat(DB_PATH)
    except OSError:
        return None
    return (str(DB_PATH), stat.st_dev, stat.st_ino)


def init_db() -> None:
    """Create and migrate the schema - once per process per database file.

    Every query function calls this, and it ran the whole schema script and
    its PRAGMA migration checks on each call: several times per page view
    (audit 2026-10-14, #4). A database file replaced or deleted since (a new
    inode) is migrated again.
    """
    global _schema_ready_for
    current = _database_identity()
    if current is not None and current == _schema_ready_for:
        return
    with _schema_lock:
        current = _database_identity()
        if current is not None and current == _schema_ready_for:
            return
        _init_db_schema()
        _schema_ready_for = _database_identity()


def _init_db_schema() -> None:
    with connection() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                display_name TEXT NOT NULL,
                photo_path TEXT,
                video_path TEXT,
                notes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS fights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT UNIQUE NOT NULL,
                profile_id INTEGER NOT NULL,
                original_name TEXT NOT NULL,
                video_path TEXT NOT NULL,
                report_path TEXT NOT NULL,
                fight_type TEXT NOT NULL,
                ruleset TEXT NOT NULL,
                analysis_target TEXT NOT NULL,
                created_at TEXT NOT NULL,
                summary_json TEXT,
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );

            CREATE TABLE IF NOT EXISTS annotations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                event_time REAL NOT NULL,
                ruleset TEXT NOT NULL,
                predicted_json TEXT NOT NULL,
                corrected_json TEXT NOT NULL,
                sequence_path TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(job_id, event_time)
            );

            CREATE TABLE IF NOT EXISTS fight_reviews (
                job_id TEXT PRIMARY KEY,
                profile_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'in_progress',
                updated_at TEXT NOT NULL,
                completed_at TEXT,
                FOREIGN KEY(job_id) REFERENCES fights(job_id),
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );

            CREATE TABLE IF NOT EXISTS accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                profile_id INTEGER UNIQUE NOT NULL,
                plan TEXT NOT NULL DEFAULT 'free',
                credits INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );

            CREATE TABLE IF NOT EXISTS oauth_identities (
                provider TEXT NOT NULL,
                subject TEXT NOT NULL,
                account_id INTEGER NOT NULL,
                email_at_link TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(provider, subject),
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );

            CREATE TABLE IF NOT EXISTS coach_assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                detail TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                completed_at TEXT,
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );

            CREATE TABLE IF NOT EXISTS report_shares (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                profile_id INTEGER NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                FOREIGN KEY(job_id) REFERENCES fights(job_id),
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );

            CREATE TABLE IF NOT EXISTS payment_events (
                event_id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                received_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_usage (
                job_id TEXT PRIMARY KEY,
                account_id INTEGER NOT NULL,
                period_key TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );

            CREATE TABLE IF NOT EXISTS legal_acceptances (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER,
                guest_id TEXT,
                kind TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                resource_id TEXT,
                accepted_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );

            CREATE TABLE IF NOT EXISTS subscription_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL,
                action_type TEXT NOT NULL,
                status TEXT NOT NULL,
                requested_at TEXT NOT NULL,
                effective_at TEXT,
                provider_reference TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );

            CREATE TABLE IF NOT EXISTS security_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER,
                event_type TEXT NOT NULL,
                severity TEXT NOT NULL DEFAULT 'info',
                resource_type TEXT,
                resource_id TEXT,
                occurred_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );

            CREATE TABLE IF NOT EXISTS athlete_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fighter_id INTEGER NOT NULL,
                job_id TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                accuracy REAL,
                attempts INTEGER NOT NULL DEFAULT 0,
                landed INTEGER NOT NULL DEFAULT 0,
                output_per_round REAL,
                defensive_lapses INTEGER,
                pose_coverage REAL,
                evidence_trusted INTEGER NOT NULL DEFAULT 0,
                rated INTEGER NOT NULL DEFAULT 0,
                rated_on TEXT NOT NULL DEFAULT '',
                rating_before REAL,
                rating_after REAL,
                rating_delta REAL,
                UNIQUE(fighter_id, job_id)
            );

            CREATE TABLE IF NOT EXISTS athlete_ratings (
                fighter_id INTEGER PRIMARY KEY,
                rating REAL NOT NULL,
                rated_sessions INTEGER NOT NULL DEFAULT 0,
                total_sessions INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_failures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                account_id INTEGER,
                stage TEXT NOT NULL DEFAULT 'analysis',
                reason TEXT NOT NULL,
                detail TEXT NOT NULL DEFAULT '',
                attempts INTEGER NOT NULL DEFAULT 1,
                occurred_at TEXT NOT NULL,
                reviewed_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_analysis_failures_job
                ON analysis_failures(job_id);

            CREATE TABLE IF NOT EXISTS moderation_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_type TEXT NOT NULL,
                reporter_email TEXT NOT NULL,
                resource_id TEXT,
                details TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                created_at TEXT NOT NULL,
                resolved_at TEXT
            );

            CREATE TABLE IF NOT EXISTS outbound_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER,
                message_type TEXT NOT NULL,
                recipient TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                created_at TEXT NOT NULL,
                sent_at TEXT,
                payload_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );

            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used_at TEXT,
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );

            CREATE TABLE IF NOT EXISTS email_verification_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used_at TEXT,
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );

            -- Email change while signed in (2026-10-11): the new address is
            -- held here until a link sent to it is opened. Additive table, no
            -- existing column changes.
            CREATE TABLE IF NOT EXISTS email_change_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL,
                new_email TEXT NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used_at TEXT,
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );

            CREATE INDEX IF NOT EXISTS idx_analysis_usage_account_period
            ON analysis_usage(account_id, period_key);

            -- Admission leases exist before multipart parsing starts. Existing
            -- accounts/fights are unchanged; expired transfer leases are reaped.
            CREATE TABLE IF NOT EXISTS upload_leases (
                job_id TEXT PRIMARY KEY,
                account_id INTEGER NOT NULL,
                reserved_bytes INTEGER NOT NULL,
                expires_epoch REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_legal_acceptances_profile
            ON legal_acceptances(profile_id, accepted_at);

            CREATE INDEX IF NOT EXISTS idx_security_events_account_time
            ON security_events(account_id, occurred_at);

            CREATE INDEX IF NOT EXISTS idx_subscription_actions_account_time
            ON subscription_actions(account_id, requested_at);

            CREATE INDEX IF NOT EXISTS idx_oauth_identities_account
            ON oauth_identities(account_id);

            -- Who a fight was about.
            --
            -- A workspace used to be assumed to hold one person, so "since your
            -- last fight" compared whatever two analyses came last. That is
            -- true for an athlete and false for a coach, whose workspace holds
            -- a squad, and comparing two different fighters and calling the
            -- difference progress is not a fact about either of them.
            CREATE TABLE IF NOT EXISTS fighters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                archived INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(profile_id, name)
            );
            CREATE INDEX IF NOT EXISTS idx_fighters_profile ON fighters(profile_id);

            -- Who asked to be told when a paid plan opens.
            --
            -- Paid checkout is blocked during early access, so every button on
            -- a paid card led to the workspace the visitor already had. There
            -- was no way to say "this is the one I want" and no way to find out
            -- afterwards which plans anyone had wanted.
            --
            -- One row per account per plan: asking twice is the same request,
            -- not two, so the pair is unique and a repeat updates the time
            -- rather than inflating a count that would then read as demand.
            CREATE TABLE IF NOT EXISTS plan_interest (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL,
                plan_key TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(account_id, plan_key),
                FOREIGN KEY(account_id) REFERENCES accounts(id)
            );
            CREATE INDEX IF NOT EXISTS idx_plan_interest_plan ON plan_interest(plan_key);

            -- Traffic the analytics tag cannot see.
            --
            -- Consent Mode leaves analytics_storage denied until a visitor
            -- accepts cookies, and Google only turns denied-consent pings into
            -- reportable numbers once a property clears its modelling
            -- threshold - on the order of a thousand events a day. Below that,
            -- everyone who ignores the banner is simply absent from the
            -- reports, which on this site is nearly everyone.
            --
            -- This counts them: one row per day per path, a number that only
            -- goes up. There is deliberately no visitor column, no IP and no
            -- user agent, so a row cannot be tied to a person and needs no
            -- consent to keep. Adding any of those three would change that,
            -- and would make this the thing the banner exists to ask about.
            CREATE TABLE IF NOT EXISTS page_views (
                day TEXT NOT NULL,
                path TEXT NOT NULL,
                views INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(day, path)
            );
            CREATE INDEX IF NOT EXISTS idx_page_views_day ON page_views(day);

            -- Fight Camp (core/camp.py). New tables only; nothing existing
            -- changes. A mission is an assignment taken from a fight's drill,
            -- with the number it was meant to move, so a later fight can say
            -- whether it did.
            CREATE TABLE IF NOT EXISTS camp_missions (
                assignment_id INTEGER PRIMARY KEY,
                profile_id INTEGER NOT NULL,
                job_id TEXT NOT NULL,
                fighter TEXT NOT NULL,
                metric TEXT NOT NULL,
                measured REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(assignment_id) REFERENCES coach_assignments(id),
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );
            -- One uploaded training session and what the check found. The
            -- video itself is deleted once checked; only its fingerprint is
            -- kept, so the same clip cannot be counted twice.
            CREATE TABLE IF NOT EXISTS training_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                assignment_id INTEGER,
                video_sha256 TEXT NOT NULL,
                duration_seconds REAL,
                moving_share REAL,
                verdict TEXT NOT NULL,
                points INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );
            CREATE INDEX IF NOT EXISTS idx_training_sessions_profile ON training_sessions(profile_id, created_at);
            -- Every point ever given, and why. (reason, ref) is unique per
            -- profile, so an award can be attempted any number of times and
            -- is only ever made once.
            CREATE TABLE IF NOT EXISTS points_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                points INTEGER NOT NULL,
                reason TEXT NOT NULL,
                ref TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(profile_id, reason, ref),
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );
            -- A public link to one fight's stats-only card, made by its
            -- owner to post (warrioriq.eu/f/<token>). The token is kept as is,
            -- not as a digest like a coach link's: the page shows only what
            -- the owner chose to post, and they need the address again later.
            CREATE TABLE IF NOT EXISTS story_shares (
                token TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                profile_id INTEGER NOT NULL,
                side TEXT NOT NULL,
                corner TEXT,
                name TEXT,
                created_at TEXT NOT NULL,
                revoked_at TEXT,
                FOREIGN KEY(job_id) REFERENCES fights(job_id),
                FOREIGN KEY(profile_id) REFERENCES profiles(id)
            );
            CREATE INDEX IF NOT EXISTS idx_story_shares_job ON story_shares(job_id, profile_id);

            -- Athletes following athletes (core/social.py). 'pending' until a
            -- private profile's owner approves; a public profile accepts at once.
            CREATE TABLE IF NOT EXISTS follows (
                follower_profile_id INTEGER NOT NULL,
                followed_profile_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(follower_profile_id, followed_profile_id),
                FOREIGN KEY(follower_profile_id) REFERENCES profiles(id),
                FOREIGN KEY(followed_profile_id) REFERENCES profiles(id)
            );
            CREATE INDEX IF NOT EXISTS idx_follows_followed ON follows(followed_profile_id, status);
            -- Lookups made on most signed-in pages (audit 2026-10-14, #4).
            CREATE INDEX IF NOT EXISTS idx_fights_profile ON fights(profile_id, id);
            CREATE INDEX IF NOT EXISTS idx_sessions_account ON sessions(account_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);
            CREATE INDEX IF NOT EXISTS idx_points_ledger_profile ON points_ledger(profile_id);
            CREATE INDEX IF NOT EXISTS idx_camp_missions_profile ON camp_missions(profile_id);
            """
        )
        columns = {row[1] for row in con.execute("PRAGMA table_info(profiles)").fetchall()}
        if "video_path" not in columns:
            con.execute("ALTER TABLE profiles ADD COLUMN video_path TEXT")
        if "default_fighter" not in columns:
            con.execute("ALTER TABLE profiles ADD COLUMN default_fighter TEXT NOT NULL DEFAULT 'A'")
        if "allow_model_training" not in columns:
            con.execute("ALTER TABLE profiles ADD COLUMN allow_model_training INTEGER NOT NULL DEFAULT 0")
        # Public athlete profiles (core/social.py). Every existing profile is
        # private with no handle: nothing becomes visible that was not before.
        # show_email (2026-10-28): the athlete's choice to show their email on
        # their public page. Off for every existing profile, so nothing that
        # was private becomes visible.
        for column, definition in (("handle", "TEXT"), ("visibility", "TEXT NOT NULL DEFAULT 'private'"),
                                   ("bio", "TEXT NOT NULL DEFAULT ''"), ("gym", "TEXT NOT NULL DEFAULT ''"),
                                   ("show_email", "INTEGER NOT NULL DEFAULT 0")):
            if column not in columns:
                con.execute(f"ALTER TABLE profiles ADD COLUMN {column} {definition}")
        con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_profiles_handle ON profiles(handle) WHERE handle IS NOT NULL")
        # The fighter a coach pins to the top of Fight Camp and the Fight
        # library (owner, 2026-11-30). Nullable: nothing pinned until chosen.
        if "pinned_fighter_id" not in columns:
            con.execute("ALTER TABLE profiles ADD COLUMN pinned_fighter_id INTEGER")
        if "account_type" not in columns:
            # Athlete unless told otherwise: an existing workspace holds one
            # person's fights, and upgrading somebody to a coach account they
            # did not ask for would offer them seats they are not paying for.
            con.execute("ALTER TABLE profiles ADD COLUMN account_type TEXT NOT NULL DEFAULT 'athlete'")
        # A fighter's training profile (owner, 2026-11-30: "more personal
        # exercises"): stance, experience, what they train with and sessions a
        # week, given once on Fight Camp. All nullable - unknown until answered,
        # and a fighter with no answers gets the drills exactly as before.
        fighter_columns = {row[1] for row in con.execute("PRAGMA table_info(fighters)").fetchall()}
        for column in ("stance", "experience", "trains_with", "sessions_per_week"):
            if column not in fighter_columns:
                con.execute(f"ALTER TABLE fighters ADD COLUMN {column} "
                            f"{'INTEGER' if column == 'sessions_per_week' else 'TEXT'}")
        # Drills a coach writes for one fighter, shown before WarriorIQ's own.
        # Removed drills are kept (archived) so nothing a coach wrote vanishes
        # from the database by a mis-tap.
        con.execute("""
            CREATE TABLE IF NOT EXISTS coach_drills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                fighter_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                instructions TEXT NOT NULL DEFAULT '',
                archived INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_coach_drills_fighter ON coach_drills(profile_id, fighter_id)")
        story_columns = {row[1] for row in con.execute("PRAGMA table_info(story_shares)").fetchall()}
        if "on_profile_at" not in story_columns:
            # When the owner put this fight link on their athlete page; NULL
            # (every existing link) is not on it.
            con.execute("ALTER TABLE story_shares ADD COLUMN on_profile_at TEXT")
        fight_columns = {row[1] for row in con.execute("PRAGMA table_info(fights)").fetchall()}
        if "fighter_id" not in fight_columns:
            # Nullable on purpose: every fight analysed before the roster
            # existed has no owner, and guessing one would be inventing data.
            con.execute("ALTER TABLE fights ADD COLUMN fighter_id INTEGER")
        # The 6-digit confirmation code beside the link (2026-11-29): its keyed
        # hash, and how many wrong tries it has had. Nullable, so a link sent
        # before this works exactly as before.
        verification_columns = {row[1] for row in con.execute("PRAGMA table_info(email_verification_tokens)").fetchall()}
        if "code_hash" not in verification_columns:
            con.execute("ALTER TABLE email_verification_tokens ADD COLUMN code_hash TEXT")
        if "code_attempts" not in verification_columns:
            con.execute("ALTER TABLE email_verification_tokens ADD COLUMN code_attempts INTEGER NOT NULL DEFAULT 0")
        account_columns = {row[1] for row in con.execute("PRAGMA table_info(accounts)").fetchall()}
        if "plan_override" not in account_columns:
            con.execute("ALTER TABLE accounts ADD COLUMN plan_override TEXT")
        account_migrations = {
            "terms_version": "TEXT",
            "privacy_version": "TEXT",
            "policies_accepted_at": "TEXT",
            "age_confirmed_at": "TEXT",
            "guardian_approval_status": "TEXT NOT NULL DEFAULT 'not_applicable'",
            "marketing_consent": "INTEGER NOT NULL DEFAULT 0",
            "marketing_consent_at": "TEXT",
            # The weekly progress email (app/weekly_email.py, 2026-11-26): on
            # unless turned off in Settings. Only the account's own training.
            "weekly_email": "INTEGER NOT NULL DEFAULT 1",
            # Mail that could not be delivered to this address (core/bounces.py,
            # 2026-12-01): "invalid" (no such mailbox - most likely mistyped),
            # "blocked" (refused or filtered by the receiving server) or "full".
            # NULL for every existing account; cleared when the address changes
            # or is confirmed by a code typed from it.
            # Who invited this account (core/referrals.py, 2026-12-01): an
            # account id, set once at sign-up through an invite link. NULL for
            # every existing account and anyone who signed up without one.
            "referred_by": "INTEGER",
            "email_bounce_kind": "TEXT",
            "email_bounce_at": "TEXT",
            "email_bounce_detail": "TEXT",
            "cookie_analytics": "INTEGER NOT NULL DEFAULT 0",
            "cookie_marketing": "INTEGER NOT NULL DEFAULT 0",
            "account_status": "TEXT NOT NULL DEFAULT 'active'",
            "stripe_customer_id": "TEXT",
            "stripe_subscription_id": "TEXT",
            "subscription_status": "TEXT",
            "subscription_period_end": "TEXT",
            "subscription_cancelled_at": "TEXT",
            "email_verified_at": "TEXT",
            "password_login_enabled": "INTEGER NOT NULL DEFAULT 1",
            # Optional two-step sign-in (core/two_factor.py, 2026-11-12). All
            # nullable: an account without a secret signs in exactly as before.
            "totp_secret": "TEXT",
            "totp_enabled_at": "TEXT",
            "totp_last_step": "INTEGER",
            "recovery_codes": "TEXT",
            # When a plan given from the admin page ends (owner, 2026-11-16).
            # NULL, as on every existing grant, means it has no end date.
            "plan_override_until": "TEXT",
        }
        for column, definition in account_migrations.items():
            if column not in account_columns:
                con.execute(f"ALTER TABLE accounts ADD COLUMN {column} {definition}")
        interest_columns = {row[1] for row in con.execute("PRAGMA table_info(plan_interest)").fetchall()}
        # What the administrator decided about a plan request: NULL while it
        # waits, then "granted", "declined" or "closed" (another of the same
        # person's requests was granted). Asking again reopens it.
        if "decision" not in interest_columns:
            con.execute("ALTER TABLE plan_interest ADD COLUMN decision TEXT")
        if "decided_at" not in interest_columns:
            con.execute("ALTER TABLE plan_interest ADD COLUMN decided_at TEXT")
        session_columns = {row[1] for row in con.execute("PRAGMA table_info(sessions)").fetchall()}
        if "device_label" not in session_columns:
            # "Chrome on Windows": a coarse label for the signed-in devices
            # list. Never the raw user agent and never an address.
            con.execute("ALTER TABLE sessions ADD COLUMN device_label TEXT")
        con.execute(
            """CREATE TABLE IF NOT EXISTS two_factor_challenges (
                   token_hash TEXT PRIMARY KEY,
                   account_id INTEGER NOT NULL,
                   next_path TEXT NOT NULL,
                   attempts INTEGER NOT NULL DEFAULT 0,
                   created_at TEXT NOT NULL,
                   expires_at TEXT NOT NULL,
                   FOREIGN KEY(account_id) REFERENCES accounts(id)
               )"""
        )
        # A coach seeing an athlete's own fights, with the athlete's consent
        # (owner's brief, 2026-11-14). The coach invites; the athlete, signed
        # in, accepts; either side can end it. Only the token's digest is kept.
        con.execute(
            """CREATE TABLE IF NOT EXISTS coach_links (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   coach_profile_id INTEGER NOT NULL,
                   athlete_profile_id INTEGER,
                   invite_email TEXT NOT NULL DEFAULT '',
                   token_hash TEXT UNIQUE NOT NULL,
                   status TEXT NOT NULL DEFAULT 'pending',
                   created_at TEXT NOT NULL,
                   expires_at TEXT NOT NULL,
                   responded_at TEXT,
                   ended_at TEXT,
                   FOREIGN KEY(coach_profile_id) REFERENCES profiles(id),
                   FOREIGN KEY(athlete_profile_id) REFERENCES profiles(id)
               )"""
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_coach_links_coach ON coach_links(coach_profile_id, status)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_coach_links_athlete ON coach_links(athlete_profile_id, status)")
        # A linked coach's notes on an athlete, or on one of their fights. The
        # athlete sees them too.
        con.execute(
            """CREATE TABLE IF NOT EXISTS coach_notes (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   coach_profile_id INTEGER NOT NULL,
                   athlete_profile_id INTEGER NOT NULL,
                   job_id TEXT,
                   body TEXT NOT NULL,
                   created_at TEXT NOT NULL,
                   FOREIGN KEY(coach_profile_id) REFERENCES profiles(id),
                   FOREIGN KEY(athlete_profile_id) REFERENCES profiles(id)
               )"""
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_coach_notes_athlete ON coach_notes(athlete_profile_id, id)")
        # Gyms and organisations (owner's brief, 2026-11-14). People join only
        # by accepting an invitation while signed in; an athlete who joins
        # lets the gym's coaches read their reports, and can leave at any time.
        con.execute(
            """CREATE TABLE IF NOT EXISTS organisations (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   name TEXT NOT NULL,
                   owner_profile_id INTEGER NOT NULL,
                   created_at TEXT NOT NULL,
                   FOREIGN KEY(owner_profile_id) REFERENCES profiles(id)
               )"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS org_members (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   org_id INTEGER NOT NULL,
                   profile_id INTEGER,
                   role TEXT NOT NULL,
                   status TEXT NOT NULL DEFAULT 'pending',
                   invite_email TEXT NOT NULL DEFAULT '',
                   token_hash TEXT UNIQUE,
                   created_at TEXT NOT NULL,
                   expires_at TEXT,
                   responded_at TEXT,
                   ended_at TEXT,
                   FOREIGN KEY(org_id) REFERENCES organisations(id),
                   FOREIGN KEY(profile_id) REFERENCES profiles(id)
               )"""
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_org_members_org ON org_members(org_id, status)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_org_members_profile ON org_members(profile_id, status)")
        # A browser waiting for an email link to be opened on another device
        # (owner, 2026-11-16: "if I am on my PC and I accept it on my phone, I
        # want to continue on my PC where I left off"). Only a digest of the
        # browser's waiting cookie is kept; rows are an hour's worth at most.
        con.execute(
            """CREATE TABLE IF NOT EXISTS auth_waits (
                   wait_hash TEXT PRIMARY KEY,
                   kind TEXT NOT NULL,
                   account_id INTEGER,
                   next_path TEXT NOT NULL DEFAULT '/camp',
                   link_hash TEXT,
                   created_at TEXT NOT NULL,
                   done_at TEXT,
                   claimed_at TEXT
               )"""
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_auth_waits_account ON auth_waits(account_id, kind)")
        # Which coach set a training objective, when a linked coach did. Null
        # for the athlete's own (every existing row).
        assignment_columns = {row[1] for row in con.execute("PRAGMA table_info(coach_assignments)").fetchall()}
        if "assigned_by_profile_id" not in assignment_columns:
            con.execute("ALTER TABLE coach_assignments ADD COLUMN assigned_by_profile_id INTEGER")
        fight_columns = {row[1] for row in con.execute("PRAGMA table_info(fights)").fetchall()}
        if "video_delete_after" not in fight_columns:
            con.execute("ALTER TABLE fights ADD COLUMN video_delete_after TEXT")
        if "video_deleted_at" not in fight_columns:
            con.execute("ALTER TABLE fights ADD COLUMN video_deleted_at TEXT")
        # Optional names the athlete gives a fight (audit 2026-10-14, #30):
        # the library titled fights by their file name ("3.mp4"). Nullable, so
        # every existing fight keeps working and is titled "Sport · Date".
        if "event_name" not in fight_columns:
            con.execute("ALTER TABLE fights ADD COLUMN event_name TEXT")
        if "opponent_name" not in fight_columns:
            con.execute("ALTER TABLE fights ADD COLUMN opponent_name TEXT")
        # Large uploads stored the form's default object as these names until
        # 2026-10-20 ("annotation=str required=False ..."). Not a name anyone
        # typed: cleared, so the fight is called "Opponent" again.
        for column in ("event_name", "opponent_name"):
            con.execute(f"UPDATE fights SET {column}=NULL WHERE {column} LIKE 'annotation=%'")
        # How much video an analysis covered, for plans counted in video
        # minutes (audit 2026-10-14, #51). Nullable: rows written before it,
        # and analyses counted per day or month, carry none.
        usage_columns = {row[1] for row in con.execute("PRAGMA table_info(analysis_usage)").fetchall()}
        if "video_seconds" not in usage_columns:
            con.execute("ALTER TABLE analysis_usage ADD COLUMN video_seconds REAL")
        acceptance_columns = {row[1] for row in con.execute("PRAGMA table_info(legal_acceptances)").fetchall()}
        if "current_status" not in acceptance_columns:
            con.execute("ALTER TABLE legal_acceptances ADD COLUMN current_status TEXT NOT NULL DEFAULT 'accepted'")
        row = con.execute("SELECT id FROM profiles ORDER BY id LIMIT 1").fetchone()
        if row is None:
            now = datetime.now(timezone.utc).isoformat()
            con.execute(
                "INSERT INTO profiles(display_name, photo_path, video_path, notes, created_at, updated_at) VALUES(?,?,?,?,?,?)",
                (SETTINGS.default_profile_name, None, None, "", now, now),
            )


def get_profile(profile_id: int = 1) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute("SELECT * FROM profiles WHERE id=?", (profile_id,)).fetchone()
        return dict(row) if row else None


def set_pinned_fighter(profile_id: int, fighter_id: int | None) -> None:
    init_db()
    with connection() as con:
        con.execute("UPDATE profiles SET pinned_fighter_id=? WHERE id=?",
                    (None if fighter_id is None else int(fighter_id), int(profile_id)))


def update_profile(
    profile_id: int,
    display_name: str,
    photo_path: str | None = None,
    video_path: str | None = None,
    notes: str = "",
    default_fighter: str = "A",
    allow_model_training: bool | None = None,
) -> dict:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        current = con.execute("SELECT * FROM profiles WHERE id=?", (profile_id,)).fetchone()
        if current is None:
            con.execute(
                "INSERT INTO profiles(id, display_name, photo_path, video_path, notes, default_fighter, allow_model_training, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (profile_id, display_name, photo_path, video_path, notes, default_fighter, int(bool(allow_model_training)), now, now),
            )
        else:
            con.execute(
                """UPDATE profiles SET display_name=?, photo_path=COALESCE(?,photo_path),
                   video_path=COALESCE(?,video_path), notes=?, default_fighter=?,
                   allow_model_training=COALESCE(?,allow_model_training), updated_at=? WHERE id=?""",
                (
                    display_name, photo_path, video_path, notes, default_fighter,
                    None if allow_model_training is None else int(bool(allow_model_training)), now, profile_id,
                ),
            )
    return get_profile(profile_id) or {}


def list_fight_report_paths() -> list[str]:
    """Every saved fight's report path, for maintenance that works per fight folder."""
    init_db()
    with connection() as con:
        return [row[0] for row in con.execute("SELECT report_path FROM fights WHERE report_path<>''").fetchall()]


def save_fight(
    job_id: str,
    profile_id: int,
    original_name: str,
    video_path: str,
    report_path: str,
    fight_type: str,
    ruleset: str,
    analysis_target: str,
    summary: dict,
    video_delete_after: str | None = None,
    fighter_id: int | None = None,
    event_name: str | None = None,
    opponent_name: str | None = None,
) -> None:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            """
            INSERT INTO fights(job_id, profile_id, original_name, video_path, report_path,
                               fight_type, ruleset, analysis_target, created_at, summary_json, video_delete_after,
                               fighter_id, event_name, opponent_name)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(job_id) DO UPDATE SET
                report_path=excluded.report_path,
                summary_json=excluded.summary_json,
                event_name=COALESCE(fights.event_name, excluded.event_name),
                opponent_name=COALESCE(fights.opponent_name, excluded.opponent_name)
            """,
            (
                job_id,
                profile_id,
                original_name,
                video_path,
                report_path,
                fight_type,
                ruleset,
                analysis_target,
                now,
                json.dumps(summary),
                video_delete_after,
                fighter_id,
                clean_fight_name(event_name),
                clean_fight_name(opponent_name),
            ),
        )


FIGHT_NAME_MAX = 80


def clean_fight_name(value: str | None) -> str | None:
    """An event or opponent name as stored: one line, trimmed, or None."""
    if value is not None and not isinstance(value, str):
        return None    # a form default object, never a name (2026-10-20)
    text = " ".join(str(value or "").split())[:FIGHT_NAME_MAX]
    if text.startswith("annotation="):
        return None    # one already stored that way, in a job's saved state
    return text or None


def set_fight_details(job_id: str, profile_id: int, event_name: str | None, opponent_name: str | None) -> bool:
    """Name a saved fight's event and opponent. Only the owner's fight; True when one was updated."""
    init_db()
    with connection() as con:
        cursor = con.execute(
            "UPDATE fights SET event_name=?, opponent_name=? WHERE job_id=? AND profile_id=?",
            (clean_fight_name(event_name), clean_fight_name(opponent_name), job_id, int(profile_id)))
        return cursor.rowcount > 0


def list_fights(profile_id: int = 1) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute(
            # The fighter's name travels with the fight so callers never have
            # to look it up per row.
            "SELECT fights.*, fighters.name AS fighter_name "
            "FROM fights LEFT JOIN fighters ON fighters.id = fights.fighter_id "
            "WHERE fights.profile_id=? ORDER BY fights.id DESC",
            (profile_id,),
        ).fetchall()
    fights = []
    for row in rows:
        item = dict(row)
        try:
            item["summary"] = json.loads(item.pop("summary_json") or "{}")
        except Exception:
            item["summary"] = {}
        fights.append(item)
    return fights


def list_all_fight_storage() -> list[dict]:
    """Internal cleanup inventory; never expose this across account boundaries."""
    init_db()
    with connection() as con:
        rows = con.execute("SELECT job_id,profile_id,video_path,report_path FROM fights").fetchall()
    return [dict(row) for row in rows]


def get_fight(job_id: str) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute("SELECT * FROM fights WHERE job_id=?", (job_id,)).fetchone()
    if not row:
        return None
    item = dict(row)
    try:
        item["summary"] = json.loads(item.pop("summary_json") or "{}")
    except Exception:
        item["summary"] = {}
    return item


def delete_fight(job_id: str) -> dict | None:
    fight = get_fight(job_id)
    if fight is None:
        return None
    with connection() as con:
        _remove_annotation_sequences(con, job_id)
        con.execute("DELETE FROM annotations WHERE job_id=?", (job_id,))
        con.execute("DELETE FROM fight_reviews WHERE job_id=?", (job_id,))
        con.execute("DELETE FROM report_shares WHERE job_id=?", (job_id,))
        con.execute("DELETE FROM story_shares WHERE job_id=?", (job_id,))
        con.execute("DELETE FROM legal_acceptances WHERE resource_id=?", (job_id,))
        con.execute("DELETE FROM fights WHERE job_id=?", (job_id,))
    return fight


def mark_fight_video_deleted(job_id: str, profile_id: int) -> dict | None:
    """Detach the original video while preserving its generated report."""
    fight = get_fight(job_id)
    if fight is None or int(fight["profile_id"]) != int(profile_id):
        return None
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            "UPDATE fights SET video_deleted_at=?,video_path='' WHERE job_id=? AND profile_id=?",
            (now, job_id, int(profile_id)),
        )
    fight["video_deleted_at"] = now
    return fight


def list_expired_fight_videos(now: datetime | None = None) -> list[dict]:
    moment = (now or datetime.now(timezone.utc)).isoformat()
    init_db()
    with connection() as con:
        rows = con.execute(
            """SELECT * FROM fights WHERE video_path<>'' AND video_deleted_at IS NULL
               AND video_delete_after IS NOT NULL AND video_delete_after<=? ORDER BY id""",
            (moment,),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["summary"] = json.loads(item.pop("summary_json") or "{}")
        result.append(item)
    return result


def save_annotation(job_id: str, event_time: float, ruleset: str, predicted: dict, corrected: dict) -> int:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            """INSERT INTO annotations(job_id,event_time,ruleset,predicted_json,corrected_json,created_at,updated_at)
               VALUES(?,?,?,?,?,?,?) ON CONFLICT(job_id,event_time) DO UPDATE SET
               ruleset=excluded.ruleset,corrected_json=excluded.corrected_json,
               updated_at=excluded.updated_at""",
            (job_id, float(event_time), ruleset, json.dumps(predicted), json.dumps(corrected), now, now),
        )
        row = con.execute("SELECT id FROM annotations WHERE job_id=? AND event_time=?", (job_id, float(event_time))).fetchone()
        return int(row[0])


def set_annotation_sequence(annotation_id: int, sequence_path: str | None) -> None:
    with connection() as con:
        con.execute("UPDATE annotations SET sequence_path=? WHERE id=?", (sequence_path, annotation_id))


def list_annotations() -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute("SELECT * FROM annotations ORDER BY id DESC").fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["predicted"] = json.loads(item.pop("predicted_json"))
        item["corrected"] = json.loads(item.pop("corrected_json"))
        result.append(item)
    return result


def get_annotations(job_id: str) -> list[dict]:
    return [item for item in list_annotations() if item["job_id"] == job_id]


def is_strike_check(annotation: dict) -> bool:
    """A one-tap answer on a counted strike, not a full correction.

    It names a family ("kick"), never a technique, so it must stay out of
    training sequences and technique-accuracy figures, which both read the
    technique as a class label.
    """
    return (annotation.get("corrected") or {}).get("source") == "strike_check"


def is_down_check(annotation: dict) -> bool:
    """A one-tap answer on who went down at a moment, not a strike label.

    It has no technique at all, so like is_strike_check it must stay out of
    training sequences and technique-accuracy figures.
    """
    return (annotation.get("corrected") or {}).get("source") == "down_check"


def record_legal_acceptance(
    kind: str,
    policy_version: str,
    *,
    profile_id: int | None = None,
    guest_id: str | None = None,
    resource_id: str | None = None,
    metadata: dict | None = None,
    current_status: str = "accepted",
) -> int:
    if not profile_id and not guest_id:
        raise ValueError("A profile or guest identifier is required")
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            """INSERT INTO legal_acceptances(
                   profile_id,guest_id,kind,policy_version,resource_id,accepted_at,metadata_json,current_status
               ) VALUES(?,?,?,?,?,?,?,?)""",
            (
                profile_id, guest_id, kind[:80], policy_version[:40], resource_id, now,
                json.dumps(metadata or {}), current_status[:24],
            ),
        )
        return int(cursor.lastrowid)


def list_legal_acceptances(*, profile_id: int | None = None, guest_id: str | None = None) -> list[dict]:
    init_db()
    if profile_id is None and guest_id is None:
        return []
    field, value = ("profile_id", profile_id) if profile_id is not None else ("guest_id", guest_id)
    with connection() as con:
        rows = con.execute(
            f"SELECT * FROM legal_acceptances WHERE {field}=? ORDER BY id DESC", (value,)
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
        result.append(item)
    return result


def delete_legal_acceptances_for_resource(resource_id: str) -> None:
    init_db()
    with connection() as con:
        con.execute("DELETE FROM legal_acceptances WHERE resource_id=?", (resource_id,))


def get_fight_review(job_id: str) -> dict:
    init_db()
    with connection() as con:
        row = con.execute("SELECT * FROM fight_reviews WHERE job_id=?", (job_id,)).fetchone()
    return dict(row) if row else {"job_id": job_id, "status": "in_progress", "completed_at": None}


def set_fight_review(job_id: str, profile_id: int, complete: bool) -> dict:
    """Record the owner's explicit full-video review declaration."""
    return set_fight_review_status(job_id, profile_id, "complete" if complete else "in_progress")


def set_fight_review_status(job_id: str, profile_id: int, status: str) -> dict:
    """Record scorecard-only or full-dataset human review completion."""
    if status not in {"in_progress", "scorecard_complete", "complete"}:
        raise ValueError("Invalid fight review status")
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    completed_at = now if status in {"scorecard_complete", "complete"} else None
    with connection() as con:
        con.execute(
            """INSERT INTO fight_reviews(job_id,profile_id,status,updated_at,completed_at)
               VALUES(?,?,?,?,?) ON CONFLICT(job_id) DO UPDATE SET
               status=excluded.status,updated_at=excluded.updated_at,
               completed_at=excluded.completed_at""",
            (job_id, int(profile_id), status, now, completed_at),
        )
    return get_fight_review(job_id)


def create_account(email: str, password_hash: str) -> dict:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        if con.execute("SELECT id FROM accounts WHERE email=?", (email,)).fetchone():
            raise ValueError("An account with that email already exists.")
        first_account = con.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 0
        if first_account:
            profile_id = int(con.execute("SELECT id FROM profiles ORDER BY id LIMIT 1").fetchone()[0])
        else:
            cursor = con.execute(
                "INSERT INTO profiles(display_name,photo_path,video_path,notes,default_fighter,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                ("My Athlete", None, None, "", "A", now, now),
            )
            profile_id = int(cursor.lastrowid)
        cursor = con.execute(
            "INSERT INTO accounts(email,password_hash,profile_id,plan,credits,created_at) VALUES(?,?,?,?,?,?)",
            (email, password_hash, profile_id, "free", 1, now),
        )
        account_id = int(cursor.lastrowid)
    return get_account(account_id) or {}


def create_oauth_account(
    provider: str,
    subject: str,
    email: str,
    password_hash: str,
    display_name: str | None = None,
) -> dict:
    """Atomically create a social-only account and bind its stable provider ID."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        linked = con.execute(
            """SELECT oauth_identities.account_id,accounts.account_status
               FROM oauth_identities JOIN accounts ON accounts.id=oauth_identities.account_id
               WHERE oauth_identities.provider=? AND oauth_identities.subject=?""",
            (provider, subject),
        ).fetchone()
        if linked:
            if linked["account_status"] != "active":
                raise ValueError("This WarriorIQ account is not currently available.")
            account_id = int(linked["account_id"])
        else:
            if con.execute("SELECT id FROM accounts WHERE email=?", (email,)).fetchone():
                raise ValueError(
                    "A WarriorIQ account already uses this email. Sign in with its password first to protect that account."
                )
            first_account = con.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 0
            if first_account:
                profile_id = int(con.execute("SELECT id FROM profiles ORDER BY id LIMIT 1").fetchone()[0])
                if display_name:
                    con.execute(
                        "UPDATE profiles SET display_name=?,updated_at=? WHERE id=?",
                        (display_name, now, profile_id),
                    )
            else:
                cursor = con.execute(
                    "INSERT INTO profiles(display_name,photo_path,video_path,notes,default_fighter,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                    (display_name or "My Athlete", None, None, "", "A", now, now),
                )
                profile_id = int(cursor.lastrowid)
            cursor = con.execute(
                """INSERT INTO accounts(
                       email,password_hash,password_login_enabled,profile_id,plan,credits,created_at
                   ) VALUES(?,?,?,?,?,?,?)""",
                (email, password_hash, 0, profile_id, "free", 1, now),
            )
            account_id = int(cursor.lastrowid)
            con.execute(
                """INSERT INTO oauth_identities(
                       provider,subject,account_id,email_at_link,created_at,updated_at
                   ) VALUES(?,?,?,?,?,?)""",
                (provider, subject, account_id, email, now, now),
            )
    return get_account(account_id) or {}


def get_account(account_id: int) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute("SELECT * FROM accounts WHERE id=?", (account_id,)).fetchone()
    return dict(row) if row else None


def get_account_by_email(email: str) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute("SELECT * FROM accounts WHERE email=?", (email,)).fetchone()
    return dict(row) if row else None


def set_referred_by(account_id: int, inviter_id: int) -> bool:
    """Record who invited a new account, once; never itself, never an unknown inviter."""
    if int(account_id) == int(inviter_id):
        return False
    init_db()
    with connection() as con:
        inviter = con.execute("SELECT id FROM accounts WHERE id=? AND account_status='active'",
                              (int(inviter_id),)).fetchone()
        if inviter is None:
            return False
        changed = con.execute("UPDATE accounts SET referred_by=? WHERE id=? AND referred_by IS NULL",
                              (int(inviter_id), int(account_id))).rowcount
    return bool(changed)


def referred_accounts(inviter_id: int) -> list[dict]:
    """Accounts this one invited: id, profile, confirmed email, and whether they have a saved fight."""
    init_db()
    with connection() as con:
        rows = con.execute(
            """SELECT a.id, a.profile_id, a.email_verified_at, a.account_status,
                      EXISTS(SELECT 1 FROM fights f WHERE f.profile_id = a.profile_id) AS has_fight
               FROM accounts a WHERE a.referred_by=? ORDER BY a.id""", (int(inviter_id),)).fetchall()
    return [dict(row) for row in rows]


def referral_inviter_ids() -> list[int]:
    """Every account that has invited someone."""
    init_db()
    with connection() as con:
        rows = con.execute("SELECT DISTINCT referred_by FROM accounts WHERE referred_by IS NOT NULL").fetchall()
    return [int(row[0]) for row in rows]


def points_since(profile_id: int, reason: str, since: str) -> int:
    """How many ledger entries of one reason a profile got since ``since``."""
    init_db()
    with connection() as con:
        return int(con.execute("SELECT COUNT(*) FROM points_ledger WHERE profile_id=? AND reason=? AND created_at>=?",
                               (int(profile_id), reason, since)).fetchone()[0])


BOUNCE_KINDS = ("invalid", "blocked", "full")


def record_email_bounce(email: str, kind: str, detail: str = "") -> int | None:
    """Mark the account using ``email`` as undeliverable; its id, or None if no account.

    A later, more certain verdict replaces an earlier one; "full" (a temporary
    state) never replaces "invalid" or "blocked".
    """
    if kind not in BOUNCE_KINDS:
        return None
    address = str(email or "").strip().lower()
    if not address:
        return None
    account = get_account_by_email(address)
    if not account:
        return None
    if kind == "full" and account.get("email_bounce_kind") in {"invalid", "blocked"}:
        return int(account["id"])
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute("UPDATE accounts SET email_bounce_kind=?,email_bounce_at=?,email_bounce_detail=? WHERE id=?",
                    (kind, now, str(detail or "")[:200], int(account["id"])))
    return int(account["id"])


def clear_email_bounce(account_id: int) -> None:
    init_db()
    with connection() as con:
        con.execute("UPDATE accounts SET email_bounce_kind=NULL,email_bounce_at=NULL,email_bounce_detail=NULL "
                    "WHERE id=?", (int(account_id),))


def correct_unverified_email(account_id: int, new_email: str) -> bool:
    """Put right a mistyped address on an account that has never confirmed one.

    Owner, 2026-12-21: a new account typed its address wrong, never got the
    code, and was lost. Nothing is taken from anyone: the old address was never
    confirmed, and the new one is confirmed only by the code sent to it. False
    when the account is already confirmed or the address belongs to another account.
    """
    init_db()
    address = str(new_email or "").strip().lower()
    with connection() as con:
        con.execute("BEGIN IMMEDIATE")
        if con.execute("SELECT 1 FROM accounts WHERE email=? AND id<>?", (address, int(account_id))).fetchone():
            return False
        changed = con.execute(
            "UPDATE accounts SET email=?,email_bounce_kind=NULL,email_bounce_at=NULL,email_bounce_detail=NULL "
            "WHERE id=? AND email_verified_at IS NULL", (address, int(account_id)))
        if changed.rowcount != 1:
            return False
        # Codes and links sent to the wrong address stop working.
        con.execute("DELETE FROM email_verification_tokens WHERE account_id=?", (int(account_id),))
    return True


def get_account_for_oauth_identity(provider: str, subject: str) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute(
            """SELECT accounts.* FROM oauth_identities
               JOIN accounts ON accounts.id=oauth_identities.account_id
               WHERE oauth_identities.provider=? AND oauth_identities.subject=?
               AND accounts.account_status='active'""",
            (provider, subject),
        ).fetchone()
    return dict(row) if row else None


def link_oauth_identity(provider: str, subject: str, account_id: int, email: str | None) -> None:
    """Bind a provider identity to an account that already exists.

    Only ever called for an address the provider itself has verified. The
    caller owns that check: without it, anyone able to register a victim's
    address at any provider could walk into their WarriorIQ account.
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            """INSERT INTO oauth_identities(provider,subject,account_id,email_at_link,created_at,updated_at)
               VALUES(?,?,?,?,?,?)
               ON CONFLICT(provider,subject) DO UPDATE SET
                 account_id=excluded.account_id, email_at_link=excluded.email_at_link,
                 updated_at=excluded.updated_at""",
            (provider, subject, int(account_id), email, now, now),
        )


def list_oauth_identities(account_id: int) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute(
            """SELECT provider,subject,email_at_link,created_at,updated_at
               FROM oauth_identities WHERE account_id=? ORDER BY created_at""",
            (int(account_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def policies_outdated(account) -> bool:
    """Whether this account accepted an older policy version than the current one.

    Signing in is not the moment to collect consent: at the login form nobody
    has been identified yet, so there is nothing to compare against and the
    only option is to ask everybody every time. The account row already carries
    the version it accepted, so the question can be asked once, of the people
    it actually applies to, after they are known.
    """
    if not account:
        return False
    try:
        accepted = account["terms_version"]
    except (KeyError, IndexError, TypeError):
        accepted = None
    # Never accepted anything recorded - an account predating the field - is not
    # treated as outdated: it is not evidence that the policy moved.
    return bool(accepted) and str(accepted) != str(SETTINGS.policy_version)


def record_policy_reacceptance(account_id: int) -> dict:
    """Bring an account up to the current policy version."""
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            """UPDATE accounts SET terms_version=?,privacy_version=?,policies_accepted_at=?
               WHERE id=?""",
            (SETTINGS.policy_version, SETTINGS.policy_version, now, int(account_id)),
        )
    return get_account(account_id) or {}


def record_account_signup_acceptance(
    account_id: int,
    *,
    terms_version: str,
    privacy_version: str,
    marketing_consent: bool,
    guardian_approval_status: str = "not_applicable",
) -> dict:
    """Persist the account contract and optional marketing choice separately.

    ``guardian_approval_status`` is "not_applicable" for an adult and
    "pending_guardian" for someone under the minimum age, until a parent or
    guardian approves (set_guardian_approval_status).
    """
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            """UPDATE accounts SET terms_version=?,privacy_version=?,policies_accepted_at=?,
               age_confirmed_at=?,guardian_approval_status=?,
               marketing_consent=?,marketing_consent_at=? WHERE id=?""",
            (
                terms_version, privacy_version, now, now, guardian_approval_status,
                int(marketing_consent), now if marketing_consent else None, int(account_id),
            ),
        )
    return get_account(account_id) or {}


def set_guardian_approval_status(account_id: int, status: str) -> dict:
    """Record a parent or guardian's answer for an account under the minimum age."""
    with connection() as con:
        con.execute("UPDATE accounts SET guardian_approval_status=? WHERE id=?", (status, int(account_id)))
    return get_account(account_id) or {}


def update_marketing_consent(account_id: int, enabled: bool) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            "UPDATE accounts SET marketing_consent=?,marketing_consent_at=? WHERE id=?",
            (int(enabled), now, int(account_id)),
        )
    return get_account(account_id) or {}


def update_weekly_email(account_id: int, enabled: bool) -> None:
    with connection() as con:
        con.execute("UPDATE accounts SET weekly_email=? WHERE id=?", (int(bool(enabled)), int(account_id)))


def unverified_account_ids_between(since: str, until: str) -> list[int]:
    """Active accounts that signed up in [since, until) and never confirmed their email."""
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT id FROM accounts WHERE email_verified_at IS NULL AND account_status='active' "
            "AND email IS NOT NULL AND email<>'' AND created_at>=? AND created_at<? ORDER BY id",
            (since, until)).fetchall()
    return [int(row[0]) for row in rows]


def new_account_ids_between(since: str, until: str) -> list[int]:
    """Active accounts that agreed to product emails and signed up in [since, until)."""
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT id FROM accounts WHERE marketing_consent=1 AND account_status='active' "
            "AND email IS NOT NULL AND email<>'' AND created_at>=? AND created_at<? ORDER BY id",
            (since, until)).fetchall()
    return [int(row[0]) for row in rows]


def weekly_email_account_ids() -> list[int]:
    """Active accounts with an address that have not turned the weekly email off."""
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT id FROM accounts WHERE weekly_email=1 AND account_status='active' "
            "AND email IS NOT NULL AND email<>'' ORDER BY id").fetchall()
    return [int(row[0]) for row in rows]


def update_cookie_preferences(account_id: int, *, analytics: bool, marketing: bool) -> dict:
    with connection() as con:
        con.execute(
            "UPDATE accounts SET cookie_analytics=?,cookie_marketing=? WHERE id=?",
            (int(analytics), int(marketing), int(account_id)),
        )
    return get_account(account_id) or {}


def revoke_account_sessions(account_id: int, keep_token_hash: str | None = None) -> int:
    with connection() as con:
        if keep_token_hash:
            cursor = con.execute(
                "DELETE FROM sessions WHERE account_id=? AND token_hash<>?",
                (int(account_id), keep_token_hash),
            )
        else:
            cursor = con.execute("DELETE FROM sessions WHERE account_id=?", (int(account_id),))
        return int(cursor.rowcount)


def list_account_sessions(account_id: int, current_token_hash: str | None = None) -> list[dict]:
    """The account's live sessions, newest first, with this browser's marked."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        rows = con.execute(
            "SELECT id,token_hash,created_at,device_label FROM sessions "
            "WHERE account_id=? AND expires_at>? ORDER BY created_at DESC",
            (int(account_id), now),
        ).fetchall()
    return [{"id": int(r["id"]), "created_at": r["created_at"], "device": r["device_label"] or "Unknown device",
             "current": bool(current_token_hash and r["token_hash"] == current_token_hash)} for r in rows]


def revoke_session_by_id(account_id: int, session_id: int) -> bool:
    """Sign one session out. Scoped to the account, so one person's id never reaches another's."""
    with connection() as con:
        cursor = con.execute("DELETE FROM sessions WHERE id=? AND account_id=?", (int(session_id), int(account_id)))
        return cursor.rowcount == 1


# --- Optional two-step sign-in (core/two_factor.py) -------------------------

def two_factor_row(account_id: int) -> dict:
    init_db()
    with connection() as con:
        row = con.execute(
            "SELECT totp_secret,totp_enabled_at,totp_last_step,recovery_codes FROM accounts WHERE id=?",
            (int(account_id),),
        ).fetchone()
    if not row:
        return {"secret": None, "enabled": False, "enabled_at": None, "last_step": None, "recovery": []}
    try:
        recovery = json.loads(row["recovery_codes"]) if row["recovery_codes"] else []
    except (TypeError, ValueError):
        recovery = []
    return {"secret": row["totp_secret"], "enabled": bool(row["totp_enabled_at"]),
            "enabled_at": row["totp_enabled_at"],
            "last_step": row["totp_last_step"], "recovery": recovery if isinstance(recovery, list) else []}


def begin_two_factor_setup(account_id: int, sealed_secret: str) -> None:
    """Keep a secret that is not yet switched on (enabled_at stays empty until a code proves the app has it)."""
    with connection() as con:
        con.execute(
            "UPDATE accounts SET totp_secret=?,totp_enabled_at=NULL,totp_last_step=NULL,recovery_codes=NULL WHERE id=?",
            (sealed_secret, int(account_id)),
        )


def enable_two_factor(account_id: int, step: int, recovery_hashes: list[str]) -> bool:
    with connection() as con:
        cursor = con.execute(
            "UPDATE accounts SET totp_enabled_at=?,totp_last_step=?,recovery_codes=? "
            "WHERE id=? AND totp_secret IS NOT NULL AND totp_enabled_at IS NULL",
            (datetime.now(timezone.utc).isoformat(), int(step), json.dumps(recovery_hashes), int(account_id)),
        )
        return cursor.rowcount == 1


def disable_two_factor(account_id: int) -> None:
    with connection() as con:
        con.execute(
            "UPDATE accounts SET totp_secret=NULL,totp_enabled_at=NULL,totp_last_step=NULL,recovery_codes=NULL WHERE id=?",
            (int(account_id),),
        )


def use_two_factor_step(account_id: int, step: int) -> bool:
    """Take a time step once. False if it, or a later one, was already used: the replay guard."""
    with connection() as con:
        cursor = con.execute(
            "UPDATE accounts SET totp_last_step=? WHERE id=? AND (totp_last_step IS NULL OR totp_last_step<?)",
            (int(step), int(account_id), int(step)),
        )
        return cursor.rowcount == 1


def use_recovery_code(account_id: int, code_hash: str) -> bool:
    """Spend one recovery code. Atomic: two requests with the same code cannot both succeed."""
    with connection() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT recovery_codes FROM accounts WHERE id=?", (int(account_id),)).fetchone()
        try:
            codes = json.loads(row["recovery_codes"]) if row and row["recovery_codes"] else []
        except (TypeError, ValueError):
            codes = []
        if code_hash not in codes:
            return False
        codes.remove(code_hash)
        con.execute("UPDATE accounts SET recovery_codes=? WHERE id=?", (json.dumps(codes), int(account_id)))
        return True


def replace_recovery_codes(account_id: int, recovery_hashes: list[str]) -> None:
    with connection() as con:
        con.execute("UPDATE accounts SET recovery_codes=? WHERE id=? AND totp_enabled_at IS NOT NULL",
                    (json.dumps(recovery_hashes), int(account_id)))


def two_factor_storage_counts() -> dict:
    """How many accounts have two-step on, and how their secrets are stored. Counts only."""
    init_db()
    with connection() as con:
        row = con.execute(
            "SELECT COUNT(*) AS total, "
            "COALESCE(SUM(totp_secret LIKE 'fernet:%'),0) AS encrypted, "
            "COALESCE(SUM(totp_secret LIKE 'plain:%'),0) AS plain "
            "FROM accounts WHERE totp_secret IS NOT NULL AND totp_enabled_at IS NOT NULL"
        ).fetchone()
    return {"total": int(row["total"]), "encrypted": int(row["encrypted"]), "plain": int(row["plain"])}


def create_two_factor_challenge(account_id: int, next_path: str, token_hash: str, minutes: int = 5) -> None:
    init_db()
    now = datetime.now(timezone.utc)
    with connection() as con:
        con.execute("DELETE FROM two_factor_challenges WHERE expires_at<=?", (now.isoformat(),))
        con.execute(
            "INSERT INTO two_factor_challenges(token_hash,account_id,next_path,created_at,expires_at) VALUES(?,?,?,?,?)",
            (token_hash, int(account_id), next_path[:300], now.isoformat(), (now + timedelta(minutes=minutes)).isoformat()),
        )


def get_two_factor_challenge(token_hash: str) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute(
            "SELECT account_id,next_path,attempts FROM two_factor_challenges WHERE token_hash=? AND expires_at>?",
            (token_hash, datetime.now(timezone.utc).isoformat()),
        ).fetchone()
    return dict(row) if row else None


def count_two_factor_attempt(token_hash: str) -> int:
    with connection() as con:
        con.execute("UPDATE two_factor_challenges SET attempts=attempts+1 WHERE token_hash=?", (token_hash,))
        row = con.execute("SELECT attempts FROM two_factor_challenges WHERE token_hash=?", (token_hash,)).fetchone()
    return int(row["attempts"]) if row else 99


def delete_two_factor_challenge(token_hash: str) -> None:
    with connection() as con:
        con.execute("DELETE FROM two_factor_challenges WHERE token_hash=?", (token_hash,))


def update_password_hash(account_id: int, password_hash: str) -> bool:
    with connection() as con:
        cursor = con.execute(
            """UPDATE accounts SET password_hash=?,password_login_enabled=1
               WHERE id=? AND account_status='active'""",
            (password_hash, int(account_id)),
        )
        if cursor.rowcount:
            con.execute("DELETE FROM sessions WHERE account_id=?", (int(account_id),))
            # And any browser still waiting to be signed in by email
            # verification: whoever signed up first must not get back in once
            # the address's owner has set a new password (security review,
            # PR #236). Reset waits never sign anyone in, and stay for the
            # browser that asked for the link being used.
            con.execute("DELETE FROM auth_waits WHERE account_id=? AND kind='verify'", (int(account_id),))
            # Any reset link still out stops working too: a password chosen in
            # Settings must not be replaceable by an older link.
            con.execute("DELETE FROM password_reset_tokens WHERE account_id=?", (int(account_id),))
        return cursor.rowcount == 1


def save_password_reset_token(account_id: int, token_hash: str, expires_at: str,
                              supersedes: str | None = None) -> None:
    """Store a new reset link; `supersedes` is the earlier link the same browser asked for.

    Only that link is replaced, so the newest email a browser asked for is the
    one that works, while a stranger asking for a reset of this address cannot
    cancel the link the owner is holding (security review, PR #236). Using any
    link, or changing the password, ends all of them.
    """
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute("DELETE FROM password_reset_tokens WHERE expires_at<=? OR used_at IS NOT NULL", (now,))
        if supersedes:
            con.execute("DELETE FROM password_reset_tokens WHERE account_id=? AND token_hash=?",
                        (int(account_id), supersedes))
        con.execute(
            "INSERT INTO password_reset_tokens(account_id,token_hash,created_at,expires_at) VALUES(?,?,?,?)",
            (int(account_id), token_hash, now, expires_at),
        )


AUTH_WAIT_MINUTES = 60


def create_auth_wait(kind: str, wait_hash: str, account_id: int | None, next_path: str,
                     link_hash: str | None = None) -> None:
    """Remember a browser waiting for `kind` ("verify" or "reset") to be finished elsewhere.

    `account_id` may be None (a reset asked for an address with no account), so
    the waiting page behaves the same whether or not the account exists.
    """
    init_db()
    now = datetime.now(timezone.utc)
    with connection() as con:
        con.execute("DELETE FROM auth_waits WHERE created_at<=?",
                    ((now - timedelta(minutes=AUTH_WAIT_MINUTES)).isoformat(),))
        con.execute(
            "INSERT OR REPLACE INTO auth_waits(wait_hash,kind,account_id,next_path,link_hash,created_at) "
            "VALUES(?,?,?,?,?,?)",
            (wait_hash, kind, None if account_id is None else int(account_id), next_path, link_hash,
             now.isoformat()),
        )


def finish_auth_waits(account_id: int, kind: str, link_hash: str | None = None) -> None:
    """An email link was used: the browser waiting on it may move on.

    With `link_hash`, only the browser that asked for that very link: anyone
    can ask for a reset of any address, and must not learn from their own
    waiting page that the owner reset it (security review, PR #236). Without
    it (email verification, waited on only by the browser that created the
    account), every wait of that kind for the account.
    """
    init_db()
    now = datetime.now(timezone.utc)
    recent = (now - timedelta(minutes=AUTH_WAIT_MINUTES)).isoformat()
    with connection() as con:
        if link_hash is not None:
            con.execute(
                "UPDATE auth_waits SET done_at=? WHERE account_id=? AND kind=? AND link_hash=? "
                "AND done_at IS NULL AND created_at>?",
                (now.isoformat(), int(account_id), kind, link_hash, recent))
        else:
            con.execute(
                "UPDATE auth_waits SET done_at=? WHERE account_id=? AND kind=? AND done_at IS NULL AND created_at>?",
                (now.isoformat(), int(account_id), kind, recent))


def auth_wait(wait_hash: str) -> dict | None:
    """The waiting row for this browser, if it is still within the hour."""
    init_db()
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=AUTH_WAIT_MINUTES)).isoformat()
    with connection() as con:
        row = con.execute("SELECT * FROM auth_waits WHERE wait_hash=? AND created_at>?",
                          (wait_hash, cutoff)).fetchone()
    return dict(row) if row else None


def claim_auth_wait(wait_hash: str) -> dict | None:
    """Use a finished wait once: the row, or None if it is not finished or already used."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            "SELECT * FROM auth_waits WHERE wait_hash=? AND done_at IS NOT NULL AND claimed_at IS NULL",
            (wait_hash,)).fetchone()
        if row is None:
            return None
        con.execute("UPDATE auth_waits SET claimed_at=? WHERE wait_hash=?", (now, wait_hash))
    return dict(row)


def password_reset_token_usable(token_hash: str) -> bool:
    """Whether a reset link would still work, without using it up (the page shows the form or says why not)."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            "SELECT 1 FROM password_reset_tokens WHERE token_hash=? AND used_at IS NULL AND expires_at>?",
            (token_hash, now),
        ).fetchone()
    return row is not None


def consume_password_reset_token(token_hash: str) -> int | None:
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            """SELECT id,account_id FROM password_reset_tokens
               WHERE token_hash=? AND used_at IS NULL AND expires_at>?""",
            (token_hash, now),
        ).fetchone()
        if row is None:
            return None
        con.execute("UPDATE password_reset_tokens SET used_at=? WHERE id=?", (now, int(row["id"])))
        # And no other link for the account outlives the reset.
        con.execute("DELETE FROM password_reset_tokens WHERE account_id=? AND id<>?",
                    (int(row["account_id"]), int(row["id"])))
        return int(row["account_id"])


def save_email_verification_token(account_id: int, token_hash: str, expires_at: str,
                                  code_hash: str | None = None) -> None:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            "DELETE FROM email_verification_tokens WHERE account_id=? OR expires_at<=? OR used_at IS NOT NULL",
            (int(account_id), now),
        )
        con.execute(
            "INSERT INTO email_verification_tokens(account_id,token_hash,created_at,expires_at,code_hash) VALUES(?,?,?,?,?)",
            (int(account_id), token_hash, now, expires_at, code_hash),
        )


def consume_email_verification_token(token_hash: str) -> int | None:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            """SELECT id,account_id FROM email_verification_tokens
               WHERE token_hash=? AND used_at IS NULL AND expires_at>?""",
            (token_hash, now),
        ).fetchone()
        if not row:
            return None
        con.execute("UPDATE email_verification_tokens SET used_at=? WHERE id=?", (now, int(row["id"])))
        con.execute("UPDATE accounts SET email_verified_at=?,email_bounce_kind=NULL,email_bounce_at=NULL,"
                    "email_bounce_detail=NULL WHERE id=?", (now, int(row["account_id"])))
        return int(row["account_id"])


CODE_ATTEMPTS = 5


def check_email_verification_code(account_id: int, code_hash: str) -> str:
    """Confirm an account's email by its 6-digit code: "ok", "wrong", "locked" or "none".

    Only the account's own newest code is compared, so codes never collide
    between accounts; after CODE_ATTEMPTS wrong tries it stops working and a
    new one has to be sent (rate-limited where it is sent).
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            """SELECT id,code_hash,code_attempts FROM email_verification_tokens
               WHERE account_id=? AND used_at IS NULL AND expires_at>? AND code_hash IS NOT NULL
               ORDER BY id DESC LIMIT 1""",
            (int(account_id), now),
        ).fetchone()
        if not row:
            return "none"
        if int(row["code_attempts"]) >= CODE_ATTEMPTS:
            return "locked"
        if not hmac.compare_digest(str(row["code_hash"]), str(code_hash)):
            con.execute("UPDATE email_verification_tokens SET code_attempts=code_attempts+1 WHERE id=?", (int(row["id"]),))
            return "locked" if int(row["code_attempts"]) + 1 >= CODE_ATTEMPTS else "wrong"
        con.execute("UPDATE email_verification_tokens SET used_at=? WHERE id=?", (now, int(row["id"])))
        con.execute("UPDATE accounts SET email_verified_at=?,email_bounce_kind=NULL,email_bounce_at=NULL,"
                    "email_bounce_detail=NULL WHERE id=?", (now, int(account_id)))
        return "ok"


def code_attempts_left(account_id: int) -> int:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            """SELECT code_attempts FROM email_verification_tokens WHERE account_id=? AND used_at IS NULL
               AND expires_at>? AND code_hash IS NOT NULL ORDER BY id DESC LIMIT 1""",
            (int(account_id), now)).fetchone()
    return max(0, CODE_ATTEMPTS - int(row["code_attempts"])) if row else 0


def save_email_change_token(account_id: int, new_email: str, token_hash: str, expires_at: str) -> None:
    """Hold a requested new address until its link is opened; one at a time."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            "DELETE FROM email_change_tokens WHERE account_id=? OR expires_at<=? OR used_at IS NOT NULL",
            (int(account_id), now),
        )
        con.execute(
            "INSERT INTO email_change_tokens(account_id,new_email,token_hash,created_at,expires_at) VALUES(?,?,?,?,?)",
            (int(account_id), new_email, token_hash, now, expires_at),
        )


def pending_email_change(account_id: int) -> str | None:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            """SELECT new_email FROM email_change_tokens
               WHERE account_id=? AND used_at IS NULL AND expires_at>? ORDER BY id DESC LIMIT 1""",
            (int(account_id), now),
        ).fetchone()
    return row["new_email"] if row else None


def consume_email_change_token(token_hash: str) -> tuple[int, str, str] | None:
    """Apply a confirmed email change: (account id, old email, new email).

    None when the link is unknown, used or expired, or the new address has
    been taken by another account since it was requested.
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            """SELECT id,account_id,new_email FROM email_change_tokens
               WHERE token_hash=? AND used_at IS NULL AND expires_at>?""",
            (token_hash, now),
        ).fetchone()
        if not row:
            return None
        con.execute("UPDATE email_change_tokens SET used_at=? WHERE id=?", (now, int(row["id"])))
        taken = con.execute("SELECT 1 FROM accounts WHERE email=? AND id<>?",
                            (row["new_email"], int(row["account_id"]))).fetchone()
        old = con.execute("SELECT email FROM accounts WHERE id=?", (int(row["account_id"]),)).fetchone()
        if taken or not old:
            return None
        con.execute("UPDATE accounts SET email=?,email_verified_at=?,email_bounce_kind=NULL,email_bounce_at=NULL,"
                    "email_bounce_detail=NULL WHERE id=?",
                    (row["new_email"], now, int(row["account_id"])))
        return int(row["account_id"]), str(old["email"]), str(row["new_email"])


def mark_email_verified(account_id: int) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            "UPDATE accounts SET email_verified_at=COALESCE(email_verified_at,?) WHERE id=?",
            (now, int(account_id)),
        )


def set_account_status(account_id: int, status: str) -> bool:
    if status not in {"active", "suspended", "disabled"}:
        raise ValueError("Invalid account status")
    with connection() as con:
        cursor = con.execute("UPDATE accounts SET account_status=? WHERE id=?", (status, int(account_id)))
        if status != "active":
            con.execute("DELETE FROM sessions WHERE account_id=?", (int(account_id),))
        return cursor.rowcount == 1


def list_accounts(search: str = "", limit: int = 100) -> list[dict]:
    init_db()
    query = f"%{search.strip().lower()}%"
    with connection() as con:
        rows = con.execute(
            """SELECT id,email,profile_id,plan,plan_override,plan_override_until,account_status,created_at,
               terms_version,privacy_version,policies_accepted_at,marketing_consent
               FROM accounts WHERE lower(email) LIKE ? ORDER BY id DESC LIMIT ?""",
            (query, max(1, min(int(limit), 250))),
        ).fetchall()
    return [dict(row) for row in rows]


def set_plan_override(account_id: int, plan: str | None, until: str | None = None) -> bool:
    """Give a plan without altering billing state; `until` is when it ends (None: no end).

    Clearing the plan clears its end date too.
    """
    init_db()
    normalized = None if plan is None else str(plan).strip().lower()
    if normalized is not None and normalized not in PLANS:
        raise ValueError(f"Unknown plan override: {plan}")
    with connection() as con:
        cursor = con.execute(
            "UPDATE accounts SET plan_override=?, plan_override_until=? WHERE id=?",
            (normalized, until if normalized is not None else None, int(account_id)),
        )
        return cursor.rowcount == 1


def _effective_plan_key(account) -> str:
    if not account:
        return "free"
    keys = account.keys()
    email = account["email"] if "email" in keys else None
    until = account["plan_override_until"] if "plan_override_until" in keys else None
    return effective_plan_key(account["plan"], account["plan_override"], email, until)


def save_session(account_id: int, token_hash: str, expires_at: str, device_label: str = "") -> None:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute("DELETE FROM sessions WHERE expires_at<=?", (now,))
        con.execute(
            "INSERT INTO sessions(account_id,token_hash,created_at,expires_at,device_label) VALUES(?,?,?,?,?)",
            (account_id, token_hash, now, expires_at, (device_label or "")[:60] or None),
        )


def account_for_session(token_hash: str) -> dict | None:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            """SELECT accounts.id,accounts.email,accounts.profile_id,accounts.plan,accounts.plan_override,
               accounts.plan_override_until,accounts.credits,accounts.created_at,accounts.account_status,accounts.marketing_consent,
               accounts.marketing_consent_at,accounts.cookie_analytics,accounts.cookie_marketing,
               accounts.terms_version,accounts.privacy_version,accounts.policies_accepted_at,
               accounts.stripe_customer_id,accounts.stripe_subscription_id,accounts.subscription_status,
               accounts.subscription_period_end,accounts.subscription_cancelled_at,
               accounts.email_verified_at,accounts.password_login_enabled,
               accounts.guardian_approval_status,accounts.email_bounce_kind,
               profiles.display_name AS display_name, profiles.handle AS handle
               FROM sessions JOIN accounts ON accounts.id=sessions.account_id
               LEFT JOIN profiles ON profiles.id=accounts.profile_id
               WHERE sessions.token_hash=? AND sessions.expires_at>? AND accounts.account_status='active'""",
            (token_hash, now),
        ).fetchone()
    return dict(row) if row else None


def delete_session(token_hash: str) -> None:
    with connection() as con:
        con.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))


def apply_checkout_event(
    event_id: str,
    event_type: str,
    account_id: int,
    plan: str,
    credits: int,
    *,
    customer_id: str | None = None,
    subscription_id: str | None = None,
    subscription_status: str | None = None,
    period_end: str | None = None,
) -> bool:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        try:
            con.execute(
                "INSERT INTO payment_events(event_id,event_type,received_at) VALUES(?,?,?)",
                (event_id, event_type, now),
            )
        except sqlite3.IntegrityError:
            return False
        con.execute(
            """UPDATE accounts SET plan=?,credits=MAX(credits,?),
               stripe_customer_id=COALESCE(?,stripe_customer_id),
               stripe_subscription_id=COALESCE(?,stripe_subscription_id),
               subscription_status=COALESCE(?,subscription_status),
               subscription_period_end=COALESCE(?,subscription_period_end) WHERE id=?""",
            (
                plan, max(0, int(credits)), customer_id, subscription_id,
                subscription_status, period_end, account_id,
            ),
        )
    return True


def apply_subscription_change(event_id: str, event_type: str, change: dict) -> int | None:
    """Apply one verified Stripe lifecycle event (core.payments.subscription_change).

    Found by subscription id, else by customer id. Recorded in payment_events
    first, so a redelivered event changes nothing. Returns the account id it
    changed, or None when the event was a repeat or matches no account.
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        account = None
        if change.get("subscription_id"):
            account = con.execute("SELECT id FROM accounts WHERE stripe_subscription_id=?",
                                  (str(change["subscription_id"]),)).fetchone()
        if account is None and change.get("customer_id"):
            account = con.execute("SELECT id FROM accounts WHERE stripe_customer_id=?",
                                  (str(change["customer_id"]),)).fetchone()
        if account is None:
            return None
        try:
            con.execute("INSERT INTO payment_events(event_id,event_type,received_at) VALUES(?,?,?)",
                        (event_id, event_type, now))
        except sqlite3.IntegrityError:
            return None
        con.execute(
            """UPDATE accounts SET plan=COALESCE(?,plan),
               subscription_status=COALESCE(?,subscription_status),
               subscription_period_end=COALESCE(?,subscription_period_end),
               subscription_cancelled_at=CASE WHEN ?='free' THEN ? ELSE subscription_cancelled_at END
               WHERE id=?""",
            (change.get("plan"), change.get("status") or None, change.get("period_end"),
             change.get("plan"), now, int(account["id"])))
        return int(account["id"])


def record_subscription_action(
    account_id: int,
    action_type: str,
    status: str,
    *,
    effective_at: str | None = None,
    provider_reference: str | None = None,
    metadata: dict | None = None,
) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            """INSERT INTO subscription_actions(
               account_id,action_type,status,requested_at,effective_at,provider_reference,metadata_json
               ) VALUES(?,?,?,?,?,?,?)""",
            (
                int(account_id), action_type[:40], status[:32], now, effective_at,
                provider_reference, json.dumps(metadata or {}),
            ),
        )
        if action_type == "cancel" and status in {"scheduled", "complete"}:
            con.execute(
                "UPDATE accounts SET subscription_status=?,subscription_cancelled_at=? WHERE id=?",
                ("cancel_at_period_end" if status == "scheduled" else "cancelled", now, int(account_id)),
            )
        row = con.execute("SELECT * FROM subscription_actions WHERE id=?", (cursor.lastrowid,)).fetchone()
    result = dict(row)
    result["metadata"] = json.loads(result.pop("metadata_json") or "{}")
    return result


def list_subscription_actions(account_id: int) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM subscription_actions WHERE account_id=? ORDER BY id DESC",
            (int(account_id),),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
        result.append(item)
    return result


def record_athlete_session(fighter_id: int, signals, *, occurred_at: str | None = None) -> dict:
    """File one analysed fight against an athlete, and move the rating if it may.

    Recording and rating are separate on purpose. Every session is kept,
    because the history is worth having whatever the evidence gate said; only
    a session carrying signals the scorecard already trusts moves the number.
    A session that could not be rated is stored with rated=0 and an empty
    rated_on, so "why did the rating not change" has an answer in the row
    rather than in somebody's memory.

    Re-filing the same fight replaces its row and leaves the rating alone. An
    analysis re-run is the same fight, and letting it score twice would let
    anyone inflate a rating by pressing the button again.
    """
    from core.rating import (
        BASELINE_RATING, next_rating, performance_score,
    )

    now = occurred_at or datetime.now(timezone.utc).isoformat()
    score = performance_score(signals)
    with connection() as con:
        existing = con.execute(
            "SELECT id FROM athlete_sessions WHERE fighter_id=? AND job_id=?",
            (int(fighter_id), signals.job_id),
        ).fetchone()
        row = con.execute(
            "SELECT rating, rated_sessions, total_sessions FROM athlete_ratings WHERE fighter_id=?",
            (int(fighter_id),),
        ).fetchone()
        rating = float(row["rating"]) if row else BASELINE_RATING
        rated_sessions = int(row["rated_sessions"]) if row else 0
        total_sessions = int(row["total_sessions"]) if row else 0

        if existing is not None:
            con.execute(
                """UPDATE athlete_sessions SET occurred_at=?,accuracy=?,attempts=?,landed=?,
                   output_per_round=?,defensive_lapses=?,pose_coverage=?,evidence_trusted=?
                   WHERE id=?""",
                (now, signals.accuracy, int(signals.attempts), int(signals.landed),
                 signals.output_per_round, signals.defensive_lapses, signals.pose_coverage,
                 1 if signals.evidence_trusted else 0, int(existing["id"])),
            )
            return {"rating": rating, "rated_sessions": rated_sessions,
                    "total_sessions": total_sessions, "rated": False, "delta": 0.0,
                    "reason": "this fight is already filed against this athlete"}

        after, delta = (rating, 0.0)
        if score is not None:
            after, delta = next_rating(rating, rated_sessions, score)

        con.execute(
            """INSERT INTO athlete_sessions(
               fighter_id,job_id,occurred_at,accuracy,attempts,landed,output_per_round,
               defensive_lapses,pose_coverage,evidence_trusted,rated,rated_on,
               rating_before,rating_after,rating_delta
               ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (int(fighter_id), signals.job_id, now, signals.accuracy, int(signals.attempts),
             int(signals.landed), signals.output_per_round, signals.defensive_lapses,
             signals.pose_coverage, 1 if signals.evidence_trusted else 0,
             1 if score is not None else 0, ",".join(signals.used),
             rating, after, delta),
        )
        total_sessions += 1
        if score is not None:
            rated_sessions += 1
        con.execute(
            """INSERT INTO athlete_ratings(fighter_id,rating,rated_sessions,total_sessions,updated_at)
               VALUES(?,?,?,?,?)
               ON CONFLICT(fighter_id) DO UPDATE SET
                 rating=excluded.rating, rated_sessions=excluded.rated_sessions,
                 total_sessions=excluded.total_sessions, updated_at=excluded.updated_at""",
            (int(fighter_id), after, rated_sessions, total_sessions, now),
        )
    return {"rating": after, "rated_sessions": rated_sessions, "total_sessions": total_sessions,
            "rated": score is not None, "delta": delta,
            "reason": "" if score is not None else "no signal the scorecard trusts"}


def athlete_rating(fighter_id: int) -> dict:
    """The athlete's current standing, with the label to show for it."""
    from core.rating import BASELINE_RATING, describe, is_provisional

    with connection() as con:
        row = con.execute(
            "SELECT * FROM athlete_ratings WHERE fighter_id=?", (int(fighter_id),)).fetchone()
    if row is None:
        return {"fighter_id": int(fighter_id), "rating": BASELINE_RATING, "rated_sessions": 0,
                "total_sessions": 0, "provisional": True, "label": describe(BASELINE_RATING, 0)}
    rated = int(row["rated_sessions"])
    return {
        "fighter_id": int(fighter_id), "rating": float(row["rating"]),
        "rated_sessions": rated, "total_sessions": int(row["total_sessions"]),
        "provisional": is_provisional(rated), "label": describe(float(row["rating"]), rated),
        "updated_at": row["updated_at"],
    }


def athlete_history(fighter_id: int, limit: int = 50) -> list[dict]:
    """Every session filed against an athlete, newest first."""
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM athlete_sessions WHERE fighter_id=? ORDER BY id DESC LIMIT ?",
            (int(fighter_id), int(limit)),
        ).fetchall()
    return [dict(row) for row in rows]


def record_analysis_failure(
    job_id: str,
    reason: str,
    *,
    detail: str = "",
    account_id: int | None = None,
    stage: str = "analysis",
) -> int:
    """Keep a failed analysis where it can be looked at later.

    The worker already catches, releases the visitor's allowance and marks the
    job `error`, so one bad upload never stalled the queue - that part was
    never broken. What it did not do was keep the reason anywhere but the log,
    so "why did these four fail" could only be answered by someone with shell
    access reading files, and only until the logs rotated.

    A repeat of the same job increments `attempts` rather than adding a row,
    so a video that fails every retry reads as one stubborn problem instead of
    five separate ones.
    """
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        existing = con.execute(
            "SELECT id, attempts FROM analysis_failures WHERE job_id=? AND reviewed_at IS NULL"
            " ORDER BY id DESC LIMIT 1",
            (job_id,),
        ).fetchone()
        if existing is not None:
            con.execute(
                "UPDATE analysis_failures SET attempts=?, reason=?, detail=?, occurred_at=?"
                " WHERE id=?",
                (int(existing["attempts"]) + 1, reason[:120], detail[:500], now, int(existing["id"])),
            )
            return int(existing["id"])
        cursor = con.execute(
            """INSERT INTO analysis_failures(
               job_id,account_id,stage,reason,detail,attempts,occurred_at
               ) VALUES(?,?,?,?,?,?,?)""",
            (job_id, account_id, stage[:40], reason[:120], detail[:500], 1, now),
        )
        return int(cursor.lastrowid)


def list_analysis_failures(limit: int = 50, include_reviewed: bool = False) -> list[dict]:
    """The dead-letter queue, newest first."""
    clause = "" if include_reviewed else " WHERE reviewed_at IS NULL"
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM analysis_failures%s ORDER BY id DESC LIMIT ?" % clause,
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


def mark_analysis_failure_reviewed(failure_id: int) -> bool:
    """Take one off the queue once somebody has dealt with it."""
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            "UPDATE analysis_failures SET reviewed_at=? WHERE id=? AND reviewed_at IS NULL",
            (now, int(failure_id)),
        )
        return cursor.rowcount > 0


def has_security_event(account_id: int, event_type: str) -> bool:
    """Whether this account already has an event of this type (indexed on account_id)."""
    with connection() as con:
        return con.execute("SELECT 1 FROM security_events WHERE account_id=? AND event_type=? LIMIT 1",
                           (int(account_id), event_type)).fetchone() is not None


def has_security_event_for(event_type: str, resource_id: str) -> bool:
    """Whether an event of this type was recorded for this resource (an analysis, say)."""
    with connection() as con:
        return con.execute("SELECT 1 FROM security_events WHERE event_type=? AND resource_id=? LIMIT 1",
                           (event_type, str(resource_id))).fetchone() is not None


def last_security_event_at(account_id: int, event_types: tuple[str, ...]) -> str | None:
    """When an account last had one of these events (ISO time), or None."""
    if not event_types:
        return None
    marks = ",".join("?" for _ in event_types)
    with connection() as con:
        row = con.execute(f"SELECT MAX(occurred_at) FROM security_events WHERE account_id=? AND event_type IN ({marks})",
                          (int(account_id), *event_types)).fetchone()
    return row[0] if row and row[0] else None


def record_security_event(
    event_type: str,
    *,
    account_id: int | None = None,
    severity: str = "info",
    resource_type: str | None = None,
    resource_id: str | None = None,
    metadata: dict | None = None,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            """INSERT INTO security_events(
               account_id,event_type,severity,resource_type,resource_id,occurred_at,metadata_json
               ) VALUES(?,?,?,?,?,?,?)""",
            (
                account_id, event_type[:80], severity[:16], resource_type, resource_id,
                now, json.dumps(metadata or {}),
            ),
        )
        return int(cursor.lastrowid)


def list_security_events(limit: int = 200) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM security_events ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
        result.append(item)
    return result


def create_moderation_report(report_type: str, reporter_email: str, details: str, resource_id: str = "") -> int:
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            """INSERT INTO moderation_reports(report_type,reporter_email,resource_id,details,status,created_at)
               VALUES(?,?,?,?,?,?)""",
            (report_type[:40], reporter_email[:320], resource_id[:120] or None, details[:6000], "open", now),
        )
        return int(cursor.lastrowid)


def list_moderation_reports(limit: int = 200) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM moderation_reports ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    return [dict(row) for row in rows]


def resolve_moderation_report(report_id: int) -> bool:
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            "UPDATE moderation_reports SET status='resolved',resolved_at=? WHERE id=?",
            (now, int(report_id)),
        )
        return cursor.rowcount == 1


def queue_outbound_message(account_id: int | None, message_type: str, recipient: str, payload: dict) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            """INSERT INTO outbound_messages(account_id,message_type,recipient,status,created_at,payload_json)
               VALUES(?,?,?,?,?,?)""",
            (account_id, message_type[:60], recipient[:320], "queued", now, json.dumps(payload)),
        )
        return int(cursor.lastrowid)


def mark_outbound_message_sent(message_id: int) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            "UPDATE outbound_messages SET status='sent',sent_at=? WHERE id=?",
            (now, int(message_id)),
        )


def list_outbound_messages(account_id: int | None = None) -> list[dict]:
    init_db()
    with connection() as con:
        if account_id is None:
            rows = con.execute("SELECT * FROM outbound_messages ORDER BY id DESC").fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM outbound_messages WHERE account_id=? ORDER BY id DESC", (int(account_id),)
            ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json") or "{}")
        result.append(item)
    return result


def save_completed_analysis(job_id: str, job: dict, report: dict, report_path: str) -> None:
    """Persist the report only after its analysis generation has been committed."""
    if not job.get("persist_result"):
        return
    # Imported here: core.db is loaded by everything, and core.report pulls in
    # the scoring and coaching modules that nothing else in db needs.
    from core.report import identity_tracking
    performance = report.get("performance", {})
    tracking = report.get("tracking", {})
    scorecard = report.get("scorecard", {})
    summary = {
        "winner_estimate": scorecard.get("winner_estimate"),
        "score_totals": scorecard.get("totals", {"A": None, "B": None}),
        # The uploaded file's SHA-256, so the same video uploaded twice is
        # recognised and never compared with itself (C6, QA 2026-10-11).
        "source_video_sha256": job.get("source_video_sha256"),
        "analysis_seconds": performance.get("analysis_seconds"),
        "video_seconds": performance.get("segment_duration_seconds"),
        "within_budget": performance.get("within_video_length_budget"),
        "fighter_A_coverage": tracking.get("fighter_A_coverage", 0.0),
        "fighter_B_coverage": tracking.get("fighter_B_coverage", 0.0),
        "progress_report": {
            **{key: report.get(key, {}) for key in (
                "video", "setup", "integrity", "metrics", "statistics", "coaching", "training_plan",
            )},
            # What the identity gate needs, so Progress re-applies it.
            "tracking": identity_tracking(report.get("tracking", {})),
        },
    }
    save_fight(
        job_id=job_id, profile_id=int(job.get("profile_id", 0)),
        original_name=str(job.get("original_name") or "Fight video"),
        video_path=str(job["video_path"]), report_path=report_path,
        fight_type=str(job["fight_type"]), ruleset=str(job["ruleset"]),
        analysis_target=str(job.get("focus_fighter") or "A"), summary=summary,
        fighter_id=job.get("fighter_id"),
        video_delete_after=(datetime.now(timezone.utc) + timedelta(days=SETTINGS.saved_video_retention_days)).isoformat(),
        event_name=job.get("event_name"), opponent_name=job.get("opponent_name"),
    )


def consume_credit(account_id: int) -> bool:
    init_db()
    with connection() as con:
        cursor = con.execute(
            "UPDATE accounts SET credits=credits-1 WHERE id=? AND credits>0",
            (account_id,),
        )
        return cursor.rowcount == 1


def refund_credit(account_id: int) -> None:
    init_db()
    with connection() as con:
        con.execute("UPDATE accounts SET credits=credits+1 WHERE id=?", (account_id,))


def _usage_period(plan: dict, moment: datetime) -> tuple[str, int | None]:
    """The period an analysis now counts against, and that period's limit.

    The limit is analyses, except for a plan counted in video minutes, where
    it is minutes (core.payments.allowance, audit 2026-10-14 #51).
    """
    rule = allowance(plan)
    if rule["period"] == "unlimited":
        return "unlimited", None
    if rule["period"] == "day":
        return f"day:{moment.date().isoformat()}", rule["amount"]
    if rule["period"] == "month":
        return f"month:{moment.strftime('%Y-%m')}", rule["amount"]
    if rule["period"] == "video_minutes":
        return f"minutes:{moment.strftime('%Y-%m')}", rule["amount"]
    return "unavailable", 0


def _usage_in_period(con, account_id: int, period_key: str) -> float:
    """Analyses used in a period - or, for a video-minutes period, minutes used."""
    if period_key.startswith("minutes:"):
        seconds = con.execute(
            "SELECT COALESCE(SUM(video_seconds),0) FROM analysis_usage WHERE account_id=? AND period_key=?",
            (account_id, period_key),
        ).fetchone()[0]
        return float(seconds or 0) / 60.0
    return float(con.execute(
        "SELECT COUNT(*) FROM analysis_usage WHERE account_id=? AND period_key=?",
        (account_id, period_key),
    ).fetchone()[0])


# Fight Camp: analyses bought with points (core/camp.py). A purchase is a
# negative points_ledger entry with reason REDEEM_REASON; using one is an
# analysis_usage row under BONUS_PERIOD_KEY. Left = bought - used, so a failed
# analysis released by release_analysis is simply available again.
REDEEM_REASON = "redeem_analysis"
BONUS_PERIOD_KEY = "bonus"


def _bonus_analyses_left(con, account_id: int) -> int:
    bought = int(con.execute(
        """SELECT COUNT(*) FROM points_ledger WHERE reason=? AND profile_id=
           (SELECT profile_id FROM accounts WHERE id=?)""", (REDEEM_REASON, int(account_id))).fetchone()[0])
    used = int(con.execute(
        "SELECT COUNT(*) FROM analysis_usage WHERE account_id=? AND period_key=?",
        (int(account_id), BONUS_PERIOD_KEY)).fetchone()[0])
    return max(0, bought - used)


def redeem_points_for_analysis(profile_id: int, cost: int, monthly_cap: int, month: str) -> str:
    """Buy one analysis with points: "bought", "not_enough_points" or "monthly_cap".

    The balance check, the monthly count and the purchase happen in one
    locked transaction, so two quick clicks cannot both spend the same points.
    """
    init_db()
    with connection() as con:
        con.execute("BEGIN IMMEDIATE")
        balance = int(con.execute("SELECT COALESCE(SUM(points),0) FROM points_ledger WHERE profile_id=?",
                                  (int(profile_id),)).fetchone()[0])
        this_month = int(con.execute(
            "SELECT COUNT(*) FROM points_ledger WHERE profile_id=? AND reason=? AND ref LIKE ?",
            (int(profile_id), REDEEM_REASON, f"{month}:%")).fetchone()[0])
        if this_month >= monthly_cap:
            return "monthly_cap"
        if balance < cost:
            return "not_enough_points"
        con.execute(
            "INSERT INTO points_ledger(profile_id,points,reason,ref,created_at) VALUES(?,?,?,?,?)",
            (int(profile_id), -int(cost), REDEEM_REASON, f"{month}:{this_month + 1}",
             datetime.now(timezone.utc).isoformat()))
        return "bought"


def reserve_analysis(account_id: int, job_id: str, now: datetime | None = None,
                     video_seconds: float | None = None) -> bool:
    """Atomically reserve one analysis against the account's current plan.

    video_seconds is the length of video this analysis covers; a plan counted
    in video minutes needs it, and every row records it.
    """
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    with connection() as con:
        con.execute("BEGIN IMMEDIATE")
        existing = con.execute(
            "SELECT account_id FROM analysis_usage WHERE job_id=?", (job_id,),
        ).fetchone()
        if existing:
            return int(existing["account_id"]) == int(account_id)
        account = con.execute("SELECT plan,plan_override,plan_override_until,email FROM accounts WHERE id=?", (account_id,)).fetchone()
        if not account:
            return False
        plan = plan_for_key(_effective_plan_key(account))
        period_key, limit = _usage_period(plan, moment)
        if limit is not None:
            used = _usage_in_period(con, account_id, period_key)
            # A minutes plan refuses a video that would go past the limit; an
            # analyses plan refuses once the count is reached.
            wanted = (max(0.0, float(video_seconds or 0)) / 60.0) if period_key.startswith("minutes:") else 1.0
            if used + wanted > limit:
                # The plan's allowance is spent: an analysis bought with Fight
                # Camp points is used instead, if there is one. It is recorded
                # under its own period key, so release_analysis gives it back
                # exactly as it gives back a plan analysis.
                if _bonus_analyses_left(con, account_id) <= 0:
                    return False
                period_key = BONUS_PERIOD_KEY
        con.execute(
            "INSERT INTO analysis_usage(job_id,account_id,period_key,created_at,video_seconds) VALUES(?,?,?,?,?)",
            (job_id, account_id, period_key, moment.astimezone(timezone.utc).isoformat(),
             None if video_seconds is None else float(video_seconds)),
        )
        return True


def release_analysis(account_id: int, job_id: str) -> bool:
    """Release a failed analysis so it does not consume the user's allowance."""
    with connection() as con:
        cursor = con.execute(
            "DELETE FROM analysis_usage WHERE account_id=? AND job_id=?", (account_id, job_id),
        )
        return cursor.rowcount == 1


def analysis_allowance(account_id: int, now: datetime | None = None) -> dict:
    """Return the current period allowance for display and API decisions."""
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    with connection() as con:
        account = con.execute("SELECT plan,plan_override,plan_override_until,email FROM accounts WHERE id=?", (account_id,)).fetchone()
        plan = plan_for_key(_effective_plan_key(account))
        period_key, limit = _usage_period(plan, moment)
        minutes = period_key.startswith("minutes:")
        used = _usage_in_period(con, account_id, period_key)
        used = round(used, 1) if minutes else int(used)
        bonus = _bonus_analyses_left(con, account_id)
    if minutes:
        # Bought analyses are whole analyses, not minutes; they are reported
        # beside the minutes rather than added to them.
        return {
            "plan": plan, "period_key": period_key, "used": used, "limit": limit, "unit": "minutes",
            "remaining": max(0, int(limit - used)), "bonus_remaining": bonus,
        }
    return {
        "plan": plan,
        "period_key": period_key,
        "unit": "analyses",
        "used": used,
        "limit": limit,
        # Analyses bought with Fight Camp points count as remaining too, so
        # every page that asks "can this person analyse a fight" agrees.
        "remaining": None if limit is None else max(0, limit - used) + bonus,
        "bonus_remaining": bonus,
    }


def add_assignment(profile_id: int, title: str, detail: str, assigned_by_profile_id: int | None = None) -> int:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        existing = con.execute(
            """SELECT id FROM coach_assignments
               WHERE profile_id=? AND title=? AND detail=? AND status='active'
               ORDER BY id DESC LIMIT 1""",
            (profile_id, title, detail),
        ).fetchone()
        if existing:
            return int(existing["id"])
        cursor = con.execute(
            "INSERT INTO coach_assignments(profile_id,title,detail,status,created_at,assigned_by_profile_id)"
            " VALUES(?,?,?,?,?,?)",
            (profile_id, title, detail, "active", now, assigned_by_profile_id),
        )
        return int(cursor.lastrowid)


def link_camp_mission(assignment_id: int, profile_id: int, job_id: str, fighter: str,
                      metric: str, measured: float) -> None:
    """Remember which fight and number a taken mission came from."""
    init_db()
    with connection() as con:
        con.execute(
            """INSERT OR IGNORE INTO camp_missions(assignment_id,profile_id,job_id,fighter,metric,measured,created_at)
               VALUES(?,?,?,?,?,?,?)""",
            (int(assignment_id), int(profile_id), job_id, fighter, metric, float(measured),
             datetime.now(timezone.utc).isoformat()))


def list_camp_missions(profile_id: int) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute("SELECT * FROM camp_missions WHERE profile_id=?", (int(profile_id),)).fetchall()
    return [dict(row) for row in rows]


def record_training_session(profile_id: int, assignment_id: int | None, video_sha256: str,
                            duration_seconds: float | None, moving_share: float | None,
                            verdict: str, points: int) -> int:
    init_db()
    with connection() as con:
        cursor = con.execute(
            """INSERT INTO training_sessions(profile_id,assignment_id,video_sha256,duration_seconds,
               moving_share,verdict,points,created_at) VALUES(?,?,?,?,?,?,?,?)""",
            (int(profile_id), assignment_id, video_sha256, duration_seconds, moving_share, verdict,
             int(points), datetime.now(timezone.utc).isoformat()))
        return int(cursor.lastrowid)


def list_training_sessions(profile_id: int) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM training_sessions WHERE profile_id=? ORDER BY id DESC", (int(profile_id),)).fetchall()
    return [dict(row) for row in rows]


def award_points(profile_id: int, points: int, reason: str, ref: str) -> bool:
    """Give points once per (reason, ref). True only when this call gave them."""
    init_db()
    with connection() as con:
        cursor = con.execute(
            """INSERT OR IGNORE INTO points_ledger(profile_id,points,reason,ref,created_at)
               VALUES(?,?,?,?,?)""",
            (int(profile_id), int(points), reason, str(ref), datetime.now(timezone.utc).isoformat()))
        return cursor.rowcount == 1


def list_points(profile_id: int) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM points_ledger WHERE profile_id=? ORDER BY id DESC", (int(profile_id),)).fetchall()
    return [dict(row) for row in rows]


def story_share(job_id: str, profile_id: int, side: str, corner: str | None, name: str | None) -> str:
    """The live public link for this fight and side, made if there is none.

    One per fight and side, so sharing twice posts the same address. The
    corner ("red", "blue" or None) is the one stated when the fighters were
    picked; the name is whatever the owner chose to put on the page this
    time, or nothing.
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            "SELECT token FROM story_shares WHERE job_id=? AND profile_id=? AND side=? AND revoked_at IS NULL",
            (job_id, int(profile_id), side)).fetchone()
        if row:
            con.execute("UPDATE story_shares SET corner=?, name=? WHERE token=?", (corner, name, row["token"]))
            return str(row["token"])
        token = secrets.token_urlsafe(9)
        con.execute(
            "INSERT INTO story_shares(token,job_id,profile_id,side,corner,name,created_at) VALUES(?,?,?,?,?,?,?)",
            (token, job_id, int(profile_id), side, corner, name, now))
        return token


def get_story_share(token: str) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute("SELECT * FROM story_shares WHERE token=? AND revoked_at IS NULL", (token,)).fetchone()
    return dict(row) if row else None


def list_story_shares(job_id: str, profile_id: int) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM story_shares WHERE job_id=? AND profile_id=? AND revoked_at IS NULL ORDER BY created_at",
            (job_id, int(profile_id))).fetchall()
    return [dict(row) for row in rows]


def set_story_on_profile(token: str, profile_id: int, posted: bool) -> bool:
    """Put a live fight link on its owner's athlete page, or take it off."""
    init_db()
    value = datetime.now(timezone.utc).isoformat() if posted else None
    with connection() as con:
        cursor = con.execute(
            "UPDATE story_shares SET on_profile_at=? WHERE token=? AND profile_id=? AND revoked_at IS NULL",
            (value, token, int(profile_id)))
        return cursor.rowcount == 1


def list_profile_posts(profile_id: int, limit: int = 12) -> list[dict]:
    """The live fight links the athlete chose to show on their page, newest first."""
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM story_shares WHERE profile_id=? AND revoked_at IS NULL AND on_profile_at IS NOT NULL "
            "ORDER BY on_profile_at DESC LIMIT ?", (int(profile_id), int(limit))).fetchall()
    return [dict(row) for row in rows]


def list_profile_story_shares(profile_id: int) -> list[dict]:
    """Every public link this profile made, turned off or not, for the data export."""
    init_db()
    with connection() as con:
        rows = con.execute("SELECT * FROM story_shares WHERE profile_id=? ORDER BY created_at",
                           (int(profile_id),)).fetchall()
    return [dict(row) for row in rows]


def revoke_story_shares(job_id: str, profile_id: int) -> int:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            "UPDATE story_shares SET revoked_at=? WHERE job_id=? AND profile_id=? AND revoked_at IS NULL",
            (now, job_id, int(profile_id)))
        return cursor.rowcount


def list_assignments(profile_id: int) -> list[dict]:
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM coach_assignments WHERE profile_id=? ORDER BY status ASC,id DESC",
            (profile_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def toggle_assignment(assignment_id: int, profile_id: int) -> bool:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            "SELECT status FROM coach_assignments WHERE id=? AND profile_id=?",
            (assignment_id, profile_id),
        ).fetchone()
        if not row:
            return False
        status = "complete" if row["status"] == "active" else "active"
        completed_at = now if status == "complete" else None
        con.execute(
            "UPDATE coach_assignments SET status=?,completed_at=? WHERE id=? AND profile_id=?",
            (status, completed_at, assignment_id, profile_id),
        )
    return True


def save_report_share(job_id: str, profile_id: int, token_hash: str, expires_at: str) -> None:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        con.execute(
            "INSERT INTO report_shares(job_id,profile_id,token_hash,created_at,expires_at) VALUES(?,?,?,?,?)",
            (job_id, profile_id, token_hash, now, expires_at),
        )


def get_report_share(token_hash: str) -> dict | None:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            "SELECT * FROM report_shares WHERE token_hash=? AND revoked_at IS NULL AND expires_at>?",
            (token_hash, now),
        ).fetchone()
    return dict(row) if row else None


def list_active_report_shares(job_id: str, profile_id: int) -> list[dict]:
    """Coach links that are still live for this fight, soonest to expire first.

    The token itself is only ever stored as a digest, so a link can be counted
    and dated here but never shown again after the moment it was created.
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        rows = con.execute(
            "SELECT created_at,expires_at FROM report_shares"
            " WHERE job_id=? AND profile_id=? AND revoked_at IS NULL AND expires_at>?"
            " ORDER BY expires_at",
            (job_id, profile_id, now),
        ).fetchall()
    return [dict(row) for row in rows]


def revoke_report_shares(job_id: str, profile_id: int) -> int:
    """Kill every live coach link for this fight and report how many died.

    Expired links are excluded deliberately. They already fail to open, so
    sweeping them in would inflate the count the report page shows and tell
    the athlete three links were killed when only two could still be used.
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            "UPDATE report_shares SET revoked_at=?"
            " WHERE job_id=? AND profile_id=? AND revoked_at IS NULL AND expires_at>?",
            (now, job_id, profile_id, now),
        )
        return int(cursor.rowcount or 0)


def delete_account(account_id: int) -> dict | None:
    account = get_account(account_id)
    if not account:
        return None
    profile_id = int(account["profile_id"])
    profile = get_profile(profile_id)
    fights = list_fights(profile_id)
    with connection() as con:
        for fight in fights:
            _remove_annotation_sequences(con, fight["job_id"])
            con.execute("DELETE FROM annotations WHERE job_id=?", (fight["job_id"],))
            con.execute("DELETE FROM fight_reviews WHERE job_id=?", (fight["job_id"],))
            con.execute("DELETE FROM report_shares WHERE job_id=?", (fight["job_id"],))
        con.execute("DELETE FROM fights WHERE profile_id=?", (profile_id,))
        # The roster holds the names of real athletes, entered by the coach
        # who is deleting this workspace - and some of them are minors. It
        # outlived the account it belonged to. Deleted after the fights that
        # reference it, so nothing is left pointing at a row that is gone.
        # Before the roster goes: athlete history and ratings hang off
        # fighter_id, and once the fighters are gone there is nothing left to
        # match them against.
        con.execute(
            "DELETE FROM athlete_sessions WHERE fighter_id IN"
            " (SELECT id FROM fighters WHERE profile_id=?)", (profile_id,))
        con.execute(
            "DELETE FROM athlete_ratings WHERE fighter_id IN"
            " (SELECT id FROM fighters WHERE profile_id=?)", (profile_id,))
        con.execute("DELETE FROM coach_drills WHERE profile_id=?", (profile_id,))
        con.execute("DELETE FROM fighters WHERE profile_id=?", (profile_id,))
        con.execute("DELETE FROM camp_missions WHERE profile_id=?", (profile_id,))
        con.execute("DELETE FROM story_shares WHERE profile_id=?", (profile_id,))
        # Both directions: whom this athlete followed, and who followed them.
        con.execute("DELETE FROM follows WHERE follower_profile_id=? OR followed_profile_id=?",
                    (profile_id, profile_id))
        con.execute("DELETE FROM training_sessions WHERE profile_id=?", (profile_id,))
        con.execute("DELETE FROM points_ledger WHERE profile_id=?", (profile_id,))
        con.execute("DELETE FROM coach_assignments WHERE profile_id=?", (profile_id,))
        # Objectives this account set for athletes stay theirs, unattributed.
        con.execute("UPDATE coach_assignments SET assigned_by_profile_id=NULL WHERE assigned_by_profile_id=?",
                    (profile_id,))
        con.execute("DELETE FROM auth_waits WHERE account_id=?", (int(account_id),))
        con.execute("DELETE FROM coach_links WHERE coach_profile_id=? OR athlete_profile_id=?",
                    (profile_id, profile_id))
        con.execute("DELETE FROM coach_notes WHERE coach_profile_id=? OR athlete_profile_id=?",
                    (profile_id, profile_id))
        # A gym this account owns goes with it, members and all; elsewhere it
        # simply stops being a member.
        con.execute("DELETE FROM org_members WHERE org_id IN (SELECT id FROM organisations WHERE owner_profile_id=?)",
                    (profile_id,))
        con.execute("DELETE FROM organisations WHERE owner_profile_id=?", (profile_id,))
        con.execute("DELETE FROM org_members WHERE profile_id=?", (profile_id,))
        con.execute("DELETE FROM legal_acceptances WHERE profile_id=?", (profile_id,))
        con.execute("DELETE FROM analysis_usage WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM upload_leases WHERE account_id=?", (account_id,))
        # The dead-letter queue carries account_id, so it holds account data
        # and has to go with everything else. Caught by
        # test_every_table_holding_account_data_is_cleared, which is the whole
        # reason that test enumerates tables rather than naming them.
        con.execute("DELETE FROM analysis_failures WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM plan_interest WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM subscription_actions WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM outbound_messages WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM password_reset_tokens WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM email_verification_tokens WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM email_change_tokens WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM oauth_identities WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM two_factor_challenges WHERE account_id=?", (account_id,))
        con.execute(
            "UPDATE security_events SET account_id=NULL,metadata_json='{}' WHERE account_id=?",
            (account_id,),
        )
        con.execute("DELETE FROM sessions WHERE account_id=?", (account_id,))
        con.execute("DELETE FROM accounts WHERE id=?", (account_id,))
        con.execute("DELETE FROM profiles WHERE id=?", (profile_id,))
    return {"account": account, "profile": profile, "fights": fights}


def list_fighters(profile_id: int, include_archived: bool = False) -> list[dict]:
    """The roster for a workspace, newest name last so the list reads stably."""
    init_db()
    clause = "" if include_archived else " AND archived=0"
    with connection() as con:
        rows = con.execute(
            f"SELECT * FROM fighters WHERE profile_id=?{clause} ORDER BY name COLLATE NOCASE",
            (profile_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def create_fighter(profile_id: int, name: str) -> dict | None:
    """Add a fighter, or return the existing one of that name.

    Names are the coach's own labels, so the same name twice is the same
    person rather than an error worth showing anybody.
    """
    cleaned = " ".join(str(name or "").split())[:80]
    if not cleaned:
        return None
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        existing = con.execute(
            "SELECT * FROM fighters WHERE profile_id=? AND name=? COLLATE NOCASE",
            (profile_id, cleaned),
        ).fetchone()
        if existing:
            # Same person, however it was typed. Un-archive rather than insert:
            # a second row would take a second seat and split their fights
            # across two trends.
            con.execute("UPDATE fighters SET archived=0 WHERE id=?", (existing["id"],))
            return dict(existing) | {"archived": 0}
        con.execute(
            "INSERT INTO fighters(profile_id, name, created_at) VALUES(?,?,?)",
            (profile_id, cleaned, now),
        )
        row = con.execute(
            "SELECT * FROM fighters WHERE profile_id=? AND name=? COLLATE NOCASE",
            (profile_id, cleaned),
        ).fetchone()
    return dict(row) if row else None


def get_fighter(profile_id: int, fighter_id: int) -> dict | None:
    """Always scoped to the workspace, so an id from elsewhere resolves to nothing."""
    init_db()
    with connection() as con:
        row = con.execute(
            "SELECT * FROM fighters WHERE id=? AND profile_id=?", (int(fighter_id), profile_id),
        ).fetchone()
    return dict(row) if row else None


def update_fighter_training(profile_id: int, fighter_id: int, setup: dict) -> bool:
    """Save a fighter's training profile (core.drills.clean_setup answers)."""
    init_db()
    with connection() as con:
        changed = con.execute(
            "UPDATE fighters SET stance=?, experience=?, trains_with=?, sessions_per_week=? "
            "WHERE id=? AND profile_id=?",
            (setup.get("stance"), setup.get("experience"), setup.get("trains_with"),
             setup.get("sessions_per_week"), int(fighter_id), profile_id),
        ).rowcount
    return bool(changed)


MAX_COACH_DRILLS = 10


def list_coach_drills(profile_id: int, fighter_id: int) -> list[dict]:
    """A fighter's coach drills, oldest first, the way the coach wrote them."""
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM coach_drills WHERE profile_id=? AND fighter_id=? AND archived=0 ORDER BY id",
            (profile_id, int(fighter_id)),
        ).fetchall()
    return [dict(row) for row in rows]


def add_coach_drill(profile_id: int, fighter_id: int, title: str, instructions: str) -> dict | None:
    """Add a coach drill for a fighter in this workspace; None if it cannot be added."""
    title = " ".join(str(title or "").split())[:80]
    instructions = str(instructions or "").strip()[:600]
    if not title or get_fighter(profile_id, fighter_id) is None:
        return None
    if len(list_coach_drills(profile_id, fighter_id)) >= MAX_COACH_DRILLS:
        return None
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            "INSERT INTO coach_drills(profile_id, fighter_id, title, instructions, created_at) VALUES(?,?,?,?,?)",
            (profile_id, int(fighter_id), title, instructions, now),
        )
        row = con.execute("SELECT * FROM coach_drills WHERE id=?", (cursor.lastrowid,)).fetchone()
    return dict(row) if row else None


def remove_coach_drill(profile_id: int, drill_id: int) -> bool:
    """Archive a coach drill in this workspace."""
    init_db()
    with connection() as con:
        changed = con.execute(
            "UPDATE coach_drills SET archived=1 WHERE id=? AND profile_id=? AND archived=0",
            (int(drill_id), profile_id),
        ).rowcount
    return bool(changed)


def archive_fighter(profile_id: int, fighter_id: int) -> bool:
    """Archived, never deleted: their fights still refer to them."""
    init_db()
    with connection() as con:
        changed = con.execute(
            "UPDATE fighters SET archived=1 WHERE id=? AND profile_id=?",
            (int(fighter_id), profile_id),
        ).rowcount
    return bool(changed)


def delete_fighters(profile_id: int, fighter_ids: list[int]) -> list[dict]:
    """Remove fighters from one workspace for good, with their athlete history.

    Only for an operator's clean-up (tools/delete_qa_test_data.py): the site
    itself archives. Their fights must be deleted first (delete_fight), so no
    fight is left pointing at a fighter that is gone. Returns the rows removed.
    """
    ids = [int(fighter_id) for fighter_id in fighter_ids]
    if not ids:
        return []
    init_db()
    marks = ",".join("?" for _ in ids)
    with connection() as con:
        rows = [dict(row) for row in con.execute(
            f"SELECT * FROM fighters WHERE profile_id=? AND id IN ({marks})", (profile_id, *ids))]
        found = [row["id"] for row in rows]
        if not found:
            return []
        marks = ",".join("?" for _ in found)
        con.execute(f"UPDATE fights SET fighter_id=NULL WHERE profile_id=? AND fighter_id IN ({marks})",
                    (profile_id, *found))
        con.execute(f"DELETE FROM athlete_sessions WHERE fighter_id IN ({marks})", found)
        con.execute(f"DELETE FROM athlete_ratings WHERE fighter_id IN ({marks})", found)
        con.execute(f"DELETE FROM coach_drills WHERE profile_id=? AND fighter_id IN ({marks})", (profile_id, *found))
        con.execute(f"DELETE FROM fighters WHERE profile_id=? AND id IN ({marks})", (profile_id, *found))
    return rows


def assign_fighter_to_fight(profile_id: int, job_id: str, fighter_id: int | None) -> bool:
    """File an existing fight against a fighter, or unfile it.

    Both sides are scoped to the workspace, so neither a fight nor a fighter
    from somebody else's account can be reached by guessing an id. Passing None
    clears the assignment, which is the honest way back from a mistake: a fight
    filed against the wrong person is worse than one filed against nobody,
    because the wrong one silently feeds that fighter's trend.
    """
    init_db()
    with connection() as con:
        if fighter_id is not None:
            owned = con.execute(
                "SELECT 1 FROM fighters WHERE id=? AND profile_id=?",
                (int(fighter_id), profile_id),
            ).fetchone()
            if not owned:
                return False
        changed = con.execute(
            "UPDATE fights SET fighter_id=? WHERE job_id=? AND profile_id=?",
            (int(fighter_id) if fighter_id is not None else None, job_id, profile_id),
        ).rowcount
    return bool(changed)


def set_account_type(profile_id: int, account_type: str) -> str:
    """Athlete or coach. Anything else is treated as athlete."""
    chosen = "coach" if str(account_type).strip().lower() == "coach" else "athlete"
    init_db()
    with connection() as con:
        con.execute("UPDATE profiles SET account_type=? WHERE id=?", (chosen, profile_id))
    return chosen


def record_plan_interest(account_id: int, plan_key: str) -> bool:
    """Note that this account wants to hear when a plan opens.

    Returns True when this is a new request. Asking again is the same request,
    so the timestamp moves and nothing is added: a count of rows here has to
    mean "people who want this", or it is not worth keeping.
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        existing = con.execute(
            "SELECT id FROM plan_interest WHERE account_id=? AND plan_key=?",
            (int(account_id), str(plan_key)),
        ).fetchone()
        if existing:
            # Asking again after a decision reopens the request.
            con.execute(
                "UPDATE plan_interest SET created_at=?, decision=NULL, decided_at=NULL WHERE id=?",
                (now, int(existing["id"])))
            return False
        con.execute(
            "INSERT INTO plan_interest(account_id,plan_key,created_at) VALUES(?,?,?)",
            (int(account_id), str(plan_key), now),
        )
    return True


def plans_wanted_by(account_id: int) -> set[str]:
    """Which plans this account has asked for and is still waiting on, for the page to mark."""
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT plan_key FROM plan_interest WHERE account_id=? AND decision IS NULL", (int(account_id),)
        ).fetchall()
    return {str(row["plan_key"]) for row in rows}


def pending_plan_requests(limit: int = 100) -> list[dict]:
    """Plan requests waiting for the administrator, oldest first (owner, 2026-11-16)."""
    init_db()
    with connection() as con:
        rows = con.execute(
            """SELECT r.account_id, r.plan_key, r.created_at, a.email, a.plan, a.plan_override,
                      a.plan_override_until, a.account_status
               FROM plan_interest r JOIN accounts a ON a.id = r.account_id
               WHERE r.decision IS NULL ORDER BY r.created_at ASC LIMIT ?""",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["current_plan"] = _effective_plan_key(row)
        result.append(item)
    return result


def grant_plan(account_id: int, plan_key: str, days: int | None,
               now: datetime | None = None) -> str | None:
    """Give an account a plan for `days` days (None: no end date) and close its requests.

    Returns the end time (ISO, UTC) or None for no end date. Billing state is
    not touched. The request for this plan is marked granted and the person's
    other waiting requests closed, since they now hold the plan chosen here.
    """
    if plan_key not in PLANS or plan_key == "free":
        raise ValueError(f"Unknown plan: {plan_key}")
    if days is not None and not 1 <= int(days) <= 3660:
        raise ValueError("A plan is given for 1 to 3660 days, or with no end date.")
    init_db()
    now = now or datetime.now(timezone.utc)
    until = (now + timedelta(days=int(days))).isoformat() if days is not None else None
    with connection() as con:
        changed = con.execute(
            "UPDATE accounts SET plan_override=?, plan_override_until=? WHERE id=?",
            (plan_key, until, int(account_id))).rowcount
        if not changed:
            raise ValueError("No such account.")
        con.execute(
            """UPDATE plan_interest SET decision=CASE WHEN plan_key=? THEN 'granted' ELSE 'closed' END,
               decided_at=? WHERE account_id=? AND decision IS NULL""",
            (plan_key, now.isoformat(), int(account_id)))
    return until


def decline_plan_request(account_id: int, plan_key: str) -> bool:
    """Say no to one waiting plan request. The account's plan is not changed."""
    init_db()
    with connection() as con:
        return con.execute(
            """UPDATE plan_interest SET decision='declined', decided_at=?
               WHERE account_id=? AND plan_key=? AND decision IS NULL""",
            (datetime.now(timezone.utc).isoformat(), int(account_id), str(plan_key))).rowcount == 1


def clear_expired_plan_overrides(now: datetime | None = None) -> int:
    """Remove plans whose end date has passed, so the stored row says what holds.

    effective_plan_key already ignores an ended plan; this only tidies up.
    """
    init_db()
    moment = (now or datetime.now(timezone.utc)).isoformat()
    with connection() as con:
        return con.execute(
            """UPDATE accounts SET plan_override=NULL, plan_override_until=NULL
               WHERE plan_override_until IS NOT NULL AND plan_override_until<=?""",
            (moment,)).rowcount


def plan_interest_counts() -> dict[str, int]:
    """How many accounts asked for each plan. For the operator, not the visitor."""
    init_db()
    with connection() as con:
        rows = con.execute(
            "SELECT plan_key, COUNT(*) AS total FROM plan_interest GROUP BY plan_key"
        ).fetchall()
    return {str(row["plan_key"]): int(row["total"]) for row in rows}


# Counting a page view must not cost more than serving one.
#
# Every write in this module opens a connection and closes it again, and
# closing the last open connection checkpoints the WAL. Measured on the
# development machine: 19 ms for one counted view - 0.2 ms of which is the
# statement - against the 8-9 ms the app takes to build the page being
# counted. Everywhere else in this module that cost is paid once per action a
# person took. Here it would be paid on every page view, so views are added up
# in memory and written in one batch when the buffer is old enough or wide
# enough.
#
# A crash loses at most FLUSH_SECONDS of counts. For "is anyone visiting the
# site" that is a rounding error; it is also the reason nothing that has to be
# exact should ever be counted this way.
_PAGE_VIEW_FLUSH_SECONDS = 30.0
_PAGE_VIEW_FLUSH_ROWS = 100
_pending_page_views: collections.Counter = collections.Counter()
_page_view_lock = threading.Lock()
_page_views_flushed_at = 0.0


def record_page_view(path: str, *, day: str | None = None) -> None:
    """Note one view of this path. Written to the database in a batch.

    Nothing about who asked is recorded - see the table comment. Days are UTC
    so a count cannot move when the host's timezone does.
    """
    global _page_views_flushed_at
    stamp = str(day or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
    now = time.monotonic()
    with _page_view_lock:
        _pending_page_views[(stamp, str(path)[:200])] += 1
        if not _page_views_flushed_at:
            _page_views_flushed_at = now
        due = (now - _page_views_flushed_at >= _PAGE_VIEW_FLUSH_SECONDS
               or len(_pending_page_views) >= _PAGE_VIEW_FLUSH_ROWS)
    if due:
        flush_page_views()


def flush_page_views() -> int:
    """Write everything counted since the last write. Returns views written.

    A failed write puts the counts back rather than dropping them, so a locked
    database delays the numbers instead of losing them.
    """
    global _page_views_flushed_at
    with _page_view_lock:
        pending = list(_pending_page_views.items())
        _pending_page_views.clear()
        _page_views_flushed_at = time.monotonic()
    if not pending:
        return 0
    try:
        # Inside the try, not before it. The buffer has already been emptied by
        # this point, so anything that raises between here and the write loses
        # the counts it was holding - which is what init_db() raising did.
        init_db()
        with connection() as con:
            con.executemany(
                "INSERT INTO page_views(day,path,views) VALUES(?,?,?) "
                "ON CONFLICT(day,path) DO UPDATE SET views=views+excluded.views",
                [(day, path, count) for (day, path), count in pending],
            )
    except Exception:
        with _page_view_lock:
            for key, count in pending:
                _pending_page_views[key] += count
        raise
    return sum(count for _key, count in pending)


def _flush_page_views_at_exit() -> None:
    """One last write on the way out, and never a traceback on the way out.

    By interpreter shutdown the database can be gone - at the end of a test run
    the temporary directory holding it has already been removed - and an atexit
    handler that raises prints its traceback after everything else has
    finished, where it reads as a crash in whatever ran last. Losing the last
    few counts is the lesser of the two.
    """
    try:
        flush_page_views()
    except Exception:
        LOGGER.debug("page_views_not_flushed_at_exit", exc_info=True)


atexit.register(_flush_page_views_at_exit)


def page_view_summary(days: int = 30) -> dict:
    """Recent traffic, for the operator: per day, per page, and the total.

    Days with no visitors are returned as zero rather than left out. A gap in
    a list of dates reads as a missing measurement; a zero is the measurement.

    Flushes first, so the operator is never shown a number that is behind what
    has already been counted.
    """
    flush_page_views()
    init_db()
    span = max(1, int(days))
    first = (datetime.now(timezone.utc) - timedelta(days=span - 1)).strftime("%Y-%m-%d")
    with connection() as con:
        per_day = {
            str(row["day"]): int(row["views"]) for row in con.execute(
                "SELECT day, SUM(views) AS views FROM page_views "
                "WHERE day >= ? GROUP BY day", (first,)).fetchall()
        }
        pages = [
            {"path": str(row["path"]), "views": int(row["views"])}
            for row in con.execute(
                "SELECT path, SUM(views) AS views FROM page_views "
                "WHERE day >= ? GROUP BY path ORDER BY views DESC, path", (first,)).fetchall()
        ]
    today = datetime.now(timezone.utc)
    timeline = []
    for offset in range(span - 1, -1, -1):
        stamp = (today - timedelta(days=offset)).strftime("%Y-%m-%d")
        timeline.append({"day": stamp, "views": per_day.get(stamp, 0)})
    return {"days": timeline, "pages": pages, "total": sum(per_day.values())}


# ---------------------------------------------------------------------------
# Public athlete profiles and follows (core/social.py holds the rules)
# ---------------------------------------------------------------------------

class HandleTaken(ValueError):
    pass


def get_profile_by_handle(handle: str) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute("SELECT * FROM profiles WHERE handle=?", (handle,)).fetchone()
        return dict(row) if row else None


def search_profiles_by_handle(prefix: str, limit: int = 10) -> list[dict]:
    """Profiles whose handle starts with ``prefix`` (already lowercase, safe chars).

    Who may see each is decided by the caller (core/social.py), not here."""
    init_db()
    escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM profiles WHERE handle LIKE ? ESCAPE '\\' ORDER BY handle LIMIT ?",
            (escaped + "%", max(1, min(int(limit), 25))),
        ).fetchall()
    return [dict(row) for row in rows]


def get_account_by_profile(profile_id: int) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute("SELECT * FROM accounts WHERE profile_id=?", (profile_id,)).fetchone()
        return dict(row) if row else None


def set_public_profile(profile_id: int, handle: str | None, visibility: str, bio: str, gym: str,
                       show_email: bool | None = None) -> None:
    """Raises HandleTaken when another profile already uses the handle.

    show_email None leaves the stored choice as it is.
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        if handle:
            other = con.execute("SELECT id FROM profiles WHERE handle=? AND id<>?", (handle, profile_id)).fetchone()
            if other:
                raise HandleTaken(handle)
        con.execute("UPDATE profiles SET handle=?, visibility=?, bio=?, gym=?, updated_at=? WHERE id=?",
                    (handle, visibility, bio, gym, now, profile_id))
        if show_email is not None:
            con.execute("UPDATE profiles SET show_email=? WHERE id=?", (int(bool(show_email)), profile_id))
        if visibility == "public":
            # Going public accepts everyone already waiting, as a public
            # profile would have on the day they asked.
            con.execute("UPDATE follows SET status='accepted', updated_at=? WHERE followed_profile_id=? AND status='pending'",
                        (now, profile_id))


def follow_status(follower_profile_id: int, followed_profile_id: int) -> str | None:
    init_db()
    with connection() as con:
        row = con.execute("SELECT status FROM follows WHERE follower_profile_id=? AND followed_profile_id=?",
                          (follower_profile_id, followed_profile_id)).fetchone()
        return row["status"] if row else None


def request_follow(follower_profile_id: int, followed_profile_id: int, accepted: bool) -> str:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    status = "accepted" if accepted else "pending"
    with connection() as con:
        con.execute(
            """INSERT INTO follows(follower_profile_id, followed_profile_id, status, created_at, updated_at)
               VALUES(?,?,?,?,?)
               ON CONFLICT(follower_profile_id, followed_profile_id) DO NOTHING""",
            (follower_profile_id, followed_profile_id, status, now, now))
        row = con.execute("SELECT status FROM follows WHERE follower_profile_id=? AND followed_profile_id=?",
                          (follower_profile_id, followed_profile_id)).fetchone()
        return row["status"]


def remove_follow(follower_profile_id: int, followed_profile_id: int) -> bool:
    init_db()
    with connection() as con:
        cursor = con.execute("DELETE FROM follows WHERE follower_profile_id=? AND followed_profile_id=?",
                             (follower_profile_id, followed_profile_id))
        return cursor.rowcount > 0


def accept_follow(follower_profile_id: int, followed_profile_id: int) -> bool:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            "UPDATE follows SET status='accepted', updated_at=? WHERE follower_profile_id=? AND followed_profile_id=? AND status='pending'",
            (now, follower_profile_id, followed_profile_id))
        return cursor.rowcount > 0


def list_follows(profile_id: int, *, direction: str, status: str = "accepted") -> list[dict]:
    """direction 'followers' (who follows profile_id) or 'following' (whom it follows)."""
    init_db()
    mine, theirs = (("followed_profile_id", "follower_profile_id") if direction == "followers"
                    else ("follower_profile_id", "followed_profile_id"))
    with connection() as con:
        rows = con.execute(
            f"""SELECT p.id, p.display_name, p.handle, p.photo_path, f.status, f.created_at
                FROM follows f JOIN profiles p ON p.id = f.{theirs}
                WHERE f.{mine}=? AND f.status=? ORDER BY f.created_at DESC""",
            (profile_id, status)).fetchall()
        return [dict(row) for row in rows]


def count_follows(profile_id: int) -> dict:
    init_db()
    with connection() as con:
        followers = con.execute("SELECT COUNT(*) FROM follows WHERE followed_profile_id=? AND status='accepted'",
                                (profile_id,)).fetchone()[0]
        following = con.execute("SELECT COUNT(*) FROM follows WHERE follower_profile_id=? AND status='accepted'",
                                (profile_id,)).fetchone()[0]
        return {"followers": int(followers), "following": int(following)}



# ---- Coach access by the athlete's consent (owner's brief, 2026-11-14) ------

COACH_INVITE_DAYS = 14


def create_coach_invite(coach_profile_id: int, email: str, token_hash: str) -> dict:
    """A pending invitation from a coach. Only the token's digest is stored."""
    init_db()
    now = datetime.now(timezone.utc)
    with connection() as con:
        cursor = con.execute(
            """INSERT INTO coach_links(coach_profile_id,invite_email,token_hash,status,created_at,expires_at)
               VALUES(?,?,?,'pending',?,?)""",
            (int(coach_profile_id), email.strip().lower()[:254], token_hash, now.isoformat(),
             (now + timedelta(days=COACH_INVITE_DAYS)).isoformat()))
        return dict(con.execute("SELECT * FROM coach_links WHERE id=?", (cursor.lastrowid,)).fetchone())


def coach_invite_by_token(token_hash: str) -> dict | None:
    """A pending, unexpired invitation by its token digest."""
    init_db()
    with connection() as con:
        row = con.execute(
            "SELECT * FROM coach_links WHERE token_hash=? AND status='pending' AND expires_at>?",
            (token_hash, datetime.now(timezone.utc).isoformat())).fetchone()
    return dict(row) if row else None


def answer_coach_invite(link_id: int, athlete_profile_id: int, accept: bool) -> bool:
    """The athlete's answer. A link the athlete already has with this coach is kept, not doubled."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute("SELECT * FROM coach_links WHERE id=? AND status='pending'", (int(link_id),)).fetchone()
        if not row or int(row["coach_profile_id"]) == int(athlete_profile_id):
            return False
        if accept:
            con.execute(
                "UPDATE coach_links SET status='ended',ended_at=? WHERE coach_profile_id=? AND athlete_profile_id=?"
                " AND status='active'", (now, int(row["coach_profile_id"]), int(athlete_profile_id)))
        con.execute("UPDATE coach_links SET status=?,athlete_profile_id=?,responded_at=? WHERE id=?",
                    ("active" if accept else "declined", int(athlete_profile_id), now, int(link_id)))
    return True


def end_coach_link(link_id: int, profile_id: int) -> bool:
    """Either side ends a link, or the coach withdraws a pending invitation."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute(
            """UPDATE coach_links SET status='ended',ended_at=? WHERE id=? AND status IN ('pending','active')
               AND (coach_profile_id=? OR athlete_profile_id=?)""",
            (now, int(link_id), int(profile_id), int(profile_id)))
    return cursor.rowcount > 0


def coach_links_for_coach(coach_profile_id: int) -> list[dict]:
    """The coach's active athletes and pending invitations, with names."""
    init_db()
    with connection() as con:
        rows = con.execute(
            """SELECT l.*, p.display_name AS athlete_name, p.handle AS athlete_handle
               FROM coach_links l LEFT JOIN profiles p ON p.id = l.athlete_profile_id
               WHERE l.coach_profile_id=? AND (l.status='active' OR (l.status='pending' AND l.expires_at>?))
               ORDER BY l.status, l.id DESC""",
            (int(coach_profile_id), datetime.now(timezone.utc).isoformat())).fetchall()
    return [dict(row) for row in rows]


def coach_links_for_athlete(athlete_profile_id: int) -> list[dict]:
    """The coaches who can see this athlete's fights, with names."""
    init_db()
    with connection() as con:
        rows = con.execute(
            """SELECT l.*, p.display_name AS coach_name, p.handle AS coach_handle
               FROM coach_links l LEFT JOIN profiles p ON p.id = l.coach_profile_id
               WHERE l.athlete_profile_id=? AND l.status='active' ORDER BY l.id DESC""",
            (int(athlete_profile_id),)).fetchall()
    return [dict(row) for row in rows]


def coach_can_view(coach_profile_id: int, athlete_profile_id: int) -> bool:
    """A direct link the athlete accepted. Gym memberships give no access since
    the Gym invite feature was removed (owner, 2026-11-30)."""
    if int(coach_profile_id) == int(athlete_profile_id):
        return False
    init_db()
    with connection() as con:
        row = con.execute(
            "SELECT 1 FROM coach_links WHERE coach_profile_id=? AND athlete_profile_id=? AND status='active'",
            (int(coach_profile_id), int(athlete_profile_id))).fetchone()
    return row is not None


def add_coach_note(coach_profile_id: int, athlete_profile_id: int, body: str, job_id: str | None = None) -> int:
    init_db()
    with connection() as con:
        cursor = con.execute(
            "INSERT INTO coach_notes(coach_profile_id,athlete_profile_id,job_id,body,created_at) VALUES(?,?,?,?,?)",
            (int(coach_profile_id), int(athlete_profile_id), job_id, body.strip()[:2000],
             datetime.now(timezone.utc).isoformat()))
        return int(cursor.lastrowid)


def list_coach_notes(athlete_profile_id: int, coach_profile_id: int | None = None) -> list[dict]:
    """An athlete's notes from coaches, newest first; one coach's only when given."""
    init_db()
    query = ("SELECT n.*, p.display_name AS coach_name FROM coach_notes n "
             "LEFT JOIN profiles p ON p.id = n.coach_profile_id WHERE n.athlete_profile_id=?")
    params: list = [int(athlete_profile_id)]
    if coach_profile_id is not None:
        query += " AND n.coach_profile_id=?"
        params.append(int(coach_profile_id))
    with connection() as con:
        rows = con.execute(query + " ORDER BY n.id DESC LIMIT 200", tuple(params)).fetchall()
    return [dict(row) for row in rows]


# ---- Gyms and organisations (owner's brief, 2026-11-14) --------------------

ORG_ROLES = ("coach", "athlete")


def create_organisation(owner_profile_id: int, name: str) -> dict:
    """A gym, with its creator as its owner (who also coaches in it)."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        cursor = con.execute("INSERT INTO organisations(name,owner_profile_id,created_at) VALUES(?,?,?)",
                             (name.strip()[:80], int(owner_profile_id), now))
        org_id = int(cursor.lastrowid)
        con.execute("""INSERT INTO org_members(org_id,profile_id,role,status,created_at,responded_at)
                       VALUES(?,?,'owner','active',?,?)""", (org_id, int(owner_profile_id), now, now))
        return dict(con.execute("SELECT * FROM organisations WHERE id=?", (org_id,)).fetchone())


def organisation_owned_by(profile_id: int) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute("SELECT * FROM organisations WHERE owner_profile_id=? ORDER BY id LIMIT 1",
                          (int(profile_id),)).fetchone()
    return dict(row) if row else None


def memberships_of(profile_id: int) -> list[dict]:
    """The gyms this profile is an active member of, with the gym's name."""
    init_db()
    with connection() as con:
        rows = con.execute(
            """SELECT m.*, o.name AS org_name, o.owner_profile_id FROM org_members m
               JOIN organisations o ON o.id = m.org_id WHERE m.profile_id=? AND m.status='active' ORDER BY o.name""",
            (int(profile_id),)).fetchall()
    return [dict(row) for row in rows]


def organisation_members(org_id: int) -> list[dict]:
    """Active members and unexpired invitations, with names."""
    init_db()
    with connection() as con:
        rows = con.execute(
            """SELECT m.id, m.org_id, m.profile_id, m.role, m.status, m.invite_email, m.created_at,
                      m.expires_at, m.responded_at, p.display_name AS name, p.handle AS handle
               FROM org_members m LEFT JOIN profiles p ON p.id = m.profile_id
               WHERE m.org_id=? AND (m.status='active' OR (m.status='pending' AND m.expires_at>?))
               ORDER BY CASE m.role WHEN 'owner' THEN 0 WHEN 'coach' THEN 1 ELSE 2 END, m.status, name""",
            (int(org_id), datetime.now(timezone.utc).isoformat())).fetchall()
    return [dict(row) for row in rows]


def create_org_invite(org_id: int, role: str, email: str, token_hash: str) -> dict:
    if role not in ORG_ROLES:
        raise ValueError("role")
    init_db()
    now = datetime.now(timezone.utc)
    with connection() as con:
        cursor = con.execute(
            """INSERT INTO org_members(org_id,role,status,invite_email,token_hash,created_at,expires_at)
               VALUES(?,?,'pending',?,?,?,?)""",
            (int(org_id), role, email.strip().lower()[:254], token_hash, now.isoformat(),
             (now + timedelta(days=COACH_INVITE_DAYS)).isoformat()))
        return dict(con.execute("SELECT * FROM org_members WHERE id=?", (cursor.lastrowid,)).fetchone())


def org_invite_by_token(token_hash: str) -> dict | None:
    init_db()
    with connection() as con:
        row = con.execute(
            """SELECT m.*, o.name AS org_name, o.owner_profile_id FROM org_members m
               JOIN organisations o ON o.id = m.org_id
               WHERE m.token_hash=? AND m.status='pending' AND m.expires_at>?""",
            (token_hash, datetime.now(timezone.utc).isoformat())).fetchone()
    return dict(row) if row else None


def answer_org_invite(member_id: int, profile_id: int, accept: bool) -> bool:
    """The invitee's answer. Someone already active in the gym is not added twice."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute("SELECT * FROM org_members WHERE id=? AND status='pending'", (int(member_id),)).fetchone()
        if not row:
            return False
        if accept and con.execute("SELECT 1 FROM org_members WHERE org_id=? AND profile_id=? AND status='active'",
                                  (row["org_id"], int(profile_id))).fetchone():
            con.execute("UPDATE org_members SET status='ended',ended_at=? WHERE id=?", (now, int(member_id)))
            return True
        con.execute("UPDATE org_members SET status=?,profile_id=?,responded_at=?,token_hash=NULL WHERE id=?",
                    ("active" if accept else "declined", int(profile_id), now, int(member_id)))
    return True


def end_org_membership(member_id: int, actor_profile_id: int) -> bool:
    """The owner removes a member or withdraws an invitation; a member leaves. The owner cannot leave."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with connection() as con:
        row = con.execute(
            """SELECT m.*, o.owner_profile_id FROM org_members m JOIN organisations o ON o.id = m.org_id
               WHERE m.id=? AND m.status IN ('pending','active')""", (int(member_id),)).fetchone()
        if not row or row["role"] == "owner":
            return False
        if int(actor_profile_id) not in {int(row["owner_profile_id"]), int(row["profile_id"] or -1)}:
            return False
        con.execute("UPDATE org_members SET status='ended',ended_at=?,token_hash=NULL WHERE id=?",
                    (now, int(member_id)))
    return True


def gym_athletes_for_coach(coach_profile_id: int) -> list[dict]:
    """Athletes a coach can see through their gyms, with the gym's name."""
    init_db()
    with connection() as con:
        rows = con.execute(
            """SELECT DISTINCT a.profile_id AS athlete_profile_id, p.display_name AS athlete_name,
                      p.handle AS athlete_handle, o.name AS org_name
               FROM org_members c JOIN org_members a ON a.org_id = c.org_id
               JOIN organisations o ON o.id = c.org_id LEFT JOIN profiles p ON p.id = a.profile_id
               WHERE c.profile_id=? AND c.status='active' AND c.role IN ('owner','coach')
                 AND a.status='active' AND a.role='athlete' AND a.profile_id<>?
               ORDER BY athlete_name""",
            (int(coach_profile_id), int(coach_profile_id))).fetchall()
    return [dict(row) for row in rows]
