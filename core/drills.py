"""Step-by-step versions of the coaching drills (owner, 2026-11-26).

The competitor teardown showed drills written as steps - set it up, do it,
what a clean rep looks like, reset - read far better than one line. These are
the five pose drills core/coaching.py prescribes (POSE_DIMENSIONS), keyed by
the same names, so a report shows the steps for the drill its own measurement
chose. Nothing here is measured: it is coaching instruction, kept generic
enough to be true for orthodox and southpaw fighters alike, and the stance
note says only what holds for both.
"""

from __future__ import annotations

DRILL_STEPS: dict[str, dict] = {
    "Guard-return audit": {
        "steps": [
            ("Set up", "A partner on pads or in light gloves at punching range. You in your fighting stance."),
            ("Do it", "Throw a two- or three-strike combination. On the last strike, bring both hands back to your face before you move."),
            ("Clean rep", "Chin down, rear hand at your cheek, lead hand at eye level, elbows in, all before your partner's tap arrives."),
            ("Reset", "One second after your last strike your partner taps a light counter at your head. If a hand was not home, the rep does not count: step out and go again."),
        ],
        "stance": "Whatever your stance, the hand that just punched comes back along the line it went out on, and the other hand never leaves your face.",
        "solo": "No partner today: 3 x 2 min of shadowboxing in front of a mirror or your phone camera, freezing for one count with both hands home after every combination.",
    },
    "Balanced-finish rounds": {
        "steps": [
            ("Set up", "A bag or a partner on pads. Start in stance with your weight centred between your feet."),
            ("Do it", "Throw your usual entry, a kick or a two- or three-strike combination, and finish it back in stance."),
            ("Clean rep", "You hold the finish for one count without hopping, leaning or crossing your feet, ready to throw again straight away."),
            ("Reset", "If you stumble or need an extra step to catch yourself, the rep does not count. Reset your stance and repeat it."),
        ],
        "stance": "After a kick, put the kicking leg back where it started unless you mean to switch stance; letting it fall forward is where balance goes.",
        "solo": "No partner today: 3 x 90 sec of shadow kicks and combinations, freezing for one count in stance after each.",
    },
    "Centre-line movement rounds": {
        "steps": [
            ("Set up", "Mark the centre of the ring or mat with tape. A partner on pads or in light sparring."),
            ("Do it", "After each exchange, leave at an angle, stepping off to the side rather than straight back, then work your way back to the mark."),
            ("Clean rep", "You never back straight up to the ropes, and you are back near the mark within two steps of every exchange."),
            ("Reset", "If your back touches the ropes or you retreat in a straight line, stop, walk back to the centre and restart."),
        ],
        "stance": "Whichever way you leave, make the first step with the foot on that side, so your feet never cross.",
        "solo": "No partner today: 3 x 2 min of shadowboxing around a marked spot, angling off after every combination and returning to it.",
    },
    "Forward-pressure rounds": {
        "steps": [
            ("Set up", "A partner on pads who keeps moving back and to the side, throwing the odd light counter."),
            ("Do it", "Every time your partner steps back, step in after them and take the space back, hands up."),
            ("Clean rep", "Lead foot first and rear foot following, feet staying at stance width: no lunging, no crossing, and you cut the angle instead of following them in a straight line."),
            ("Reset", "If you circle away or stand and wait, your partner calls reset and you start again from the centre."),
        ],
        "stance": "Moving forward, the lead foot steps first and the rear foot follows, in either stance.",
        "solo": "No partner today: 3 x 2 min of shadowboxing moving forward with short steps, a jab every two steps, never crossing your feet.",
    },
    "Step-count rounds": {
        "steps": [
            ("Set up", "A partner on pads calling combinations, or light sparring."),
            ("Do it", "Never throw more than two strikes from the same spot. After two, move: a step, a pivot or an angle."),
            ("Clean rep", "Your feet move before or after every pair of strikes, and you are never flat-footed for a third."),
            ("Reset", "Your partner counts. Three strikes without a step and you stop and restart."),
        ],
        "stance": "Change angles by pivoting on your lead foot, the front foot in either stance.",
        "solo": "No partner today: 4 x 2 min of shadowboxing with one rule: two strikes, then move.",
    },
    # Added 2026-11-30 (owner: "not only guard ... a lot of possible works"):
    # for the movement the analysis measures beyond guard and balance.
    "Pace rounds": {
        "steps": [
            ("Set up", "A timer and a bag, pads or a partner. Count your strikes and steps in the first 20 seconds of each round."),
            ("Do it", "Work at the pace you would fight at, then keep that same pace to the bell."),
            ("Clean rep", "The last 20 seconds are as busy as the first 20: the same number of strikes and the same amount of movement."),
            ("Reset", "If the last 20 seconds were slower, that round does not count: rest, then go again."),
        ],
        "stance": "In either stance, breathe out on every strike - holding your breath is what empties the tank.",
        "solo": "No partner today: 6 x 1 min of shadowboxing at fight pace with 30 seconds' rest, the last 20 seconds of each as busy as the first.",
    },
    "Angle rounds": {
        "steps": [
            ("Set up", "A partner on pads who walks you down, steadily and straight at you."),
            ("Do it", "Each time they step in, do not step straight back: step off to the side and pivot, so they are facing empty space."),
            ("Clean rep", "After the step-off you are facing them from a new angle, hands up, ready to strike - and nowhere near the ropes."),
            ("Reset", "Two steps straight back and the rep does not count: walk back to the centre and start again."),
        ],
        "stance": "Step off to the side of your lead foot and pivot on it, in either stance.",
        "solo": "No partner today: 3 x 2 min of shadowboxing around a marked spot - after every combination, step off and pivot instead of backing away.",
    },
}


# The same drill in the words of the fighter's own sport (owner, 2026-11-30:
# "more personal exercises"). The base steps above talk about kicks, which is
# wrong for a boxer, and about a ring, which is wrong in a cage. Only the parts
# that differ are replaced; everything else is the base drill. Coaching
# instruction, not measurement.
SPORT_STEPS: dict[str, dict[str, dict]] = {
    "Guard-return audit": {
        "kicking": {"Do it": "Throw a two- or three-strike combination, finishing on a kick every few reps. As the last strike comes back, or the kicking leg lands, both hands are back at your face before you move."},
        "mma": {"Do it": "Throw a two- or three-strike combination, and every few reps finish with a fake level change. Come back up with both hands at your face before you move."},
    },
    "Balanced-finish rounds": {
        "boxing": {
            "Do it": "Throw your usual two- or three-punch combination, finishing on a hook or a cross, and finish back in stance.",
            "stance": "After a cross or a hook, let the rear heel turn and come back; do not let your weight fall onto the lead foot.",
            "solo": "No partner today: 3 x 90 sec of shadow combinations, freezing for one count in stance after each.",
        },
        "taekwondo": {"Do it": "Throw a roundhouse, a back kick or a cut kick and land back in your fighting stance, ready to kick again straight away."},
        "mma": {"Do it": "Throw a combination that ends in a kick, or finish on a level change, and come back to your stance."},
    },
    "Centre-line movement rounds": {
        "mma": {"Clean rep": "You never back straight onto the fence, and you are back near the mark within two steps of every exchange.",
                "Reset": "If your back touches the fence or you retreat in a straight line, stop, walk back to the centre and restart."},
        "taekwondo": {"Clean rep": "You never back straight towards the boundary line - stepping over it costs a penalty - and you are back near the mark within two steps of every exchange.",
                      "Reset": "If you reach the boundary line or retreat in a straight line, stop, walk back to the centre and restart."},
    },
    "Pace rounds": {
        "kicking": {"Do it": "Work at the pace you would fight at - punches and kicks - then keep that same pace to the bell."},
        "taekwondo": {"Do it": "Kick at the pace you would fight at, bouncing between kicks, then keep that same pace to the bell."},
    },
    "Angle rounds": {
        "mma": {"Clean rep": "After the step-off you are facing them from a new angle, hands up, ready to strike - and off the fence."},
        "taekwondo": {"Clean rep": "After the step-off you are facing them from a new angle, ready to kick - and away from the boundary line."},
    },
    "Forward-pressure rounds": {
        "kicking": {"Do it": "Every time your partner steps back, step in after them behind a jab or a teep and take the space back, hands up."},
        "taekwondo": {"Do it": "Every time your partner steps back, follow them with a cut kick or a push with the front leg and take the space back."},
        "mma": {"Do it": "Every time your partner steps back, step in after them and cut them off towards the fence, hands up."},
    },
}


def sport_group(sport: str | None) -> str | None:
    """The wording group for a sport: boxing, kicking, taekwondo or mma."""
    sport = str(sport or "").lower()
    if sport in {"kickboxing", "muay_thai"}:
        return "kicking"
    return sport if sport in {"boxing", "taekwondo", "mma"} else None


def drill_steps(name: str, sport: str | None = None) -> dict | None:
    """The step-by-step version of a drill, by its name (with or without "Fighter X · ").

    With a sport, the steps are the ones for that sport (SPORT_STEPS).
    """
    key = str(name or "").split(" · ", 1)[-1].strip()
    entry = DRILL_STEPS.get(key)
    if entry is None:
        return None
    changes = (SPORT_STEPS.get(key) or {}).get(sport_group(sport) or "", {})
    return {
        "steps": [{"label": label, "text": changes.get(label, text)} for label, text in entry["steps"]],
        "stance": changes.get("stance", entry["stance"]),
        "solo": changes.get("solo", entry["solo"]),
    }


# How much of the drill, from how far the fighter's own number sits below the
# line WarriorIQ flags as worth training (core.metric_catalog bands). Far
# below: slow it down and get the shape right first. Just below, or only
# behind the opponent: the same shape at fight pace. A coaching judgement on
# a measured number, not a validated norm - which is why the level always says
# what it was chosen from.
LEVELS = ("Foundation", "Build", "Sharpen")
LEVEL_ROUNDS: dict[str, dict[str, str]] = {
    "Guard-return audit": {
        "Foundation": "5 x 60 sec at half pace: one strike at a time, and both hands home before the next one. Speed comes later.",
        "Build": "4 x 90 sec: after every exchange, freeze in stance and confirm both hands have returned before the partner counters.",
        "Sharpen": "3 x 2 min at fight pace: your partner counters at random after any combination; both hands are home before it lands.",
    },
    "Step-count rounds": {
        "Foundation": "5 x 60 sec, slowly: two strikes, then two steps. Until moving between strikes happens without thinking.",
        "Build": "4 x 2 min: no more than two strikes without changing position. Feet before hands, every exchange.",
        "Sharpen": "3 x 2 min in light sparring: never two exchanges from the same spot.",
    },
    "Forward-pressure rounds": {
        "Foundation": "5 x 60 sec walk-through: your partner steps back, you step after them with your hands up. No strikes yet.",
        "Build": "4 x 2 min: every time your partner steps back, take the space. Reset if you circle away instead of closing.",
        "Sharpen": "3 x 2 min at fight pace: cut the angle when they circle, and finish every chase with a combination.",
    },
    "Pace rounds": {
        "Foundation": "6 x 1 min at a pace you can hold, 1 min rest: the last 20 seconds as busy as the first.",
        "Build": "6 x 1 min at fight pace, 30 sec rest: the last 20 seconds as busy as the first.",
        "Sharpen": "8 x 1 min at fight pace, 20 sec rest, with your partner pushing the pace in the last 20 seconds.",
    },
    "Angle rounds": {
        "Foundation": "5 x 60 sec walk-through: your partner steps in slowly, you step off and pivot. No strikes yet.",
        "Build": "4 x 2 min: every time your partner steps in, step off and pivot instead of backing up.",
        "Sharpen": "3 x 2 min: your partner jabs as they step in; slip or parry, step off and fire back from the new angle.",
    },
    "Balanced-finish rounds": {
        "Foundation": "5 x 60 sec: single techniques only, holding the finish in stance for two counts before the next one.",
        "Build": "4 x 90 sec: finish each legal technique in stance, hold for one count, then move without crossing the feet.",
        "Sharpen": "3 x 2 min at fight pace: three-strike combinations ending on your hardest strike, ready to throw again without an extra step.",
    },
}


def drill_level(metric: str, measured: float, flag_line: float | None) -> str:
    """Foundation, Build or Sharpen, from the fighter's number against the flag line."""
    if flag_line is None or flag_line <= 0:
        return "Build"
    if measured < flag_line * 0.5:
        return "Foundation"
    if measured < flag_line:
        return "Build"
    return "Sharpen"


def level_rounds(name: str, level: str) -> str | None:
    """The rounds for a drill at a level, or None when the drill has no levels."""
    key = str(name or "").split(" · ", 1)[-1].strip()
    return (LEVEL_ROUNDS.get(key) or {}).get(level)


# --- The fighter's own training profile (owner, 2026-11-30) ---------------
# Four answers a fighter or their coach gives once, on Fight Camp: stance,
# experience, what they train with and how often. Nothing here is measured;
# it decides how the measured drill is put to this person.
STANCES = {"orthodox": "Orthodox", "southpaw": "Southpaw"}
EXPERIENCE = {"beginner": "Beginner", "amateur": "Amateur", "pro": "Pro"}
TRAINS_WITH = {"partner": "A partner or coach", "bag": "A bag", "alone": "On my own"}
MAX_SESSIONS = 14

# The stance note for each drill, for the fighter's own stance, in place of
# the "whatever your stance" line.
STANCE_NOTES: dict[str, dict[str, str]] = {
    "Guard-return audit": {
        "orthodox": "Your right hand is the rear hand: after every cross it comes straight back to your right cheek, and your left stays at eye level.",
        "southpaw": "Your left hand is the rear hand: after every straight left it comes straight back to your left cheek, and your right stays at eye level.",
    },
    "Balanced-finish rounds": {
        "orthodox": "After any strike from your right side, the right foot goes back behind you where it started - that is where your balance comes from.",
        "southpaw": "After any strike from your left side, the left foot goes back behind you where it started - that is where your balance comes from.",
    },
    "Centre-line movement rounds": {
        "orthodox": "Leave to your left, left foot first: against another orthodox fighter that takes you away from their right hand.",
        "southpaw": "Leave to your right, right foot first: against another southpaw that takes you away from their left hand.",
    },
    "Forward-pressure rounds": {
        "orthodox": "Your left foot steps first and the right foot follows; never let the right foot pass the left.",
        "southpaw": "Your right foot steps first and the left foot follows; never let the left foot pass the right.",
    },
    "Pace rounds": {
        "orthodox": "Breathe out on every strike; when you tire, your right hand is the one that drops - bring it home.",
        "southpaw": "Breathe out on every strike; when you tire, your left hand is the one that drops - bring it home.",
    },
    "Angle rounds": {
        "orthodox": "Step off to your left with your left foot and pivot on it, away from an orthodox opponent's right hand.",
        "southpaw": "Step off to your right with your right foot and pivot on it, away from a southpaw opponent's left hand.",
    },
    "Step-count rounds": {
        "orthodox": "Change angles by pivoting on your left foot, your front foot.",
        "southpaw": "Change angles by pivoting on your right foot, your front foot.",
    },
}

# On a bag, for a fighter who trains with one: the drill's idea without a partner.
BAG_ROUNDS: dict[str, str] = {
    "Guard-return audit": "On the bag, 3 x 2 min: after every combination, step back with both hands at your face for one count before the next.",
    "Balanced-finish rounds": "On the bag, 3 x 2 min: hold the finish of every combination in stance for one count; an extra step means the rep does not count.",
    "Centre-line movement rounds": "Around the bag, 3 x 2 min: after every combination, angle off instead of backing straight away.",
    "Forward-pressure rounds": "On the bag, 3 x 2 min: as the bag swings away, step in after it with your hands up and meet it.",
    "Step-count rounds": "On the bag, 4 x 2 min: never more than two strikes from the same spot - move, then strike again.",
    "Pace rounds": "On the bag, 6 x 1 min at fight pace, 30 sec rest: the last 20 seconds as busy as the first.",
    "Angle rounds": "Around the bag, 4 x 2 min: as it swings at you, step off and pivot, then strike it from the new angle.",
}


def _key(name: str) -> str:
    return str(name or "").split(" · ", 1)[-1].strip()


def clean_setup(stance=None, experience=None, trains_with=None, sessions=None) -> dict:
    """The four answers, with anything unknown dropped rather than guessed."""
    try:
        count = int(sessions) if sessions not in (None, "") else None
    except (TypeError, ValueError):
        count = None
    return {
        "stance": stance if stance in STANCES else None,
        "experience": experience if experience in EXPERIENCE else None,
        "trains_with": trains_with if trains_with in TRAINS_WITH else None,
        "sessions_per_week": count if count is not None and 1 <= count <= MAX_SESSIONS else None,
    }


def _step(level: str, by: int) -> str:
    index = LEVELS.index(level) if level in LEVELS else 1
    return LEVELS[max(0, min(len(LEVELS) - 1, index + by))]


def personalize(drill: dict, setup: dict | None = None, progress: dict | None = None) -> dict:
    """A report drill made for this fighter.

    ``drill`` is a drill card: name, prescription, level, level_why and how
    (steps, stance, solo). ``setup`` is clean_setup()'s answers. ``progress``
    is this drill's number in the fighter's last fight of the same sport:
    {"before", "now", "change", "better", "clear"} - a clear improvement moves
    the drill up a level, a clear drop moves it down. Everything said is either
    measured or one of the fighter's own answers, and says which.
    """
    out = dict(drill or {})
    setup = setup or {}
    name = _key(out.get("name", ""))
    notes: list[str] = []
    level = out.get("level")
    if level in LEVELS:
        start = level
        if progress and progress.get("clear"):
            level = _step(level, 1 if progress.get("better") else -1)
        # Experience: a beginner does not start at fight pace, and a pro does
        # not need the half-pace version.
        if setup.get("experience") == "beginner" and level == "Sharpen":
            level = "Build"
        if setup.get("experience") == "pro" and level == "Foundation":
            level = "Build"
        if level != start:
            out["level"] = level
            out["prescription"] = level_rounds(name, level) or out.get("prescription")
            if progress and progress.get("clear") and level == _step(start, 1 if progress.get("better") else -1):
                out["level_why"] = (
                    f"{level} level: {progress.get('label', 'this number')} went from {progress['before']} "
                    f"to {progress['now']} since your last fight, so the drill moves "
                    f"{'up' if progress.get('better') else 'back down'} a level.")
            else:
                out["level_why"] = f"{level} level, set for {'a beginner' if setup['experience'] == 'beginner' else 'a pro'} (your training profile)."
        elif progress and progress.get("clear") is False and progress.get("before") is not None:
            notes.append(f"Since your last fight: {progress.get('label', 'this number')} {progress['before']} to "
                         f"{progress['now']}, too small a change to move the level.")
    how = dict(out.get("how") or {})
    stance = setup.get("stance")
    if how and stance in STANCES and (STANCE_NOTES.get(name) or {}).get(stance):
        how["stance"] = STANCE_NOTES[name][stance]
        how["stance_label"] = STANCES[stance]
    trains_with = setup.get("trains_with")
    if trains_with == "alone" and how.get("solo"):
        out["prescription"] = how["solo"].removeprefix("No partner today: ")
        how["solo"] = ""
        notes.append("You train on your own (your training profile), so this is the solo version.")
    elif trains_with == "bag" and BAG_ROUNDS.get(name):
        out["prescription"] = BAG_ROUNDS[name]
        notes.append("You train with a bag (your training profile), so this is the bag version.")
    if how and trains_with in {"alone", "bag"} and out.get("prescription") != (drill or {}).get("prescription"):
        # The partner steps ("a partner on pads...") do not fit a bag or solo
        # version; what a clean rep looks like still does.
        how["steps"] = [step for step in how.get("steps") or [] if step.get("label") == "Clean rep"]
    if how:
        out["how"] = how
    sessions = setup.get("sessions_per_week")
    if sessions:
        # Three times a week at most: the drill is one part of training.
        notes.append("Do it in your one session this week." if sessions == 1
                     else "Do it in both of your sessions this week." if sessions == 2
                     else "Do it in all three of your sessions this week." if sessions == 3
                     else f"Do it in 3 of your {sessions} sessions this week.")
    out["notes"] = notes
    return out


def _focus(report: dict) -> str:
    video = report.get("video") or {}
    focus = video.get("focus_fighter") or video.get("analysis_target") or "A"
    return focus if focus in {"A", "B"} else "A"


def drill_progress(report: dict, previous: dict | None, metric: str | None,
                   min_effect: float | None) -> dict | None:
    """This drill's number now and in the fighter's last fight, for personalize().

    ``previous`` is the report of the last fight of the same fighter and sport
    that WarriorIQ tracked well enough to compare (core.squad.compare_with_previous
    chooses it). A change counts as clear only when it is at least ``min_effect``
    - the same smallest-gap-worth-naming the coaching uses (core.coaching.MIN_EFFECT).
    """
    if not previous or not metric:
        return None
    now = ((report.get("metrics") or {}).get(_focus(report)) or {}).get(metric)
    before = ((previous.get("metrics") or {}).get(_focus(previous)) or {}).get(metric)
    if not isinstance(now, (int, float)) or not isinstance(before, (int, float)):
        return None
    change = float(now) - float(before)
    return {
        "before": f"{float(before) * 100:.0f}%", "now": f"{float(now) * 100:.0f}%",
        "change": change, "better": change > 0,
        "clear": min_effect is not None and abs(change) >= float(min_effect),
        "label": metric.replace("_index", "").replace("_", " "),
    }
