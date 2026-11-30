"""The strongest weapon is one the rules let score (field test, 2026-11-30).

A WAKO Kick Light bout named a left knee as a fighter's strongest weapon;
knees are not legal in Kick Light."""

from core.fight_stats import summarize_fight_events
from core.metrics import MetricsAccumulator
from core.scoring import strongest_legal_weapon, technique_is_legal
from core.types import StrikeEvent


def _event(technique, family, target="body", outcome="clean", fighter="A", t=1.0):
    return StrikeEvent(fighter=fighter, opponent="B" if fighter == "A" else "A", round_number=1,
                       start_frame=0, peak_frame=1, end_frame=2, start_time=t, peak_time=t, end_time=t,
                       technique=technique, family=family, limb="left", attempted=True, outcome=outcome,
                       landed=outcome in {"clean", "likely_landed"}, target=target, confidence=0.9)


KNEES_AND_A_KICK = [
    _event("left_knee", "knee", t=1.0), _event("left_knee", "knee", t=2.0),
    _event("right_round_kick", "kick", target="head", t=3.0),
]


def test_a_knee_is_not_the_strongest_weapon_where_knees_are_illegal():
    assert technique_is_legal("left_knee", "knee", "body", "KICK_LIGHT") is False
    assert strongest_legal_weapon(KNEES_AND_A_KICK, "A", "KICK_LIGHT") == "right_round_kick"
    # Where knees score, the knee is still the strongest.
    assert strongest_legal_weapon(KNEES_AND_A_KICK, "A", "K1") == "left_knee"
    # Nothing legal landed: no weapon rather than an illegal one.
    assert strongest_legal_weapon(KNEES_AND_A_KICK[:2], "A", "KICK_LIGHT") is None


def test_the_metrics_and_the_statistics_agree():
    metrics = MetricsAccumulator(640, 360).finalize(KNEES_AND_A_KICK, [], 60.0, ruleset="KICK_LIGHT")
    assert metrics["A"]["strongest_weapon"] == "right_round_kick"
    # Without a ruleset, as older callers pass, nothing changes.
    assert MetricsAccumulator(640, 360).finalize(KNEES_AND_A_KICK, [], 60.0)["A"]["strongest_weapon"] == "left_knee"

    rows = [{"fighter": e.fighter, "technique": e.technique, "family": e.family, "target": e.target,
             "outcome": e.outcome, "time_seconds": e.peak_time, "round_number": 1, "confidence": 0.9,
             "verification": "verified"} for e in KNEES_AND_A_KICK]
    stats = summarize_fight_events(rows, None, 0, True, ruleset="KICK_LIGHT")
    assert stats["fighters"]["A"]["best_weapon"]["technique"] == "right_round_kick"
    assert summarize_fight_events(rows, None, 0, True)["fighters"]["A"]["best_weapon"]["technique"] == "left_knee"


def test_a_kick_counts_only_where_its_target_is_legal():
    # A front kick to the thigh is illegal in K-1 (scoring.event_legality); to the body it is fine.
    events = [_event("left_front_kick", "kick", target="leg", t=1.0),
              _event("left_front_kick", "kick", target="leg", t=2.0),
              _event("jab", "punch", target="head", t=3.0)]
    assert strongest_legal_weapon(events, "A", "K1") == "jab"
