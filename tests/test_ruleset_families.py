"""A report shows only the strike families its own ruleset allows (2026-12-16).

The owner, Kick Light: the report showed knees and asked about knees, though
knees are legal only in K-1 (WAKO; Low Kick, Full Contact, Kick Light, Light
Contact and Point Fighting all forbid them). The families came from the sport,
kickboxing, whose list is the union over its rulesets.
"""

from core import report as report_module
from core.report import published_families


def _report(ruleset):
    return {"scorecard": {"sport": "kickboxing", "ruleset": ruleset}}


def test_knees_only_in_k1(monkeypatch):
    monkeypatch.setattr(report_module, "STRIKE_COUNTS_PUBLISHED", True)
    assert "knee" in published_families("kickboxing", _report("K1"))
    for ruleset in ("LOW_KICK", "FULL_CONTACT", "KICK_LIGHT", "LIGHT_CONTACT", "POINT_FIGHTING"):
        families = published_families("kickboxing", _report(ruleset))
        assert "knee" not in families, ruleset
        assert {"punch", "kick"} <= set(families), ruleset


def test_ruleset_read_from_the_setup_when_the_scorecard_lacks_it(monkeypatch):
    monkeypatch.setattr(report_module, "STRIKE_COUNTS_PUBLISHED", True)
    assert "knee" not in published_families("kickboxing", {"setup": {"ruleset": "KICK_LIGHT"}})


def test_no_ruleset_keeps_the_sports_list(monkeypatch):
    monkeypatch.setattr(report_module, "STRIKE_COUNTS_PUBLISHED", True)
    assert "knee" in published_families("kickboxing", {})
    assert "knee" in published_families("kickboxing", _report("NOT_A_RULESET"))
