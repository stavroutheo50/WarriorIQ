"""The fight in one screen at the top of the report (owner, 2026-12-05)."""

from __future__ import annotations

import json
from pathlib import Path

from app import fight_summary
from core.stat_sheet import build_stat_sheet

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "report_sample.json"
NAMES = {"A": "Ana", "B": "Bea"}


def _row(label, a, b, **extra):
    total = abs(a) + abs(b)
    return {"label": label, "a": a, "b": b, "a_text": str(a), "b_text": str(b),
            "share_a": 50.0 if total == 0 else abs(a) / total * 100, "unit": "", "note": "", **extra}


def _sheet(movement, strikes=()):
    return {"available": True, "movement": list(movement), "strikes": list(strikes)}


def test_each_part_goes_to_the_higher_value_unless_it_is_close():
    summary = fight_summary.build(_sheet([_row("Pressure", 58, 48), _row("Time in the centre", 48, 42),
                                          _row("Guard up", 2, 12, note="experimental")],
                                         [_row("Strikes thrown", 3, 10, note="estimate")]))
    edges = {part["title"]: part["edge"] for part in summary["parts"]}
    assert edges == {"Pressure": "A", "Ring control": None, "Guard": "B", "Output": "B"}
    # Labels travel with the values: estimate and experimental are never dropped.
    notes = {part["title"]: part["note"] for part in summary["parts"]}
    assert notes["Guard"] == "experimental" and notes["Output"] == "estimate"
    assert fight_summary.headline(summary, NAMES) == "Bea had the edge in 2 of 4 parts, Ana in 1."


def test_nothing_is_summed_up_from_too_little():
    assert fight_summary.build(None) is None
    assert fight_summary.build({"available": False}) is None
    assert fight_summary.build(_sheet([_row("Pressure", 1, 2), _row("Balance", 1, 2)])) is None


def test_no_output_part_unless_the_stat_sheet_published_strike_counts():
    report = json.loads(FIXTURE.read_text(encoding="utf-8"))
    hidden = fight_summary.build(build_stat_sheet(report, ["punch", "kick"], strike_counts_published=False))
    assert hidden and "Output" not in [part["title"] for part in hidden["parts"]]
    for part in hidden["parts"]:              # every value is the stat sheet's own text
        assert part["a_text"] and part["b_text"]


def test_a_tie_is_said_as_close():
    summary = fight_summary.build(_sheet([_row("Pressure", 60, 40), _row("Balance", 40, 60), _row("Movement speed", 5, 5)]))
    assert fight_summary.headline(summary, NAMES) == "Close: Ana and Bea each had the edge in 1 of 3 parts."


def test_the_report_leads_with_it_and_withholds_it_when_identity_failed():
    from tests_support import render_result
    report = json.loads(FIXTURE.read_text(encoding="utf-8"))
    sheet = build_stat_sheet(report, [], strike_counts_published=False)
    common = {"stat_sheet": sheet, "names": NAMES, "numbers": {"state": "ok"}}
    page = render_result(**common)
    assert 'id="fightSummary"' in page and "Parts won" in page
    assert page.index('id="fightSummary"') < page.index('id="statSheet"') if 'id="statSheet"' in page else True
    failed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    failed.setdefault("integrity", {})["identity_evidence_trusted"] = False
    assert 'id="fightSummary"' not in render_result(report=failed, **common)
    assert 'id="fightSummary"' not in render_result(stat_sheet=sheet, names=NAMES, numbers={"state": "movement_only"})
