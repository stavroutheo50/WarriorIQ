"""The fight lab at the top of a fight report (app/fight_lab.py, 2026-12-12)."""

from __future__ import annotations

import copy

from app import fight_lab
from core import movement_graphs
from core.stat_sheet import build_stat_sheet


def _series(pressures, speed=.6):
    return {"step_seconds": 5.0, "points": [{"t": i * 5.0, "speed": speed, "pressure": p}
                                             for i, p in enumerate(pressures)]}


def _report():
    report = {
        "statistics": {"fighters": {
            "A": {"punch_attempts": 13, "kick_attempts": 1, "activity_rate": 9.3},
            "B": {"punch_attempts": 9, "kick_attempts": 1, "activity_rate": 6.7},
        }},
        "metrics": {
            "A": {"footwork_body_lengths_per_second": .71, "pressure_index": .12, "ring_center_control": .41,
                  "balance_index": .68, "pose_coverage": .93,
                  "numbers": {"forward_seconds": 19.7, "backward_seconds": 16.2, "circling_seconds": 4.0,
                              "standing_seconds": 2.0, "hands_up_share": .4,
                              "range_seconds": {"close": 10.0, "middle": 20.0, "long": 10.0},
                              "series": _series([.6, .5, .4, None, -.5, .0])}},
            "B": {"footwork_body_lengths_per_second": .55, "pressure_index": -.1, "ring_center_control": .3,
                  "balance_index": .7, "pose_coverage": .88,
                  "numbers": {"forward_seconds": 12.0, "backward_seconds": 20.0, "circling_seconds": 6.0,
                              "standing_seconds": 3.0, "hands_up_share": .5,
                              "series": _series([-.4, .0, .3, .2, .5, .0])}},
        },
        "events": [{"fighter": "A", "attempted": True, "family": "punch", "peak_time": 3.0},
                   {"fighter": "A", "attempted": True, "family": "punch", "peak_time": 4.0},
                   {"fighter": "B", "attempted": True, "family": "kick", "peak_time": 15.0}],
        "rounds": [{"end_seconds": 30.0}],
    }
    return report


def _lab(report=None, focus="A", published=True):
    report = report or _report()
    families = ["punch", "kick"] if published else []
    sheet = build_stat_sheet(report, families, True)
    return fight_lab.build(report, focus, sheet, movement_graphs.build(report, focus), families, published)


def test_the_profile_shape_uses_only_measured_values_and_counts_who_was_higher():
    lab = _lab()
    axes = {a["label"]: (a["mine"], a["theirs"]) for a in lab["radar"]["axes"]}
    assert axes["Pressure"] == (56, 45)                  # (0.12 + 1) / 2, the report's own 0-100
    assert axes["Centre"] == (41, 30) and axes["Balance"] == (68, 70) and axes["Guard"] == (40, 50)
    assert axes["Output"] == (100, 71)                   # 14 and 10 strikes, the busier at 100
    assert (lab["radar"]["higher"], lab["radar"]["count"]) == (3, 5)


def test_no_strike_numbers_anywhere_when_counts_are_not_published():
    lab = _lab(published=False)
    assert "Output" not in {a["label"] for a in lab["radar"]["axes"]}
    assert lab["output"] is None
    assert "Strikes thrown" not in {d["label"] for d in lab["duels"]}
    assert not any("strike" in k["text"] for k in lab["moments"])


def test_a_measure_one_fighter_lacks_is_left_out_not_drawn_as_zero():
    report = _report()
    del report["metrics"]["B"]["balance_index"]
    lab = _lab(report)
    assert "Balance" not in {a["label"] for a in lab["radar"]["axes"]}
    assert lab["radar"]["count"] == 4


def test_momentum_is_who_walked_forward_from_both_measured_pressures_with_gaps_kept():
    mo = _lab()["momentum"]
    # Differences A - B: 1.0, .5, .1, gap, -1.0, 0 -> A ahead in two 5 s stretches, B in one.
    assert (mo["mine_clock"], mo["theirs_clock"], mo["even_clock"]) == ("0:10", "0:05", "0:10")
    assert mo["measured_clock"] == "0:25"                # the unmeasured stretch is not counted
    assert len(mo["lines"]) == 2                         # and breaks the line
    assert mo["longest"]["clock"] == "0:00" and mo["longest"]["seconds"] == 10.0


def test_from_the_other_corner_everything_turns_round():
    lab = _lab(focus="B")
    assert (lab["focus"], lab["other"]) == ("B", "A")
    assert lab["momentum"]["mine_clock"] == "0:05"
    pressure = next(d for d in lab["duels"] if d["label"] == "Pressure")
    assert (pressure["mine"], pressure["theirs"]) == ("45", "56")


def test_older_report_without_pressure_has_no_momentum_but_keeps_the_rest():
    report = _report()
    for side in "AB":
        for point in report["metrics"][side]["numbers"]["series"]["points"]:
            point.pop("pressure")
    lab = _lab(report)
    assert lab["momentum"] is None and lab["radar"] and lab["duels"]
    assert not any("walking forward" in k["text"] for k in lab["moments"])


def test_nothing_to_fill_means_no_lab():
    assert fight_lab.build({}, "A", {"available": False}, None, [], False) is None
    assert fight_lab.build(_report(), "BOTH", build_stat_sheet(_report(), [], True), None, [], False) is None


def _page(**extra):
    import json
    from pathlib import Path

    from test_movement_graphs import _report as measured
    from tests_support import render_result

    base = measured()["metrics"]
    report = json.loads((Path(__file__).resolve().parent / "fixtures" / "report_sample.json").read_text(encoding="utf-8"))
    built = _report()
    for side in "AB":
        mine = copy.deepcopy(built["metrics"][side])
        numbers = {**base[side]["numbers"], **mine.pop("numbers")}
        report["metrics"][side].update(mine, numbers=numbers)
    report.setdefault("integrity", {})["identity_evidence_trusted"] = True
    sheet = build_stat_sheet(report, ["punch", "kick"], True)
    page = render_result(report=report, numbers={"state": "ok"}, lead_with_numbers=True, stat_sheet=sheet,
                         graphs=movement_graphs.build(report, "A"), families_shown=["punch", "kick"],
                         strike_counts_published=True, names={"A": "Theo", "B": "Opponent"}, **extra)
    return page


def test_the_report_opens_on_the_lab_with_the_stat_sheet_and_scout_in_its_tabs():
    page = _page()
    assert 'id="fightLab"' in page
    lab = page[page.index('id="fightLab"'):]
    assert lab.index('id="labOverview"') < lab.index('id="statSheet"')     # every number, in its tab
    assert 'Fighter profile' in lab and 'Momentum' in lab and 'Head to head' in lab
    assert page.count('id="statSheet"') == 1 and page.count('id="scout"') <= 1
    assert "You &middot; " in lab and "Theo" in lab                       # names as written, not in capitals


def test_a_report_without_the_face_off_keeps_the_plain_stat_sheet():
    from tests_support import render_result

    sheet = build_stat_sheet(_report(), ["punch"], True)
    page = render_result(numbers={"state": "unverified"}, lead_with_numbers=True, stat_sheet=sheet)
    assert 'id="fightLab"' not in page


def test_you_are_drawn_in_your_own_corners_colour_everywhere_in_the_lab():
    page = _page(corners={"A": "Red corner", "B": "Blue corner"})
    lab = page[page.index('<section class="fight-lab'):]
    assert "lab-mine-red lab-theirs-blue lab-a-red" in lab
    assert "You &middot; red corner" in lab and "Opponent &middot; blue corner" in lab
