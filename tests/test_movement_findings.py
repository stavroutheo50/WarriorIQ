"""Training from every measured mistake, not only guard (owner, 2026-11-30).

core.coaching._movement_findings reads the plain per-fight numbers the
analysis already measures (core/fight_numbers.py) and names standing still,
a fading pace, backing off, going straight back and off-balance moments -
each only past its line, each with the number it came from.
"""

from __future__ import annotations

from core.camp import recurring_faults
from core.coaching import MAX_DRILLS, build_pose_coaching, build_training_plan
from core.drills import drill_steps, level_rounds
from core.progress_insights import build_progress


def _fighter(**numbers):
    base = {"seen_seconds": 80.0, "standing_seconds": 20.0, "forward_seconds": 20.0, "backward_seconds": 10.0,
            "circling_seconds": 15.0, "centre_seconds": 40.0, "pace_change_percent": -5, "off_balance_count": 0}
    base.update(numbers)
    return {"guard_index": 0.5, "balance_index": 0.75, "guard_definition": "hands_up_share/3",
            "numbers": base, "moments": {"footwork_body_lengths_per_second": {"low": [12.0, 40.0, 70.0]},
                                         "pressure_index": {"low": [20.0, 55.0]}}}


def _titles(coaching):
    return [item["title"] for item in coaching["improvements"]]


def test_a_clean_fight_names_no_movement_fault():
    coaching = build_pose_coaching("A", _fighter(), _fighter(), "kickboxing")
    assert not any(d.get("metric") in {"standing_still", "pace_fade", "backing_off", "few_angles", "off_balance"}
                   for d in coaching["drills"])


def test_each_finding_says_its_numbers_and_gets_its_own_drill():
    """The real Kick Light bout of 2026-11-30, blue corner."""
    own = _fighter(seen_seconds=83.7, standing_seconds=38.4, forward_seconds=19.1, backward_seconds=11.7,
                   circling_seconds=5.8, centre_seconds=44.3, pace_change_percent=-28)
    other = _fighter(seen_seconds=88.3, standing_seconds=47.9, forward_seconds=8.8, backward_seconds=13.3,
                     circling_seconds=6.9, centre_seconds=29.0, pace_change_percent=-55)
    coaching = build_pose_coaching("A", own, other, "kickboxing")
    drills = {d["metric"]: d for d in coaching["drills"]}
    assert drills["standing_still"]["name"].endswith("Step-count rounds")
    assert drills["pace_fade"]["name"].endswith("Pace rounds")
    assert drills["few_angles"]["name"].endswith("Angle rounds")
    titles = " ".join(_titles(coaching))
    assert "Standing still 46%" in titles and "Pace down 28% by the end" in titles
    detail = next(i["detail"] for i in coaching["improvements"] if i["metric"] == "standing_still")
    assert "46%" in detail and "your opponent: 54%" in detail
    # Every drill has steps, a level and its own goal in the plan.
    for drill in coaching["drills"]:
        assert drill_steps(drill["name"], "kickboxing") is not None
        assert drill["level"] in {"Foundation", "Build", "Sharpen"}
        assert drill["prescription"] == level_rounds(drill["name"], drill["level"])
    plan = build_training_plan(coaching, "A", own)
    assert "Under 40% of your next fight standing still." in [block["goal"] for block in plan]


def test_backing_off_needs_the_opponent_holding_the_middle():
    backing = _fighter(backward_seconds=20.0, forward_seconds=8.0, centre_seconds=20.0)
    holding = _fighter(centre_seconds=50.0)
    assert any(d["metric"] == "backing_off" for d in build_pose_coaching("A", backing, holding, "boxing")["drills"])
    # The same retreat while holding the middle more than them is a style, not a fault.
    level = _fighter(backward_seconds=20.0, forward_seconds=8.0, centre_seconds=50.0)
    assert not any(d["metric"] == "backing_off"
                   for d in build_pose_coaching("A", level, _fighter(centre_seconds=20.0), "boxing")["drills"])


def test_too_little_footage_names_nothing_and_a_plan_holds_at_most_four():
    short = _fighter(seen_seconds=10.0, standing_seconds=9.0, pace_change_percent=-60)
    assert not any(d["metric"] == "standing_still" for d in build_pose_coaching("A", short, None, "mma")["drills"])
    everything = _fighter(standing_seconds=50.0, pace_change_percent=-60, backward_seconds=30.0, forward_seconds=5.0,
                          circling_seconds=2.0, centre_seconds=10.0, off_balance_count=6)
    everything["guard_index"] = 0.05
    coaching = build_pose_coaching("A", everything, _fighter(), "kickboxing")
    assert len(coaching["drills"]) == MAX_DRILLS == 4
    # Worst first after guard: the pace (-60% is three times its line) is a Foundation drill.
    pace = next(d for d in coaching["drills"] if d["metric"] == "pace_fade")
    assert pace["level"] == "Foundation"


def test_a_finding_that_keeps_coming_back_is_named():
    report = {"coaching": {"A": build_pose_coaching("A", _fighter(standing_seconds=45.0), _fighter(), "boxing")}}
    records = [{"job_id": str(n), "report": report, "fighter": "A"} for n in range(3)]
    labels = [row["label"] for row in recurring_faults(records)["faults"]]
    assert "Standing still" in labels


def test_progress_carries_the_new_numbers():
    record = {"job_id": "x", "created_at": "2026-11-30", "report": {
        "metrics": {"A": _fighter(standing_seconds=40.0, circling_seconds=4.0, pace_change_percent=-28)},
        "video": {"focus_fighter": "A"}}}
    point = build_progress([record], "A")["points"][-1]
    assert point["standing"] == 0.5 and point["circling"] == 0.05 and point["pace"] == -0.28


def test_the_report_lists_the_rest_of_the_fights_training():
    """2026-12-01: "Fix this first" showed one drill of the fight's four."""
    from core.report import fix_first, more_training

    own = _fighter(seen_seconds=83.7, standing_seconds=38.4, forward_seconds=19.1, backward_seconds=11.7,
                   circling_seconds=5.8, centre_seconds=44.3, pace_change_percent=-28)
    own["guard_index"] = 0.02
    own["numbers"]["series"] = {"points": [{"t": float(t)} for t in range(0, 95, 5)]}
    own["moments"]["footwork_body_lengths_per_second"]["low"] = [2.0, 24.0, 69.0]
    coaching = build_pose_coaching("A", own, _fighter(), "kickboxing")
    report = {"coaching": {"A": coaching}, "training_plan": {"A": build_training_plan(coaching, "A", own)},
              "integrity": {"identity_evidence_trusted": True}, "scorecard": {"sport": "kickboxing"}}
    first = fix_first(report, "A")
    more = more_training(report, "A")
    assert first["drill"]["metric"] == "guard_index"
    assert [item["drill"]["metric"] for item in more] == [d["metric"] for d in coaching["drills"][1:]]
    pace = next(item for item in more if item["drill"]["metric"] == "pace_fade")
    assert pace["moment_clock"] == "1:09"          # a slow moment late in the fight, not the first minute
    assert all(item["drill"]["how"] for item in more)
    # The plan's allowance counts "Fix this first" as one; 0 shows none; a failed identity shows none.
    assert len(more_training(report, "A", training_items=2)) == 1
    assert more_training(report, "A", training_items=0) == []
    report["integrity"]["identity_evidence_trusted"] = False
    assert more_training(report, "A") == []
