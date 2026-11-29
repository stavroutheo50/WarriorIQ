"""Scout the other corner (2026-11-26)."""

from core.scout import scout

METRICS = {"guard_index": 0.12, "balance_index": 0.7, "ring_center_control": 0.4,
           "pressure_index": -0.2, "footwork_body_lengths_per_second": 0.9}


def _report(**extra):
    report = {
        "metrics": {"A": dict(METRICS, guard_index=0.3), "B": dict(METRICS)},
        "coaching": {"B": {
            "improvements": [{"title": "Work on: Guard 12%", "metric": "guard_index", "evidence_times": [40.0, 12.0]}],
            "strengths": [{"title": "Balance: ahead of your opponent", "evidence_times": []}],
        }},
    }
    report.update(extra)
    return report


def test_the_opponents_openings_strengths_and_numbers():
    card = scout(_report(), "A")
    assert card["opponent"] == "B"
    assert card["openings"][0]["title"] == "Their guard drops"
    assert [m["clock"] for m in card["openings"][0]["moments"]] == ["0:12", "0:40"]
    assert card["good"][0]["title"] == "Steady after they throw"       # matched by title words
    guard = next(row for row in card["rows"] if row["key"] == "guard_index")
    assert guard["theirs"] == "12%" and guard["yours"] == "30%"
    pressure = next(row for row in card["rows"] if row["key"] == "pressure_index")
    assert pressure["theirs"] == "40 of 100"


def test_nothing_when_identity_failed_or_no_athlete():
    assert scout(_report(integrity={"identity_evidence_trusted": False}), "A") is None
    assert scout(_report(), "BOTH") is None


def test_taekwondo_guard_is_style_not_an_opening():
    card = scout(_report(scorecard={"sport": "taekwondo"}), "A")
    assert card["openings"] == [] and all(row["key"] != "guard_index" for row in card["rows"])
