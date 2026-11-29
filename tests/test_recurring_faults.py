"""Fight Camp: faults named in fight after fight (2026-11-26)."""

from core.camp import recurring_faults


def _record(job, faults, trusted=True, old_titles=False):
    improvements = []
    for key in faults:
        if old_titles:
            improvements.append({"title": {"guard_index": "Pose priority 1 · Guard position 12.5%",
                                           "balance_index": "Pose priority 2 · Post-action balance 70%"}[key]})
        else:
            improvements.append({"title": "Work on: x", "metric": key})
    return {"job_id": job, "fighter": "A", "report": {
        "integrity": {"identity_evidence_trusted": trusted},
        "coaching": {"A": {"improvements": improvements}}}}


def test_a_fault_in_two_or_more_fights_is_listed_newest_first():
    records = [_record("5", ["balance_index"]), _record("4", ["guard_index", "balance_index"]),
               _record("3", ["guard_index"]), _record("2", ["pressure_index"])]
    result = recurring_faults(records)
    assert result["fights"] == 4
    rows = {row["metric"]: row for row in result["faults"]}
    assert set(rows) == {"guard_index", "balance_index"}           # pressure only once
    assert rows["balance_index"]["in_latest"] and rows["balance_index"]["seen"] == 2
    assert not rows["guard_index"]["in_latest"]
    assert result["faults"][0]["metric"] == "balance_index"        # still showing comes first
    assert rows["guard_index"]["label"] == "Guard"                  # no "(experimental)"


def test_old_reports_are_matched_by_title_and_failed_identity_is_skipped():
    records = [_record("3", ["guard_index"], old_titles=True), _record("2", ["guard_index"], trusted=False),
               _record("1", ["guard_index"], old_titles=True)]
    result = recurring_faults(records)
    assert result["fights"] == 2 and result["faults"][0]["seen"] == 2


def test_only_the_last_five_fights_count():
    records = [_record(str(i), []) for i in range(5)] + [_record("old1", ["guard_index"]), _record("old2", ["guard_index"])]
    assert recurring_faults(records)["faults"] == []
