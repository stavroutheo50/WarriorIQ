"""The share card's bare skeleton (2026-11-29)."""

import json

from core.share_pose import best_pose


def _row(fighter, reach, conf=0.9):
    points = [[100.0, 100.0]] * 17
    points = [list(p) for p in points]
    for i, y in zip(range(5, 17), (200, 200, 260, 260, 300, 300, 330, 330, 420, 420, 500, 500)):
        points[i] = [100.0 + (i % 2) * 40, float(y)]
    points[9] = [100.0 - reach / 2, 300.0]
    points[10] = [140.0 + reach / 2, 300.0]
    return {f"fighter_{fighter}": {"observation": {"keypoints": points, "keypoint_conf": [conf] * 17}}}


def test_the_widest_reach_with_every_body_joint_seen_is_chosen(tmp_path):
    path = tmp_path / "tracking.jsonl"
    rows = [_row("A", 10), _row("A", 200), _row("A", 400, conf=0.3), _row("B", 50)]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    pose = best_pose(path, "A")
    assert len(pose) == 17
    assert all(0.0 <= v <= 1.0 for point in pose if point for v in point)
    # The 200 reach (the 400 one had joints too unsure to count).
    assert round(pose[10][0] - pose[9][0], 2) == round(240 / 400, 2)


def test_no_tracking_no_pose(tmp_path):
    assert best_pose(tmp_path / "missing.jsonl", "A") is None
