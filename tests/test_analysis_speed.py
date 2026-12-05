"""Where analysis time goes, for the admin page (2026-11-26)."""

import json

from app import analysis_speed


def _write(root, name, total, video, frame_pass):
    folder = root / name
    folder.mkdir(parents=True)
    stages = {key: 1.0 for key in analysis_speed.STAGE_LABELS}
    stages["frame_pass"] = frame_pass
    (folder / "report.json").write_text(json.dumps({"performance": {
        "stage_seconds": stages, "segment_duration_seconds": video, "analysis_seconds": total,
        "frame_pass_breakdown_per_frame": {"pose_model": frame_pass / 1000, "decode": 0.002},
        "pose_model": "C:\\WarriorIQ\\models\\yolo26m-pose.pt", "final_imgsz": 640,
        "joint_model_providers": ["CPUExecutionProvider"]},
        "tracking": {"backtrack": {"time_split": {"pose": 10.0}}}}))


def test_medians_per_stage_longest_first(tmp_path):
    _write(tmp_path, "a", 120.0, 60.0, 100.0)
    _write(tmp_path, "b", 60.0, 60.0, 40.0)
    _write(tmp_path, "c", 90.0, 60.0, 70.0)
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "report.json").write_text("{}")          # no timings: skipped
    result = analysis_speed.summary(tmp_path)
    assert result["runs"] == 3
    assert result["median_ratio"] == 1.5 and result["median_analysis_seconds"] == 90.0
    assert result["stages"][0]["key"] == "frame_pass" and result["stages"][0]["seconds"] == 70.0
    assert result["frame_steps_ms"][0] == {"key": "pose_model", "value": 70.0}
    assert result["backtrack_steps_s"] == [{"key": "pose", "value": 10.0}]
    assert result["models"] == [{"name": "yolo26m-pose.pt", "runs": 3, "engine": False}]
    assert result["median_imgsz"] == 640
    assert result["joint_device"] == "CPU"            # shown on /admin as a problem (2026-12-05)


def test_no_reports(tmp_path):
    assert analysis_speed.summary(tmp_path) == {"runs": 0, "stages": []}
