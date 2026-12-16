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
    assert result["frame_steps_ms"][0]["key"] == "pose_model" and result["frame_steps_ms"][0]["value"] == 70.0
    assert [(r["key"], r["value"]) for r in result["backtrack_steps_s"]] == [("pose", 10.0)]
    assert result["models"] == [{"name": "yolo26m-pose.pt", "runs": 3, "engine": False}]
    assert result["median_imgsz"] == 640
    assert result["joint_device"] == "CPU"            # shown on /admin as a problem (2026-12-05)


def test_no_reports(tmp_path):
    assert analysis_speed.summary(tmp_path) == {"runs": 0, "stages": []}


def test_backward_pass_read_where_the_analyser_files_it(tmp_path):
    """The hand-off lives under tracking.identity_seed.backtrack (core/analyzer.py);
    reading tracking.backtrack left the admin table empty on every real report."""
    folder = tmp_path / "real"
    folder.mkdir()
    stages = {key: 1.0 for key in analysis_speed.STAGE_LABELS}
    (folder / "report.json").write_text(json.dumps({
        "performance": {"stage_seconds": stages, "segment_duration_seconds": 60.0, "analysis_seconds": 90.0},
        "tracking": {"identity_seed": {"backtrack": {"time_split": {"pose_model": 12.0, "decoding": 3.0}}}}}))
    result = analysis_speed.summary(tmp_path)
    assert [row["key"] for row in result["backtrack_steps_s"]] == ["pose_model", "decoding"]


def test_newest_fight_shown_beside_the_medians(tmp_path):
    import os
    _write(tmp_path, "old1", 120.0, 60.0, 100.0)
    _write(tmp_path, "old2", 120.0, 60.0, 100.0)
    _write(tmp_path, "new", 60.0, 60.0, 40.0)
    os.utime(tmp_path / "old1" / "report.json", (1, 1))
    os.utime(tmp_path / "old2" / "report.json", (2, 2))
    result = analysis_speed.summary(tmp_path)
    assert result["newest"] == {"analysis_seconds": 60.0, "video_seconds": 60.0, "ratio": 1.0}
    frame_pass = next(row for row in result["stages"] if row["key"] == "frame_pass")
    assert frame_pass["seconds"] == 100.0 and frame_pass["newest"] == 40.0
    assert result["frame_steps_ms"][0] == {"key": "pose_model", "value": 100.0, "newest": 40.0}


def test_inside_the_missing_fighter_search(tmp_path):
    """2026-12-14: the search was 18 ms a frame on the RTX 5060; how much is the model?"""
    from core.analyzer import _search_split
    split = _search_split({"crops": 50, "model_seconds": 0.5}, 0.8, 100)
    assert split == {"crops_per_frame": 0.5, "model_ms_per_crop": 10.0,
                     "model_ms_per_frame": 5.0, "rest_ms_per_frame": 3.0}
    assert _search_split({"crops": 0, "model_seconds": 0.0}, 0.0, 10)["model_ms_per_crop"] is None
    assert _search_split(None, 1.0, 10) is None and _search_split({"crops": 1}, 1.0, 0) is None
    _write(tmp_path, "a", 120.0, 60.0, 100.0)
    assert analysis_speed.summary(tmp_path)["search_split"] is None
    report = json.loads((tmp_path / "a" / "report.json").read_text())
    report["performance"]["missing_fighter_search_split"] = split
    (tmp_path / "a" / "report.json").write_text(json.dumps(report))
    assert analysis_speed.summary(tmp_path)["search_split"] == split


def test_the_search_counts_its_crops():
    import numpy as np
    from types import SimpleNamespace

    from core import pose_tracker as pt

    owner = pt.PoseTracker.__new__(pt.PoseTracker)
    import threading
    owner._focus_lock = threading.Lock()
    owner.device = "cpu"
    owner.uses_cuda = False
    empty = SimpleNamespace(boxes=None, keypoints=None)
    owner._get_focus_model = lambda: SimpleNamespace(predict=lambda *a, **k: [empty])
    owner.search_stats = {"crops": 0, "model_seconds": 0.0}
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    guidance = {"A": np.array([50, 50, 150, 350], dtype=np.float32),
                "B": np.array([300, 50, 400, 350], dtype=np.float32)}
    assert owner.recover_from_guidance(frame, guidance, []) == []
    assert owner.search_stats["crops"] == 2 and owner.search_stats["model_seconds"] >= 0
    owner.search_stats = None                                          # not measuring: still works
    assert owner.recover_from_guidance(frame, guidance, []) == []


def test_newest_fight_video_sam_wait_and_slowdown(tmp_path):
    """2026-12-14: a 193 s fight read video at 60 ms a frame; the page now names the video."""
    _write(tmp_path, "a", 120.0, 60.0, 100.0)
    assert analysis_speed.summary(tmp_path)["newest_video"] is None
    report = json.loads((tmp_path / "a" / "report.json").read_text())
    report["performance"].update({
        "source_video": {"width": 3840, "height": 2160, "fps": 59.94},
        "sam_sweep_breakdown": {"in_background": 80.5, "frame_pass_waited": 12.25},
        "slowdown": {"at_video_seconds": 7.6, "times_slower": 7.6, "reasons": []}})
    (tmp_path / "a" / "report.json").write_text(json.dumps(report))
    result = analysis_speed.summary(tmp_path)
    assert result["newest_video"] == {"width": 3840, "height": 2160, "fps": 59.94}
    assert result["newest_sam"] == {"in_background": 80.5, "frame_pass_waited": 12.25}
    assert result["newest_slowdown"]["times_slower"] == 7.6


def test_the_search_model_can_be_warmed_while_idle():
    import threading
    from types import SimpleNamespace

    from core import pose_tracker as pt

    calls = []
    owner = pt.PoseTracker.__new__(pt.PoseTracker)
    owner._focus_lock = threading.RLock()
    owner.device = "cpu"
    owner.uses_cuda = False
    owner._get_focus_model = lambda: SimpleNamespace(predict=lambda image, **kw: calls.append((image.shape, kw)))
    owner.warm_focus()
    assert calls and calls[0][1]["imgsz"] == 320 and calls[0][1]["classes"] == [0]


def test_the_idle_worker_warms_the_search_model():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "worker.py").read_text(encoding="utf-8")
    prepare = source[source.index("def _start_idle_pose_warmup"):source.index("def _keep_machine_awake")]
    assert "warm_focus()" in prepare


def test_before_analysis_stage_split_by_what_it_held(tmp_path):
    """The stage before the forward pass holds the backward pass, the footage
    check, and on a failed check at the picked frame the first pass that was
    stopped and redone; the speed page says which (2026-12-16)."""
    def write(name, stage, report_extra):
        folder = tmp_path / name
        folder.mkdir()
        stages = {key: 0.0 for key in analysis_speed.STAGE_LABELS}
        stages["footage_check_and_backward_pass"] = stage
        (folder / "report.json").write_text(json.dumps({
            "performance": {"stage_seconds": stages, "segment_duration_seconds": 60.0, "analysis_seconds": 90.0},
            **report_extra}))

    followed = lambda spent: {"tracking": {"identity_seed": {"backtrack": {"seconds_spent": spent}}}}
    write("a", 30.0, followed(20.0))
    write("b", 50.0, followed(40.0))
    write("c", 80.0, {"video": {"analysed_span": {"excluded_reason": "unverified"}}})
    write("d", 0.0, {})                                   # no picked frame: not counted
    held = analysis_speed.summary(tmp_path)["before_analysis"]
    assert held["fights"] == 3
    assert held["followed"] == 2 and held["followed_seconds"] == 40.0
    assert held["backward_seconds"] == 30.0 and held["rest_seconds"] == 10.0
    assert held["restarted"] == 1 and held["restarted_seconds"] == 80.0


def test_a_fight_without_a_recorded_hand_off_is_not_split(tmp_path):
    """Counted in the stage, but with no backward-pass time to set against it."""
    _write(tmp_path, "a", 120.0, 60.0, 100.0)
    held = analysis_speed.summary(tmp_path)["before_analysis"]
    assert held["fights"] == 1 and held["followed"] == 0 and held["restarted"] == 0
