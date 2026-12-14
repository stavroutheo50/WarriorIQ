"""The tracker's own time is reported apart from the pose model (2026-11-30)."""

import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from core import pose_tracker


class _Gmc:
    downscale = 2

    def apply(self, *args, **kwargs):
        time.sleep(0.01)


class _Tracker:
    def __init__(self):
        self.gmc = _Gmc()

    def update(self, *args, **kwargs):
        self.gmc.apply()
        time.sleep(0.005)


def _owner(monkeypatch, downscale=None):
    object.__setattr__(pose_tracker.SETTINGS, "gmc_downscale", downscale)
    owner = pose_tracker.PoseTracker.__new__(pose_tracker.PoseTracker)
    owner.timing = {"pose_model": 0.0, "appearance": 0.0, "tracker_association": 0.0, "camera_motion": 0.0}
    owner.model = SimpleNamespace(predictor=SimpleNamespace(trackers=[_Tracker()]))
    return owner


def test_camera_motion_and_association_are_timed_separately(monkeypatch):
    owner = _owner(monkeypatch)
    owner._instrument_tracker()
    owner._instrument_tracker()                       # once only
    tracker = owner.model.predictor.trackers[0]
    tracker.update()
    assert owner.timing["camera_motion"] >= 0.009
    assert 0.004 <= owner.timing["tracker_association"] < owner.timing["camera_motion"]
    assert tracker.gmc.downscale == 2                 # unchanged unless asked


def test_the_optional_downscale_is_applied(monkeypatch):
    owner = _owner(monkeypatch, downscale=4)
    try:
        owner._instrument_tracker()
        assert owner.model.predictor.trackers[0].gmc.downscale == 4
    finally:
        object.__setattr__(pose_tracker.SETTINGS, "gmc_downscale", None)


def test_a_timing_reset_between_passes_cannot_fail_the_analysis(monkeypatch):
    """2026-11-30: the frame pass replaced ``timing`` with two keys after the
    tracker's timers were installed, and every analysis failed on its first
    frame with KeyError 'camera_motion'."""
    owner = _owner(monkeypatch)
    owner._instrument_tracker()
    owner.timing = {"pose_model": 0.0, "appearance": 0.0}     # the old reset
    owner.model.predictor.trackers[0].update()
    assert owner.timing["camera_motion"] > 0
    assert owner.timing["tracker_association"] > 0


def test_the_frame_pass_resets_every_timer():
    source = (Path(__file__).resolve().parents[1] / "core" / "analyzer.py").read_text(encoding="utf-8")
    reset = source[source.index("pose_tracker.timing = {"):]
    reset = reset[:reset.index("}") + 1]
    for key in ("pose_model", "appearance", "tracker_association", "camera_motion"):
        assert f'"{key}"' in reset


def test_the_pose_model_line_is_split_into_ultralytics_own_steps():
    """2026-11-30: 53 ms "pose model" a frame on TensorRT, tracker excluded."""
    result = SimpleNamespace(speed={"preprocess": 4.0, "inference": 6.0, "postprocess": 2.0})
    assert pose_tracker.PoseTracker._model_split(result) == (0.004, 0.006, 0.002)
    assert pose_tracker.PoseTracker._model_split(SimpleNamespace()) is None
    assert pose_tracker.PoseTracker._model_split(SimpleNamespace(speed={"inference": 1.0})) is None


def test_the_fast_camera_motion_switch(monkeypatch):
    """2026-12-05: camera motion was 20 ms a frame on the RTX 5060; run-speed-test.bat A/Bs this."""
    monkeypatch.setattr(pose_tracker, "SETTINGS", replace(pose_tracker.SETTINGS, fast_camera_motion=True))
    owner = _owner(monkeypatch)
    owner._instrument_tracker()
    assert owner.model.predictor.trackers[0].gmc.downscale == pose_tracker.FAST_GMC_DOWNSCALE == 4
    # An explicit WARRIORIQ_GMC_DOWNSCALE still wins.
    owner = _owner(monkeypatch, downscale=3)
    try:
        owner._instrument_tracker()
        assert owner.model.predictor.trackers[0].gmc.downscale == 3
    finally:
        object.__setattr__(pose_tracker.SETTINGS, "gmc_downscale", None)


def test_speed_switches_default_to_what_the_pc_measured():
    """Batched joints passed the PC's who-is-who test (2026-12-05) and is on;
    the fast camera-motion switch has no valid result yet and stays off."""
    from core.config import Settings
    settings = Settings()
    assert settings.fast_camera_motion is False and settings.batch_joints is True


def test_a_new_camera_motion_size_still_measures_camera_motion(monkeypatch):
    """2026-12-06: the switch changed the size after the tracker had kept its
    first frame, so optical flow failed on every frame and camera motion was
    never corrected. The real GMC must keep working after the change."""
    import numpy as np
    from ultralytics.trackers.utils.gmc import GMC

    rng = np.random.default_rng(0)
    scene = (rng.random((520, 680)) * 255).astype(np.uint8)
    scene = np.dstack([scene] * 3)

    def frame(shift):
        return np.ascontiguousarray(scene[20:500, 20 + shift:660 + shift])

    gmc = GMC(method="sparseOptFlow", downscale=2)
    gmc.apply(frame(0))                               # first frame, before instrumenting
    owner = _owner(monkeypatch)
    owner.model.predictor.trackers[0].gmc = gmc
    monkeypatch.setattr(pose_tracker, "SETTINGS", replace(pose_tracker.SETTINGS, fast_camera_motion=True))
    owner._instrument_tracker()
    assert gmc.downscale == pose_tracker.FAST_GMC_DOWNSCALE
    gmc.apply(frame(0))
    warp = gmc.apply(frame(8))                        # would raise on a size mismatch
    assert abs(warp[0, 2] + 8) < 2                    # the 8-pixel camera move is found


def test_camera_motion_downscale_follows_the_frame_size():
    """2026-12-14, RTX 5060: camera motion 16.6 ms a frame at 1080p, 56.6 ms at 4K.
    Up to 1440p nothing changes; above it the working picture is at most 1280 wide
    (4K: downscale 3; 4 let the referee take fighter B's place on a 4K clip)."""
    pick = pose_tracker.gmc_downscale_for
    for shape in [(220, 480, 3), (720, 1280, 3), (1080, 1920, 3), (1920, 1080, 3), (1440, 2560, 3)]:
        assert pick(shape, 2) == 2, shape                         # unchanged
    assert pick((2160, 3840, 3), 2) == 3                          # 4K: 1280x720
    assert pick((3840, 2160, 3), 2) == 3                          # portrait 4K
    assert pick((1512, 2688, 3), 2) == 3                          # 2.7K
    assert pick((4320, 7680, 3), 2) == 6                          # 8K: 1280x720
    assert pick((2160, 3840, 3), 4) == 4                          # the fast switch already covers it
    assert pick((2160, 3840, 3), 1) == 3
    assert pick((1080, 1920, 3), 4) == 4                          # a set downscale is never lowered


def test_a_4k_video_is_estimated_on_the_smaller_picture_and_still_finds_the_move(monkeypatch):
    import numpy as np
    from ultralytics.trackers.utils.gmc import GMC

    rng = np.random.default_rng(1)
    small = (rng.random((560, 1000)) * 255).astype(np.uint8)
    # A 4K-sized scene with real texture at the working size.
    import cv2
    scene = cv2.resize(small, (4000, 2240), interpolation=cv2.INTER_NEAREST)
    scene = np.dstack([scene] * 3)

    def frame(shift):
        return np.ascontiguousarray(scene[40:2200, 40 + shift:3880 + shift])

    gmc = GMC(method="sparseOptFlow", downscale=2)
    owner = _owner(monkeypatch)
    owner.model.predictor.trackers[0].gmc = gmc
    owner._instrument_tracker()
    gmc.apply(frame(0))
    assert gmc.downscale == 3
    warp = gmc.apply(frame(32))
    assert abs(warp[0, 2] + 32) < 6                               # the 32-pixel move, in full-size pixels
    # A 1080p video afterwards goes back to Ultralytics' own 2.
    gmc.apply(np.ascontiguousarray(frame(0)[:1080, :1920]))
    assert gmc.downscale == 2
