"""The tracker's own time is reported apart from the pose model (2026-11-30)."""

import time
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
