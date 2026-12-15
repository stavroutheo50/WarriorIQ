"""WARRIORIQ_FAST_SEARCH: the missing-fighter search on the main pass's engine (2026-12-15)."""

import unittest
from dataclasses import replace
from pathlib import Path
from threading import RLock
from unittest import mock

import numpy as np

from core import pose_tracker


class _Model:
    def __init__(self, path, fail=False):
        self.path, self.fail, self.calls = path, fail, 0

    def predict(self, image, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("out of memory")
        return [("result", self.path)]


class FastSearchTests(unittest.TestCase):
    def _tracker(self, fast_search, engine_fails=False):
        tracker = object.__new__(pose_tracker.PoseTracker)
        tracker.model_path = "models/yolo26m-pose.engine"
        tracker.device = 0
        tracker.uses_cuda = True
        tracker._focus_model = None
        tracker._focus_engine_failed = False
        tracker._focus_lock = RLock()
        self.loaded = []

        def load(path, task=None):
            model = _Model(path, fail=engine_fails and path.endswith(".engine"))
            self.loaded.append(model)
            return model

        settings = replace(pose_tracker.SETTINGS, fast_search=fast_search)
        for patcher in (mock.patch.object(pose_tracker, "SETTINGS", settings),
                        mock.patch.object(pose_tracker, "YOLO", load),
                        mock.patch.object(pose_tracker.Path, "exists", lambda self: True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        return tracker

    def _search(self, tracker):
        return tracker._focus_predict(np.zeros((40, 20, 3), dtype=np.uint8), imgsz=384, conf=0.13)

    def test_off_by_default_and_the_search_stays_on_pytorch(self):
        from core.config import Settings
        self.assertFalse(Settings().fast_search)
        tracker = self._tracker(fast_search=False)
        self._search(tracker)
        self.assertEqual([Path(m.path).suffix for m in self.loaded], [".pt"])

    def test_on_runs_the_search_on_the_engine(self):
        tracker = self._tracker(fast_search=True)
        self._search(tracker)
        self._search(tracker)
        self.assertEqual([m.path for m in self.loaded], ["models/yolo26m-pose.engine"])
        self.assertEqual(self.loaded[0].calls, 2)

    def test_an_engine_that_fails_falls_back_to_pytorch_for_the_rest_of_the_run(self):
        tracker = self._tracker(fast_search=True, engine_fails=True)
        first = self._search(tracker)
        second = self._search(tracker)
        self.assertTrue(first[0][1].endswith(".pt"))
        self.assertTrue(second[0][1].endswith(".pt"))
        self.assertTrue(tracker._focus_engine_failed)
        self.assertEqual([Path(m.path).suffix for m in self.loaded], [".engine", ".pt"])

    def test_a_pytorch_failure_is_not_swallowed(self):
        tracker = self._tracker(fast_search=False)
        tracker._focus_model = _Model("models/yolo26m-pose.pt", fail=True)
        with self.assertRaises(RuntimeError):
            self._search(tracker)


if __name__ == "__main__":
    unittest.main()
