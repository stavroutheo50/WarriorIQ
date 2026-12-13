"""OpenCV keeps its threads after Ultralytics is imported (core/pose_tracker.py).

Ultralytics calls cv2.setNumThreads(0) on import, which left BoT-SORT's
camera-motion estimate and every other OpenCV step of the frame pass on one
core. The fix only spreads the same work over the cores; the output does not
change (checked frame by frame on 1080p footage, 2026-12-13).
"""

import os

import cv2
import numpy as np
import pytest

import core.pose_tracker  # noqa: F401  - the import is what is under test


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="one core: nothing to spread over")
def test_ultralytics_import_does_not_leave_opencv_on_one_thread():
    assert cv2.getNumThreads() > 1


def test_camera_motion_estimate_is_the_same_on_one_thread_and_many():
    from ultralytics.trackers.utils.gmc import GMC

    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8), (0, 0), 3)
    moved = np.roll(base, (6, 11), axis=(0, 1))

    def estimate(threads: int) -> np.ndarray:
        before = cv2.getNumThreads()
        cv2.setNumThreads(threads)
        try:
            gmc = GMC(method="sparseOptFlow", downscale=2)
            gmc.apply(base)
            return gmc.apply(moved)
        finally:
            cv2.setNumThreads(before)

    single, spread = estimate(1), estimate(4)
    assert np.array_equal(single, spread)
    # And it is a real estimate of the shift, not the identity it returns on failure.
    assert abs(single[0, 2] - 11) < 1.5 and abs(single[1, 2] - 6) < 1.5
