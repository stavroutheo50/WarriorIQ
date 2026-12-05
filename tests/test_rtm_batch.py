"""Both fighters' joints in one model call (WARRIORIQ_BATCH_JOINTS, 2026-12-05)."""

from __future__ import annotations

from dataclasses import replace

from types import SimpleNamespace

import numpy as np

from core import rtm_pose


class _Session:
    """Returns simcc outputs that encode each crop's mean, so a mix-up between boxes shows."""

    def __init__(self, batch_ok=True):
        self.calls, self.batch_ok = [], batch_ok

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def get_outputs(self):
        return [SimpleNamespace(name="x"), SimpleNamespace(name="y")]

    def get_providers(self):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def run(self, names, feed):
        batch = feed["input"]
        self.calls.append(batch.shape[0])
        if batch.shape[0] > 1 and not self.batch_ok:
            raise RuntimeError("fixed batch of one")
        x = np.zeros((batch.shape[0], 17, 384), dtype=np.float32)
        y = np.zeros((batch.shape[0], 17, 512), dtype=np.float32)
        for index in range(batch.shape[0]):
            x[index, :, int(batch[index].mean()) % 384] = 1.0
            y[index, :, 7] = 0.5
        return [x, y]


class _RTMPose:
    """rtmlib's RTMPose, reduced to what it does: crop, one call per box, decode."""

    model_input_size = (192, 256)

    def __init__(self, session):
        self.session = session

    def preprocess(self, image, bbox):
        x1, y1, x2, y2 = (int(v) for v in bbox)
        crop = np.zeros((256, 192, 3), dtype=np.float64) + float(image[y1:y2, x1:x2].mean())
        return crop, np.asarray([x1, y1], dtype=np.float32), np.asarray([x2 - x1, y2 - y1], dtype=np.float32)

    def postprocess(self, outputs, center, scale):
        x, y = outputs
        locs = np.stack([x.argmax(-1), y.argmax(-1)], axis=-1).astype(np.float32)
        return locs / 2.0 + center, (x.max(-1) + y.max(-1)) / 2.0

    def __call__(self, image, bboxes=()):
        keypoints, scores = [], []
        for bbox in bboxes:
            crop, center, scale = self.preprocess(image, bbox)
            out = self.session.run(None, {"input": np.ascontiguousarray(crop.transpose(2, 0, 1), dtype=np.float32)[None]})
            kpts, score = self.postprocess(out, center, scale)
            keypoints.append(kpts)
            scores.append(score)
        return np.concatenate(keypoints), np.concatenate(scores)


def _refiner(session):
    refiner = rtm_pose._Refiner.__new__(rtm_pose._Refiner)
    refiner.model = _RTMPose(session)
    refiner.batch_failed = False
    return refiner


def _frame():
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    frame[:, :150] = 40
    frame[:, 150:] = 200
    return frame


BOXES = np.asarray([[10, 10, 100, 190], [160, 20, 290, 180]], dtype=np.float32)


def test_batched_gives_exactly_what_one_box_at_a_time_gives(monkeypatch):
    monkeypatch.setattr(rtm_pose, "SETTINGS", replace(rtm_pose.SETTINGS, batch_joints=False))
    one_by_one = _refiner(_Session())
    expected = one_by_one(_frame(), BOXES)
    assert one_by_one.model.session.calls == [1, 1]
    monkeypatch.setattr(rtm_pose, "SETTINGS", replace(rtm_pose.SETTINGS, batch_joints=True))
    batched = _refiner(_Session())
    got = batched(_frame(), BOXES)
    assert batched.model.session.calls == [2]
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])
    assert not np.array_equal(got[0][0], got[0][1])          # the two fighters stayed apart


def test_a_model_that_refuses_a_batch_falls_back_for_good(monkeypatch):
    monkeypatch.setattr(rtm_pose, "SETTINGS", replace(rtm_pose.SETTINGS, batch_joints=True))
    refiner = _refiner(_Session(batch_ok=False))
    first = refiner(_frame(), BOXES)
    second = refiner(_frame(), BOXES)
    assert refiner.batch_failed
    assert refiner.model.session.calls == [2, 1, 1, 1, 1]    # tried once, then box by box
    np.testing.assert_array_equal(first[0], second[0])


def test_providers_are_reported(monkeypatch):
    refiner = _refiner(_Session())
    monkeypatch.setattr(rtm_pose, "_refiner", refiner)
    assert rtm_pose.providers()[0] == "CUDAExecutionProvider"
    monkeypatch.setattr(rtm_pose, "_refiner", None)
    assert rtm_pose.providers() == []
