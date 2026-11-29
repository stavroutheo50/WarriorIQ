"""Fixable fighter boxes are fixed, not refused (owner's funnel, 2026-11-29)."""

import numpy as np
import pytest
from fastapi import HTTPException

import app.main as web


def test_a_box_poking_out_of_the_picture_is_trimmed():
    assert web._validated_fighter_box([-20, 30, 180, 330], 640, 360, "Fighter A") == [0.0, 30.0, 180.0, 330.0]


def test_a_box_mostly_outside_is_still_refused():
    with pytest.raises(HTTPException) as refused:
        web._validated_fighter_box([-300, 30, 100, 330], 640, 360, "Fighter A")
    assert "outside the picture" in refused.value.detail


def test_a_small_box_on_a_detected_person_becomes_their_whole_body(monkeypatch):
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(web, "detect_people_in_frame",
                        lambda image, **kwargs: [{"box": [100.0, 40.0, 220.0, 330.0], "confidence": 0.9}])
    # A box round the head and shoulders only: 20 px tall, under the 36 px minimum.
    assert web._validated_fighter_box([130, 45, 190, 65], 640, 360, "Fighter B", frame) == [100.0, 40.0, 220.0, 330.0]


def test_a_really_small_fighter_is_still_refused_with_what_to_do(monkeypatch):
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(web, "detect_people_in_frame",
                        lambda image, **kwargs: [{"box": [130.0, 45.0, 145.0, 70.0], "confidence": 0.9}])
    with pytest.raises(HTTPException) as refused:
        web._validated_fighter_box([130, 45, 145, 70], 640, 360, "Fighter B", frame)
    assert "closer to the camera" in refused.value.detail


def test_no_frame_no_guess():
    with pytest.raises(HTTPException):
        web._validated_fighter_box([130, 45, 190, 65], 640, 360, "Fighter B")
