"""core/video.py FrameReader: one frame number, one picture, however it is reached (2026-12-12).

On the owner's variable-rate phone video "frame 680" was 15.6 s by counting and
21.5 s by seeking, and the backward identity pass cut the opening of the fight
because the frame it counted to was not the one the boxes were drawn on. The
fake capture here behaves like OpenCV on such a file: a seek by frame number
lands by the wrong rule, and only the decoded timestamps tell the truth.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.frame_feed import FrameFeed
from core.video import FrameReader, sampled_frames


class FakeCapture:
    """Frames at the given times; picture i is an array holding i."""

    def __init__(self, times: list[float], seek_lands_by_count: bool = True, timestamps: bool = True):
        self.times, self.position = times, -1
        self.by_count, self.timestamps = seek_lands_by_count, timestamps
        self.fps = (len(times) - 1) / (times[-1] - times[0])

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.times[self.position] * 1000.0 if self.timestamps else 0.0
        return 0.0

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            # OpenCV on a variable-rate file: lands on the value-th frame of the
            # file, which is not the frame at value / fps seconds.
            target = int(value) if self.by_count else next(
                (i for i, t in enumerate(self.times) if t >= value / self.fps - 1e-9), len(self.times))
        else:
            target = next((i for i, t in enumerate(self.times) if t >= value / 1000.0 - 0.3), len(self.times))
        self.position = target - 1
        return True

    def grab(self):
        if self.position + 1 >= len(self.times):
            return False
        self.position += 1
        return True

    def retrieve(self):
        return True, np.array([self.position])

    def read(self):
        return (self.retrieve() if self.grab() else (False, None))


def _variable_times():
    # 45 a second for 4 s, then 20 a second for 6 s: average about 27.
    fast = [n / 45 for n in range(180)]
    return fast + [4.0 + n / 20 for n in range(120)]


def _picture(reader) -> int:
    return int(reader.retrieve()[1][0])


def test_constant_rate_numbers_are_the_frames_positions_exactly_as_before():
    capture = FakeCapture([n / 30 for n in range(90)])
    reader = FrameReader(capture, capture.fps)
    assert list(sampled_frames(reader, 6, 40, 4)) == list(range(6, 40, 4))
    assert reader.seek(17) and reader.grab() and reader.number == 17 and _picture(reader) == 17


def test_a_number_means_one_picture_however_it_is_reached():
    capture = FakeCapture(_variable_times())
    fps = capture.fps
    wanted = 150  # 150 / 27 = 5.5 s: well past where counting and time part ways
    reader = FrameReader(capture, fps)
    assert reader.seek(wanted) and reader.grab()
    by_seek = _picture(reader)
    assert abs(capture.times[by_seek] - wanted / fps) <= 0.5 / fps + 0.05
    for start in (0, 40, 120, 149):
        reader = FrameReader(capture, fps)
        reached = next(n for n in sampled_frames(reader, start, 400, 1) if n >= wanted)
        assert reached == wanted and _picture(reader) == by_seek
    # Counting from the start, as the analysis used to, gives another picture.
    assert by_seek != wanted


def test_numbers_never_repeat_and_skipped_ones_are_filled_by_the_next_frame():
    capture = FakeCapture(_variable_times())
    reader = FrameReader(capture, capture.fps)
    numbers = list(sampled_frames(reader, 0, 10_000, 1))
    assert numbers == sorted(set(numbers))
    # Slow stretch: numbers skip, and a grid sample there is still taken.
    grid = list(sampled_frames(FrameReader(capture, capture.fps), 100, 260, 7))
    assert len(grid) == len(range(100, 260, 7))
    assert all(g >= w for g, w in zip(grid, range(100, 260, 7)))


def test_without_timestamps_frames_are_counted_as_before():
    capture = FakeCapture([n / 25 for n in range(60)], timestamps=False)
    reader = FrameReader(capture, 25.0)
    assert reader.seek(10)
    numbers = []
    while reader.grab() and len(numbers) < 5:
        numbers.append(reader.number)
    assert numbers == [10, 11, 12, 13, 14]


def test_the_frame_feed_hands_the_analysis_the_readers_numbers():
    capture = FakeCapture(_variable_times())
    reader = FrameReader(capture, capture.fps)
    assert reader.seek(100) and reader.grab()  # the start frame, consumed as the analysis does
    feed = FrameFeed(reader, first_source_frame=101, next_inference_frame=10_000, retrieve_all=False,
                     history_step=None, next_history_frame=10_000, ahead=False)
    got = [feed.next().source_frame for _ in range(60)]
    assert got == sorted(set(got)) and got[0] > 100
    assert max(b - a for a, b in zip(got, got[1:])) > 1  # the slow stretch skips numbers
