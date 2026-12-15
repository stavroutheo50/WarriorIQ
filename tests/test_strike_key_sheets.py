"""Picture sheets for judging strike moments in the chat (tools/strike_key_sheets.py)."""

import json

import cv2
import numpy as np

from tools import strike_key_sheets as sheets


def _video(path, seconds=3.0, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for number in range(int(seconds * fps)):
        frame = np.zeros((240, 320, 3), np.uint8)
        cv2.rectangle(frame, (40 + number * 4, 60), (90 + number * 4, 200), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_two_moments_a_sheet_and_unreadable_moments_named(tmp_path):
    video = tmp_path / "fight.mp4"
    _video(video)
    moments = tmp_path / "moments.json"
    moments.write_text(json.dumps({"job": "x", "offsets": [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4], "moments": [
        {"code": "M01", "t": 1.0, "crop": [20, 40, 200, 220]},
        {"code": "M02", "t": 1.5, "crop": [20, 40, 200, 220]},
        {"code": "M03", "t": 2.0, "crop": [20, 40, 200, 220]},
        {"code": "M04", "t": 9.0, "crop": [20, 40, 200, 220]},   # past the end of the video
    ]}))
    out = tmp_path / "sheets"

    assert sheets.main([str(video), "--moments", str(moments), "--out", str(out), "--no-open"]) == 0

    written = sorted(p.name for p in out.glob("sheet_*.jpg"))
    assert written == ["sheet_01.jpg", "sheet_02.jpg"]
    first = cv2.imread(str(out / "sheet_01.jpg"))
    # Two moments, each a label bar and two rows of frames, with a gap between.
    assert first.shape[0] == 2 * (40 + 2 * sheets.TILE_HEIGHT) + 16


def test_the_moments_file_says_nothing_about_what_was_counted():
    for path in sheets.MOMENTS.glob("*.json"):
        plan = json.loads(path.read_text(encoding="utf-8"))
        for moment in plan["moments"]:
            assert set(moment) == {"code", "t", "crop"}
