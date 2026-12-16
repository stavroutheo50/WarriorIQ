"""The scoreboard-and-sound export (tools/fight_signals.py): what it keeps, and from when."""

import json
import zipfile

import numpy as np

from tools import fight_signals as signals


def test_samples_run_every_half_second_across_the_stretch():
    assert signals.sample_times(1.349, 3.0, 0.5) == [1.349, 1.849, 2.349, 2.849]
    assert signals.sample_times(5.0, 4.0, 0.5) == []
    assert signals.sample_times(0.0, 1.0, 0.0) == []


def test_the_strip_is_the_bottom_middle_of_the_picture():
    assert signals.strip_box(2532, 1170) == (506, 913, 2026, 1170)


def test_a_knock_stands_out_in_the_sharp_loudness_and_not_a_hum():
    rate = 16000
    t = np.arange(rate) / rate
    hum = 0.3 * np.sin(2 * np.pi * 120 * t)
    knock = hum.copy()
    knock[8000:8040] += np.random.default_rng(0).uniform(-0.8, 0.8, 40)
    _, sharp_hum = signals.loudness(hum, rate)
    overall, sharp = signals.loudness(knock, rate)
    assert len(overall) == 100
    assert sharp[50] > 5 * sharp_hum.max()          # the knock's 10 ms
    assert sharp[10] < 2 * sharp_hum.max()          # hum alone elsewhere


def test_each_strip_comes_from_its_own_moment(tmp_path):
    import cv2

    fight = tmp_path / "fight"
    fight.mkdir()
    (fight / "track.jsonl.gz").write_bytes(b"")
    (fight / "strikes.json").write_text(json.dumps({"covered": [0.5, 2.0], "strikes": []}))
    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (200, 100))
    for index in range(30):                         # 3 s at 10 frames a second
        writer.write(np.full((100, 200, 3), index * 8, np.uint8))   # brightness tells the frame
    writer.release()

    info = signals.export(fight, video, tmp_path / "out.zip", every=0.5, with_audio=False)
    assert info["strips"] == 4 and info["audio"] is None
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        names = sorted(n for n in archive.namelist() if n.startswith("strips/"))
        assert names == ["strips/0000500.jpg", "strips/0001000.jpg", "strips/0001500.jpg", "strips/0002000.jpg"]
        for name, frame in zip(names, (5, 10, 15, 20)):
            strip = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            assert abs(float(strip.mean()) - frame * 8) < 6
        assert json.loads(archive.read("info.json"))["stretch"] == [0.5, 2.0]
        assert any(n.startswith("frames/") for n in archive.namelist())
