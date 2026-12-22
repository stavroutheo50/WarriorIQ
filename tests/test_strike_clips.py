"""The strike-clip sheets (tools/strike_clips.py): which frames, which crop, and nothing of the marks."""

import gzip
import json
import zipfile

import numpy as np

from tools import strike_clips as clips


def test_clips_follow_each_other_and_frames_spread_over_each():
    assert clips.clip_starts(80.0, 81.2) == [80.0, 80.5, 81.0]
    assert clips.clip_starts(5.0, 5.0) == []
    assert clips.frame_times(80.0) == [80.0, 80.062, 80.125, 80.188, 80.25, 80.312, 80.375, 80.438]


def test_the_crop_holds_both_fighters_in_the_tile_shape_and_stays_in_the_picture():
    crop = clips.crop_box([100, 100, 300, 400], 1000, 600)
    x0, y0, x1, y1 = crop
    assert x0 <= 100 and x1 >= 300 and y0 <= 100 and y1 >= 400
    assert abs((x1 - x0) / (y1 - y0) - clips.TILE_WIDTH / clips.TILE_HEIGHT) < 0.02
    assert clips.crop_box([900, 500, 1000, 600], 1000, 600)[2] <= 1000
    assert clips.crop_box(None, 640, 360) == (0, 0, 640, 360)


def test_each_wanted_time_gets_the_frame_on_screen_then(tmp_path):
    import cv2

    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for index in range(20):
        writer.write(np.full((48, 64, 3), index * 10, np.uint8))
    writer.release()
    found = clips.read_frames(video, [0.0, 0.25, 0.95, 1.95])
    assert sorted(found) == [0.0, 0.25, 0.95, 1.95]
    for t, frame_number in ((0.0, 0), (0.25, 2), (0.95, 9), (1.95, 19)):
        assert abs(float(found[t].mean()) - frame_number * 10) < 6


def test_the_sheets_cover_the_stretch_and_leave_the_marks_out(tmp_path):
    import cv2

    fight = tmp_path / "fight"
    fight.mkdir()
    with gzip.open(fight / "track.jsonl.gz", "wt") as handle:
        for i in range(40):
            handle.write(json.dumps({"time_seconds": i * 0.1,
                                     "fighter_A": {"observation": {"box": [20, 20, 60, 100]}},
                                     "fighter_B": {"observation": {"box": [100, 20, 140, 100]}}}) + "\n")
    (fight / "strikes.human.json").write_text(json.dumps({"strikes": [{"t": 1.0, "fighter": "A"}]}))
    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (200, 120))
    for index in range(80):
        writer.write(np.full((120, 200, 3), index * 3, np.uint8))
    writer.release()

    result = clips.export(fight, video, tmp_path / "out.zip", start=0.0, end=3.5)
    assert result["clips"] == 7 and result["sheets"] == 2
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        assert sorted(archive.namelist()) == ["clips.json", "sheets/s001.jpg", "sheets/s002.jpg"]
        info = json.loads(archive.read("clips.json"))
        assert [c["start"] for s in info["sheets"] for c in s["clips"]] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        assert "strikes" not in json.dumps(info)
        sheet = cv2.imdecode(np.frombuffer(archive.read("sheets/s001.jpg"), np.uint8), cv2.IMREAD_COLOR)
        assert sheet.shape[1] == clips.LABEL_WIDTH + clips.CLIP_FRAMES * clips.TILE_WIDTH


def test_sharp_sheets_show_each_clip_in_two_lines_of_bigger_tiles(tmp_path):
    import cv2

    fight = tmp_path / "fight"
    fight.mkdir()
    with gzip.open(fight / "track.jsonl.gz", "wt") as handle:
        for i in range(40):
            handle.write(json.dumps({"time_seconds": i * 0.1,
                                     "fighter_A": {"observation": {"box": [20, 20, 60, 100]}},
                                     "fighter_B": {"observation": {"box": [100, 20, 140, 100]}}}) + "\n")
    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (200, 120))
    for index in range(90):
        writer.write(np.full((120, 200, 3), index * 2, np.uint8))
    writer.release()

    result = clips.export(fight, video, tmp_path / "out.zip", start=0.0, end=2.0, layout=clips.SHARP)
    assert result["clips"] == 4 and result["sheets"] == 2
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        info = json.loads(archive.read("clips.json"))
        assert info["clip_frames"] == 12
        assert len(info["sheets"][0]["clips"][0]["frames"]) == 12
        sheet = cv2.imdecode(np.frombuffer(archive.read("sheets/s001.jpg"), np.uint8), cv2.IMREAD_COLOR)
        width, height = clips.SHARP["tile"]
        assert sheet.shape[1] == clips.LABEL_WIDTH + 6 * width
        # three clips of two lines each: a thin line between a clip's lines, a thicker one between clips
        assert sheet.shape[0] == 3 * (2 * height + 2) + 2 * 6


def test_an_unmarked_analysed_job_gives_sheets_with_its_track(tmp_path):
    import cv2

    job = tmp_path / "outputs" / "athens_hd"
    job.mkdir(parents=True)
    lines = [json.dumps({"time_seconds": i * 0.1,
                         "fighter_A": {"observation": {"box": [20, 20, 60, 100]}},
                         "fighter_B": {"observation": {"box": [100, 20, 140, 100]}}}) for i in range(20)]
    (job / "tracking.jsonl").write_text("\n".join(lines) + "\n")
    fight = clips.fight_folder_from_job(job, tmp_path / "own_fights")
    assert fight.name == "athens_hd"
    with gzip.open(fight / "track.jsonl.gz", "rt") as handle:
        assert handle.read() == (job / "tracking.jsonl").read_text()

    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (200, 120))
    for index in range(40):
        writer.write(np.full((120, 200, 3), index * 5, np.uint8))
    writer.release()
    clips.export(fight, video, tmp_path / "out.zip", start=0.0, end=1.0, layout=clips.SHARP, include_track=True)
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        assert "track.jsonl.gz" in archive.namelist()
    clips.export(fight, video, tmp_path / "plain.zip", start=0.0, end=1.0)
    with zipfile.ZipFile(tmp_path / "plain.zip") as archive:
        assert "track.jsonl.gz" not in archive.namelist()


def test_the_video_a_job_was_analysed_from_is_found_on_the_pc(tmp_path, monkeypatch):
    """Owner, 2026-12-21: "Where is the Athens fight? I cannot find the file." A small
    phone copy and a too-short clip are passed over; the analysed size is picked."""
    import cv2

    job = tmp_path / "outputs" / "athens_hd"
    job.mkdir(parents=True)
    lines = [json.dumps({"source_frame": i * 2, "time_seconds": i * 0.1,
                         "fighter_A": {"observation": {"box": [20, 20, 60, 100]}},
                         "fighter_B": {"observation": {"box": [100, 20, 190, 110]}}}) for i in range(1, 20)]
    (job / "tracking.jsonl").write_text("\n".join(lines) + "\n")

    def write(path, size, frames, fps=20.0):
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
        for _ in range(frames):
            writer.write(np.zeros((size[1], size[0], 3), np.uint8))
        writer.release()

    videos = tmp_path / "Videos"
    write(videos / "phone copy.avi", (100, 60), 40)            # too small for the boxes
    write(videos / "short.avi", (200, 120), 10)                # ends before the track
    write(videos / "other rate.avi", (200, 120), 400, fps=50.0)
    write(videos / "Fights" / "Athens HD.avi", (200, 120), 40)
    monkeypatch.setattr(clips, "video_places", lambda job_dir: [videos])
    best, matches = clips.find_job_video(job)
    assert best == videos / "Fights" / "Athens HD.avi"
    assert [path for path, _ in matches] == [best]


def test_only_analyses_of_the_dragged_video_itself_are_exported(tmp_path):
    """Owner, 2026-12-22: the PC's outputs also hold customers' analyses. A job is
    used only when its session holds this video's SHA-256; a marked fight folder
    only when it names this video."""
    import cv2

    def write(path, frames=40):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (200, 120))
        for index in range(frames):
            writer.write(np.full((120, 200, 3), index * 5, np.uint8))
        writer.release()

    mine = tmp_path / "fight 3.avi"
    write(mine)
    track = "\n".join(json.dumps({"source_frame": i * 2, "time_seconds": i * 0.1,
                                  "fighter_A": {"observation": {"box": [20, 20, 60, 100]}},
                                  "fighter_B": {"observation": {"box": [100, 20, 190, 110]}}})
                      for i in range(1, 19)) + "\n"
    outputs = tmp_path / "outputs"
    for job, digest in (("mine1", clips.file_sha256(mine)), ("customer", "0" * 64)):
        (outputs / job).mkdir(parents=True)
        (outputs / job / "tracking.jsonl").write_text(track)
        (outputs / job / "analysis-session.json").write_text(json.dumps({"source_video_sha256": digest,
                                                                          "original_name": mine.name}))
    run = outputs / "mine2" / ".runs" / "abc123"
    run.mkdir(parents=True)
    (run / "tracking.jsonl").write_text(track + track.splitlines()[0] + "\n")      # one sample longer
    (outputs / "mine2" / "analysis-session.json").write_text(json.dumps({"original_name": mine.name}))
    own = tmp_path / "own_fights"
    (own / "other").mkdir(parents=True)
    (own / "other" / "source.json").write_text(json.dumps({"video": "someone else.mp4"}))
    with gzip.open(own / "other" / "track.jsonl.gz", "wt") as handle:
        handle.write(track)

    found = clips.analyses_of_video(mine, outputs, own)
    assert [str(track.relative_to(outputs)) for _, track in found] == [
        str(run.relative_to(outputs) / "tracking.jsonl"), "mine1/tracking.jsonl"]


def test_a_double_click_finds_the_fights_in_downloads_and_skips_those_already_done(tmp_path, monkeypatch):
    """Owner, 2026-12-22: "The 2, 3, 4 and 5 files are in the downloads folder. Find them"."""
    import cv2
    import core.config

    downloads = tmp_path / "home" / "Downloads"
    (downloads / "4").mkdir(parents=True)
    fight = downloads / "4" / "fight 4.avi"
    writer = cv2.VideoWriter(str(fight), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (200, 120))
    for index in range(40):
        writer.write(np.full((120, 200, 3), index * 5, np.uint8))
    writer.release()
    (downloads / "holiday.avi").write_bytes(b"not a fight")
    outputs = tmp_path / "outputs"
    (outputs / "job4").mkdir(parents=True)
    (outputs / "job4" / "tracking.jsonl").write_text("\n".join(
        json.dumps({"source_frame": i * 2, "time_seconds": i * 0.1,
                    "fighter_A": {"observation": {"box": [20, 20, 60, 100]}},
                    "fighter_B": {"observation": {"box": [100, 20, 190, 110]}}}) for i in range(1, 19)) + "\n")
    (outputs / "job4" / "analysis-session.json").write_text(
        json.dumps({"source_video_sha256": clips.file_sha256(fight)}))
    monkeypatch.setattr(core.config, "OUTPUTS", outputs)
    monkeypatch.setattr(clips, "PROJECT_ROOT", tmp_path / "wiq")

    videos = clips.videos_in([downloads])
    assert sorted(v.name for v in videos) == ["fight 4.avi", "holiday.avi"]
    first = clips.export_videos(videos, clips.SHARP, True, searched=True)
    assert (tmp_path / "wiq" / "logs" / "strike-clips-job4-sharp.zip").exists()
    assert first[0].startswith("fight 4.avi: strike-clips-job4-sharp.zip") and "1 other video" in first[-1]
    again = clips.export_videos(videos, clips.SHARP, True, searched=True)
    assert again[0] == "fight 4.avi: already exported as strike-clips-job4-sharp.zip"


def test_a_track_downloaded_from_the_website_pairs_only_with_its_own_video(tmp_path):
    """2026-12-22: the PC deletes its track once the website has it; the track comes
    back as a download whose source.json holds the video's SHA-256."""
    import cv2

    def write(path, shade):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (200, 120))
        for _ in range(40):
            writer.write(np.full((120, 200, 3), shade, np.uint8))
        writer.release()

    mine, other = tmp_path / "fight 2.mp4.avi", tmp_path / "other.avi"
    write(mine, 10)
    write(other, 200)
    own = tmp_path / "own_fights"
    (own / "job2").mkdir(parents=True)
    with gzip.open(own / "job2" / "track.jsonl.gz", "wt") as handle:
        handle.write("\n".join(json.dumps({"source_frame": i * 2, "time_seconds": i * 0.1,
                                           "fighter_A": {"observation": {"box": [20, 20, 60, 100]}},
                                           "fighter_B": {"observation": {"box": [100, 20, 190, 110]}}})
                               for i in range(1, 19)) + "\n")
    (own / "job2" / "source.json").write_text(json.dumps({"video": "renamed on upload.mp4",
                                                          "source_video_sha256": clips.file_sha256(mine)}))
    assert clips.analyses_of_video(mine, tmp_path / "outputs", own) == [("fight", own / "job2" / "track.jsonl.gz")]
    assert clips.analyses_of_video(other, tmp_path / "outputs", own) == []
