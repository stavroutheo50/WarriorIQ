"""tools/zoom_repose_marked_fight.py: crop, who gets which skeleton, and what is left alone."""

from tools.zoom_repose_marked_fight import assign, crop_region, gate, rewrite


def _detection(box, x=0.0):
    return {"box": box, "keypoints": [[x, float(i)] for i in range(17)], "keypoint_conf": [0.9] * 17}


def _record(t, a_box, b_box):
    def side(box, track_id):
        return {"identity_confidence": 0.8, "current_track_id": track_id,
                "observation": {"box": box, "keypoints": [[box[0], float(i)] for i in range(17)],
                                "keypoint_conf": [0.5] * 17}}
    return {"source_frame": int(t * 15), "time_seconds": t, "round_number": 1,
            "fighter_A": side(a_box, 3), "fighter_B": side(b_box, 7)}


def test_crop_covers_both_fighters_with_room_and_stays_in_frame():
    a, b = [1000, 300, 1200, 700], [1150, 320, 1400, 720]
    assert crop_region(a, b, 2560, 1440) == (860, 160, 1541, 861)
    assert crop_region([10, 10, 100, 400], [50, 20, 150, 410], 160, 420) == (0, 0, 160, 420)


def test_each_fighter_gets_the_detection_on_their_box_never_the_same_one():
    a, b = [0, 0, 100, 200], [80, 0, 180, 200]
    on_b, on_a, stray = _detection([82, 2, 178, 198], 2), _detection([2, 0, 98, 200], 1), _detection([400, 0, 500, 200], 3)
    assert assign([on_b, stray, on_a], a, b) == (on_a, on_b)
    # One detection over both: it goes to the box it overlaps more, the other keeps its tracked skeleton.
    assert assign([on_a], a, b) == (on_a, None)
    assert assign([stray], a, b) == (None, None)


def test_rewrite_changes_skeletons_only_and_keeps_names_boxes_and_ids():
    record = _record(80.0, [0, 0, 100, 200], [80, 0, 180, 200])
    new = _detection([5, 5, 95, 195], 42.0)
    out = rewrite(record, new, None)
    assert out["fighter_A"]["observation"]["keypoints"][0] == [42.0, 0.0]
    assert out["fighter_A"]["observation"]["box"] == [0, 0, 100, 200]
    assert out["fighter_A"]["current_track_id"] == 3
    assert out["fighter_B"] == record["fighter_B"]
    assert record["fighter_A"]["observation"]["keypoints"][0] == [0, 0.0]


def test_gate_holds_a_head_that_teleports_and_leaves_steady_frames_alone():
    records = [_record(80.0 + n / 15, [0, 0, 100, 200], [80, 0, 180, 200]) for n in range(3)]
    records[2]["fighter_A"]["observation"]["keypoints"][0] = [900.0, 0.0]
    assert gate(records) >= 1
    assert records[2]["fighter_A"]["observation"]["keypoints"][0] == [0.0, 0.0]
    assert records[1]["fighter_B"]["observation"]["keypoints"][5] == [80.0, 5.0]


def test_frames_are_matched_by_time_on_a_drifting_variable_rate_file():
    from tools.zoom_repose_marked_fight import TimeMatcher

    # The file runs faster early on, so frame numbers and times drift apart.
    frames = [n / 40 for n in range(60)] + [1.5 + n / 25 for n in range(1, 60)]
    # The track keeps every other frame from 0.5 s, by time, plus one time the file has no frame for.
    wanted = [frames[i] for i in range(20, 110, 2)] + [9.0]
    matcher = TimeMatcher(list(reversed(wanted)), tolerance=0.5 / 40)
    picked = {}
    for index, seconds in enumerate(frames):
        n = matcher.take(seconds)
        if n is not None:
            picked[n] = index
    assert len(picked) == len(wanted) - 1
    for n, index in picked.items():
        assert frames[index] == list(reversed(wanted))[n]
