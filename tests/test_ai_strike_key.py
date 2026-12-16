"""The AI answer key for strike counting (tools/ai_strike_key.py): what it asks about and how it scores.

Nothing here calls a provider: the answers are written by hand, as the tool
would save them.
"""

import io
import zipfile
from types import SimpleNamespace

from tools import ai_strike_key as key


def _event(fighter, t, family="punch"):
    return SimpleNamespace(fighter=fighter, peak_time=t, family=family)


def _answer(a, b, outlines_ok=True):
    return key.clean_answer({"blue": {"threw": a, "family": "punch", "confidence": 0.9},
                             "red": {"threw": b, "family": "punch", "confidence": 0.9},
                             "outlines_ok": outlines_ok, "note": ""})


def test_twins_are_one_question_and_quiet_moments_keep_away_from_counted_ones():
    moments = key.counted_moments([_event("A", 10.0), _event("B", 10.2), _event("A", 12.0), _event("A", 12.1)])
    # A and B 0.2 s apart are asked about once; a second A strike 0.1 s later is its own moment.
    assert [(m["t"], m["counted"]) for m in moments] == [
        (10.0, {"A": "punch", "B": "punch"}), (12.0, {"A": "punch"}), (12.1, {"A": "punch"})]

    quiet = key.quiet_moments(moments, (0.0, 60.0), 10, seed=3)
    assert len(quiet) == 10 and all(m["kind"] == "quiet" and m["counted"] == {} for m in quiet)
    for m in quiet:
        assert all(abs(m["t"] - c["t"]) >= key.QUIET_GAP_SECONDS for c in moments)
    assert quiet == key.quiet_moments(moments, (0.0, 60.0), 10, seed=3)   # same moments every run


def test_a_malformed_answer_is_unclear_never_a_strike():
    cleaned = key.clean_answer({"blue": {"threw": "maybe", "confidence": "high"}, "red": None})
    assert cleaned["A"] == {"threw": "unclear", "family": "none", "confidence": 0.0}
    assert cleaned["B"]["threw"] == "unclear"
    assert cleaned["outlines_ok"] is False


def test_agreement_with_the_person_allows_for_late_taps():
    marks = [{"t": 10.6, "fighter": "A"}, {"t": 30.5, "fighter": "B"}]
    # The pictures around 10.0 s show A's strike; the person tapped it 0.6 s later.
    assert key.person_says(marks, 10.0, "A") and not key.person_says(marks, 10.0, "B")
    assert not key.person_says(marks, 12.0, "A")
    answered = [
        {"t": 10.0, "kind": "counted", "counted": {"A": "punch"}, "answer": _answer("yes", "no")},
        {"t": 20.0, "kind": "quiet", "counted": {}, "answer": _answer("no", "no")},
        {"t": 30.0, "kind": "quiet", "counted": {}, "answer": _answer("no", "unclear")},
        {"t": 40.0, "kind": "counted", "counted": {"B": "punch"}, "answer": _answer("no", "yes")},
        {"t": 50.0, "kind": "counted", "counted": {"A": "punch"}, "answer": _answer("yes", "yes", outlines_ok=False)},
        {"t": 99.0, "kind": "counted", "counted": {"A": "punch"}, "answer": _answer("yes", "no")},  # outside marking
    ]
    table = key.agreement(answered, marks, covered=(0.0, 60.0))
    assert table == {"both_yes": 1, "both_no": 5, "ai_only": 1, "person_only": 0, "unclear": 3,
                     "judged": 7, "agree": round(6 / 7, 3)}


def test_the_counter_is_judged_per_counted_strike():
    answered = [
        {"t": 1.0, "kind": "counted", "counted": {"A": "punch", "B": "punch"}, "answer": _answer("yes", "no")},
        {"t": 2.0, "kind": "counted", "counted": {"B": "kick"}, "answer": _answer("no", "no")},
        {"t": 3.0, "kind": "counted", "counted": {"A": "punch"}, "answer": _answer("unclear", "yes")},
        {"t": 4.0, "kind": "quiet", "counted": {}, "answer": _answer("no", "yes")},
        {"t": 5.0, "kind": "quiet", "counted": {}, "answer": _answer("no", "no")},
        {"t": 6.0, "kind": "quiet", "counted": {}, "answer": _answer("unclear", "no")},   # not judged
    ]
    assert key.counter_against_key(answered) == {
        "counted": 4, "right": 1, "wrong_fighter": 1, "nothing_thrown": 1, "unclear": 1,
        "quiet": 2, "quiet_with_strike": 1}


def test_an_export_zip_unpacks_only_into_the_fight_folders(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("own_fights/abc123_1/track.jsonl.gz", b"track")
        archive.writestr("own_fights/abc123_1/source.json", b"{}")
        archive.writestr("own_fights/../../escape.txt", b"no")
        archive.writestr("other/abc123_1/track.jsonl.gz", b"no")
        archive.writestr("own_fights/abc123_1/sub/deeper.json", b"no")
    zipped = tmp_path / "strike-marks-abc123.zip"
    zipped.write_bytes(buffer.getvalue())
    into = tmp_path / "own_fights"

    folders = key.unpack_export(zipped, into)

    assert folders == [into / "abc123_1"]
    assert sorted(p.name for p in (into / "abc123_1").iterdir()) == ["source.json", "track.jsonl.gz"]
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path.parent / "escape.txt").exists()


def test_dragged_files_are_told_apart_in_any_order(tmp_path):
    video = tmp_path / "fight.MP4"
    video.write_bytes(b"x")
    folder = tmp_path / "abc123_1"
    folder.mkdir()
    assert key.sort_inputs([video, folder]) == (folder, video)
    assert key.sort_inputs([folder]) == (folder, None)


def test_local_is_chosen_by_name_and_needs_no_key(monkeypatch):
    monkeypatch.setenv("WARRIORIQ_STRIKE_KEY_PROVIDER", "local")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert key.provider() == "local"


def test_local_asks_ollama_on_this_pc_for_the_same_answer_shape(monkeypatch):
    import io
    import json
    import urllib.request

    sent = {}

    def fake_urlopen(request, timeout=None):
        sent["url"] = request.full_url
        sent["body"] = json.loads(request.data.decode("utf-8"))
        answer = {"blue": {"threw": "yes", "family": "punch", "confidence": 0.8},
                  "red": {"threw": "no", "family": "none", "confidence": 0.7},
                  "outlines_ok": True, "note": ""}
        return io.BytesIO(json.dumps({"message": {"content": json.dumps(answer)}}).encode("utf-8"))

    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("WARRIORIQ_STRIKE_KEY_MODEL", raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    result = key.ask("local", b"jpeg-bytes", "kickboxing (K-1)")
    assert sent["url"] == "http://localhost:11434/api/chat"
    assert sent["body"]["model"] == key.LOCAL_MODEL
    assert sent["body"]["format"] == key.SCHEMA
    assert sent["body"]["messages"][0]["images"] == ["anBlZy1ieXRlcw=="]
    assert result["A"]["threw"] == "yes" and result["B"]["threw"] == "no"


def test_exported_moments_are_spread_over_the_whole_fight():
    moments = [{"t": float(t)} for t in range(100)]
    chosen = key.spread(moments, 4)
    assert [m["t"] for m in chosen] == [0.0, 25.0, 50.0, 75.0]
    assert key.spread(moments[:3], 10) == moments[:3]
    assert key.spread(moments, 0) == []
