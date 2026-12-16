"""An AI answer key for strike counting, so it can be tested without marking fights by hand (2026-12-15).

Only one fight is marked by a person, and that is too little to tell a fix to
the strike counter from luck. Marking more takes the owner time they do not
have. This asks a vision model instead, moment by moment, on the owner's own
fights:

  * every moment the counter counted a strike, and
  * as many random quiet moments, where it counted nothing,

it sends six pictures 0.2 s apart around the moment, cropped to the two
fighters with the tracker's boxes drawn (A in blue, B in red), and asks for
each fighter separately whether they threw a punch, kick or knee. It is not
told what the counter found.

The answers are an answer key for testing and tuning only. They never reach a
report. Before they are trusted at all, `--report` compares them with the
person's marks on a marked fight: if the AI does not agree with the person,
the key is not used.

    python tools/ai_strike_key.py strike-marks-<job>.zip fight.mp4            ask (shows the count and cost, asks first)
    python tools/ai_strike_key.py <fight folder> fight.mp4 --dry-run          only draw the first pictures, send nothing
    python tools/ai_strike_key.py <fight folder> --report                     score, using the answers already saved
    python tools/ai_strike_key.py <fight folder> fight.mp4 --export-pictures  the pictures in a zip, nothing asked

--export-pictures writes the moments' pictures and a list of them into
logs/strike-moments-<fight>.zip, spread evenly over the fight (--limit of them),
so they can be judged somewhere the video is not: a few megabytes instead of
the whole video. The answers come back as ai_key.json for --report.

The fight is the export zip from the admin strike-marks page (it is unpacked
into dataset/public/own_fights/, which stays out of Git) or such a folder:
track.jsonl.gz, source.json and the person's marks. Answers are saved after every moment in
ai_key.json in that folder, so a stopped run carries on where it left off and
nothing paid for is asked twice.

Frames go to the provider named by WARRIORIQ_STRIKE_KEY_PROVIDER (anthropic or
openai), else to whichever of ANTHROPIC_API_KEY / OPENAI_API_KEY is set. Only
the owner's own fights should be sent.

WARRIORIQ_STRIKE_KEY_PROVIDER=local asks an open vision model on this PC
instead, through Ollama (https://ollama.com, OLLAMA_HOST, default
http://localhost:11434): free, and no picture leaves the PC. The model is
WARRIORIQ_STRIKE_KEY_MODEL, default LOCAL_MODEL, which fits an 8 GB graphics
card. A small model may well not see who threw in a close exchange; that is
what the comparison with the person's marks is for (ai-strike-key-local.bat).
"""

from __future__ import annotations

import argparse
import base64
import bisect
import gzip
import json
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

KEY_FILE = "ai_key.json"
# Six pictures from 0.6 s before the counted peak to 0.4 s after: a strike
# starts before its fullest stretch, and a quiet moment is looked at the same way.
FRAME_OFFSETS = (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4)
# One question per moment: a counted strike of A and one of B this close
# together are the same moment (most counted strikes have such a twin).
SAME_MOMENT_SECONDS = 0.3
# A quiet moment has no counted strike this close.
QUIET_GAP_SECONDS = 1.0
# The person's marks are taps made while watching, about 0.6 s after the
# strike (tools/diagnose_strike_marks.py, best shift -0.5 to -0.7 s on the
# owner's fight). A strike seen in the pictures (t-0.6 .. t+0.4) is tapped
# about t .. t+1.0; a little slack each side.
MARK_WINDOW = (-0.3, 1.0)
TILE_HEIGHT = 300
COLOUR = {"A": (255, 140, 40), "B": (40, 40, 235)}      # BGR: blue for A, red for B
# Rough price of one moment (one image of about 1,800 x 600 px and a short
# answer) to show before anything is sent. A guide, not a bill.
DOLLARS_PER_MOMENT = 0.02
# The open model asked when the provider is "local": Qwen3-VL 8B instruct,
# 6.2 GB in Ollama's default 4-bit build (ollama.com/library/qwen3-vl).
LOCAL_MODEL = "qwen3-vl:8b-instruct"
# One picture and a short answer need little context; Ollama's large default
# would spend graphics memory the 8 GB card does not have.
LOCAL_CONTEXT = 8192

SPORT_WORDS = {"KICK_LIGHT": "kickboxing (Kick Light)", "LOW_KICK": "kickboxing (Low Kick)",
               "K1": "kickboxing (K-1)", "FULL_CONTACT": "kickboxing (Full Contact)",
               "BOXING": "boxing", "MUAY_THAI": "Muay Thai", "MMA": "MMA"}

PROMPT = (
    "These six pictures are 0.2 seconds apart, in reading order (left to right, top row first), "
    "from a {sport} bout. An automatic tracker has outlined one fighter in BLUE and the other in RED; "
    "the outlines can be wrong. For EACH outlined person separately: did they throw a strike in these "
    "pictures - a punch, a kick or a knee aimed at the other fighter, including ones that miss or are "
    "blocked? Do not count pushes, glove touches, a guard being moved or knocked back, or stepping. "
    "Answer 'unclear' if you cannot see well enough to say. Say whether the outlines stay on the two "
    "fighters (not on the referee, and not swapping) through the pictures."
)

_ONE = {
    "type": "object",
    "properties": {
        "threw": {"type": "string", "enum": ["yes", "no", "unclear"]},
        "family": {"type": "string", "enum": ["punch", "kick", "knee", "none"]},
        "confidence": {"type": "number"},
    },
    "required": ["threw", "family", "confidence"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {"blue": _ONE, "red": _ONE, "outlines_ok": {"type": "boolean"},
                   "note": {"type": "string"}},
    "required": ["blue", "red", "outlines_ok", "note"],
    "additionalProperties": False,
}


# ---- choosing moments ------------------------------------------------------

def counted_moments(events: list) -> list[dict]:
    """Counted strikes, with A/B twins this close together merged into one moment."""
    moments: list[dict] = []
    for event in sorted(events, key=lambda e: float(e.peak_time)):
        t = float(event.peak_time)
        if moments and t - moments[-1]["t"] <= SAME_MOMENT_SECONDS and event.fighter not in moments[-1]["counted"]:
            moments[-1]["counted"][event.fighter] = event.family
            continue
        moments.append({"t": round(t, 3), "kind": "counted", "counted": {event.fighter: event.family}})
    return moments


def quiet_moments(counted: list[dict], span: tuple[float, float], how_many: int, seed: int = 0) -> list[dict]:
    """Random times inside `span` at least QUIET_GAP_SECONDS from any counted moment."""
    rng = random.Random(seed)
    start, end = span[0] + 0.6, span[1] - 0.4
    times = sorted(m["t"] for m in counted)
    out: list[float] = []
    for _ in range(how_many * 50):
        if len(out) >= how_many or end <= start:
            break
        t = round(rng.uniform(start, end), 3)
        i = bisect.bisect_left(times, t)
        near = [times[j] for j in (i - 1, i) if 0 <= j < len(times)]
        if all(abs(t - n) >= QUIET_GAP_SECONDS for n in near) and all(abs(t - o) >= QUIET_GAP_SECONDS for o in out):
            out.append(t)
    return [{"t": t, "kind": "quiet", "counted": {}} for t in sorted(out)]


# ---- pictures --------------------------------------------------------------

def _record_at(records: list[dict], times: list[float], t: float) -> dict:
    i = min(max(bisect.bisect_left(times, t), 0), len(records) - 1)
    if i > 0 and abs(times[i - 1] - t) < abs(times[i] - t):
        i -= 1
    return records[i]


def read_frames(video: Path, wanted: list[float]) -> dict[float, object]:
    """The decoded picture nearest each wanted time, reading the video once from the start."""
    import cv2

    pending = sorted(set(wanted))
    found: dict[float, object] = {}
    capture = cv2.VideoCapture(str(video))
    previous = None
    try:
        while pending:
            ok, frame = capture.read()
            if not ok:
                break
            now = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            while pending and now >= pending[0]:
                target = pending.pop(0)
                if previous is not None and abs(previous[0] - target) < abs(now - target):
                    found[target] = previous[1]
                else:
                    found[target] = frame
            previous = (now, frame)
    finally:
        capture.release()
    return found


def moment_picture(frames: list, records: list[dict]):
    """Six frames cropped to both fighters, outlines drawn, in a 3 x 2 grid. JPEG bytes."""
    import cv2
    import numpy as np

    boxes = [r[f"fighter_{side}"]["observation"]["box"] for r in records for side in ("A", "B")
             if (r[f"fighter_{side}"].get("observation") or {}).get("box")]
    height, width = frames[0].shape[:2]
    if boxes:
        x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        pad = 0.15 * max(x2 - x1, y2 - y1)
        x1, y1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        x2, y2 = min(width, int(x2 + pad)), min(height, int(y2 + pad))
    else:
        x1, y1, x2, y2 = 0, 0, width, height
    tiles = []
    for frame, record in zip(frames, records):
        image = frame.copy()
        for side in ("A", "B"):
            box = (record[f"fighter_{side}"].get("observation") or {}).get("box")
            if box:
                corner = (int(box[0]), int(box[1]))
                cv2.rectangle(image, corner, (int(box[2]), int(box[3])), COLOUR[side], 4)
                # A word as well as a colour: blue stage lighting hides a blue outline.
                word = "BLUE" if side == "A" else "RED"
                label_at = (corner[0] + 4, max(corner[1] + 4, y1 + 4))
                scale_text = max(0.6, (y2 - y1) / 700.0)
                (w, h), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, scale_text, 2)
                cv2.rectangle(image, label_at, (label_at[0] + w + 8, label_at[1] + h + 10), COLOUR[side], -1)
                cv2.putText(image, word, (label_at[0] + 4, label_at[1] + h + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            scale_text, (255, 255, 255), 2, cv2.LINE_AA)
        image = image[y1:y2, x1:x2]
        scale = TILE_HEIGHT / max(1, image.shape[0])
        image = cv2.resize(image, (max(1, int(image.shape[1] * scale)), TILE_HEIGHT))
        cv2.putText(image, str(len(tiles) + 1), (image.shape[1] - 28, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(image)
    tile_width = max(t.shape[1] for t in tiles)
    tiles = [np.hstack([t, np.zeros((TILE_HEIGHT, tile_width - t.shape[1], 3), np.uint8)]) for t in tiles]
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    ok, data = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return data.tobytes()


# ---- asking ----------------------------------------------------------------

def _usable(name: str) -> bool:
    import importlib.util

    key = "ANTHROPIC_API_KEY" if name == "anthropic" else "OPENAI_API_KEY"
    return bool(os.getenv(key, "").strip()) and importlib.util.find_spec(name) is not None


def provider() -> str | None:
    """The provider to ask: the one named in WARRIORIQ_STRIKE_KEY_PROVIDER, else
    the first with both a key and its SDK installed."""
    name = os.getenv("WARRIORIQ_STRIKE_KEY_PROVIDER", "").strip().lower()
    if name == "local":
        return name
    if name in ("anthropic", "openai"):
        return name if _usable(name) else None
    return next((n for n in ("anthropic", "openai") if _usable(n)), None)


def _ask_local(image: bytes, text: str) -> str:
    """One question to the model in Ollama on this PC; its JSON answer as text."""
    import urllib.request

    host = os.getenv("OLLAMA_HOST", "").strip() or "http://localhost:11434"
    if "://" not in host:
        host = "http://" + host
    body = {
        "model": os.getenv("WARRIORIQ_STRIKE_KEY_MODEL", LOCAL_MODEL),
        "messages": [{"role": "user", "content": text,
                      "images": [base64.b64encode(image).decode("ascii")]}],
        "format": SCHEMA,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": LOCAL_CONTEXT},
    }
    request = urllib.request.Request(host.rstrip("/") + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode("utf-8"))["message"]["content"]


def ask(name: str, image: bytes, sport: str) -> dict:
    text = PROMPT.format(sport=sport)
    if name == "local":
        return clean_answer(json.loads(_ask_local(image, text)))
    if name == "anthropic":
        import anthropic

        # The same call as core/sport_check.py makes.
        response = anthropic.Anthropic().beta.messages.create(
            model=os.getenv("WARRIORIQ_STRIKE_KEY_MODEL", "claude-opus-5"),
            max_tokens=2048,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.standard_b64encode(image).decode("ascii")}},
                {"type": "text", "text": text}]}],
        )
        if response.stop_reason == "refusal":
            return clean_answer({})
        body = next((b.text for b in response.content if b.type == "text"), "")
    else:
        from openai import OpenAI

        response = OpenAI().responses.create(
            model=os.getenv("WARRIORIQ_STRIKE_KEY_MODEL", "gpt-5.6-terra"),
            store=False,
            input=[{"role": "user", "content": [
                {"type": "input_text", "text": text},
                {"type": "input_image", "detail": "high",
                 "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")}]}],
            text={"format": {"type": "json_schema", "name": "strike_key", "strict": True, "schema": SCHEMA}},
        )
        body = response.output_text
    return clean_answer(json.loads(body))


def clean_answer(raw: dict) -> dict:
    """The answer in A/B terms, checked. Anything malformed becomes 'unclear'."""
    def one(part) -> dict:
        part = part if isinstance(part, dict) else {}
        threw = part.get("threw") if part.get("threw") in ("yes", "no", "unclear") else "unclear"
        family = part.get("family") if part.get("family") in ("punch", "kick", "knee", "none") else "none"
        try:
            confidence = max(0.0, min(1.0, float(part.get("confidence"))))
        except (TypeError, ValueError):
            confidence = 0.0
        return {"threw": threw, "family": family, "confidence": confidence}

    return {"A": one(raw.get("blue")), "B": one(raw.get("red")),
            "outlines_ok": bool(raw.get("outlines_ok", False)), "note": str(raw.get("note") or "")[:300]}


# ---- scoring ---------------------------------------------------------------

def person_says(marks: list[dict], t: float, fighter: str) -> bool:
    """Whether the person tapped a strike of `fighter` for the pictures around t."""
    return any(m["fighter"] == fighter and t + MARK_WINDOW[0] <= m["t"] <= t + MARK_WINDOW[1] for m in marks)


def agreement(answered: list[dict], marks: list[dict], covered, unreadable=()) -> dict:
    """How often the AI and the person agree, per fighter per moment ('unclear' left out)."""
    table = {"both_yes": 0, "both_no": 0, "ai_only": 0, "person_only": 0, "unclear": 0}
    for moment in answered:
        t = moment["t"]
        if not (covered[0] <= t <= covered[1]) or any(a <= t <= b for a, b in unreadable):
            continue
        if not moment["answer"]["outlines_ok"]:
            table["unclear"] += 2
            continue
        for fighter in ("A", "B"):
            ai = moment["answer"][fighter]["threw"]
            if ai == "unclear":
                table["unclear"] += 1
                continue
            person = person_says(marks, t, fighter)
            key = ("both_yes" if person else "ai_only") if ai == "yes" else ("person_only" if person else "both_no")
            table[key] += 1
    judged = table["both_yes"] + table["both_no"] + table["ai_only"] + table["person_only"]
    table["judged"] = judged
    table["agree"] = round((table["both_yes"] + table["both_no"]) / judged, 3) if judged else None
    return table


def counter_against_key(answered: list[dict]) -> dict:
    """The counter scored against the AI's answers: right, wrong fighter, nothing thrown, missed."""
    out = {"counted": 0, "right": 0, "wrong_fighter": 0, "nothing_thrown": 0, "unclear": 0,
           "quiet": 0, "quiet_with_strike": 0}
    for moment in answered:
        answer = moment["answer"]
        if moment["kind"] == "quiet":
            if answer["outlines_ok"] and "unclear" not in (answer["A"]["threw"], answer["B"]["threw"]):
                out["quiet"] += 1
                out["quiet_with_strike"] += int("yes" in (answer["A"]["threw"], answer["B"]["threw"]))
            continue
        for fighter in moment["counted"]:
            other = "B" if fighter == "A" else "A"
            out["counted"] += 1
            if not answer["outlines_ok"] or answer[fighter]["threw"] == "unclear":
                out["unclear"] += 1
            elif answer[fighter]["threw"] == "yes":
                out["right"] += 1
            elif answer[other]["threw"] == "yes":
                out["wrong_fighter"] += 1
            else:
                out["nothing_thrown"] += 1
    return out


# ---- the run ---------------------------------------------------------------

def load_key(folder: Path) -> dict:
    path = folder / KEY_FILE
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"moments": []}


def save_key(folder: Path, key: dict) -> None:
    path = folder / KEY_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(key, indent=1), encoding="utf-8")
    tmp.replace(path)


def _percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "-"


def report(folder: Path) -> list[str]:
    from tools import benchmark_dense_strikes as bench

    key = load_key(folder)
    answered = [m for m in key["moments"] if m.get("answer")]
    lines = [f"{folder.name}: {len(answered)} moments answered by the AI ({key.get('provider', '?')})", ""]
    if not answered:
        return lines + ["Nothing answered yet."]
    if (folder / "strikes.json").exists() or (folder / bench.HUMAN_LABELS).exists():
        truth = bench.load_truth(folder)
        a = agreement(answered, truth["strikes"], truth["covered"], truth.get("unreadable") or [])
        lines += [
            "Does the AI agree with your marks? (each fighter at each moment)",
            f"  agree {_percent(a['both_yes'] + a['both_no'], a['judged'])} of {a['judged']}: "
            f"both saw a strike {a['both_yes']}, both saw none {a['both_no']}",
            f"  AI saw a strike you did not mark {a['ai_only']}, you marked one the AI did not see {a['person_only']}",
            f"  AI could not tell {a['unclear']}",
            "",
        ]
    c = counter_against_key(answered)
    lines += [
        "The strike counter, judged by the AI:",
        f"  counted strikes {c['counted']}: the AI saw that fighter throw {c['right']} ({_percent(c['right'], c['counted'])}), "
        f"only the other fighter {c['wrong_fighter']} ({_percent(c['wrong_fighter'], c['counted'])}), "
        f"no strike {c['nothing_thrown']} ({_percent(c['nothing_thrown'], c['counted'])}), could not tell {c['unclear']}",
        f"  quiet moments {c['quiet']}: the AI saw a strike the counter missed in {c['quiet_with_strike']} "
        f"({_percent(c['quiet_with_strike'], c['quiet'])})",
    ]
    return lines


def spread(moments: list[dict], how_many: int) -> list[dict]:
    """`how_many` of the moments, evenly spaced over the fight, in time order."""
    if how_many >= len(moments):
        return list(moments)
    if how_many <= 0:
        return []
    step = len(moments) / how_many
    return [moments[int(i * step)] for i in range(how_many)]


def export_pictures(folder: Path, video: Path, moments: list[dict], how_many: int,
                    records: list[dict], times: list[float]) -> int:
    """The chosen moments' pictures and their list, zipped into logs/. Nothing is asked."""
    import zipfile

    chosen = spread(moments, how_many)
    print(f"Reading the video for {len(chosen)} moments...", flush=True)
    frames = read_frames(video, [round(m["t"] + offset, 3) for m in chosen for offset in FRAME_OFFSETS])
    out = PROJECT_ROOT / "logs" / f"strike-moments-{folder.name}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    listed = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        for number, moment in enumerate(chosen, 1):
            stamps = [round(moment["t"] + offset, 3) for offset in FRAME_OFFSETS]
            if any(frames.get(s) is None for s in stamps):
                continue
            name = f"m{number:03d}.jpg"
            archive.writestr(name, moment_picture([frames[s] for s in stamps],
                                                  [_record_at(records, times, s) for s in stamps]))
            listed.append({"picture": name, "t": moment["t"]})
        archive.writestr("moments.json", json.dumps({"fight": folder.name, "moments": listed}, indent=1))
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(listed)} pictures).")
    print("Send that file in the chat.")
    return 0


VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
OWN_FIGHTS = PROJECT_ROOT / "dataset" / "public" / "own_fights"


def unpack_export(archive: Path, into: Path = OWN_FIGHTS) -> list[Path]:
    """The fight folders inside a strike-marks export zip, unpacked under `into`.

    Only own_fights/<name>/<file> entries with plain names are taken, so a
    zip cannot write anywhere else. A folder already there is left alone.
    """
    import re
    import zipfile

    plain = re.compile(r"^[A-Za-z0-9_.-]+$")
    folders: dict[str, Path] = {}
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.namelist():
            parts = entry.split("/")
            if len(parts) != 3 or parts[0] != "own_fights" or not parts[2]:
                continue
            if not (plain.match(parts[1]) and plain.match(parts[2])) or parts[1].startswith("."):
                continue
            folder = into / parts[1]
            folders[parts[1]] = folder
            target = folder / parts[2]
            if not target.exists():
                folder.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zipped.read(entry))
    return [folders[name] for name in sorted(folders)]


def sort_inputs(paths: list[Path]) -> tuple[Path | None, Path | None]:
    """(fight folder, video) from what was dragged onto the .bat, in any order."""
    folder = video = None
    for path in paths:
        if path.suffix.lower() in VIDEO_SUFFIXES and path.is_file():
            video = path
        elif path.suffix.lower() == ".zip" and path.is_file():
            unpacked = unpack_export(path)
            folder = unpacked[0] if unpacked else folder
        elif path.is_dir():
            folder = path
    return folder, video


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="the fight folder or its export zip from the strike-marks page, and the fight's video")
    parser.add_argument("--video", type=Path, help="the fight's video file (or give it among the inputs)")
    parser.add_argument("--limit", type=int, default=200, help="most moments to ask about this run (default 200)")
    parser.add_argument("--quiet-share", type=float, default=0.5,
                        help="quiet moments per counted moment (default 0.5)")
    parser.add_argument("--dry-run", action="store_true", help="draw the first pictures only; send nothing")
    parser.add_argument("--yes", action="store_true", help="do not ask before sending")
    parser.add_argument("--report", action="store_true", help="only score the answers already saved")
    parser.add_argument("--export-pictures", action="store_true",
                        help="write the pictures and their list to a zip in logs/; ask nothing")
    args = parser.parse_args(argv)

    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass

    folder, video = sort_inputs(args.inputs)
    args.video = args.video or video
    if folder is None or not (folder / "track.jsonl.gz").exists():
        print("No fight found. Drag the export zip from the strike-marks page (and the fight's video) onto ai-strike-key.bat.")
        return 2
    if args.report:
        print("\n".join(report(folder)))
        return 0
    if not args.video or not args.video.is_file():
        print("Give the fight's video with --video (drag both onto ai-strike-key.bat).")
        return 2

    from tools import benchmark_dense_strikes as bench

    ruleset = bench._fight_ruleset(folder)
    events = bench.counted_events(bench.replay(folder / "track.jsonl.gz"), ruleset)
    with gzip.open(folder / "track.jsonl.gz", "rt", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    times = [float(r["time_seconds"]) for r in records]
    span = (times[0], times[-1])
    if (folder / "strikes.json").exists() or (folder / bench.HUMAN_LABELS).exists():
        span = tuple(bench.load_truth(folder)["covered"])

    key = load_key(folder)
    if not key["moments"]:
        counted = [m for m in counted_moments(events) if span[0] <= m["t"] <= span[1]]
        quiet = quiet_moments(counted, span, int(round(len(counted) * args.quiet_share)))
        key = {"moments": sorted(counted + quiet, key=lambda m: m["t"]), "ruleset": ruleset}
    todo = [m for m in key["moments"] if not m.get("answer")]
    if args.export_pictures:
        return export_pictures(folder, args.video, todo, max(0, args.limit), records, times)
    todo = todo[: max(0, args.limit)]
    print(f"{folder.name}: {len(key['moments'])} moments "
          f"({sum(m['kind'] == 'counted' for m in key['moments'])} counted, "
          f"{sum(m['kind'] == 'quiet' for m in key['moments'])} quiet), {len(todo)} still to ask.")
    if not todo:
        print("\n".join(report(folder)))
        return 0

    name = provider()
    if args.dry_run:
        todo = todo[:3]
    elif name is None:
        print("No AI key found: set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env.")
        return 2
    elif name == "local":
        model = os.getenv("WARRIORIQ_STRIKE_KEY_MODEL", LOCAL_MODEL)
        print(f"Asking {model} on this PC about {len(todo)} moments. Free; nothing leaves the PC.")
    else:
        cost = len(todo) * DOLLARS_PER_MOMENT
        print(f"This sends {len(todo)} pictures of this fight to {name}, roughly ${cost:.2f}.")
        if not args.yes and input("Send them? Type y and press Enter: ").strip().lower() != "y":
            print("Nothing sent.")
            return 0

    print("Reading the video...", flush=True)
    wanted = [round(m["t"] + offset, 3) for m in todo for offset in FRAME_OFFSETS]
    frames = read_frames(args.video, wanted)
    sport = SPORT_WORDS.get(str(ruleset or "").upper(), "kickboxing")
    key["provider"] = name
    for number, moment in enumerate(todo, 1):
        stamps = [round(moment["t"] + offset, 3) for offset in FRAME_OFFSETS]
        if any(frames.get(s) is None for s in stamps):
            moment["answer"] = None
            continue
        image = moment_picture([frames[s] for s in stamps], [_record_at(records, times, s) for s in stamps])
        if args.dry_run:
            path = folder / f"ai_key_preview_{number}.jpg"
            path.write_bytes(image)
            print(f"  wrote {path}")
            continue
        try:
            moment["answer"] = ask(name, image, sport)
        except Exception as exc:  # noqa: BLE001 - keep what was paid for; report and stop
            save_key(folder, key)
            print(f"Stopped at moment {number}: {type(exc).__name__}: {exc}")
            if name == "local":
                print("Is Ollama running? Start it from the Start menu, then run this again.")
            print("Answers so far are saved; run it again to carry on.")
            return 1
        save_key(folder, key)
        answer = moment["answer"]
        print(f"  {number}/{len(todo)}  {moment['t']:7.2f} s  {moment['kind']:7}  "
              f"A {answer['A']['threw']:7} B {answer['B']['threw']:7}", flush=True)
    if args.dry_run:
        print("Dry run: nothing was sent. Look at the pictures above.")
        return 0
    print()
    print("\n".join(report(folder)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
