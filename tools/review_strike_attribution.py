"""Draw the strikes given to the wrong fighter, so a person can see why (2026-12-12).

On the owner's marked fight, a strike the report counted at the moment a
person marked one lands on the right fighter about half the time - no better
than a coin flip (tools/diagnose_strike_marks.py). The pose data alone cannot
say why: the counted fighter's limb does travel toward the opponent. It is
either the pose model joining an arm to the wrong body at close range, both
fighters throwing, or the A/B names flipping for a moment. Only the picture
tells them apart.

For every counted strike with no mark of its own fighter nearby but a mark of
the other fighter, this draws the strike's start and peak frames side by side
from the original video: A's skeleton in blue, B's in red, the counted limb
circled, and the nearby marks written underneath. Ten strikes per image:

    python tools/review_strike_attribution.py dataset/public/own_fights/2ec6d55ac83f_1 --video "C:/path/fight.mp4"
    python tools/review_strike_attribution.py <fight folder> --video <file> --kind none     strikes with no mark at all

Images are written into the fight's folder (attribution_review_1.jpg, ...),
which stays out of Git with the rest of dataset/public/. Read-only otherwise.
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MATCH_SECONDS = 0.35
LIMB_POINT = {"left_hand": 9, "right_hand": 10, "left_leg": 15, "right_leg": 16, "left_knee": 13, "right_knee": 14}
EDGES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (0, 5), (0, 6))
COLOUR = {"A": (255, 150, 60), "B": (70, 70, 255)}       # BGR: blue for A, red for B
TILE_H, PER_PAGE = 360, 10


def classify(events: list, marks: list, window: float = MATCH_SECONDS) -> list[tuple[str, object, list]]:
    """Each counted strike as right (a mark of its fighter nearby), wrong (only the other's), or none."""
    out = []
    for event in events:
        t = float(event.peak_time)
        near = [m for m in marks if abs(m["t"] - t) <= window]
        kind = "right" if any(m["fighter"] == event.fighter for m in near) else ("wrong" if near else "none")
        out.append((kind, event, [m for m in marks if abs(m["t"] - t) <= 1.0]))
    return out


def _record(records: list, frames: list, frame: int) -> dict:
    i = min(max(bisect.bisect_left(frames, frame), 0), len(records) - 1)
    if i > 0 and abs(frames[i - 1] - frame) < abs(frames[i] - frame):
        i -= 1
    return records[i]


def _tile(capture, record: dict, event, label: str):
    import cv2
    import numpy as np

    capture.set(cv2.CAP_PROP_POS_MSEC, float(record["time_seconds"]) * 1000.0)
    ok, frame = capture.read()
    if not ok:
        return np.zeros((TILE_H, TILE_H, 3), np.uint8)
    boxes = []
    for side in ("A", "B"):
        observation = record[f"fighter_{side}"].get("observation") or {}
        points, box = observation.get("keypoints"), observation.get("box")
        if box:
            boxes.append(box)
        if not points:
            continue
        pts = [(int(x), int(y)) for x, y in points]
        for a, b in EDGES:
            cv2.line(frame, pts[a], pts[b], COLOUR[side], 3, cv2.LINE_AA)
        cv2.putText(frame, side, (pts[0][0] - 10, pts[0][1] - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOUR[side], 3)
        if side == event.fighter and event.limb in LIMB_POINT:
            cv2.circle(frame, pts[LIMB_POINT[event.limb]], 22, (0, 255, 255), 3, cv2.LINE_AA)
    height, width = frame.shape[:2]
    if boxes:
        x1 = max(0, int(min(b[0] for b in boxes)) - 60)
        y1 = max(0, int(min(b[1] for b in boxes)) - 60)
        x2 = min(width, int(max(b[2] for b in boxes)) + 60)
        y2 = min(height, int(max(b[3] for b in boxes)) + 60)
        frame = frame[y1:y2, x1:x2]
    scale = TILE_H / frame.shape[0]
    frame = cv2.resize(frame, (max(1, int(frame.shape[1] * scale)), TILE_H))
    cv2.putText(frame, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("fight", type=Path)
    parser.add_argument("--video", type=Path, required=True, help="the fight's original video file")
    parser.add_argument("--kind", choices=("wrong", "none", "right"), default="wrong")
    args = parser.parse_args(argv)
    if not args.video.is_file():
        print(f"Video not found: {args.video}")
        return 1

    import cv2
    import numpy as np

    from tools import benchmark_dense_strikes as bench

    fight = args.fight
    truth = bench.load_truth(fight)
    events = bench.counted_events(bench.replay(fight / "track.jsonl.gz"), bench._fight_ruleset(fight))
    with gzip.open(fight / "track.jsonl.gz", "rt", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    frames = [r["source_frame"] for r in records]
    chosen = [(e, near) for kind, e, near in classify(events, truth["strikes"]) if kind == args.kind]
    if not chosen:
        print(f"No {args.kind} strikes in {fight.name}.")
        return 0
    capture = cv2.VideoCapture(str(args.video))
    rows = []
    for number, (event, near) in enumerate(chosen, 1):
        t = float(event.peak_time)
        start = _tile(capture, _record(records, frames, event.start_frame), event, f"#{number} start")
        peak = _tile(capture, _record(records, frames, event.peak_frame), event, f"#{number} peak")
        marks = ", ".join(f"{m['fighter']} {m['family']} {m['t'] - t:+.2f}s" for m in near) or "none"
        pair = np.hstack([start, np.zeros((TILE_H, 10, 3), np.uint8), peak])
        caption = np.zeros((64, max(pair.shape[1], 900), 3), np.uint8)
        cv2.putText(caption, f"#{number}  {int(t // 60)}:{t % 60:04.1f}  counted {event.fighter} {event.family} ({event.limb})",
                    (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(caption, f"your marks within 1 s: {marks}", (8, 54), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (200, 200, 200), 1, cv2.LINE_AA)
        pair = np.hstack([pair, np.zeros((TILE_H, caption.shape[1] - pair.shape[1], 3), np.uint8)])
        rows.append(np.vstack([caption, pair]))
        print(f"  #{number} {t:7.2f} s  counted {event.fighter} {event.family:5}  marks: {marks}", flush=True)
    capture.release()
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.zeros((r.shape[0], width - r.shape[1], 3), np.uint8)]) for r in rows]
    written = []
    for page in range(0, len(rows), PER_PAGE):
        path = fight / f"attribution_review_{page // PER_PAGE + 1}.jpg"
        cv2.imwrite(str(path), np.vstack(rows[page:page + PER_PAGE]), [cv2.IMWRITE_JPEG_QUALITY, 82])
        written.append(path)
    print("Wrote " + ", ".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
