"""Re-read a marked fight's poses from a close crop of the two fighters (2026-12-12).

The owner's marked fight credits about half its strikes to the wrong fighter.
The review images (tools/review_strike_attribution.py) show why: when the two
fighters touch, the defender's wrist or ankle point lands on the attacker's
incoming glove or foot. The video is large - boxes reach 2,300 px across - and
the pose model reads each whole frame shrunk to its input size, so a fighter
about 430 px tall reaches it about 110 px tall and a glove is a few pixels.

This tests whether more pixels fix that, without changing the analysis. For
every frame of the existing track where both fighters were seen, it runs the
same pose model on a crop around the two of them, maps the skeletons back to
the full frame, and gives each fighter the detection that overlaps their
tracked box best. Who is A and who is B stays exactly as tracked; only the
skeletons are re-read. The joint gate the analysis uses (core/pose_smoothing.py)
is applied to the result, as in a real run.

    python tools/zoom_repose_marked_fight.py dataset/public/own_fights/2ec6d55ac83f_1_s2 --video "C:/path/fight.mp4"
    python tools/zoom_repose_marked_fight.py <fight folder> --video <file> --mode full
    python tools/benchmark_dense_strikes.py
    python tools/diagnose_strike_marks.py

--mode full is the control: the same code on the whole frame, so any
difference between <fight>_zoom and <fight>_full is the crop alone. Both write
a sibling folder with the new track and the same marks.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
# Room around the two fighters, as a share of the taller one's height, so a
# kick or a straight arm reaching out of both boxes stays inside the crop.
MARGIN = 0.35
# A detection has to overlap a fighter's tracked box at least this much to
# replace their skeleton; otherwise the tracked one is kept for that frame.
MIN_IOU = 0.3


def crop_region(a_box, b_box, width: int, height: int, margin: float = MARGIN) -> tuple[int, int, int, int]:
    """The area around both fighters plus a margin, inside the frame."""
    x1, y1 = min(a_box[0], b_box[0]), min(a_box[1], b_box[1])
    x2, y2 = max(a_box[2], b_box[2]), max(a_box[3], b_box[3])
    pad = margin * max(a_box[3] - a_box[1], b_box[3] - b_box[1])
    return (max(0, int(x1 - pad)), max(0, int(y1 - pad)),
            min(int(width), int(x2 + pad + 1)), min(int(height), int(y2 + pad + 1)))


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def assign(detections: list[dict], a_box, b_box, min_iou: float = MIN_IOU) -> tuple[dict | None, dict | None]:
    """Each fighter's best-overlapping detection, never the same one for both."""
    best, best_total = (None, None), 0.0
    options = [None, *range(len(detections))]
    for i in options:
        for j in options:
            if i is not None and i == j:
                continue
            ia = iou(detections[i]["box"], a_box) if i is not None else 0.0
            jb = iou(detections[j]["box"], b_box) if j is not None else 0.0
            if (i is not None and ia < min_iou) or (j is not None and jb < min_iou):
                continue
            if ia + jb > best_total:
                best_total = ia + jb
                best = (detections[i] if i is not None else None, detections[j] if j is not None else None)
    return best


class TimeMatcher:
    """Which track record, if any, a decoded frame belongs to, by timestamp.

    Fed every frame's time in order; answers a record once, for the first frame
    within half a frame of its time, and skips records the file has no frame for.
    """

    def __init__(self, record_times: list[float], tolerance: float):
        self.order = sorted(range(len(record_times)), key=lambda n: record_times[n])
        self.times, self.tolerance, self.position = record_times, tolerance, 0

    @property
    def done(self) -> bool:
        return self.position >= len(self.order)

    def take(self, seconds: float) -> int | None:
        while not self.done and self.times[self.order[self.position]] < seconds - self.tolerance:
            self.position += 1
        if self.done or seconds < self.times[self.order[self.position]] - self.tolerance:
            return None
        self.position += 1
        return self.order[self.position - 1]


def rewrite(record: dict, new_a: dict | None, new_b: dict | None) -> dict:
    """The record with re-read skeletons in place; boxes, names and ids as tracked."""
    record = json.loads(json.dumps(record))
    for side, new in (("A", new_a), ("B", new_b)):
        observation = record[f"fighter_{side}"].get("observation")
        if observation and new:
            observation["keypoints"] = new["keypoints"]
            observation["keypoint_conf"] = new["keypoint_conf"]
    return record


def gate(records: list[dict]) -> int:
    """The analysis's joint gate over the rewritten track, in order. Returns joints held."""
    from core.pose_smoothing import JointGate
    import numpy as np

    joint_gate = JointGate()
    for record in records:
        for side in ("A", "B"):
            observation = record[f"fighter_{side}"].get("observation")
            if not observation or not observation.get("keypoints"):
                joint_gate.apply(side, record["time_seconds"], None)
                continue
            view = SimpleNamespace(keypoints=np.asarray(observation["keypoints"], dtype=np.float32),
                                   box=observation["box"], pose_signature=None)
            joint_gate.apply(side, record["time_seconds"], view)
            observation["keypoints"] = [[float(x), float(y)] for x, y in np.asarray(view.keypoints)[:, :2]]
    return joint_gate.gated_joints


def _detections(result, offset_x: int, offset_y: int) -> list[dict]:
    if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    points = result.keypoints.xy.cpu().numpy()
    conf = result.keypoints.conf
    conf = conf.cpu().numpy() if conf is not None else None
    out = []
    for n, box in enumerate(boxes):
        out.append({
            "box": [float(box[0] + offset_x), float(box[1] + offset_y), float(box[2] + offset_x), float(box[3] + offset_y)],
            "keypoints": [[float(x + offset_x), float(y + offset_y)] for x, y in points[n]],
            "keypoint_conf": [float(c) for c in conf[n]] if conf is not None else [1.0] * len(points[n]),
        })
    return out


def _model_path() -> str:
    from core.config import MODELS, SETTINGS

    for candidate in (Path(SETTINGS.pose_model_pt), ROOT / SETTINGS.pose_model_pt, MODELS / Path(SETTINGS.pose_model_pt).name):
        if candidate.is_file():
            return str(candidate)
    return SETTINGS.pose_model_pt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("fight", type=Path, help="the marked fight's folder (track.jsonl.gz, strikes.json, source.json)")
    parser.add_argument("--video", type=Path, required=True, help="the fight's original video file")
    parser.add_argument("--mode", choices=("zoom", "full"), default="zoom",
                        help="zoom: crop around both fighters (default); full: the whole frame, as a control")
    parser.add_argument("--imgsz", type=int, default=640, help="the pose model's input size (default 640)")
    args = parser.parse_args(argv)
    fight, video = args.fight.resolve(), args.video.resolve()
    if not video.is_file():
        print(f"Video not found: {video}")
        return 1
    track = fight / "track.jsonl.gz"
    if not track.is_file():
        print(f"No track.jsonl.gz in {fight}")
        return 1

    sys.path.insert(0, str(ROOT))
    import cv2
    import torch
    from ultralytics import YOLO
    from core.config import SETTINGS

    with gzip.open(track, "rt", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    model = YOLO(_model_path(), task="pose")
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Re-reading {len(records)} frames of {video.name} ({args.mode}, imgsz {args.imgsz}, "
          f"{'GPU' if device == 0 else 'CPU'})...", flush=True)

    # Frames are found by time, not number. The analysis jumps to its start by
    # frame number and counts from there, and on a variable-frame-rate phone
    # video that jump lands elsewhere, so its source_frame drifts from the
    # file's real frame numbers. Its time_seconds is the decoded frame's own
    # timestamp and is exact.
    out_records, replaced, both_seen, offsets = list(records), {"A": 0, "B": 0}, 0, []
    matcher = TimeMatcher([r["time_seconds"] for r in records], 0.5 / fps)
    while not matcher.done and capture.grab():
        seconds = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        n = matcher.take(seconds)
        if n is None:
            continue
        record = records[n]
        a_box = (record["fighter_A"].get("observation") or {}).get("box")
        b_box = (record["fighter_B"].get("observation") or {}).get("box")
        if not (a_box and b_box):
            continue
        both_seen += 1
        offsets.append(abs(seconds - record["time_seconds"]))
        ok, frame = capture.retrieve()
        if not ok:
            continue
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = crop_region(a_box, b_box, width, height) if args.mode == "zoom" else (0, 0, width, height)
        result = model.predict(frame[y1:y2, x1:x2], device=device, imgsz=args.imgsz,
                               conf=SETTINGS.detection_conf, classes=[0], verbose=False)[0]
        new_a, new_b = assign(_detections(result, x1, y1), a_box, b_box)
        replaced["A"] += new_a is not None
        replaced["B"] += new_b is not None
        out_records[n] = rewrite(record, new_a, new_b)
        if both_seen % 200 == 0:
            print(f"  {both_seen} frames re-read ({record['time_seconds']:.0f} s)", flush=True)
    capture.release()
    held = gate(out_records)

    out = fight.parent / f"{fight.name}_{args.mode}"
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "track.jsonl.gz", "wt", encoding="utf-8") as handle:
        for record in out_records:
            handle.write(json.dumps(record) + "\n")
    for file in ("strikes.json", "strikes.human.json"):
        if (fight / file).exists():
            shutil.copyfile(fight / file, out / file)
    source = json.loads((fight / "source.json").read_text(encoding="utf-8")) if (fight / "source.json").exists() else {}
    (out / "source.json").write_text(json.dumps({**source, "reposed_from": fight.name, "pose_mode": args.mode,
                                                 "imgsz": args.imgsz, "video_file": video.name}, indent=1),
                                     encoding="utf-8")
    print(f"Wrote {out} - both fighters seen in {both_seen} frames; new skeleton for A in {replaced['A']}, "
          f"B in {replaced['B']}; joint gate held {held} joints. Now run tools/benchmark_dense_strikes.py.")
    if offsets:
        worst = sorted(offsets)[int(0.99 * (len(offsets) - 1))]
        print(f"Frames matched to the track's times within {worst * 1000:.0f} ms (99% of them).")
        if worst > matcher.tolerance:
            print("Warning: frames did not line up with the track's times. Is this the same video?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
