"""Where the pose call's own time goes, frame by frame, on the analysis PC (2026-12-14).

The admin speed page shows about 11 ms a frame of "pose call overhead": time
inside the Ultralytics tracking call that is neither preprocess, the model,
postprocess nor the tracker (core/pose_tracker.py, PoseTracker.track). Before
anything is changed to cut it, this finds out what it is.

It runs the same pose tracker a worker uses over the first frames of one
video, under Python's profiler, and writes the functions that took the time:

    python tools/profile_pose_call.py                    newest video in the uploads folder
    python tools/profile_pose_call.py fight.mp4          a chosen video
    python tools/profile_pose_call.py fight.mp4 --frames 900

Results: logs/pose-call-profile.txt. Nothing is analysed or saved anywhere
else, and no report changes. It only measures.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
WARMUP_FRAMES = 30


def newest_video(folder: Path) -> Path | None:
    """The most recently written video under the uploads folder."""
    if not folder.is_dir():
        return None
    videos = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES]
    return max(videos, key=lambda p: p.stat().st_mtime, default=None)


def read_frames(path: Path, count: int) -> list:
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while len(frames) < count:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", help="video to read (default: newest in the uploads folder)")
    parser.add_argument("--frames", type=int, default=600, help="frames to time after warm-up (default 600)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "logs" / "pose-call-profile.txt"))
    args = parser.parse_args(argv)

    from core.config import SETTINGS, UPLOADS

    video = Path(args.video) if args.video else newest_video(UPLOADS)
    if video is None or not video.is_file():
        print(f"No video found. Give one: python tools/profile_pose_call.py <video>  (looked in {UPLOADS})")
        return 2
    frames = read_frames(video, WARMUP_FRAMES + max(1, args.frames))
    if len(frames) <= WARMUP_FRAMES:
        print(f"{video.name}: only {len(frames)} frames could be read.")
        return 2

    import torch

    from core.analyzer import get_pose_tracker

    tracker = get_pose_tracker()
    tracker.reset_tracking()
    size = int(SETTINGS.default_imgsz)
    for index, frame in enumerate(frames[:WARMUP_FRAMES]):
        tracker.track(frame, imgsz=size)
    tracker.timing = {key: 0.0 for key in tracker.timing}   # the keys the tracker adds to with +=
    timed = frames[WARMUP_FRAMES:]

    profiler = cProfile.Profile()
    started = time.perf_counter()
    profiler.enable()
    for frame in timed:
        tracker.track(frame, imgsz=size)
    profiler.disable()
    wall = time.perf_counter() - started

    lines = [
        f"video: {video.name}  frames timed: {len(timed)}  image size: {size}",
        f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
        f"  model: {getattr(tracker, 'model_path', '?')}",
        f"wall time per frame (with profiler on): {1000 * wall / len(timed):.1f} ms",
        "",
        "Per frame, as the speed page splits it (ms):",
    ]
    for key, seconds in sorted(tracker.timing.items(), key=lambda item: -item[1]):
        lines.append(f"  {key:<28}{1000 * seconds / len(timed):8.2f}")
    for order in ("tottime", "cumulative"):
        buffer = io.StringIO()
        stats = pstats.Stats(profiler, stream=buffer)
        stats.sort_stats(order).print_stats(45)
        lines += ["", f"===== functions by {order} =====", buffer.getvalue()]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6 + len(tracker.timing)]))
    print(f"\nFull profile written to {out}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    raise SystemExit(main())
