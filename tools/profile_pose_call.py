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


def video_frames(path: Path):
    """Frames one at a time: 600 4K frames held at once would be ~15 GB."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame
    finally:
        capture.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", help="video to read (default: newest in the uploads folder)")
    parser.add_argument("--frames", type=int, default=600, help="frames to time after warm-up (default 600)")
    parser.add_argument("--imgsz", type=int, default=0, help="pose image size (default: the analysis default)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "logs" / "pose-call-profile.txt"))
    args = parser.parse_args(argv)

    from core.config import SETTINGS, UPLOADS

    video = Path(args.video) if args.video else newest_video(UPLOADS)
    if video is None or not video.is_file():
        print("No video found. Drag a fight video onto profile-pose-call.bat, or run:")
        print("    python tools/profile_pose_call.py <video>")
        return 2

    import torch

    from core.analyzer import get_pose_tracker

    tracker = get_pose_tracker()
    tracker.reset_tracking()
    size = int(args.imgsz or SETTINGS.default_imgsz)
    profiler = cProfile.Profile()
    timed = 0
    wall = 0.0
    shape = None
    for index, frame in enumerate(video_frames(video)):
        if index >= WARMUP_FRAMES + max(1, args.frames):
            break
        shape = frame.shape
        if index == WARMUP_FRAMES:
            tracker.timing = {key: 0.0 for key in tracker.timing}   # the keys the tracker adds to with +=
        if index < WARMUP_FRAMES:
            tracker.track(frame, imgsz=size)
            continue
        started = time.perf_counter()
        profiler.enable()
        tracker.track(frame, imgsz=size)
        profiler.disable()
        wall += time.perf_counter() - started
        timed += 1
    if not timed:
        print(f"{video.name}: only {WARMUP_FRAMES} frames or fewer could be read.")
        return 2

    lines = [
        f"video: {video.name}  {shape[1]}x{shape[0]}  frames timed: {timed}  image size: {size}",
        f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
        f"  model: {getattr(tracker, 'model_path', '?')}",
        f"wall time per frame (with profiler on): {1000 * wall / timed:.1f} ms",
        "",
        "Per frame, as the speed page splits it (ms):",
    ]
    for key, seconds in sorted(tracker.timing.items(), key=lambda item: -item[1]):
        lines.append(f"  {key:<28}{1000 * seconds / timed:8.2f}")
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
