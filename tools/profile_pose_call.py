"""Where the pose call's own time goes, frame by frame, on the analysis PC (2026-12-14).

The admin speed page shows about 11 ms a frame of "pose call overhead": time
inside the Ultralytics tracking call that is neither preprocess, the model,
postprocess nor the tracker (core/pose_tracker.py, PoseTracker.track). Before
anything is changed to cut it, this finds out what it is.

It runs the same pose tracker a worker uses over the first frames of one
video, under Python's profiler, at the video's own size and again with the
frames enlarged to full HD and 4K (the first PC run used a 480x220 clip, and
the steps around the model grow with the frame), and writes a table per step
plus the functions that took the time:

    python tools/profile_pose_call.py                    newest video in the uploads folder
    python tools/profile_pose_call.py fight.mp4          a chosen video
    python tools/profile_pose_call.py fight.mp4 --frames 600

The last two columns run the joint model after each pose call, as the
analysis does: once as production runs ONNX Runtime (idle threads spinning),
once with spinning off.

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
SIZES = [("full HD", (1920, 1080)), ("4K", (3840, 2160))]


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


def joint_refiner(spinning: bool):
    """The worker's joint model (core/rtm_pose.py), with ONNX Runtime's idle
    threads spinning (its default, and production's) or sleeping.

    A spinning thread pool keeps CPU cores busy for a while after every call,
    which can slow every other CPU step of the frame. Rebuilding the session
    with spinning off changes when threads wait, never what the model computes.
    Returns None where the joint model is not available.
    """
    from core import rtm_pose

    refiner = rtm_pose._get()
    if refiner is None or getattr(refiner, "model", None) is None:
        return None
    import onnxruntime as ort
    from rtmlib.tools.file import download_checkpoint

    from core.config import SETTINGS

    path = SETTINGS.rtm_pose_model
    if not os.path.exists(path):
        path = download_checkpoint(path)
    options = ort.SessionOptions()
    if not spinning:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    providers = refiner.model.session.get_providers()
    refiner.model.session = ort.InferenceSession(path, sess_options=options, providers=providers)
    return rtm_pose.refine


def two_biggest(people):
    """The two largest people, as the analysis refines the two fighters."""
    def area(person):
        x1, y1, x2, y2 = (float(v) for v in person.box[:4])
        return (x2 - x1) * (y2 - y1)
    return sorted((p for p in people if p.box is not None), key=area, reverse=True)[:2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", help="video to read (default: newest in the uploads folder)")
    parser.add_argument("--frames", type=int, default=300, help="frames to time per size, after warm-up (default 300)")
    parser.add_argument("--imgsz", type=int, default=0, help="pose image size (default: the analysis default)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "logs" / "pose-call-profile.txt"))
    args = parser.parse_args(argv)

    from core.config import SETTINGS, UPLOADS

    video = Path(args.video) if args.video else newest_video(UPLOADS)
    if video is None or not video.is_file():
        print("No video found. Drag a fight video onto profile-pose-call.bat, or run:")
        print("    python tools/profile_pose_call.py <video>")
        return 2

    import cv2
    import torch

    from core.analyzer import get_pose_tracker

    tracker = get_pose_tracker()
    size = int(args.imgsz or SETTINGS.default_imgsz)
    # The video as it is, then the same frames enlarged to full HD and 4K: the
    # first PC run used a 480x220 clip, and real fights are far bigger. The
    # resize is outside the timed call.
    runs = [("as filmed", None, None)] + [(label, dims, None) for label, dims in SIZES]
    # Then as filmed again with the joint model after every pose call, as the
    # analysis does: first as production runs it, then with spinning off.
    runs += [("+joints", None, True), ("+joints nospin", None, False)]
    results = []
    for label, dims, spinning in runs:
        refine = joint_refiner(spinning) if spinning is not None else None
        if spinning is not None and refine is None:
            print(f"{label}: the joint model is not available here, skipped")
            continue
        tracker.reset_tracking()
        profiler = cProfile.Profile()
        timed, wall, shape = 0, 0.0, None
        for index, frame in enumerate(video_frames(video)):
            if index >= WARMUP_FRAMES + max(1, args.frames):
                break
            if dims is not None:
                frame = cv2.resize(frame, dims, interpolation=cv2.INTER_LINEAR)
            shape = frame.shape
            if index == WARMUP_FRAMES:
                tracker.timing = {key: 0.0 for key in tracker.timing}   # the keys the tracker adds to with +=
                tracker._tracked_before = 0.0   # as core/analyzer.py does when it resets the timing
            if index < WARMUP_FRAMES:
                people = tracker.track(frame, imgsz=size)
                if refine is not None:
                    refine(frame, two_biggest(people))
                continue
            started = time.perf_counter()
            profiler.enable()
            people = tracker.track(frame, imgsz=size)
            if refine is not None:
                joints_started = time.perf_counter()
                refine(frame, two_biggest(people))
                tracker.timing["joint_refinement"] = (tracker.timing.get("joint_refinement", 0.0)
                                                      + time.perf_counter() - joints_started)
            profiler.disable()
            wall += time.perf_counter() - started
            timed += 1
        if not timed:
            print(f"{video.name}: only {WARMUP_FRAMES} frames or fewer could be read.")
            return 2
        results.append((label, shape, timed, wall, dict(tracker.timing), profiler))

    keys = sorted({key for result in results for key in result[4]}, key=lambda key: -results[-1][4].get(key, 0.0))
    header = f"  {'ms per frame':<24}" + "".join(f"{label:>16}" for label, *_ in results)
    lines = [
        f"video: {video.name}  frames timed per size: {results[0][2]}  pose image size: {size}",
        f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
        f"  model: {getattr(tracker, 'model_path', '?')}",
        "",
        header,
        f"  {'frame size':<24}" + "".join(f"{f'{shape[1]}x{shape[0]}':>16}" for _, shape, *_ in results),
        f"  {'whole call (wall)':<24}" + "".join(f"{1000 * wall / timed:16.2f}" for _, _, timed, wall, *_ in results),
    ]
    for key in keys:
        lines.append(f"  {key:<24}" + "".join(f"{1000 * timing.get(key, 0.0) / timed:16.2f}"
                                              for _, _, timed, _, timing, _ in results))
    summary = list(lines)
    for label, shape, _, _, _, profiler in results:
        for order in ("tottime", "cumulative"):
            buffer = io.StringIO()
            pstats.Stats(profiler, stream=buffer).sort_stats(order).print_stats(30)
            lines += ["", f"===== {label} ({shape[1]}x{shape[0]}): functions by {order} =====", buffer.getvalue()]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nFull profile written to {out}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    raise SystemExit(main())
