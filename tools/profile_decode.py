"""How fast the analysis PC decodes one video, and whether the graphics card can do it faster (2026-12-14).

A 3 min 34 s fight (a 1170x2532 phone screen recording, shown sideways, at
about 31.7 fps) spent 60 ms a frame of its frame pass waiting for "reading
video". Each frame is about 3 million pixels, and the same video is decoded
by the frame pass and the SAM2 sweep at the same time, then again by the
backward pass. Before anything changes how videos are read, this measures it:

  * decoding on the processor, as the analysis does now;
  * decoding on the graphics card (OpenCV's hardware acceleration), if this
    machine's OpenCV can;
  * each of them with two decoders running at once, as in a real run;
  * how far the graphics card's pictures differ from the processor's, pixel
    by pixel. Tracking must not get worse, so a faster decoder whose
    pictures differ is only a candidate, to be checked on whole fights.

    python tools/profile_decode.py fight.mp4
    python tools/profile_decode.py fight.mp4 --frames 1800

Results: logs/decode-profile.txt. Nothing is analysed, saved or changed.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

COMPARE_FRAMES = 60


def fourcc_text(value: float) -> str:
    code = int(value)
    text = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return text if text.isprintable() and text.strip() else str(code)


def open_video(path: Path, hardware: bool):
    """A capture as the analysis opens one, or with hardware decoding asked for.

    Returns (capture, decoding_on) where decoding_on says what OpenCV really
    used: asking for the graphics card falls back to the processor quietly.
    """
    import cv2

    if hardware:
        if not hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):
            return None, "this OpenCV has no hardware decoding"
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
        if not capture.isOpened():
            return None, "could not open with hardware decoding"
        used = int(capture.get(cv2.CAP_PROP_HW_ACCELERATION) or 0)
        if used <= 0:
            capture.release()
            return None, "graphics card decoding not available for this video (OpenCV fell back)"
        names = {getattr(cv2, n, -1): n.replace("VIDEO_ACCELERATION_", "").lower()
                 for n in ("VIDEO_ACCELERATION_D3D11", "VIDEO_ACCELERATION_VAAPI", "VIDEO_ACCELERATION_MFX")}
        return capture, f"graphics card ({names.get(used, used)})"
    capture = cv2.VideoCapture(str(path))
    return (capture, "processor") if capture.isOpened() else (None, "could not open")


def time_decoding(path: Path, hardware: bool, frames: int, convert_every: int) -> dict:
    """ms per frame to decode `frames` frames, converting one in `convert_every`
    to a picture - the frame pass converts only the frames it analyses."""
    capture, decoding_on = open_video(path, hardware)
    if capture is None:
        return {"error": decoding_on}
    try:
        decoded = 0
        started = time.perf_counter()
        while decoded < frames:
            if not capture.grab():
                break
            if decoded % convert_every == 0:
                ok, _ = capture.retrieve()
                if not ok:
                    break
            decoded += 1
        seconds = time.perf_counter() - started
    finally:
        capture.release()
    return {"on": decoding_on, "frames": decoded,
            "ms_per_frame": 1000.0 * seconds / max(1, decoded)}


def time_two_at_once(path: Path, hardware: bool, frames: int, convert_every: int) -> dict:
    """Two decoders at the same time, as the frame pass and the SAM2 sweep run."""
    results: list[dict] = [{}, {}]

    def run(slot: int) -> None:
        results[slot] = time_decoding(path, hardware, frames, convert_every)

    threads = [threading.Thread(target=run, args=(slot,)) for slot in range(2)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    if any("error" in result for result in results):
        return next(result for result in results if "error" in result)
    slowest = max(result["ms_per_frame"] for result in results)
    return {"on": results[0]["on"], "frames": results[0]["frames"],
            "ms_per_frame": slowest, "wall_seconds": wall}


def compare_pictures(path: Path, frames: int) -> dict:
    """How the graphics card's pictures differ from the processor's."""
    import numpy as np

    cpu, _ = open_video(path, False)
    gpu, on = open_video(path, True)
    if cpu is None or gpu is None:
        if cpu is not None:
            cpu.release()
        return {"error": on}
    try:
        diffs, big, compared, shapes_differ = [], [], 0, False
        for _ in range(frames):
            ok_a, a = cpu.read()
            ok_b, b = gpu.read()
            if not (ok_a and ok_b):
                break
            if a.shape != b.shape:
                shapes_differ = True
                break
            delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
            diffs.append(float(delta.mean()))
            big.append(float((delta.max(axis=2) > 8).mean()))
            compared += 1
    finally:
        cpu.release()
        gpu.release()
    if shapes_differ:
        return {"error": "the two decoders give pictures of different sizes"}
    if not compared:
        return {"error": "no frames compared"}
    return {"frames": compared, "mean_level_difference": sum(diffs) / compared,
            "worst_frame_difference": max(diffs),
            "share_pixels_off_by_more_than_8": sum(big) / compared}


def main(argv: list[str] | None = None) -> int:
    import cv2

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", help="the video to time (drag it onto profile-decode.bat)")
    parser.add_argument("--frames", type=int, default=900, help="frames to decode per test (default 900)")
    parser.add_argument("--convert-every", type=int, default=3,
                        help="convert one decoded frame in this many to a picture, like the frame pass (default 3)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "logs" / "decode-profile.txt"))
    args = parser.parse_args(argv)

    if not args.video:
        print("No video given. Drag a fight video onto profile-decode.bat.")
        return 2
    path = Path(args.video)
    if not path.is_file():
        print(f"No video at {path}")
        return 2

    probe = cv2.VideoCapture(str(path))
    width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(probe.get(cv2.CAP_PROP_FPS) or 0.0)
    codec = fourcc_text(probe.get(cv2.CAP_PROP_FOURCC))
    probe.release()

    lines = [f"Video: {path.name}  {width}x{height}  {fps:.2f} fps  codec {codec}",
             f"OpenCV {cv2.__version__}, {args.frames} frames per test, one in {args.convert_every} converted",
             ""]
    print(lines[0])
    print("Timing... (about a minute)")

    rows = []
    for label, hardware, two in (("processor, one decoder", False, False),
                                 ("processor, two at once", False, True),
                                 ("graphics card, one decoder", True, False),
                                 ("graphics card, two at once", True, True)):
        timer = time_two_at_once if two else time_decoding
        result = timer(path, hardware, args.frames, max(1, args.convert_every))
        if "error" in result:
            rows.append(f"{label:<28} -  {result['error']}")
        else:
            rows.append(f"{label:<28} {result['ms_per_frame']:6.1f} ms a frame   ({result['frames']} frames, {result['on']})")
        print(rows[-1])
    lines += ["Decoding speed (lower is faster):"] + rows + [""]

    comparison = compare_pictures(path, COMPARE_FRAMES)
    if "error" in comparison:
        lines.append(f"Pictures: not compared - {comparison['error']}")
    else:
        lines.append(
            f"Pictures, graphics card vs processor over {comparison['frames']} frames: "
            f"average difference {comparison['mean_level_difference']:.2f} of 255 "
            f"(worst frame {comparison['worst_frame_difference']:.2f}), "
            f"{100 * comparison['share_pixels_off_by_more_than_8']:.2f}% of pixels off by more than 8")
    print(lines[-1])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
