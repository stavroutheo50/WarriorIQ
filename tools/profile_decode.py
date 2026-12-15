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
    pictures differ is only a candidate, to be checked on whole fights;
  * what kind of difference it is (2026-12-15: 5.9 of 255 on every frame,
    60% of pixels off by more than 8, on the owner's PC): a frame out of
    step, whole-picture colour (brightness range or colour matrix), or fine
    detail - and how much is left after the best fixed colour correction.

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
# Held in memory as pairs: 30 frames of a 2532x1170 video is about 0.5 GB.
DIAGNOSE_FRAMES = 30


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


def _frames(capture, skip: int = 0):
    """Pictures from an open capture, after dropping the first `skip`."""
    for _ in range(skip):
        if not capture.grab():
            return
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            return
        yield frame


def best_offset(cpu_frames: list, gpu_frames: list, reach: int = 2) -> int:
    """How many frames the graphics card's pictures run ahead (+) or behind (-).

    A decoder that drops or repeats a frame at the start would show up as a
    large, steady difference that no colour correction removes."""
    import numpy as np

    def cost(offset: int) -> float:
        pairs = [(cpu_frames[i + offset], gpu_frames[i]) for i in range(len(gpu_frames))
                 if 0 <= i + offset < len(cpu_frames)]
        return float(np.mean([np.abs(a.astype(np.int16) - b.astype(np.int16)).mean() for a, b in pairs]))

    return min(range(-reach, reach + 1), key=cost)


def explain_difference(cpu_frames, gpu_frames, samples_per_frame: int = 20000) -> dict:
    """What kind of difference it is, and whether a fixed colour correction removes it.

    Pictures decoded the same way but turned into colours with a different
    brightness range or colour matrix differ by the same affine map on every
    pixel: gpu = M x cpu + c. That is fitted on sampled pixels, then applied
    to every pixel, and what is left over is reported. If almost nothing is
    left, the graphics card's pictures can be corrected to match. The left-over
    on blurred pictures separates fine detail (edges, colour sharpening) from
    whole-picture colour.
    """
    import cv2
    import numpy as np

    rng = np.random.default_rng(0)
    pairs = []
    for a, b in zip(cpu_frames, gpu_frames):
        if a.shape != b.shape:
            return {"error": "the two decoders give pictures of different sizes"}
        pairs.append((a, b))
    if not pairs:
        return {"error": "no frames compared"}

    xs, ys, signed = [], [], []
    for a, b in pairs:
        flat_a, flat_b = a.reshape(-1, 3), b.reshape(-1, 3)
        pick = rng.integers(0, flat_a.shape[0], size=min(samples_per_frame, flat_a.shape[0]))
        xs.append(flat_a[pick].astype(np.float64))
        ys.append(flat_b[pick].astype(np.float64))
        signed.append((b.astype(np.float64) - a.astype(np.float64)).reshape(-1, 3).mean(axis=0))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    design = np.hstack([x, np.ones((x.shape[0], 1))])
    fit, *_ = np.linalg.lstsq(design, y, rcond=None)   # 4x3: three colour weights and an offset

    raw, corrected, corrected_big, blurred_raw, blurred_corrected = [], [], [], [], []
    for a, b in pairs:
        fa = a.reshape(-1, 3).astype(np.float32)
        mapped = (fa @ fit[:3].astype(np.float32) + fit[3].astype(np.float32))
        mapped = np.clip(np.rint(mapped), 0, 255).astype(np.uint8).reshape(a.shape)
        delta = np.abs(b.astype(np.int16) - a.astype(np.int16))
        fixed = np.abs(b.astype(np.int16) - mapped.astype(np.int16))
        raw.append(float(delta.mean()))
        corrected.append(float(fixed.mean()))
        corrected_big.append(float((fixed.max(axis=2) > 8).mean()))
        blur_a = cv2.GaussianBlur(a, (9, 9), 0).astype(np.int16)
        blur_b = cv2.GaussianBlur(b, (9, 9), 0).astype(np.int16)
        blur_m = cv2.GaussianBlur(mapped, (9, 9), 0).astype(np.int16)
        blurred_raw.append(float(np.abs(blur_b - blur_a).mean()))
        blurred_corrected.append(float(np.abs(blur_b - blur_m).mean()))
    n = len(pairs)
    channel_shift = np.mean(signed, axis=0)
    return {
        "frames": n,
        "raw": sum(raw) / n,
        "shift_bgr": [float(v) for v in channel_shift],
        "corrected": sum(corrected) / n,
        "corrected_share_off_by_more_than_8": sum(corrected_big) / n,
        "blurred_raw": sum(blurred_raw) / n,
        "blurred_corrected": sum(blurred_corrected) / n,
        "fit": [[round(float(v), 4) for v in row] for row in fit],
    }


def diagnose(path: Path, frames: int) -> dict:
    """Open both decoders, line their frames up, and explain the difference."""
    cpu, _ = open_video(path, False)
    gpu, on = open_video(path, True)
    if cpu is None or gpu is None:
        if cpu is not None:
            cpu.release()
        return {"error": on}
    try:
        head = 8
        cpu_head = [f for _, f in zip(range(head), _frames(cpu))]
        gpu_head = [f for _, f in zip(range(head), _frames(gpu))]
    finally:
        cpu.release()
        gpu.release()
    if len(cpu_head) < head or len(gpu_head) < head:
        return {"error": "video too short to compare"}
    if cpu_head[0].shape != gpu_head[0].shape:
        return {"error": "the two decoders give pictures of different sizes"}
    offset = best_offset(cpu_head, gpu_head)
    cpu, _ = open_video(path, False)
    gpu, _ = open_video(path, True)
    try:
        cpu_iter = _frames(cpu, skip=max(0, offset))
        gpu_iter = _frames(gpu, skip=max(0, -offset))
        result = explain_difference(
            (f for _, f in zip(range(frames), cpu_iter)), (f for _, f in zip(range(frames), gpu_iter)))
    finally:
        cpu.release()
        gpu.release()
    result["offset"] = offset
    return result


def diagnosis_lines(result: dict) -> list[str]:
    if "error" in result:
        return [f"Colour check: not run - {result['error']}"]
    b, g, r = result["shift_bgr"]
    return [
        f"Colour check over {result['frames']} frames"
        + ("" if result["offset"] == 0 else f" (graphics card frames lined up {result['offset']:+d})") + ":",
        f"  difference as decoded        {result['raw']:.2f} of 255   (blurred {result['blurred_raw']:.2f})",
        f"  average shift blue/green/red {b:+.2f} / {g:+.2f} / {r:+.2f}",
        f"  after a fixed colour fix     {result['corrected']:.2f} of 255   (blurred {result['blurred_corrected']:.2f}), "
        f"{100 * result['corrected_share_off_by_more_than_8']:.2f}% of pixels still off by more than 8",
        f"  colour fix: {result['fit']}",
    ]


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
    print("Timing... (about two minutes)")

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
    if "error" not in comparison:
        print("Checking whether a colour fix makes them match...")
        diagnosis = diagnosis_lines(diagnose(path, DIAGNOSE_FRAMES))
        lines += [""] + diagnosis
        print("\n".join(diagnosis))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
