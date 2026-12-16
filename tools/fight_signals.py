"""Cut a fight's scoreboard strip and sound loudness into a small zip (2026-12-16).

Two tests of free strike evidence that need nobody to mark anything:

  * the broadcast scoreboard. WAKO streams show the judges' running scores;
    each time one changes, a judge credited a fighter with a scoring strike a
    moment earlier. This keeps a strip of the bottom of the picture (where the
    scoreboard is) every half second, so the changes can be read.
  * the sound. A glove or shin landing is a sharp knock. This keeps the
    loudness of the sound every 10 ms - overall and above about 2 kHz, where a
    knock stands out from voices - not the sound itself.

Both are compared with a person's marks on the same fight before anything is
built on them. Nothing here changes the analysis or a report.

Tested on the owner's marked Kick Light fight (2026-12-16): the sound barely
beats chance, but 11 of 12 judge clicks came within 3 s of a strike the person
marked for that same fighter. So the scoreboard is now also read on unmarked
broadcast fights: give just the video and the whole video is kept.

    python tools/fight_signals.py fight.mp4                     the whole video
    python tools/fight_signals.py <fight folder> fight.mp4      only the marked stretch
    python tools/fight_signals.py fight.mp4 --every 0.5 --strip 0.2,0.78,0.8,1.0

Writes logs/fight-signals-<fight>.zip: strips/<ms>.jpg (grey, the strip at
each sample), frames/<ms>.jpg (a few whole frames, smaller, to check where the
strip is), audio.npz (when the video has sound) and info.json. A marked fight's
folder (track.jsonl.gz and the marks) only supplies the stretch that was
marked; it is read, never changed. Without one the zip is named after the
video's folder and file name.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Where the scoreboard is, as fractions of the picture (left, top, right,
# bottom). Measured on the owner's Kick Light video (a 2532 x 1170 phone screen
# recording of the WAKO stream): the scoreboard sits about 970-1170 px down,
# 1150-1850 px across. Left generous on every side, since other streams differ.
STRIP = (0.2, 0.78, 0.8, 1.0)
STRIP_SCALE = 0.75           # digits stay readable; the zip stays small
STRIP_QUALITY = 75
WHOLE_FRAMES = 8             # spread over the stretch, to check the strip's place
WHOLE_WIDTH = 1280
AUDIO_RATE = 16000
AUDIO_WINDOW_SECONDS = 0.01


def strip_box(width: int, height: int, strip=STRIP) -> tuple[int, int, int, int]:
    left, top, right, bottom = strip
    return (int(round(left * width)), int(round(top * height)),
            int(round(right * width)), int(round(bottom * height)))


def sample_times(start: float, end: float, every: float) -> list[float]:
    """Times from start to end, `every` seconds apart, rounded to the millisecond."""
    if every <= 0 or end < start:
        return []
    count = int(np.floor((end - start) / every + 1e-9)) + 1
    return [round(start + i * every, 3) for i in range(count)]


def loudness(samples: np.ndarray, rate: int = AUDIO_RATE,
             window_seconds: float = AUDIO_WINDOW_SECONDS) -> tuple[np.ndarray, np.ndarray]:
    """Loudness per window: overall, and of the sound's first difference.

    The first difference is a plain high-pass filter (it doubles the level of
    sound near 8 kHz and removes it near zero), so a knock's sharp edge stands
    out from voices and crowd hum without any extra package.
    """
    samples = np.asarray(samples, dtype=np.float32)
    size = max(1, int(round(rate * window_seconds)))
    windows = len(samples) // size
    if windows == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    body = samples[: windows * size].reshape(windows, size)
    overall = np.sqrt(np.mean(body ** 2, axis=1))
    edges = np.diff(samples, prepend=samples[:1])[: windows * size].reshape(windows, size)
    sharp = np.sqrt(np.mean(edges ** 2, axis=1))
    return overall.astype(np.float32), sharp.astype(np.float32)


def read_audio(video: Path, rate: int = AUDIO_RATE) -> np.ndarray | None:
    """The video's sound as mono samples in [-1, 1], or None (no sound, or no ffmpeg)."""
    from core.video import _ffmpeg_exe

    ffmpeg = _ffmpeg_exe()
    if ffmpeg is None:
        return None
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1",
         "-ar", str(rate), "-f", "s16le", "-"],
        capture_output=True, check=False)
    if result.returncode != 0 or not result.stdout:
        return None
    return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768.0


def _jpeg(image, quality: int) -> bytes:
    import cv2

    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode a picture")
    return data.tobytes()


def video_name(video: Path) -> str:
    """A zip name for an unmarked video: its folder and file name, safe for any file system.

    The owner keeps fights as 1/<file>, 2/<file>, so the folder tells two
    videos with the same file name apart.
    """
    parts = [part for part in (video.parent.name, video.stem) if part]
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", "-".join(parts)).strip("_-")
    return name[:80] or "video"


def export(folder: Path | None, video: Path, out: Path, every: float = 0.5, strip=STRIP,
           with_audio: bool = True) -> dict:
    import cv2

    from tools import benchmark_dense_strikes as bench

    marked = folder is not None and ((folder / "strikes.json").exists() or (folder / bench.HUMAN_LABELS).exists())
    start, end = bench.load_truth(folder)["covered"] if marked else (0.0, float("inf"))
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frames_total / fps if frames_total > 0 else float("inf")
    end = min(float(end), duration)
    wanted = sample_times(float(start), end, every)
    whole_at = set(wanted[:: max(1, len(wanted) // WHOLE_FRAMES)][:WHOLE_FRAMES]) if wanted else set()
    box = strip_box(width, height, strip)

    out.parent.mkdir(parents=True, exist_ok=True)
    kept, whole = [], []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        # Read straight through: seeking every half second is slower on long
        # videos, and only one frame is held at a time.
        index, next_sample = 0, 0
        while next_sample < len(wanted):
            if not capture.grab():
                break
            t = index / fps
            index += 1
            if t + 0.5 / fps < wanted[next_sample]:
                continue
            ok, frame = capture.retrieve()
            stamp = wanted[next_sample]
            next_sample += 1
            if not ok or frame is None:
                continue
            name = f"{int(round(stamp * 1000)):07d}.jpg"
            part = cv2.cvtColor(frame[box[1]:box[3], box[0]:box[2]], cv2.COLOR_BGR2GRAY)
            part = cv2.resize(part, (max(1, int(part.shape[1] * STRIP_SCALE)),
                                     max(1, int(part.shape[0] * STRIP_SCALE))))
            archive.writestr(f"strips/{name}", _jpeg(part, STRIP_QUALITY))
            kept.append(stamp)
            if stamp in whole_at:
                scale = WHOLE_WIDTH / max(1, frame.shape[1])
                small = cv2.resize(frame, (WHOLE_WIDTH, max(1, int(frame.shape[0] * scale))))
                cv2.rectangle(small, (int(box[0] * scale), int(box[1] * scale)),
                              (int(box[2] * scale) - 1, int(box[3] * scale) - 1), (0, 255, 255), 2)
                archive.writestr(f"frames/{name}", _jpeg(small, 80))
                whole.append(stamp)
            # Skip ahead past samples the stream has already passed.
            while next_sample < len(wanted) and wanted[next_sample] + 0.5 / fps < t:
                next_sample += 1
        capture.release()

        audio = read_audio(video) if with_audio else None
        audio_info = None
        if audio is not None and len(audio):
            overall, sharp = loudness(audio)
            buffer = io.BytesIO()
            np.savez_compressed(buffer, overall=overall, sharp=sharp)
            archive.writestr("audio.npz", buffer.getvalue())
            audio_info = {"rate": AUDIO_RATE, "window_seconds": AUDIO_WINDOW_SECONDS,
                          "windows": int(len(overall)), "seconds": round(len(audio) / AUDIO_RATE, 2)}
        info = {"fight": folder.name if folder is not None else video_name(video), "video": {"width": width, "height": height, "fps": round(fps, 3),
                                                "seconds": round(duration, 2)},
                "stretch": [round(float(start), 3), round(end, 3)], "every_seconds": every,
                "strip": {"fractions": list(strip), "pixels": list(box), "scale": STRIP_SCALE},
                "strips": len(kept), "whole_frames": whole, "audio": audio_info}
        archive.writestr("info.json", json.dumps(info, indent=1))
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("paths", type=Path, nargs="+", metavar="[folder] video",
                        help="the fight's video, after the marked fight's folder (dataset/public/own_fights/<name>) "
                             "when there is one")
    parser.add_argument("--every", type=float, default=0.5, help="seconds between scoreboard strips (default 0.5)")
    parser.add_argument("--strip", default=",".join(str(v) for v in STRIP),
                        help="where the scoreboard is: left,top,right,bottom as fractions of the picture")
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args(argv)
    if len(args.paths) > 2:
        parser.error("give the video, or the marked fight's folder and then the video")
    folder, video = (args.paths if len(args.paths) == 2 else (None, args.paths[0]))
    if folder is not None and not (folder / "track.jsonl.gz").exists():
        print(f"No marked fight in {folder}.")
        return 2
    if not video.is_file():
        print(f"Video not found: {video}")
        return 2
    strip = tuple(float(v) for v in args.strip.split(","))
    if len(strip) != 4 or not (0 <= strip[0] < strip[2] <= 1 and 0 <= strip[1] < strip[3] <= 1):
        print("--strip needs left,top,right,bottom between 0 and 1.")
        return 2
    name = folder.name if folder is not None else video_name(video)
    out = PROJECT_ROOT / "logs" / f"fight-signals-{name}.zip"
    print(f"Reading {video.name} (a minute or two)...", flush=True)
    info = export(folder, video, out, args.every, strip, not args.no_audio)
    if info["audio"]:
        sound = "sound loudness"
    else:
        from core.video import _ffmpeg_exe

        sound = ("no sound found in the video" if _ffmpeg_exe() or args.no_audio
                 else "sound skipped: ffmpeg is not on this PC")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB): {info['strips']} scoreboard strips, "
          f"{len(info['whole_frames'])} whole frames, {sound}.")
    print("Send that file in the chat.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
