from __future__ import annotations

import logging
import math
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from core.types import AnalysisRequest, RoundSpec, VideoInfo

LOGGER = logging.getLogger("warrioriq")


# ---- A quarter turn applied while decoding --------------------------------
#
# QA, 2026-10-07: a video filmed sideways was analysed as it lay - the upload
# said "filmed sideways, could not turn it" and a solo report still printed
# guard 39%. core/orientation.py writes a rotation tag into the file when it
# can; when it cannot, or when the person turns the video on the selection
# page, the turn is applied to every frame as it is decoded instead. The file
# is never re-encoded (see normalize_container on why not on the web host).
#
# The analysis registers the turn for its video path for as long as it runs
# (decoding_rotation), so every reader that opens the file through
# open_capture, get_video_info or read_frame sees the same upright frames
# without each one being handed the turn.
_ROTATIONS: dict[str, int] = {}
_ROTATE_CODES = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def quarter_turn(value) -> int:
    """0, 90, 180 or 270 clockwise; anything else is no turn."""
    try:
        turn = int(value) % 360
    except (TypeError, ValueError):
        return 0
    return turn if turn in _ROTATE_CODES else 0


def rotate_frame(frame, clockwise):
    turn = quarter_turn(clockwise)
    if frame is None or not turn:
        return frame
    return cv2.rotate(frame, _ROTATE_CODES[turn])


def _rotation_key(path) -> str:
    return str(Path(path).resolve())


def rotation_for(path) -> int:
    return _ROTATIONS.get(_rotation_key(path), 0)


@contextmanager
def decoding_rotation(path, clockwise):
    """Decode ``path`` turned ``clockwise`` degrees inside this block."""
    turn = quarter_turn(clockwise)
    if not turn:
        yield
        return
    key = _rotation_key(path)
    previous = _ROTATIONS.get(key)
    _ROTATIONS[key] = turn
    try:
        yield
    finally:
        if previous is None:
            _ROTATIONS.pop(key, None)
        else:
            _ROTATIONS[key] = previous


class _TurnedCapture:
    """cv2.VideoCapture whose frames and frame size come out turned."""

    def __init__(self, capture, turn: int):
        self._capture = capture
        self._turn = turn

    def read(self, *args):
        ok, frame = self._capture.read(*args)
        return ok, rotate_frame(frame, self._turn) if ok else frame

    def retrieve(self, *args):
        ok, frame = self._capture.retrieve(*args)
        return ok, rotate_frame(frame, self._turn) if ok else frame

    def get(self, prop):
        if self._turn in (90, 270):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        return self._capture.get(prop)

    def __getattr__(self, name):
        return getattr(self._capture, name)


def _decode_threads() -> int:
    """How many threads one video decoder may start; 0 is OpenCV's own choice.

    The web host sets WARRIORIQ_DECODE_THREADS (warrioriq_wsgi.py). Shared
    hosting counts threads against a small process limit (100 on the
    owner's host, 47 used at idle), and a decoder starting one thread per
    core of a large shared server could not be created: the upload was then
    refused as "could not read this file as a video" on a file that opens
    everywhere else (owner, 2026-11-13). The analysis PC leaves it unset.
    """
    try:
        return max(0, int(os.getenv("WARRIORIQ_DECODE_THREADS", "0") or 0))
    except ValueError:
        return 0


def _raw_capture(path, threads: int | None = None):
    threads = _decode_threads() if threads is None else threads
    if threads > 0 and hasattr(cv2, "CAP_PROP_N_THREADS"):
        try:
            capture = cv2.VideoCapture(str(path), cv2.CAP_ANY, [cv2.CAP_PROP_N_THREADS, int(threads)])
            if capture.isOpened():
                return capture
            capture.release()
        except cv2.error:
            pass
    return cv2.VideoCapture(str(path))


def open_capture(path, threads: int | None = None):
    """cv2.VideoCapture for ``path``, turned when a turn is registered for it."""
    capture = _raw_capture(path, threads)
    turn = rotation_for(path)
    return _TurnedCapture(capture, turn) if turn else capture


class FrameReader:
    """A capture whose frame numbers mean the same picture however it was reached.

    A frame's number is its own timestamp times the file's average frame rate,
    and seeking to a number lands on the frame at that time. On a constant-rate
    video that is exactly the frame's position in the file, so nothing changes.

    On a variable-rate phone video it is not, and both other ways of numbering
    frames go wrong. Counting from wherever a seek landed drifts: on the
    owner's marked fight (2026-12-12, average 31.66 fps, about 44 fps for the
    first minute) "frame 680" was 15.6 s by counting and 21.5 s by seeking -
    5.9 s apart. And OpenCV's own seek lands 0.2-0.3 s from the time it was
    asked for. The backward identity pass counted to the frame the person drew
    their boxes on, found nobody on the boxes there, and cut the opening of the
    fight ("not_detected_at_seed"), and its saved poses were reused by the
    forward pass under numbers that meant other pictures there.

    Use like a capture: ``seek(number)``, then ``grab()`` / ``retrieve()``;
    ``number`` is the frame just grabbed. A frame closer to the previous one
    than the average rate allows shares its number and is skipped; a frame
    with no usable timestamp is numbered by counting, as before.
    """

    def __init__(self, capture, fps: float):
        self._capture = capture
        self.fps = float(fps) if fps and math.isfinite(fps) and fps > 0 else 30.0
        self.number: int | None = None
        self._last_ms: float | None = None
        self._pending = False

    def _numbered(self, pts_ms: float) -> int | None:
        if math.isfinite(pts_ms) and pts_ms >= 0.0 and (self._last_ms is None or pts_ms > self._last_ms):
            self._last_ms = pts_ms
            number = int(round(pts_ms / 1000.0 * self.fps))
            if self.number is not None and number <= self.number:
                return None
            return number
        return 0 if self.number is None else self.number + 1

    def _restart(self) -> None:
        self.number, self._last_ms, self._pending = None, None, False

    def grab(self) -> bool:
        if self._pending:
            self._pending = False
            return True
        while True:
            if not self._capture.grab():
                return False
            number = self._numbered(float(self._capture.get(cv2.CAP_PROP_POS_MSEC)))
            if number is not None:
                self.number = number
                return True

    def read(self):
        if not self.grab():
            return False, None
        return self._capture.retrieve()

    def seek(self, number: int) -> bool:
        """Grab the frame at ``number`` / fps seconds; the next grab() returns it."""
        number = max(0, int(number))
        half = 500.0 / self.fps
        target_ms = number * 1000.0 / self.fps
        self._restart()
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, number)
        if not self._capture.grab():
            return False
        landed = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
        if not math.isfinite(landed) or landed <= 0.0 and number > 0:
            # No timestamps to go by: trust the seek, as before.
            self.number, self._pending = number, True
            return True
        if abs(landed - target_ms) > half:
            # Back off until the decoder is before the target, then walk.
            back = 1000.0
            while True:
                start = max(0.0, target_ms - back)
                self._capture.set(cv2.CAP_PROP_POS_MSEC, start)
                if not self._capture.grab():
                    return False
                landed = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
                if landed <= target_ms + half or start == 0.0:
                    break
                back *= 2.0
            if landed > target_ms + half:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                if not self._capture.grab():
                    return False
                landed = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
            while landed < target_ms - half:
                if not self._capture.grab():
                    return False
                landed = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
        self._last_ms = landed
        self.number = max(number, int(round(landed / 1000.0 * self.fps)))
        self._pending = True
        return True

    def __getattr__(self, name):
        return getattr(self._capture, name)


def sampled_frames(reader: FrameReader, start: int, end: int, stride: int, also: Iterable[int] = ()):
    """Seek ``reader`` to ``start`` and yield the numbers of the frames to keep, before ``end``.

    Every ``stride``-th number from ``start``, and each number in ``also``.
    A number a variable-rate file skips is kept by the next frame after it, so
    a sample is never silently lost. Retrieve each yielded frame before asking
    for the next. On a constant-rate file this is exactly every stride-th frame.
    """
    stride = max(1, int(stride))
    extra = sorted(int(n) for n in also)
    if not reader.seek(start):
        return
    next_grid = int(start)
    while reader.grab():
        number = reader.number
        if number >= end:
            return
        keep = False
        if number >= next_grid:
            keep = True
            while next_grid <= number:
                next_grid += stride
        while extra and extra[0] <= number:
            keep = True
            extra.pop(0)
        if keep:
            yield number


class SourceTimestampClock:
    """Use decoded presentation times, anchoring missing timestamps locally."""

    def __init__(self, fps: float):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video frame rate must be finite and positive")
        self.fps = fps
        self.last_frame = None
        self.last_seconds = None
        self.fallback_frames = 0

    def seconds(self, source_frame: int, pts_ms: float) -> float:
        pts = pts_ms / 1000.0
        valid = math.isfinite(pts) and pts >= 0.0 and (pts > 0.0 or source_frame == 0)
        if self.last_seconds is not None:
            valid = valid and pts > self.last_seconds
        if valid:
            value = pts
        else:
            value = source_frame / self.fps if self.last_seconds is None else (
                self.last_seconds + max(1, source_frame - self.last_frame) / self.fps
            )
            self.fallback_frames += 1
            if self.fallback_frames == 1:
                LOGGER.warning("video_timestamp_fallback frame=%d reason=missing_or_non_monotonic_pts", source_frame)
        self.last_frame, self.last_seconds = source_frame, value
        return value


def get_video_info(path: str | Path) -> VideoInfo:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fight video not found: {path}")

    cap = open_capture(path)
    if not cap.isOpened():
        # Once more with a single decoding thread: a decoder that could not
        # start its threads on a busy shared host opens with one.
        cap.release()
        cap = open_capture(path, threads=1)
        if cap.isOpened():
            LOGGER.warning("video_open_needed_single_thread path=%s", path.name)
    if not cap.isOpened():
        import threading
        LOGGER.warning("video_open_failed path=%s size=%s threads_now=%d cpus=%s decode_threads=%d",
                       path.name, path.stat().st_size, threading.active_count(), os.cpu_count(),
                       _decode_threads())
        raise RuntimeError(f"OpenCV could not open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    duration = frame_count / fps if fps > 0 else 0.0
    return VideoInfo(str(path), fps, frame_count, width, height, duration)


# How far into a fight the automatic frame pick may reach. Everything before
# the chosen frame goes unanalysed, so this is a budget, not a preference.
_MAX_SELECTION_SECONDS = 20.0

# How much of the opening to skip before looking for action. This was a flat
# 2% of the frame count, which is a couple of seconds on a fight and four
# minutes on a tournament recording - and past about sixteen minutes of
# footage it overran the twenty-second cap above, collapsing the search to a
# two-frame window and handing back whatever sat 2% in. Somebody uploading a
# whole afternoon's recording got no motion search at all. The intent was
# always "skip the walk-on", which is a number of seconds, not a share.
_SKIP_OPENING_SECONDS = 3.0


def _selection_window(info: VideoInfo, search_share: float) -> tuple[int, int]:
    first = max(1, min(int(info.frame_count * 0.02),
                       int(_SKIP_OPENING_SECONDS * info.fps)))
    last = max(first + 2, min(int(info.frame_count * search_share),
                              int(_MAX_SELECTION_SECONDS * info.fps)))
    return first, min(last, max(first + 2, info.frame_count))


def _motion_crop(region):
    """Grey, shrunk and blurred - the three things the motion score needs.

    Shrinking first is not only speed. Block noise in a compressed stream is
    the same order of magnitude as a hand moving and it is everywhere, so the
    blur matters; doing both on a 1080p centre crop costs several times what
    it costs on a small one, and the score is a mean over the crop either way.
    """
    grey = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 320.0 / max(1, grey.shape[1]))
    if scale < 1.0:
        grey = cv2.resize(grey, (max(1, int(grey.shape[1] * scale)),
                                 max(1, int(grey.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(grey, (5, 5), 0)


def _capture_quality(frame) -> tuple[float, float]:
    """Mean brightness and Laplacian variance, at the scale the thresholds assume."""
    height, width = frame.shape[:2]
    scale = min(1.0, 640.0 / max(width, height))
    if scale < 1.0:
        frame = cv2.resize(frame, (int(width * scale), int(height * scale)),
                           interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(grey.mean()), float(cv2.Laplacian(grey, cv2.CV_64F).var())


def _scan_selection_window(path: str | Path, info: VideoInfo, search_share: float,
                           samples: int, want_quality: bool):
    """Walk the opening once, forwards, measuring motion and capture quality.

    This used to be three passes that all seeked: twenty-eight seeks to score
    motion, three more to sample brightness and sharpness, one more to re-read
    whichever frame won. On an MP4 a seek is cheap and nobody noticed. On WebM
    - which is what a browser's own recorder writes, and what several of the
    sample bouts are - OpenCV has no index to seek with, so it decodes from
    frame zero every single time, and the cost grows with how far in the seek
    lands. Measured on a sixty-second 1080p WebM, the three quality samples
    cost 10.0 s and the twenty-eight motion samples 66.4 s: seventy-eight
    seconds of an upload spent re-decoding the same opening thirty-one times
    over, after the last byte had already arrived.

    Reading forward once removes the repetition. Frames between samples go
    through grab(), which advances the decoder without paying for the colour
    conversion and the copy, and that is most of them.

    The quality samples now come from this window rather than from 12%, 50%
    and 88% of the whole file. That is a real reduction in what is measured -
    a bout whose last round is lit differently will not be caught here - and
    it is taken deliberately: reaching 88% of a long WebM means decoding the
    entire file on the web host while somebody waits, and this check exists to
    answer "is this footage usable at all", which the opening answers. Every
    frame is read later anyway, on the GPU, and coverage is reported from
    there.
    """
    first, last = _selection_window(info, search_share)
    step = max(1, (last - first) // max(1, samples))
    # Brightness and sharpness want the window's span, not its busiest part,
    # so they are taken at a few points spread across whatever we walk.
    quality_at: set[int] = set()
    if want_quality:
        span = max(1, last - first - 2)
        quality_at = {first + int(span * ratio) for ratio in (0.0, 0.5, 1.0)}

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], []
    scored: list[tuple[int, float]] = []
    quality: list[tuple[float, float]] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        index = first
        pending_index: int | None = None
        pending_crop = None
        while index < last:
            starts_pair = (index - first) % step == 0
            if not (starts_pair or index == pending_index or index in quality_at):
                if not cap.grab():
                    break
                index += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if index in quality_at:
                quality.append(_capture_quality(frame))
            height, width = frame.shape[:2]
            top, bottom = int(height * 0.30), int(height * 0.75)
            left, right = int(width * 0.25), int(width * 0.75)
            if bottom > top and right > left:
                crop = _motion_crop(frame[top:bottom, left:right])
                if pending_crop is not None and index == pending_index:
                    scored.append((index - 1, float(cv2.absdiff(pending_crop, crop).mean())))
                    pending_crop, pending_index = None, None
                elif starts_pair:
                    # A pair is scored against the frame straight after it, so
                    # the next read is spoken for.
                    pending_crop, pending_index = crop, index + 1
            index += 1
    except cv2.error:
        return scored, quality
    finally:
        cap.release()
    return scored, quality


def _pick_from_scores(scored: list[tuple[int, float]]) -> int:
    if not scored:
        return 0
    # The earliest moment that is clearly action, not the busiest one.
    # Everything before the pick goes unanalysed, so a frame at 17s that is
    # marginally livelier than one at 6s is a bad trade: it costs ten seconds
    # of a fight to gain nothing the seeding can use.
    best = max(score for _, score in scored)
    return next(index for index, score in scored if score >= best * 0.70)


def pick_selection_frame(path: str | Path, info: VideoInfo, search_share: float = 0.25,
                         samples: int = 28) -> int:
    """Pick an opening frame where the two fighters are working, not posed.

    Frame 0 was the default, and it is the worst frame in a fight video. A
    round starts with the referee standing between the fighters with both arms
    out: the largest, most central, highest-confidence person on the mat. A
    selection box drawn there lands on the referee. Measured on 3.mp4 frame 0,
    the referee detects at 0.87 confidence and fighter A at 0.37, and seeding
    from that frame tracked the referee for the whole bout - 81.6% coverage on
    a person who never threw a strike, while the real fighters track at 96%.

    Motion is the proxy for "the referee has stepped away and these two are
    fighting". No model is involved: this runs on the web host, which has no
    GPU. Only the middle of the mat is measured, so a crowd shifting in their
    seats and a scoreboard ticking over do not outvote the fight.

    The frame chosen here is also where the analysis begins, so a later pick
    costs real footage. The search is therefore capped at both a share of the
    video and a hard twenty seconds - on a four-minute bout the quarter-share
    alone chose 56s, which would have thrown away most of a round. Twenty
    seconds of a fight's opening is walk-on, glove touch and instructions;
    past that the cost outweighs a marginally cleaner frame.

    Returns a frame index; frame 0 on anything it cannot read, which is no
    worse than the behaviour this replaces.
    """
    if info.fps <= 0 or info.frame_count <= 2:
        return 0
    scored, _ = _scan_selection_window(path, info, search_share, samples, want_quality=False)
    return _pick_from_scores(scored)


def probe_upload(path: str | Path, info: VideoInfo, search_share: float = 0.25,
                 samples: int = 28) -> tuple[int, list[tuple[float, float]]]:
    """Everything the upload needs to know about a file, in one read of it.

    Returns the frame to open the fighter picker on, and the capture-quality
    samples behind the usability verdict. They are gathered together because
    they come from the same frames, and reading the file twice to collect them
    separately is what made an upload wait.
    """
    if info.fps <= 0 or info.frame_count <= 2:
        return 0, []
    scored, quality = _scan_selection_window(path, info, search_share, samples, want_quality=True)
    return _pick_from_scores(scored), quality


def read_frame(path: str | Path, frame_index: int):
    cap = open_capture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    target = max(0, int(frame_index))
    try:
        reader = FrameReader(cap, cap.get(cv2.CAP_PROP_FPS))
        ok, frame = reader.read() if reader.seek(target) else (False, None)
        if ok and frame is not None:
            return frame

        # Seeking by frame index is unreliable on exactly the files people
        # upload from a phone: WebM written by the browser's MediaRecorder, and
        # variable-frame-rate camera footage. The seek reports success, lands
        # nowhere, and the read fails. Walking the file always works, so fall
        # back to that rather than losing the upload. Only reached when a seek
        # actually failed, so the cost is paid by broken files alone.
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame = None
        for _ in range(target + 1):
            ok, candidate = cap.read()
            if not ok or candidate is None:
                break
            frame = candidate
        if frame is None:
            raise RuntimeError(f"Could not read frame {frame_index} from {path}")
        return frame
    finally:
        cap.release()


def _usable_picture(frame) -> bool:
    """False for a black, blank or single-colour frame - a fade-in, a title
    card, or a corrupt first keyframe - which is no frame to pick fighters on."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return False
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    return float(small.mean()) > 8.0 and float(small.std()) > 4.0


def ffmpeg_frame(path: str | Path, seconds: float):
    """One frame decoded by ffmpeg, or None.

    For the files OpenCV's bundled decoder cannot read at all - AV1 WebM being
    the common one: the container opens and reports its frame count, so every
    metadata check passes, and then not one frame decodes. One frame is cheap
    to decode whatever the codec, so this is affordable on the web host.
    """
    ffmpeg = _ffmpeg_exe()
    if ffmpeg is None:
        return None
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, float(seconds)):.3f}",
             "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
            capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    return rotate_frame(cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR),
                        rotation_for(path))


def selection_frame(path: str | Path, info: VideoInfo, preferred_frame: int):
    """(frame_index, image) for the fighter picker, trying hard before giving up.

    The upload used to read exactly one frame and, failing that, frame 0 - and
    refuse the upload with "could not prepare this video's fighter-selection
    frame" when both failed. A real fight was then rejected for a seek bug, a
    black opening, or a codec this build of OpenCV cannot decode. This tries
    the preferred moment, then a spread of moments a few seconds in, first with
    OpenCV and then with ffmpeg, and skips blank frames. Returns (None, None)
    only when nothing at all decodes here - and even then the upload is kept:
    the browser picks the frame instead (app.main.selection_frame_image).
    """
    fps = info.fps if info.fps > 0 else 30.0
    duration = max(0.0, float(info.duration))
    preferred = max(0, int(preferred_frame))
    candidates = [preferred]
    for seconds in (2.0, 5.0, duration * 0.1, duration * 0.25, duration * 0.5, duration * 0.75,
                    duration * 0.9, 0.0):
        index = int(round(min(max(0.0, seconds), max(0.0, duration - 0.05)) * fps))
        if index not in candidates:
            candidates.append(index)
    fallback = None
    for index in candidates:
        try:
            frame = read_frame(path, index)
        except Exception:                                           # noqa: BLE001
            frame = None
        if frame is not None and _usable_picture(frame):
            return index, frame
        fallback = fallback or ((index, frame) if frame is not None else None)
    for index in candidates:
        frame = ffmpeg_frame(path, index / fps)
        if frame is not None and _usable_picture(frame):
            return index, frame
        fallback = fallback or ((index, frame) if frame is not None else None)
    # Everything decodable was blank: still better than nothing to draw on.
    return fallback if fallback is not None else (None, None)


def opencv_decodes(path: str | Path) -> bool:
    """Whether OpenCV can read frames from this file at all."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return False
        for _ in range(5):
            ok, frame = capture.read()
            if ok and frame is not None:
                return True
        return False
    finally:
        capture.release()


def decodable_copy(path: str | Path, destination: str | Path) -> Path | None:
    """An H.264 copy the analysis can read, for a file OpenCV cannot decode.

    Same resolution and the same frame timing (no frames dropped or
    duplicated), so the fighter boxes and the selection time still point at
    the same pixels and the same moment. Costs a re-encode, which is why it is
    only made when the original genuinely cannot be read - the alternative is
    no analysis at all.
    """
    ffmpeg = _ffmpeg_exe()
    if ffmpeg is None:
        return None
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
             "-map", "0:v:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
             "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-an", str(target)],
            capture_output=True, text=True, timeout=3600, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.warning("decodable_copy_failed path=%s error=%s", Path(path).name, type(exc).__name__)
        return None
    if result.returncode != 0 or not target.exists() or target.stat().st_size == 0:
        LOGGER.warning("decodable_copy_failed path=%s rc=%s detail=%s",
                       Path(path).name, result.returncode, (result.stderr or "")[-200:])
        target.unlink(missing_ok=True)
        return None
    return target


def build_round_schedule(req: AnalysisRequest, info: VideoInfo) -> list[RoundSpec]:
    """Build active round windows from user-entered fight format.

    The user can choose all rounds or a subset. Breaks are intentionally not
    scored, but the tracker may still sample them at a cheaper rate so A/B
    identity survives into the next round.
    """
    start = max(0.0, float(req.start_seconds))

    # A round length of zero means "the whole video as one span", which is what
    # the upload form offers anyone who does not know the format. It has to be
    # resolved here rather than in the browser: `max(1.0, ...)` below turns a
    # posted 0 into a ONE SECOND round, and the only reason that never happened
    # was that the page's JavaScript always overwrote the field with the file's
    # duration first. On a video whose duration the browser could not read it
    # posted 0 and analysed one second of footage.
    length = float(req.round_duration_seconds)
    count = max(1, int(req.round_count))
    if length <= 0:
        length, count = float(info.duration), 1

    selected = set(req.selected_rounds or range(1, count + 1))
    rounds: list[RoundSpec] = []

    cursor = start
    for number in range(1, count + 1):
        round_start = cursor
        round_end = min(info.duration, round_start + max(1.0, length))
        if req.end_seconds is not None:
            round_end = min(round_end, float(req.end_seconds))
        rounds.append(RoundSpec(number, round_start, round_end, number in selected))
        cursor = round_end + max(0.0, float(req.break_duration_seconds))
        if cursor >= info.duration or (req.end_seconds is not None and cursor >= req.end_seconds):
            break

    # Never analyse less of the video than the person uploaded. The round
    # numbers are a guess about the fight's shape, and when they fall short the
    # tail was simply dropped without saying so: a nine-minute bout entered as
    # 3 x 2 min had three of its nine minutes thrown away, and nothing in the
    # report mentioned it. Rounds decide where the round lines fall; they do
    # not decide how much footage is worth looking at.
    #
    # Only when every round is selected. Someone who deliberately asked for
    # round 2 of 5 means it, and their choice is left exactly as entered.
    if rounds and all(spec.selected for spec in rounds):
        end = info.duration if req.end_seconds is None else min(info.duration, req.end_seconds)
        if rounds[-1].end_seconds < end:
            rounds[-1].end_seconds = max(rounds[-1].start_seconds, end)

    return rounds


def round_at_time(rounds: Iterable[RoundSpec], seconds: float) -> RoundSpec | None:
    for spec in rounds:
        if spec.start_seconds <= seconds < spec.end_seconds:
            return spec
    return None


def requested_segment_end(req: AnalysisRequest, info: VideoInfo, rounds: list[RoundSpec]) -> float:
    if req.end_seconds is not None:
        return min(info.duration, max(req.start_seconds, float(req.end_seconds)))
    if rounds:
        return min(info.duration, max(r.end_seconds for r in rounds))
    return info.duration
# --- container normalisation ------------------------------------------------
#
# Phone footage arrives in a QuickTime container. Measured on a real 101 MB
# iPhone upload: the streams inside are already H.264 High / yuv420p and AAC -
# only the wrapper is QuickTime - so copying them into a standard MP4 takes
# 0.17 s and loses nothing, while re-encoding the same file takes 22.35 s and
# throws away three quarters of the data to arrive at a format it was already
# in. The expensive path is kept for the footage that actually needs it:
# ProRes, HEVC and anything else a browser will not decode.
#
# Chrome does play the original QuickTime file - canPlayType('video/quicktime')
# returns "" but that is a question about a MIME string, not about whether the
# bytes decode. The reason to normalise anyway is the players that are stricter
# than Chrome, and the containers that genuinely do not play.

# Containers a browser is expected to handle as-is.
_PLAYABLE_CONTAINERS = {".mp4", ".m4v", ".webm"}
# Streams that can be copied into MP4 rather than re-encoded.
_COPYABLE_VIDEO = {"h264", "avc1"}
_COPYABLE_AUDIO = {"aac", "mp3", ""}


# The derivative sits beside the original under a name derived from it, rather
# than in a database column. A column would have to be kept in step with three
# separate deletion paths - the delete route and both retention sweeps - and a
# derivative that outlives its original is somebody's fight footage left on
# disk after they asked for it to be gone.
_DERIVATIVE_SUFFIX = "_web"


def derivative_for(original: str | Path) -> Path:
    """Where the browser-friendly copy of `original` belongs."""
    source = Path(original)
    return source.with_name(f"{source.stem}{_DERIVATIVE_SUFFIX}.mp4")


def playback_file(original: str | Path) -> Path:
    """The file to serve: the derivative when one was made, else the original."""
    derivative = derivative_for(original)
    return derivative if derivative.exists() else Path(original)


def owning_stem(path: str | Path) -> str:
    """The job a file in uploads/ belongs to, derivative or not.

    The retention sweep protects by stem, and "<job>_web" is not "<job>" - so
    without this a live fight's derivative is aged out from under it while the
    original is correctly kept.
    """
    stem = Path(path).stem
    return stem[: -len(_DERIVATIVE_SUFFIX)] if stem.endswith(_DERIVATIVE_SUFFIX) else stem


def remove_derivative(original: str | Path) -> None:
    """Delete the derivative, if there is one. Never touches the original."""
    try:
        derivative_for(original).unlink(missing_ok=True)
    except OSError:
        # Windows can hold a file a player still has open; the retention sweep
        # will reach it later.
        pass


def _ffmpeg_exe() -> str | None:
    """imageio-ffmpeg's bundled binary when installed, else one on PATH."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                                               # noqa: BLE001
        pass
    import shutil

    return shutil.which("ffmpeg")


def _stream_codecs(ffmpeg: str, path: Path) -> tuple[str, str] | None:
    """(video codec, audio codec) as ffmpeg names, or None if it cannot tell.

    Read from ffmpeg's own report rather than a separate ffprobe binary, which
    imageio-ffmpeg does not ship.
    """
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    text = result.stderr or ""
    video = audio = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Stream #") and " Video: " in line and not video:
            video = line.split(" Video: ", 1)[1].split()[0].strip(",")
        elif line.startswith("Stream #") and " Audio: " in line and not audio:
            audio = line.split(" Audio: ", 1)[1].split()[0].strip(",")
    return (video, audio) if video else None


def has_video_stream(path: str | Path) -> bool | None:
    """Does the file really contain a video stream? None when no tool can tell.

    Audit 2026-10-14 (#17): the server checked the container's first bytes
    (core.upload_security.looks_like_video) and whether OpenCV could open it,
    and a file can pass both with no picture in it. ffprobe reads the
    container the way a player does; where only ffmpeg is installed its own
    stream report answers the same question (_stream_codecs).
    """
    import shutil

    probe = shutil.which("ffprobe")
    if probe:
        try:
            result = subprocess.run(
                [probe, "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_type",
                 "-of", "csv=p=0", str(path)],
                capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return "video" in (result.stdout or "")
    ffmpeg = _ffmpeg_exe()
    if ffmpeg is None:
        return None
    try:
        return _stream_codecs(ffmpeg, Path(path)) is not None
    except (OSError, subprocess.TimeoutExpired):
        return None


def moov_after_mdat(path: str | Path) -> bool:
    """Does this MP4 keep its index (moov) after the media data (mdat)?

    A browser cannot start playing such a file until it has fetched the index
    from the end - a second round trip at best, the whole file at worst - and
    phone recorders write exactly that layout. Read from the top-level atom
    headers only, so it costs a few small reads. False when unsure.
    """
    try:
        with open(path, "rb") as handle:
            size_total = os.fstat(handle.fileno()).st_size
            offset = 0
            while offset + 8 <= size_total:
                handle.seek(offset)
                header = handle.read(16)
                if len(header) < 8:
                    return False
                size = int.from_bytes(header[:4], "big")
                kind = header[4:8]
                if size == 1 and len(header) >= 16:
                    size = int.from_bytes(header[8:16], "big")
                elif size == 0:
                    size = size_total - offset
                if kind == b"moov":
                    return False
                if kind == b"mdat":
                    return True
                if size < 8:
                    return False
                offset += size
    except OSError:
        return False
    return False


def normalize_container(path: str | Path) -> Path | None:
    """Write a browser-friendly MP4 beside `path`, or None if none is needed.

    The original is never touched: reprocessing reads it, and a derivative is
    only ever an extra file. Returns the derivative's path when one was made.

    Deliberately does not re-encode on the web host. A copy is I/O-bound and
    finishes in a fraction of a second; a re-encode ran at 0.61x realtime on a
    desktop with a discrete GPU, which on a shared host means minutes of CPU
    per upload. When the streams cannot be copied this returns None and the
    replay page falls back to the original, which it now handles out loud.
    """
    source = Path(path)
    if not source.exists():
        return None
    # A playable container is still rewritten when its index sits at the end:
    # the replay took 8-10 s to start on such files (audit 2026-10-14, #25).
    # Same stream copy as below, with the index moved to the front.
    if source.suffix.lower() in _PLAYABLE_CONTAINERS and not (
            source.suffix.lower() in {".mp4", ".m4v"} and moov_after_mdat(source)):
        return None
    ffmpeg = _ffmpeg_exe()
    if ffmpeg is None:
        LOGGER.info("transcode_skipped reason=no_ffmpeg path=%s", source.name)
        return None
    codecs = _stream_codecs(ffmpeg, source)
    if codecs is None:
        return None
    video_codec, audio_codec = codecs
    # Already MP4, only the index is in the wrong place: whatever the codec,
    # copying the streams into a new MP4 with +faststart keeps them as they are.
    already_mp4 = source.suffix.lower() in {".mp4", ".m4v"}
    if video_codec.lower() not in _COPYABLE_VIDEO and not already_mp4:
        # ProRes, HEVC and friends. Worth re-encoding, but not here and not
        # synchronously: it is minutes of shared-host CPU on a request that a
        # person is waiting on.
        LOGGER.info(
            "transcode_needs_reencode video=%s audio=%s path=%s",
            video_codec, audio_codec, source.name)
        return None

    target = derivative_for(source)
    arguments = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        # Only the first video and audio track. iPhone QuickTime files carry
        # `mebx` metadata tracks that MP4 will not accept.
        "-map", "0:v:0",
    ]
    if audio_codec and (already_mp4 or audio_codec.lower() in _COPYABLE_AUDIO):
        arguments += ["-map", "0:a:0?"]
    arguments += ["-c", "copy", "-movflags", "+faststart", str(target)]
    try:
        result = subprocess.run(arguments, capture_output=True, text=True,
                                timeout=300, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.warning("transcode_failed path=%s error=%s", source.name, type(exc).__name__)
        return None
    if result.returncode != 0 or not target.exists() or target.stat().st_size == 0:
        LOGGER.warning("transcode_failed path=%s rc=%s", source.name, result.returncode)
        target.unlink(missing_ok=True)
        return None
    return target


# --- shot changes -----------------------------------------------------------
#
# An analysis assumes one continuous view of one bout. Nothing checked that.
# A 60-second file in this project's own library turned out to be an edited
# event reel - announcer, crowd, a table of medals, a fight-card poster - and
# the pipeline processed it without complaint, producing a confident report of
# a tracker that spent part of the run following a photograph of a man on a
# poster.
#
# Two signals, both required, because either alone is wrong on real footage:
#
#   mean difference   A hard cut moves every pixel. So does a broadcast
#                     scoreboard appearing, which is why this is not enough on
#                     its own - measured on fight 1, a graphics overlay
#                     shrinking at 112s scores 59.4, higher than some real cuts.
#
#   changed area      The share of the frame that moved. A cut replaces all of
#                     it; a caption band replaces a strip. Also not enough
#                     alone: a fast pan across a busy hall moves most cells.
#
# Requiring both is deliberately conservative. It is tuned to find the obvious
# case - a reel of unrelated shots - and will miss a soft dissolve.
#
# THE EVIDENCE HERE IS THIN. These thresholds are fitted against five files, of
# which exactly one is an edited reel. That is the same shape of mistake this
# project has made four times already: appearance_thresh, min_switch_spread,
# max_stationary_spread_short and the referee probe were each measured honestly
# on footage too narrow to generalise. Treat the numbers below as a starting
# point to be re-measured once more real uploads exist, and note that this
# reports rather than refuses precisely because it is not trustworthy enough to
# reject somebody's fight on.
_CUT_MEAN_DIFFERENCE = 35.0
_CUT_CHANGED_AREA = 0.55
_CUT_SAMPLE_EVERY = 3


def detect_shot_changes(path: str | Path, sample_every: int = _CUT_SAMPLE_EVERY) -> dict:
    """Where the camera cuts, and how long the longest single shot runs.

    Cheap by construction: every third frame, decoded to a 96x54 grey image and
    a 16x9 grid. On a two-minute clip this is a few seconds of CPU, which is
    why it can sit in the upload path rather than in the analysis.
    """
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        # Same keys as the success path. A caller in the upload route should
        # not have to know which branch it got, and an unreadable file must
        # never be the thing that fails somebody's upload.
        return {"available": False, "cuts": [], "cut_count": 0,
                "longest_shot_seconds": 0.0, "duration_seconds": 0.0,
                "looks_edited": False}
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    previous_small = previous_cells = None
    cuts: list[float] = []
    index = 0
    try:
        while True:
            # grab() advances without decoding; only the sampled frame is
            # retrieved. Decoding every frame of a 1080p upload to look at one
            # in three cost 23 seconds, which is too much to sit in front of
            # somebody waiting for an upload to finish.
            if not capture.grab():
                break
            index += 1
            if index % sample_every:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                break
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(grey, (96, 54)).astype(np.int16)
            cells = cv2.resize(grey, (16, 9)).astype(np.int16)
            if previous_small is not None:
                mean = float(np.mean(np.abs(small - previous_small)))
                area = float(np.mean(np.abs(cells - previous_cells) > 25))
                if mean > _CUT_MEAN_DIFFERENCE and area > _CUT_CHANGED_AREA:
                    cuts.append(index / fps)
            previous_small, previous_cells = small, cells
    finally:
        capture.release()

    duration = index / fps if fps else 0.0
    # The longest stretch with no cut in it: what is actually analysable.
    edges = [0.0, *cuts, duration]
    longest = max((b - a for a, b in zip(edges, edges[1:])), default=duration)
    return {
        "available": True,
        "cuts": [round(c, 2) for c in cuts],
        "cut_count": len(cuts),
        "longest_shot_seconds": round(longest, 2),
        "duration_seconds": round(duration, 2),
        # One cut near the end of a broadcast is a replay tag; a dozen spread
        # through the file is somebody's highlight reel.
        "looks_edited": len(cuts) >= 3 and longest < duration * 0.6,
    }
