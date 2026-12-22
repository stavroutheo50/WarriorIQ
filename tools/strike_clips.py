"""Cut a fight into short clips on contact sheets, for marking strikes without the video (2026-12-16).

Pose skeletons alone do not tell a strike from the movement around it (tested
2026-12-16 on the owner's 86 hand-marked strikes: a model learned from the
skeletons did no better than chance). A person watching sees the glove arrive
and the head snap back. These sheets let Claude watch the same way, frame by
frame, so it can mark strikes itself - first on the hand-marked fight, to
measure how often it agrees with the person, and only then on the owner's
other fights, as training material for a video strike model.

Each row of a sheet is one clip: CLIP_FRAMES frames spread evenly over
CLIP_SECONDS, cropped around both fighters (their boxes in the fight's track,
padded), and the rows follow each other in time with no gaps. The first frame
of a row names the fighters as the track does (A, B) above their boxes. The
person's marks are never written into the zip: the test is blind.

    python tools/strike_clips.py <fight folder> fight.mp4
    python tools/strike_clips.py <fight folder> fight.mp4 --start 80 --end 215

    python tools/strike_clips.py <fight folder> fight.mp4 --start 80 --sharp

Writes logs/strike-clips-<fight>.zip (with --sharp: strike-clips-<fight>-sharp.zip):
sheets/s<NNN>.jpg and clips.json (each sheet's rows with their start time and
their frames' times). Nothing is analysed, installed or sent.

--sharp (added 2026-12-16): the first sheets agreed with the person's marks on
only about half of the strikes, and named the right fighter only half the time
in clinches. Sharp sheets show each half second as 12 frames in two lines of 6
bigger, tighter tiles, 3 clips to a sheet, with no A/B names (they sometimes
landed on the referee; the kits tell the fighters apart).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CLIP_SECONDS = 0.5
CLIP_FRAMES = 8              # 16 a second: a punch of about a sixth of a second gets two or three
ROWS_PER_SHEET = 6
TILE_WIDTH = 256
TILE_HEIGHT = 224
PAD = 0.15                   # of the pair's box size, on every side
QUALITY = 82
LABEL_WIDTH = 92

# The default layout and the --sharp one (see the docstring).
DEFAULT = {"frames": CLIP_FRAMES, "per_line": CLIP_FRAMES, "clips_per_sheet": ROWS_PER_SHEET,
           "tile": (TILE_WIDTH, TILE_HEIGHT), "pad": PAD, "quality": QUALITY, "names": True}
SHARP = {"frames": 12, "per_line": 6, "clips_per_sheet": 3,
         "tile": (352, 300), "pad": 0.08, "quality": 90, "names": False}


def clip_starts(start: float, end: float, seconds: float = CLIP_SECONDS) -> list[float]:
    """Back-to-back clip start times covering start..end."""
    if seconds <= 0 or end <= start:
        return []
    count = int(np.ceil((end - start) / seconds - 1e-9))
    return [round(start + i * seconds, 3) for i in range(count)]


def frame_times(clip_start: float, frames: int = CLIP_FRAMES, seconds: float = CLIP_SECONDS) -> list[float]:
    """The times of a clip's frames, evenly spread from its start."""
    return [round(clip_start + i * seconds / frames, 3) for i in range(frames)]


def load_boxes(track: Path) -> tuple[np.ndarray, dict[str, list]]:
    """The track's times and, per fighter, its box at each (None when unseen)."""
    times, boxes = [], {"A": [], "B": []}
    with gzip.open(track, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            times.append(float(record["time_seconds"]))
            for fighter in "AB":
                box = ((record.get(f"fighter_{fighter}") or {}).get("observation") or {}).get("box")
                boxes[fighter].append(None if box is None else [float(v) for v in box])
    return np.asarray(times), boxes


def pair_box(times: np.ndarray, boxes: dict[str, list], start: float, end: float) -> list[float] | None:
    """The box around both fighters over start..end (from the nearest samples), or None."""
    if not len(times):
        return None
    lo = int(np.searchsorted(times, start - 0.2))
    hi = int(np.searchsorted(times, end + 0.2))
    seen = [box for fighter in "AB" for box in boxes[fighter][max(0, lo - 1):hi + 1] if box is not None]
    if not seen:
        return None
    seen = np.asarray(seen)
    return [float(seen[:, 0].min()), float(seen[:, 1].min()), float(seen[:, 2].max()), float(seen[:, 3].max())]


def crop_box(box: list[float] | None, width: int, height: int, aspect: float = TILE_WIDTH / TILE_HEIGHT,
             pad: float = PAD) -> tuple[int, int, int, int]:
    """A crop of the tile's shape around box, padded and kept inside the picture; the whole picture without a box."""
    if box is None:
        x0, y0, x1, y1 = 0.0, 0.0, float(width), float(height)
    else:
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        x0, x1, y0, y1 = x0 - pad * w, x1 + pad * w, y0 - pad * h, y1 + pad * h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    if w / max(h, 1e-6) < aspect:
        w = h * aspect
    else:
        h = w / aspect
    w, h = min(w, width), min(h, height)
    x0 = min(max(0.0, cx - w / 2), width - w)
    y0 = min(max(0.0, cy - h / 2), height - h)
    return int(round(x0)), int(round(y0)), int(round(x0 + w)), int(round(y0 + h))


def nearest_boxes(times: np.ndarray, boxes: dict[str, list], t: float) -> dict[str, list | None]:
    if not len(times):
        return {"A": None, "B": None}
    i = int(np.argmin(np.abs(times - t)))
    if abs(times[i] - t) > 0.3:
        return {"A": None, "B": None}
    return {fighter: boxes[fighter][i] for fighter in "AB"}


def read_frames(video: Path, wanted: list[float], lookahead: float = 0.1) -> dict[float, np.ndarray]:
    """The frame on screen at each wanted time (sorted), reading the video straight through.

    A frame is on screen from its own timestamp until the next one starts, so
    a wanted time takes the last frame that started at or before it. Only
    frames within `lookahead` seconds of the next wanted time are decoded.
    """
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video}")
    found: dict[float, np.ndarray] = {}
    previous = None
    position = 0
    while position < len(wanted) and capture.grab():
        now = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        while position < len(wanted) and wanted[position] < now:
            if previous is not None:
                found[wanted[position]] = previous
            position += 1
        previous = None
        if position < len(wanted) and wanted[position] - now < lookahead:
            ok, frame = capture.retrieve()
            previous = frame if ok else None
    capture.release()
    # Past the last frame's start: it stays on screen until the video ends.
    if previous is not None:
        for t in wanted[position:]:
            if t - now < lookahead:
                found[t] = previous
    return found


def _tile(frame: np.ndarray, crop: tuple[int, int, int, int], names: dict | None,
          size: tuple[int, int] = (TILE_WIDTH, TILE_HEIGHT)) -> np.ndarray:
    import cv2

    tile_width, tile_height = size
    x0, y0, x1, y1 = crop
    part = frame[y0:y1, x0:x1]
    scale = tile_width / max(1, part.shape[1])
    tile = cv2.resize(part, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
    if names:
        for fighter, box in names.items():
            if box is None:
                continue
            x = int(((box[0] + box[2]) / 2 - x0) * scale)
            y = int((box[1] - y0) * scale)
            if 0 <= x < tile_width and -20 < y < tile_height:
                y = max(14, y - 4)
                cv2.putText(tile, fighter, (x - 6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                cv2.putText(tile, fighter, (x - 6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return tile


def fight_folder_from_job(job_dir: Path, dest_root: Path) -> Path:
    """A fight folder (track.jsonl.gz) made from an analysed job's own tracking.jsonl.

    For a fight nobody has marked: the analysis already tracked it, so its
    tracking is reused as is and nothing is analysed again.
    """
    folder = Path(dest_root) / Path(job_dir).name
    folder.mkdir(parents=True, exist_ok=True)
    with open(Path(job_dir) / "tracking.jsonl", "rb") as raw, gzip.open(folder / "track.jsonl.gz", "wb") as packed:
        packed.write(raw.read())
    return folder


def export(folder: Path, video: Path, out: Path, start: float | None = None, end: float | None = None,
           layout: dict | None = None, include_track: bool = False) -> dict:
    import cv2

    layout = dict(DEFAULT if layout is None else layout)
    tile_width, tile_height = layout["tile"]
    per_line = layout["per_line"]

    times, boxes = load_boxes(folder / "track.jsonl.gz")
    covered = None
    source = folder / "source.json"
    if source.exists():
        covered = json.loads(source.read_text(encoding="utf-8")).get("covered")
    first = float(start if start is not None else (covered[0] if covered else (times[0] if len(times) else 0.0)))
    last = float(end if end is not None else (covered[1] if covered else (times[-1] if len(times) else 0.0)))
    starts = clip_starts(first, last)
    wanted = sorted({t for s in starts for t in frame_times(s, layout["frames"])})
    print(f"Reading {len(wanted)} frames for {len(starts)} clips...", flush=True)
    frames = read_frames(video, wanted)
    if not frames:
        raise RuntimeError("no frames could be read from the video")
    height, width = next(iter(frames.values())).shape[:2]

    out.parent.mkdir(parents=True, exist_ok=True)
    sheets = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        per_sheet = layout["clips_per_sheet"]
        for number in range(0, len(starts), per_sheet):
            rows, listed = [], []
            for clip_start in starts[number:number + per_sheet]:
                stamps = frame_times(clip_start, layout["frames"])
                crop = crop_box(pair_box(times, boxes, stamps[0], stamps[-1]), width, height,
                                aspect=tile_width / tile_height, pad=layout["pad"])
                tiles = []
                for index, t in enumerate(stamps):
                    frame = frames.get(t)
                    if frame is None:
                        tiles.append(np.zeros((tile_height, tile_width, 3), np.uint8))
                        continue
                    names = nearest_boxes(times, boxes, t) if index == 0 and layout["names"] else None
                    tiles.append(_tile(frame, crop, names, (tile_width, tile_height)))
                for line in range(0, len(tiles), per_line):
                    label = np.full((tile_height, LABEL_WIDTH, 3), 255, np.uint8)
                    cv2.putText(label, f"{stamps[line]:.2f}" if line else f"{clip_start:.1f}",
                                (6, tile_height // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6 if line else 0.7,
                                (0, 0, 0), 2)
                    part = tiles[line:line + per_line]
                    part += [np.full_like(tiles[0], 255)] * (per_line - len(part))
                    row = np.hstack([label] + part)
                    rows.append(row)
                    rows.append(np.full((2 if line + per_line < len(tiles) else 6, row.shape[1], 3), 0, np.uint8))
                listed.append({"start": clip_start, "frames": stamps})
            name = f"sheets/s{number // per_sheet + 1:03d}.jpg"
            ok, data = cv2.imencode(".jpg", np.vstack(rows[:-1]), [cv2.IMWRITE_JPEG_QUALITY, layout["quality"]])
            if not ok:
                raise RuntimeError("could not encode a sheet")
            archive.writestr(name, data.tobytes())
            sheets.append({"sheet": name, "clips": listed})
        info = {"fight": folder.name, "video": {"width": width, "height": height},
                "stretch": [round(first, 3), round(last, 3)], "clip_seconds": CLIP_SECONDS,
                "clip_frames": layout["frames"], "sheets": sheets}
        archive.writestr("clips.json", json.dumps(info, indent=1))
        if include_track:
            archive.write(folder / "track.jsonl.gz", "track.jsonl.gz")
    return {"clips": len(starts), "sheets": len(sheets), "frames_read": len(frames)}


VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".wmv"}
SKIP_DIRS = {"outputs", "logs", "dataset", ".venv", "venv", "node_modules", ".git", "AppData", "__pycache__"}


def track_needs(track_path: Path) -> dict:
    """What the analysed video must have been: frame rate, length and at least this size."""
    times, boxes = [], []
    rate = None
    opener = gzip.open if str(track_path).endswith(".gz") else open
    with opener(track_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            times.append(float(record["time_seconds"]))
            if rate is None and record.get("source_frame") and float(record["time_seconds"]) > 1:
                rate = float(record["source_frame"]) / float(record["time_seconds"])
            for fighter in "AB":
                box = ((record.get(f"fighter_{fighter}") or {}).get("observation") or {}).get("box")
                if box:
                    boxes.append(box)
    edge = np.asarray(boxes, dtype=float) if boxes else np.zeros((1, 4))
    return {"last": max(times) if times else 0.0, "fps": rate,
            "min_width": float(edge[:, 2].max()), "min_height": float(edge[:, 3].max())}


def video_matches(path: Path, needs: dict) -> dict | None:
    """The video's size, rate and length when it can be the analysed one, else None."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()
    seconds = frames / fps if fps > 0 else 0.0
    if width + 2 < needs["min_width"] or height + 2 < needs["min_height"] or seconds + 1 < needs["last"]:
        return None
    if needs.get("fps") and fps and abs(fps - needs["fps"]) > max(0.6, 0.03 * fps):
        return None
    return {"width": width, "height": height, "fps": round(fps, 2), "seconds": round(seconds, 1)}


def video_places(job_dir: Path) -> list[Path]:
    """Where an analysed job's video may be: what its session names, the uploads
    folder, the WarriorIQ folder, and the usual Windows folders."""
    from core.config import UPLOADS

    named = []
    session = Path(job_dir) / "analysis-session.json"
    if session.exists():
        try:
            text = session.read_text(encoding="utf-8")
            named += [Path(v) for v in re.findall(r'"(?:video_path|original_path)"\s*:\s*"([^"]+)"', text)]
        except OSError:
            pass
    home = Path.home()
    roots = [Path(UPLOADS), PROJECT_ROOT] + [home / name for name in
                                             ("Videos", "Downloads", "Desktop", "Documents", "Pictures", "OneDrive")]
    return named + [root for root in roots if root.exists()]


def find_job_video(job_dir: Path, *, max_depth: int = 4) -> tuple[Path | None, list[tuple[Path, dict]]]:
    """The video an analysed job was made from: the best match and every match."""
    needs = track_needs(Path(job_dir) / "tracking.jsonl")
    seen, matches = set(), []

    def consider(path: Path) -> None:
        key = str(path).lower()
        if key in seen or path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
            return
        seen.add(key)
        info = video_matches(path, needs)
        if info:
            matches.append((path, info))

    def walk(folder: Path, depth: int) -> None:
        try:
            entries = list(folder.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_dir():
                if depth < max_depth and entry.name not in SKIP_DIRS and not entry.name.startswith("."):
                    walk(entry, depth + 1)
            else:
                consider(entry)

    for place in video_places(job_dir):
        if place.is_file():
            consider(place)
        elif place.is_dir():
            walk(place, 0)
    name = Path(job_dir).name.split("_")[0].lower()
    # The closest size first (the analysed copy, not a bigger or smaller one), then a name like the job's.
    matches.sort(key=lambda item: (item[1]["width"] - needs["min_width"], name not in item[0].name.lower()))
    return (matches[0][0] if matches else None), matches


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _job_track(job_dir: Path) -> Path | None:
    """A job's tracking: in the job folder, else its newest analysis run."""
    if (job_dir / "tracking.jsonl").is_file():
        return job_dir / "tracking.jsonl"
    runs = sorted((job_dir / ".runs").glob("*/tracking.jsonl"), key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


def analyses_of_video(video: Path, outputs: Path, own_fights: Path) -> list[tuple[str, Path]]:
    """Analyses this PC made from exactly this video, as ("job" | "fight", track file).

    Owner, 2026-12-22: the PC's outputs folder also holds customers' analyses,
    which are never exported. A job counts only when its session records this
    file's SHA-256 (or, for jobs from before that was recorded, this file's
    name); a marked fight folder only when its source.json names this file.
    Every one must also fit the video (size, frame rate, length).
    """
    found = []
    digest = None
    for session in Path(outputs).glob("*/analysis-session.json"):
        try:
            job = json.loads(session.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        track = _job_track(session.parent)
        recorded = job.get("source_video_sha256")
        if not track or (not recorded and str(job.get("original_name") or "") != video.name):
            continue
        # Size and length first: hashing a big download is only done for a job that could be it.
        if not video_matches(video, _needs(track)):
            continue
        if recorded:
            digest = digest or file_sha256(video)
            if recorded != digest:
                continue
        found.append(("job", track))
    for source in Path(own_fights).glob("*/source.json"):
        try:
            info = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        track = source.parent / "track.jsonl.gz"
        recorded = str(info.get("source_video_sha256") or "")
        if not track.is_file() or (not recorded and str(info.get("video") or "") != video.name):
            continue
        if recorded:
            # A track downloaded from the website (Download track): this exact file only.
            if not video_matches(video, _needs(track)):
                continue
            digest = digest or file_sha256(video)
            if recorded != digest:
                continue
        found.append(("fight", track))
    fitting = [(kind, track) for kind, track in found if video_matches(video, _needs(track))]
    return sorted(fitting, key=lambda item: -_samples(item[1]))   # the longest analysis first


_NEEDS: dict[str, dict] = {}


def _needs(track: Path) -> dict:
    if str(track) not in _NEEDS:
        _NEEDS[str(track)] = track_needs(track)
    return _NEEDS[str(track)]


def videos_in(folders: list[Path], max_depth: int = 3) -> list[Path]:
    """Every video file in these folders and their subfolders."""
    found = []

    def walk(folder: Path, depth: int) -> None:
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_dir():
                if depth < max_depth and entry.name not in SKIP_DIRS and not entry.name.startswith("."):
                    walk(entry, depth + 1)
            elif entry.suffix.lower() in VIDEO_SUFFIXES:
                found.append(entry)

    for folder in folders:
        if folder.is_dir():
            walk(folder, 0)
    return found


def _samples(track: Path) -> int:
    opener = gzip.open if str(track).endswith(".gz") else open
    with opener(track, "rt", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def export_videos(videos: list[Path], layout: dict | None, include_track: bool, *,
                  searched: bool = False) -> list[str]:
    """Sheets for each video from the analysis this PC made of it; one line per video.

    ``searched``: the videos were found by looking through folders, not dragged
    on, so videos with no analysis are only counted, and fights already
    exported (their zip is in logs) are not done again.
    """
    from core.config import OUTPUTS

    own_fights = PROJECT_ROOT / "dataset" / "public" / "own_fights"
    lines = []
    unanalysed = 0
    for video in videos:
        analyses = analyses_of_video(video, OUTPUTS, own_fights)
        if not analyses:
            unanalysed += 1
            if not searched:
                lines.append(f"{video.name}: no analysis of this video on this PC")
            continue
        kind, track = analyses[0]
        name = (track.parent if kind == "fight" else
                track.parent if track.parent.parent.name != ".runs" else track.parent.parent.parent).name
        done = PROJECT_ROOT / "logs" / f"strike-clips-{name}{'-sharp' if layout is SHARP else ''}.zip"
        if searched and done.exists():
            lines.append(f"{video.name}: already exported as {done.name}")
            continue
        print(f"Exporting {video} ...")
        kind, track = analyses[0]
        if kind == "job":
            job_dir = track.parent if track.parent.parent.name != ".runs" else track.parent.parent.parent
            folder = own_fights / job_dir.name
            folder.mkdir(parents=True, exist_ok=True)
            with open(track, "rb") as raw, gzip.open(folder / "track.jsonl.gz", "wb") as packed:
                packed.write(raw.read())
        else:
            folder = track.parent
        out = PROJECT_ROOT / "logs" / f"strike-clips-{folder.name}{'-sharp' if layout is SHARP else ''}.zip"
        result = export(folder, video, out, layout=layout, include_track=include_track)
        lines.append(f"{video.name}: {out.name} ({out.stat().st_size / 1e6:.0f} MB, {result['clips']} clips)")
    if searched:
        lines.append(f"{unanalysed} other video(s) in the searched folders have no analysis on this PC.")
    return lines


def main(argv: list[str] | None = None) -> int:
    from tools.ai_strike_key import sort_inputs

    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("inputs", nargs="*", type=Path,
                        help="the fight's folder (or its export zip from the strike-marks page) and its video; "
                             "with --job the video is looked for when it is not given")
    parser.add_argument("--start", type=float, help="first second (default: the marked stretch, else the track)")
    parser.add_argument("--end", type=float, help="last second")
    parser.add_argument("--sharp", action="store_true",
                        help="12 frames per clip in bigger, tighter tiles, 3 clips to a sheet, no A/B names")
    parser.add_argument("--job", help="an analysed job's name in the outputs folder: use its tracking "
                                      "(for a fight that has no marks)")
    parser.add_argument("--include-track", action="store_true",
                        help="put the fight's track.jsonl.gz in the zip too, so the sheets can be scored")
    parser.add_argument("--from-videos", action="store_true",
                        help="the inputs are fight videos: export each from the analysis this PC made of it")
    args = parser.parse_args(argv)
    if args.from_videos:
        videos = [path for path in args.inputs if path.is_file()]
        searched = not videos
        if searched:
            # Owner, 2026-12-22: "The 2, 3, 4 and 5 files are in the Downloads folder.
            # Find them" - a double-click looks there (and in Videos and Desktop).
            home = Path.home()
            folders = [home / "Downloads", home / "Videos", home / "Desktop"]
            print("Looking for your fight videos in " + ", ".join(str(f) for f in folders) + " ...")
            videos = videos_in(folders)
            # Tracks downloaded from the website's strike-marks page (the PC
            # deletes its own copy once the website has it).
            from tools.ai_strike_key import unpack_export

            for archive in (path for folder in folders if folder.is_dir()
                            for path in folder.glob("strike-*.zip") if path.name.startswith(("strike-track-",
                                                                                              "strike-marks-"))):
                try:
                    unpack_export(archive, PROJECT_ROOT / "dataset" / "public" / "own_fights")
                except (OSError, ValueError, zipfile.BadZipFile):
                    print(f"Could not read {archive.name}")
        lines = export_videos(videos, SHARP if args.sharp else None, args.include_track, searched=searched)
        summary = PROJECT_ROOT / "logs" / "more-fights.txt"
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        print(f"Send every strike-clips zip listed above, or {summary.name} if none was made.")
        return 0
    folder, video = sort_inputs(args.inputs)
    if args.job:
        from core.config import OUTPUTS

        job_dir = OUTPUTS / args.job
        if not (job_dir / "tracking.jsonl").exists():
            near = sorted(p.name for p in OUTPUTS.glob("*") if args.job.split("_")[0].lower() in p.name.lower())
            print(f"No analysed job named {args.job} with a tracking.jsonl in {OUTPUTS}."
                  + (f" Similar names: {', '.join(near)}" if near else ""))
            return 2
        folder = fight_folder_from_job(job_dir, PROJECT_ROOT / "dataset" / "public" / "own_fights")
    if folder is None or not (folder / "track.jsonl.gz").exists():
        print("Give the fight's folder (with track.jsonl.gz) and its video.")
        return 2
    if video is None and args.job:
        # Owner, 2026-12-21: "Where is the Athens fight? I cannot find the file."
        print("Looking for the video this job was analysed from (this can take a minute)...")
        video, matches = find_job_video(OUTPUTS / args.job)
        for path, info in matches:
            print(f"  found {path} ({info['width']}x{info['height']}, {info['fps']} fps, {info['seconds']} s)")
        if video is None:
            needs = track_needs(OUTPUTS / args.job / "tracking.jsonl")
            print(f"No video on this PC matches job {args.job}: it needs at least "
                  f"{needs['min_width']:.0f}x{needs['min_height']:.0f}, about {needs['fps'] or 0:.0f} fps, "
                  f"{needs['last']:.0f} s or longer. Drag the video onto the .bat if it is somewhere else.")
            return 2
        print(f"Using {video}")
    if video is None:
        print("Give the fight's video too.")
        return 2
    suffix = "-sharp" if args.sharp else ""
    out = PROJECT_ROOT / "logs" / f"strike-clips-{folder.name}{suffix}.zip"
    result = export(folder, video, out, args.start, args.end, SHARP if args.sharp else None,
                    include_track=args.include_track)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB): {result['clips']} clips on "
          f"{result['sheets']} sheets.")
    print("Send that file in the chat.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
