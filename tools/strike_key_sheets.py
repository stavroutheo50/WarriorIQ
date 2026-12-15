"""Picture sheets of chosen fight moments, to be judged by Claude in the chat (2026-12-15).

tools/ai_strike_key.py asks a vision model through a paid API, and the owner
has no API credits. This makes the same pictures on the analysis PC with no
AI at all: for each moment in tools/strike_key_moments/<job>.json, six frames
0.2 s apart (0.6 s before to 0.4 s after), cropped to the two fighters, two
moments to a sheet. The owner drops the sheets into the chat, where Claude
says for each moment whether the fighter in blue and the fighter in red threw
a strike, without knowing which moments the strike counter counted.

The moments file holds only times, crop rectangles and codes. Which moments
were counted strikes is kept out of the repository so the judging stays blind.

    python tools/strike_key_sheets.py fight.mp4
    python tools/strike_key_sheets.py fight.mp4 --moments tools/strike_key_moments/2ec6d55ac83f.json

Sheets: logs/strike-key-sheets/. Nothing is sent anywhere and nothing is
analysed or changed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.ai_strike_key import read_frames  # noqa: E402

MOMENTS = PROJECT_ROOT / "tools" / "strike_key_moments"
TILE_HEIGHT = 280
PER_SHEET = 2


def moment_grid(frames: list, crop: list[int], code: str):
    """Six frames of one moment, cropped, in a 3 x 2 grid under a label bar."""
    import cv2
    import numpy as np

    height, width = frames[0].shape[:2]
    x1, y1, x2, y2 = crop
    pad = int(0.15 * max(x2 - x1, y2 - y1))
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(width, x2 + pad), min(height, y2 + pad)
    tiles = []
    for number, frame in enumerate(frames, 1):
        image = frame[y1:y2, x1:x2]
        scale = TILE_HEIGHT / max(1, image.shape[0])
        image = cv2.resize(image, (max(1, int(image.shape[1] * scale)), TILE_HEIGHT), interpolation=cv2.INTER_AREA)
        cv2.putText(image, str(number), (image.shape[1] - 26, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, str(number), (image.shape[1] - 26, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(image)
    tile_width = max(t.shape[1] for t in tiles)
    tiles = [np.hstack([t, np.zeros((TILE_HEIGHT, tile_width - t.shape[1], 3), np.uint8)]) for t in tiles]
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    bar = np.full((40, grid.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, code, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, grid])


def stack(grids: list):
    import numpy as np

    width = max(g.shape[1] for g in grids)
    padded = [np.hstack([g, np.zeros((g.shape[0], width - g.shape[1], 3), np.uint8)]) for g in grids]
    gap = np.zeros((16, width, 3), np.uint8)
    out = [padded[0]]
    for grid in padded[1:]:
        out += [gap, grid]
    return np.vstack(out)


def default_moments() -> Path | None:
    files = sorted(MOMENTS.glob("*.json"))
    return files[0] if len(files) == 1 else None


def main(argv: list[str] | None = None) -> int:
    import cv2

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", type=Path, help="the fight's video (drag it onto strike-key-sheets.bat)")
    parser.add_argument("--moments", type=Path, help="moments file (default: the one in tools/strike_key_moments/)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "logs" / "strike-key-sheets")
    parser.add_argument("--no-open", action="store_true", help="do not open the folder when done")
    args = parser.parse_args(argv)

    if not args.video or not args.video.is_file():
        print("Drag the fight's video onto strike-key-sheets.bat.")
        return 2
    moments_path = args.moments or default_moments()
    if moments_path is None or not moments_path.is_file():
        print("No moments file found in tools/strike_key_moments/.")
        return 2
    plan = json.loads(moments_path.read_text(encoding="utf-8"))
    offsets = [float(o) for o in plan["offsets"]]
    moments = plan["moments"]
    print(f"{len(moments)} moments from {moments_path.name}. Reading the video...", flush=True)
    frames = read_frames(args.video, [round(m["t"] + o, 3) for m in moments for o in offsets])

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("sheet_*.jpg"):
        old.unlink()
    grids, missing = [], []
    for moment in moments:
        stamps = [round(moment["t"] + o, 3) for o in offsets]
        if any(frames.get(s) is None for s in stamps):
            missing.append(moment["code"])
            continue
        grids.append(moment_grid([frames[s] for s in stamps], moment["crop"], moment["code"]))
    for number in range(0, len(grids), PER_SHEET):
        path = args.out / f"sheet_{number // PER_SHEET + 1:02d}.jpg"
        cv2.imwrite(str(path), stack(grids[number:number + PER_SHEET]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    sheets = (len(grids) + PER_SHEET - 1) // PER_SHEET
    if missing:
        print(f"Could not read {len(missing)} moments from this video: {', '.join(missing)}. Is it the right fight?")
    print(f"Wrote {sheets} sheets to {args.out}")
    print("Select them all (Ctrl+A) and drag them into the chat with Claude.")
    if not args.no_open and hasattr(os, "startfile"):
        os.startfile(str(args.out))  # opens the folder in Windows Explorer
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
