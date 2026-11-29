"""One tracked pose per fighter for the share card (2026-11-29).

The story card (static/share_card.js) carries no video frame on purpose: the
opponent did not agree to be posted and a frame could show a minor. A
skeleton is different: seventeen points from WarriorIQ's own pose tracking,
drawn as lines on a plain background, with no face, kit or place in it. It
shows what WarriorIQ does - it tracked you - without showing anyone.

The pose chosen is the fighter's clearest striking moment: every body joint
seen, and the widest reach between the wrists for the body's size. The points
are scaled to the pose's own box, so nothing about where in the frame, or
how big, the person was is kept.
"""

from __future__ import annotations

import json
from pathlib import Path

BODY = range(5, 17)          # shoulders to ankles (COCO keypoints)
MIN_CONFIDENCE = 0.5
MAX_LINES = 30000


def _score(points: list, conf: list) -> float | None:
    if any(conf[i] < MIN_CONFIDENCE for i in BODY):
        return None
    ys = [points[i][1] for i in BODY]
    height = max(ys) - min(ys)
    if height <= 1:
        return None
    reach = abs(points[9][0] - points[10][0])            # wrist to wrist
    return reach / height


def best_pose(tracking_path: Path, fighter: str) -> list | None:
    """17 [x, y] points in 0..1 (None where unseen) for the fighter's clearest striking pose."""
    best, best_score = None, -1.0
    try:
        with Path(tracking_path).open(encoding="utf-8") as handle:
            for number, line in enumerate(handle):
                if number >= MAX_LINES:
                    break
                try:
                    observation = (json.loads(line).get(f"fighter_{fighter}") or {}).get("observation") or {}
                except ValueError:
                    continue
                points, conf = observation.get("keypoints"), observation.get("keypoint_conf")
                if not points or not conf or len(points) < 17 or len(conf) < 17:
                    continue
                score = _score(points, conf)
                if score is not None and score > best_score:
                    best, best_score = (points, conf), score
    except OSError:
        return None
    if best is None:
        return None
    points, conf = best
    seen = [i for i in range(17) if conf[i] >= MIN_CONFIDENCE]
    xs, ys = [points[i][0] for i in seen], [points[i][1] for i in seen]
    size = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    left = min(xs) - (size - (max(xs) - min(xs))) / 2
    top = min(ys) - (size - (max(ys) - min(ys))) / 2
    return [[round((points[i][0] - left) / size, 3), round((points[i][1] - top) / size, 3)]
            if conf[i] >= MIN_CONFIDENCE else None for i in range(17)]
