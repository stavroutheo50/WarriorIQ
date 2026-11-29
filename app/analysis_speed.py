"""Where analysis time goes, across the latest real runs (owner, 2026-11-26).

A competitor answers in about 30 seconds; a WarriorIQ analysis takes about as
long as the video, because it tracks both fighters through every frame. The
rule (AGENTS.md) is to cut only measured waste, never quality, so the first
step is the measurement. Every report already records its own stage timings
(core/analyzer.py, report["performance"]["stage_seconds"]); this reads the
newest ones back and gives the median of each stage, so the slow stage can be
seen on the admin page without a special test run. Read-only.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

STAGE_LABELS = {
    "footage_check_and_backward_pass": "Footage check and backward identity pass",
    "setup_before_sweep": "Loading models and seeding who is who",
    "sam_sweep": "Identity sweep (SAM2)",
    "before_frame_pass": "Between the sweep and the frame pass",
    "frame_pass": "Frame pass: pose, tracking and actions",
    "after_frame_pass": "Rounds, scoring and the report",
}


def _report_files(outputs: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in ("*/report.json", "*/*/report.json", "*/*/*/report.json"):
        files.extend(outputs.glob(pattern))
    return files


def summary(outputs: Path, limit: int = 20) -> dict:
    """Median seconds per stage over the newest ``limit`` analysed reports."""
    runs = []
    try:
        files = sorted(_report_files(Path(outputs)), key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        files = []
    for path in files:
        if len(runs) >= limit:
            break
        try:
            performance = (json.loads(path.read_text(encoding="utf-8")) or {}).get("performance") or {}
        except (OSError, ValueError):
            continue
        stages = performance.get("stage_seconds")
        video = float(performance.get("segment_duration_seconds") or 0.0)
        total = float(performance.get("analysis_seconds") or 0.0)
        if not isinstance(stages, dict) or video <= 0 or total <= 0:
            continue
        runs.append({"stages": stages, "video": video, "total": total, "compute": performance.get("gpu")})
    if not runs:
        return {"runs": 0, "stages": []}
    total = statistics.median(run["total"] for run in runs)
    rows = []
    for key, label in STAGE_LABELS.items():
        values = [float(run["stages"].get(key) or 0.0) for run in runs]
        seconds = statistics.median(values)
        rows.append({"key": key, "label": label, "seconds": round(seconds, 1),
                     "share": round(100 * seconds / total) if total else 0})
    return {
        "runs": len(runs),
        "median_video_seconds": round(statistics.median(run["video"] for run in runs), 1),
        "median_analysis_seconds": round(total, 1),
        "median_ratio": round(statistics.median(run["total"] / run["video"] for run in runs), 2),
        "stages": sorted(rows, key=lambda row: row["seconds"], reverse=True),
    }
