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
import re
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


def _backtrack_split(report: dict) -> dict:
    """Where the backward identity pass spent its time.

    The analyser files the hand-off under tracking.identity_seed.backtrack and
    video.analysed_span.backtrack (core/analyzer.py); this used to read
    tracking.backtrack, which no report has, so the admin table never showed.
    """
    tracking = report.get("tracking") or {}
    for handoff in ((tracking.get("identity_seed") or {}).get("backtrack"),
                    (((report.get("video") or {}).get("analysed_span") or {}).get("backtrack")),
                    tracking.get("backtrack")):
        if isinstance(handoff, dict) and isinstance(handoff.get("time_split"), dict):
            return handoff["time_split"]
    return {}


def _before_analysis(report: dict, stages: dict) -> dict | None:
    """What the "footage check and backward pass" stage held on one fight.

    The stage is everything before the forward pass that counts
    (core/analyzer.py budget_spent_before), so it holds more than its name:
    the footage check, the backward pass itself, and - when the fighters were
    not on the boxes drawn once the forward pass reached the picked frame -
    the first forward pass, stopped there and started again from the picked
    frame (analysed span "unverified"; that run keeps no hand-off). Read from
    what every report already records, so it shows on existing fights.
    """
    seconds = float(stages.get("footage_check_and_backward_pass") or 0.0)
    if seconds <= 0:
        return None
    span = (report.get("video") or {}).get("analysed_span") or {}
    if span.get("excluded_reason") == "unverified":
        return {"stage": seconds, "restarted": True, "backward": None}
    tracking = report.get("tracking") or {}
    handoff = ((tracking.get("identity_seed") or {}).get("backtrack")
               or span.get("backtrack") or tracking.get("backtrack") or {})
    spent = handoff.get("seconds_spent") if isinstance(handoff, dict) else None
    backward = float(spent) if isinstance(spent, (int, float)) else None
    return {"stage": seconds, "restarted": False, "backward": backward}


def _before_summary(runs: list[dict]) -> dict | None:
    """Medians of _before_analysis over the runs that had the stage at all."""
    held = [run["before"] for run in runs if run.get("before")]
    if not held:
        return None

    def median(values: list[float]) -> float | None:
        return round(statistics.median(values), 1) if values else None

    restarted = [item["stage"] for item in held if item["restarted"]]
    followed = [item for item in held if not item["restarted"] and item["backward"] is not None]
    return {
        "fights": len(held),
        "restarted": len(restarted),
        "restarted_seconds": median(restarted),
        "followed": len(followed),
        "followed_seconds": median([item["stage"] for item in followed]),
        "backward_seconds": median([item["backward"] for item in followed]),
        "rest_seconds": median([max(0.0, item["stage"] - item["backward"]) for item in followed]),
    }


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
            report = json.loads(path.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            continue
        performance = report.get("performance") or {}
        stages = performance.get("stage_seconds")
        video = float(performance.get("segment_duration_seconds") or 0.0)
        total = float(performance.get("analysis_seconds") or 0.0)
        if not isinstance(stages, dict) or video <= 0 or total <= 0:
            continue
        report_tracking = report.get("tracking") or {}
        runs.append({"stages": stages, "video": video, "total": total, "compute": performance.get("gpu"),
                     "per_frame": performance.get("frame_pass_breakdown_per_frame") or {},
                     "backtrack": _backtrack_split(report),
                     "before": _before_analysis(report, stages),
                     # Which pose model ran (a TensorRT .engine or the .pt
                     # checkpoint) and at what size: the frame pass's main cost.
                     "model": re.split(r"[\\/]", str(performance.get("pose_model") or ""))[-1],
                     "imgsz": performance.get("final_imgsz"),
                     "joint_providers": performance.get("joint_model_providers"),
                     "search": performance.get("missing_fighter_search_split"),
                     "source_video": performance.get("source_video"),
                     "sam": performance.get("sam_sweep_breakdown") or {},
                     "slowdown": performance.get("slowdown")})
    if not runs:
        return {"runs": 0, "stages": []}
    total = statistics.median(run["total"] for run in runs)
    rows = []
    for key, label in STAGE_LABELS.items():
        values = [float(run["stages"].get(key) or 0.0) for run in runs]
        seconds = statistics.median(values)
        rows.append({"key": key, "label": label, "seconds": round(seconds, 1),
                     "share": round(100 * seconds / total) if total else 0,
                     # The newest fight alone, so a change shows after one run
                     # rather than once it is the median of twenty.
                     "newest": round(float(runs[0]["stages"].get(key) or 0.0), 1)})

    def medians(field: str, scale: float) -> list[dict]:
        keys = sorted({key for run in runs for key in (run[field] or {})})
        rows = []
        for key in keys:
            values = [float(run[field][key]) for run in runs
                      if isinstance((run[field] or {}).get(key), (int, float))]
            if values:
                latest = (runs[0][field] or {}).get(key)
                rows.append({"key": key, "value": round(statistics.median(values) * scale, 1),
                             "newest": round(float(latest) * scale, 1) if isinstance(latest, (int, float)) else None})
        return sorted(rows, key=lambda row: row["value"], reverse=True)

    return {
        # Inside the frame pass, in milliseconds per analysed frame, and inside
        # the backward pass, in seconds: where to look once a stage is known.
        "frame_steps_ms": medians("per_frame", 1000.0),
        "backtrack_steps_s": medians("backtrack", 1.0),
        "before_analysis": _before_summary(runs),
        "compute": sorted({str(run["compute"]) for run in runs if run["compute"]}),
        "models": [{"name": name, "runs": sum(1 for run in runs if run["model"] == name),
                    "engine": name.endswith(".engine")}
                   for name in sorted({run["model"] for run in runs if run["model"]})],
        "median_imgsz": (round(statistics.median(int(run["imgsz"]) for run in runs
                                                 if isinstance(run["imgsz"], (int, float))))
                         if any(isinstance(run["imgsz"], (int, float)) for run in runs) else None),
        "runs": len(runs),
        # Where the joint model ran on the newest run that says (2026-12-05).
        # Inside the missing-fighter search, the newest fight that says (2026-12-14).
        # The newest fight's video, and how long the frame pass waited for the
        # SAM2 sweep running beside it (core/sam_recovery.py SweepInBackground).
        "newest_video": runs[0]["source_video"] if isinstance(runs[0]["source_video"], dict) else None,
        "newest_sam": ({"in_background": runs[0]["sam"].get("in_background"),
                        "frame_pass_waited": runs[0]["sam"].get("frame_pass_waited")}
                       if runs[0]["sam"].get("in_background") is not None else None),
        "newest_slowdown": runs[0]["slowdown"] if isinstance(runs[0]["slowdown"], dict) else None,
        "search_split": next((run["search"] for run in runs if isinstance(run["search"], dict)), None),
        "joint_device": next((("GPU" if "CUDAExecutionProvider" in run["joint_providers"] else "CPU")
                              for run in runs if run["joint_providers"]), None),
        "median_video_seconds": round(statistics.median(run["video"] for run in runs), 1),
        "median_analysis_seconds": round(total, 1),
        "median_ratio": round(statistics.median(run["total"] / run["video"] for run in runs), 2),
        "newest": {"analysis_seconds": round(runs[0]["total"], 1), "video_seconds": round(runs[0]["video"], 1),
                   "ratio": round(runs[0]["total"] / runs[0]["video"], 2)},
        "stages": sorted(rows, key=lambda row: row["seconds"], reverse=True),
    }
