"""Re-track a marked fight at a denser frame rate, to measure what sampling costs the strike count (2026-12-12).

The owner's first marked fight (86 strikes in 214 s of K1-light sparring) was
tracked at 6 frames a second: the realtime budget sampled down to its floor
(core/config.py min_tracking_fps). A punch in a combination lasts about a
sixth of a second, so at that rate most get one frame or none, and the two
fighters' strikes in an exchange land on the same frame. config.py says to
revisit the floor "the moment strike timing starts being measured" - this is
that measurement.

This runs the real analysis again over the same stretch of the same video at
a fixed stride (WARRIORIQ_FORCE_STRIDE), starting from the same two fighters
(their boxes in the existing track's first frame), and writes a sibling
folder with the new track and the same marks:

    python tools/retrack_marked_fight.py dataset/public/own_fights/2ec6d55ac83f_1 --video "C:/path/fight.mp4"
    python tools/retrack_marked_fight.py <fight folder> --video <file> --stride 1
    python tools/benchmark_dense_strikes.py
    python tools/diagnose_strike_marks.py

The new folder is <fight>_s<stride>, so the benchmark scores both side by
side. Nothing in the analysis or its settings is changed; the stride applies
to this run only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def first_boxes(track: Path) -> tuple[float, list[float], list[float]]:
    """The time and both fighters' boxes in the first frame where both were seen."""
    with gzip.open(track, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            a = (record["fighter_A"].get("observation") or {}).get("box")
            b = (record["fighter_B"].get("observation") or {}).get("box")
            if a and b:
                return float(record["time_seconds"]), [float(v) for v in a], [float(v) for v in b]
    raise RuntimeError(f"{track} has no frame with both fighters")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("fight", type=Path, help="the marked fight's folder (track.jsonl.gz, strikes.json, source.json)")
    parser.add_argument("--video", type=Path, required=True, help="the fight's original video file")
    parser.add_argument("--stride", type=int, default=2,
                        help="analyse every Nth frame (2 on a 30 fps video is 15 a second; default 2)")
    args = parser.parse_args(argv)
    fight, video = args.fight.resolve(), args.video.resolve()
    if not video.is_file():
        print(f"Video not found: {video}")
        return 1
    if args.stride < 1:
        print("--stride must be 1 or more")
        return 1

    # Settings are read when core is imported: set them for this run first.
    os.environ["WARRIORIQ_FORCE_STRIDE"] = str(args.stride)
    sys.path.insert(0, str(ROOT))
    from core.analyzer import analyze
    from core.config import OUTPUTS
    from core.types import AnalysisRequest

    source = json.loads((fight / "source.json").read_text(encoding="utf-8"))
    truth = json.loads((fight / "strikes.json").read_text(encoding="utf-8"))
    start, a_box, b_box = first_boxes(fight / "track.jsonl.gz")
    end = float(truth["covered"][1])
    name = f"{fight.name}_s{args.stride}"
    print(f"Tracking {video.name} from {start:.1f} s to {end:.1f} s, every {args.stride} frame(s)...", flush=True)
    analyze(AnalysisRequest(
        video_path=str(video), fighter_a_box=a_box, fighter_b_box=b_box, original_name=name,
        fight_type="sparring", ruleset=str(source.get("ruleset") or "K1"), start_seconds=start,
        selection_seconds=start, end_seconds=end, round_count=1, round_duration_seconds=max(1.0, end - start),
        break_duration_seconds=0, job_id=name, profile_id=1, persist_result=False), lambda _patch: None)

    out = fight.parent / name
    out.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS / name / "tracking.jsonl", "rb") as raw, gzip.open(out / "track.jsonl.gz", "wb") as packed:
        shutil.copyfileobj(raw, packed)
    for file in ("strikes.json", "strikes.human.json"):
        if (fight / file).exists():
            shutil.copyfile(fight / file, out / file)
    (out / "source.json").write_text(json.dumps({**source, "retracked_from": fight.name, "stride": args.stride,
                                                 "video_file": video.name}, indent=1), encoding="utf-8")
    with gzip.open(out / "track.jsonl.gz", "rt", encoding="utf-8") as handle:
        times = [json.loads(line)["time_seconds"] for line in handle]
    rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
    print(f"Wrote {out} - {len(times)} frames, {rate:.1f} a second. Now run tools/benchmark_dense_strikes.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
