"""Why a marked fight scores badly: the counter, the tap timing, or the A/B names (2026-12-12).

tools/benchmark_dense_strikes.py matches a counted strike to a marked one of
the same fighter within MATCH_SECONDS (0.35 s). A person tapping along at full
speed can be later than that, or can see "A" and "B" the other way round from
the tracking. Either makes a good counter look bad. This scores the same
counted strikes against the same marks several ways, so the three can be told
apart before anything in the analysis is changed:

  window     wider matching windows, same fighter
  swapped    the marks' A and B exchanged
  any        either fighter
  shift      every mark moved by a constant, to find a steady tap delay

    python tools/diagnose_strike_marks.py                 every fight in dataset/public/own_fights/
    python tools/diagnose_strike_marks.py <fight folder>

Nothing is changed or written; it only reads.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools import benchmark_dense_strikes as bench  # noqa: E402


def _matches(counted: list, labels: list, window: float, *, fighter: str = "same", shift: float = 0.0) -> int:
    """Real strikes found: each counted and each marked strike used once, nearest first."""
    swap = {"A": "B", "B": "A"}
    pairs = []
    for i, event in enumerate(counted):
        for j, label in enumerate(labels):
            who = label["fighter"] if fighter != "swapped" else swap.get(label["fighter"], label["fighter"])
            if fighter != "any" and who != event.fighter:
                continue
            gap = abs(float(event.peak_time) - (label["t"] + shift))
            if gap <= window:
                pairs.append((gap, i, j))
    used_i, used_j, found = set(), set(), 0
    for _, i, j in sorted(pairs):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            found += 1
    return found


def diagnose(fight: Path) -> list[str]:
    truth = bench.load_truth(fight)
    start, end = truth["covered"]
    spans = truth.get("unreadable") or []
    labels = [s for s in truth["strikes"] if start <= s["t"] <= end and not bench._inside(s["t"], spans)
              and s.get("sure", True)]
    events = bench.counted_events(bench.replay(fight / "track.jsonl.gz"), bench._fight_ruleset(fight))
    counted = [e for e in events if start <= float(e.peak_time) <= end and not bench._inside(float(e.peak_time), spans)]
    n_l, n_c = len(labels), len(counted)

    def line(name: str, found: int) -> str:
        precision = f"{found / n_c * 100:.0f}%" if n_c else "-"
        recall = f"{found / n_l * 100:.0f}%" if n_l else "-"
        return f"  {name:34} real {found:>3}   precision {precision:>4}   recall {recall:>4}"

    out = [f"{fight.name}: {n_l} marked, {n_c} counted, {end - start:.0f} s watched"]
    for side in ("A", "B"):
        out.append(f"  fighter {side}: marked {sum(1 for s in labels if s['fighter'] == side):>3}, "
                   f"counted {sum(1 for e in counted if e.fighter == side):>3}")
    out.append("  -- matching window, same fighter")
    for window in (bench.MATCH_SECONDS, 0.6, 1.0):
        out.append(line(f"within {window:.2f} s", _matches(counted, labels, window)))
    out.append("  -- A and B of the marks exchanged")
    for window in (bench.MATCH_SECONDS, 1.0):
        out.append(line(f"swapped, within {window:.2f} s", _matches(counted, labels, window, fighter="swapped")))
    out.append(line(f"either fighter, within {bench.MATCH_SECONDS:.2f} s",
                    _matches(counted, labels, bench.MATCH_SECONDS, fighter="any")))
    out.append("  -- every mark moved by a constant (same fighter, normal window)")
    shifts = [round(-1.0 + 0.1 * k, 1) for k in range(21)]
    scored = [(shift, _matches(counted, labels, bench.MATCH_SECONDS, shift=shift)) for shift in shifts]
    best = max(scored, key=lambda item: (item[1], -abs(item[0])))
    out.append("  " + "  ".join(f"{shift:+.1f}:{found}" for shift, found in scored))
    out.append(line(f"best shift {best[0]:+.1f} s", best[1]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("fight", nargs="?", help="one fight folder; default: every own fight")
    args = parser.parse_args()
    if args.fight:
        fights = [Path(args.fight)]
    else:
        root = PROJECT_ROOT / "dataset" / "public" / "own_fights"
        fights = [f for f in bench.dense_fights() if f.parent == root]
    if not fights:
        print("No marked fights found in dataset/public/own_fights/.")
        return 1
    for fight in fights:
        print("\n".join(diagnose(fight)))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
