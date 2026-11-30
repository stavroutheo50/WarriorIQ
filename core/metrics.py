from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from core import guard as guard_measure
from core.config import SETTINGS
from core.fight_numbers import movement_numbers
from core.types import DefenseEvent, PersonObservation, StrikeEvent

L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_ANKLE, R_ANKLE = 15, 16


def _p(kp, idx):
    if kp is None or len(kp) <= idx:
        return None
    p = np.asarray(kp[idx], dtype=np.float32)[:2]
    return p if p[0] > 0 and p[1] > 0 else None


def ring_frame(points) -> tuple[np.ndarray, float] | None:
    """The middle of the area this fight used, and how far out its edge is.

    Taken from the extent of where the fighters went (5th to 95th percentile,
    so one stray detection cannot stretch it), not from the average of their
    positions. The average of two fighters' positions is simply the point
    between them, so every fighter measured against it sat about the same
    distance away as their opponent - and dividing by the average distance of
    everybody then forced the pair to average 50%. That is why "Held the
    centre" read 50-52% for both fighters on every bout checked.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or len(points) < 10:
        return None
    low = np.percentile(points, 5, axis=0)
    high = np.percentile(points, 95, axis=0)
    radius = float(np.max(high - low)) / 2.0
    if radius < 1e-6:
        return None
    return (low + high) / 2.0, radius


def _center(box):
    if box is None:
        return None
    x1, y1, x2, y2 = map(float, box)
    return np.asarray([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)


def _body(obs: PersonObservation | None) -> float:
    if obs is None:
        return 100.0
    kp = obs.keypoints
    ls, rs, lh, rh = (_p(kp, i) for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP))
    if all(x is not None for x in (ls, rs, lh, rh)):
        torso = float(np.linalg.norm((ls + rs) / 2 - (lh + rh) / 2))
        if torso > 5:
            return torso * 2.15
    return max(20.0, float(obs.box[3] - obs.box[1]))


class MetricsAccumulator:
    def __init__(self, width: int, height: int):
        self.width = max(1, width)
        self.height = max(1, height)
        self.frames = {"A": 0, "B": 0}
        self.visible = {"A": 0, "B": 0}
        self.last_center = {"A": None, "B": None}
        self.last_time = {"A": None, "B": None}
        self.movement = {"A": 0.0, "B": 0.0}
        self.pressure_samples = {"A": [], "B": []}
        # Where each fighter actually stood, so the middle of the fight can be
        # worked out from the fight rather than assumed to be the middle of the
        # camera frame.
        self.positions = {"A": [], "B": []}
        self.guard_samples = {"A": [], "B": []}
        self.balance_samples = {"A": [], "B": []}
        # The same readings kept with the moment they came from. A coaching
        # claim that says "Guard 39%" and points at nothing is a number a coach
        # cannot check; with these it can name the seconds to watch. Pressure
        # and position were already timed for round judging - guard and balance
        # were not, which is why every movement claim shipped with an empty
        # evidence list while the report template had the buttons ready.
        self.timed_guard = {"A": [], "B": []}
        # Frames with the fighter in view but no guard reading, by reason
        # (core/guard.py reading): too small in the picture, or not clear.
        self.guard_rejected = {"A": Counter(), "B": Counter()}
        self.timed_balance = {"A": [], "B": []}
        self.round_frames = defaultdict(lambda: {"A": 0, "B": 0})
        self.round_visible = defaultdict(lambda: {"A": 0, "B": 0})
        # When each fighter was and was not visible, so per-round evidence can
        # be rebuilt once the real round structure is known. See rebucket_rounds.
        self._presence: list[tuple[float, str, bool]] = []
        # Position and pressure with the second they happened, so each round can
        # be judged separately on ring generalship and effective aggression.
        self.timed_positions: list[tuple[float, str, float, float]] = []
        self.timed_pressure: list[tuple[float, str, float]] = []
        # Every reading of one frame together, for the plain numbers in
        # core/fight_numbers.py: seconds in the middle, moving forward, at
        # each distance, with the hands down.
        self.timeline: dict[str, list[dict]] = {"A": [], "B": []}
        self._rounds = None

    def rebucket_rounds(self, rounds) -> None:
        """Re-assign per-round pose evidence after the rounds are detected.

        The round number passed to update() comes from the schedule the fight
        started with, and the real structure is only known once the whole fight
        has been watched. Without rebuilding here, a fight detected as two
        rounds reported two rounds on the scorecard and one in the evidence
        table, which reads as a bug in the report rather than a difference in
        when two numbers were worked out.

        Samples inside a detected break belong to no round and are dropped:
        coverage during a break says nothing about how well the fight was seen.
        """
        from core.video import round_at_time

        self._rounds = list(rounds)
        self.round_frames = defaultdict(lambda: {"A": 0, "B": 0})
        self.round_visible = defaultdict(lambda: {"A": 0, "B": 0})
        for seconds, fighter, visible in self._presence:
            spec = round_at_time(rounds, seconds)
            if spec is None:
                continue
            self.round_frames[spec.number][fighter] += 1
            if visible:
                self.round_visible[spec.number][fighter] += 1

    def update(self, fighter: str, seconds: float, round_number: int | None, obs: PersonObservation | None, opponent: PersonObservation | None):
        self.frames[fighter] += 1
        self._presence.append((float(seconds), fighter, obs is not None))
        if round_number is not None:
            self.round_frames[round_number][fighter] += 1
        if obs is None:
            return
        self.visible[fighter] += 1
        if round_number is not None:
            self.round_visible[round_number][fighter] += 1

        center = _center(obs.box)
        opp_center = _center(opponent.box) if opponent is not None else None
        body = _body(obs)
        previous_center = self.last_center[fighter]
        previous_time = self.last_time[fighter]
        sample = {"t": float(seconds), "x": float(center[0]), "y": float(center[1]), "body": float(body),
                  "guard": None, "balance": None, "toward": None, "speed": None, "gap": None}
        if opp_center is not None:
            sample["gap"] = float(np.linalg.norm(opp_center - center)) / max(1.0, (body + _body(opponent)) / 2.0)
        if previous_center is not None and previous_time is not None and seconds > previous_time:
            delta = center - previous_center
            self.movement[fighter] += float(np.linalg.norm(delta)) / body
            sample["speed"] = float(np.linalg.norm(delta)) / body / (float(seconds) - float(previous_time))
            if opp_center is not None:
                to_opp = opp_center - previous_center
                nd, nv = float(np.linalg.norm(to_opp)), float(np.linalg.norm(delta))
                if nd > 1e-6 and nv > 1e-6:
                    toward = float(np.dot(delta / nv, to_opp / nd))
                    sample["toward"] = toward
                    self.pressure_samples[fighter].append(toward)
                    # Same reading, kept with its timestamp so a round can be
                    # judged on it. See core/generalship.py.
                    self.timed_pressure.append((float(seconds), fighter, toward))

        self.positions[fighter].append(np.asarray(center, dtype=np.float32))
        self.timed_positions.append((float(seconds), fighter, float(center[0]), float(center[1])))

        kp = obs.keypoints
        # Wrist to chin over shoulder width, confidence- and size-gated; one
        # definition, in core/guard.py.
        value, rejected = guard_measure.reading(kp, getattr(obs, "keypoint_conf", None))
        if value is not None:
            sample["guard"] = value
            self.guard_samples[fighter].append(value)
            self.timed_guard[fighter].append((float(seconds), value))
        else:
            self.guard_rejected[fighter][rejected] += 1

        ls, rs, lh, rh, la, ra = (_p(kp, i) for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_ANKLE, R_ANKLE))
        if all(x is not None for x in (ls, rs, lh, rh)):
            shoulder_tilt = abs(float(ls[1] - rs[1])) / body
            hip_tilt = abs(float(lh[1] - rh[1])) / body
            base = float(np.linalg.norm(la - ra)) / body if la is not None and ra is not None else 0.22
            base_score = 1.0 - min(1.0, abs(base - 0.28) / 0.35)
            tilt_score = 1.0 - min(1.0, (shoulder_tilt + hip_tilt) / 0.35)
            value = 0.55 * tilt_score + 0.45 * base_score
            sample["balance"] = value
            self.balance_samples[fighter].append(value)
            self.timed_balance[fighter].append((float(seconds), value))

        self.timeline[fighter].append(sample)
        self.last_center[fighter] = center
        self.last_time[fighter] = seconds

    @staticmethod
    def _extremes(samples, want_low: bool, limit: int = 4, apart: float = 3.0) -> list[float]:
        """The moments that best evidence a claim, spread out across the bout.

        Spread matters: the lowest four guard readings are usually four frames
        of the same exchange, which shows a coach one moment four times. Anything
        within `apart` seconds of a moment already chosen is skipped.
        """
        if not samples:
            return []
        # Filtering these by the identity manager's own confidence was tried
        # and changed nothing: it scores around 0.7 when it is wrong as readily
        # as when it is right, which is the same reason no threshold downstream
        # can catch a referee. 4 of 20 cited moments land on the wrong fighter
        # either way, and that is the identity error rate showing through
        # rather than anything this picker can fix.
        ordered = sorted(samples, key=lambda row: row[1], reverse=not want_low)
        picked: list[float] = []
        for row in ordered:
            seconds = row[0]
            if any(abs(seconds - chosen) < apart for chosen in picked):
                continue
            picked.append(round(float(seconds), 2))
            if len(picked) >= limit:
                break
        return sorted(picked)

    def _moments(self, fighter: str, guard: dict | None = None) -> dict:
        """Where to look, per movement measurement, at both ends.

        Guard moments are when the hands came down and when they were held up
        (core/guard.py), not the lowest and highest readings: four of the
        lowest readings were marked "Your guard dropped" on fighters whose
        hands were never counted as down.
        """
        timed_footwork = []
        previous = None
        for seconds, who, x, y in self.timed_positions:
            if who != fighter:
                continue
            if previous is not None and seconds > previous[0]:
                step = float(np.hypot(x - previous[1], y - previous[2])) / max(1e-6, seconds - previous[0])
                timed_footwork.append((seconds, step))
            previous = (seconds, x, y)
        sources = {
            "balance_index": self.timed_balance[fighter],
            "pressure_index": [(t, v) for t, who, v in self.timed_pressure if who == fighter],
            "footwork_body_lengths_per_second": timed_footwork,
        }
        moments = {
            key: {"low": self._extremes(values, True), "high": self._extremes(values, False)}
            for key, values in sources.items()
        }
        moments["guard_index"] = {"low": list(guard["drops"]), "high": list(guard["held"])} if guard else {"low": [], "high": []}
        return moments

    @staticmethod
    def _spread(samples, block_seconds: float = 2.0) -> dict | None:
        """How sure the average of one measurement is, for comparing fighters.

        Frames a few hundredths of a second apart are the same moment measured
        again, so a standard error over frames would claim far more certainty
        than the footage holds. Readings are averaged in two-second blocks
        first and the error is taken over the blocks. core/coaching.py only
        calls one fighter ahead of the other when the gap clears this.
        """
        blocks: dict[int, list[float]] = {}
        for seconds, value in samples:
            blocks.setdefault(int(float(seconds) // block_seconds), []).append(float(value))
        means = [float(np.mean(values)) for values in blocks.values()]
        if len(means) < 2:
            return None
        return {
            "blocks": len(means),
            "standard_error": float(np.std(means, ddof=1) / np.sqrt(len(means))),
        }

    def _center_control(self, fighter: str) -> float | None:
        """How much of the fight this fighter spent in the middle of it.

        The middle is taken from where the two fighters actually went, not from
        the centre of the picture. A tournament camera covers a whole hall, so
        the mat is only part of the frame and frame-centre is not ring-centre:
        measured that way both fighters on one bout scored 0.769 and 0.771,
        which says nothing about either of them.

        Scored against the spread of the fight itself, so it means the same on
        a tight ring shot and a wide hall shot.
        """
        mine = self.positions.get(fighter) or []
        everyone = [point for side in ("A", "B") for point in (self.positions.get(side) or [])]
        if not mine or len(everyone) < 10:
            return None
        frame = ring_frame(np.stack(everyone))
        if frame is None:
            return None
        middle, radius = frame
        distances = np.linalg.norm(np.stack(mine) - middle, axis=1)
        # 1.0 is dead centre of the area used; 0.0 is at or beyond its edge.
        return float(np.mean(np.clip(1.0 - distances / radius, 0.0, 1.0)))

    def _numbers(self, fighter: str, guard: dict | None = None) -> dict | None:
        everyone = [point for side in ("A", "B") for point in (self.positions.get(side) or [])]
        frame = ring_frame(np.stack(everyone)) if len(everyone) >= 10 else None
        middle, radius = frame if frame is not None else (None, None)
        round_of = None
        if self._rounds:
            from core.video import round_at_time

            def round_of(seconds: float) -> int | None:
                spec = round_at_time(self._rounds, seconds)
                return spec.number if spec is not None and spec.selected else None
        return movement_numbers(self.timeline[fighter], middle, radius, round_of, guard=guard)

    @staticmethod
    def _attack_stats(fighter: str, events: list[StrikeEvent]) -> dict:
        own = [e for e in events if e.fighter == fighter]
        attempts = len(own)
        landed = sum(e.outcome in {"clean", "likely_landed"} for e in own)
        blocked = sum(e.outcome == "blocked" for e in own)
        checked = sum(e.outcome == "checked" for e in own)
        missed = sum(e.outcome == "missed" for e in own)
        uncertain = sum(e.outcome == "uncertain" for e in own)
        techniques = Counter(e.technique for e in own)
        landed_techniques = Counter(e.technique for e in own if e.outcome in {"clean", "likely_landed"})
        targets = Counter(e.target or "unknown" for e in own if e.outcome in {"clean", "likely_landed"})
        families = Counter(e.family for e in own)
        accuracy = landed / attempts if attempts else None
        return {
            "attempts": attempts,
            "landed": landed,
            "missed": missed,
            "blocked": blocked,
            "checked": checked,
            "uncertain": uncertain,
            "accuracy": accuracy,
            "techniques": dict(techniques),
            "landed_techniques": dict(landed_techniques),
            "targets_landed": dict(targets),
            "families": dict(families),
        }

    @staticmethod
    def _combination_stats(fighter: str, events: list[StrikeEvent]) -> dict:
        own = sorted([e for e in events if e.fighter == fighter], key=lambda e: e.peak_time)
        combos = []
        current = []
        for event in own:
            if not current or event.peak_time - current[-1].peak_time <= 1.20:
                current.append(event)
            else:
                if len(current) >= 2:
                    combos.append(current)
                current = [event]
        if len(current) >= 2:
            combos.append(current)
        return {
            "count": len(combos),
            "max_length": max((len(c) for c in combos), default=0),
            "evidence": [[round(e.peak_time, 3) for e in combo] for combo in combos[:20]],
        }

    @staticmethod
    def _counter_stats(fighter: str, events: list[StrikeEvent]) -> dict:
        own = [e for e in events if e.fighter == fighter]
        opp = [e for e in events if e.fighter != fighter]
        counters = []
        for event in own:
            recent = [o for o in opp if 0.0 <= event.start_time - o.end_time <= 1.0]
            if recent:
                counters.append(event)
        return {"count": len(counters), "times": [round(e.peak_time, 3) for e in counters[:30]]}

    def finalize(self, events: list[StrikeEvent], defenses: list[DefenseEvent], segment_duration: float,
                 ruleset: str | None = None) -> dict:
        result = {}
        for fighter in ("A", "B"):
            coverage = self.visible[fighter] / max(1, self.frames[fighter])
            attack = self._attack_stats(fighter, events)
            combos = self._combination_stats(fighter, events)
            counters = self._counter_stats(fighter, events)
            defense_counts = Counter(d.defense for d in defenses if d.fighter == fighter)
            total_defenses = sum(defense_counts.values())
            # A measurement is reported with the ground it stands on, rather
            # than withheld outright below a coverage line.
            #
            # The gate used to be all-or-nothing at 60% coverage: at 59% a
            # fighter saw an empty metric strip, at 60% they saw everything,
            # and the page never said which. On a real fight measuring 44% and
            # 56%, every movement number was blank - the exact figures the site
            # promises - with nothing to explain why. Averaging four hundred
            # observed frames is not dishonest; presenting it as if it covered
            # the whole round would be, so the sample size travels with it.
            #
            # The floor that remains is a sample floor, not a coverage one:
            # below it there genuinely is not enough to average.
            # Guard has its own, stricter gate (core/guard.py) and is withheld
            # on its own below it; it no longer takes the movement numbers
            # with it.
            measured = len(self.balance_samples[fighter])
            enough = measured >= SETTINGS.min_metric_samples
            advanced_available = coverage >= SETTINGS.min_pose_coverage_for_metric

            # Every guard figure in the report - card, bars, Defence table,
            # longest stretch down, drop moments, coaching - comes from this
            # one summary. See core/guard.py.
            guard_measured = len(self.timed_guard[fighter]) >= SETTINGS.min_metric_samples
            guard_summary = guard_measure.summarise(self.timed_guard[fighter]) if enough and guard_measured else None
            guard_why = None if guard_summary else guard_measure.not_measured_reason(self.guard_rejected[fighter])
            if enough:
                footwork = self.movement[fighter] / max(1.0, segment_duration)
                pressure = float(np.mean(self.pressure_samples[fighter])) if self.pressure_samples[fighter] else None
                ring_control = self._center_control(fighter)
                guard = guard_summary["share"] if guard_summary else None
                balance = float(np.mean(self.balance_samples[fighter])) if self.balance_samples[fighter] else None
            else:
                footwork = pressure = ring_control = guard = balance = None

            opponent_landed = [e for e in events if e.fighter != fighter and e.outcome in {"clean", "likely_landed"}]
            vulnerability_targets = Counter(e.target or "unknown" for e in opponent_landed)
            vulnerability_techniques = Counter(e.technique for e in opponent_landed)

            strongest = None
            if attack["landed_techniques"]:
                strongest = max(attack["landed_techniques"], key=attack["landed_techniques"].get)
                if ruleset:
                    from core.scoring import strongest_legal_weapon

                    strongest = strongest_legal_weapon(events, fighter, ruleset)

            own_events = [e for e in events if e.fighter == fighter]
            opp_events = [e for e in events if e.fighter != fighter]
            attempts_per_minute = attack["attempts"] / max(1e-6, segment_duration / 60.0)
            combinations_per_minute = combos["count"] / max(1e-6, segment_duration / 60.0)
            defense_rate = total_defenses / len(opp_events) if opp_events else None
            landed_quality = [
                max(0.0, min(1.0, e.confidence * 0.55 + e.contact_confidence * 0.45))
                for e in own_events if e.outcome in {"clean", "likely_landed"}
            ]
            technique_execution = float(np.mean(landed_quality)) if landed_quality else None
            round_attempt_rates = []
            round_ids = sorted({e.round_number for e in own_events if e.round_number is not None})
            for rid in round_ids:
                count = sum(1 for e in own_events if e.round_number == rid)
                round_attempt_rates.append(float(count))
            consistency = None
            if len(round_attempt_rates) >= 2 and np.mean(round_attempt_rates) > 0:
                consistency = float(max(0.0, min(1.0, 1.0 - np.std(round_attempt_rates) / np.mean(round_attempt_rates))))

            result[fighter] = {
                "pose_coverage": coverage,
                "advanced_metrics_available": advanced_available,
                # What the movement numbers above were averaged over, so the
                # report can say "measured across 411 of 928 frames" instead of
                # presenting a partial round as a whole one.
                "measurement": {
                    "measured_frames": int(measured),
                    "analyzed_frames": int(self.frames[fighter]),
                    "share": float(measured / max(1, self.frames[fighter])),
                    "confident": bool(advanced_available),
                },
                "attacks": attack,
                "combinations": combos,
                "counters": counters,
                "defenses": dict(defense_counts),
                "strongest_weapon": strongest,
                "vulnerability_targets": dict(vulnerability_targets),
                "vulnerability_techniques": dict(vulnerability_techniques),
                "footwork_body_lengths_per_second": footwork,
                # Seconds and distances in plain numbers. See core/fight_numbers.py.
                "numbers": self._numbers(fighter, guard_summary) if enough else None,
                "pressure_index": pressure,
                "ring_center_control": ring_control,
                "guard_index": guard,
                "guard_definition": guard_measure.GUARD_DEFINITION,
                # Why guard reads "Not measured", when it does.
                **({"guard_note": guard_measure.NOT_MEASURED_TEXT[guard_why],
                    "guard_note_short": guard_measure.NOT_MEASURED_SHORT[guard_why]}
                   if enough and guard_why else {}),
                "balance_index": balance,
                # Seconds a coach can click, at both ends of each measurement.
                # Empty when there was not enough to average in the first place.
                "moments": self._moments(fighter, guard_summary) if enough else {},
                # The uncertainty of the two ranked averages (see _spread).
                "spread": {
                    "guard_index": guard_summary["spread"] if guard_summary else None,
                    "balance_index": self._spread(self.timed_balance[fighter]),
                } if enough else {},
                "dashboard": {
                    "technique_execution_confidence": technique_execution,
                    "defense_response_rate": defense_rate,
                    "footwork_body_lengths_per_second": footwork,
                    "accuracy": attack["accuracy"],
                    "activity_attempts_per_minute": attempts_per_minute,
                    "ring_center_control": ring_control,
                    "combinations_per_minute": combinations_per_minute,
                    "round_to_round_consistency": consistency,
                    "availability_note": "Movement-derived values are unavailable when pose coverage is below the configured evidence threshold." if not advanced_available else None,
                },
                "availability": {
                    "accuracy": {
                        "available": attack["accuracy"] is not None,
                        "reason": None if attack["accuracy"] is not None else "No verified attack attempts were detected.",
                        "samples": attack["attempts"],
                    },
                    "movement": {
                        "available": advanced_available,
                        "reason": None if advanced_available else f"Pose coverage was {coverage*100:.1f}%; at least {SETTINGS.min_pose_coverage_for_metric*100:.0f}% is required.",
                        "samples": self.visible[fighter],
                    },
                    "guard": {
                        "available": guard is not None,
                        "reason": None if guard is not None else (guard_measure.NOT_MEASURED_TEXT[guard_why] if guard_why else f"Pose coverage was {coverage*100:.1f}%; at least {SETTINGS.min_pose_coverage_for_metric*100:.0f}% is required."),
                        "samples": len(self.guard_samples[fighter]),
                    },
                    "balance": {
                        "available": balance is not None,
                        "reason": None if balance is not None else ("The shoulders, hips and stance keypoints were not visible often enough." if advanced_available else f"Pose coverage was {coverage*100:.1f}%; at least {SETTINGS.min_pose_coverage_for_metric*100:.0f}% is required."),
                        "samples": len(self.balance_samples[fighter]),
                    },
                    "defense_response": {
                        "available": defense_rate is not None,
                        "reason": None if defense_rate is not None else "No verified opponent attack events were available for a response-rate denominator.",
                        "samples": len(opp_events),
                    },
                    "technique_execution": {
                        "available": technique_execution is not None,
                        "reason": None if technique_execution is not None else "No verified clean or likely-landed techniques were available.",
                        "samples": len(landed_quality),
                    },
                    "round_consistency": {
                        "available": consistency is not None,
                        "reason": None if consistency is not None else "At least two analysed rounds containing verified attacks are required.",
                        "samples": len(round_attempt_rates),
                    },
                },
            }

        result["round_pose_coverage"] = {
            str(r): {
                f: self.round_visible[r][f] / max(1, self.round_frames[r][f])
                for f in ("A", "B")
            }
            for r in sorted(self.round_frames)
        }
        return result
