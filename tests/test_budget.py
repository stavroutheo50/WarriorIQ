"""The realtime budget governor: plan once, never below the quality floor."""

import unittest

from core.config import SETTINGS
from core.pose_tracker import QualityController


class BudgetPlanTests(unittest.TestCase):
    def setUp(self):
        """One machine profile per test, because planning WRITES one.

        _frame_cost prefers a stored cost and, when there is none, measures and
        records it. So the first test in this class planned from its own 1.0s /
        40 frames, wrote 0.023884 to machine_profile.json, and every later test
        in the file planned from that instead of from its own numbers.

        test_a_slow_run_samples_less describes 40 frames taking 30s - badly
        behind - and expects the stride to rise. It read the fast cost the
        previous test had just written, concluded it was comfortably inside
        budget, and left the stride alone. Run on its own it passed. Run after
        its neighbour it did not, and the assertion said "2 not greater than 2"
        with nothing to suggest the cause was a file.

        The failure alternated depending on which cost was in the file, which is
        why chasing it looked like two unrelated bugs: with the developer's real
        profile present (0.083081, stale - recorded before the TensorRT context
        fix made frames far cheaper) it was test_a_run_already_inside_the_budget
        that failed instead.
        """
        import os
        import tempfile
        from unittest import mock

        handle, path = tempfile.mkstemp(prefix="warrioriq-profile-", suffix=".json")
        os.close(handle)
        os.unlink(path)                       # a path that does not exist yet
        patcher = mock.patch.dict(os.environ, {"WARRIORIQ_MACHINE_PROFILE": path})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(lambda: os.path.exists(path) and os.unlink(path))

    def _controller(self, source_fps=31.22):
        return QualityController(source_fps, 480, 220)

    def test_a_run_already_inside_the_budget_is_left_alone(self):
        q = self._controller()
        before = q.stride
        # 40 frames in 1s of wall for 20s of video: far ahead of the budget.
        q.plan_for_budget(analyzed_frames=40, processed_seconds=20.0,
                          elapsed_seconds=1.0, segment_duration=109.0)
        self.assertEqual(q.stride, before)
        self.assertEqual(q.budget_reason, "on_track")
        self.assertTrue(q.budget_expected_met)

    def _with_floor(self, fps):
        """The planner's own mechanism, under a floor below the target.

        Since 2026-12-15 the default floor equals target_tracking_fps, so on
        ordinary footage there is no room left to sample less. The mechanism is
        still there for a machine that sets WARRIORIQ_MIN_FPS lower.
        """
        from dataclasses import replace
        from unittest import mock

        from core import pose_tracker
        patcher = mock.patch.object(pose_tracker, "SETTINGS", replace(pose_tracker.SETTINGS, min_tracking_fps=fps))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_slow_run_samples_less(self):
        self._with_floor(6)
        q = self._controller()
        before = q.stride
        # 40 frames took 30s of wall for 3s of video - badly behind.
        q.plan_for_budget(analyzed_frames=40, processed_seconds=3.0,
                          elapsed_seconds=30.0, segment_duration=109.0)
        self.assertGreater(q.stride, before)
        self.assertEqual(q.mode, "deadline")

    def test_it_never_samples_below_the_quality_floor(self):
        """Buying the budget past this point buys a number and loses the fight.

        The action windows in core/ are 0.6-1.5s; a round sampled thinner than
        min_tracking_fps cannot hold a strike.
        """
        q = self._controller()
        # Absurdly slow: the arithmetic alone would ask for an enormous stride.
        q.plan_for_budget(analyzed_frames=40, processed_seconds=0.5,
                          elapsed_seconds=300.0, segment_duration=109.0)
        self.assertGreaterEqual(q.effective_fps, min(q.source_fps, SETTINGS.min_tracking_fps) - 1e-6)
        self.assertFalse(q.budget_expected_met)
        self.assertEqual(q.budget_reason, "cannot_meet_budget_above_quality_floor")

    def test_the_default_floor_keeps_strikes_on_heavy_footage(self):
        """2026-12-15: at 6.3 fps the counter found 4 of 11 strikes, at 15.8 fps 9.

        The owner's bout is a 31.66 fps phone recording too heavy to analyse in
        real time. Far behind its budget it must stay at the normal rate.
        """
        from core.config import Settings
        self.assertEqual(Settings().min_tracking_fps, 15.0)
        q = self._controller(source_fps=31.66)
        q.plan_for_budget(analyzed_frames=40, processed_seconds=0.5,
                          elapsed_seconds=300.0, segment_duration=214.0)
        self.assertEqual(q.stride, 2)
        self.assertFalse(q.budget_expected_met)
        self.assertEqual(q.budget_reason, "cannot_meet_budget_above_quality_floor")

    def test_a_run_behind_its_budget_never_samples_more(self):
        """25 fps starts at stride 2 (12.5 fps) and its floor stride is 1."""
        q = self._controller(source_fps=25.0)
        before = q.stride
        q.plan_for_budget(analyzed_frames=40, processed_seconds=0.5,
                          elapsed_seconds=300.0, segment_duration=109.0)
        self.assertGreaterEqual(q.stride, before)

    def test_it_plans_once_and_then_stops(self):
        """A controller that keeps re-deciding is the one that was switched off
        for making identical fights follow different frame paths."""
        q = self._controller()
        q.plan_for_budget(40, 3.0, 30.0, 109.0)
        chosen = q.stride
        q.plan_for_budget(400, 4.0, 600.0, 109.0)
        self.assertEqual(q.stride, chosen)

    def test_it_waits_for_a_real_sample_before_deciding(self):
        q = self._controller()
        before = q.stride
        q.plan_for_budget(analyzed_frames=5, processed_seconds=0.1,
                          elapsed_seconds=9.0, segment_duration=109.0)
        self.assertEqual(q.stride, before)
        self.assertFalse(q.planned)

    def test_time_already_spent_before_the_frame_pass_counts_against_the_budget(self):
        """Model loading and the SAM2 sweep are part of the wait.

        The plan used to give the frame pass the whole video length, so a run
        that spent 30 s loading and sweeping still said "on_track" and then
        finished 30 s over - QA saw 2:54 for a 2:40 fight.
        """
        self._with_floor(6)
        without = self._controller()
        without.plan_for_budget(analyzed_frames=40, processed_seconds=10.0,
                                elapsed_seconds=2.0, segment_duration=109.0)
        self.assertEqual(without.budget_reason, "on_track")
        with_overhead = self._controller()
        with_overhead.plan_for_budget(analyzed_frames=40, processed_seconds=10.0,
                                      elapsed_seconds=2.0, segment_duration=109.0,
                                      overhead_seconds=80.0)
        self.assertGreater(with_overhead.stride, without.stride)
        self.assertEqual(with_overhead.mode, "deadline")


if __name__ == "__main__":
    unittest.main()


class BudgetHonestyTests(unittest.TestCase):
    """A plan made from a stale cost must not claim it will meet the budget.

    plan_for_budget takes the frame cost from machine_profile.json so that two
    runs of one video plan the same stride - without that, the planner reads a
    clock and identical input plans differently, which moved fighter B's
    coverage from 0.260 to 0.728 on one fight.

    The cost of that determinism is that the stored number can be wrong for the
    run happening now: something else is using the card, or the workload is not
    what the profile was measured on. Measured here on 2026-09-18, a stored
    0.083 s/frame against an actual ~2.4 s/frame still produced
    budget_expected_met = True while the run missed its deadline about
    thirtyfold - and the report published that prediction to the user.

    So the stride keeps coming from the stored cost, and the PREDICTION now
    comes from what this run is actually achieving.
    """

    def _controller(self, stored_cost, source_fps=30.0):
        from unittest import mock

        from core import machine_profile
        q = QualityController(source_fps, 640, 480)
        self._patch = mock.patch.object(
            machine_profile, "frame_cost", return_value=stored_cost)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        return q

    def test_a_machine_slower_than_its_profile_stops_promising(self):
        q = self._controller(stored_cost=0.02)
        # 60 frames took 60s: one second per frame, fifty times the stored cost.
        q.plan_for_budget(analyzed_frames=60, processed_seconds=2.0,
                          elapsed_seconds=60.0, segment_duration=120.0)
        self.assertFalse(q.budget_expected_met)
        self.assertEqual(q.budget_reason, "machine_slower_than_profile")
        # Both numbers travel with the verdict, or it cannot be checked.
        self.assertAlmostEqual(q.budget_cost_planned, 0.02)
        self.assertAlmostEqual(q.budget_cost_observed, 1.0)

    def test_a_machine_matching_its_profile_still_promises(self):
        q = self._controller(stored_cost=0.02)
        # 60 frames in 1.2s is exactly the stored cost, and far inside budget.
        q.plan_for_budget(analyzed_frames=60, processed_seconds=30.0,
                          elapsed_seconds=1.2, segment_duration=120.0)
        self.assertTrue(q.budget_expected_met)
        self.assertEqual(q.budget_reason, "on_track")

    def test_ordinary_noise_does_not_flip_the_promise(self):
        """A prediction that flickers on normal variation is its own lie."""
        q = self._controller(stored_cost=0.02)
        # 40% slower than stored - real, but under the 1.5x guard - and still
        # comfortably inside the budget.
        q.plan_for_budget(analyzed_frames=60, processed_seconds=30.0,
                          elapsed_seconds=1.68, segment_duration=120.0)
        self.assertTrue(q.budget_expected_met)
        self.assertEqual(q.budget_reason, "on_track")

    def test_the_stride_is_unchanged_by_the_honesty_check(self):
        """Determinism is the reason the stored cost exists. Keep it."""
        slow = self._controller(stored_cost=0.02)
        slow.plan_for_budget(analyzed_frames=60, processed_seconds=2.0,
                             elapsed_seconds=60.0, segment_duration=120.0)
        self.assertEqual(slow.stride, slow.planned_stride)
        # The verdict changed; the frame path did not.
        self.assertFalse(slow.budget_expected_met)


class ShorterWaitTests(unittest.TestCase):
    """2026-12-06: the shorter-wait switch plans for part of the video's length."""

    setUp = BudgetPlanTests.setUp
    _controller = BudgetPlanTests._controller

    def _plan(self, **settings):
        from dataclasses import replace
        from unittest import mock

        from core import pose_tracker
        with mock.patch.object(pose_tracker, "SETTINGS", replace(pose_tracker.SETTINGS, **settings)):
            q = self._controller()
            # 40 frames in 4s for 4s of video: affordable over the whole
            # video, not affordable in 60% of it.
            q.plan_for_budget(analyzed_frames=40, processed_seconds=4.0,
                              elapsed_seconds=4.0, segment_duration=109.0)
            return q

    def test_off_by_default_plans_for_the_whole_video(self):
        from core.config import Settings
        self.assertFalse(Settings().shorter_wait)
        self.assertIsNone(Settings().budget_fraction)
        q = self._plan()
        self.assertEqual(q.budget_fraction, 1.0)

    def test_on_samples_less_to_finish_sooner_but_never_below_the_floor(self):
        # Under a floor below the target: with the default (equal to the
        # target since 2026-12-15) there is nothing left to give.
        whole = self._plan(shorter_wait=False, budget_fraction=None, min_tracking_fps=6.0)
        shorter = self._plan(shorter_wait=True, budget_fraction=None, min_tracking_fps=6.0)
        self.assertEqual(shorter.budget_fraction, 0.6)
        self.assertGreater(shorter.stride, whole.stride)
        self.assertGreaterEqual(shorter.effective_fps, min(shorter.source_fps, 6.0) - 1e-6)

    def test_an_explicit_fraction_wins_and_is_kept_sensible(self):
        self.assertEqual(self._plan(shorter_wait=True, budget_fraction=0.8).budget_fraction, 0.8)
        self.assertEqual(self._plan(budget_fraction=0.05).budget_fraction, 0.25)
        self.assertEqual(self._plan(budget_fraction=3.0).budget_fraction, 1.0)

    def test_the_speed_test_keeps_the_time_limit_on_for_it(self):
        from tools import run_identity_benchmark
        self.assertIn("WARRIORIQ_SHORTER_WAIT", run_identity_benchmark.NEEDS_TIME_LIMIT)
