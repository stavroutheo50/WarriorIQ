from __future__ import annotations

import os
import math
import time

import logging
from pathlib import Path
from threading import RLock

import numpy as np
import torch
from core.config import SETTINGS
from core.preflight import TARGET_SUBJECT_PX
from ultralytics import YOLO
from ultralytics.engine.results import Results
import cv2
from core.identity import appearance_hist, pose_signature
from core.kit import HANDOFF_MIN_BOX_HEIGHT, region_colours
from core.referee import referee_probabilities, torso_skin_share
from core.reid import embed
from core.types import PersonObservation


# Importing Ultralytics switches OpenCV to a single thread
# (ultralytics/utils/__init__.py: cv2.setNumThreads(0), there for PyTorch
# DataLoader workers, which the analysis never uses). Everything OpenCV does
# around the pose model then ran on one core: BoT-SORT's camera-motion
# estimate alone was 21 ms of every analysed frame on the RTX 5060 PC, more
# than twice the pose model (admin speed table, 2026-12-13). Given its threads
# back, the same 57 frames of 1080p took 24.5 ms instead of 58 ms on a 4-core
# machine, with every track, box, joint and appearance vector byte-identical:
# the work is the same, only spread over the cores.
cv2.setNumThreads(SETTINGS.opencv_threads)

LOGGER = logging.getLogger("warrioriq.pose")


# Cropping to the action does not work on this footage, and it was measured
# rather than assumed, because the prize looks obvious: over full bouts of both
# real recordings the fighters occupy only 57% of the width and 58% of the
# height, and every frame pays for the rest.
#
# The difficulty is knowing which 57% before the fight has been analysed.
#
#   * From the seed boxes the coach drew: too small. The measured span over a
#     round is 4.3x the width of the seed union on fight 1, so a crop padded
#     generously enough for fight 3 still ended at x=390 while the fighters
#     reached x=400 - clipping fighter B for part of the round, which costs the
#     coverage the crop was meant to buy.
#   * From a motion heat map over the segment: cannot discriminate. On fight 3
#     the crowd, the officials and the scoreboard move as much as the mat does,
#     and the motion region is the entire frame at every threshold that
#     contains the fighters.
#
# Where it can be made safe it is not worth having: the best honest case was a
# long edge of 0.80 on fight 1, which is pose cost 0.64, and pose is around 17%
# of a run - six percent end to end, against the risk of losing a fighter who
# runs wide. Spending the same crop on resolution instead would give subjects
# 1.25x more pixels, which is real but small.
#
# This would work on tightly-framed footage with a still crowd. It does not
# work here.


# The subject height, in source pixels, above which a measured inference size
# is trusted outright rather than floored at the resolution rule. The fights
# the floor was measured on had subjects of 60 to 79 px; handheld phone
# sparring runs 200 to 400.
MIN_TRUSTED_SUBJECT_PX = 120


def inference_size(source_width: int, source_height: int) -> int:
    """Choose the detector input size for a source resolution.

    A fighter in a wide ringside shot is only a few dozen pixels tall. Running a
    small source at the standard size barely upscales it, so the athletes stay
    below what pose estimation resolves and only the nearest person is found.
    Large sources keep the tuned default, which already downscales them.
    """
    long_edge = max(int(source_width or 0), int(source_height or 0))
    if 0 < long_edge < SETTINGS.low_resolution_edge:
        return max(SETTINGS.default_imgsz, SETTINGS.low_resolution_imgsz)
    return SETTINGS.default_imgsz


def _device_name() -> str:
    """The card this is running on, or "cpu". Never raises: it only keys a file."""
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(torch.cuda.current_device()))
    except Exception:                       # noqa: BLE001 - naming, not running
        pass
    return "cpu"


class QualityController:
    """Adaptive analysis quality while respecting the <= video-length target."""

    def __init__(self, source_fps: float, source_width: int = 0, source_height: int = 0,
                 measured_imgsz: int | None = None):
        self.source_fps = max(1.0, float(source_fps))
        self.target_fps = min(self.source_fps, SETTINGS.target_tracking_fps)
        self.min_fps = min(self.source_fps, SETTINGS.min_tracking_fps)
        self.max_fps = min(self.source_fps, SETTINGS.max_tracking_fps)
        self.stride = max(1, round(self.source_fps / self.target_fps))
        # A size measured from how tall the subject actually is beats one
        # guessed from the source resolution - see core/preflight.py for the
        # calibration and for why the resolution rule is backwards on anything
        # a phone produces. `inference_size` remains the fallback for when
        # there was no probe: a fixture, a still, a file the probe could not
        # read.
        #
        # **Never below what the old rule would have chosen.** The measured
        # size aims a subject at 200 px in the network, and on fight 3 that is
        # 1440 against the old rule's 1600 - which cost coverage: A 0.4451 ->
        # 0.3973, B 0.1987 -> 0.1598, one run each and the pipeline is
        # deterministic. The calibration curve is still climbing at 240 px, so
        # 200 is a floor worth guaranteeing and not a ceiling worth enforcing.
        # Taking the larger of the two means this change can only add size
        # where the old rule under-served - which is the high-resolution case
        # it was written for - and can never take it away from the footage the
        # old rule already suited.
        #
        # **Except when the fighters are big.** The floor exists for small
        # fighters in small video - fight 3's were 79 px. A phone clip saved
        # small or sent through WhatsApp is also under low_resolution_edge,
        # with fighters three to five times that, and the old rule blew it up
        # to 1600 anyway. Measured 2026-09-30 on 4 handheld phone sparring
        # clips (848x480, dataset/regression/identity_phone), the fighters
        # found in 229 frames labelled by eye: 640 found 229, 960 found 226,
        # 1600 found 215 - and 1600 cost 2.4x the time of 640. So when the
        # measured size implies a subject of MIN_TRUSTED_SUBJECT_PX or more,
        # the measurement is taken as it is.
        rule_imgsz = inference_size(source_width, source_height)
        measured = int(measured_imgsz or 0)
        long_edge = max(int(source_width or 0), int(source_height or 0))
        subject_is_big = bool(measured and long_edge
                              and measured * MIN_TRUSTED_SUBJECT_PX <= TARGET_SUBJECT_PX * long_edge)
        self.base_imgsz = self.imgsz = measured if subject_is_big else max(measured, rule_imgsz)
        self.mode = "balanced"
        self.last_adjust = 0
        # Budget planning state. See plan_for_budget.
        self.planned = False
        self.planned_stride: int | None = None
        self.budget_reason = "not_planned"
        self.budget_expected_met: bool | None = None
        # Where the frame cost came from, so a run that planned differently
        # from another on the same machine can be explained rather than
        # argued about. See _frame_cost.
        self.budget_cost_source = "not_planned"
        # What a frame ACTUALLY cost during calibration, next to what the plan
        # was made with. These are usually the same number. When they are not,
        # the machine is not the machine its stored profile describes, and the
        # gap is the only warning anything gets - see plan_for_budget.
        self.budget_cost_planned: float | None = None
        self.budget_cost_observed: float | None = None
        # The share of the video's length the plan aimed at (1.0 unless the
        # shorter-wait switch is on).
        self.budget_fraction = 1.0
        # Which card this is, for the stored profile's key: the same footage
        # costs a different amount on different hardware, and a profile shared
        # between them would plan from somebody else's machine.
        self.device_name = _device_name()

    @property
    def effective_fps(self) -> float:
        return self.source_fps / self.stride

    def _frame_cost(self, measured_seconds: float) -> float:
        """What to plan with: a configured cost, a stored one, or this run's.

        Preference order matters. An explicitly configured cost is somebody
        stating a fact about their hardware and wins outright. A stored cost is
        this machine's own earlier measurement and is what makes two runs of
        one video plan identically. Measuring here is the last resort, and the
        measurement is written down so it is the last resort only once.
        """
        if SETTINGS.frame_cost_seconds > 0:
            self.budget_cost_source = "configured"
            return float(SETTINGS.frame_cost_seconds)
        from core import machine_profile

        stored = machine_profile.frame_cost(self.device_name, self.imgsz)
        if stored:
            self.budget_cost_source = "profile"
            return stored
        self.budget_cost_source = "measured"
        # Snapped before use, not merely before storing, so this first run
        # plans from the same number every later run will read back.
        snapped = machine_profile.record_frame_cost(
            self.device_name, self.imgsz, measured_seconds)
        return snapped or measured_seconds

    def plan_for_budget(self, analyzed_frames: int, processed_seconds: float,
                        elapsed_seconds: float, segment_duration: float,
                        overhead_seconds: float = 0.0) -> None:
        """Choose one sampling stride that finishes inside the video's length.

        The product's stated target is that analysis never takes longer than the
        video. Nothing enforced it: `hard_realtime_budget` was read nowhere at
        all, and `adaptive_quality` - the only real mechanism - is off by
        default and rightly so, because adapting continuously to momentary
        machine load makes identical fights follow different frame paths.

        So this plans **once**. It measures the true cost of a frame on this
        machine over a short calibration, works out how many frames the
        remaining budget affords, and fixes the stride for the rest of the run.
        One decision, recorded in the report, rather than a controller chasing
        load for the whole analysis.

        It will not go below `min_tracking_fps`. A round sampled too sparsely
        cannot hold a strike - the action windows in core/ are 0.6-1.5s - so
        buying the budget past that point buys a number and loses the analysis.
        When the floor is not enough, the stride stops there and
        `budget_expected_met` goes False, which the report publishes. Measured
        on this machine: 480x220 footage with a 59px subject needs imgsz 1632,
        costs 0.194s per analysed frame, and cannot finish in real time at 10
        fps whatever this method does. Saying so is the honest outcome.

        **Reproducibility, and why the cost no longer comes from this run.**
        Planning reads a clock, and a clock moves with machine load. The
        earlier version measured the cost of a frame inside the run, and the
        warning here used to say that was stable only by luck. It was: on
        fight 1, the same file and commit planned stride 3 on some runs and
        stride 4 on others, and that flip moved fighter B's coverage from
        0.260 to 0.728. Measured across all three fights the flip is worth
        +0.468, -0.138 and 0.009 - opposite directions, so there is no safer
        stride to prefer, only a requirement that the same input plans the
        same way.

        So the frame cost now comes from core/machine_profile.py: measured on
        the first analysis that needs it, rounded to a bucket, written down,
        and read back by every later run on that machine. The clock is read
        once in the life of a machine rather than once per analysis, and
        `budget_cost_source` in the report says which happened.
        """
        if self.planned or analyzed_frames < 40 or elapsed_seconds <= 0:
            return
        self.planned = True
        if SETTINGS.force_tracking_stride > 0:
            self.stride = int(SETTINGS.force_tracking_stride)
            self.planned_stride = self.stride
            self.budget_reason = "stride_pinned"
            self.budget_cost_source = "pinned"
            self.budget_expected_met = None
            return

        observed = elapsed_seconds / max(1, analyzed_frames)
        per_frame = self._frame_cost(observed)
        self.budget_cost_planned = float(per_frame)
        self.budget_cost_observed = float(observed)
        # Plan from the stored cost, predict from the observed one.
        #
        # These are the same number on a machine behaving as its profile says,
        # and the stride below must keep coming from the stored value or two
        # runs of one video stop planning identically - which is the whole
        # reason the profile exists. But when the machine is slower than its
        # profile RIGHT NOW, planning from the profile and then reporting that
        # the budget will be met publishes something false: measured on this
        # machine, a profile of 0.083 s/frame against an actual 2.4 s/frame
        # still produced budget_expected_met = True while the run missed its
        # deadline roughly thirty-fold, and the report said it had met it.
        #
        # So the stride stays deterministic and the PREDICTION becomes honest.
        # A run that cannot meet the budget now says so, whatever the stored
        # number believes, and carries both costs so the gap is visible instead
        # of being argued about later.
        #
        # 1.5x is deliberately loose. Frame cost varies run to run with what
        # else the machine is doing, and a prediction that flickers to False on
        # ordinary noise is a worse lie than the one it replaces.
        divergence = observed / max(1e-9, per_frame)
        cost_is_stale = self.budget_cost_source in {"configured", "profile"} and divergence > 1.5
        remaining_video = max(0.0, segment_duration - processed_seconds)
        # The budget is the whole wait, not the frame pass: model loading, the
        # SAM2 sweep and the backward identity pass have already spent part of
        # it (overhead_seconds), and the report still has to be built after.
        # Planning the frame pass against the full video length is how a 2:40
        # fight took 2:54 while this said "on_track".
        self.budget_fraction = budget_fraction()
        remaining_budget = (segment_duration * self.budget_fraction - elapsed_seconds - max(0.0, overhead_seconds)
                            - (REPORT_RESERVE_SECONDS if overhead_seconds > 0 else 0.0))
        if remaining_video <= 0:
            self.budget_reason = "already_finished"
            self.budget_expected_met = True
            return
        if remaining_budget <= 0:
            affordable = 0.0
        else:
            affordable = remaining_budget / per_frame

        wanted = remaining_video * self.source_fps / max(1, self.stride)
        if wanted <= affordable:
            self.planned_stride = self.stride
            if cost_is_stale and wanted * observed > max(0.0, remaining_budget):
                # Affordable by the stored cost, not affordable by this run's.
                # Keep the stride; drop the promise.
                self.budget_reason = "machine_slower_than_profile"
                self.budget_expected_met = False
                return
            self.budget_reason = "on_track"
            self.budget_expected_met = True
            return

        needed = remaining_video * self.source_fps / max(1e-6, affordable)
        floor_stride = max(1, int(self.source_fps / max(1e-6, self.min_fps)))
        # Never denser than the run already was. A 25 fps source starts at
        # stride 2 (12.5 fps, the nearest to target_tracking_fps); its floor
        # stride is 1, and without this a run found to be BEHIND its budget
        # would answer by analysing twice as many frames.
        chosen = max(self.stride, min(int(needed) + 1, floor_stride))
        self.stride = chosen
        self.planned_stride = chosen
        self.mode = "deadline"
        affordable_at_chosen = remaining_video * self.source_fps / max(1, chosen)
        self.budget_expected_met = affordable_at_chosen <= affordable
        self.budget_reason = (
            "sampling_reduced" if self.budget_expected_met
            else "cannot_meet_budget_above_quality_floor")
        # Same check on the reduced-sampling path: a stride chosen against a
        # stored cost that this run is not achieving does not meet the budget
        # either, and saying it does is the failure this guards against.
        if self.budget_expected_met and cost_is_stale:
            if affordable_at_chosen * observed > max(0.0, remaining_budget):
                self.budget_expected_met = False
                self.budget_reason = "machine_slower_than_profile"

    def maybe_adjust(self, analyzed_index: int, processed_seconds: float, elapsed_seconds: float) -> tuple[int, int, str]:
        if not SETTINGS.adaptive_quality or elapsed_seconds < 2.0 or analyzed_index - self.last_adjust < 60:
            return self.stride, self.imgsz, self.mode

        speed = processed_seconds / elapsed_seconds if elapsed_seconds > 0 else 0.0
        fps = self.effective_fps

        if speed < 0.92:
            # Behind budget: reduce expensive inference before compromising
            # identity safeguards.
            fps = max(self.min_fps, fps * 0.82)
            self.imgsz = max(SETTINGS.min_imgsz, self.imgsz - 64)
            self.mode = "deadline"
        elif speed < 1.08:
            fps = max(self.min_fps, fps * 0.92)
            self.imgsz = max(SETTINGS.min_imgsz, self.imgsz - 32)
            self.mode = "economy"
        elif speed > 1.65:
            fps = min(self.max_fps, fps * 1.12)
            # Recover toward this source's own size, not the global default, so
            # a low-resolution fight is not permanently capped at 640.
            self.imgsz = min(self.base_imgsz, self.imgsz + 32)
            self.mode = "high"
        elif speed > 1.20:
            self.mode = "balanced"
        else:
            self.mode = "balanced"

        self.stride = max(1, round(self.source_fps / max(self.min_fps, fps)))
        self.last_adjust = analyzed_index
        return self.stride, self.imgsz, self.mode


# Kept back from the analysis budget for building and saving the report after
# the last frame.
REPORT_RESERVE_SECONDS = 2.0
# The share of the video's length the analysis is planned to take when
# SETTINGS.shorter_wait is on (see core/config.py).
SHORTER_WAIT_FRACTION = 0.6


def budget_fraction() -> float:
    """The share of the video's length the frame pass is planned to fit in."""
    if SETTINGS.budget_fraction is not None:
        return min(1.0, max(0.25, float(SETTINGS.budget_fraction)))
    return SHORTER_WAIT_FRACTION if SETTINGS.shorter_wait else 1.0


def resolve_pose_engine(configured: str | None = None, gpu_name: str | None = None) -> Path:
    """The TensorRT engine to load: the configured path if it exists, else
    this GPU's cached engine (core/trt_engine.py) beside it or in the models
    directory.

    The configured path alone was not enough. WARRIORIQ_POSE_ENGINE pointing at
    a file that does not exist - a stale value can outlive that in a secret
    or an environment - sent every run to the .pt checkpoint while the GPU's
    own engine sat built and cached a directory away. Same model, same answers,
    so falling back to it costs nothing but the minutes it saves.
    """
    from core.config import MODELS
    from core.trt_engine import engine_path_for

    primary = Path(configured or SETTINGS.pose_model_engine)
    if primary.exists():
        return primary
    for folder in (primary.parent, MODELS):
        try:
            candidate = engine_path_for(folder, gpu_name)
        except Exception:                                           # noqa: BLE001
            continue
        if candidate.exists():
            LOGGER.warning(
                "pose_engine_configured_missing path=%s using=%s - WARRIORIQ_POSE_ENGINE "
                "points at a file that does not exist", primary, candidate)
            return candidate
    return primary


# Ultralytics guesses a model's task from its file name when the file is not a
# .pt checkpoint: "yolo26m-pose.engine" reads as pose, but this GPU's cached
# engine, "pose_engine_<gpu>_640_max1920.engine", reads as plain detection -
# boxes with no body keypoints (2026-10-06). Every load says pose outright.
POSE_TASK = "pose"
# BoT-SORT's camera-motion estimate at a quarter of each side, when
# SETTINGS.fast_camera_motion is on (Ultralytics' own default is 2).
FAST_GMC_DOWNSCALE = 4
# The camera-motion estimate's cost grows with the frame: on the owner's RTX
# 5060 (2026-12-14, tools/profile_pose_call.py) 1.2 ms a frame at 480x220,
# 16.6 ms at 1920x1080 and 56.6 ms at 3840x2160, all at downscale 2. Up to a
# working image of GMC_MAX_WORKING_SIDE on the long side (1440p at downscale
# 2) nothing changes; above it the frame is shrunk to at most that size, so a
# 4K fight is estimated on a 1280x720 picture (downscale 3) instead of 1920x1080.
# Not further: on a 4K clip, a 960x540 picture (downscale 4) let the referee
# take fighter B's place for 1.7 s, while downscale 3 tracked both fighters as
# downscale 2 did on every frame (IoU >= 0.9).
GMC_MAX_WORKING_SIDE = 1280


def gmc_downscale_for(frame_shape, base: int) -> int:
    """The camera-motion downscale for a frame of this size (see GMC_MAX_WORKING_SIDE)."""
    long_side = max(int(frame_shape[0]), int(frame_shape[1]))
    base = max(1, int(base))
    if long_side / base <= GMC_MAX_WORKING_SIDE:
        return base
    return max(base, math.ceil(long_side / GMC_MAX_WORKING_SIDE))


def _own_engine_besides(rejected: str | Path) -> Path | None:
    """This GPU's cached engine, if there is one and it is not the rejected file."""
    from core.config import MODELS
    from core.trt_engine import engine_path_for

    for folder in (Path(rejected).parent, MODELS):
        try:
            candidate = engine_path_for(folder)
        except Exception:                                           # noqa: BLE001
            continue
        if candidate.exists() and candidate.resolve() != Path(rejected).resolve():
            return candidate
    return None


# Look for a missing fighter even when the opponent stands in the way
# (2026-10-13). Kick Light, Stavrou vs Ceschia: the kicking fighter was not
# detected on the frames of a kick and the search was skipped because the
# opponent overlapped where they were expected.
SEARCH_BESIDE_OPPONENT = os.getenv("WARRIORIQ_SEARCH_BESIDE_OPPONENT", "0").strip().lower() in {"1", "true", "yes", "on"}


# The thinnest crop the TensorRT engine is given, as short side over long side.
#
# 2026-12-15, run-speed-test.bat on the RTX 5060: on clip ma604 the engine
# refused a crop with "TopK: length of reduction axis ... is smaller than K
# (300)". The model keeps its 300 best candidates, and a sliver of a crop - a
# fighter cut off at the frame edge - scaled to 384 px on its long side has
# fewer than 300 places to look (about short x long x 21 / 1024 of them, so
# under about 40 px). PyTorch copes, the engine does not. A quarter keeps a
# 384 px crop at over 3,000; ordinary crops are never that thin and are
# untouched.
ENGINE_MIN_ASPECT = 0.25


def _no_thinner_than(image, min_aspect: float):
    """Pad the short side with the letterbox grey, at the right or bottom, so
    every coordinate in the original image stays where it was."""
    height, width = image.shape[:2]
    long_side = max(height, width)
    short_wanted = int(math.ceil(long_side * min_aspect))
    if min(height, width) >= short_wanted:
        return image
    pad_bottom = max(0, short_wanted - height)
    pad_right = max(0, short_wanted - width)
    return cv2.copyMakeBorder(image, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=(114, 114, 114))


class PoseTracker:
    def __init__(self):
        requested = str(SETTINGS.device).strip().lower()
        self.device = (0 if torch.cuda.is_available() else "cpu") if requested == "auto" else (int(requested) if requested.isdigit() else requested)
        self.uses_cuda = self.device != "cpu" and torch.cuda.is_available()
        engine_path = resolve_pose_engine() if self.uses_cuda else Path(SETTINGS.pose_model_engine)
        model_path = str(engine_path) if self.uses_cuda and engine_path.exists() else SETTINGS.pose_model_pt
        self.model_path = model_path
        # Whether TensorRT is carrying this run is the difference between a
        # fight finishing inside its own length and not, and every way of
        # losing it was silent: a path that does not exist, a CPU device, an
        # engine built for another GPU. Say which one is loaded, out loud, once.
        if model_path.endswith(".engine"):
            LOGGER.info("pose_backend=tensorrt engine=%s", model_path)
        elif not self.uses_cuda:
            LOGGER.warning("pose_backend=pytorch_cpu model=%s - no CUDA device", model_path)
        else:
            LOGGER.warning(
                "pose_backend=pytorch model=%s - no TensorRT engine at %s, so this "
                "analysis runs slower than it needs to", model_path, engine_path,
            )
        self.model = YOLO(model_path, task=POSE_TASK)
        self._focus_model = None
        self._focus_engine_failed = False
        self._focus_lock = RLock()
        self._warmed = False
        # Seconds spent inside track(), split by step, for the report's
        # breakdown of where a frame's time goes. The analyser resets it.
        self.timing = {"pose_model": 0.0, "appearance": 0.0, "tracker_association": 0.0, "camera_motion": 0.0}
        # Pose-model output computed ahead of tracking, keyed by
        # (source frame index, inference size). See prepare_detections.
        self._prepared: dict[tuple[int, int], tuple] = {}
        # Model seconds spent earlier on prepared frames that the analysis has
        # since tracked. The analyser counts them back into the frame pass.
        self.prepared_seconds_used = 0.0

    def warmup(self, frame) -> None:
        if self._warmed:
            return
        try:
            _ = self.model.predict(
                frame,
                device=self.device,
                imgsz=SETTINGS.default_imgsz if self.uses_cuda else min(416, SETTINGS.default_imgsz),
                conf=SETTINGS.detection_conf,
                classes=[0],
                verbose=False,
            )
        except Exception as exc:                                    # noqa: BLE001
            if not self.model_path.endswith(".engine"):
                raise
            # TensorRT engines are tied to compatible NVIDIA runtimes. Fall
            # back to the original PyTorch checkpoint on another device. This
            # is the second silent way to lose TensorRT and the harder one to
            # spot: the engine file is right there, it just will not run here.
            rejected = self.model_path
            LOGGER.warning(
                "pose_engine_rejected engine=%s error=%s detail=%s - the engine exists but "
                "this runtime cannot load it, most likely built for a different GPU or "
                "TensorRT version", rejected, type(exc).__name__, str(exc)[:200],
            )
            self._focus_model = None
            # This GPU's own engine (core/trt_engine.py), built on this machine
            # by its installed TensorRT, before giving up on TensorRT. On the
            # analysis PC an old models/yolo26m-pose.engine from a newer
            # TensorRT was rejected and every analysis ran on PyTorch while the
            # 5060's engine sat beside it (2026-10-06).
            own = _own_engine_besides(rejected)
            if own is not None:
                try:
                    self.model_path = str(own)
                    self.model = YOLO(self.model_path, task=POSE_TASK)
                    _ = self.model.predict(
                        frame, device=self.device, imgsz=SETTINGS.default_imgsz,
                        conf=SETTINGS.detection_conf, classes=[0], verbose=False,
                    )
                    LOGGER.warning("pose_backend=tensorrt engine=%s (instead of the rejected %s)",
                                   own, rejected)
                    self._warmed = True
                    return
                except Exception as own_exc:                        # noqa: BLE001
                    LOGGER.warning("pose_engine_rejected engine=%s error=%s detail=%s",
                                   own, type(own_exc).__name__, str(own_exc)[:200])
            LOGGER.warning("pose_backend=pytorch_fallback model=%s - no TensorRT engine this "
                           "runtime can load, so this analysis runs slower", SETTINGS.pose_model_pt)
            self.model_path = SETTINGS.pose_model_pt
            self.model = YOLO(self.model_path, task=POSE_TASK)
            _ = self.model.predict(
                frame,
                device=self.device,
                imgsz=SETTINGS.default_imgsz if self.uses_cuda else min(416, SETTINGS.default_imgsz),
                conf=SETTINGS.detection_conf,
                classes=[0],
                verbose=False,
            )
        self._warmed = True

    def reset_tracking(self) -> None:
        """Reset identities between fights or fail before using stale tracks.

        The YOLO model is cached so we do not pay model-loading cost for every
        fight, but BoT-SORT state must never leak from one uploaded video into
        the next. Ultralytics internals can vary by version, so this deliberately
        uses feature checks rather than depending on one private layout.
        """
        predictor = getattr(self.model, "predictor", None)
        if predictor is None:
            return

        trackers = getattr(predictor, "trackers", None)
        if trackers is not None:
            for tracker in trackers:
                reset = getattr(tracker, "reset", None)
                if not callable(reset):
                    LOGGER.error("pose_tracker_reset_failed reason=unsupported_tracker")
                    raise RuntimeError("The pose tracker cannot safely reset for a new fight")
                try:
                    reset()
                except Exception as exc:
                    LOGGER.error("pose_tracker_reset_failed error_type=%s", type(exc).__name__)
                    raise RuntimeError("The pose tracker could not reset for a new fight") from exc

        # Some Ultralytics tracker callbacks use vid_path to decide whether a
        # source changed. Clearing it prevents a cached ndarray source from
        # inheriting identity state from the previous analysis.
        if hasattr(predictor, "vid_path"):
            try:
                current = predictor.vid_path
                predictor.vid_path = [None] * len(current) if isinstance(current, (list, tuple)) else None
            except Exception as exc:
                LOGGER.error("pose_tracker_reset_failed reason=video_state error_type=%s", type(exc).__name__)
                raise RuntimeError("The pose tracker could not clear the previous video state") from exc

    def warm_focus(self) -> None:
        """Load the missing-fighter search's model and run it once, while idle.

        It was loaded inside the first fight that needed it: on the RTX 5060
        (2026-12-14) the search averaged 298 ms of model time per crop over
        a fight's few dozen crops, the load included. Same model, same
        settings as recover_from_guidance; only when it is paid changes.
        """
        with self._focus_lock:
            self._focus_predict(
                np.zeros((480, 240, 3), dtype=np.uint8),
                imgsz=384 if self.uses_cuda else 320, conf=max(0.10, SETTINGS.detection_conf * 0.65))

    def _focus_on_engine(self) -> bool:
        """Whether the search runs on the main pass's TensorRT engine (WARRIORIQ_FAST_SEARCH)."""
        return (SETTINGS.fast_search and not getattr(self, "_focus_engine_failed", False)
                and str(getattr(self, "model_path", "")).endswith(".engine"))

    def _focus_predict(self, image, imgsz: int, conf: float):
        """One prediction on the search model; an engine that fails here falls back to PyTorch once."""
        try:
            on_engine = self._focus_on_engine()
            return self._get_focus_model().predict(
                _no_thinner_than(image, ENGINE_MIN_ASPECT) if on_engine else image,
                device=self.device, imgsz=imgsz, conf=conf, classes=[0], verbose=False)
        except Exception as exc:  # noqa: BLE001 - the engine was the experiment, not the search
            if not self._focus_on_engine():
                raise
            LOGGER.warning("focus_engine_failed error=%s detail=%s - the missing-fighter search "
                           "falls back to PyTorch for the rest of this run",
                           type(exc).__name__, str(exc)[:200])
            self._focus_engine_failed = True
            self._focus_model = None
            return self._get_focus_model().predict(
                image, device=self.device, imgsz=imgsz, conf=conf, classes=[0], verbose=False)

    def _get_focus_model(self):
        if self._focus_model is None:
            # Keep selection/crop geometry away from BoT-SORT's predictor.
            # A second TensorRT context can exhaust VRAM; use the PT weights,
            # unless WARRIORIQ_FAST_SEARCH asks for the engine (a second YOLO
            # object, so the tracker's own predictor is still never touched).
            focus_path = self.model_path
            pt_path = Path(SETTINGS.pose_model_pt)
            if self.model_path.endswith(".engine") and pt_path.exists() and not self._focus_on_engine():
                focus_path = str(pt_path)
            LOGGER.info("focus_backend=%s model=%s",
                        "tensorrt" if focus_path.endswith(".engine") else "pytorch", focus_path)
            self._focus_model = YOLO(focus_path, task=POSE_TASK)
        return self._focus_model

    def predict_selection(self, frame):
        """Detect candidates without changing the current analysis predictor."""
        with self._focus_lock:
            return self._get_focus_model().predict(
                frame, device=self.device, imgsz=SETTINGS.default_imgsz,
                conf=SETTINGS.detection_conf, classes=[0], verbose=False,
            )

    def _servable(self, size: int) -> int:
        """The size this backend can actually run.

        A TensorRT engine has a largest input (core/trt_engine.py); asked for
        more it fails the frame. The preflight can recommend up to 2048 for very
        small subjects, so on an engine that is capped at its ceiling - the
        closest it can come - and said once.
        """
        if not str(self.model_path).endswith(".engine"):
            return size
        from core.trt_engine import engine_max_size

        ceiling = engine_max_size()
        if size > ceiling:
            if not getattr(self, "_capped_logged", False):
                LOGGER.info("pose_imgsz_capped requested=%s engine_max=%s", size, ceiling)
                self._capped_logged = True
            return ceiling
        return size

    # ------------------------------------------------------------------
    # Pose-model output prepared ahead of tracking
    # ------------------------------------------------------------------
    # The backward identity pass (core/backtrack.py) runs the pose model on the
    # frames before the one the person picked, and the forward pass then ran
    # it again on the same frames: measured on a 0:06 clip picked at 0:03, 31
    # of its 92 model runs were repeats, 8.1 s of 29.1 s. What the model sees
    # in a frame does not depend on which way the tracker is walking, so the
    # backward pass keeps it here and the forward pass tracks from it. Only
    # the tracker's association, which does depend on direction, runs twice.

    def _track_kwargs(self, size: int) -> dict:
        return {"device": self.device, "imgsz": size, "conf": SETTINGS.detection_conf,
                "classes": [0], "verbose": False}

    def prepare_detections(self, frame, frame_index: int, imgsz: int | None = None) -> None:
        """Run the pose model on ``frame`` now and keep the result for track()."""
        size = self._servable(int(imgsz or SETTINGS.default_imgsz))
        started = time.perf_counter()
        callbacks = getattr(self.model, "callbacks", {})
        # The model's callbacks would hand these detections to the live
        # tracker as though this frame had been tracked. Take the tracking
        # callbacks out for this one call, and put them back whatever happens.
        held = {}
        for event in ("on_predict_start", "on_predict_postprocess_end"):
            current = callbacks.get(event)
            if current:
                held[event] = list(current)
                current[:] = [cb for cb in current if not _is_tracking_callback(cb)]
        try:
            # The same arguments model.track passes, so the boxes are the ones
            # tracking this frame would have been given.
            result = self.model.predict(frame, mode="track", batch=1, **self._track_kwargs(size))[0]
        finally:
            for event, saved in held.items():
                callbacks[event][:] = saved
        boxes = result.boxes.data.detach().cpu().numpy() if result.boxes is not None else None
        keypoints = result.keypoints.data.detach().cpu().numpy() if result.keypoints is not None else None
        self._prepared[(int(frame_index), size)] = (
            boxes, keypoints, result.path, result.names, time.perf_counter() - started)

    def prepare_detections_batch(self, frames: list[tuple[int, object]], imgsz: int | None = None) -> None:
        """prepare_detections for several frames in one model call.

        The results are kept exactly as prepare_detections keeps them, so the
        forward pass cannot tell the two apart. If the batched call fails - an
        engine built for batch 1 refuses a larger batch - each frame is
        prepared on its own instead: batching may cost nothing but speed.
        """
        if not frames:
            return
        if len(frames) == 1 or SETTINGS.pose_batch_size <= 1:
            for index, frame in frames:
                self.prepare_detections(frame, index, imgsz)
            return
        size = self._servable(int(imgsz or SETTINGS.default_imgsz))
        started = time.perf_counter()
        callbacks = getattr(self.model, "callbacks", {})
        held = {}
        for event in ("on_predict_start", "on_predict_postprocess_end"):
            current = callbacks.get(event)
            if current:
                held[event] = list(current)
                current[:] = [cb for cb in current if not _is_tracking_callback(cb)]
        try:
            results = self.model.predict([frame for _, frame in frames], mode="track", batch=len(frames),
                                         **self._track_kwargs(size))
        except Exception as exc:                                    # noqa: BLE001
            LOGGER.info("pose_batch_unavailable size=%s error=%s - preparing frame by frame",
                        len(frames), type(exc).__name__)
            results = None
        finally:
            for event, saved in held.items():
                callbacks[event][:] = saved
        if results is None or len(results) != len(frames):
            for index, frame in frames:
                self.prepare_detections(frame, index, imgsz)
            return
        share = (time.perf_counter() - started) / len(frames)
        for (index, _), result in zip(frames, results, strict=True):
            boxes = result.boxes.data.detach().cpu().numpy() if result.boxes is not None else None
            keypoints = result.keypoints.data.detach().cpu().numpy() if result.keypoints is not None else None
            self._prepared[(int(index), size)] = (boxes, keypoints, result.path, result.names, share)

    def forget_prepared(self) -> None:
        self._prepared.clear()
        self.prepared_seconds_used = 0.0

    _tracked_before = 0.0
    # Crops and model seconds of the missing-fighter search; the analysis
    # sets a fresh dict per frame pass (core/analyzer.py).
    search_stats: dict | None = None

    @staticmethod
    def _model_split(result) -> tuple[float, float, float] | None:
        """Ultralytics' own preprocess / inference / postprocess seconds for this call."""
        speed = getattr(result, "speed", None)
        if not isinstance(speed, dict):
            return None
        try:
            return tuple(max(0.0, float(speed[key]) / 1000.0)
                         for key in ("preprocess", "inference", "postprocess"))
        except (KeyError, TypeError, ValueError):
            return None

    def _add_time(self, key: str, seconds: float) -> None:
        # .get, not +=: the analysis replaces self.timing between passes, and a
        # timer must never be what fails an analysis (2026-11-30).
        self.timing[key] = self.timing.get(key, 0.0) + seconds

    def _instrument_tracker(self) -> None:
        """Time the live tracker's update and its camera-motion step, once per tracker.

        Measurement only, plus one optional setting: WARRIORIQ_GMC_DOWNSCALE
        runs BoT-SORT's camera-motion estimate (sparse optical flow, on the
        CPU) on a smaller copy of each frame. Unset, nothing about tracking
        changes; it is for an A/B run on the analysis PC with the who-is-who
        benchmark before it is ever made the default. WARRIORIQ_FAST_CAMERA_MOTION
        is the same as an on/off switch (FAST_GMC_DOWNSCALE), for run-speed-test.bat.
        """
        trackers = getattr(getattr(self.model, "predictor", None), "trackers", None)
        if not trackers:
            return
        tracker = trackers[0]
        if getattr(tracker, "_wiq_timed", False):
            return
        tracker._wiq_timed = True
        self.timing.setdefault("tracker_association", 0.0)
        self.timing.setdefault("camera_motion", 0.0)
        gmc = getattr(tracker, "gmc", None)
        if gmc is not None:
            base = gmc.downscale
            if SETTINGS.gmc_downscale:
                base = max(1, int(SETTINGS.gmc_downscale))
            elif SETTINGS.fast_camera_motion:
                base = FAST_GMC_DOWNSCALE

            def use(downscale: int) -> None:
                if downscale == gmc.downscale:
                    return
                gmc.downscale = downscale
                # The tracker has already kept a frame at the old size;
                # without a reset every later frame is a different size,
                # optical flow fails on each one and BoT-SORT quietly runs
                # with no camera-motion correction at all (2026-12-06 speed
                # test: thousands of "GMC failed" warnings).
                reset = getattr(gmc, "reset_params", None)
                if callable(reset):
                    reset()

            use(base)
            apply = gmc.apply

            def timed_apply(*args, **kwargs):
                raw_frame = args[0] if args else kwargs.get("raw_frame")
                shape = getattr(raw_frame, "shape", None)
                if shape is not None and len(shape) >= 2:
                    # Only differs from `base` for videos above 1440p, and
                    # then from the first frame on (see GMC_MAX_WORKING_SIDE).
                    use(gmc_downscale_for(shape, base))
                started = time.perf_counter()
                try:
                    return apply(*args, **kwargs)
                finally:
                    self._add_time("camera_motion", time.perf_counter() - started)
            gmc.apply = timed_apply
        update = tracker.update

        def timed_update(*args, **kwargs):
            started = time.perf_counter()
            motion_before = self.timing.get("camera_motion", 0.0)
            try:
                return update(*args, **kwargs)
            finally:
                spent = time.perf_counter() - started
                self._add_time("tracker_association",
                               spent - (self.timing.get("camera_motion", 0.0) - motion_before))
        tracker.update = timed_update

    def _prepared_tracker(self):
        """The live tracker, when it can be fed prepared detections exactly as
        Ultralytics' own callback would feed it; otherwise None."""
        trackers = getattr(getattr(self.model, "predictor", None), "trackers", None)
        if not trackers:
            return None
        tracker = trackers[0]
        args = getattr(tracker, "args", None)
        # Appearance features and per-frame extras come from inside the model
        # run, which a prepared frame does not repeat.
        if hasattr(type(tracker), "compute_frame_extras") or getattr(args, "with_reid", False):
            return None
        return tracker

    @staticmethod
    def _track_prepared(tracker, prepared, frame):
        """What ultralytics.trackers.track.on_predict_postprocess_end does."""
        boxes, keypoints, path, names, _ = prepared
        result = Results(
            frame, path=path, names=names,
            boxes=None if boxes is None else torch.from_numpy(boxes),
            keypoints=None if keypoints is None else torch.from_numpy(keypoints))
        tracks = tracker.update(result.boxes.cpu().numpy(), frame, feats=None)
        if len(tracks) == 0:
            return result
        result = result[tracks[:, -1].astype(int)]
        result.update(boxes=torch.as_tensor(tracks[:, :-1]))
        return result

    def track(self, frame, imgsz: int | None = None, frame_index: int | None = None) -> list[PersonObservation]:
        size = self._servable(int(imgsz or SETTINGS.default_imgsz))
        started = time.perf_counter()
        prepared = self._prepared.get((int(frame_index), size)) if frame_index is not None else None
        tracker = self._prepared_tracker() if prepared is not None else None
        live = tracker is None
        if not live:
            result = self._track_prepared(tracker, prepared, frame)
            self.prepared_seconds_used += prepared[-1]
        else:
            result = self.model.track(frame, persist=True, tracker=SETTINGS.tracker,
                                      **self._track_kwargs(size))[0]
        self._instrument_tracker()
        parse_started = time.perf_counter()
        people = self.parse(result, frame)
        appearance_started = time.perf_counter()
        # "pose_model" is the model alone: the tracker's own time, measured
        # inside it (_instrument_tracker), is reported beside it (2026-11-30:
        # 55 ms "pose model" per frame on a TensorRT engine was mostly not the model).
        tracked = self.timing.get("tracker_association", 0.0) + self.timing.get("camera_motion", 0.0)
        call = (parse_started - started) - (tracked - self._tracked_before)
        self._tracked_before = tracked
        self._add_time("pose_parse", appearance_started - parse_started)
        split = self._model_split(result) if live else None
        if split is None:
            self._add_time("pose_model", call)
        else:
            # 2026-11-30: still 53 ms a frame with the tracker taken out. Ultralytics
            # times its own three steps (GPU-synchronised); what is left of the
            # call is its per-call setup. Measurement only.
            preprocess, inference, postprocess = split
            self._add_time("pose_preprocess", preprocess)
            self._add_time("pose_model", inference)
            self._add_time("pose_postprocess", postprocess)
            self._add_time("pose_call_overhead", max(0.0, call - preprocess - inference - postprocess))
        # One batched pass for the whole frame, so the identity manager can
        # compare learned appearance instead of a colour histogram. See
        # core/reid.py for why the histogram is not enough here.
        if people:
            boxes = np.asarray([p.box for p in people], dtype=np.float32)
            vectors = embed(frame, boxes)
            # And who the official is, which is a categorical question the
            # comparative guards cannot answer. See core/referee.py.
            verdicts = referee_probabilities(frame, boxes)
            # Both helpers return one entry per box, including on failure,
            # so a mismatch here would be a bug rather than a bad frame.
            for person, vector, verdict in zip(people, vectors, verdicts, strict=True):
                person.reid = vector
                person.referee_prob = verdict
                if SETTINGS.clothed_official_filter_enabled:
                    person.torso_skin = torso_skin_share(frame, person.box)
                # Kit colours for anyone the identity manager might refuse as
                # an official, so it can check whether they wear a fighter's
                # kit (SETTINGS.official_kit_override).
                if (SETTINGS.official_kit_override and verdict is not None
                        and float(verdict) >= SETTINGS.official_track_floor_probability
                        and float(person.box[3] - person.box[1]) >= HANDOFF_MIN_BOX_HEIGHT):
                    person.kit_colours = region_colours(frame, person.box)
        self.timing["appearance"] += time.perf_counter() - appearance_started
        return people

    def recover_from_guidance(
        self,
        frame: np.ndarray,
        guidance: dict[str, np.ndarray] | None,
        existing: list[PersonObservation],
    ) -> list[PersonObservation]:
        """Run focused pose inference where SAM sees a fighter YOLO missed."""
        if not guidance:
            return []
        from core.identity import box_iou

        height, width = frame.shape[:2]
        # How much an existing detection must overlap the expected box for the
        # fighter to count as already found. 0.12 skipped every fighter standing
        # next to the opponent - in an exchange, always - and a kicking fighter
        # is exactly the one the detector misses (see SEARCH_BESIDE_OPPONENT).
        found_iou = 0.50 if SEARCH_BESIDE_OPPONENT else 0.12
        requests: list[tuple[str, np.ndarray, int, int, np.ndarray]] = []
        for name in ("A", "B"):
            guide = guidance.get(name)
            if guide is None or any(box_iou(guide, person.box) >= found_iou for person in existing):
                continue
            x1, y1, x2, y2 = map(float, guide)
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            cx1 = max(0, int(x1 - 0.45 * bw))
            cy1 = max(0, int(y1 - 0.30 * bh))
            cx2 = min(width, int(x2 + 0.45 * bw))
            cy2 = min(height, int(y2 + 0.30 * bh))
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.shape[0] >= 20 and crop.shape[1] >= 12:
                requests.append((name, guide, cx1, cy1, crop))
        if not requests:
            return []

        # One crop per call rather than one batched call over the list.
        #
        # The batch was not "guaranteed one result per request" as the comment
        # here used to claim: the crops are cut to each fighter and so have
        # different shapes, and Ultralytics returned fewer results than inputs,
        # dying inside its own predictor at `self.results[i].speed = {` with
        # `IndexError: list index out of range`. That took the whole analysis
        # with it, which is why WARRIORIQ_SAM_CONTINUOUS=true crashed on the
        # first fighter it tried to recover - a setting core/config.py invites
        # the reader to turn on.
        #
        # This path only runs where SAM sees a fighter YOLO missed, a handful of
        # frames in a round, so looping costs nothing worth protecting.
        search_started = time.perf_counter()
        with self._focus_lock:
            results = [
                self._focus_predict(
                    request[4],
                    imgsz=384 if self.uses_cuda else 320,
                    conf=max(0.10, SETTINGS.detection_conf * 0.65),
                )[0]
                for request in requests
            ]
        # How many crops the search runs and what the model costs on them
        # (2026-12-14: the search was 18 ms a frame on the RTX 5060 and nothing
        # said how much of it was the model). Measurement only.
        if self.search_stats is not None:
            self.search_stats["crops"] += len(requests)
            self.search_stats["model_seconds"] += time.perf_counter() - search_started
        recovered: list[PersonObservation] = []
        for (name, guide, offset_x, offset_y, crop), result in zip(requests, results, strict=True):
            candidates = self.parse(result, crop)
            best = None
            best_score = -1.0
            for candidate in candidates:
                candidate.box[[0, 2]] += offset_x
                candidate.box[[1, 3]] += offset_y
                if candidate.keypoints is not None:
                    valid = (candidate.keypoints[:, 0] > 0) & (candidate.keypoints[:, 1] > 0)
                    candidate.keypoints[valid, 0] += offset_x
                    candidate.keypoints[valid, 1] += offset_y
                # The crop now reaches the opponent too. Somebody the whole-frame
                # pass already found is never offered as the missing fighter.
                if SEARCH_BESIDE_OPPONENT and any(box_iou(candidate.box, person.box) >= 0.50 for person in existing):
                    continue
                score = 0.75 * box_iou(guide, candidate.box) + 0.25 * candidate.confidence
                if score > best_score:
                    best, best_score = candidate, score
            if best is not None and best_score >= 0.18:
                best.track_id = -1001 if name == "A" else -1002
                best.appearance = appearance_hist(frame, best.box)
                best.pose_signature = pose_signature(best.keypoints, best.box)
                # Scored like every detection, or the referee filter cannot see
                # it: on a real bout A's stand-in was the referee, standing
                # where A had been expected.
                best.referee_prob = (referee_probabilities(frame, best.box.reshape(1, 4)) or [None])[0]
                best.torso_skin = torso_skin_share(frame, best.box)
                recovered.append(best)
        return recovered

    @staticmethod
    def parse(result, frame) -> list[PersonObservation]:
        people: list[PersonObservation] = []
        if result.boxes is None or len(result.boxes) == 0:
            return people

        boxes = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        ids = None
        if result.boxes.id is not None:
            ids = result.boxes.id.detach().cpu().numpy().astype(int)

        keypoints_xy = None
        keypoints_conf = None
        if result.keypoints is not None:
            if result.keypoints.xy is not None:
                keypoints_xy = result.keypoints.xy.detach().cpu().numpy()
            if result.keypoints.conf is not None:
                keypoints_conf = result.keypoints.conf.detach().cpu().numpy()

        for i, box in enumerate(boxes):
            kp = np.asarray(keypoints_xy[i], dtype=np.float32) if keypoints_xy is not None else None
            obs = PersonObservation(
                track_id=int(ids[i]) if ids is not None and i < len(ids) else None,
                box=np.asarray(box, dtype=np.float32),
                confidence=float(confs[i]),
                keypoints=kp,
                keypoint_conf=np.asarray(keypoints_conf[i], dtype=np.float32) if keypoints_conf is not None else None,
            )
            obs.appearance = appearance_hist(frame, obs.box)
            obs.pose_signature = pose_signature(kp, obs.box)
            people.append(obs)
        return people


def _is_tracking_callback(callback) -> bool:
    from ultralytics.trackers import track as ultralytics_track

    return getattr(callback, "func", None) in (
        ultralytics_track.on_predict_start, ultralytics_track.on_predict_postprocess_end)


def find_initial_people(manual_a, manual_b, people: list[PersonObservation], frame=None):
    from core.identity import box_iou, normalized_distance

    def match(selection, candidates, excluded=None):
        available = [person for person in candidates if person is not excluded]
        if not available:
            return None, -1.0
        ranked = sorted(
            available,
            key=lambda person: (box_iou(selection, person.box), -normalized_distance(selection, person.box)),
            reverse=True,
        )
        best = ranked[0]
        overlap = box_iou(selection, best.box)
        # The first identity decision is irreversible enough to seed SAM2 and
        # every later pose/action result.  Centre distance alone is unsafe in a
        # fight because the referee often stands immediately beside or between
        # the selected fighters.  A detector candidate therefore has to agree
        # with a meaningful area of the user's box; otherwise the exact manual
        # selection becomes the temporary anchor.
        return (best, overlap) if overlap >= SETTINGS.min_initial_iou else (None, overlap)

    def manual_anchor(selection):
        """Create a temporary identity anchor when first-frame detection misses.

        The user-confirmed box is stronger evidence than aborting the fight.
        A later tracked observation can acquire a real BoT-SORT ID through the
        normal appearance/position recovery path.
        """
        box = np.asarray(selection, dtype=np.float32)
        return PersonObservation(
            track_id=None,
            box=box,
            confidence=0.55,
            keypoints=None,
            keypoint_conf=None,
            appearance=appearance_hist(frame, box) if frame is not None else None,
            # Without this the anchor has no learned appearance, every
            # comparison returns "no opinion", and the learned gate quietly
            # never runs while looking enabled.
            reid=(embed(frame, box.reshape(1, 4)) or [None])[0] if frame is not None else None,
            referee_prob=(
                referee_probabilities(frame, box.reshape(1, 4)) or [None]
            )[0] if frame is not None else None,
            torso_skin=torso_skin_share(frame, box),
            pose_signature=None,
        )

    best_a, iou_a = match(manual_a, people)
    best_b, iou_b = match(manual_b, people, best_a)

    if best_a is None:
        best_a, iou_a = manual_anchor(manual_a), 0.0
    if best_b is None:
        best_b, iou_b = manual_anchor(manual_b), 0.0
    if best_a.track_id is not None and best_b.track_id is not None and best_a.track_id == best_b.track_id:
        raise RuntimeError("Fighter A and B received the same initial tracker ID.")
    return best_a, best_b, float(iou_a), float(iou_b)
