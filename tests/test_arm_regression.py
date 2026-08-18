"""Regression locks for the arm subsystem as it was tuned live on hardware.

Everything here pins behavior that was found by iterating against the real
arm and glasses - the gyro fast channel, the head-aim vision snap, the
handover grace, the registration outlier guard, the overlay - so a later
refactor cannot silently change it. Hermetic: MockArm, MockCamera, mock
detectors, and a fake matcher/gyro; no torch, no serial port, no sockets.
"""

import time
from collections import deque
from dataclasses import replace

import cv2
import numpy as np
import pytest

from lstk_eye.arm import targets as targets_mod
from lstk_eye.arm.bus import MockArm
from lstk_eye.arm.camera import MockCamera
from lstk_eye.arm.detect import Detection, MockPersonDetector
from lstk_eye.arm.gaze import GazeMatch, PointTracker
from lstk_eye.arm.imu import HeadGyro, ImuSample, parse_datagram
from lstk_eye.arm.service import ArmService, _draw_overlay
from lstk_eye.arm.targets import GazeTargetSource, PersonTargetSource, Target, TargetSource
from lstk_eye.config import ArmConfig

# --- helpers ---------------------------------------------------------------


class _Clock:
    """Stand-in for the ``time`` module inside a source under test."""

    def __init__(self, t: float = 1000.0):
        self.t = t

    def monotonic(self) -> float:
        return self.t

    def perf_counter(self) -> float:
        return self.t


def _frame(w: int = 64, h: int = 48) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _person(cx: float, cy: float, w: float = 0.2, h: float = 0.4, track_id: int | None = None):
    return Detection(x=cx - w / 2, y=cy - h / 2, w=w, h=h, conf=0.9, track_id=track_id)


def _textured(w: int = 640, h: int = 480, seed: int = 7) -> np.ndarray:
    """A busy synthetic scene: enough corners for goodFeaturesToTrack / LK."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    for _ in range(70):
        x0, y0 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        bw = int(rng.integers(14, 70))
        color = tuple(int(c) for c in rng.integers(30, 255, size=3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bw), color, -1)
        else:
            cv2.circle(img, (x0, y0), bw // 2, color, -1)
    for _ in range(40):
        p0 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        color = tuple(int(c) for c in rng.integers(30, 255, size=3))
        cv2.line(img, p0, p1, color, int(rng.integers(1, 4)))
    return img


class _FakeGyro:
    """The surface ArmService uses from HeadGyro: a queue of deltas that the
    test pops one per tick."""

    def __init__(self):
        self.alive = True
        self.rate_hz = 100.0
        self.queue: deque[tuple[float, float]] = deque()
        self.pops = 0
        self.stopped = False

    def pop_delta(self) -> tuple[float, float]:
        self.pops += 1
        return self.queue.popleft() if self.queue else (0.0, 0.0)

    def stop(self) -> None:
        self.stopped = True


class _FakeGazeSource(TargetSource):
    """A head-gyro source with a scriptable target and anchor timestamp."""

    name = "gaze"
    uses_head_gyro = True

    def __init__(self, point: tuple[float, float] | None = None, anchor_eye_ts: float = 0.0):
        self.point = point
        self.anchor_eye_ts = anchor_eye_ts
        self.head_moved_at = 0.0
        self.eye_frames = 1
        self.arm_settled = True
        self.calls = 0

    def target(self, frame_bgr: np.ndarray) -> Target | None:
        self.calls += 1
        if self.point is None:
            return None
        return Target(x=self.point[0], y=self.point[1], label="gaze")

    def status(self) -> str:
        return "locked"


class _FakeMatcher:
    """The matcher surface GazeTargetSource needs: cache an eye frame, then
    answer ``locate`` with whatever the test scripted."""

    def __init__(self):
        self._eye: np.ndarray | None = None
        self.result: GazeMatch | None = None
        self.locates = 0

    def set_eye_frame(self, gray: np.ndarray) -> bool:
        self._eye = gray
        return True

    @property
    def has_eye_frame(self) -> bool:
        return self._eye is not None

    @property
    def eye_gray(self) -> np.ndarray | None:
        return self._eye

    def locate(self, arm_bgr: np.ndarray, gaze_xy: tuple[float, float]) -> GazeMatch | None:
        self.locates += 1
        return self.result


def _service(gyro=None, bus: MockArm | None = None, **cfg_kw):
    bus = bus or MockArm()
    camera = MockCamera()
    cfg = ArmConfig(backend="mock", **cfg_kw)
    return ArmService(bus, camera, cfg, gyro=gyro), bus, camera


def _gaze_source(matcher: _FakeMatcher, **kw) -> GazeTargetSource:
    src = GazeTargetSource(matcher, (0.5, 0.5), async_registration=False, **kw)
    # The source dumps every registration attempt to runs/gaze for live
    # debugging; tests must not litter the repo.
    src._dump_dir = None
    return src


def _warm_up(gyro: HeadGyro, now: float, gyro_xyz=(0.0, 0.0, 0.0), t_ms0: int = 0) -> int:
    """Feed the 100 bias samples the integrator needs before it integrates."""
    t_ms = t_ms0
    for i in range(100):
        gyro.feed(ImuSample(seq=i, t_ms=t_ms, gyro=gyro_xyz, accel=(0.0, 0.0, 1.0)), now=now)
        t_ms += 100
    return t_ms


def _red(img: np.ndarray) -> np.ndarray:
    """Mask of accent-colored (BGR 0,40,255) ink, tolerant of anti-aliasing."""
    b, g, r = (img[:, :, i].astype(int) for i in range(3))
    return (r > 60) & (r > b + 40) & (r > g + 20)


def _gray(img: np.ndarray) -> np.ndarray:
    """Mask of the muted gray (110,110,110) used for un-chosen / stale marks."""
    b, g, r = (img[:, :, i].astype(int) for i in range(3))
    return (r > 30) & (abs(r - b) < 12) & (abs(r - g) < 12)


# --- imu.parse_datagram ----------------------------------------------------


def test_parse_datagram_reads_a_gyro_line():
    """"G seq ms gx gy gz ax ay az" - the wire format the glasses send."""
    s = parse_datagram(b"G 7 1000 1.5 -2.0 3.25 0.0 0.1 0.98")
    assert s == ImuSample(seq=7, t_ms=1000, gyro=(1.5, -2.0, 3.25), accel=(0.0, 0.1, 0.98))
    # Trailing fields (future additions) are ignored, not rejected.
    assert parse_datagram(b"G 1 2 0 0 0 0 0 1 extra") is not None


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"G",
        b"X 7 1000 1 2 3 4 5 6",  # wrong tag
        b"G 7 1000 1 2 3",  # too short
        b"G a 1000 1 2 3 4 5 6",  # seq is not an int
        b"G 7 1000 1 2 x 4 5 6",  # gyro is not a float
    ],
)
def test_parse_datagram_rejects_malformed_lines(data):
    assert parse_datagram(data) is None


# --- imu.HeadGyro ----------------------------------------------------------


def test_gyro_integrates_with_the_configured_axis_mapping_and_signs():
    """"-z" yaw / "-y" pitch: the mounted sensor's axes and signs are a config
    string, and the integral is rate * dt in degrees."""
    now = time.monotonic()
    gyro = HeadGyro(yaw_axis="-z", pitch_axis="-y")
    t_ms = _warm_up(gyro, now)
    gyro.feed(ImuSample(seq=100, t_ms=t_ms, gyro=(99.0, 4.0, 10.0), accel=(0, 0, 1)), now=now)
    # 100 ms of 10 deg/s about z, negated; 4 deg/s about y, negated; x unused.
    assert gyro.pop_delta() == pytest.approx((-1.0, -0.4))


def test_gyro_bias_is_the_median_of_the_first_hundred_samples():
    """Warm-up is a median, so a head that moves while the server starts
    cannot poison the bias (a mean would)."""
    now = time.monotonic()
    gyro = HeadGyro(yaw_axis="z", pitch_axis="y")
    t_ms = 0
    for i in range(100):
        moving = (0.0, 30.0, 40.0) if i >= 80 else (0.0, 0.0, 0.0)
        gyro.feed(ImuSample(seq=i, t_ms=t_ms, gyro=moving, accel=(0, 0, 1)), now=now)
        t_ms += 100
    assert gyro.bias == pytest.approx((0.0, 0.0, 0.0))
    assert gyro.samples == 100
    assert gyro.pop_delta() == (0.0, 0.0), "the warm-up window integrates nothing"

    gyro.feed(ImuSample(seq=100, t_ms=t_ms, gyro=(0.0, 0.0, 10.0), accel=(0, 0, 1)), now=now)
    assert gyro.pop_delta() == pytest.approx((1.0, 0.0))


def test_gyro_constant_rotation_during_warmup_becomes_the_bias():
    """The flip side of the median: whatever the sensor reads for the whole
    warm-up IS its zero, so the same reading afterwards is no rotation."""
    now = time.monotonic()
    gyro = HeadGyro(yaw_axis="z", pitch_axis="y")
    t_ms = _warm_up(gyro, now, gyro_xyz=(0.0, 0.0, 5.0))
    assert gyro.bias == pytest.approx((0.0, 0.0, 5.0))
    gyro.feed(ImuSample(seq=100, t_ms=t_ms, gyro=(0.0, 0.0, 5.0), accel=(0, 0, 1)), now=now)
    assert gyro.pop_delta() == pytest.approx((0.0, 0.0))


def test_gyro_pop_delta_resets_the_accumulation():
    now = time.monotonic()
    gyro = HeadGyro(yaw_axis="z", pitch_axis="y")
    t_ms = _warm_up(gyro, now)
    for seq in (100, 101):
        gyro.feed(ImuSample(seq=seq, t_ms=t_ms, gyro=(0.0, 0.0, 10.0), accel=(0, 0, 1)), now=now)
        t_ms += 100
    assert gyro.pop_delta() == pytest.approx((2.0, 0.0)), "two 100 ms samples accumulate"
    assert gyro.pop_delta() == (0.0, 0.0), "a pop is a take, not a peek"


def test_gyro_dt_between_samples_is_capped_at_a_tenth_of_a_second():
    """A WiFi gap must not turn into a huge integration step."""
    now = time.monotonic()
    gyro = HeadGyro(yaw_axis="z", pitch_axis="y")
    t_ms = _warm_up(gyro, now)
    gyro.feed(
        ImuSample(seq=100, t_ms=t_ms + 5000, gyro=(0.0, 0.0, 10.0), accel=(0, 0, 1)), now=now
    )
    assert gyro.pop_delta() == pytest.approx((1.0, 0.0)), "5 s of silence counts as 0.1 s"


def test_gyro_stale_stream_pops_zero_and_forgets_the_accumulation():
    """Glasses off / WiFi gap: the arm must not act on an old integral."""
    stopped = time.monotonic() - 5.0
    gyro = HeadGyro(yaw_axis="z", pitch_axis="y", stale_s=0.5)
    t_ms = _warm_up(gyro, stopped)
    gyro.feed(ImuSample(seq=100, t_ms=t_ms, gyro=(0.0, 0.0, 10.0), accel=(0, 0, 1)), now=stopped)
    assert gyro.alive is False
    assert gyro.pop_delta() == (0.0, 0.0)
    # And the discarded accumulation does not come back when the stream does.
    gyro.feed(
        ImuSample(seq=101, t_ms=t_ms + 100, gyro=(0.0, 0.0, 0.0), accel=(0, 0, 1)),
        now=time.monotonic(),
    )
    assert gyro.alive is True
    assert gyro.pop_delta() == pytest.approx((0.0, 0.0))


# --- ArmService: gyro feed-forward -----------------------------------------


def test_gyro_delta_moves_the_aim_by_imu_gain_times_the_head_rotation():
    gyro = _FakeGyro()
    svc, _, cam = _service(gyro, imu_gain=0.5)
    svc.set_source(_FakeGazeSource())  # no target: only the fast channel acts
    gyro.queue.append((4.0, 2.0))
    cam.push(_frame())
    svc.tick(now=100.0)
    assert (svc.status().pan, svc.status().tilt) == pytest.approx((2.0, 1.0))


def test_gyro_feed_forward_is_clamped_to_the_aim_cone():
    gyro = _FakeGyro()
    svc, _, cam = _service(gyro, imu_gain=1.0, pan_range_deg=5.0, tilt_range_deg=3.0)
    svc.set_source(_FakeGazeSource())
    for i in range(3):
        gyro.queue.append((10.0, -10.0))
        cam.push(_frame())
        svc.tick(now=100.0 + i / 30)
    assert svc.cones == (-5.0, 5.0, -3.0, 3.0)
    assert (svc.status().pan, svc.status().tilt) == pytest.approx((5.0, -3.0))


def test_a_single_tick_of_head_rotation_is_clamped_to_fifteen_degrees():
    """A burst of datagrams arriving at once (or a wild swing) may not fling
    the arm: one tick moves the goal by at most 15 deg of head rotation."""
    gyro = _FakeGyro()
    svc, _, cam = _service(gyro, imu_gain=1.0)
    svc.set_source(_FakeGazeSource())
    gyro.queue.append((100.0, -80.0))
    cam.push(_frame())
    svc.tick(now=100.0)
    assert (svc.status().pan, svc.status().tilt) == pytest.approx((15.0, -15.0))


def test_set_source_drains_the_head_rotation_accumulated_while_idle():
    """Whatever the head did while no mode was listening is not a command."""
    gyro = _FakeGyro()
    svc, _, cam = _service(gyro, imu_gain=1.0)
    gyro.queue.append((30.0, 20.0))
    svc.set_source(_FakeGazeSource())
    assert gyro.pops == 1 and not gyro.queue, "set_source pops the stale delta"
    cam.push(_frame())
    svc.tick(now=100.0)
    assert (svc.status().pan, svc.status().tilt) == pytest.approx((0.0, 0.0))


def test_service_stop_stops_the_gyro():
    gyro = _FakeGyro()
    svc, _, _ = _service(gyro, stance_s=0.0)
    svc.stop()
    assert gyro.stopped is True


# --- ArmService: head-aim vision path --------------------------------------


def test_fresh_anchor_takes_the_whole_vision_residual_in_one_command():
    """One clean move, not an exponential creep: goal = measured pose + the
    image error (gain-damped), applied whole on the first frame of an anchor."""
    gyro = _FakeGyro()
    svc, _, cam = _service(gyro)
    svc.set_source(_FakeGazeSource(point=(0.55, 0.5), anchor_eye_ts=1.0))
    cam.push(_frame())
    svc.tick(now=100.0)
    # 0.05 of a 60 deg fov = 3 deg, damped by gain 0.95; tilt is centered so
    # the deadband leaves it alone.
    assert svc.status().pan == pytest.approx(2.85)
    assert svc.status().tilt == pytest.approx(0.0)
    assert svc.status().residual_deg == pytest.approx(2.85)


def test_fresh_anchor_snap_is_capped_by_vision_snap_cap_deg():
    gyro = _FakeGyro()
    svc, _, cam = _service(gyro, vision_snap_cap_deg=12.0)
    svc.set_source(_FakeGazeSource(point=(0.75, 0.5), anchor_eye_ts=1.0))
    cam.push(_frame())
    svc.tick(now=100.0)
    assert svc.status().residual_deg == pytest.approx(14.25), "the residual is reported whole"
    assert svc.status().pan == pytest.approx(12.0), "but only the cap is flown"


def test_later_frames_on_the_same_anchor_only_trim():
    """After the snap, further measurements of the SAME anchor are noise, not
    motion: each one bleeds vision_blend of the residual, capped."""
    gyro = _FakeGyro()
    svc, _, cam = _service(
        gyro, vision_snap_cap_deg=12.0, vision_blend=0.5, vision_blend_cap_deg=10.0
    )
    svc.set_source(_FakeGazeSource(point=(0.75, 0.5), anchor_eye_ts=1.0))
    cam.push(_frame())
    svc.tick(now=100.0)
    snap = svc.status().pan
    assert snap == pytest.approx(12.0)

    cam.push(_frame())
    svc.tick(now=100.0 + 1 / 30)
    # Residual 14.25 - 12.0 = 2.25, half of it, from a still measured pose.
    assert svc.status().pan == pytest.approx(12.0 + 0.5 * 2.25)

    prev = svc.status().pan
    for i in range(2, 8):
        cam.push(_frame())
        svc.tick(now=100.0 + i / 30)
        step = abs(svc.status().pan - prev)
        assert step <= 10.0 + 1e-9, "a trim never exceeds vision_blend_cap_deg"
        prev = svc.status().pan


def test_a_pre_turn_anchor_is_ignored_until_a_post_turn_registration():
    """While the head turns, the tracked point still sits on the old gaze
    target; an anchor computed before the turn must not steer the arm."""
    gyro = _FakeGyro()
    svc, _, cam = _service(gyro, imu_gain=1.0)
    source = _FakeGazeSource(point=(0.75, 0.5), anchor_eye_ts=0.0)
    svc.set_source(source)

    gyro.queue.append((5.0, 0.0))  # a turn: 5 deg in one 1/30 s tick = 150 dps
    cam.push(_frame())
    svc.tick(now=100.0)
    assert svc.status().pan == pytest.approx(5.0), "only the gyro moved the goal"

    source.anchor_eye_ts = 99.0  # an eye frame from before the turn
    cam.push(_frame())
    svc.tick(now=100.0 + 1 / 30)
    assert svc.status().pan == pytest.approx(5.0), "stale anchor: vision stays silent"

    source.anchor_eye_ts = 101.0  # the post-turn registration lands
    cam.push(_frame())
    svc.tick(now=100.0 + 2 / 30)
    assert svc.status().pan > 5.0, "a post-turn anchor re-aims at once"


def test_a_head_turn_stamps_head_moved_at_on_the_service_and_the_source():
    gyro = _FakeGyro()
    svc, _, cam = _service(gyro, head_turn_dps=30.0)
    source = _FakeGazeSource()
    svc.set_source(source)

    gyro.queue.append((0.1, 0.0))  # 3 deg/s: a living head, not a turn
    cam.push(_frame())
    svc.tick(now=100.0)
    assert svc._head_still is True
    assert svc._head_moved_at == 0.0 and source.head_moved_at == 0.0

    gyro.queue.append((5.0, 0.0))  # 150 deg/s
    cam.push(_frame())
    svc.tick(now=100.0 + 1 / 30)
    assert svc._head_still is False
    assert svc._head_moved_at == pytest.approx(100.0 + 1 / 30)
    assert source.head_moved_at == pytest.approx(100.0 + 1 / 30)


# --- ArmService: measured pose bookkeeping ----------------------------------
#
# NOTE: this build carries no servo-sag estimator (no _sag_pan/_sag_tilt and
# no counted trims at rest - commit 3c45c13 reverted the arm core to the
# pre-integrator state and the sag is compensated servo-side with I=16
# instead). What the loop does keep is the measured-pose history the vision
# path pairs frames with; that is what is locked here.


def test_sample_pose_keeps_the_measured_pose_and_its_history():
    bus = MockArm(start={"shoulder_pan": 4.0, "wrist_flex": -2.0})
    svc, bus, cam = _service(bus=bus)
    svc.set_source(PersonTargetSource(MockPersonDetector([]), hold_s=0.0))
    cam.push(_frame())
    svc.tick(now=100.0)
    assert svc._measured == pytest.approx((4.0, -2.0))
    assert svc._prev_measured is None, "one sample is not a velocity"

    bus.write_goals({"shoulder_pan": 9.0})
    cam.push(_frame())
    svc.tick(now=100.1)
    assert svc._prev_measured == pytest.approx((4.0, -2.0))
    assert svc._measured == pytest.approx((9.0, -2.0))
    assert svc._pose_at(100.0) == pytest.approx((4.0, -2.0))
    assert svc._pose_at(100.1) == pytest.approx((9.0, -2.0))


def test_settled_follows_the_measured_joint_speed():
    bus = MockArm(start={"shoulder_pan": 0.0})
    svc, bus, cam = _service(bus=bus, settle_deg_per_tick=10.0)
    svc.set_source(PersonTargetSource(MockPersonDetector([]), hold_s=0.0))
    cam.push(_frame())
    svc.tick(now=100.0)
    assert svc._settled() is True, "no velocity estimate yet = settled"

    bus.write_goals({"shoulder_pan": 30.0})  # a 30 deg jump between samples
    cam.push(_frame())
    svc.tick(now=100.1)
    assert svc._settled() is False

    cam.push(_frame())
    svc.tick(now=100.2)
    assert svc._settled() is True, "the arm stopped: pairing is trustworthy again"


# --- ArmService: handover grace --------------------------------------------


def test_handover_within_the_grace_keeps_the_aim_in_place():
    """protect -> manual arrives as stop+start within milliseconds: the arm
    must hand over where it points, not detour through park-and-rise."""
    det = MockPersonDetector([_person(0.9, 0.5, track_id=1)])
    svc, _, cam = _service(handover_grace_s=5.0)
    svc.set_source(PersonTargetSource(det, hold_s=0.0))
    cam.push(_frame())
    svc.tick(now=time.monotonic())
    away = svc.status().pan
    assert away > 0

    svc.set_source(None)
    cam.push(_frame())
    svc.tick(now=time.monotonic())
    assert svc.gliding is False, "inside the grace window nothing parks"
    assert svc.status().pan == pytest.approx(away)

    svc.set_source(PersonTargetSource(det, hold_s=0.0))
    assert svc.gliding is False, "the next mode takes over in place - no rise"
    assert svc.status().pan == pytest.approx(away)


def test_park_begins_once_the_handover_grace_expires():
    det = MockPersonDetector([_person(0.9, 0.5, track_id=1)])
    svc, _, cam = _service(handover_grace_s=0.0, stance_s=1.8)
    svc.set_source(PersonTargetSource(det, hold_s=0.0))
    cam.push(_frame())
    svc.tick(now=time.monotonic())
    assert svc.status().pan > 0

    svc.set_source(None)
    cam.push(_frame())
    assert svc.tick(now=time.monotonic()) is None
    assert svc.gliding is True, "no mode and the grace is over: park"

    cam.push(_frame())
    svc.tick(now=time.monotonic() + 2.0)  # past stance_s
    assert svc.gliding is False
    assert svc.status().pan == pytest.approx(svc.sleep["shoulder_pan"])


# --- GazeTargetSource: registration guards ---------------------------------


def test_still_head_registration_jump_needs_a_second_agreeing_look():
    """Head still and the anchor fresh: a registration landing more than
    still_jump away is a mismatch until a second one lands in the same
    place."""
    scene = _textured()
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    matcher = _FakeMatcher()
    src = _gaze_source(matcher, min_local_support=2)

    src.set_eye_frame(gray)
    matcher.result = GazeMatch(x=0.5, y=0.5, inliers=30, local_support=5)
    first = src.target(scene)
    assert first is not None and first.x == pytest.approx(0.5, abs=0.01)
    anchor = src.anchor_eye_ts
    assert anchor > 0

    src.set_eye_frame(gray)
    matcher.result = GazeMatch(x=0.8, y=0.5, inliers=30, local_support=5)
    held = src.target(scene)
    assert held.x == pytest.approx(0.5, abs=0.01), "the jump is not applied yet"
    assert src.anchor_eye_ts == anchor, "and the anchor did not move"

    moved = src.target(scene)  # the retry lands in the same place: agreed
    assert moved.x == pytest.approx(0.8, abs=0.01)
    assert src.anchor_eye_ts != anchor


def test_after_a_head_turn_the_first_registration_is_applied_at_once():
    """The guard is only for a still head - after a turn the gaze really did
    move, so waiting for a second vote would add lag."""
    scene = _textured()
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    matcher = _FakeMatcher()
    src = _gaze_source(matcher, min_local_support=2)

    src.set_eye_frame(gray)
    matcher.result = GazeMatch(x=0.5, y=0.5, inliers=30, local_support=5)
    assert src.target(scene) is not None

    src.head_moved_at = time.monotonic()  # the owner reports a turn
    time.sleep(0.01)
    src.set_eye_frame(gray)  # an eye frame captured after the turn
    matcher.result = GazeMatch(x=0.8, y=0.5, inliers=30, local_support=5)
    assert src.target(scene).x == pytest.approx(0.8, abs=0.01)


def test_weak_local_support_is_ignored_and_the_eye_frame_retried():
    """A registration whose inliers all sit far from the gaze point (a bare
    wall) says nothing about where the wearer looks."""
    scene = _textured()
    matcher = _FakeMatcher()
    src = _gaze_source(matcher, min_local_support=2)
    src.set_eye_frame(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY))

    matcher.result = GazeMatch(x=0.5, y=0.5, inliers=30, local_support=1)
    assert src.target(scene) is None
    assert src.last_inliers == 0 and src.anchor_eye_ts == 0.0
    assert matcher.locates == 1

    assert src.target(scene) is None
    assert matcher.locates == 2, "the version was re-armed: look again"

    matcher.result = GazeMatch(x=0.5, y=0.5, inliers=30, local_support=4)
    got = src.target(scene)
    assert got is not None and src.last_inliers == 30


def test_a_failed_registration_is_retried_on_the_next_frame():
    scene = _textured()
    matcher = _FakeMatcher()
    src = _gaze_source(matcher)
    src.set_eye_frame(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY))
    matcher.result = None

    assert src.target(scene) is None
    assert src.target(scene) is None
    assert matcher.locates == 2
    assert src.mode == "idle"


def test_gaze_source_needs_an_eye_frame_before_it_registers():
    matcher = _FakeMatcher()
    src = _gaze_source(matcher)
    assert src.target(_textured()) is None
    assert matcher.locates == 0
    assert src.status() == "waiting eye"


def test_gaze_source_status_words(monkeypatch):
    monkeypatch.setattr(targets_mod, "time", _Clock())
    scene = _textured()
    matcher = _FakeMatcher()
    src = _gaze_source(matcher)
    assert src.status() == "waiting eye"
    src.set_eye_frame(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY))
    assert src.status() == "searching", "an eye frame but no inliers yet"
    matcher.result = GazeMatch(x=0.5, y=0.5, inliers=30, local_support=5)
    src.target(scene)
    assert src.status() == "locked"


# --- PointTracker ----------------------------------------------------------


def test_point_tracker_reset_needs_texture_around_the_point():
    gray = cv2.cvtColor(_textured(), cv2.COLOR_BGR2GRAY)
    tracker = PointTracker()
    assert tracker.reset(gray, (320.0, 240.0)) is True
    assert tracker.alive is True
    assert tracker.point == (320.0, 240.0)

    flat = PointTracker()
    assert flat.reset(np.zeros((480, 640), dtype=np.uint8), (320.0, 240.0)) is False
    assert flat.alive is False
    assert flat.update(gray) is None

    edge = PointTracker()
    assert edge.reset(gray, (-60.0, 240.0)) is False, "the window falls off the frame"


def test_point_tracker_follows_a_translation():
    gray = cv2.cvtColor(_textured(), cv2.COLOR_BGR2GRAY)
    tracker = PointTracker()
    assert tracker.reset(gray, (320.0, 240.0))
    moved = tracker.update(np.roll(gray, 5, axis=1))
    assert moved is not None
    assert moved[0] == pytest.approx(325.0, abs=0.5)
    assert moved[1] == pytest.approx(240.0, abs=0.5)
    assert tracker.point == moved


def test_point_tracker_votes_by_median_not_mean(monkeypatch):
    """Each surviving corner votes for where the point went; a couple of
    corners that latched onto something else must not drag the answer."""
    gray = cv2.cvtColor(_textured(), cv2.COLOR_BGR2GRAY)
    tracker = PointTracker()
    assert tracker.reset(gray, (320.0, 240.0))
    n = len(tracker._pts)
    assert n >= 8, "the synthetic scene must give the tracker a crowd to vote"

    def fake_flow(prev, nxt, pts, _out, **kw):
        moved = pts.copy()
        moved[:, 0, 0] += 4.0  # the honest majority: 4 px right
        moved[-2:, 0, 0] += 500.0  # two corners ran away
        status = np.ones((len(pts), 1), dtype=np.uint8)
        return moved, status, None

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", fake_flow)  # gaze.py calls it as cv2.*
    got = tracker.update(gray)
    assert got == pytest.approx((324.0, 240.0)), "the outliers are out-voted"


def test_point_tracker_dies_when_too_few_corners_survive(monkeypatch):
    gray = cv2.cvtColor(_textured(), cv2.COLOR_BGR2GRAY)
    tracker = PointTracker(min_alive=6)
    assert tracker.reset(gray, (320.0, 240.0))

    def fake_flow(prev, nxt, pts, _out, **kw):
        status = np.zeros((len(pts), 1), dtype=np.uint8)
        status[:3] = 1  # only 3 of the corners were found
        return pts.copy(), status, None

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", fake_flow)
    assert tracker.update(gray) is None
    assert tracker.alive is False


# --- PersonTargetSource status wording -------------------------------------


def test_person_source_status_wording_and_label(monkeypatch):
    """The HUD line the wearer reads: counts while people are visible,
    "holding" while riding out a detector dropout."""
    clock = _Clock()
    monkeypatch.setattr(targets_mod, "time", clock)
    det = MockPersonDetector([])
    src = PersonTargetSource(det, hold_s=0.6)
    assert src.status() == "no target"

    det.detections = [_person(0.5, 0.5, track_id=1)]
    target = src.target(_frame())
    assert target.label == "target"
    assert src.status() == "1 target"

    det.detections = [_person(0.3, 0.5, track_id=1), _person(0.7, 0.5, track_id=2)]
    src.target(_frame())
    assert src.status() == "2 targets"

    det.detections = [_person(a, 0.5, track_id=i) for i, a in enumerate((0.2, 0.5, 0.8))]
    src.target(_frame())
    assert src.status() == "3 targets"

    det.detections = []
    clock.t += 0.2
    src.target(_frame())
    assert src.status() == "holding"
    clock.t += 1.0
    src.target(_frame())
    assert src.status() == "no target"


# --- overlay ---------------------------------------------------------------


def test_overlay_draws_on_a_copy_of_the_frame():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = _draw_overlay(frame, None, "idle")
    assert out.shape == frame.shape and out.dtype == frame.dtype
    assert frame.max() == 0, "the camera frame itself is never written to"
    assert out.max() > 0, "at least the reticle and the status line are drawn"


def test_overlay_brackets_the_chosen_box_and_labels_it():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    target = Target(
        x=0.5, y=0.5, label="target",
        boxes=((0.1, 0.1, 0.2, 0.3, True), (0.6, 0.6, 0.2, 0.2, False)),
        size=(0.2, 0.3),
    )
    out = _draw_overlay(frame, target, "1 target")
    # Chosen box: corners at (32, 24) and (96, 96) - accent corner brackets.
    assert _red(out[24:38, 32:46]).sum() > 0
    assert out[24, 60:70].sum() == 0, "brackets only: the box edges are not closed"
    # The other box is drawn muted gray, never in the accent color.
    assert _gray(out[192:206, 192:206]).sum() > 0
    assert _red(out[192:206, 192:206]).sum() == 0
    # The label sits just above the chosen box.
    assert _red(out[6:20, 32:120]).sum() > 0
    blank = _draw_overlay(frame, replace(target, label=""), "1 target")
    assert _red(blank[6:20, 32:120]).sum() == 0


def test_overlay_stale_point_target_is_a_hollow_circle_without_a_label():
    """A gaze anchor computed before the head turn is drawn as a small gray
    ring - present, but explicitly not "where you are looking"."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    target = Target(x=0.5, y=0.5, label="gaze")
    fresh = _draw_overlay(frame, target, "locked", stale=False)
    stale = _draw_overlay(frame, target, "locked", stale=True)

    label_region = (slice(88, 122), slice(184, 300))
    assert _red(fresh[label_region]).sum() > 0, "a live anchor is labelled"
    assert _red(stale[label_region]).sum() == 0, "a stale one is not"
    assert _gray(stale).sum() > 0, "the ring is drawn in gray"
    assert _gray(fresh).sum() == 0
    assert _red(stale).sum() < _red(fresh).sum()


def test_overlay_renders_the_telemetry_top_left():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    lines = ["mode: head-aim", "az/el: 1.0 2.0", "imu: 100hz locked"]
    out = _draw_overlay(frame, None, "locked", telemetry=lines)
    plain = _draw_overlay(frame, None, "locked")
    assert _red(out[0:70, 0:200]).sum() > _red(plain[0:70, 0:200]).sum()
    assert _red(plain[0:70, 0:200]).sum() == 0, "no readout without telemetry"
    assert _red(out[220:240, 0:200]).sum() > 0, "the status line stays at the bottom"


def test_service_telemetry_lines_report_the_mode_and_the_gyro():
    gyro = _FakeGyro()
    svc, _, cam = _service(gyro)
    source = _FakeGazeSource(point=(0.5, 0.5), anchor_eye_ts=1.0)
    svc.set_source(source)
    cam.push(_frame())
    svc.tick(now=100.0)
    lines = svc._telemetry_lines(Target(x=0.5, y=0.5, label="gaze"), "locked")
    assert lines[0] == "mode: head-aim"
    assert any(line.startswith("target: 0.500") for line in lines)
    assert any(line.startswith("az/el:") for line in lines)
    assert any(line.startswith("imu: 100hz") for line in lines)

    person_svc, _, person_cam = _service()
    person_svc.set_source(PersonTargetSource(MockPersonDetector([]), hold_s=0.0))
    assert person_svc._telemetry_lines(None, "no target")[0] == "mode: protect"
    idle_svc, _, _ = _service()
    assert idle_svc._telemetry_lines(None, "idle")[0] == "mode: standby"
