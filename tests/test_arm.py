"""The arm stack: calibration math, visual servoing, target sources, and the
service loop - all offline against MockArm/MockCamera/MockPersonDetector."""

import json

import cv2
import numpy as np
import pytest

from lstk_eye.arm import targets as targets_mod
from lstk_eye.arm.aim import AimConfig, AimController
from lstk_eye.arm.bus import JointCalibration, MockArm, load_calibration
from lstk_eye.arm.camera import MockCamera
from lstk_eye.arm.detect import Detection, MockPersonDetector
from lstk_eye.arm.gaze import GazeMatcher
from lstk_eye.arm.service import ArmService, _cone
from lstk_eye.arm.targets import GazeTargetSource, PersonTargetSource
from lstk_eye.config import ArmConfig, load_config
from lstk_eye.pipeline.factories import create_arm_service, create_person_detector

# --- helpers ---------------------------------------------------------------


class _Clock:
    """Stand-in for the ``time`` module inside a source under test."""

    def __init__(self, t: float = 1000.0):
        self.t = t

    def monotonic(self) -> float:
        return self.t

    def perf_counter(self) -> float:
        return self.t


def _aim_cfg(**kw) -> AimConfig:
    base = dict(
        hfov_deg=60.0, vfov_deg=46.0, gain=0.6, max_step_deg=8.0, deadband_deg=0.6,
        pan_sign=1.0, tilt_sign=-1.0, pan_limits=(-80.0, 80.0), tilt_limits=(-45.0, 45.0),
    )
    base.update(kw)
    return AimConfig(**base)


def _frame(w: int = 64, h: int = 48) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _person(cx: float, cy: float, w: float = 0.2, h: float = 0.4, track_id: int | None = None):
    return Detection(x=cx - w / 2, y=cy - h / 2, w=w, h=h, conf=0.9, track_id=track_id)


def _service(bus: MockArm | None = None, **cfg_kw) -> tuple[ArmService, MockArm, MockCamera]:
    bus = bus or MockArm()
    camera = MockCamera()
    return ArmService(bus, camera, ArmConfig(backend="mock", **cfg_kw)), bus, camera


def _textured_scene(w: int = 640, h: int = 480, seed: int = 7) -> np.ndarray:
    """A busy synthetic scene: enough corners and blobs for SIFT to work."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    for _ in range(70):
        x0, y0 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        bw, bh = int(rng.integers(14, 70)), int(rng.integers(14, 70))
        color = tuple(int(c) for c in rng.integers(30, 255, size=3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), color, -1)
        else:
            cv2.circle(img, (x0, y0), bw // 2, color, -1)
    for _ in range(40):
        p0 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        color = tuple(int(c) for c in rng.integers(30, 255, size=3))
        cv2.line(img, p0, p1, color, int(rng.integers(1, 4)))
    return img


# --- JointCalibration ------------------------------------------------------


def test_joint_calibration_mid_is_zero_degrees():
    cal = JointCalibration(1, 322, 3014)
    assert cal.mid == pytest.approx(1668.0)
    assert cal.to_deg(int(cal.mid)) == pytest.approx(0.0)
    assert cal.to_ticks(0.0) == 1668


def test_joint_calibration_round_trip():
    cal = JointCalibration(1, 322, 3014)
    for ticks in (322, 700, 1668, 2500, 3014):
        assert cal.to_ticks(cal.to_deg(ticks)) == ticks


def test_joint_calibration_clamps_to_travel_range():
    cal = JointCalibration(1, 322, 3014)
    assert cal.to_ticks(1000.0) == 3014
    assert cal.to_ticks(-1000.0) == 322
    # The degree edges are exactly the range edges.
    assert cal.to_ticks(cal.max_deg) == 3014
    assert cal.to_ticks(cal.min_deg) == 322


def test_joint_calibration_degree_limits_are_symmetric_around_mid():
    cal = JointCalibration(1, 322, 3014)
    assert cal.min_deg == pytest.approx(-1346 * 360 / 4095)
    assert cal.max_deg == pytest.approx(1346 * 360 / 4095)
    assert cal.min_deg == pytest.approx(-cal.max_deg)


def test_load_calibration_reads_lerobot_json(tmp_path):
    path = tmp_path / "so101.json"
    path.write_text(
        json.dumps(
            {
                "shoulder_pan": {
                    "id": 1, "drive_mode": 0, "homing_offset": 41,
                    "range_min": 322, "range_max": 3014,
                },
                "wrist_flex": {
                    "id": 4, "drive_mode": 0, "homing_offset": -17,
                    "range_min": 900, "range_max": 3100,
                },
            }
        )
    )
    cal = load_calibration(path)
    assert set(cal) == {"shoulder_pan", "wrist_flex"}
    assert cal["shoulder_pan"].id == 1
    assert cal["wrist_flex"].id == 4
    assert cal["wrist_flex"].range_min == 900 and cal["wrist_flex"].range_max == 3100
    assert cal["wrist_flex"].mid == pytest.approx(2000.0)
    assert cal["shoulder_pan"].to_deg(1668) == pytest.approx(0.0)


# --- AimController ---------------------------------------------------------


def test_aim_centered_target_is_inside_the_deadband():
    ctrl = AimController(_aim_cfg(), pan=3.0, tilt=-2.0)
    assert ctrl.step(0.5, 0.5) == (3.0, -2.0)
    # Just inside the deadband (0.6 deg => 0.01 of a 60 deg fov) also holds.
    assert ctrl.step(0.5 + 0.009, 0.5) == (3.0, -2.0)


def test_aim_moves_by_sign_times_gain_times_error():
    ctrl = AimController(_aim_cfg(), pan=0.0, tilt=0.0)
    pan, tilt = ctrl.step(0.6, 0.5)  # 0.1 * 60 deg = 6 deg to the right
    assert pan == pytest.approx(0.6 * 6.0)
    assert tilt == 0.0
    assert ctrl.goals == (pan, tilt)


def test_aim_step_is_capped_by_the_slew_limit():
    ctrl = AimController(_aim_cfg(), pan=0.0, tilt=0.0)
    pan, _ = ctrl.step(1.0, 0.5)  # 30 deg error, gain would ask for 18
    assert pan == pytest.approx(8.0)


def test_aim_converges_geometrically_without_overshoot():
    """The camera rides the joint it steers, so every turn of ``delta``
    removes ``delta`` of pixel error. Simulate that and watch the lock-on."""
    cfg = _aim_cfg()
    ctrl = AimController(cfg, pan=0.0, tilt=0.0)
    err_deg = 20.0
    history = [err_deg]
    for _ in range(20):
        before = ctrl.pan
        ctrl.step(0.5 + err_deg / cfg.hfov_deg, 0.5)
        delta = ctrl.pan - before
        if delta == 0.0:
            break
        err_deg -= delta * cfg.pan_sign
        history.append(err_deg)
    assert history[-1] == pytest.approx(err_deg)
    assert abs(err_deg) < cfg.deadband_deg, history
    assert all(e > 0 for e in history), f"sign flip means overshoot: {history}"
    assert all(b > a for b, a in zip(history, history[1:], strict=False)), history
    assert len(history) < 12, "geometric approach, not a crawl"


def test_aim_respects_soft_limits():
    ctrl = AimController(_aim_cfg(pan_limits=(-5.0, 5.0), tilt_limits=(-3.0, 3.0)), 0.0, 0.0)
    for _ in range(5):
        pan, tilt = ctrl.step(1.0, 1.0)
    assert pan == pytest.approx(5.0)
    assert tilt == pytest.approx(-3.0)  # tilt_sign is -1
    for _ in range(5):
        pan, tilt = ctrl.step(0.0, 0.0)
    assert pan == pytest.approx(-5.0)
    assert tilt == pytest.approx(3.0)


def test_aim_signs_flip_the_direction():
    right = AimController(_aim_cfg(pan_sign=1.0), 0.0, 0.0)
    left = AimController(_aim_cfg(pan_sign=-1.0), 0.0, 0.0)
    assert right.step(0.7, 0.5)[0] > 0
    assert left.step(0.7, 0.5)[0] < 0
    # tilt_sign -1: a target BELOW center winds the tilt joint negative.
    down = AimController(_aim_cfg(), 0.0, 0.0)
    assert down.step(0.5, 0.6)[1] == pytest.approx(-0.6 * 0.1 * 46.0)


def test_toward_slews_by_at_most_step_and_lands_exactly():
    ctrl = AimController(_aim_cfg(), pan=10.0, tilt=-10.0)
    assert ctrl.toward(0.0, 0.0, 3.0) == (7.0, -7.0)
    assert ctrl.toward(0.0, 0.0, 3.0) == (4.0, -4.0)
    assert ctrl.toward(0.0, 0.0, 3.0) == (1.0, -1.0)
    assert ctrl.toward(0.0, 0.0, 3.0) == (0.0, 0.0), "must land on the goal, not oscillate"
    assert ctrl.toward(0.0, 0.0, 3.0) == (0.0, 0.0)


def test_toward_clamps_an_out_of_range_goal():
    ctrl = AimController(_aim_cfg(pan_limits=(-5.0, 5.0)), pan=0.0, tilt=0.0)
    for _ in range(10):
        pan, _ = ctrl.toward(90.0, 0.0, 3.0)
    assert pan == pytest.approx(5.0)


# --- MockArm ---------------------------------------------------------------


def test_mock_arm_clamps_goals_to_limits():
    bus = MockArm()
    bus.write_goals({"shoulder_pan": 500.0, "gripper": -20.0})
    pos = bus.read_positions()
    assert pos["shoulder_pan"] == pytest.approx(110.0)
    assert pos["gripper"] == pytest.approx(0.0)
    # The raw request is still recorded for inspection.
    assert bus.writes[-1] == {"shoulder_pan": 500.0, "gripper": -20.0}


def test_mock_arm_lag_converges_monotonically():
    bus = MockArm(lag=0.5)
    bus.write_goals({"shoulder_pan": 10.0})
    seen = [bus.read_positions()["shoulder_pan"] for _ in range(20)]
    assert seen[0] == pytest.approx(5.0)
    assert seen[1] == pytest.approx(7.5)
    assert all(b < a for b, a in zip(seen, seen[1:], strict=False))
    assert seen[-1] == pytest.approx(10.0, abs=1e-3)


def test_mock_arm_torque_flag():
    bus = MockArm()
    assert bus.torque is False
    bus.set_torque(True)
    assert bus.torque is True


# --- PersonTargetSource ----------------------------------------------------


def test_person_source_picks_the_largest_box():
    det = MockPersonDetector([_person(0.2, 0.5, 0.1, 0.2, 1), _person(0.8, 0.4, 0.3, 0.6, 2)])
    src = PersonTargetSource(det)
    target = src.target(_frame())
    assert target is not None
    assert (target.x, target.y) == pytest.approx((0.8, 0.4))
    assert target.label == "target"
    assert len(target.boxes) == 2
    chosen = [b for b in target.boxes if b[4]]
    assert len(chosen) == 1
    assert chosen[0][0] == pytest.approx(0.8 - 0.15)


def test_person_source_keeps_the_locked_track_when_a_bigger_one_walks_in():
    small, big = _person(0.2, 0.5, 0.1, 0.2, 1), _person(0.8, 0.5, 0.4, 0.8, 2)
    det = MockPersonDetector([small])
    # hold_s=0: no dropout hold, so the takeover below is immediate (with a
    # hold the source keeps the last aim rather than jumping to a stranger).
    src = PersonTargetSource(det, hold_s=0.0)
    assert src.target(_frame()).x == pytest.approx(0.2)

    det.detections = [small, big]
    kept = src.target(_frame())
    assert kept.x == pytest.approx(0.2), "lock-on must survive a bigger newcomer"
    assert [b[4] for b in kept.boxes] == [True, False]

    # Once the locked track disappears, the largest visible one takes over.
    det.detections = [big]
    assert src.target(_frame()).x == pytest.approx(0.8)


def test_person_source_holds_the_last_target_through_a_dropout(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(targets_mod, "time", clock)
    det = MockPersonDetector([_person(0.7, 0.5, 0.2, 0.4, 3)])
    src = PersonTargetSource(det, hold_s=0.6)
    first = src.target(_frame())

    det.detections = []
    clock.t += 0.3
    held = src.target(_frame())
    assert held is first, "a blink of occlusion must not drop the aim"
    assert src.status() == "holding", "the HUD says it is riding out a dropout"

    clock.t += 1.0
    assert src.target(_frame()) is None
    assert src._locked_id is None, "the lock must be released once the hold expires"


def test_person_source_zero_hold_drops_immediately():
    det = MockPersonDetector([_person(0.7, 0.5, 0.2, 0.4, 3)])
    src = PersonTargetSource(det, hold_s=0.0)
    assert src.target(_frame()) is not None
    det.detections = []
    assert src.target(_frame()) is None


def test_person_source_status_lines():
    det = MockPersonDetector([])
    src = PersonTargetSource(det)
    assert src.status() == "no target"
    src.target(_frame())
    assert src.status() == "no target"
    det.detections = [_person(0.5, 0.5)]
    src.target(_frame())
    assert src.status() == "1 target"
    det.detections = [_person(0.3, 0.5, track_id=1), _person(0.7, 0.5, track_id=2)]
    src.target(_frame())
    assert src.status() == "2 targets"


# --- GazeTargetSource ------------------------------------------------------


def test_gaze_source_without_an_eye_frame_is_idle():
    src = GazeTargetSource(GazeMatcher(), (0.5, 0.5))
    assert src.target(_textured_scene()) is None
    assert src.status() == "waiting eye"
    assert src.eye_frames == 0


def test_gaze_source_ignores_a_stale_eye_frame(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(targets_mod, "time", clock)
    scene = _textured_scene()
    eye = cv2.cvtColor(scene[60:300, 80:400], cv2.COLOR_BGR2GRAY)
    src = GazeTargetSource(GazeMatcher(), (0.5, 0.5), stale_s=1.5, async_registration=False)
    src.set_eye_frame(eye)
    assert src.eye_frames == 1

    fresh = src.target(scene)
    assert fresh is not None and fresh.label == "gaze"

    clock.t += 5.0
    assert src.target(scene) is None, "a frozen picture must not be chased"


def test_gaze_source_rejects_a_flat_eye_frame():
    src = GazeTargetSource(GazeMatcher(), (0.5, 0.5), async_registration=False)
    src.set_eye_frame(np.zeros((240, 320), dtype=np.uint8))
    assert src.eye_frames == 0
    assert src.target(_textured_scene()) is None


# --- GazeMatcher -----------------------------------------------------------


def test_gaze_matcher_carries_the_gaze_point_into_the_arm_frame():
    """The eye sees a sub-window of what the arm sees; the center of that
    window must land on the corresponding point of the arm frame."""
    scene = _textured_scene()
    x0, x1, y0, y1 = 80, 400, 60, 300
    eye = cv2.cvtColor(
        cv2.resize(scene[y0:y1, x0:x1], (320, 240), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    matcher = GazeMatcher()
    assert matcher.set_eye_frame(eye) is True
    assert matcher.has_eye_frame

    match = matcher.locate(scene, (0.5, 0.5))
    assert match is not None
    expected = ((x0 + x1) / 2 / scene.shape[1], (y0 + y1) / 2 / scene.shape[0])
    assert match.x == pytest.approx(expected[0], abs=0.03)
    assert match.y == pytest.approx(expected[1], abs=0.03)
    assert match.inliers >= 12
    assert match.local_support > 0


def test_gaze_matcher_rejects_a_flat_eye_frame():
    matcher = GazeMatcher()
    assert matcher.set_eye_frame(np.zeros((240, 320), dtype=np.uint8)) is False
    assert not matcher.has_eye_frame
    assert matcher.locate(_textured_scene(), (0.5, 0.5)) is None


# --- ArmService ------------------------------------------------------------


def test_service_captures_the_rest_pose_and_powers_up():
    bus = MockArm(start={"shoulder_pan": 12.0, "wrist_flex": -4.0})
    svc, bus, _ = _service(bus)
    assert svc.rest["shoulder_pan"] == pytest.approx(12.0)
    assert bus.torque is True
    assert bus.writes[0] == svc.rest, "the arm is parked at its startup pose"
    st = svc.status()
    assert st.enabled and st.source == "" and st.detail == "" and not st.tracking
    assert (st.pan, st.tilt) == pytest.approx((12.0, -4.0))


def test_service_cone_is_clipped_by_the_hard_limits():
    assert _cone(0.0, 80.0, (-110.0, 110.0)) == (-80.0, 80.0)
    assert _cone(100.0, 80.0, (-110.0, 110.0)) == (20.0, 110.0)
    assert _cone(-100.0, 80.0, (-110.0, 110.0)) == (-110.0, -20.0)

    bus = MockArm(start={"shoulder_pan": 100.0})
    svc, _, _ = _service(bus, pan_range_deg=80.0, tilt_range_deg=45.0)
    assert svc._aim.cfg.pan_limits == (20.0, 110.0)
    assert svc._aim.cfg.tilt_limits == (-45.0, 45.0)


def test_service_tick_without_a_frame_does_nothing():
    svc, bus, _ = _service()
    writes = len(bus.writes)
    assert svc.tick() is None
    assert len(bus.writes) == writes
    assert svc.overlay_jpeg() is None


def test_service_servoes_toward_the_detected_person():
    det = MockPersonDetector([_person(0.85, 0.5, 0.2, 0.5, 1)])
    svc, bus, cam = _service()
    svc.set_source(PersonTargetSource(det, hold_s=0.0))
    cam.push(_frame())

    # The trajectory generator moves the servo setpoint at loop rate, so
    # drive a few ticks with explicit timestamps.
    target = svc.tick(now=100.0)
    assert target is not None and target.label == "target"
    st = svc.status()
    assert st.tracking and st.source == "person" and st.detail == "1 target"
    assert st.pan > 0, "the target is to the right: the desired pan must follow"
    pans = []
    for i in range(1, 12):
        cam.push(_frame())
        svc.tick(now=100.0 + i / 30)
        pans.append(bus.writes[-1]["shoulder_pan"])
    assert set(bus.writes[-1]) == {"shoulder_pan", "wrist_flex"}
    assert pans[-1] > 0, "the setpoint moved toward the target"
    assert all(b >= a for a, b in zip(pans, pans[1:], strict=False)), pans
    assert bus.writes[-1]["wrist_flex"] == pytest.approx(0.0), "vertically centered: deadband"


def test_service_skips_the_source_on_an_unchanged_frame():
    det = MockPersonDetector([_person(0.85, 0.5, 0.2, 0.5, 1)])
    svc, _, cam = _service()
    svc.set_source(PersonTargetSource(det, hold_s=0.0))
    cam.push(_frame())

    svc.tick()
    assert det.calls == 1
    svc.tick()
    assert det.calls == 1, "a stale frame must not be re-detected"
    cam.push(_frame())
    svc.tick()
    assert det.calls == 2


def test_service_glides_home_after_the_target_is_gone():
    # Target well inside the frame (not at an edge): losing it means hold,
    # then walk home - no edge pursuit.
    det = MockPersonDetector([_person(0.7, 0.5, 0.2, 0.5, 1)])
    svc, _, cam = _service(return_home_s=0.5, max_step_deg=8.0)
    svc.set_source(PersonTargetSource(det, hold_s=0.0))

    cam.push(_frame())
    svc.tick(now=100.0)
    away = svc.status().pan
    assert away > 0

    det.detections = []
    cam.push(_frame())
    svc.tick(now=100.2)
    assert svc.status().pan == pytest.approx(away), "inside the grace window: hold pose"

    cam.push(_frame())
    svc.tick(now=101.0)
    home_step = svc.status().pan
    assert 0 <= home_step < away, "past return_home_s the arm walks back to rest"
    assert away - home_step == pytest.approx(2.0)

    for i in range(20):
        cam.push(_frame())
        svc.tick(now=102.0 + i)
    assert svc.status().pan == pytest.approx(svc.rest["shoulder_pan"])


def test_service_set_source_none_resets_tracking():
    det = MockPersonDetector([_person(0.85, 0.5, 0.2, 0.5, 1)])
    svc, _, cam = _service()
    svc.set_source(PersonTargetSource(det, hold_s=0.0))
    cam.push(_frame())
    svc.tick()
    assert svc.status().tracking

    svc.set_source(None)
    assert svc.source is None
    st = svc.status()
    assert not st.tracking and st.source == "" and st.detail == ""


def test_service_overlay_is_a_jpeg():
    det = MockPersonDetector([_person(0.7, 0.6, 0.2, 0.4, 1)])
    svc, _, cam = _service()
    svc.set_source(PersonTargetSource(det, hold_s=0.0))
    cam.push(_frame(160, 120))
    svc.tick()
    jpg = svc.overlay_jpeg()
    assert jpg is not None
    assert jpg.startswith(b"\xff\xd8"), "SOI marker"
    decoded = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape[:2] == (120, 160)


# --- factories -------------------------------------------------------------


def _cfg(tmp_path, **overrides):
    cfg_file = tmp_path / "lstk-eye.toml"
    cfg_file.write_text("")
    return load_config(
        cfg_file,
        profile="mock",
        storage={"dir": str(tmp_path / "runs"), "save_sessions": False},
        server={"zeroconf": False},
        **overrides,
    )


def test_factory_builds_a_simulated_arm(tmp_path):
    cfg = _cfg(tmp_path, arm={"backend": "mock"})
    assert cfg.arm.backend == "mock" and cfg.arm.detector == "mock"
    svc = create_arm_service(cfg)
    assert svc is not None
    assert isinstance(svc._bus, MockArm) and isinstance(svc._camera, MockCamera)
    assert isinstance(create_person_detector(cfg), MockPersonDetector)
    svc.stop()


def test_factory_returns_no_arm_when_disabled(tmp_path):
    cfg = _cfg(tmp_path)
    assert cfg.arm.backend == "none"
    assert create_arm_service(cfg) is None


def test_person_source_does_not_jump_to_a_stranger_while_holding(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(targets_mod, "time", clock)
    me, chair = _person(0.5, 0.5, 0.2, 0.5, 1), _person(0.15, 0.7, 0.12, 0.2, 2)
    det = MockPersonDetector([me, chair])
    src = PersonTargetSource(det, hold_s=1.5)
    assert src.target(_frame()).x == pytest.approx(0.5)
    # My detection blinks out for one frame; the false positive stays.
    det.detections = [chair]
    clock.t += 0.04
    held = src.target(_frame())
    assert held.x == pytest.approx(0.5), "a one-frame dropout must not swing the arm to the chair"
    # I come back with a NEW track id (tracker re-issued it): overlap wins.
    det.detections = [_person(0.52, 0.5, 0.2, 0.5, 7), chair]
    clock.t += 0.04
    assert src.target(_frame()).x == pytest.approx(0.52, abs=0.02)
    assert src._locked_id == 7


def test_service_pursues_a_target_that_left_through_an_edge():
    """A person crouching below the gun leaves through the bottom edge: the
    arm takes one step down (tilt_sign -1 => negative tilt) before it would
    give up and go home."""
    det = MockPersonDetector([_person(0.5, 0.9, 0.2, 0.3, 1)])
    svc, _, cam = _service(return_home_s=5.0, pursue_deg=15.0)
    svc.set_source(PersonTargetSource(det, hold_s=0.0))
    cam.push(_frame())
    svc.tick(now=100.0)
    tilt_before = svc.status().tilt

    det.detections = []
    cam.push(_frame())
    svc.tick(now=100.05)
    assert svc.status().tilt == pytest.approx(tilt_before - 15.0), "one pursuit step downward"
    cam.push(_frame())
    svc.tick(now=100.1)
    assert svc.status().tilt == pytest.approx(tilt_before - 15.0), "only ONE step per loss"


def test_service_pursues_by_box_edge_when_the_center_is_mid_frame():
    """Crouching: the box runs off the bottom edge while its center is still
    mid-frame - the box edge, not the center, decides the pursuit direction."""
    det = MockPersonDetector([_person(0.5, 0.55, 0.3, 0.9, 1)])  # box bottom at 1.0
    svc, _, cam = _service(return_home_s=5.0, pursue_deg=20.0)
    svc.set_source(PersonTargetSource(det, hold_s=0.0))
    cam.push(_frame())
    svc.tick(now=100.0)
    tilt_before = svc.status().tilt
    det.detections = []
    cam.push(_frame())
    svc.tick(now=100.05)
    assert svc.status().tilt == pytest.approx(tilt_before - 20.0)


def test_gaze_source_async_registration_catches_up_through_frame_history():
    """The worker registers on frame k; by the time it lands the arm has
    moved. The point must be seeded on frame k and replayed to the present,
    so it stays on the same scene object rather than the same pixel."""
    scene = _textured_scene()  # 480x640 BGR
    eye = cv2.cvtColor(scene[60:300, 80:400], cv2.COLOR_BGR2GRAY)
    src = GazeTargetSource(GazeMatcher(), (0.5, 0.5), async_registration=True)
    src.set_eye_frame(eye)
    # Feed a panning sequence of arm frames (crops sliding right) while the
    # registration is in flight; the answer must land eventually.
    import time as _t

    got = None
    for i in range(60):
        ox = min(i * 3, 120)
        frame = np.ascontiguousarray(scene[:, ox : ox + 520])
        got = src.target(frame)
        if got is not None and src.mode == "tracking":
            break
        _t.sleep(0.02)
    src.close()
    assert got is not None, "async registration never produced a target"
    # Gaze (0.5,0.5) of the eye crop = scene pixel (240, 180); in the last
    # frame (offset ox) that is x = (240 - ox) / 520.
    expected_x = (240 - ox) / 520
    assert got.x == pytest.approx(expected_x, abs=0.03), (got.x, expected_x)
    assert got.y == pytest.approx(180 / 480, abs=0.03)
