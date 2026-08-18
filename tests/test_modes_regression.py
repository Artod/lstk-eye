"""Regression locks for the mode layer: the head-aim HUD scene and the voice
cues that switch modes.

The HUD reticle was tuned while wearing the glasses (radius per phase, when
the gyro bars re-zero, what the delta line says while nothing is anchored),
so it is pinned here against a fake arm - no camera, no matcher, no torch.
"""

import itertools

import numpy as np
import pytest

from lstk_eye.arm.service import ArmStatus
from lstk_eye.calibration import WindowCalibration
from lstk_eye.config import load_config
from lstk_eye.display import SceneComposer
from lstk_eye.intents import matches_phrase
from lstk_eye.modes import ModeContext, default_registry
from lstk_eye.modes import headaim as headaim_mod
from lstk_eye.modes.headaim import HeadAimMode
from lstk_eye.protocol import GyroBarEl, TextEl, TriEl

# --- fixtures --------------------------------------------------------------


def _config(tmp_path, **arm):
    # Hermetic config: pin an explicit (empty) TOML so a developer's local
    # ./lstk-eye.toml can never leak into tests.
    cfg_file = tmp_path / "lstk-eye.toml"
    cfg_file.write_text("")
    return load_config(
        cfg_file,
        profile="mock",
        arm={"backend": "mock", **arm},
        storage={"dir": str(tmp_path / "runs"), "save_sessions": False},
        server={"zeroconf": False},
    )


@pytest.fixture()
def cfg(tmp_path):
    return _config(tmp_path, imu_yaw_axis="-z", imu_pitch_axis="-y")


class _FakeArm:
    """The two things a mode uses from the arm service."""

    def __init__(self):
        self.source = None
        self.phase = ""
        self.residual_deg = 0.0

    def set_source(self, source) -> None:
        self.source = source

    def status(self) -> ArmStatus:
        return ArmStatus(
            enabled=True, source="gaze", detail="locked", tracking=True,
            pan=0.0, tilt=0.0, fps=30.0, phase=self.phase, residual_deg=self.residual_deg,
        )


class _StubMatcher:
    """Stands in for GazeMatcher/LightGlueMatcher: never asked to match."""

    has_eye_frame = False
    eye_gray = None

    def set_eye_frame(self, gray) -> bool:
        return False

    def locate(self, arm_bgr, gaze_xy):
        return None


@pytest.fixture()
def mode_rig(cfg, monkeypatch):
    """A started HeadAimMode wired to a fake arm whose phase the test sets."""
    monkeypatch.setattr(headaim_mod, "create_gaze_matcher", lambda _cfg: _StubMatcher())
    arm = _FakeArm()
    seq = itertools.count(1)
    ctx = ModeContext(
        cfg=cfg,
        composer=_composer(cfg),
        next_seq=lambda: next(seq),
        decode=lambda jpeg, gray=False: np.zeros((240, 320), dtype=np.uint8),
        arm=arm,
    )
    mode = HeadAimMode(ctx)
    yield mode, arm
    mode.stop()


def _composer(cfg) -> SceneComposer:
    return SceneComposer(WindowCalibration(cfg.calibration), cfg.display)


def _of(scene, kind):
    return [e for e in scene.els if isinstance(e, kind)]


def _texts(scene) -> list[str]:
    return [e.text for e in _of(scene, TextEl)]


# --- head-aim HUD scene ----------------------------------------------------


def test_start_scene_carries_the_reticle_and_zeroed_gyro_bars(mode_rig):
    """The first scene tells the device to take the head's current attitude
    as the center of its live bars."""
    mode, arm = mode_rig
    scene = mode.start()

    tri = _of(scene, TriEl)
    assert len(tri) == 1
    cx, cy = mode.ctx.composer.center
    assert (tri[0].x, tri[0].y) == (cx, cy + 3), "the emblem sits just below center"
    assert tri[0].r == HeadAimMode._R_MAX

    bars = _of(scene, GyroBarEl)
    assert len(bars) == 1
    assert bars[0].zero is True
    assert (bars[0].yaw, bars[0].pitch) == ("-z", "-y"), "axes come from the arm config"
    assert arm.source is not None, "starting the mode installs the gaze source"


def test_gyro_bars_are_zeroed_only_on_the_start_scene(mode_rig):
    """Re-zeroing on every redraw would make the bars jump around the head."""
    mode, _ = mode_rig
    assert _of(mode.start(), GyroBarEl)[0].zero is True
    for _ in range(3):
        assert _of(mode.on_ask("what is that"), GyroBarEl)[0].zero is False


@pytest.mark.parametrize(
    ("phase", "word"),
    [("slewing", "slewing"), ("acquiring", "locking"), ("locked", "locked"),
     ("searching", "searching")],
)
def test_the_reticle_word_follows_the_arm_phase(mode_rig, phase, word):
    mode, arm = mode_rig
    mode.start()
    arm.phase = phase
    assert word in _texts(mode.on_ask(""))


def test_the_reticle_contracts_as_the_machine_converges(mode_rig):
    """Wide while slewing or searching, shrinking as vision closes in, tight
    on lock - and never below the minimum."""
    mode, arm = mode_rig
    mode.start()

    arm.phase = "slewing"
    assert _of(mode.on_ask(""), TriEl)[0].r == HeadAimMode._R_MAX

    arm.phase = "acquiring"
    assert _of(mode.on_ask(""), TriEl)[0].r == HeadAimMode._R_MAX - 4

    arm.phase = "locked"
    assert _of(mode.on_ask(""), TriEl)[0].r == HeadAimMode._R_MAX - 10
    for _ in range(5):
        r = _of(mode.on_ask(""), TriEl)[0].r
    assert r == HeadAimMode._R_MIN

    arm.phase = "searching"
    assert _of(mode.on_ask(""), TriEl)[0].r == HeadAimMode._R_MAX, "a lost anchor opens it up"


def test_the_delta_line_shows_dashes_until_the_residual_means_something(mode_rig):
    """Always present (no flicker), but only a number once there is an anchor
    to measure against."""
    mode, arm = mode_rig
    assert "delta --" in _texts(mode.start())

    arm.phase, arm.residual_deg = "slewing", 7.3
    assert "delta --" in _texts(mode.on_ask(""))

    arm.phase, arm.residual_deg = "acquiring", 7.34
    assert "delta 7.3" in _texts(mode.on_ask(""))

    arm.phase, arm.residual_deg = "locked", 0.42
    assert "delta 0.4" in _texts(mode.on_ask(""))

    arm.phase = "searching"
    assert "delta --" in _texts(mode.on_ask(""))


def test_stopping_head_aim_releases_the_arm(mode_rig):
    mode, arm = mode_rig
    mode.start()
    assert arm.source is not None
    mode.stop()
    assert arm.source is None


# --- voice cues ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["протект ми", "протект", "протэкт", "протекшн", "гард", "protect me", "защити меня"],
)
def test_protect_cues_include_the_russian_transliterations(cfg, text):
    """Whisper writes English said by a Russian speaker in Cyrillic; the cue
    list has to carry those spellings or the mode never starts."""
    assert matches_phrase(text, cfg.modes.protect_phrases) is True
    assert matches_phrase(text, cfg.modes.headaim_phrases) is False


@pytest.mark.parametrize(
    "text",
    ["мануал мод", "мануал", "мэнуал", "менуал", "manual mode", "ручной режим"],
)
def test_head_aim_cues_include_the_russian_transliterations(cfg, text):
    assert matches_phrase(text, cfg.modes.headaim_phrases) is True
    assert matches_phrase(text, cfg.modes.protect_phrases) is False


def test_transliterated_cues_route_to_the_right_mode(cfg):
    registry = default_registry(cfg, lambda: None)
    assert registry.match("протект ми").name == "protect"
    assert registry.match("мануал мод").name == "headaim"
    assert registry.match("расскажи про мультиметр") is None


@pytest.mark.parametrize("text", ["стоп", "отбой", "хватит", "вольно", "stop", "stand down"])
def test_stop_cues(cfg, text):
    assert matches_phrase(text, cfg.modes.stop_phrases) is True
