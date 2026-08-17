"""Modes: voice-cue matching, the registry, session routing while a mode owns
the HUD, and the arm HTTP endpoints. Mock profile, simulated arm, no models."""

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from lstk_eye.arm.detect import Detection
from lstk_eye.arm.targets import GazeTargetSource, PersonTargetSource
from lstk_eye.config import load_config
from lstk_eye.intents import matches_phrase
from lstk_eye.modes import ModeRegistry, ModeSpec, default_registry
from lstk_eye.server import create_app
from lstk_eye.simulator import SimulatedGlasses
from lstk_eye.testimage import make_test_image

# --- fixtures --------------------------------------------------------------


def _config(tmp_path, arm_backend: str):
    # Hermetic config: pin an explicit (empty) TOML so a developer's local
    # ./lstk-eye.toml can never leak into tests.
    cfg_file = tmp_path / "lstk-eye.toml"
    cfg_file.write_text("")
    return load_config(
        cfg_file,
        profile="mock",
        arm={"backend": arm_backend},
        storage={"dir": str(tmp_path / "runs"), "save_sessions": False},
        server={"zeroconf": False},
    )


@pytest.fixture()
def cfg(tmp_path):
    return _config(tmp_path, "mock")


@pytest.fixture()
def armless_cfg(tmp_path):
    return _config(tmp_path, "none")


def _rig(cfg):
    app = create_app(cfg)
    glasses = SimulatedGlasses(
        base_url="http://test", transport=httpx.ASGITransport(app=app)
    )
    try:
        yield glasses, app
    finally:
        glasses.close()
        app.state.runtime.close()


@pytest.fixture()
def rig(cfg):
    yield from _rig(cfg)


@pytest.fixture()
def armless_rig(armless_cfg):
    yield from _rig(armless_cfg)


def _texts(scene) -> list[str]:
    return [e.text for e in scene.els if e.t == "text"]


def _said(scene, needle: str) -> bool:
    return any(needle in t for t in _texts(scene))


def _person(cx: float, cy: float, track_id: int = 1) -> Detection:
    return Detection(x=cx - 0.1, y=cy - 0.2, w=0.2, h=0.4, conf=0.9, track_id=track_id)


def _flat_frame() -> np.ndarray:
    return np.zeros((240, 320, 3), dtype=np.uint8)


def _textured_frame(seed: int = 11) -> np.ndarray:
    """A busy frame: SIFT needs corners and blobs to cache an eye frame."""
    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), 40, dtype=np.uint8)
    for _ in range(80):
        x0, y0 = int(rng.integers(0, 600)), int(rng.integers(0, 440))
        bw, bh = int(rng.integers(16, 80)), int(rng.integers(16, 80))
        color = tuple(int(c) for c in rng.integers(30, 255, size=3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), color, -1)
        else:
            cv2.circle(img, (x0, y0), bw // 2, color, -1)
    return img


def _see_person(app, cx: float = 0.8) -> None:
    """Make the arm loop observe one person on a fresh frame."""
    runtime = app.state.runtime
    runtime._detector.detections = [_person(cx, 0.5)]
    runtime.arm._camera.push(np.zeros((48, 64, 3), dtype=np.uint8))
    runtime.arm.tick()


# --- matches_phrase --------------------------------------------------------

PROTECT = ["protect me", "protect", "guard me", "guard mode", "защити", "защищай", "защита"]
HEADAIM = ["manual mode", "manual", "head aim", "follow my head", "follow me", "ручной режим"]


@pytest.mark.parametrize(
    ("text", "phrases"),
    [
        ("protect me", PROTECT),
        ("Protect me!", PROTECT),
        ("защити меня", PROTECT),
        ("защитить", PROTECT),  # stem match: "защити" prefixes "защитить"
        ("manual mode", HEADAIM),
        ("ручной режим", HEADAIM),
        ("follow my head", HEADAIM),
    ],
)
def test_matches_phrase_accepts_short_cues(text, phrases):
    assert matches_phrase(text, phrases) is True


@pytest.mark.parametrize(
    "text",
    [
        "can you please protect me from the rain today ok",  # 9 words > 5
        "find the tulip",
        "",
        "   ",
        "?!.",
    ],
)
def test_matches_phrase_rejects_non_cues(text):
    assert matches_phrase(text, PROTECT) is False
    assert matches_phrase(text, HEADAIM) is False


def test_matches_phrase_requires_the_words_in_order():
    assert matches_phrase("manual mode", ["manual mode"]) is True
    assert matches_phrase("mode manual", ["manual mode"]) is False
    # Extra words between the phrase words are fine, order is not.
    assert matches_phrase("manual aim mode", ["manual mode"]) is True
    # The real config also carries a bare "manual", so the reversed utterance
    # still starts head-aim - via that phrase, not by relaxing the order.
    assert matches_phrase("mode manual", HEADAIM) is True


def test_matches_phrase_ignores_empty_phrases():
    assert matches_phrase("protect me", ["", "   "]) is False


# --- ModeRegistry ----------------------------------------------------------


def _spec(name: str, cue: str, marker: str = "a") -> ModeSpec:
    return ModeSpec(name=name, matches=lambda q: cue in q, create=lambda ctx: marker)


def test_registry_match_returns_the_spec():
    a, b = _spec("alpha", "aaa"), _spec("beta", "bbb")
    reg = ModeRegistry([a, b])
    assert reg.match("say bbb now") is b
    assert reg.match("say aaa now") is a
    assert reg.match("nothing here") is None
    assert reg.specs == [a, b]


def test_registry_register_replaces_a_same_name_spec():
    reg = ModeRegistry([_spec("alpha", "aaa", marker="old")])
    fresh = _spec("alpha", "aaa", marker="new")
    reg.register(fresh)
    assert len(reg.specs) == 1
    assert reg.match("aaa") is fresh
    reg.register(_spec("beta", "bbb"))
    assert [s.name for s in reg.specs] == ["alpha", "beta"]


def test_default_registry_wires_the_built_in_modes(cfg):
    reg = default_registry(cfg, lambda: None)
    assert [s.name for s in reg.specs] == ["protect", "headaim"]
    assert all(s.needs_arm for s in reg.specs)
    assert reg.match("protect me").name == "protect"
    assert reg.match("manual mode").name == "headaim"
    assert reg.match("защити меня").name == "protect"
    assert reg.match("find the tulip") is None


# --- session routing -------------------------------------------------------


def test_protect_mode_starts_from_voice(rig):
    glasses, app = rig
    resp = glasses.ask(text="protect me")
    assert resp.active
    assert _said(resp.scene, "PROTECT")
    assert isinstance(app.state.runtime.arm.source, PersonTargetSource)


def test_protect_status_line_follows_the_arm_camera(rig):
    glasses, app = rig
    start = glasses.ask(text="protect me")
    assert _said(start.scene, "scanning")

    _see_person(app)
    resp = glasses.preview(_flat_frame())
    assert resp.active
    assert resp.scene is not None, "the status line must refresh on a preview"
    assert _said(resp.scene, "PROTECT: 1 person")

    # Nothing changed: no scene churn on the next preview.
    assert glasses.preview(_flat_frame()).scene is None


def test_photo_during_a_mode_is_swallowed(rig):
    glasses, app = rig
    glasses.ask(text="protect me")
    before = app.state.runtime.arm.source

    ack = glasses.capture(make_test_image())
    assert ack.count == 0, "the photo buffer stays empty while a mode runs"
    assert app.state.runtime.arm.source is before, "the mode must survive a click"
    assert glasses.poll_scene(-1).active


def test_switching_from_protect_to_head_aim(rig):
    glasses, app = rig
    glasses.ask(text="protect me")
    assert isinstance(app.state.runtime.arm.source, PersonTargetSource)

    resp = glasses.ask(text="manual mode")
    assert resp.active
    assert any(_said(resp.scene, w) for w in ("searching", "waiting"))
    assert isinstance(app.state.runtime.arm.source, GazeTargetSource)
    assert app.state.sessions.get("sim")._mode.name == "headaim"


def test_stop_phrase_ends_the_mode(rig):
    glasses, app = rig
    glasses.ask(text="manual mode")
    off = glasses.ask(text="stop")
    assert not off.active
    assert _said(off.scene, "headaim off")
    assert app.state.runtime.arm.source is None


def test_double_click_reset_ends_the_mode(rig):
    glasses, app = rig
    glasses.ask(text="protect me")
    done = glasses.reset()
    assert not done.active
    assert _said(done.scene, "protect off")
    assert app.state.runtime.arm.source is None
    assert app.state.sessions.get("sim")._mode is None


def test_slide_events_are_inert_during_a_mode(rig):
    glasses, app = rig
    glasses.ask(text="protect me")
    for event in (glasses.next(), glasses.prev(), glasses.repeat()):
        assert event.active, "the mode keeps running"
        assert event.scene is None, "slide navigation means nothing here"
    assert isinstance(app.state.runtime.arm.source, PersonTargetSource)

    cancelled = glasses.cancel()
    assert not cancelled.active
    assert _said(cancelled.scene, "protect off")
    assert app.state.runtime.arm.source is None


def test_normal_flow_resumes_after_a_mode(rig):
    glasses, app = rig
    glasses.ask(text="protect me")
    glasses.ask(text="stop")

    without_photo = glasses.ask(text="где тюльпан")
    assert not without_photo.active
    assert _said(without_photo.scene, "no photo")

    assert glasses.capture(make_test_image()).count == 1
    found = glasses.ask(text="find the tulip")
    assert found.active
    assert any(e.t == "target" for e in found.scene.els)
    assert app.state.sessions.get("sim")._mode is None


def test_mode_without_an_arm_is_refused(armless_rig):
    glasses, app = armless_rig
    assert app.state.runtime.arm is None
    resp = glasses.ask(text="protect me")
    assert not resp.active
    assert _said(resp.scene, "no arm")
    assert app.state.sessions.get("sim")._mode is None
    # And the session is still usable afterwards.
    assert _said(glasses.ask(text="what is this thing").scene, "no photo")


def test_stop_without_a_mode_or_session_is_unchanged(rig):
    glasses, _ = rig
    resp = glasses.ask(text="stop")
    assert not resp.active
    assert _said(resp.scene, "no session")
    assert _said(resp.scene, "hold btn")


def test_head_aim_caches_the_eye_frame_only_when_textured(rig):
    glasses, app = rig
    glasses.ask(text="manual mode")
    source = app.state.runtime.arm.source
    assert isinstance(source, GazeTargetSource)

    first = glasses.preview(_flat_frame())
    assert source.eye_frames == 0, "a flat frame carries no features"
    # The reticle scene may redraw once (state key settles), never twice.
    assert glasses.preview(_flat_frame()).scene is None or first.scene is not None

    glasses.preview(_textured_frame())
    # Feature extraction is off the HTTP path (registration worker); give it
    # a moment, then the status line follows on the next preview.
    import time as _t

    for _ in range(50):
        if source.eye_frames >= 1:
            break
        _t.sleep(0.02)
    assert source.eye_frames >= 1
    resp = glasses.preview(_textured_frame())
    # Reticle label follows the machine state: with an eye frame but no
    # anchor yet the HUD says SEARCHING (or ACQUIRING once registration runs).
    scene = resp.scene or glasses.poll_scene(-1).scene
    assert scene is not None and any(_said(scene, w) for w in ("searching", "locking"))


# --- arm HTTP endpoints ----------------------------------------------------


def test_arm_status_endpoint(cfg):
    app = create_app(cfg)
    try:
        client = TestClient(app)
        body = client.get("/api/v1/arm/status").json()
        assert body["enabled"] is True
        assert set(body) == {
            "enabled", "source", "detail", "tracking", "pan", "tilt", "fps", "error"
        }
        assert body["source"] == "" and body["tracking"] is False and body["error"] == ""

        client.post("/api/v1/ask", params={"device_id": "sim", "text": "protect me"}, content=b"")
        _see_person(app)
        # `tracking` is the last iteration's result and the service's own loop
        # thread keeps iterating, so only the latched state is asserted here;
        # tracking is covered deterministically in test_arm.py.
        live = client.get("/api/v1/arm/status").json()
        assert live["source"] == "person"
        assert live["detail"] == "1 person"
        assert live["pan"] != 0.0, "the servo moved toward the person"
    finally:
        app.state.runtime.close()


def test_arm_status_endpoint_when_disabled(armless_cfg):
    app = create_app(armless_cfg)
    assert TestClient(app).get("/api/v1/arm/status").json() == {"enabled": False}


def test_arm_frame_endpoint(cfg):
    app = create_app(cfg)
    try:
        client = TestClient(app)
        assert client.get("/api/v1/arm/frame.jpg").status_code == 503

        app.state.runtime.arm._camera.push(np.zeros((48, 64, 3), dtype=np.uint8))
        app.state.runtime.arm.tick()
        r = client.get("/api/v1/arm/frame.jpg")
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/jpeg"
        assert r.content.startswith(b"\xff\xd8")
    finally:
        app.state.runtime.close()


def test_arm_frame_endpoint_when_disabled(armless_cfg):
    app = create_app(armless_cfg)
    assert TestClient(app).get("/api/v1/arm/frame.jpg").status_code == 404


def test_gaze_point_follows_inverse_distance():
    from lstk_eye.modes.headaim import gaze_point_for_distance

    near, far = [0.6, 0.363, 0.456], [2.5, 0.404, 0.489]
    assert gaze_point_for_distance([], 2.5, (0.5, 0.5)) == (0.5, 0.5)
    assert gaze_point_for_distance([near], 2.5, (0.5, 0.5)) == (0.363, 0.456)
    x, y = gaze_point_for_distance([near, far], 2.5, (0.5, 0.5))
    assert (x, y) == pytest.approx((0.404, 0.489))
    x, y = gaze_point_for_distance([near, far], 0.6, (0.5, 0.5))
    assert (x, y) == pytest.approx((0.363, 0.456))
    xi, yi = gaze_point_for_distance([near, far], 1e6, (0.5, 0.5))
    assert xi > 0.404 and yi > 0.489, "at infinity the point moves further along the line"
    assert xi == pytest.approx(0.417, abs=0.002)
