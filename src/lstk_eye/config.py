"""Application configuration.

Precedence (highest first): constructor kwargs (CLI flags) > environment
variables > TOML file. Environment variables use the ``LSTK_`` prefix with
``__`` as the nesting delimiter, e.g. ``LSTK_PLANNER__MODEL=claude-opus-5``.

TOML is looked up at ``./lstk-eye.toml`` then ``~/.config/lstk-eye/config.toml``
unless an explicit path is given to :func:`load_config`.

The ``profile`` switch exists so the whole system runs with zero heavy
dependencies and zero API keys: ``--profile mock`` swaps every pipeline stage
for its mock and allows text-based asks (no microphone needed).
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

DEFAULT_CONFIG_PATHS = (
    Path("lstk-eye.toml"),
    Path.home() / ".config" / "lstk-eye" / "config.toml",
)

# Explicit --config path; consulted by settings_customise_sources at
# construction time. Set only via load_config().
_toml_path_override: Path | None = None


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8321
    # Advertise _lstk-eye._tcp via mDNS so the glasses can find the laptop
    # without a hardcoded IP.
    zeroconf: bool = True


class SttConfig(BaseModel):
    backend: Literal["whisper", "mlx", "mock"] = "whisper"
    model: str = "small"  # faster-whisper model size
    language: str | None = None  # None or "" = autodetect
    device: str = "auto"
    compute_type: str = "int8"

    @field_validator("language")
    @classmethod
    def _empty_means_autodetect(cls, v: str | None) -> str | None:
        # TOML has no null, so the natural way to spell "autodetect" in a
        # config file is an empty string - which faster-whisper rejects.
        return v or None


class CameraConfig(BaseModel):
    """Physical camera mount. ``rotation`` is how many degrees CLOCKWISE the
    incoming frames must be rotated to become upright - set it when the
    module is mounted sideways. Applied to every photo and preview at
    ingestion, so the whole pipeline works in upright coordinates."""

    rotation: Literal[0, 90, 180, 270] = 0
    # Sensor mirror flags, applied AFTER rotation. Diagnose from calibration:
    # a negative fitted window on exactly one axis means that axis is
    # mirrored (flip_v for height, flip_h for width).
    flip_v: bool = False
    flip_h: bool = False


class SegmenterConfig(BaseModel):
    backend: Literal["fastsam", "mock"] = "fastsam"
    model: str = "FastSAM-s.pt"  # auto-downloaded by ultralytics
    device: str = "cpu"
    max_masks: int = 25
    min_area: float = 0.0008  # fraction of frame area
    conf: float = 0.4


class PlannerConfig(BaseModel):
    """Vision LLM behind planning and pointing. Backends share one flow
    (pipeline/planner/vision_base.py); each adds only its API call:
    anthropic | gemini | openai (any OpenAI-compatible server: vLLM, Ollama,
    LM Studio - set base_url) | claude-cli | mock."""

    backend: Literal["anthropic", "gemini", "openai", "claude-cli", "mock"] = "anthropic"
    # Empty = the backend's default (claude-opus-5 / gemini-3.5-flash-lite /
    # gpt-4o-mini).
    model: str = ""
    # API key override; normally left empty so the SDK reads its env var
    # (ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY).
    api_key: str = ""
    # Custom endpoint (on-prem OpenAI-compatible server, proxies).
    base_url: str = ""
    # Anthropic only. "low" keeps the perception calls snappy; pointing
    # quality holds up.
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    max_tokens: int = 8000
    max_steps: int = 7
    # Must stay below the firmware's blocking /ask timeout (30 s) so the
    # device sees an error scene instead of timing out on its own.
    timeout_s: float = 25.0


class DisplayConfig(BaseModel):
    """Usable area of the panel. The optics crop the panel edges, so all
    content is laid out inside [pad_x, 127-pad_x] x [pad_y, 63-pad_y].
    Tune to the physical build: shrink pads until content reaches the visible
    border, grow until nothing is cut off."""

    pad_x: int = 16
    pad_y: int = 2


class CalibrationConfig(BaseModel):
    """Camera->display mapping, measured at working distance (~60 cm).

    Display center shows camera point (center_x, center_y); the full 128x64
    panel spans (window_w, window_h) of the camera frame. Defaults assume the
    HUD window is centered and covers ~40% of the frame width.
    """

    center_x: float = 0.5
    center_y: float = 0.5
    window_w: float = 0.40
    window_h: float = 0.40


class RelocConfig(BaseModel):
    # Raised after field testing: at 0.60 the matcher latched onto
    # similar-colored blobs (a yellow jacket "found" as a tulip). A wrong
    # marker is worse than an honest "look back".
    appear_conf: float = 0.70
    disappear_conf: float = 0.55
    miss_hide: int = 3  # consecutive misses before the marker hides
    ema: float = 0.65  # smoothing factor for anchor position, 1.0 = no smoothing
    scales: list[float] = Field(default_factory=lambda: [0.85, 1.0, 1.18])


class StorageConfig(BaseModel):
    dir: Path = Path("runs")
    save_sessions: bool = True


class ArmConfig(BaseModel):
    """Robot arm with a camera on it (SO-101 class, Feetech bus servos),
    aimed by visual servoing: the arm turns until the target sits at the
    center of the arm camera. Off by default; ``backend="mock"`` runs the
    whole aim loop against a simulated arm and a frame you feed in tests."""

    backend: Literal["feetech", "mock", "none"] = "none"
    port: str = ""  # serial port of the servo bus, e.g. /dev/tty.usbmodem5B610370761
    baudrate: int = 1_000_000
    # lerobot-style calibration JSON (id/homing_offset/range_min/range_max per
    # joint). Homing offsets are already in the servos' EEPROM; ranges give
    # the degree zero (mid-range) and the hard travel limits.
    calibration_path: str = ""
    camera_index: int = 1
    # Preferred: pick the camera by (part of) its name; indices reshuffle
    # whenever USB is re-plugged (the arm camera once became the laptop's
    # FaceTime camera mid-session). Empty = use camera_index as is.
    camera_name: str = ""
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30
    # Joints that steer the camera. Everything else holds its startup pose.
    pan_joint: str = "shoulder_pan"
    tilt_joint: str = "wrist_flex"
    # +1/-1: which way a positive joint step moves the image. Determined by
    # `lstk-eye arm probe --wiggle` on the real build.
    pan_sign: float = 1.0
    tilt_sign: float = -1.0
    hfov_deg: float = 60.0  # arm camera horizontal field of view
    vfov_deg: float = 46.0
    # Goals are absolute: measured joint angle + gain * angular error seen
    # in the frame (see arm/aim.py). gain < 1 damps FOV/latency mismatch;
    # max_step_deg bounds a single command; the deadband stops hunting.
    gain: float = 0.95
    max_step_deg: float = 40.0
    deadband_deg: float = 0.8
    # Inside this many degrees of the target the step is eased. 0 = off:
    # the lock zone below provides the stability instead.
    ease_deg: float = 0.0
    # Snap-lock, Schmitt-trigger style. ENTER: the aim is on the target's
    # center within lock_in (fraction of frame, ~detector jitter) for
    # lock_in_frames consecutive frames -> the arm holds dead still. EXIT:
    # the target drifts more than lock_out_frac of its own box size from
    # center -> one fast re-aim to dead center, then lock again. A standing
    # person's box jitter never moves the arm; a step does.
    # EMA weight of the newest detection in the aim point (1.0 = raw).
    target_smooth: float = 0.7
    lock_in: float = 0.015
    lock_in_frames: int = 3
    lock_out_frac_x: float = 0.25
    lock_out_frac_y: float = 0.25
    lock_out_min: float = 0.04
    lock_out_max: float = 0.20
    # The frame was exposed this long before the loop sees it: the joint
    # pose it is paired with is looked up that far back in time.
    camera_latency_s: float = 0.08
    # Joint speed (deg per loop tick) below which the arm counts as settled:
    # decides the retarget threshold and the fine-finish profile. 0 = always
    # settled.
    settle_deg_per_tick: float = 10.0
    # Soft travel limits around the startup pose (degrees each way).
    pan_range_deg: float = 80.0
    tilt_range_deg: float = 45.0
    # Seconds without a target before the arm glides back to its rest pose
    # (0 disables the return: lost target = hold still where it last looked).
    return_home_s: float = 2.0
    # Edge pursuit: a target that left THROUGH a frame edge (crouched below
    # the frame, stepped out sideways) is followed with one step of this many
    # degrees in the exit direction before giving up.
    pursue_edge: float = 0.30  # |x-0.5| or |y-0.5| beyond this counts as "at the edge"
    pursue_deg: float = 20.0
    loop_hz: float = 30.0
    # Recorded stances (degrees per joint). ready = the aiming stance a mode
    # rises into (the aim cone is centered on it); sleep = the parked stance
    # after "stop". Empty = use whatever pose the arm had at server start.
    ready_pose: dict[str, float] = Field(default_factory=dict)
    sleep_pose: dict[str, float] = Field(default_factory=dict)
    # Setpoint stream rate to the servos (own thread). The camera loop
    # decides WHERE to aim at ~30 Hz; the follower interpolates the
    # trajectory to the servos at this rate so motion is not quantized to
    # camera frames. 0 = follow inside the camera loop (tests/mock).
    follow_hz: float = 100.0
    # After a mode ends, wait this long before parking: a mode switch
    # (stop + start) hands the arm over in place instead of park-and-rise.
    handover_grace_s: float = 0.4
    # Diagnostics: record each mode activation (overlay mp4 + jsonl telemetry
    # under runs/arm, registration pairs under runs/gaze) - what the tuning
    # sessions were done from. Off to keep the disk quiet.
    record_runs: bool = True
    # Seconds for the glide between stances.
    stance_s: float = 1.8
    detector: Literal["yolo", "mock"] = "yolo"
    detector_device: str = "auto"  # auto = mps on Apple silicon, else cpu
    # Pose gating: a box needs this many confident face/torso keypoints to
    # count as a person (kills coats on hooks and plaids on chairs).
    detector_min_keypoints: int = 5
    # Head-aim registration: "lightglue" (SuperPoint+LightGlue on the GPU,
    # far more robust on low texture / wide baseline) or "sift" (CPU, no
    # torch). "auto" = lightglue if installed, else sift.
    gaze_matcher: Literal["auto", "lightglue", "sift"] = "auto"
    # Extra offset (fraction of the eye frame) added to the calibrated gaze
    # point for head-aim. The camera<->display calibration was measured at
    # desk distance; the camera sits a few cm beside the eye, so at room
    # distance the parallax term shrinks - tune with a far target.
    gaze_offset_x: float = 0.0
    gaze_offset_y: float = 0.0
    # The wearer's line of sight is a RAY; the glasses camera sits ~3 cm off
    # the eye, so where that ray appears in the camera image depends on
    # target distance: p(d) = p_inf + k / d. Two calibrations at different
    # distances pin the line ([[d_m, x, y], [d_m, x, y]]); gaze_distance_m
    # picks the point for the scene at hand (2-3 m in a room, 0.6 at a
    # desk). Empty = use [calibration] center as is.
    gaze_points: list[list[float]] = Field(default_factory=list)
    gaze_distance_m: float = 2.5
    # Head gyro fast channel (MPU6050 on the glasses, UDP datagrams). Which
    # sensor axis is head yaw/pitch depends on how the module is mounted;
    # "z" / "-z" / "y" ... Sign convention: positive = the direction that
    # must move the arm's pan/tilt positive. Found once with `arm imu`.
    imu_enabled: bool = True
    imu_port: int = 8322
    imu_yaw_axis: str = "z"
    imu_pitch_axis: str = "y"
    # Head degrees -> arm degrees. ~1.0 for far targets (arm near the head).
    imu_gain: float = 1.0
    # With the gyro as the primary command, vision is a smooth drift
    # correction: each fresh measurement bleeds this fraction of the
    # residual into the goal per tick (capped in degrees) - no jumps, no
    # profile switching. Lower fraction while the head is turning.
    # A NEW anchor (fresh registration) is trusted whole: the full residual
    # becomes the goal in one command and the trajectory profile flies it
    # (action-chunk style finish, ~0.2 s). Later frames on the same anchor
    # only trim (blend fraction, capped) - measurement noise, not motion.
    vision_snap_cap_deg: float = 12.0
    vision_blend: float = 0.3
    vision_blend_moving: float = 0.12
    vision_blend_cap_deg: float = 2.0
    # Head rotation rate (deg/s) that counts as "turning to a new target":
    # above it the current vision anchor is stale until a post-turn eye
    # frame registers; below it (micro-motion of a living head) vision
    # keeps correcting continuously.
    head_turn_dps: float = 30.0
    # Feetech ACC register (x100 steps/s^2). 0 = no servo-side ramp: the
    # servo follows our setpoint stream directly, and smoothness comes from
    # the trajectory profile - preferred with a high follow_hz.
    servo_acceleration: int = 0
    servo_p: int = 16
    servo_d: int = 32
    # Servo-side integral term on the aiming joints only: kills the
    # steady-state sag of a P controller under the payload's weight (measured:
    # 1 deg -> 0.25 deg). The outer loop then needs no integrator at all.
    servo_i: int = 16
    # Trajectory generator between the current command and the desired aim:
    # velocity/acceleration limits (deg/s, deg/s^2) shape every move into a
    # smooth ramp - fast from afar, gentle on arrival, never a reversal on
    # detector jitter.
    # Slew profile: fast but with bounded acceleration, so a 30 deg slew is
    # one clean motion (~0.3 s), no jerk at the ends.
    traj_v_max: float = 320.0
    traj_a_max: float = 1200.0
    # Goal hysteresis: a fresh measurement re-targets the arm only when the
    # implied goal differs from the current one by more than this (degrees)
    # - a genuinely new gaze/target, not measurement noise. While the arm
    # is swinging, frame<->pose pairing is noisier, so the bar is higher.
    retarget_deg: float = 1.5
    retarget_moving_deg: float = 12.0
    # Fine finish: once the arm has settled, residual corrections smaller
    # than fine_deg are flown at a gentle profile (fine_v_max deg/s) - fast
    # slew to the area, calm precise finish, no twitching at the target.
    fine_deg: float = 6.0
    fine_v_max: float = 60.0
    fine_a_max: float = 400.0
    # Lead compensation: aim where the target will be after this long
    # (camera + servo latency), from its estimated angular velocity. Off by
    # default: in closed-loop simulation the estimate added wobble without
    # reducing lag behind a walking person; kept as a knob to try live.
    lead_s: float = 0.0
    detector_model: str = "yolo11n-pose.pt"
    detector_imgsz: int = 480
    detector_conf: float = 0.4  # pose keypoints do the false-positive filtering


class ModesConfig(BaseModel):
    """Voice phrases that switch the arm/HUD into a mode. Matching is by
    normalized word stems (see intents.normalize_words), so 'protect me' and
    'защити меня' both hit the protect mode."""

    protect_phrases: list[str] = Field(
        default_factory=lambda: [
            "protect me", "protect", "guard me", "guard mode",
            "протект ми", "протект", "протэкт",
            "защити", "защищай", "защита", "охраняй", "охрана",
            # English said by a Russian speaker, transcribed in Cyrillic
            "протект", "протекшн", "гард",
        ]
    )
    headaim_phrases: list[str] = Field(
        default_factory=lambda: [
            "manual mode", "manual", "head aim", "follow my head", "follow me",
            "мануал мод", "мануал", "мэнуал", "менуал",
            "ручной режим", "ручной", "за головой", "следи за взглядом",
        ]
    )
    stop_phrases: list[str] = Field(
        default_factory=lambda: [
            "stop", "stand down", "at ease", "release", "стоп", "отбой", "хватит", "вольно",
        ]
    )


class DebugConfig(BaseModel):
    # Allow POST /api/v1/ask?text=... to bypass STT. Forced on by the mock
    # profile; useful for the simulator and tests.
    allow_text_ask: bool = False


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LSTK_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    profile: Literal["real", "mock"] = "real"
    # The TOML file this config was loaded from (or the default location to
    # persist to); set by load_config, used by calibration to save results.
    config_path: Path | None = None
    server: ServerConfig = Field(default_factory=ServerConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    segmenter: SegmenterConfig = Field(default_factory=SegmenterConfig)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    reloc: RelocConfig = Field(default_factory=RelocConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    arm: ArmConfig = Field(default_factory=ArmConfig)
    modes: ModesConfig = Field(default_factory=ModesConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml_file = _toml_path_override or next(
            (p for p in DEFAULT_CONFIG_PATHS if p.is_file()), None
        )
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        if toml_file is not None:
            sources.append(TomlConfigSettingsSource(settings_cls, toml_file))
        return tuple(sources)

    def resolved(self) -> "AppConfig":
        """Apply the profile. ``mock`` swaps every backend for its mock and
        enables text asks so the system runs with no models and no API key."""
        if self.profile != "mock":
            return self
        return self.model_copy(
            update={
                "stt": self.stt.model_copy(update={"backend": "mock"}),
                "segmenter": self.segmenter.model_copy(update={"backend": "mock"}),
                "planner": self.planner.model_copy(update={"backend": "mock"}),
                # The arm is optional even in mock: "none" keeps it off,
                # anything else becomes the simulated arm.
                "arm": self.arm.model_copy(
                    update={
                        "backend": "none" if self.arm.backend == "none" else "mock",
                        "detector": "mock",
                        "gaze_matcher": "sift",  # no torch in the mock profile
                        "follow_hz": 0.0,  # deterministic: follow inside the loop
                        "stance_s": 0.0,  # a simulated arm needs no glide time
                    }
                ),
                "debug": self.debug.model_copy(update={"allow_text_ask": True}),
            }
        )


def load_config(path: Path | None = None, **overrides) -> AppConfig:
    """Build the config with CLI ``overrides`` > env > TOML, then apply the
    profile. ``path`` pins the TOML file explicitly (error if missing)."""
    global _toml_path_override
    if path is not None and not path.is_file():
        from lstk_eye.errors import ConfigError

        raise ConfigError(f"config file not found: {path}")
    _toml_path_override = path
    try:
        cfg = AppConfig(**{k: v for k, v in overrides.items() if v is not None})
    finally:
        _toml_path_override = None
    if cfg.config_path is None:
        used = path or next((p for p in DEFAULT_CONFIG_PATHS if p.is_file()), None)
        cfg = cfg.model_copy(update={"config_path": used or DEFAULT_CONFIG_PATHS[0]})
    return cfg.resolved()


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return '"' + str(v).replace('\\', '\\\\').replace('"', '\\"') + '"'


def save_calibration(cal: CalibrationConfig, path: Path) -> Path:
    """Merge fitted calibration values into the TOML config at ``path``
    (created if absent). Rewrites the file; comments are not preserved."""
    import tomllib

    data: dict = {}
    if path.is_file():
        data = tomllib.loads(path.read_text())
    data["calibration"] = {
        "center_x": round(cal.center_x, 5),
        "center_y": round(cal.center_y, 5),
        "window_w": round(cal.window_w, 5),
        "window_h": round(cal.window_h, 5),
    }
    lines: list[str] = []
    for key, value in data.items():
        if not isinstance(value, dict):
            lines.append(f"{key} = {_toml_value(value)}")

    def emit(prefix: str, table: dict) -> None:
        # Scalars first, then nested tables as dotted sections - so
        # [arm.ready_pose] survives a rewrite as a table, not a string.
        scalars = {k: v for k, v in table.items() if not isinstance(v, dict)}
        nested = {k: v for k, v in table.items() if isinstance(v, dict)}
        lines.append("")
        lines.append(f"[{prefix}]")
        for key, value in scalars.items():
            lines.append(f"{key} = {_toml_value(value)}")
        for key, sub in nested.items():
            emit(f"{prefix}.{key}", sub)

    for section, table in data.items():
        if isinstance(table, dict):
            emit(section, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
