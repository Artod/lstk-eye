# Development

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/lstk-eye/lstk-eye
cd lstk-eye
uv sync
```

`uv sync` installs the core package plus the dev group (pytest, ruff). The ML
backends are optional extras, kept out of the default install on purpose:

```bash
uv sync --extra stt     # faster-whisper
uv sync --extra seg     # ultralytics (FastSAM, YOLO pose detection)
uv sync --extra arm     # feetech-servo-sdk, pyserial, lap (ByteTrack)
uv sync --extra full    # stt + seg + arm
uv sync --extra mlx     # mlx-whisper: Whisper on the Apple-silicon GPU (macOS only)
uv sync --extra gemini  # google-genai
uv sync --extra openai  # openai (also covers any OpenAI-compatible server)
```

The learned gaze matcher used by head-aim needs torch plus LightGlue, which are not
packaged as an extra (LightGlue installs from git):
`pip install git+https://github.com/cvg/LightGlue.git`. Without it
`arm.gaze_matcher = "auto"` falls back to the SIFT matcher.

The real planner needs a key for whichever backend is configured:
`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` (an OpenAI-compatible server
reached through `planner.base_url` usually ignores the key). Each SDK reads its own env
var; `planner.api_key` overrides it when you would rather keep it in the config.

## Running tests

```bash
uv run pytest -m "not slow" -q   # offline suite: mocks only, no models, no keys
uv run pytest -m slow            # real ML backends; needs --extra full, downloads models
uv run ruff check src tests      # lint
```

The offline suite is the CI gate and must stay green with zero optional dependencies
installed. Tests touching heavy backends use `pytest.importorskip` and are marked
`@pytest.mark.slow`.

The mock profile is what makes that possible, and it is hermetic: mock STT, segmenter
and planner, a simulated arm bus fed by a `MockCamera` you push frames into, the SIFT
gaze matcher (no torch), `follow_hz = 0` so the follower runs inside the loop, and
`stance_s = 0` so no test waits on a stance glide. `ArmService.tick()` runs one loop
iteration synchronously, so arm behavior is tested step by step without threads.

Two things write to disk if you let them: `arm.record_runs` (mp4 + jsonl under
`runs/arm`, guarded to the `feetech` backend, so mock runs never record) and
`GazeTargetSource`'s registration dumps under `runs/gaze`. Tests that exercise the gaze
source in a loop set `source._dump_dir = None` to keep the disk quiet; do the same in
any new test that runs many registrations.

## Mock profile and the simulator loop

The whole system runs with no ML models and no API key:

```bash
uv run lstk-eye serve --profile mock
```

`--profile mock` swaps every pipeline stage for its mock (see
`AppConfig.resolved()`) and enables `debug.allow_text_ask`, so
`POST /api/v1/ask?text=...` works with an empty body - no microphone needed.

In a second terminal, drive the server with the device simulator:

```bash
uv run lstk-eye simulate --ask "how do I check battery voltage"
```

The simulator plays the glasses: it sends a capture, asks the question, renders the
returned scenes, and advances slides - the full request loop without hardware.
`uv run lstk-eye doctor` checks which optional dependencies and keys are available.

## Command line

```
lstk-eye serve [--profile mock] [--config PATH] [--host H] [--port P]
lstk-eye simulate [--ask TEXT] [--image PATH] [--server URL] [--out DIR]
lstk-eye demo QUESTION [--image PATH] [--profile ...] [--config ...] [--out DIR]
lstk-eye target [--out PATH] [--size PX]      # calibration marker PNG
lstk-eye doctor [--profile ...] [--config ...]
```

`demo` runs the Set-of-Marks pipeline on one image with no server and no device, and
writes `marked.png`, `slides.png` and `plan.json`. Every `serve` run also writes a
session log under `runs/logs/`.

The arm gets its own subcommands, all of which talk to the hardware directly (no server
running):

| Command | What it does |
|---|---|
| `lstk-eye arm probe` | lists the OpenCV camera indices that actually deliver frames (with a snapshot per index), then pings the servo bus and prints each joint's angle, travel range, voltage and temperature |
| `lstk-eye arm probe --wiggle` | rises to `ready_pose`, steps pan and tilt a few degrees each, measures the image shift by phase correlation, and prints the `pan_sign` / `tilt_sign` to put in the config |
| `lstk-eye arm pose [--seconds N]` | torque off for N seconds so you can pose the arm by hand (support it - it sags), then torque on and hold; prints the joint angles, which is how `ready_pose` / `sleep_pose` get recorded |
| `lstk-eye arm hold` | torque on at the current pose |
| `lstk-eye arm relax` | torque off (the arm will sag) |
| `lstk-eye arm imu [--seconds N]` | listens to the glasses' gyro datagrams and prints per-axis net rotation and peak rate - turn your head left-right, then nod, and the two largest axes are yaw and pitch, sign included |

**macOS camera permission.** The arm camera is opened through OpenCV/AVFoundation, so
the process that runs the server must be allowed to use the camera in System Settings >
Privacy & Security > Camera. The permission belongs to the *launching* application (the
terminal, IDE, or launch agent), not to Python, so starting the server a different way
than usual can surface as `arm camera N opened but delivers no frames` or as an all-black
stream. `lstk-eye arm probe` is the fastest check: it writes a snapshot per working
camera index.

## Configuration reference

Precedence (highest first): CLI flags > environment variables > TOML file. Environment
variables use the `LSTK_` prefix with `__` as the nesting delimiter. TOML is looked up
at `./lstk-eye.toml`, then `~/.config/lstk-eye/config.toml`, unless a path is given
explicitly.

| Field | Env var | Default | Meaning |
|---|---|---|---|
| `profile` | `LSTK_PROFILE` | `real` | `mock` swaps every backend for its mock and enables text asks |
| `server.host` | `LSTK_SERVER__HOST` | `0.0.0.0` | bind address |
| `server.port` | `LSTK_SERVER__PORT` | `8321` | bind port |
| `server.zeroconf` | `LSTK_SERVER__ZEROCONF` | `true` | advertise `_lstk-eye._tcp` via mDNS |
| `camera.rotation` | `LSTK_CAMERA__ROTATION` | `0` | degrees clockwise to rotate incoming frames upright (`0`/`90`/`180`/`270`) |
| `camera.flip_v` / `camera.flip_h` | `LSTK_CAMERA__FLIP_V` / `..._FLIP_H` | `false` | sensor mirror flags, applied after rotation |
| `stt.backend` | `LSTK_STT__BACKEND` | `whisper` | `whisper` (faster-whisper, CPU), `mlx` (Whisper on the Apple-silicon GPU, macOS), or `mock` |
| `stt.model` | `LSTK_STT__MODEL` | `small` | faster-whisper size; for `mlx` an HF repo id - a value without a `/` falls back to `mlx-community/whisper-large-v3-turbo` |
| `stt.language` | `LSTK_STT__LANGUAGE` | `null` | `null` = autodetect |
| `stt.device` | `LSTK_STT__DEVICE` | `auto` | faster-whisper device |
| `stt.compute_type` | `LSTK_STT__COMPUTE_TYPE` | `int8` | faster-whisper compute type |
| `segmenter.backend` | `LSTK_SEGMENTER__BACKEND` | `fastsam` | `fastsam` or `mock` |
| `segmenter.model` | `LSTK_SEGMENTER__MODEL` | `FastSAM-s.pt` | auto-downloaded by ultralytics |
| `segmenter.device` | `LSTK_SEGMENTER__DEVICE` | `cpu` | inference device |
| `segmenter.max_masks` | `LSTK_SEGMENTER__MAX_MASKS` | `25` | cap on marks per frame |
| `segmenter.min_area` | `LSTK_SEGMENTER__MIN_AREA` | `0.0008` | min mask area, fraction of frame |
| `segmenter.conf` | `LSTK_SEGMENTER__CONF` | `0.4` | detection confidence threshold |
| `planner.backend` | `LSTK_PLANNER__BACKEND` | `anthropic` | `anthropic`, `gemini`, `openai` (any OpenAI-compatible server), `claude-cli`, or `mock` |
| `planner.model` | `LSTK_PLANNER__MODEL` | `""` | empty = the backend's default (`claude-opus-5` / `gemini-3.5-flash-lite` / `gpt-4o-mini`) |
| `planner.api_key` | `LSTK_PLANNER__API_KEY` | `""` | empty = the SDK reads its own env var |
| `planner.base_url` | `LSTK_PLANNER__BASE_URL` | `""` | custom endpoint: on-prem OpenAI-compatible server, proxy |
| `planner.effort` | `LSTK_PLANNER__EFFORT` | `low` | anthropic only: `low`/`medium`/`high`/`xhigh`/`max` |
| `planner.max_tokens` | `LSTK_PLANNER__MAX_TOKENS` | `8000` | response token cap |
| `planner.max_steps` | `LSTK_PLANNER__MAX_STEPS` | `7` | max slides per plan |
| `planner.timeout_s` | `LSTK_PLANNER__TIMEOUT_S` | `25.0` | API timeout (must stay below the firmware's 30 s /ask timeout) |
| `display.pad_x` / `display.pad_y` | `LSTK_DISPLAY__PAD_X` / `..._PAD_Y` | `16` / `2` | visible-area insets in px; the optics crop the panel edges |
| `calibration.center_x` | `LSTK_CALIBRATION__CENTER_X` | `0.5` | camera point shown at display center |
| `calibration.center_y` | `LSTK_CALIBRATION__CENTER_Y` | `0.5` | camera point shown at display center |
| `calibration.window_w` | `LSTK_CALIBRATION__WINDOW_W` | `0.40` | fraction of frame width the panel spans |
| `calibration.window_h` | `LSTK_CALIBRATION__WINDOW_H` | `0.40` | fraction of frame height the panel spans |
| `reloc.appear_conf` | `LSTK_RELOC__APPEAR_CONF` | `0.70` | match confidence to show arrows |
| `reloc.disappear_conf` | `LSTK_RELOC__DISAPPEAR_CONF` | `0.55` | confidence below which a frame counts as a miss |
| `reloc.miss_hide` | `LSTK_RELOC__MISS_HIDE` | `3` | consecutive misses before arrows hide |
| `reloc.ema` | `LSTK_RELOC__EMA` | `0.65` | anchor smoothing factor, 1.0 = no smoothing |
| `reloc.scales` | `LSTK_RELOC__SCALES` | `[0.85, 1.0, 1.18]` | template match scale pyramid |
| `storage.dir` | `LSTK_STORAGE__DIR` | `runs` | session log directory |
| `storage.save_sessions` | `LSTK_STORAGE__SAVE_SESSIONS` | `true` | persist session artifacts |
| `debug.allow_text_ask` | `LSTK_DEBUG__ALLOW_TEXT_ASK` | `false` | allow `POST /ask?text=...` to bypass STT; forced on by the mock profile |

API keys are read by each SDK itself (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`,
`OPENAI_API_KEY`), not by this config, unless `planner.api_key` is set.

Calibration is measured once per build at working distance (~60 cm): the display shows
a window into the camera image centered at `(center_x, center_y)` spanning
`(window_w, window_h)` of the frame.

### `[arm]` - the optional robot arm

Off unless `backend` says otherwise. The full list with defaults and comments is in
`lstk-eye.example.toml` and `ArmConfig` in `src/lstk_eye/config.py`; the knobs that
actually decide whether the arm works on your build:

| Field | Default | Meaning |
|---|---|---|
| `backend` | `none` | `feetech` (real bus), `mock` (simulated arm, for tests), `none` (no arm) |
| `port` | `""` | serial port of the servo bus |
| `baudrate` | `1000000` | bus speed |
| `calibration_path` | `""` | lerobot-style calibration JSON (`id`, `range_min`, `range_max` per joint) |
| `camera_name` / `camera_index` | `""` / `1` | arm camera: match by device-name substring (stable across USB re-plugs), else by index |
| `camera_width` / `camera_height` / `camera_fps` | `640` / `480` / `30` | requested capture format |
| `pan_joint` / `tilt_joint` | `shoulder_pan` / `wrist_flex` | the joints that steer the camera; everything else holds its stance |
| `pan_sign` / `tilt_sign` | `1.0` / `-1.0` | which way a positive step moves the image - from `arm probe --wiggle` |
| `hfov_deg` / `vfov_deg` | `60` / `46` | arm camera field of view; converts pixel error to degrees |
| `ready_pose` / `sleep_pose` | `{}` | aiming stance / parked stance, degrees per joint; empty = whatever pose the arm had at server start |
| `pan_range_deg` / `tilt_range_deg` | `80` / `45` | soft cone around the ready stance |
| `loop_hz` / `follow_hz` | `30` / `100` | aim decisions per second / setpoint stream to the servos (`0` = follow inside the loop) |
| `gain`, `max_step_deg`, `deadband_deg` | `0.95`, `40`, `0.8` | servo law: damping, one-command cap, hunting deadband |
| `traj_v_max` / `traj_a_max`, `fine_*` | `320` / `1200`, `60` / `400` | trajectory limits (deg/s, deg/s^2) for slews and for the fine finish |
| `retarget_deg` / `retarget_moving_deg` | `1.5` / `12` | goal hysteresis: how different a new measurement must be to re-target |
| `lock_in`, `lock_in_frames`, `lock_out_*` | `0.015`, `3`, see config | person-follow snap-lock thresholds |
| `return_home_s`, `pursue_edge`, `pursue_deg` | `2.0`, `0.30`, `20` | lost-target behavior: glide home, or one pursuit step through the frame edge |
| `stance_s`, `handover_grace_s` | `1.8`, `0.4` | stance glide duration; delay before parking, so a mode switch hands over in place |
| `servo_p` / `servo_d` / `servo_i` / `servo_acceleration` | `16` / `32` / `16` / `0` | servo-side loop; `servo_i` is written to the aiming joints only, and removes steady-state sag |
| `detector`, `detector_model`, `detector_imgsz`, `detector_conf`, `detector_min_keypoints` | `yolo`, `yolo11n-pose.pt`, `480`, `0.4`, `5` | person detection and the keypoint gate |
| `gaze_matcher` | `auto` | `lightglue` (SuperPoint+LightGlue, torch), `sift` (CPU), `auto` = LightGlue if importable |
| `gaze_points`, `gaze_distance_m`, `gaze_offset_x/y` | `[]`, `2.5`, `0.0` | head-aim line-of-sight calibration, see [CALIBRATION.md](CALIBRATION.md) |
| `imu_enabled`, `imu_port`, `imu_yaw_axis`, `imu_pitch_axis`, `imu_gain` | `true`, `8322`, `z`, `y`, `1.0` | head gyro channel; the axis strings come from `arm imu` |
| `vision_snap_cap_deg`, `vision_blend`, `vision_blend_moving`, `vision_blend_cap_deg`, `head_turn_dps` | `12`, `0.3`, `0.12`, `2`, `30` | how vision corrects the gyro-driven aim, and what counts as a head turn |
| `record_runs` | `true` | record each activation (mp4 + jsonl under `runs/arm`); real hardware only |

The mock profile forces `backend = "mock"` (unless it is `none`), `detector = "mock"`,
`gaze_matcher = "sift"`, `follow_hz = 0` and `stance_s = 0`, so no test needs torch,
threads or wall-clock waits.

### `[modes]` - voice cues

Three lists of phrases, matched by word stem on utterances of at most five words:
`protect_phrases`, `headaim_phrases`, `stop_phrases`. The defaults cover English,
Russian, and the transliterations Whisper produces when a Russian speaker says the
English cue ("протект ми", "мануал мод"). Setting a list in the TOML replaces the
default entirely - copy the defaults from `ModesConfig` if you want to extend rather
than replace them.

## Adding a backend

Every pipeline stage is an ABC in `src/lstk_eye/pipeline/interfaces.py`:
`SpeechToText`, `Segmenter`, `Planner`, `RelocalizerFactory`/`TargetTracker`,
`Calibration`. To add one (a new STT engine, another segmenter, a different LLM):

1. Implement the ABC in a new module under `src/lstk_eye/pipeline/<stage>/`. If the
   backend needs a heavy optional dependency, import it at the top of that module and
   nowhere else - the factory catches the `ImportError` and raises `DependencyError`
   with the exact install hint.
2. Add the backend name to the stage's `backend` Literal in `src/lstk_eye/config.py`,
   plus any new knobs the backend needs.
3. Add a branch in the matching `create_*` function in
   `src/lstk_eye/pipeline/factories.py`.
4. Add tests. Offline behavior (config wiring, error paths) goes in the normal suite;
   anything importing the heavy dependency uses `pytest.importorskip` and
   `@pytest.mark.slow`.

Contract notes worth keeping: segmenters return masks sorted by `mark_id` starting at
1, already filtered per config; planners must raise `PlanningError` rather than return
out-of-range marks; trackers own their hysteresis (debounced `found`, appear fast,
disappear lazily); all pipeline coordinates are normalized floats in [0, 1] - display
pixels exist only inside `Calibration`.

## Repo layout

```
src/lstk_eye/          server package
  protocol/            device<->server wire schemas (pydantic)
  pipeline/            interfaces, types, factories, and stage implementations
  arm/                 servo bus, arm camera, aim math, target sources, head gyro
  modes/               voice-switched behavior plugins (person-follow, head-aim)
  simulator/           software stand-in for the glasses
firmware/              Arduino sketch for the glasses
docs/                  architecture, protocol, hardware, interaction, calibration
tests/                 pytest suite (offline on mocks; slow marks for real models)
```

Adding a **mode** follows the same shape as adding a backend: one `Mode` subclass
(`start` / `on_preview` / `on_ask` / `on_photo` / `stop`, plus the preview size it wants)
and one `ModeSpec` in `modes/default_registry`. If it aims the arm, it installs a
`TargetSource` rather than touching joints - see
[ARCHITECTURE.md](ARCHITECTURE.md#modes-and-the-arm-optional).
