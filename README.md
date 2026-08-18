# lstk-eye

**Hackable AI glasses: a see-through HUD, a camera and a mic on your own frames, with
a laptop as the brain.** The device is a thin client — capture in, pixels out; the
server does the seeing, listening and thinking. What the glasses *do* is a set of
voice-switched **modes**, and modes are plugins:

- **Point and explain** — ask a question about what you're looking at; the answer
  comes back as step-by-step slides with arrows anchored to the real objects
  ("how do I check battery voltage" → arrow at the VΩmA jack, then COM, then the dial).
- **Find and track** — name a thing; the HUD locks a marker onto it and follows it as
  you move.
- **Drive other machines** — a robot arm with its own camera points where you look
  (head-aim) or keeps a person centered (person-follow). Same glasses, new mode.

An AI that can finally *point at things* while it talks — that is the whole idea.

## Demo

[![Through-the-HUD view: tracking brackets and label locked onto a tulip by voice prompt](docs/media/demo-thumb.jpg)](https://vimeo.com/1215056055)

- [Find and track by voice (Vimeo, 43 s)](https://vimeo.com/1215056055)
- [Robot arm modes: head-aim and person-follow (Vimeo, 44 s)](https://vimeo.com/1219361194)

> Status: working prototype — the demos are the real device. Early development;
> expect rough edges.

## How it works

```
 glasses (ESP32-S3)                       laptop (Python server)
┌─────────────────────┐   JPEG + WAV    ┌──────────────────────────────┐
│ camera ── button ── │ ──── HTTP ────▶ │ Whisper STT                  │
│ mic                 │                 │ SAM segmentation             │
│                     │                 │ Set-of-Marks overlay         │
│ 128x64 OLED ◀────── │ ◀─── scenes ─── │ vision LLM → plan / point   │
│ (beamsplitter HUD)  │   (JSON draw    │ calibration → display coords │
└─────────────────────┘    primitives)  │ relocalization (~5 fps)      │
                                        └──────────────────────────────┘
```

The glasses are a dumb terminal: camera in, pixels out, zero intelligence onboard.
The server owns all state and thinking:

1. **Capture** — single click buffers a photo; long press records voice; on release
   everything flies to the server as one request.
2. **Segment** — SAM-style segmentation finds every object region; the server overlays
   numbered marks on the photo (*Set-of-Marks*).
3. **Plan or point** — a vision LLM (Anthropic, Gemini, or any OpenAI-compatible
   server) gets the photo + transcribed question. Instructions come back as a
   structured plan that references objects **only by mark number** (no raw coordinates
   → no coordinate hallucination). "Find the X" questions take the direct-pointing
   path instead: the model returns the target's center and box and may ask for zoom
   crops of small details — a pin on a board resolves as precisely as a chair.
4. **Anchor** — targets map through a one-time camera↔display calibration and render as
   markers + text on the OLED.
5. **Relocalize** — while a session is active the glasses stream small preview frames;
   the server re-finds the current target (edge-verified template matching) so markers
   follow the object at ~5 Hz with a short tween on the device. Look away and markers
   hide; look back and they return within a frame or two. Targets outside the display
   window get edge chevrons ("further right →").

Latency honesty: speech-to-text 0.3–0.5 s (Whisper large-v3-turbo on Apple-silicon
GPU), pointing 1–2 s with a Flash-class model, 3–6 s with a large one. Slide advance is
instant (steps are precomputed). Marker refresh is ~5 Hz by the physics of the WiFi
round trip; text rendering never degrades.

## Hardware

Full build guide: [docs/HARDWARE.md](docs/HARDWARE.md). Bill of materials (~$40 on top
of your own glasses):

| Part | Notes |
|---|---|
| Seeed XIAO ESP32S3 Sense | the only computer and radio on the device |
| OV5640 5 MP autofocus camera | swapped into the Sense camera socket |
| SSD1306 0.96" OLED, 128×64, I2C | the image source for the HUD |
| 25 mm dia / 45 mm FL biconvex lens | collimates the OLED (Google Cardboard spec) |
| 50/50 beamsplitter, ~30×25 mm | folds the image into your eye |
| LiPo 502535 450 mAh + slide switch | ~1.5 h streaming, much more at normal duty cycle |
| Panel-mount push button | single/double/long-press gestures |
| MPU6050 IMU (optional) | head-motion channel for the arm's head-aim mode; live HUD tilt bar |

Everything mounts on the left temple of regular glasses. Hot glue is the official
assembly method — dielectric, reversible with isopropyl.

## Getting started (software only, no hardware needed)

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or plain pip).

```bash
git clone https://github.com/Artod/lstk-eye
cd lstk-eye
uv sync
```

Run the server in **mock mode** (no ML models, no API key) and drive it with the
built-in device simulator:

```bash
uv run lstk-eye serve --profile mock
```

```bash
uv run lstk-eye simulate --ask "how do I check battery voltage"
```

The simulator plays the role of the glasses: it "captures" a photo, sends the question,
renders the returned scenes as PNG frames, and advances slides — the full nervous
system without a soldering iron.

For the real pipeline install the ML extras and provide a vision-LLM API key
(Anthropic by default; Gemini and any OpenAI-compatible server are one config line —
see `lstk-eye.example.toml`):

```bash
uv sync --extra full
export ANTHROPIC_API_KEY=sk-ant-...
uv run lstk-eye serve
```

Extras: `full` = `stt` (faster-whisper) + `seg` (ultralytics) + `arm` (servo SDK,
ByteTrack); `mlx` adds Apple-silicon Whisper (`stt.backend = "mlx"`); `gemini` and
`openai` add the other planner backends, which read `GEMINI_API_KEY` /
`OPENAI_API_KEY` (or `planner.api_key`, and `planner.base_url` for a local
OpenAI-compatible server).

Check your environment anytime with:

```bash
uv run lstk-eye doctor
```

## Robot arm (optional)

A small robot arm carrying its own camera becomes a **hands-free pointer** for the
glasses: voice-switched *modes* take over the HUD and the arm.

- **"protect me"** (person-follow) — the arm keeps a person centered in its camera:
  pose-gated YOLO detection (a coat on a hook is not a person), lock-on that survives
  detector dropouts and passers-by, edge pursuit when the person leaves the frame.
- **"manual mode"** (head-aim) — the arm points where you look. The glasses' gyro gives
  the instant response; computer vision (SuperPoint + LightGlue matching between the
  glasses' frame and the arm camera) anchors the aim point and removes drift. The HUD
  shows a reticle that breathes with the machine's state.

**Hardware:** an SO-101-class arm on Feetech STS3215 bus servos, a USB camera bolted to
the arm (many webcams cap at 30 fps; a 60–120 fps one tracks visibly better), and — for
head-aim — the MPU6050 on the glasses.

**Setup** (`[arm]` in `lstk-eye.toml`, full list with defaults in
`lstk-eye.example.toml`):

- `backend = "feetech"`, `port` (servo bus serial port), `calibration_path` — a
  lerobot-style calibration JSON; an arm already calibrated with lerobot needs no
  re-calibration.
- `camera_name` (substring of the device name, survives USB re-plugs) or `camera_index`.
- `ready_pose` / `sleep_pose` — the aiming stance and the parked stance, per joint in
  degrees. Record them with `lstk-eye arm pose`: the servos go limp for a few seconds,
  you hold the arm where you want it, and the pose it locks into is printed.
- `pan_sign` / `tilt_sign` — from `lstk-eye arm probe --wiggle`, which steps each joint
  and measures which way the image moved.
- `imu_yaw_axis` / `imu_pitch_axis` — from `lstk-eye arm imu`: turn your head left-right,
  then nod, and the axes with the largest swings (sign included) are yaw and pitch.
- `gaze_matcher = "auto"` takes SuperPoint + LightGlue when torch and
  [LightGlue](https://github.com/cvg/LightGlue) are installed, and falls back to a SIFT
  matcher otherwise — head-aim works either way, the learned one just registers far more
  often on low-texture scenes.

**Using it:** say **"protect me"** / **"guard me"** (RU «защити», «охраняй») or
**"manual mode"** / **"head aim"** / **"follow my head"** (RU «ручной режим»); a stop
phrase — "stop", "stand down", "at ease", «стоп», «отбой» — or a double click ends the
mode, and another cue switches modes in place. All phrase lists live in `[modes]`.

**Watching it:** `GET /api/v1/arm/stream` is an MJPEG view of the arm camera with
telemetry overlays (open it in a browser for demos), `GET /api/v1/arm/status` returns
the same state as JSON. With `arm.record_runs` every mode activation is recorded to
`runs/arm/` (overlay mp4 + per-tick jsonl telemetry); head-aim additionally dumps its
first few hundred registration attempts to `runs/gaze/` as eye frame and arm frame side
by side — the two things worth looking at when tuning.

Modes never touch joints directly: each installs a *target source* into the arm loop, so
a new behavior is one class. Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Firmware

Arduino sketch for the XIAO ESP32S3 Sense lives in
[firmware/lstk_eye_glasses](firmware/lstk_eye_glasses/). Board setup, library list, and
flashing instructions: [firmware/README.md](firmware/README.md).

## Project layout

```
src/lstk_eye/          server package
  protocol/            device<->server wire schemas (pydantic)
  pipeline/            STT, segmentation, planner, relocalization (all pluggable)
  arm/                 robot arm: servo bus, camera, visual-servo aim, target sources
  modes/               voice-switched behavior plugins (protect, head-aim)
  simulator/           software stand-in for the glasses
firmware/              Arduino sketch for the glasses
docs/                  architecture, protocol, hardware, interaction, calibration
tests/                 pytest suite (runs fully offline on mocks)
```

Every pipeline stage is an interface with at least two implementations (real + mock);
adding a backend (different STT, a new segmenter, another LLM) means implementing one
class and registering it in `pipeline/factories.py`. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Contributing

Issues and PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). The test suite runs
offline in seconds (`uv run pytest -m "not slow"`); CI is just ruff + pytest.

## License

[MIT](LICENSE)
