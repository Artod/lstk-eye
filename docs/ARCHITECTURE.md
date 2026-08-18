# Architecture

lstk-eye is a two-part system: HUD glasses that are deliberately dumb, and a laptop
server that does all the thinking. The glasses capture JPEG photos and WAV audio, POST
them over WiFi, and draw whatever JSON scene comes back on a 128x64 OLED. The server
owns every byte of state: photo buffers, sessions, the plan, the current slide, the
relocalization trackers.

## Component diagram

```mermaid
flowchart LR
    subgraph device ["Glasses (ESP32-S3, stateless)"]
        CAM["OV5640 camera"]
        MIC["PDM mic"]
        BTN["button gesture FSM"]
        OLED["SSD1306 128x64 OLED"]
    end

    subgraph server ["Laptop server (FastAPI, all state)"]
        API["HTTP API /api/v1"]
        SESS["session state:<br/>photo buffer, plan, slides, seq, mode"]
        STT["SpeechToText<br/>whisper | mlx | mock"]
        SEG["Segmenter<br/>fastsam | mock"]
        SOM["Set-of-Marks overlay"]
        PLAN["Planner<br/>anthropic | gemini | openai | claude-cli | mock"]
        RELOC["RelocalizerFactory<br/>per-step TargetTracker"]
        CAL["Calibration<br/>normalized cam coords to OLED px"]
    end

    LLM["vision LLM API"]

    CAM -- "JPEG (capture, preview)" --> API
    MIC -- "WAV" --> API
    BTN -- "event JSON" --> API
    API -- "DisplayScene JSON" --> OLED

    API --> SESS
    SESS --> STT
    SESS --> SEG
    SEG --> SOM
    SOM --> PLAN
    PLAN --> LLM
    SESS --> RELOC
    RELOC --> CAL
    PLAN --> CAL
    CAL --> API
```

Every stage in the server column is an abstract interface
(`src/lstk_eye/pipeline/interfaces.py`) with at least two implementations - a real one
and a mock - constructed from config by `src/lstk_eye/pipeline/factories.py`.

## Request dataflow

One ask, end to end:

1. **Capture** - single click on the device POSTs a JPEG to `/api/v1/photos`; the
   server buffers it and acks with a counter scene. Multiple captures may be buffered
   for one request.
2. **Ask** - long press records the mic; on release the WAV goes to `/api/v1/ask`.
   The server transcribes it (`SpeechToText.transcribe` -> `Transcript`).
3. **Segment** - the newest capture frame goes through `Segmenter.segment` ->
   `list[SegMask]`: every object region with a `mark_id` (numbered from 1), a
   normalized bbox, centroid, and area, already filtered by `segmenter.min_area` /
   `segmenter.max_masks`.
4. **Set-of-Marks** - the server draws the numbered marks onto the photo and encodes
   it as PNG. This marked image is the only geometry the LLM ever sees.
5. **Plan** - `Planner.plan(marked_png, question, marks)` -> `Plan`, a list of
   `PlanStep`s. Each step carries a short HUD label and either a `mark_id` chosen from
   the provided list or `None` for text-only steps ("wait 30 seconds"). Out-of-range
   marks raise `PlanningError`; they never reach the display.
6. **Resolve** - mark numbers resolve to mask centroids (normalized camera
   coordinates), producing precomputed `Slide`s for the whole plan.
7. **Compose** - `Calibration` maps the current slide's anchor to OLED pixels.
   In-window anchors become an arrow plus label; out-of-window anchors become an edge
   chevron (`Calibration.edge_for` picks the edge). The scene `seq` is bumped and the
   `AskResponse` returns the first slide with `active: true`.

## Relocalization loop

While a session is active the device streams small preview frames to
`/api/v1/preview` as fast as the round trip allows (a few frames per second). Every
response carries a `preview` field - `"qvga"` or `"vga"` - so the server picks the
frame size the current flow needs; slide and find sessions stay on QVGA, head-aim asks
for VGA because registration wants pixels. For the active step the server holds a
`TargetTracker` (built by `RelocalizerFactory.create` from the capture frame and the
step's bbox) and calls `update` on every preview frame:

- **Found** - the anchor moves to the matched position (EMA-smoothed per
  `reloc.ema`), the scene is recomposed, and the response carries the new scene.
- **Not found** - arrows hide; only a status line remains. Trackers own their
  hysteresis: appear fast (`reloc.appear_conf`), disappear lazily
  (`reloc.disappear_conf`, `reloc.miss_hide` consecutive misses). Matching is
  edge-verified: a candidate must correlate on the Laplacian as well as on intensity,
  which is what stops flat same-brightness blobs (clothing, painted walls) from
  passing as the target. Anchoring is to the object in the frame, so a moved object
  and a turned head are the same case.
- **Double click** - `/api/v1/event {"type": "reset"}` ends the session and clears
  chat history and photo buffer; `"next"` / `"prev"` / `"repeat"` arrive by voice and
  step through the precomputed slides, each starting a fresh tracker.
- **Session end** - any response with `active: false` tells the device to stop
  streaming previews.

The device's own MPU6050 is used two ways: the firmware integrates it locally to draw
the HUD's elevation bar at ~25 Hz (the `gyrobar` element carries only the axis mapping
and a zero flag), and it streams raw 100 Hz samples over UDP to the arm's head-aim
loop. The glasses' overlay for slide/find sessions is not gyro-shifted.

## Key design decisions

**Thin-client device, all state on the server.** The ESP32 does camera-in, pixels-out
and nothing else. Every brain upgrade - better segmenter, different LLM, new
relocalizer - ships without touching firmware. It also keeps the firmware small enough
to parse every message with a static ArduinoJson buffer.

**Set-of-Marks numbers instead of coordinates.** The planner may reference objects
only by the mark numbers drawn on the photo, never by raw coordinates. VLMs
hallucinate coordinates; they are much better at reading a printed number. Validation
becomes trivial (`mark_id in marks`), and the server resolves numbers to centroids it
computed itself.

**Normalized [0, 1] coordinates through the whole pipeline.** Capture frames
(e.g. 1024x768) and preview frames (e.g. 320x240) have different resolutions;
normalized floats make every stage resolution-independent. Conversion to display
pixels happens exactly once, in the calibration/composition step - a resolution change
anywhere never ripples.

**HTTP request/response only, always device-initiated.** No WebSocket, no server
push at v1. While a session is active the device is already streaming previews several
times a second, and each preview response piggybacks the latest scene - so anchor update
latency is bounded by the preview rate and a push channel would buy nothing. The
firmware needs only an HTTP client. The schemas are transport-agnostic; WebSocket can
be layered on later without changing them.

**Every stage pluggable, mock profile first-class.** Each stage is an ABC with a real
and a mock implementation, selected via config (`--profile mock` swaps all of them at
once). Heavy dependencies (faster-whisper, ultralytics) are imported only inside the
module that wraps them, so the mock profile, the test suite, and CI run with zero ML
dependencies and no API key.

## Modes and the arm (optional)

Modes are plugins that take over the glasses (and, if present, a robot arm carrying a
camera) on a voice cue. `lstk_eye.modes` holds the registry:
`ModeSpec(name, matches(question), create(ctx), needs_arm)`. A `Mode` has a small
lifecycle - `start()` returns the first HUD scene, then `on_preview(jpeg)`,
`on_ask(question)` and `on_photo(jpeg)` may return a new scene (or `None` to leave the
panel alone), and `stop()` releases whatever was taken. Each mode also declares the
preview size it wants (`Mode.preview`, `"qvga"` or `"vga"`); the session reports it back
to the device in the `preview` field of every ask/event/preview response. The session
stays a thin router: while a mode is active it forwards previews / photos / non-command
speech to the mode and shows the mode's scenes; a stop phrase or a double click ends it,
another mode's cue switches. Adding a mode is one class and one registry entry; the
chat/locate/calibration flows never see it.

The arm (`lstk_eye.arm`) is layered so each piece swaps independently:

```
bus.py      ArmBus         degrees in/out; FeetechArm (STS3215, lerobot calibration) | MockArm
camera.py   FrameSource    latest-frame source; Cv2Camera thread | MockCamera
detect.py   PersonDetector YOLO pose detection with ByteTrack ids | mock
gaze.py     GazeMatcher    SIFT registration + PointTracker (Lucas-Kanade)
gaze_lg.py  LightGlueMatcher  SuperPoint + LightGlue registration (torch, MPS/CUDA)
imu.py      HeadGyro       UDP listener for the glasses' 100 Hz gyro datagrams
aim.py      AimController  pure pan/tilt servo math + Trajectory (v/a limited setpoints)
targets.py  TargetSource   where to aim: PersonTargetSource | GazeTargetSource
service.py  ArmService     the camera loop: frame -> target -> goal -> bus; status + overlay
```

### The TargetSource seam

A source answers one question - given the arm camera frame, where should the arm aim? -
and that is the whole plugin surface for new behaviors.

**`PersonTargetSource`** runs YOLO11n-pose and keeps a lock. Boxes without enough
confident face/torso keypoints are dropped (`arm.detector_min_keypoints`), which is what
keeps a coat on a hook or a plaid on a chair out of the loop. ByteTrack ids carry the
lock across frames; when the tracker re-issues an id, the box overlapping the last one
is recognized as the same person. A detector dropout does not release the lock - the
last aim is held for a short window rather than jumping to whoever else is in frame. The
aim point is the torso center (mid shoulders/hips) when the keypoints allow it, else the
box center, EMA-smoothed so box jitter never reaches the servo.

**`GazeTargetSource`** answers "where is the wearer looking" by matching the glasses'
frame into the arm frame. Two rates, decoupled: registration (SuperPoint + LightGlue by
default, SIFT without torch) runs in its own worker thread whenever a new eye frame
arrives, while the arm loop tracks the registered point with Lucas-Kanade on every frame
(under a millisecond). A registration refers to the arm frame it was computed on, which
is several frames old by the time it lands, so the tracker is re-seeded on that stored
frame and replayed through the frames captured since ("catch-up") - the aim never acts on
a stale anchor. Two guards: arm frames too blurred relative to what this camera produces
when still are not registered against, and while the head is still a registration landing
far from the currently tracked point is held until a second one agrees (a mismatch on
repetitive texture would otherwise throw the aim across the room). Right after a head
turn the first registration is accepted immediately - there is nothing to disagree with.

### The arm loop

`ArmService` owns one loop at `arm.loop_hz` (30 Hz default) and keeps running whether or
not a source is installed, so a mode switch is a pointer swap rather than a thread
lifecycle. Per tick:

- The newest camera frame is paired with the joint pose the arm *measured* when that
  frame was exposed (`arm.camera_latency_s` back in a pose history).
- Goals are **absolute**: measured pose + the angular error the target shows in the image
  (pixel offset x FOV), damped by `gain`, bounded by `max_step_deg` and by a soft cone
  around the ready stance. Integrating error into the previous command is what made the
  first build wind up and swing past the target.
- A per-axis trajectory generator turns each goal into a velocity/acceleration-limited
  setpoint stream (`traj_v_max` / `traj_a_max`, and a gentler `fine_*` profile once the
  arm has settled and only a small residual is left). A separate follower thread pushes
  those setpoints to the servos at `arm.follow_hz` (100 Hz), so motion is not quantized
  to camera frames.
- **Person-follow** adds a snap-lock: a Schmitt trigger that freezes the arm dead still
  once the aim point has sat within `lock_in` of center for `lock_in_frames`, and
  releases only when the target drifts past a fraction of its own box size. A standing
  person's box jitter never moves the arm; a step does. A retarget threshold on top means
  one clean slew per real target change instead of re-steering on every frame.
- **Head-aim** is complementary: the glasses' gyro is the command and vision is the
  correction. Every head rotation moves the goal at once (feed-forward from the UDP
  stream, scaled by `imu_gain`), and vision re-anchors absolutely, so integration drift
  never accumulates. The first measurement on a *fresh* anchor is taken whole - one
  clean move, capped by `vision_snap_cap_deg` - and later measurements on the same anchor
  only trim (`vision_blend`, halved while the head moves, capped by
  `vision_blend_cap_deg`). Anchors computed from eye frames older than the last head turn
  are ignored entirely: they still point at the previous target. `head_turn_dps` is where
  "a living head's micro-motion" ends and "turning to something new" begins.
- Lost targets: if the target left through a frame edge, one pursuit step is taken that
  way (`pursue_deg`); after `return_home_s` without a target the arm glides back to the
  ready center.
- Stances: a mode start glides the arm from the parked `sleep_pose` up to `ready_pose`,
  and a mode end parks it again - but only after `handover_grace_s`, so a mode switch
  (stop + start within milliseconds) hands the arm over in place instead of a
  park-and-rise detour.

Status back to the HUD is a phase (`slewing` / `acquiring` / `locked` / `searching` - the
head-aim HUD spells `acquiring` as "locking") plus the residual in degrees, which is what
the reticle breathes with.
`arm.backend="mock"` runs the whole loop against a simulated arm and a frame you push in,
which is how the loop is tested deterministically (`tick()` runs one iteration
synchronously). `GET /api/v1/arm/stream` is an MJPEG view of the arm camera with
telemetry overlays; with `arm.record_runs` each activation also lands in `runs/arm` as an
mp4 plus a per-tick jsonl.

## Pipeline changes the arm work pulled in

- **Direct pointing.** "Find the X" questions skip Set-of-Marks and go to
  `Planner.locate`: the model returns the target's center and box in normalized
  coordinates and may ask for a zoom crop instead, up to a few rounds, so a pin on a
  board resolves as precisely as a chair. The flow, the crop mapping and the schemas live
  once in `pipeline/planner/vision_base.py` (`VisionPlanner`); a provider implements a
  single `_ask` method - Anthropic, Gemini, and any OpenAI-compatible server (vLLM,
  Ollama, LM Studio) via `planner.base_url`.
- **STT on the GPU.** `stt.backend = "mlx"` runs Whisper through mlx-whisper on Apple
  silicon, an order of magnitude faster than CPU faster-whisper at large-v3 accuracy.
- **Edge-verified relocalization.** Template matching now also correlates on the
  Laplacian and requires two agreeing frames to re-appear after a loss.

## Latency budget

| Path | Budget | Why |
|---|---|---|
| Speech to text | 0.3-0.5 s | Whisper large-v3-turbo on the Apple-silicon GPU (`stt.backend = "mlx"`) |
| Pointing / plan generation | 1-2 s with a Flash-class model, 3-6 s with a large one | model inference; paid once per ask, steps are precomputed |
| Slide advance (voice "next") | instant | one HTTP round trip; no inference |
| Anchor refresh | ~5 Hz | bounded by the preview round trip over WiFi |
| Text rendering on the device | instant | scenes are tiny; full OLED redraw is ~25 ms over I2C |
| Arm aim loop | 30 Hz decisions, 100 Hz setpoints | camera rate vs. the follower thread's stream to the servos |
| Head-aim gyro channel | 100 Hz | UDP datagrams, no ack, no HTTP round trip |

The trade is explicit: this is a pointer plus a teleprompter, not world-locked
realtime AR. Text never degrades; markers follow at ~5 Hz. The arm is the exception -
it closes its own loop locally at camera rate and never waits on the WiFi link.
