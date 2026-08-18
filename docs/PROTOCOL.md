# Device protocol

Wire protocol between the glasses (or the simulator) and the server. Schemas live in
`src/lstk_eye/protocol/messages.py`; this document describes protocol version **1**
(`PROTOCOL_VERSION`).

Transport is plain HTTP, always device-initiated request/response - there is no server
push. The server listens on port 8321 by default and advertises `_lstk-eye._tcp` via
mDNS (`server.zeroconf`) so the device can find the laptop without a hardcoded IP. The
optional head-gyro stream is the one thing that does not travel over HTTP: it is
fire-and-forget UDP on its own port (see below).

Design constraints baked into the schemas:

- The device parses JSON with ArduinoJson into a small static buffer: field names are
  short, every message is flat and bounded.
- All display coordinates are integer pixels in the 128x64 OLED space
  (`DISPLAY_W` x `DISPLAY_H`). The server owns the camera-to-display mapping; the
  device never sees camera coordinates.

## Endpoints

All endpoints are under `/api/v1`. `device_id` is a query parameter defaulting to
`"glasses"`.

| Method | Path | Request body | Response model |
|---|---|---|---|
| GET | `/api/v1/health` | - | `HealthResponse` |
| POST | `/api/v1/photos?device_id=glasses` | raw JPEG (`image/jpeg`) | `PhotoAck` |
| POST | `/api/v1/ask?device_id=glasses[&text=...]` | raw WAV (16-bit PCM mono) | `AskResponse` |
| POST | `/api/v1/event?device_id=glasses` | JSON `EventRequest` | `SceneResponse` |
| POST | `/api/v1/preview?device_id=glasses&last_seq=N` | raw JPEG (QVGA or VGA, see `preview`) | `SceneResponse` |
| GET | `/api/v1/scene?device_id=glasses&last_seq=N` | - | `SceneResponse` |

Three more endpoints exist for the optional robot arm. They are not part of the device
contract - the glasses never call them - but they are how a browser or a script watches
what the arm sees:

| Method | Path | Response |
|---|---|---|
| GET | `/api/v1/arm/status` | JSON arm state (below); `{"enabled": false}` when no arm is configured |
| GET | `/api/v1/arm/frame.jpg` | the latest arm-camera frame with overlays, as JPEG (404 without an arm, 503 before the first frame) |
| GET | `/api/v1/arm/stream` | the same frames as an MJPEG stream (`multipart/x-mixed-replace`) |

`/arm/status` returns the aim source and its status line, whether a target is being
tracked, the current pan/tilt in degrees, the loop rate, the last error, and - when the
head-gyro channel is up - its packet rate and the last raw gyro/accel sample:

```json
{
  "enabled": true, "source": "person", "detail": "1 target", "tracking": true,
  "pan": -12.4, "tilt": 3.1, "fps": 29.8, "error": "",
  "gyro_hz": 99, "accel": [0.01, -0.02, 1.0], "gyro": [0.3, -0.1, 0.0]
}
```

### GET /api/v1/health

```json
{"status": "ok", "version": "0.1.0", "protocol": 1}
```

### POST /api/v1/photos

Buffers one capture frame. `count` is the number of photos currently buffered for the
next ask; `scene` shows the capture counter on the HUD.

```json
{
  "count": 2,
  "scene": {
    "v": 1,
    "seq": 3,
    "els": [{"t": "text", "x": 0, "y": 0, "size": 1, "text": "photo 2 buffered"}]
  }
}
```

### POST /api/v1/ask

Body is the recorded WAV. Blocking: the server runs the full pipeline (STT ->
segmentation -> Set-of-Marks -> planner) and returns the first slide, or an error
scene. The body may be empty when the `text=` query parameter is given and the server
has `debug.allow_text_ask` enabled (forced on by the mock profile) - this is how the
simulator and tests ask without a microphone.

```json
{
  "session_id": "a1b2",
  "scene": {
    "v": 1,
    "seq": 1,
    "els": [
      {"t": "text", "x": 0, "y": 0, "size": 1, "text": "Red probe here"},
      {"t": "arrow", "x": 88, "y": 37, "angle": 225, "length": 14}
    ]
  },
  "active": true,
  "preview": "qvga"
}
```

`active: true` means a session is now running: the device starts streaming preview
frames. `preview` is the frame size the server wants for that stream - `"qvga"`
(320x240, the default, fast) or `"vga"` (640x480, requested by registration-hungry
flows such as head-aim). The field is part of both `AskResponse` and `SceneResponse`,
and carries the session's current choice on `/ask`, `/event` and `/preview` responses
(the plain `/scene` poll always reports the default). A device that does not understand
the field keeps its own.

### POST /api/v1/event

Session control beyond capture/ask. Request body:

```json
{"type": "reset"}
```

`type` is one of `"next"`, `"prev"`, `"cancel"`, `"repeat"`, `"reset"`. The firmware
sends only `"reset"` (the double click, which ends the session and clears history and
photo buffer); the others exist because the server maps voice commands onto the same
handler, and because any client - the simulator, a script - can drive slide navigation
through this endpoint. While a mode is running the navigation types are no-ops and
`"cancel"` stops the mode.

### POST /api/v1/preview and GET /api/v1/scene

`/preview` uploads a small frame for relocalization (and, while a mode is running, as
the mode's view of the world); `/scene` just polls. Both take `last_seq` (the `seq` of
the scene the device currently shows) and return a `SceneResponse`:

```json
{"scene": null, "active": true, "preview": "qvga"}
```

`scene` is `null` when nothing changed since `last_seq` - the device skips the redraw.
When the anchor moved or the step changed, `scene` carries the full new frame content.

## Scene semantics

- A `DisplayScene` fully **replaces** whatever the device is showing. There are no
  partial updates.
- The device redraws only when `seq` changes; `seq` increases with every server-side
  scene change.
- `active: false` in any response means the session ended: the device stops streaming
  previews and returns to idle.

## Display elements

A scene is `{"v": 1, "seq": N, "els": [...]}` where each element is discriminated by
`t`:

**text** - a text run. `x, y` is the top-left corner in pixels; `size` is the GFX
text scale (1 = 6x8 px per character, 2 = 12x16). At size 1 the panel fits 21
characters per line (`CHARS_PER_LINE`).

```json
{"t": "text", "x": 0, "y": 0, "size": 1, "text": "step 2/5"}
```

**arrow** - tip at `x, y`, pointing in direction `angle`. `angle` is in degrees,
screen convention: 0 points right (+x), 90 points down (+y). The shaft extends
`length` px backward from the tip.

```json
{"t": "arrow", "x": 88, "y": 37, "angle": 225, "length": 14}
```

**chevron** - edge indicator for a target outside the display window: a double
chevron hugging `edge` (`"left"`, `"right"`, `"up"`, `"down"`) with an optional short
label next to it. `x, y` place the chevron tip; `-1` (the default) lets the device use
the physical panel edge, and the server sets explicit coordinates when the optics crop
the panel.

```json
{"t": "chevron", "edge": "right", "label": "further right"}
```

**target** - object highlight: four corner brackets framing a square of half-size `r`
around `x, y`.

```json
{"t": "target", "x": 64, "y": 30, "r": 14}
```

**tri** - reticle: three ticks on the vertices of a triangle of circumradius `r` around
`x, y`, plus a center dot. The device tweens `r` between scenes, and below a small
radius the sides disappear and only the three dots remain - which is how the head-aim
HUD shows "slewing" contracting into "locked".

```json
{"t": "tri", "x": 64, "y": 33, "r": 12}
```

**line** - a 1 px line from `x, y` to `x1, y1`. HUD furniture: scales, ticks, rules.

```json
{"t": "line", "x": 20, "y": 10, "x1": 20, "y1": 50}
```

**gyrobar** - not a drawing but a *switch*: it tells the device to draw a live
elevation scale from its own gyro inside the rectangle `x0, y0`-`x1, y1` (the visible
area), and re-render the current scene at ~25 Hz while it is present. `yaw` and `pitch`
are axis strings in the same form as the server's `arm.imu_yaw_axis` /
`arm.imu_pitch_axis` (`"z"`, `"-y"`, ...), telling the firmware which sensor axis is
which. `span_yaw` / `span_pitch` are the degrees of head rotation that fill the scale.
`zero: true` - sent on a mode's first scene - makes the head attitude at that instant
the center of the bar. The current firmware draws pitch only; `yaw` is carried for a
future azimuth bar.

```json
{"t": "gyrobar", "x0": 16, "y0": 2, "x1": 111, "y1": 61,
 "yaw": "z", "pitch": "y", "span_yaw": 20.0, "span_pitch": 15.0, "zero": true}
```

## Head gyro (UDP)

The optional MPU6050 on the glasses does not use HTTP at all: a round trip per sample
would defeat the point. The firmware sends one small ASCII datagram per sample, ~100 Hz,
to UDP port `arm.imu_port` (8322) on the server:

```
G <seq> <millis> <gx> <gy> <gz> <ax> <ay> <az>
```

`G` is the literal tag, `seq` a counter, `millis` the device's uptime in milliseconds
(the server integrates on these timestamps, not on arrival times), gyro rates in deg/s
and accelerations in g. Fire-and-forget: there is no ack, a dropped datagram is simply a
missing sample, and the server treats a stream that went quiet as "no head data" rather
than "the head stopped". Malformed or non-finite values are discarded - one `nan` would
poison an integrator permanently.

## Device gesture contract

| Gesture | Device action |
|---|---|
| single click | capture photo -> `POST /photos` |
| long press | record mic; on release -> `POST /ask` with the WAV |
| double click | `POST /event {"type": "reset"}` - end the session, clear history and buffer |
| (session active) | stream `POST /preview` at the size named by `preview` until `active: false` |

Everything else - next, back, repeat, cancel - is voice, not clicks: rare commands are
spoken, frequent ones are clicked.
