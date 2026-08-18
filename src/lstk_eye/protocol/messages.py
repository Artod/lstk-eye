"""Wire protocol between the glasses (or simulator) and the server.

Design constraints:

- The device is an ESP32-S3 parsing JSON with ArduinoJson into a small static
  buffer, so field names are short and every message is flat and bounded.
- Transport is plain HTTP request/response, always device-initiated. There is
  no server push: while a session is active the device streams preview frames
  at 2-3 fps and each response carries the latest scene, which bounds anchor
  update latency by the preview rate. WebSocket support can be layered on
  later without changing these schemas.
- All display coordinates are integer pixels in the 128x64 OLED space. The
  server owns the camera->display mapping; the device never sees camera
  coordinates.

A scene fully replaces whatever the device is currently showing ("replace"
semantics). The device redraws only when ``seq`` changes.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

PROTOCOL_VERSION = 1

DISPLAY_W = 128
DISPLAY_H = 64

# 5x7 font at size 1 => 6 px advance per character, 21 chars per line.
CHARS_PER_LINE = DISPLAY_W // 6


class TextEl(BaseModel):
    """A text run. ``x, y`` is the top-left corner; ``size`` is the GFX text
    scale (1 => 6x8 px cell, 2 => 12x16)."""

    t: Literal["text"] = "text"
    x: int = 0
    y: int = 0
    size: int = 1
    text: str


class ArrowEl(BaseModel):
    """An arrow whose tip is at ``x, y`` pointing in direction ``angle``.

    ``angle`` is in degrees, screen convention: 0 points right (+x), 90 points
    down (+y). The shaft extends ``length`` px backward from the tip.
    """

    t: Literal["arrow"] = "arrow"
    x: int
    y: int
    angle: int = 225
    length: int = 14


class ChevronEl(BaseModel):
    """A compass indicator for a target outside the display window: a double
    chevron pointing along ``edge`` with an optional short label next to it.

    ``x, y`` position the chevron tip; -1 (the default) lets the device place
    it at the physical panel edge. The server sets explicit coordinates when
    the optics crop the panel and the visible area is inset."""

    t: Literal["chevron"] = "chevron"
    edge: Literal["left", "right", "up", "down"]
    label: str = ""
    x: int = -1
    y: int = -1


class LineEl(BaseModel):
    """A 1 px line from (x, y) to (x1, y1) - HUD furniture (scales, ticks)."""

    t: Literal["line"] = "line"
    x: int
    y: int
    x1: int
    y1: int


class GyroBarEl(BaseModel):
    """Live HUD bar drawn by the device from its own gyro: an elevation
    scale on the left of the visible area with a tick at the head's pitch
    relative to the attitude when ``zero`` was last sent (mode start).
    Yaw is carried for a possible azimuth bar; the current firmware draws
    pitch only. Axis strings as in ArmConfig.imu_*_axis."""

    t: Literal["gyrobar"] = "gyrobar"
    x0: int = 0
    y0: int = 0
    x1: int = 127
    y1: int = 63
    yaw: str = "-z"
    pitch: str = "-y"
    span_yaw: float = 20.0
    span_pitch: float = 15.0
    # True on the mode's first scene: the head attitude at that moment
    # becomes the bar center.
    zero: bool = False


class TriEl(BaseModel):
    """Predator-style reticle: three ticks at the vertices of a triangle of
    circumradius ``r`` around ``x, y`` plus a center dot. Wide while
    slewing, tight when locked; the firmware tweens ``r`` between scenes."""

    t: Literal["tri"] = "tri"
    x: int
    y: int
    r: int = 12


class TargetEl(BaseModel):
    """Object highlight: four corner brackets framing a square of half-size
    ``r`` around ``x, y`` - a game-style target marker."""

    t: Literal["target"] = "target"
    x: int
    y: int
    r: int = 12


DisplayElement = Annotated[
    TextEl | ArrowEl | ChevronEl | TargetEl | TriEl | LineEl | GyroBarEl, Field(discriminator="t")
]


class DisplayScene(BaseModel):
    """Full frame content. Replaces the previous scene atomically."""

    v: int = PROTOCOL_VERSION
    seq: int = 0
    els: list[DisplayElement] = Field(default_factory=list)


# --- HTTP response bodies (device-initiated request/response only) ---


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    protocol: int = PROTOCOL_VERSION


class PhotoAck(BaseModel):
    """Response to ``POST /api/v1/photos`` (raw JPEG body). ``count`` is the
    number of photos currently buffered; ``scene`` shows the capture counter."""

    count: int
    scene: DisplayScene | None = None


class AskResponse(BaseModel):
    """Response to ``POST /api/v1/ask`` (raw WAV body). Blocking: the server
    runs the full pipeline and returns the first slide (or an error scene).

    ``active`` tells the device whether a slide session is now running - while
    true it streams preview frames at 2-3 fps for relocalization."""

    session_id: str
    scene: DisplayScene
    active: bool = True
    # Preview frame size the device should stream while active: "qvga"
    # (320x240, fast) or "vga" (640x480, for registration-hungry modes such
    # as head-aim). Devices that do not understand it keep their default.
    preview: str = "qvga"


class EventRequest(BaseModel):
    """Body of ``POST /api/v1/event`` - button gestures beyond capture/ask.

    ``reset`` (double click) ends the chat: session, history, and photo
    buffer are cleared. The others arrive as voice commands."""

    type: Literal["next", "prev", "cancel", "repeat", "reset"]


class SceneResponse(BaseModel):
    """Response to ``POST /api/v1/preview`` and ``POST /api/v1/event`` (and
    ``GET /api/v1/scene``). ``scene`` is null when nothing changed since the
    ``last_seq`` the device sent - the device skips the redraw. ``active``
    false tells the device the session ended: stop streaming previews."""

    scene: DisplayScene | None = None
    active: bool = True
    preview: str = "qvga"
