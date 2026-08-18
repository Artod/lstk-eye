"""Head-aim ("manual") mode: the arm points where the wearer looks.

Helicopter-gunner style, but with computer vision instead of a head tracker:
every preview frame from the glasses is matched into the arm camera's view
and the calibrated display center - the wearer's line of sight - becomes
the arm's target. The HUD keeps a small reticle so the wearer knows which
point of their view is being carried across.
"""

from lstk_eye.arm.targets import GazeTargetSource
from lstk_eye.modes.base import Mode, ModeContext, ModeSpec
from lstk_eye.pipeline.factories import create_gaze_matcher
from lstk_eye.protocol import DisplayScene, GyroBarEl, TextEl, TriEl

_HINT = "say stop / 2click"


def gaze_point_for_distance(
    points: list[list[float]], distance_m: float, fallback: tuple[float, float]
) -> tuple[float, float]:
    """Where the line of sight appears in the glasses camera for a target at
    ``distance_m``. With two calibrations (d, x, y) the image point moves
    linearly in 1/d (camera-eye parallax): p(d) = p_inf + k/d. One point:
    that point. None: the [calibration] center."""
    pts = [p for p in points if len(p) == 3 and p[0] > 0]
    if not pts:
        return fallback
    if len(pts) == 1:
        return (pts[0][1], pts[0][2])
    (d1, x1, y1), (d2, x2, y2) = pts[0], pts[1]
    inv1, inv2 = 1.0 / d1, 1.0 / d2
    if abs(inv1 - inv2) < 1e-6:
        return (x1, y1)
    kx = (x1 - x2) / (inv1 - inv2)
    ky = (y1 - y2) / (inv1 - inv2)
    inv = 1.0 / max(distance_m, 0.1)
    return (x2 + kx * (inv - inv2), y2 + ky * (inv - inv2))


class HeadAimMode(Mode):
    name = "headaim"
    preview = "vga"  # registration wants pixels; LK covers the lower rate

    def __init__(self, ctx: ModeContext):
        super().__init__(ctx)
        self._source: GazeTargetSource | None = None
        self._last_line = ""
        self._r = self._R_MAX
        self._last_key = ""
        self._zero_bar = False

    # Reticle (Predator, 1987): three laser ticks on a triangle around the
    # gaze point that breathe with the machine's state - wide while slewing,
    # contracting as the vision residual closes, tight on lock. The firmware
    # tweens the radius between scenes, so the motion reads as continuous.
    _R_MIN, _R_MAX = 4, 20

    def _scene(self, line: str) -> DisplayScene:
        comp = self.ctx.composer
        cx, cy = comp.center
        st = self.ctx.arm.status() if self.ctx.arm is not None else None
        phase = st.phase if st is not None else ""
        if phase == "slewing":
            self._r = self._R_MAX
            word = "slewing"
        elif phase == "acquiring":
            self._r = max(self._R_MIN, self._r - 4)
            word = "locking"
        elif phase == "locked":
            self._r = max(self._R_MIN, self._r - 6)
            word = "locked"
        elif phase == "searching":
            self._r = self._R_MAX
            word = "searching"
        else:
            self._r = self._R_MAX
            word = line.lower().split()[0] if line.strip() else "aim"
        x0, x1, y0, y1 = comp.x0, comp.x1, comp.y0, comp.y1
        arm_cfg = self.ctx.cfg.arm
        # Word centered on top; the emblem a touch below the optical center
        # so a wide triangle clears the word; live gyro bars drawn by the
        # device itself (real-time head motion); delta bottom-left.
        els: list = [
            TextEl(x=(x0 + x1) // 2 - 3 * len(word), y=y0, text=word),
            TriEl(x=cx, y=cy + 3, r=self._r),
            GyroBarEl(
                x0=x0, y0=y0, x1=x1, y1=y1,
                yaw=arm_cfg.imu_yaw_axis, pitch=arm_cfg.imu_pitch_axis,
                zero=self._zero_bar,
            ),
        ]
        # Always present (no flicker): the residual while converging, "--"
        # while slewing/searching.
        if st is not None and phase in ("acquiring", "locked"):
            delta = f"delta {st.residual_deg:.1f}"
        else:
            delta = "delta --"
        els.append(TextEl(x=x0 + 8, y=comp.status_y, text=delta))
        return DisplayScene(seq=self.ctx.next_seq(), els=els)

    def start(self) -> DisplayScene:
        if self.ctx.arm is None:
            return self.scene("no arm", "arm disabled in config")
        cal = self.ctx.cfg.calibration
        arm_cfg = self.ctx.cfg.arm
        gx, gy = gaze_point_for_distance(
            arm_cfg.gaze_points, arm_cfg.gaze_distance_m, (cal.center_x, cal.center_y)
        )
        gaze = (gx + arm_cfg.gaze_offset_x, gy + arm_cfg.gaze_offset_y)
        self._zero_bar = True  # first scene centers the head bars
        self._source = GazeTargetSource(create_gaze_matcher(self.ctx.cfg), gaze)
        self.ctx.arm.set_source(self._source)
        self._last_line = "waiting eye"
        scene = self._scene(self._last_line)
        self._zero_bar = False
        return scene

    def on_preview(self, jpeg: bytes) -> DisplayScene | None:
        if self._source is None:
            return None
        self._source.set_eye_frame(self.ctx.decode(jpeg, gray=True))
        line = self._source.status()
        self._last_line = line
        scene = self._scene(line)
        # Redraw only when something visible changed (label or bracket size):
        # previews arrive several times a second, the OLED needs no churn.
        key = "|".join(e.text for e in scene.els if isinstance(e, TextEl)) + f"|{self._r}"
        if key == self._last_key:
            return None
        self._last_key = key
        return scene

    def on_ask(self, question: str) -> DisplayScene | None:
        return self._scene(self._last_line)

    def stop(self) -> None:
        if self.ctx.arm is not None:
            self.ctx.arm.set_source(None)
        if self._source is not None:
            self._source.close()
        self._source = None


def spec(matches) -> ModeSpec:
    return ModeSpec(name="headaim", matches=matches, create=HeadAimMode, needs_arm=True)
