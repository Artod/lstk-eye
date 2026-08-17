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
from lstk_eye.protocol import DisplayScene, LineEl, TextEl, TriEl

_HINT = "say stop / 2click"


class HeadAimMode(Mode):
    name = "headaim"
    preview = "vga"  # registration wants pixels; LK covers the lower rate

    def __init__(self, ctx: ModeContext):
        super().__init__(ctx)
        self._source: GazeTargetSource | None = None
        self._last_line = ""
        self._r = self._R_MAX
        self._last_key = ""

    # Reticle (Predator, 1987): three laser ticks on a triangle around the
    # gaze point that breathe with the machine's state - wide while slewing,
    # contracting as the vision residual closes, tight on lock. The firmware
    # tweens the radius between scenes, so the motion reads as continuous.
    _R_MIN, _R_MAX = 4, 15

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
        x0, x1, y0 = comp.x0, comp.x1, comp.y0
        els: list = [
            TextEl(x=x0, y=y0, text=word),
            TriEl(x=cx, y=cy, r=self._r),
        ]
        # HUD furniture: a left elevation scale and a bottom azimuth scale
        # with the arm's current pointing as a moving tick (cinema clutter,
        # but true data - joint angles inside their cones).
        top, bot = y0 + 10, comp.status_y - 3
        els.append(LineEl(x=x0 + 1, y=top, x1=x0 + 1, y1=bot))
        for yy in range(top, bot + 1, 6):
            els.append(LineEl(x=x0 + 1, y=yy, x1=x0 + 3, y1=yy))
        els.append(LineEl(x=x0 + 8, y=bot + 2, x1=x1 - 8, y1=bot + 2))
        for xx in range(x0 + 8, x1 - 7, 8):
            els.append(LineEl(x=xx, y=bot + 2, x1=xx, y1=bot))
        if st is not None and self.ctx.arm is not None:
            cone = self.ctx.arm.cones  # (pan_lo, pan_hi, tilt_lo, tilt_hi)
            fy = (st.tilt - cone[2]) / max(cone[3] - cone[2], 1e-6)
            fx = (st.pan - cone[0]) / max(cone[1] - cone[0], 1e-6)
            ty = int(bot - min(max(fy, 0.0), 1.0) * (bot - top))
            tx = int(x0 + 8 + min(max(fx, 0.0), 1.0) * (x1 - 8 - (x0 + 8)))
            els.append(LineEl(x=x0, y=ty, x1=x0 + 5, y1=ty))
            els.append(LineEl(x=tx, y=bot - 1, x1=tx, y1=bot + 3))
        if st is not None and phase in ("acquiring", "locked"):
            txt = f"delta {st.residual_deg:.1f}"
            els.append(TextEl(x=x1 - 6 * len(txt), y=comp.status_y, text=txt))
        return DisplayScene(seq=self.ctx.next_seq(), els=els)

    def start(self) -> DisplayScene:
        if self.ctx.arm is None:
            return self.scene("no arm", "arm disabled in config")
        cal = self.ctx.cfg.calibration
        arm_cfg = self.ctx.cfg.arm
        gaze = (cal.center_x + arm_cfg.gaze_offset_x, cal.center_y + arm_cfg.gaze_offset_y)
        self._source = GazeTargetSource(create_gaze_matcher(self.ctx.cfg), gaze)
        self.ctx.arm.set_source(self._source)
        self._last_line = "waiting eye"
        return self._scene(self._last_line)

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
