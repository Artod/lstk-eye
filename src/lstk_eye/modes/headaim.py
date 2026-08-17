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
from lstk_eye.protocol import DisplayScene, TargetEl, TextEl

_HINT = "say stop / 2click"


class HeadAimMode(Mode):
    name = "headaim"
    preview = "vga"  # registration wants pixels; LK covers the lower rate

    def __init__(self, ctx: ModeContext):
        super().__init__(ctx)
        self._source: GazeTargetSource | None = None
        self._last_line = ""

    def _scene(self, line: str) -> DisplayScene:
        comp = self.ctx.composer
        cx, cy = comp.center
        els = [
            TextEl(x=comp.x0, y=comp.y0, text=f"AIM: {line}"),
            TargetEl(x=cx, y=cy, r=5),
            TextEl(x=comp.x0, y=comp.status_y, text=_HINT),
        ]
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
        if line == self._last_line:
            return None
        self._last_line = line
        return self._scene(line)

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
