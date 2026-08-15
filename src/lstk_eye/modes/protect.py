"""Protect mode: the arm tracks whoever is in front of it.

Voice cue "protect me" -> a person target source goes into the arm loop;
the HUD shows the arm's view of the world in one line ("1 person" /
"no one") and how to leave. Detection and servoing happen in the arm loop
at camera rate; the glasses only carry status.
"""

from lstk_eye.arm.targets import PersonTargetSource
from lstk_eye.modes.base import Mode, ModeContext, ModeSpec
from lstk_eye.protocol import DisplayScene

_HINT = "say stop / 2click"


class ProtectMode(Mode):
    name = "protect"

    def __init__(self, ctx: ModeContext, detector_factory):
        super().__init__(ctx)
        self._detector_factory = detector_factory
        self._source: PersonTargetSource | None = None
        self._last_line = ""

    def start(self) -> DisplayScene:
        if self.ctx.arm is None:
            return self.scene("no arm", "arm disabled in config")
        self._source = PersonTargetSource(
            self._detector_factory(), smooth=self.ctx.cfg.arm.target_smooth
        )
        self.ctx.arm.set_source(self._source)
        self._last_line = "scanning"
        return self.scene("PROTECT: scanning", _HINT)

    def on_preview(self, jpeg: bytes) -> DisplayScene | None:
        # Previews arrive a few times a second - a free heartbeat to refresh
        # the status line without another channel.
        if self._source is None or self.ctx.arm is None:
            return None
        line = self._source.status()
        if line == self._last_line:
            return None
        self._last_line = line
        return self.scene(f"PROTECT: {line}", _HINT)

    def on_ask(self, question: str) -> DisplayScene | None:
        return self.scene(f"PROTECT: {self._last_line}", "say stop to exit")

    def stop(self) -> None:
        if self.ctx.arm is not None:
            self.ctx.arm.set_source(None)
        self._source = None


def spec(matches, detector_factory) -> ModeSpec:
    return ModeSpec(
        name="protect",
        matches=matches,
        create=lambda ctx: ProtectMode(ctx, detector_factory),
        needs_arm=True,
    )
