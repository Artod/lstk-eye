"""Modes: pluggable behaviors that take over the glasses + arm on a voice cue.

The session stays a thin router. While a mode is active it forwards previews,
photos, and non-command speech to the mode and shows the mode's scenes; a
stop phrase or a double-click ends it. A mode never touches joints directly -
it installs a :class:`TargetSource` into the arm service and reads status
back for the HUD.

Adding a mode = one class + one :class:`ModeSpec` in the registry. The
existing chat/locate/calibration flows never see it.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lstk_eye.arm.service import ArmService
from lstk_eye.config import AppConfig
from lstk_eye.display import SceneComposer
from lstk_eye.protocol import DisplayScene


@dataclass
class ModeContext:
    """Everything a mode may touch. Built by the session per activation."""

    cfg: AppConfig
    composer: SceneComposer
    next_seq: Callable[[], int]
    decode: Callable[..., np.ndarray]  # decode(jpeg, gray=False) -> upright frame
    arm: ArmService | None
    device_id: str = ""


class Mode(ABC):
    name: str = "mode"
    #: Preview size the device should stream while this mode is active.
    preview: str = "qvga"

    def __init__(self, ctx: ModeContext):
        self.ctx = ctx

    @abstractmethod
    def start(self) -> DisplayScene:
        """Activate; return the first HUD scene."""
        ...

    def on_preview(self, jpeg: bytes) -> DisplayScene | None:
        """A preview frame from the glasses. Return a scene to update the
        HUD, or None to keep the current one."""
        return None

    def on_ask(self, question: str) -> DisplayScene | None:
        """Speech that was neither a stop phrase nor another mode's cue."""
        return None

    def on_photo(self, jpeg: bytes) -> DisplayScene | None:
        return None

    def stop(self) -> None:  # noqa: B027 - optional hook
        """Deactivate; release whatever was taken (arm source, ...)."""

    # Helpers shared by modes.

    def scene(self, headline: str, sub: str | None = None) -> DisplayScene:
        return self.ctx.composer.status(headline, self.ctx.next_seq(), sub)


@dataclass(frozen=True)
class ModeSpec:
    name: str
    matches: Callable[[str], bool]  # voice cue -> should this mode start?
    create: Callable[[ModeContext], Mode]
    needs_arm: bool = False


class ModeRegistry:
    def __init__(self, specs: list[ModeSpec] | None = None):
        self._specs: list[ModeSpec] = list(specs or [])

    def register(self, spec: ModeSpec) -> None:
        self._specs = [s for s in self._specs if s.name != spec.name] + [spec]

    @property
    def specs(self) -> list[ModeSpec]:
        return list(self._specs)

    def match(self, question: str) -> ModeSpec | None:
        for spec in self._specs:
            if spec.matches(question):
                return spec
        return None
