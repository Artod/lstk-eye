"""Mode registry: voice cue -> Mode plugin.

``default_registry(cfg)`` wires the built-in modes with the phrases from
config. Anything can register more at runtime (``registry.register(spec)``).
"""

from lstk_eye.config import AppConfig
from lstk_eye.intents import matches_phrase
from lstk_eye.modes import headaim, protect
from lstk_eye.modes.base import Mode, ModeContext, ModeRegistry, ModeSpec

__all__ = ["Mode", "ModeContext", "ModeRegistry", "ModeSpec", "default_registry"]


def default_registry(cfg: AppConfig, detector_factory) -> ModeRegistry:
    m = cfg.modes
    return ModeRegistry(
        [
            protect.spec(lambda q: matches_phrase(q, m.protect_phrases), detector_factory),
            headaim.spec(lambda q: matches_phrase(q, m.headaim_phrases)),
        ]
    )
