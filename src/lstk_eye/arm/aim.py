"""Pan/tilt visual servoing - pure math, no I/O.

The camera rides on the joints it steers, so every step reduces the pixel
error by roughly ``gain``: with the target 20 degrees off and gain 0.6 the
first step turns 12 degrees, the next ~5, then ~2 - a geometric approach that
looks like a smooth lock-on and never overshoots for gain < 1. A slew limit
caps the per-step turn (motor safety, and it keeps the image trackable), a
deadband stops the servo hunting on detector jitter, and soft limits keep
the arm inside a cone around its rest pose.
"""

from dataclasses import dataclass


@dataclass
class AimConfig:
    hfov_deg: float
    vfov_deg: float
    gain: float
    max_step_deg: float
    deadband_deg: float
    pan_sign: float
    tilt_sign: float
    pan_limits: tuple[float, float]  # absolute degrees
    tilt_limits: tuple[float, float]


class AimController:
    def __init__(self, cfg: AimConfig, pan: float, tilt: float):
        self.cfg = cfg
        self.pan = pan
        self.tilt = tilt

    @property
    def goals(self) -> tuple[float, float]:
        return self.pan, self.tilt

    def step(self, target_x: float, target_y: float) -> tuple[float, float]:
        """Move the goals toward centering the target given as normalized
        image coordinates (0..1, origin top-left). Returns the new goals."""
        err_x_deg = (target_x - 0.5) * self.cfg.hfov_deg
        err_y_deg = (target_y - 0.5) * self.cfg.vfov_deg
        self.pan = self._advance(self.pan, err_x_deg, self.cfg.pan_sign, self.cfg.pan_limits)
        self.tilt = self._advance(self.tilt, err_y_deg, self.cfg.tilt_sign, self.cfg.tilt_limits)
        return self.pan, self.tilt

    def toward(self, pan: float, tilt: float, step_deg: float) -> tuple[float, float]:
        """Glide toward an explicit pose (return-to-rest), slew limited."""
        self.pan = self._slew(self.pan, pan, step_deg, self.cfg.pan_limits)
        self.tilt = self._slew(self.tilt, tilt, step_deg, self.cfg.tilt_limits)
        return self.pan, self.tilt

    def _advance(self, current: float, err_deg: float, sign: float, limits: tuple[float, float]) -> float:
        if abs(err_deg) < self.cfg.deadband_deg:
            return current
        delta = sign * self.cfg.gain * err_deg
        delta = max(-self.cfg.max_step_deg, min(self.cfg.max_step_deg, delta))
        return min(max(current + delta, limits[0]), limits[1])

    @staticmethod
    def _slew(current: float, goal: float, step: float, limits: tuple[float, float]) -> float:
        goal = min(max(goal, limits[0]), limits[1])
        if abs(goal - current) <= step:
            return goal
        return current + step * (1 if goal > current else -1)
