"""Pan/tilt visual servoing - pure math, no I/O.

The camera rides on the joints it steers, so a pixel error IS an angle: a
target 0.1 of the frame right of center with a 60 degree FOV sits 6 degrees
right of wherever the joint points. ``aim_from`` turns that into an absolute
goal from the joint's MEASURED position: goal = measured + gain * error.
Anchoring on the measured pose (not the previous command) is what keeps a
lagging servo from winding up - the first build integrated the error into
the command every tick and swung past the target while the servo was still
catching up. gain < 1 damps the residual; a slew cap bounds one command;
a deadband stops hunting on detector jitter; soft limits keep the arm inside
a cone around its rest pose.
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

    def aim_from(
        self, measured_pan: float, measured_tilt: float, target_x: float, target_y: float
    ) -> tuple[float, float]:
        """New absolute goals that center the target (normalized image
        coordinates, origin top-left) seen from the given measured pose."""
        err_x_deg = (target_x - 0.5) * self.cfg.hfov_deg
        err_y_deg = (target_y - 0.5) * self.cfg.vfov_deg
        self.pan = self._advance(measured_pan, err_x_deg, self.cfg.pan_sign, self.cfg.pan_limits, self.pan)
        self.tilt = self._advance(
            measured_tilt, err_y_deg, self.cfg.tilt_sign, self.cfg.tilt_limits, self.tilt
        )
        return self.pan, self.tilt

    def step(self, target_x: float, target_y: float) -> tuple[float, float]:
        """aim_from the last commanded pose (no position feedback available)."""
        return self.aim_from(self.pan, self.tilt, target_x, target_y)

    def toward(self, pan: float, tilt: float, step_deg: float) -> tuple[float, float]:
        """Glide toward an explicit pose (return-to-rest), slew limited."""
        self.pan = self._slew(self.pan, pan, step_deg, self.cfg.pan_limits)
        self.tilt = self._slew(self.tilt, tilt, step_deg, self.cfg.tilt_limits)
        return self.pan, self.tilt

    def _advance(
        self,
        measured: float,
        err_deg: float,
        sign: float,
        limits: tuple[float, float],
        keep: float,
    ) -> float:
        if abs(err_deg) < self.cfg.deadband_deg:
            return keep  # on target: leave the current goal alone
        delta = sign * self.cfg.gain * err_deg
        delta = max(-self.cfg.max_step_deg, min(self.cfg.max_step_deg, delta))
        return min(max(measured + delta, limits[0]), limits[1])

    @staticmethod
    def _slew(current: float, goal: float, step: float, limits: tuple[float, float]) -> float:
        goal = min(max(goal, limits[0]), limits[1])
        if abs(goal - current) <= step:
            return goal
        return current + step * (1 if goal > current else -1)
