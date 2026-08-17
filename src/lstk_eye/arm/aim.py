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

import math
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
    ease_deg: float = 0.0  # errors below this get a softened step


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

    def preview_from(
        self, measured_pan: float, measured_tilt: float, target_x: float, target_y: float
    ) -> tuple[float, float]:
        """The goals aim_from would set, without committing them."""
        err_x_deg = (target_x - 0.5) * self.cfg.hfov_deg
        err_y_deg = (target_y - 0.5) * self.cfg.vfov_deg
        pan = self._advance(measured_pan, err_x_deg, self.cfg.pan_sign, self.cfg.pan_limits, self.pan)
        tilt = self._advance(measured_tilt, err_y_deg, self.cfg.tilt_sign, self.cfg.tilt_limits, self.tilt)
        return pan, tilt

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
        gain = self.cfg.gain
        if self.cfg.ease_deg > 0 and abs(err_deg) < self.cfg.ease_deg:
            # Soft landing: the last few degrees close at half rate.
            gain *= 0.5
        delta = sign * gain * err_deg
        delta = max(-self.cfg.max_step_deg, min(self.cfg.max_step_deg, delta))
        return min(max(measured + delta, limits[0]), limits[1])

    @staticmethod
    def _slew(current: float, goal: float, step: float, limits: tuple[float, float]) -> float:
        goal = min(max(goal, limits[0]), limits[1])
        if abs(goal - current) <= step:
            return goal
        return current + step * (1 if goal > current else -1)


class Trajectory:
    """One-axis velocity/acceleration-limited setpoint follower.

    Feed it a desired position every tick; it advances a smooth setpoint
    toward it - accelerating up to v_max, decelerating so it arrives at the
    target without overshoot (the classic sqrt(2 a d) stopping profile).
    Because velocity is continuous, a noisy target never turns into
    start-stop twitching at the servo.
    """

    def __init__(self, pos: float, v_max: float, a_max: float):
        self.pos = pos
        self.vel = 0.0
        self.v_max = v_max
        self.a_max = a_max

    def reset(self, pos: float) -> None:
        self.pos = pos
        self.vel = 0.0

    def advance(self, target: float, dt: float) -> float:
        d = target - self.pos
        if dt <= 0:
            return self.pos
        # Speed we may still have and stop exactly at the target.
        v_stop = math.sqrt(2.0 * self.a_max * abs(d)) if self.a_max > 0 else self.v_max
        v_des = math.copysign(min(self.v_max, v_stop), d)
        dv = self.a_max * dt
        self.vel = min(max(v_des, self.vel - dv), self.vel + dv)
        step = self.vel * dt
        if abs(step) >= abs(d):
            self.pos = target
            self.vel = 0.0 if abs(d) < 1e-6 else self.vel
        else:
            self.pos += step
        return self.pos


class Lead:
    """Alpha-beta style estimate of a target angle's velocity, used to aim
    ahead by the pipeline latency."""

    def __init__(self, alpha: float = 0.6):
        self.alpha = alpha
        self.angle: float | None = None
        self.vel = 0.0
        self.t: float | None = None

    def reset(self) -> None:
        self.angle = None
        self.vel = 0.0
        self.t = None

    def update(self, angle: float, t: float) -> float:
        """Feed a new absolute target angle at time t; returns velocity."""
        if self.angle is None or self.t is None or t <= self.t:
            self.angle, self.t = angle, t
            self.vel = 0.0
            return 0.0
        raw = (angle - self.angle) / (t - self.t)
        self.vel = self.alpha * raw + (1 - self.alpha) * self.vel
        self.angle, self.t = angle, t
        return self.vel
