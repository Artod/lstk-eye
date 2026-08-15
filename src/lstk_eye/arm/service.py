"""The arm's background loop: frame -> target -> servo step -> joints.

One instance per server. Modes install/clear a :class:`TargetSource`; the
loop keeps running regardless (holding pose, gliding home) so a mode switch
is a pointer swap, never a thread lifecycle problem. ``tick()`` runs one
iteration synchronously - tests drive the loop deterministically without
threads.
"""

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from lstk_eye.arm.aim import AimConfig, AimController
from lstk_eye.arm.bus import ArmBus, glide
from lstk_eye.arm.camera import FrameSource
from lstk_eye.arm.targets import Target, TargetSource
from lstk_eye.config import ArmConfig
from lstk_eye.errors import HardwareError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArmStatus:
    enabled: bool
    source: str  # target source name or "" when idle
    detail: str  # source status line ("1 person", "locked", ...)
    tracking: bool  # a target was found on the last iteration
    pan: float
    tilt: float
    fps: float
    error: str = ""


class ArmService:
    def __init__(self, bus: ArmBus, camera: FrameSource, cfg: ArmConfig):
        self._bus = bus
        self._camera = camera
        self._cfg = cfg
        self._lock = threading.Lock()
        self._source: TargetSource | None = None
        self._last_target: Target | None = None
        self._last_target_ts = 0.0
        self._last_frame_ts = 0.0
        self._fps = 0.0
        self._error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._overlay: bytes | None = None
        self._last_tick = 0.0

        # Rest = the ready stance from config, else wherever the arm was
        # pointed at server start. The loop steers pan/tilt within a cone
        # around it; other joints hold the stance.
        start = bus.read_positions()
        self.sleep = dict(start)
        self.sleep.update(cfg.sleep_pose)
        self.rest = dict(start)
        self.rest.update(cfg.ready_pose)
        # Between modes the arm parks in the sleep stance; a mode start
        # glides it up to ready.
        self._stance_goal = dict(self.sleep)
        self._stance_from = dict(start)
        self._stance_t0 = time.monotonic()
        self._stance_len = 0.0
        pan0, tilt0 = self.rest[cfg.pan_joint], self.rest[cfg.tilt_joint]
        pan_lim = _cone(pan0, cfg.pan_range_deg, bus.limits(cfg.pan_joint))
        tilt_lim = _cone(tilt0, cfg.tilt_range_deg, bus.limits(cfg.tilt_joint))
        self._aim = AimController(
            AimConfig(
                hfov_deg=cfg.hfov_deg, vfov_deg=cfg.vfov_deg, gain=cfg.gain,
                max_step_deg=cfg.max_step_deg, deadband_deg=cfg.deadband_deg,
                pan_sign=cfg.pan_sign, tilt_sign=cfg.tilt_sign,
                pan_limits=pan_lim, tilt_limits=tilt_lim,
            ),
            pan0, tilt0,
        )
        bus.set_torque(True)
        bus.write_goals(dict(start))
        log.info(
            "arm service: rest pan=%.1f tilt=%.1f, pan cone %s, tilt cone %s",
            pan0, tilt0, tuple(round(v, 1) for v in pan_lim), tuple(round(v, 1) for v in tilt_lim),
        )

    # --- mode-facing API ---

    def set_source(self, source: TargetSource | None) -> None:
        with self._lock:
            self._source = source
            self._last_target = None
            self._last_target_ts = 0.0
            # A mode starting = rise to the ready stance; a mode ending =
            # park in sleep. Servoing waits until the rise is complete.
            self._begin_stance(self.rest if source is not None else self.sleep)
        log.info("arm target source -> %s", source.name if source else "none")

    def _begin_stance(self, goal: dict[str, float]) -> None:
        cur = dict(self._stance_goal)
        cur[self._cfg.pan_joint] = self._aim.pan
        cur[self._cfg.tilt_joint] = self._aim.tilt
        self._stance_from = cur
        self._stance_goal = dict(goal)
        moving = any(abs(cur.get(j, g) - g) > 0.5 for j, g in goal.items())
        if not moving or self._cfg.stance_s <= 0:
            # Already there (or glides disabled): snap and let the loop
            # servo immediately.
            self._bus.write_goals(dict(goal))
            self._aim.pan = goal.get(self._cfg.pan_joint, self._aim.pan)
            self._aim.tilt = goal.get(self._cfg.tilt_joint, self._aim.tilt)
            self._stance_len = 0.0
            return
        self._stance_t0 = time.monotonic()
        self._stance_len = self._cfg.stance_s

    def _stance_step(self, now: float) -> bool:
        """Advance the stance glide; True while still gliding."""
        k = min((now - self._stance_t0) / self._stance_len, 1.0) if self._stance_len else 1.0
        # Smoothstep: eases in and out, reads as deliberate rather than jerky.
        e = k * k * (3 - 2 * k)
        goals = {
            j: self._stance_from.get(j, g) + (g - self._stance_from.get(j, g)) * e
            for j, g in self._stance_goal.items()
        }
        self._bus.write_goals(goals)
        self._aim.pan = goals.get(self._cfg.pan_joint, self._aim.pan)
        self._aim.tilt = goals.get(self._cfg.tilt_joint, self._aim.tilt)
        if k >= 1.0:
            self._stance_len = 0.0
            return False
        return True

    @property
    def gliding(self) -> bool:
        return self._stance_len > 0.0

    @property
    def source(self) -> TargetSource | None:
        return self._source

    def status(self) -> ArmStatus:
        with self._lock:
            src = self._source
            return ArmStatus(
                enabled=True,
                source=src.name if src else "",
                detail=src.status() if src else "",
                tracking=self._last_target is not None,
                pan=self._aim.pan, tilt=self._aim.tilt, fps=self._fps, error=self._error,
            )

    def overlay_jpeg(self) -> bytes | None:
        with self._lock:
            return self._overlay

    # --- loop ---

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="arm-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        # Park and go limp: a server that exits must not leave the arm
        # frozen mid-air under torque.
        try:
            glide(self._bus, self.sleep, seconds=self._cfg.stance_s)
            if self._cfg.stance_s > 0:
                time.sleep(0.3)  # let the servos settle before going limp
            self._bus.set_torque(False)
        except Exception:
            log.warning("arm park on shutdown failed", exc_info=True)
        self._camera.close()
        self._bus.close()

    def _run(self) -> None:
        period = 1.0 / max(self._cfg.loop_hz, 1.0)
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.tick()
            except HardwareError as e:
                self._error = str(e)
                log.warning("arm loop: %s", e)
                time.sleep(0.5)
            except Exception:
                log.exception("arm loop iteration failed")
                time.sleep(0.5)
            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)

    def tick(self, now: float | None = None) -> Target | None:
        """One iteration. Returns the target used (None = held/gliding)."""
        now = time.monotonic() if now is None else now
        got = self._camera.latest()
        if got is None:
            return None
        frame, ts = got
        with self._lock:
            source = self._source
            if self._stance_len > 0.0 and self._stance_step(now):
                # Rising/parking owns the joints; still refresh the overlay
                # so the stream shows the camera during the move.
                self._last_frame_ts = ts
                self._refresh_overlay(frame, None, "rising" if source else "parking")
                return None
        # A frame the camera has not refreshed yet (loop and camera rates
        # beat against each other) is not "target lost": keep the last
        # decision for status/overlay, but never re-step the servo on it -
        # that error was measured from the previous camera pose.
        fresh = ts != self._last_frame_ts
        target: Target | None = self._last_target if source is not None else None
        if source is not None and fresh:
            target = source.target(frame)
        self._last_frame_ts = ts

        if target is not None and fresh:
            pan, tilt = self._aim.step(target.x, target.y)
            self._bus.write_goals({self._cfg.pan_joint: pan, self._cfg.tilt_joint: tilt})
            self._last_target_ts = now
        elif target is not None:
            pass  # holding the last decision until the camera refreshes
        elif (
            source is not None
            and self._cfg.return_home_s > 0
            and now - self._last_target_ts > self._cfg.return_home_s
        ):
            # Target gone for a while: drift back to the ready center. With
            # no source at all the arm is parked (stance glide) and stays put.
            pan, tilt = self._aim.toward(
                self.rest[self._cfg.pan_joint], self.rest[self._cfg.tilt_joint],
                self._cfg.max_step_deg / 4,
            )
            self._bus.write_goals({self._cfg.pan_joint: pan, self._cfg.tilt_joint: tilt})

        with self._lock:
            self._last_target = target
            if self._last_tick:
                self._fps = 0.9 * self._fps + 0.1 * (1.0 / max(now - self._last_tick, 1e-3))
            self._last_tick = now
            self._error = ""
            self._refresh_overlay(frame, target, source.status() if source else "idle")
        return target

    def _refresh_overlay(self, frame: np.ndarray, target: Target | None, status: str) -> None:
        overlay = _draw_overlay(frame, target, status)
        ok, jpg = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            self._overlay = jpg.tobytes()


def _cone(center: float, half_range: float, hard: tuple[float, float]) -> tuple[float, float]:
    lo = max(center - half_range, hard[0])
    hi = min(center + half_range, hard[1])
    return (lo, hi)


def _draw_overlay(frame: np.ndarray, target: Target | None, status: str) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2
    # Center reticle: the point the arm keeps on the target.
    cv2.circle(out, (cx, cy), 14, (255, 220, 0), 1)
    cv2.line(out, (cx - 22, cy), (cx - 8, cy), (255, 220, 0), 1)
    cv2.line(out, (cx + 8, cy), (cx + 22, cy), (255, 220, 0), 1)
    cv2.line(out, (cx, cy - 22), (cx, cy - 8), (255, 220, 0), 1)
    cv2.line(out, (cx, cy + 8), (cx, cy + 22), (255, 220, 0), 1)
    if target is not None:
        for (bx, by, bw, bh, chosen) in target.boxes:
            color = (0, 60, 255) if chosen else (120, 120, 120)
            cv2.rectangle(
                out, (int(bx * w), int(by * h)), (int((bx + bw) * w), int((by + bh) * h)), color, 2
            )
        tx, ty = int(target.x * w), int(target.y * h)
        cv2.drawMarker(out, (tx, ty), (0, 60, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.line(out, (cx, cy), (tx, ty), (0, 60, 255), 1)
        if target.label:
            cv2.putText(out, target.label, (tx + 12, ty - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 60, 255), 2)
    cv2.putText(out, status, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2)
    return out
