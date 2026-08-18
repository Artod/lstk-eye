"""The arm's background loop: frame -> target -> servo step -> joints.

One instance per server. Modes install/clear a :class:`TargetSource`; the
loop keeps running regardless (holding pose, gliding home) so a mode switch
is a pointer swap, never a thread lifecycle problem. ``tick()`` runs one
iteration synchronously - tests drive the loop deterministically without
threads.
"""

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lstk_eye.arm.aim import AimConfig, AimController, Lead, Trajectory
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
    # Head-aim reticle state: "slewing" (head/arm moving), "acquiring"
    # (waiting for the post-turn registration), "locked" (anchored and the
    # residual is small), "searching" (no anchor), "" (n/a).
    phase: str = ""
    residual_deg: float = 0.0


class ArmService:
    def __init__(self, bus: ArmBus, camera: FrameSource, cfg: ArmConfig, gyro=None):
        self._bus = bus
        self._camera = camera
        self._cfg = cfg
        self._lock = threading.Lock()
        # Optional head-gyro fast channel (see arm/imu.py): a source may opt
        # in (``uses_head_gyro``) to have head rotation feed-forward into the
        # goal every tick, ahead of the next vision registration.
        self._gyro = gyro
        self._head_still = True
        self._head_moved_at = 0.0
        self._last_anchor_ts = 0.0
        self._follow_thread: threading.Thread | None = None
        self._follow_lock = threading.Lock()
        self._park_due: float | None = None
        self._residual_deg = 0.0
        self._health: dict = {}
        self._health_ts = 0.0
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
        # Diagnostics: while a source is installed, every overlay frame goes
        # to an mp4 and every tick to a jsonl - "see it through the arm's
        # eyes" for tuning sessions.
        self._rec: cv2.VideoWriter | None = None
        self._rec_log = None
        self._rec_t0 = 0.0
        self._rec_lock = threading.Lock()
        # Measured (pan, tilt) history for pairing a frame with the pose the
        # arm had when the frame was exposed.
        self._pose_hist: deque[tuple[float, float, float]] = deque(maxlen=64)
        self._t_detect = self._t_frame_age = self._t_io = self._t_cmd = 0.0
        self._t_loop = 0.0
        self._t_report = 0.0
        self._measured: tuple[float, float] | None = None
        self._prev_measured: tuple[float, float] | None = None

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
            ease_deg=cfg.ease_deg,
                hfov_deg=cfg.hfov_deg, vfov_deg=cfg.vfov_deg, gain=cfg.gain,
                max_step_deg=cfg.max_step_deg, deadband_deg=cfg.deadband_deg,
                pan_sign=cfg.pan_sign, tilt_sign=cfg.tilt_sign,
                pan_limits=pan_lim, tilt_limits=tilt_lim,
            ),
            pan0, tilt0,
        )
        self._traj_pan = Trajectory(pan0, cfg.traj_v_max, cfg.traj_a_max)
        self._traj_tilt = Trajectory(tilt0, cfg.traj_v_max, cfg.traj_a_max)
        self._lead_pan = Lead()
        self._lead_tilt = Lead()
        self._written: tuple[float, float] | None = None
        self._locked = False
        self._lock_streak = 0
        self._pursued = False  # one edge-pursuit step per loss
        bus.set_torque(True)
        bus.write_goals(dict(start))
        log.info(
            "arm service: rest pan=%.1f tilt=%.1f, pan cone %s, tilt cone %s",
            pan0, tilt0, tuple(round(v, 1) for v in pan_lim), tuple(round(v, 1) for v in tilt_lim),
        )

    # --- mode-facing API ---

    def set_source(self, source: TargetSource | None) -> None:
        with self._lock:
            had = self._source is not None or self._park_due is not None
            self._source = source
            self._last_target = None
            self._last_target_ts = 0.0
            self._locked = False
            self._lock_streak = 0
            if source is None:
                # A mode ending: park - but not immediately. Mode switches
                # (protect -> manual) arrive as stop+start within a few ms;
                # a short grace lets the next mode take over in place instead
                # of a park-and-rise detour.
                self._park_due = time.monotonic() + self._cfg.handover_grace_s
            else:
                self._park_due = None
                if not had:
                    # From parked: rise to the ready stance first.
                    self._begin_stance(self.rest)
        # Recorder file I/O outside the loop lock.
        if source is None:
            self._rec_stop()
        elif self._cfg.record_runs:
            self._rec_start(source.name)
        if self._gyro is not None:
            # Whatever the head did while no mode was listening is not a
            # command: start the fast channel from zero.
            self._gyro.pop_delta()
            self._head_moved_at = 0.0
            self._last_anchor_ts = 0.0
        log.info("arm target source -> %s", source.name if source else "none")

    def _rec_start(self, name: str) -> None:
        with self._rec_lock:
            self._rec_stop_locked()
            self._rec_start_locked(name)

    def _rec_stop(self) -> None:
        with self._rec_lock:
            self._rec_stop_locked()

    def _rec_start_locked(self, name: str) -> None:
        if self._cfg.backend != "feetech":
            return  # diagnostics recordings are for real hardware only
        d = Path("runs/arm")
        d.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        got = self._camera.latest()
        if got is None:
            return
        h, w = got[0].shape[:2]
        self._rec_path = d / f"{name}_{stamp}.mp4"
        # One frame per loop tick: stamp the file with the loop's real rate
        # (or the camera's, before it is known) so playback runs at wall
        # clock instead of the 20 fps guess the first recordings had.
        fps = self._fps if self._fps > 5.0 else float(self._cfg.camera_fps)
        self._rec = cv2.VideoWriter(
            str(self._rec_path), cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 60.0), (w, h)
        )
        self._rec_log = open(d / f"{name}_{stamp}.jsonl", "w")  # noqa: SIM115
        self._rec_t0 = time.monotonic()
        log.info("arm recording -> %s", self._rec_path)

    def _rec_stop_locked(self) -> None:
        if self._rec is not None:
            self._rec.release()
            self._rec = None
            log.info("arm recording saved: %s", self._rec_path)
        if self._rec_log is not None:
            self._rec_log.close()
            self._rec_log = None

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
            self._traj_pan.reset(self._aim.pan)
            self._traj_tilt.reset(self._aim.tilt)
            self._lead_pan.reset()
            self._lead_tilt.reset()
            self._written = None
            self._locked = False
            self._lock_streak = 0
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
        self._traj_pan.reset(self._aim.pan)
        self._traj_tilt.reset(self._aim.tilt)
        self._written = None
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

    @property
    def gyro(self):
        return self._gyro

    @property
    def cones(self) -> tuple[float, float, float, float]:
        """(pan_lo, pan_hi, tilt_lo, tilt_hi) - the aim cone in joint degrees."""
        p, t = self._aim.cfg.pan_limits, self._aim.cfg.tilt_limits
        return (p[0], p[1], t[0], t[1])

    def status(self) -> ArmStatus:
        with self._lock:
            src = self._source
            return ArmStatus(
                enabled=True,
                source=src.name if src else "",
                detail=src.status() if src else "",
                tracking=self._last_target is not None,
                pan=self._aim.pan, tilt=self._aim.tilt, fps=self._fps, error=self._error,
                phase=self._phase(), residual_deg=self._residual_deg,
            )

    def _phase(self) -> str:
        src = self._source
        if src is None or not getattr(src, "uses_head_gyro", False):
            return ""
        now = time.monotonic()
        moving = (
            abs(self._traj_pan.pos - self._aim.pan) > 1.0
            or abs(self._traj_tilt.pos - self._aim.tilt) > 1.0
        )
        if not self._head_still or now - self._head_moved_at < 0.15 or moving:
            return "slewing"
        anchor_ts = getattr(src, "anchor_eye_ts", 0.0)
        if anchor_ts <= self._head_moved_at:
            return "acquiring" if getattr(src, "eye_frames", 0) else "searching"
        if self._last_target is None:
            return "searching"
        return "locked" if self._residual_deg < 1.2 else "acquiring"

    def overlay_jpeg(self) -> bytes | None:
        with self._lock:
            return self._overlay

    # --- loop ---

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="arm-loop", daemon=True)
        self._thread.start()
        if self._cfg.follow_hz > 0:
            self._follow_thread = threading.Thread(
                target=self._follow_run, name="arm-follow", daemon=True
            )
            self._follow_thread.start()

    def _follow_run(self) -> None:
        period = 1.0 / self._cfg.follow_hz
        last = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            with self._lock:
                active = self._source is not None and self._stance_len == 0.0
            if active:
                try:
                    self._follow(now, dt=now - last)
                except Exception:
                    log.exception("arm follower")
            last = now
            time.sleep(max(0.0, period - (time.monotonic() - now)))

    def stop(self) -> None:
        self._stop.set()
        if self._gyro is not None:
            self._gyro.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._follow_thread is not None:
            self._follow_thread.join(timeout=1.0)
        self._rec_stop()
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
            if source is None and self._park_due is not None and time.monotonic() >= self._park_due:
                self._park_due = None
                self._begin_stance(self.sleep)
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
        t_det0 = time.perf_counter()
        if source is not None and fresh:
            target = source.target(frame)
        self._t_detect = (time.perf_counter() - t_det0) * 1000 if fresh else 0.0
        self._last_frame_ts = ts
        self._t_frame_age = (now - ts) * 1000

        t_io0 = time.perf_counter()
        if source is not None:
            self._sample_pose(now)
            if hasattr(source, "arm_settled"):
                source.arm_settled = self._settled()

        self._t_cmd = 0.0
        gyro_driven = (
            source is not None
            and self._gyro is not None
            and getattr(source, "uses_head_gyro", False)
            and self._gyro.alive
        )
        if target is not None and fresh and gyro_driven:
            # Complementary: gyro is the command, vision corrects drift by
            # bleeding a fraction of the residual per tick (smooth, no
            # discrete retargets, no lock/profile switching). While the head
            # is turning - and until an anchor computed from an eye frame
            # taken AFTER the turn arrives - the tracked point still sits on
            # the previous gaze target, so vision stays silent.
            self._last_target_ts = now
            self._pursued = False
        if (
            target is not None
            and fresh
            and gyro_driven
            and getattr(source, "anchor_eye_ts", 0.0) > self._head_moved_at
        ):
            m_pan, m_tilt = self._pose_at(ts - self._cfg.camera_latency_s)
            g_pan, g_tilt = self._aim.preview_from(m_pan, m_tilt, target.x, target.y)
            anchor_ts = getattr(source, "anchor_eye_ts", 0.0)
            if anchor_ts != self._last_anchor_ts:
                # First measurement on a fresh anchor: take the whole residual
                # now - one clean move, not an exponential creep.
                self._last_anchor_ts = anchor_ts
                k, cap = 1.0, self._cfg.vision_snap_cap_deg
            else:
                k = self._cfg.vision_blend if self._head_still else self._cfg.vision_blend_moving
                cap = self._cfg.vision_blend_cap_deg
            lim_p, lim_t = self._aim.cfg.pan_limits, self._aim.cfg.tilt_limits
            self._residual_deg = max(abs(g_pan - self._aim.pan), abs(g_tilt - self._aim.tilt))
            dp = max(-cap, min(cap, k * (g_pan - self._aim.pan)))
            dt_ = max(-cap, min(cap, k * (g_tilt - self._aim.tilt)))
            self._aim.pan = min(max(self._aim.pan + dp, lim_p[0]), lim_p[1])
            self._aim.tilt = min(max(self._aim.tilt + dt_, lim_t[0]), lim_t[1])
            self._set_profile(fine=False)
            self._t_cmd = 1.0
        elif target is not None and fresh and not gyro_driven:
            self._last_target_ts = now
            self._pursued = False
            m_pan, m_tilt = self._pose_at(ts - self._cfg.camera_latency_s)
            if not self._in_lock_zone(target, m_pan, m_tilt):
                tx, ty = self._with_lead(m_pan, m_tilt, target.x, target.y, ts)
                # Absolute goal implied by this measurement. Commit it only
                # when it differs from the current goal by more than the
                # noise floor: one clean slew per real target change, no
                # re-steering on every frame's pairing jitter mid-swing.
                g_pan, g_tilt = self._aim.preview_from(m_pan, m_tilt, tx, ty)
                diff = max(abs(g_pan - self._aim.pan), abs(g_tilt - self._aim.tilt))
                settled = self._settled()
                bar = self._cfg.retarget_deg if settled else self._cfg.retarget_moving_deg
                if diff > bar:
                    self._aim.aim_from(m_pan, m_tilt, tx, ty)
                    self._t_cmd = 1.0
                    # Fine finish: a small correction from rest is flown
                    # gently; a big one (new target) at full profile.
                    self._set_profile(fine=settled and diff <= self._cfg.fine_deg)
        elif target is not None:
            pass  # holding the last decision until the camera refreshes
        if (
            source is not None
            and self._gyro is not None
            and getattr(source, "uses_head_gyro", False)
            and self._stance_len == 0.0
        ):
            dyaw, dpitch = self._gyro.pop_delta()
            dt_tick = max(now - self._last_tick, 1e-3) if self._last_tick else 1 / 30
            rate = max(abs(dyaw), abs(dpitch)) / dt_tick  # deg/s
            self._head_still = rate < self._cfg.head_turn_dps
            if not self._head_still:
                self._head_moved_at = now
                if hasattr(source, "head_moved_at"):
                    source.head_moved_at = now
            dyaw = max(-15.0, min(15.0, dyaw))
            dpitch = max(-15.0, min(15.0, dpitch))
            if abs(dyaw) > 0.02 or abs(dpitch) > 0.02:
                # Feed-forward: the head turned by this much since the last
                # tick; move the goal now. Vision re-anchors absolutely on the
                # next registration, so integration error never accumulates.
                g = self._cfg.imu_gain
                lim_p, lim_t = self._aim.cfg.pan_limits, self._aim.cfg.tilt_limits
                self._aim.pan = min(max(self._aim.pan + g * dyaw, lim_p[0]), lim_p[1])
                self._aim.tilt = min(max(self._aim.tilt + g * dpitch, lim_t[0]), lim_t[1])
                self._set_profile(fine=False)
                self._locked = False
                self._lock_streak = 0
        elif (
            source is not None
            and self._last_target is not None
            and not self._pursued
            and self._cfg.pursue_deg > 0
        ):
            # Just lost it. If it went out through an edge, take one step
            # that way - a crouch drops the person below the camera's field, a side
            # step takes them out of the 60 degree view; one nudge usually
            # brings them back in frame.
            lt = self._last_target
            cfg = self._cfg
            # Which edge did it leave through? The tracked BOX touching an
            # edge is the reliable sign (a crouching person keeps a mid-frame
            # center while the box runs off the bottom); the center itself
            # is the fallback when there is no box.
            box = next((b for b in lt.boxes if b[4]), None)
            sx = sy = 0
            if box is not None:
                bx, by, bw, bh = box[:4]
                if bx <= 0.03:
                    sx = -1
                elif bx + bw >= 0.97:
                    sx = 1
                if by <= 0.03:
                    sy = -1
                elif by + bh >= 0.97:
                    sy = 1
            if sx == 0 and sy == 0:
                dx, dy = lt.x - 0.5, lt.y - 0.5
                sx = (1 if dx > 0 else -1) if abs(dx) > cfg.pursue_edge else 0
                sy = (1 if dy > 0 else -1) if abs(dy) > cfg.pursue_edge else 0
            if sx or sy:
                pan = self._aim.pan + cfg.pan_sign * cfg.pursue_deg * sx
                tilt = self._aim.tilt + cfg.tilt_sign * cfg.pursue_deg * sy
                lp, ltl = self._aim.cfg.pan_limits, self._aim.cfg.tilt_limits
                self._aim.pan = min(max(pan, lp[0]), lp[1])
                self._aim.tilt = min(max(tilt, ltl[0]), ltl[1])
                log.info("arm: target left through an edge - pursuing (%.0f, %.0f)", self._aim.pan, self._aim.tilt)
            self._pursued = True
            self._locked = False
            self._lock_streak = 0
        elif (
            source is not None
            and self._cfg.return_home_s > 0
            and now - self._last_target_ts > self._cfg.return_home_s
        ):
            # Target gone for a while: drift calmly back to the ready center
            # (60 deg/s); _follow below carries the servo. With no source at
            # all the arm is parked (stance glide) and stays put.
            self._aim.toward(
                self.rest[self._cfg.pan_joint], self.rest[self._cfg.tilt_joint], 2.0
            )
            self._locked = False
            self._lock_streak = 0

        if source is not None and self._stance_len == 0.0 and self._follow_thread is None:
            self._follow(now)
        self._t_io = (time.perf_counter() - t_io0) * 1000

        with self._lock:
            self._last_target = target
            if self._last_tick:
                self._fps = 0.9 * self._fps + 0.1 * (1.0 / max(now - self._last_tick, 1e-3))
                self._t_loop = (now - self._last_tick) * 1000
            self._last_tick = now
            self._error = ""
            status = source.status() if source else "idle"
            if target is not None and self._locked:
                status = f"{status}  LOCKED"
            if source is not None and now - self._t_report > 5.0:
                self._t_report = now
                log.info(
                    "arm loop: %.1f Hz  frame_age %.0f ms  detect %.1f ms  serial %.1f ms",
                    self._fps, self._t_frame_age, self._t_detect, self._t_io,
                )
        # Overlay + telemetry (serial health poll, JPEG encode, mp4 write)
        # happen OUTSIDE the lock: status() from the HTTP thread must not
        # wait on them.
        self._refresh_overlay(frame, target, status)
        return target


    def _in_lock_zone(self, target: Target, m_pan: float, m_tilt: float) -> bool:
        """Snap-lock with hysteresis: True while the arm should hold still."""
        cfg = self._cfg
        w, h = target.size if target.size else (0.0, 0.0)
        out_x = min(max(cfg.lock_out_frac_x * w, cfg.lock_out_min), cfg.lock_out_max)
        out_y = min(max(cfg.lock_out_frac_y * h, cfg.lock_out_min), cfg.lock_out_max)
        ex, ey = abs(target.x - 0.5), abs(target.y - 0.5)
        if self._locked:
            if ex > out_x or ey > out_y:
                self._locked = False
                self._lock_streak = 0
            return True
        if ex <= cfg.lock_in and ey <= cfg.lock_in:
            self._lock_streak += 1
        else:
            self._lock_streak = 0
        if self._lock_streak >= cfg.lock_in_frames:
            self._locked = True
            self._set_profile(fine=False)
            # Freeze ON the target: the goal becomes the target's absolute
            # angle as seen from the pose the frame was taken at (full
            # correction, no gain), so a stale far-off desired aim cannot
            # carry the arm past a person it has already centered.
            lim_p, lim_t = self._aim.cfg.pan_limits, self._aim.cfg.tilt_limits
            gp = m_pan + cfg.pan_sign * (target.x - 0.5) * cfg.hfov_deg
            gt = m_tilt + cfg.tilt_sign * (target.y - 0.5) * cfg.vfov_deg
            self._aim.pan = min(max(gp, lim_p[0]), lim_p[1])
            self._aim.tilt = min(max(gt, lim_t[0]), lim_t[1])
            self._traj_pan.reset(self._aim.pan)
            self._traj_tilt.reset(self._aim.tilt)
        return self._locked

    def _with_lead(
        self, m_pan: float, m_tilt: float, tx: float, ty: float, ts: float
    ) -> tuple[float, float]:
        """Shift the target by its estimated motion over the pipeline
        latency, so a moving person is met rather than chased."""
        cfg = self._cfg
        if cfg.lead_s <= 0:
            return tx, ty
        # While the arm itself swings, any frame/pose pairing error shows
        # up as fake target velocity - estimate only from a (nearly) still
        # camera, and forget the estimate otherwise.
        if self._measured is not None and self._prev_measured is not None and (
            abs(self._measured[0] - self._prev_measured[0]) > 0.7
            or abs(self._measured[1] - self._prev_measured[1]) > 0.7
        ):
            self._lead_pan.reset()
            self._lead_tilt.reset()
            return tx, ty
        a_pan = m_pan + cfg.pan_sign * (tx - 0.5) * cfg.hfov_deg
        a_tilt = m_tilt + cfg.tilt_sign * (ty - 0.5) * cfg.vfov_deg
        v_pan = self._lead_pan.update(a_pan, ts)
        v_tilt = self._lead_tilt.update(a_tilt, ts)
        # Cap the lead so a detector glitch cannot fling the aim.
        v_pan = max(-60.0, min(60.0, v_pan))
        v_tilt = max(-60.0, min(60.0, v_tilt))
        tx += cfg.pan_sign * v_pan * cfg.lead_s / cfg.hfov_deg
        ty += cfg.tilt_sign * v_tilt * cfg.lead_s / cfg.vfov_deg
        return tx, ty

    def _set_profile(self, fine: bool) -> None:
        cfg = self._cfg
        v = cfg.fine_v_max if fine else cfg.traj_v_max
        a = cfg.fine_a_max if fine else cfg.traj_a_max
        with self._follow_lock:  # the follower thread may be inside advance()
            for tr in (self._traj_pan, self._traj_tilt):
                tr.v_max, tr.a_max = v, a

    def _follow(self, now: float, dt: float | None = None) -> None:
        """Advance the smooth setpoints toward the desired aim and send them
        to the servos (only when they actually moved)."""
        if dt is None:
            dt = min(max(now - self._last_tick, 0.0), 0.1) if self._last_tick else 0.0
        dt = min(max(dt, 0.0), 0.1)
        with self._follow_lock:
            pan = self._traj_pan.advance(self._aim.pan, dt)
            tilt = self._traj_tilt.advance(self._aim.tilt, dt)
        if self._written is not None and abs(pan - self._written[0]) < 0.05 and abs(
            tilt - self._written[1]
        ) < 0.05:
            return
        self._bus.write_goals({self._cfg.pan_joint: pan, self._cfg.tilt_joint: tilt})
        self._written = (pan, tilt)

    def _sample_pose(self, now: float) -> None:
        try:
            pos = self._bus.read_positions()
        except HardwareError:
            return
        m = (pos[self._cfg.pan_joint], pos[self._cfg.tilt_joint])
        self._prev_measured, self._measured = self._measured, m
        self._pose_hist.append((now, m[0], m[1]))

    def _settled(self) -> bool:
        if self._measured is None or self._prev_measured is None or self._cfg.settle_deg_per_tick <= 0:
            return True
        return (
            abs(self._measured[0] - self._prev_measured[0]) <= self._cfg.settle_deg_per_tick
            and abs(self._measured[1] - self._prev_measured[1]) <= self._cfg.settle_deg_per_tick
        )

    def _pose_at(self, t: float) -> tuple[float, float]:
        """Measured pose closest to time t (falls back to the last command)."""
        if not self._pose_hist:
            return self._aim.pan, self._aim.tilt
        best = min(self._pose_hist, key=lambda h: abs(h[0] - t))
        return best[1], best[2]

    def _telemetry_lines(self, target: Target | None, status: str) -> list[str]:
        """Terminal-style readout for the demo stream: mode, aim, joints,
        servo health (polled ~1 Hz), loop rate."""
        src = self._source
        now = time.monotonic()
        if now - self._health_ts > 1.0:
            self._health_ts = now
            try:
                self._health = self._bus.health()
            except Exception:
                self._health = {}
        mode = "protect" if (src is not None and src.name == "person") else (
            "head-aim" if src is not None else "standby"
        )
        lines = [f"mode: {mode}", f"status: {status[:18]}"]
        if target is not None:
            lines.append(f"target: {target.x:.3f} {target.y:.3f}")
        lines.append(f"az/el: {self._aim.pan:.1f} {self._aim.tilt:.1f}")
        if self._measured is not None:
            lines.append(f"enc: {self._measured[0]:.1f} {self._measured[1]:.1f}")
        h = self._health
        if h:
            volts = [v["volt"] for v in h.values()]
            temps = [v["temp_c"] for v in h.values()]
            lines.append(f"bus: {min(volts):.1f}v {max(temps):.0f}c")
        if self._gyro is not None and getattr(src, "uses_head_gyro", False):
            lines.append(f"imu: {self._gyro.rate_hz:.0f}hz {self._phase()}")
        lines.append(f"loop: {self._fps:.0f}hz {self._t_detect:.0f}ms")
        return lines

    def _refresh_overlay(self, frame: np.ndarray, target: Target | None, status: str) -> None:
        src = self._source
        stale = bool(
            src is not None
            and getattr(src, "uses_head_gyro", False)
            and getattr(src, "anchor_eye_ts", 0.0) <= self._head_moved_at
        )
        overlay = _draw_overlay(
            frame, target, status, stale=stale,
            telemetry=self._telemetry_lines(target, status),
            accent=(0, 40, 255),
        )
        ok, jpg = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            self._overlay = jpg.tobytes()
        with self._rec_lock:
            self._write_rec(overlay, target, status)

    def _write_rec(self, overlay: np.ndarray, target: Target | None, status: str) -> None:
        if self._rec is not None:
            self._rec.write(overlay)
        if self._rec_log is not None:
            self._rec_log.write(
                json.dumps(
                    {
                        "t": round(time.monotonic() - self._rec_t0, 3),
                        "status": status,
                        "target": None if target is None else [round(target.x, 4), round(target.y, 4)],
                        "boxes": [] if target is None else [
                            [round(v, 4) for v in b[:4]] + [b[4]] for b in target.boxes
                        ],
                        "pan": round(self._aim.pan, 2),
                        "tilt": round(self._aim.tilt, 2),
                        "measured": None if self._measured is None else [round(v, 2) for v in self._measured],
                        "gliding": self._stance_len > 0.0,
                        "ms": {
                            "frame_age": round(self._t_frame_age, 1),
                            "detect": round(self._t_detect, 1),
                            "serial": round(self._t_io, 1),
                            "loop": round(self._t_loop, 1),
                        },
                        "cmd": bool(self._t_cmd),
                        "locked": self._locked,
                        "gyro_hz": round(self._gyro.rate_hz, 0) if self._gyro is not None else None,
                        "reg_latency_ms": round(getattr(self._source, "last_reg_latency_ms", 0.0), 1) if self._source else 0.0,
                        "reg_ms": round(getattr(self._source, "last_reg_ms", 0.0), 1) if self._source else 0.0,
                    }
                )
                + "\n"
            )


def _cone(center: float, half_range: float, hard: tuple[float, float]) -> tuple[float, float]:
    lo = max(center - half_range, hard[0])
    hi = min(center + half_range, hard[1])
    return (lo, hi)


def _draw_overlay(
    frame: np.ndarray,
    target: Target | None,
    status: str,
    stale: bool = False,
    telemetry: list[str] | None = None,
    accent: tuple[int, int, int] = (0, 40, 255),
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2
    thin = cv2.LINE_AA
    # Aim reticle: the camera's optical center, i.e. where the arm points.
    cv2.circle(out, (cx, cy), 14, accent, 1, thin)
    cv2.line(out, (cx - 22, cy), (cx - 8, cy), accent, 1, thin)
    cv2.line(out, (cx + 8, cy), (cx + 22, cy), accent, 1, thin)
    cv2.line(out, (cx, cy - 22), (cx, cy - 8), accent, 1, thin)
    cv2.line(out, (cx, cy + 8), (cx, cy + 22), accent, 1, thin)
    if telemetry:
        # Plain readout, top-left, thin: name: value per line, no panel.
        font, fs, lh = cv2.FONT_HERSHEY_SIMPLEX, 0.42, 15
        for i, line in enumerate(telemetry):
            cv2.putText(out, line, (10, 20 + i * lh), font, fs, accent, 1, thin)
    if target is not None:
        for (bx, by, bw, bh, chosen) in target.boxes:
            color = accent if chosen else (110, 110, 110)
            x0, y0 = int(bx * w), int(by * h)
            x1, y1 = int((bx + bw) * w), int((by + bh) * h)
            arm = max(8, min(x1 - x0, y1 - y0) // 5)
            # Game-style corner brackets instead of a full box.
            for (px, py, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
                cv2.line(out, (px, py), (px + sx * arm, py), color, 1, thin)
                cv2.line(out, (px, py), (px, py + sy * arm), color, 1, thin)
            if chosen and target.label:
                cv2.putText(out, target.label, (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, thin)
        if not target.boxes:
            # Point target (gaze): small marker + label, no box.
            tx, ty = int(target.x * w), int(target.y * h)
            if stale:
                cv2.circle(out, (tx, ty), 6, (110, 110, 110), 1, thin)
            else:
                cv2.drawMarker(out, (tx, ty), accent, cv2.MARKER_CROSS, 18, 1, thin)
                if target.label:
                    cv2.putText(out, target.label, (tx + 10, ty - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, accent, 1, thin)
    cv2.putText(out, status, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, accent, 1, thin)
    return out
