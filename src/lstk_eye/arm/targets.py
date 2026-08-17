"""Target sources: given the arm camera frame, where should the arm aim?

Each mode installs one source into the arm service; the service's loop
calls ``target(frame)`` every iteration and servoes toward the answer.
Sources are the plugin seam for new behaviors - a friend/foe sentry is a
source that classifies faces and returns the stranger, nothing else in the
arm stack changes.
"""

import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from lstk_eye.arm.detect import Detection, PersonDetector
from lstk_eye.arm.gaze import PointTracker


@dataclass(frozen=True)
class Target:
    x: float  # normalized in the arm frame
    y: float
    label: str = ""
    # For overlays: boxes (normalized x, y, w, h) with a flag whether each is
    # the one being tracked.
    boxes: tuple[tuple[float, float, float, float, bool], ...] = field(default_factory=tuple)
    # Normalized (w, h) of the tracked object - sizes the lock zone.
    size: tuple[float, float] | None = None


class TargetSource(ABC):
    name: str = "target"

    @abstractmethod
    def target(self, frame_bgr: np.ndarray) -> Target | None: ...

    def status(self) -> str:
        """One short line for the HUD."""
        return ""


def _iou(a: Detection, b: Detection) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


class PersonTargetSource(TargetSource):
    """Aim at a person. Lock-on policy: keep following the tracked id while
    it is visible; otherwise pick the largest (nearest) person. The aim point
    is the box center - mid-body, per the brief."""

    name = "person"

    def __init__(
        self,
        detector: PersonDetector,
        hold_s: float = 1.5,
        smooth: float = 0.7,
        min_area: float = 0.01,
    ):
        self._det = detector
        self._locked_id: int | None = None
        self._last: Target | None = None
        self._last_box: Detection | None = None
        self._min_area = min_area  # boxes below this fraction of frame are noise
        self._last_seen = 0.0
        self._hold_s = hold_s
        # EMA on the aim point: detector box jitter must not reach the servo.
        self._smooth = smooth
        self._ema: tuple[float, float] | None = None
        self.count = 0

    def target(self, frame_bgr: np.ndarray) -> Target | None:
        dets = [d for d in self._det.detect(frame_bgr) if d.area >= self._min_area]
        self.count = len(dets)
        now = time.monotonic()
        holding = self._last is not None and now - self._last_seen < self._hold_s
        chosen: Detection | None = None
        if self._locked_id is not None:
            chosen = next((d for d in dets if d.track_id == self._locked_id), None)
        if chosen is None and self._last_box is not None:
            # The tracker re-issued the id (it does after a blink): the box
            # overlapping the last one is still the same person.
            best = max(dets, key=lambda d: _iou(d, self._last_box), default=None)
            if best is not None and _iou(best, self._last_box) > 0.3:
                chosen = best
                self._locked_id = best.track_id
        if chosen is None and holding:
            # Our person dropped out for a moment. Do NOT jump to whoever
            # else is in frame (a jacket on a chair, a passer-by): hold the
            # last aim until the hold expires.
            return self._last
        if chosen is None:
            if not dets:
                self._locked_id = None
                self._ema = None
                self._last_box = None
                return None
            chosen = max(dets, key=lambda d: d.area)
            self._locked_id = chosen.track_id
            self._ema = None  # a new person is a new aim, not a blend of two
        self._last_box = chosen
        cx, cy = chosen.center
        if self._ema is not None:
            a = self._smooth
            cx, cy = a * cx + (1 - a) * self._ema[0], a * cy + (1 - a) * self._ema[1]
        self._ema = (cx, cy)
        boxes = tuple((d.x, d.y, d.w, d.h, d is chosen) for d in dets)
        self._last = Target(x=cx, y=cy, label="person", boxes=boxes, size=(chosen.w, chosen.h))
        self._last_seen = now
        return self._last

    def status(self) -> str:
        if self.count == 0:
            # Still holding the last target through a detector dropout: say
            # so instead of flickering "no one" five times a second.
            if self._last is not None and time.monotonic() - self._last_seen < self._hold_s:
                return "holding"
            return "no one"
        return "1 person" if self.count == 1 else f"{self.count} people"


def _wmedian(vals: list[float], weights: list[float]) -> float:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    total = sum(weights)
    acc = 0.0
    for i in order:
        acc += weights[i]
        if acc >= total / 2:
            return vals[i]
    return vals[order[-1]]


class GazeTargetSource(TargetSource):
    """Aim where the wearer looks: the glasses' latest frame is matched into
    the arm frame and the calibrated display center is carried across.

    Two rates, decoupled: registration (SIFT or LightGlue, tens of ms) runs
    in its own worker whenever a new eye frame arrives while the arm is
    settled; the arm loop tracks the registered point with Lucas-Kanade on
    every frame (<1 ms). A registration result refers to the arm frame it
    was computed on, which is a few frames old by the time it lands - so
    the tracker is re-seeded on that stored frame and replayed through the
    frames since ("catch-up"), and the aim never sees a stale anchor.
    """

    name = "gaze"
    uses_head_gyro = True  # head rotation is feed-forward for this source

    def __init__(
        self,
        matcher,
        gaze_xy: tuple[float, float],
        stale_s: float = 1.5,
        tracker: PointTracker | None = None,
        min_local_support: int = 2,
        jump_frac: float = 0.2,
        async_registration: bool = True,
        history: int = 12,
        jump_votes: int = 1,
        eye_features_async: bool = True,
    ):
        self._matcher = matcher
        self._gaze = gaze_xy
        self._lock = threading.Lock()
        self._eye_ts = 0.0
        self._stale_s = stale_s
        self.last_inliers = 0
        self.eye_frames = 0
        self._tracker = tracker or PointTracker()
        self._eye_version = 0
        self._registered_version = -1
        self.mode = "idle"  # idle | registered | tracking - for status/telemetry
        self.last_ms = 0.0
        self.last_reg_ms = 0.0
        self._min_local = min_local_support
        self._jump = jump_frac
        self._jump_votes = jump_votes
        self._pending: tuple[float, float] | None = None
        self.last_reg_latency_ms = 0.0  # eye frame arrival -> anchor applied
        # Capture time (monotonic) of the eye frame behind the current anchor:
        # lets the owner ignore anchors that predate the last head turn.
        self.anchor_eye_ts = 0.0
        self._eye_ts_by_version: dict[int, float] = {}
        # Set by the owner: monotonic time of the last head turn. Votes for
        # the anchor are collected per turn.
        self.head_moved_at = 0.0
        self._votes: list[tuple[float, float, float]] = []
        self._votes_turn_ts = -1.0
        self._best_rejected = None
        self._patience_s = 1.5
        self._eye_features_async = eye_features_async and async_registration
        self._eye_pending: np.ndarray | None = None  # raw eye frame awaiting features
        # Set by the owner (arm service): False while the arm is moving -
        # a blurred, mid-swing frame is not worth registering against.
        self.arm_settled = True
        self._arm_sharp_ref = 0.0
        self.reg_sharp_ratio = 0.25
        # Frame history for catch-up: (frame_id, gray).
        self._hist: deque[tuple[int, np.ndarray]] = deque(maxlen=history)
        self._frame_id = 0
        # Registration worker.
        self._async = async_registration
        self._req: tuple[int, np.ndarray, int] | None = None  # frame_id, bgr, eye_version
        self._res: tuple[int, int, object] | None = None  # frame_id, eye_version, GazeMatch|None
        self._reg_busy = False
        self._reg_stop = threading.Event()
        self._reg_wake = threading.Condition(self._lock)
        self._reg_thread: threading.Thread | None = None
        if self._async:
            self._reg_thread = threading.Thread(target=self._reg_loop, name="gaze-reg", daemon=True)
            self._reg_thread.start()

    def close(self) -> None:
        self._reg_stop.set()
        with self._lock:
            self._reg_wake.notify_all()

    def set_eye_frame(self, gray: np.ndarray) -> None:
        """Called from the HTTP thread on every preview. Returns at once: the
        feature extraction runs in the registration worker so the device
        gets its response (and starts the next capture) ~25 ms sooner."""
        if self._eye_features_async:
            with self._lock:
                self._eye_pending = (gray, time.monotonic())  # newest wins
                self._reg_wake.notify_all()
            return
        self._ingest_eye(gray)

    def _ingest_eye(self, gray: np.ndarray, captured_at: float | None = None) -> None:
        if self._matcher.set_eye_frame(gray):
            with self._lock:
                self._eye_ts = time.monotonic()
                self.eye_frames += 1
                self._eye_version += 1
                self._eye_ts_by_version[self._eye_version] = captured_at or self._eye_ts
                if len(self._eye_ts_by_version) > 32:
                    for k in sorted(self._eye_ts_by_version)[:-32]:
                        del self._eye_ts_by_version[k]
                self._reg_wake.notify_all()

    # --- registration worker -----------------------------------------------

    def _reg_loop(self) -> None:
        while not self._reg_stop.is_set():
            with self._lock:
                while self._req is None and self._eye_pending is None and not self._reg_stop.is_set():
                    self._reg_wake.wait(timeout=0.5)
                if self._reg_stop.is_set():
                    return
                eye = self._eye_pending
                self._eye_pending = None
            if eye is not None:
                self._ingest_eye(eye[0], eye[1])  # extraction outside the HTTP path
                continue
            with self._lock:
                if self._req is None:
                    continue
                fid, bgr, ver = self._req
                self._req = None
                self._reg_busy = True
            t0 = time.perf_counter()
            try:
                m = self._matcher.locate(bgr, self._gaze)
            except Exception:  # a matcher hiccup must not kill the worker
                m = None
            self.last_reg_ms = (time.perf_counter() - t0) * 1000
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
            self._debug_dump(gray, m)
            with self._lock:
                self._res = (fid, ver, m)
                self._reg_busy = False

    def _register_sync(self, fid: int, bgr: np.ndarray, ver: int) -> None:
        t0 = time.perf_counter()
        m = self._matcher.locate(bgr, self._gaze)
        self.last_reg_ms = (time.perf_counter() - t0) * 1000
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        self._debug_dump(gray, m)
        self._res = (fid, ver, m)

    # --- per-frame -----------------------------------------------------------

    def target(self, frame_bgr: np.ndarray) -> Target | None:
        t0 = time.perf_counter()
        try:
            return self._target(frame_bgr)
        finally:
            self.last_ms = (time.perf_counter() - t0) * 1000

    def _target(self, frame_bgr: np.ndarray) -> Target | None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        h, w = gray.shape[:2]
        with self._lock:
            self._frame_id += 1
            fid = self._frame_id
            self._hist.append((fid, gray))
            if not self._matcher.has_eye_frame:
                self.last_inliers = 0
                self.mode = "idle"
                return None
            if time.monotonic() - self._eye_ts > self._stale_s:
                # The glasses stopped streaming (session ended, WiFi hiccup):
                # hold rather than chase a frozen picture.
                self.last_inliers = 0
                self.mode = "idle"
                return None
            # Kick a registration when a new eye frame is waiting, the arm
            # is settled (or nothing is tracked yet), and none is in flight.
            want = self._eye_version != self._registered_version
            if want and not self._reg_busy and self._req is None and self._sharp_enough(gray):
                self._registered_version = self._eye_version  # claimed; a failure re-arms below
                if self._async:
                    self._req = (fid, frame_bgr.copy(), self._eye_version)
                    self._reg_wake.notify_all()
                else:
                    self._register_sync(fid, frame_bgr, self._eye_version)
            # Apply a finished registration: seed on its frame, replay since.
            res = self._res
            self._res = None
        if res is not None:
            self._apply_registration(*res, w, h)
        # Track on the current frame.
        p = self._tracker.update(gray) if self._tracker.alive else None
        if p is None:
            self.mode = "registered" if self._tracker.alive else "idle"
            if not self._tracker.alive:
                # Nothing to track: re-arm registration on the next eye frame
                # (or right away if one is already newer).
                return None
            return None
        self.mode = "tracking"
        return Target(x=p[0] / w, y=p[1] / h, label="gaze")

    def _sharp_enough(self, gray: np.ndarray) -> bool:
        """A mid-swing arm frame is smeared; register only on frames as sharp
        as the arm produces when it is (nearly) still. Replaces gating on the
        arm being settled, so a new gaze can supersede an in-flight one."""
        # Cheap proxy on a downscaled frame.
        small = gray[::4, ::4]
        sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
        self._arm_sharp_ref = max(self._arm_sharp_ref * 0.995, sharp)
        # Loose on purpose: the learned matcher copes with moderate motion
        # blur, and the frame-history catch-up handles the arm still moving
        # - waiting for a razor-sharp frame costs the whole arm settle time.
        return sharp >= self.reg_sharp_ratio * self._arm_sharp_ref

    def _apply_registration(self, fid: int, ver: int, m, w: int, h: int) -> None:
        if m is None:
            with self._lock:
                if self._registered_version == ver:
                    self._registered_version = ver - 1
            return
        if m.local_support < self._min_local:
            # Matched only on surroundings (wall parallax): not a vote - but
            # remember the best such registration. A smooth target (white
            # paper on a white cover) may never yield local support; after a
            # patience window it is better to anchor on the surroundings
            # than to leave the arm on the gyro alone.
            eye_ts = self._eye_ts_by_version.get(ver, self._eye_ts)
            if eye_ts > self.head_moved_at and (
                self._best_rejected is None or m.local_support >= self._best_rejected[1].local_support
            ):
                self._best_rejected = (eye_ts, m, fid, ver)
            now = time.monotonic()
            no_anchor_yet = self._votes_turn_ts != self.head_moved_at or not self._votes
            if not (no_anchor_yet and now - self.head_moved_at > self._patience_s):
                with self._lock:
                    if self._registered_version == ver:
                        self._registered_version = ver - 1
                return
            # Patience expired with nothing better: promote the best rejected.
            eye_ts, m, fid, ver = self._best_rejected
            self._best_rejected = None
        # Robust anchor: every registration since the last head turn votes,
        # weighted by how well the gaze point itself was matched (local
        # support). The anchor is the weighted median of the votes: the
        # first registration gives an anchor at once (no waiting for a
        # "perfect" one), wall-only registrations cannot drag it, and no
        # partial blending - a head turn clears the votes and starts over.
        eye_ts = self._eye_ts_by_version.get(ver, self._eye_ts)
        if eye_ts <= self.head_moved_at:
            # Computed from a frame taken before/during the turn: not a
            # vote for the new gaze.
            with self._lock:
                if self._registered_version == ver:
                    self._registered_version = ver - 1
            return
        if self._votes_turn_ts != self.head_moved_at:
            self._votes = []
            self._votes_turn_ts = self.head_moved_at
            self._best_rejected = None
        weight = 1.0 + float(m.local_support) ** 2
        self._votes.append((m.x, m.y, weight))
        self._votes = self._votes[-12:]
        m = m.__class__(
            x=_wmedian([v[0] for v in self._votes], [v[2] for v in self._votes]),
            y=_wmedian([v[1] for v in self._votes], [v[2] for v in self._votes]),
            inliers=m.inliers, local_support=m.local_support,
        )
        if self._jump_votes > 1 and self._tracker.alive and self._tracker.point is not None:
            # Optional (SIFT-era) guard: a big jump needs agreeing
            # registrations in a row. Off by default with LightGlue - it
            # cost a full eye-frame cycle on every deliberate head turn.
            tx, ty = self._tracker.point
            far = abs(m.x - tx / w) > self._jump or abs(m.y - ty / h) > self._jump
            if far:
                if self._pending is None or abs(self._pending[0] - m.x) > 0.1 or abs(self._pending[1] - m.y) > 0.1:
                    self._pending = (m.x, m.y)
                    return
                self._pending = None
            else:
                self._pending = None
        self.last_inliers = m.inliers
        self.last_reg_latency_ms = (time.monotonic() - self._eye_ts) * 1000
        self.anchor_eye_ts = self._eye_ts_by_version.get(ver, self._eye_ts)
        # Seed the tracker on the frame the registration was computed on,
        # then replay Lucas-Kanade through every frame captured since.
        with self._lock:
            frames = list(self._hist)
        seed = next((g for f, g in frames if f == fid), None)
        if seed is None:
            # Frame fell out of history (registration took too long): seed
            # on the newest frame - a small anchor error beats no anchor.
            seed = frames[-1][1] if frames else None
            fid = frames[-1][0] if frames else fid
        if seed is None:
            return
        if not self._tracker.reset(seed, (m.x * seed.shape[1], m.y * seed.shape[0])):
            return
        for f, g in frames:
            if f > fid:
                if self._tracker.update(g) is None:
                    break
        self.mode = "registered"

    def status(self) -> str:
        if self.eye_frames == 0:
            return "waiting eye"
        return "locked" if self.last_inliers else "searching"

    # Diagnostics: every registration attempt (eye frame, arm frame, result)
    # goes to runs/gaze while the source is alive - registration quality is
    # only debuggable with the two pictures side by side.
    _dump_dir: str | None = "runs/gaze"
    _dumped = 0
    _DUMP_MAX = 300

    def _debug_dump(self, arm_gray: np.ndarray, m) -> None:
        if self._dump_dir is None or self._dumped >= self._DUMP_MAX:
            return
        eye = self._matcher.eye_gray
        if eye is None:
            return
        try:
            from pathlib import Path

            d = Path(self._dump_dir)
            d.mkdir(parents=True, exist_ok=True)
            self._dumped += 1
            stamp = time.strftime("%H%M%S")
            h = arm_gray.shape[0]
            eye_r = cv2.resize(eye, (int(eye.shape[1] * h / eye.shape[0]), h))
            canvas = np.hstack([cv2.cvtColor(eye_r, cv2.COLOR_GRAY2BGR), cv2.cvtColor(arm_gray, cv2.COLOR_GRAY2BGR)])
            gx, gy = int(self._gaze[0] * eye_r.shape[1]), int(self._gaze[1] * h)
            cv2.drawMarker(canvas, (gx, gy), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
            if m is not None:
                px, py = int(eye_r.shape[1] + m.x * arm_gray.shape[1]), int(m.y * h)
                cv2.drawMarker(canvas, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.putText(canvas, f"inliers {m.inliers} local {m.local_support}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(canvas, "NO MATCH", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imwrite(str(d / f"reg_{stamp}_{self._dumped:03d}.jpg"), canvas)
        except Exception:
            pass
