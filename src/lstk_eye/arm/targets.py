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
from dataclasses import dataclass, field

import cv2
import numpy as np

from lstk_eye.arm.detect import Detection, PersonDetector
from lstk_eye.arm.gaze import GazeMatcher, PointTracker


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


class GazeTargetSource(TargetSource):
    """Aim where the wearer looks: the glasses' latest frame is matched into
    the arm frame and the calibrated display center is carried across."""

    name = "gaze"

    def __init__(
        self,
        matcher: GazeMatcher,
        gaze_xy: tuple[float, float],
        stale_s: float = 1.5,
        tracker: PointTracker | None = None,
    ):
        self._matcher = matcher
        self._gaze = gaze_xy
        self._lock = threading.Lock()
        self._eye_ts = 0.0
        self._stale_s = stale_s
        self.last_inliers = 0
        self.eye_frames = 0
        # Two rates: SIFT registration whenever a NEW eye frame arrives
        # (a few Hz over WiFi), Lucas-Kanade tracking of the registered
        # point on every arm frame in between (camera rate, milliseconds).
        self._tracker = tracker or PointTracker()
        self._eye_version = 0
        self._registered_version = -1
        self.mode = "idle"  # idle | registered | tracking - for status/telemetry
        self.last_ms = 0.0

    def set_eye_frame(self, gray: np.ndarray) -> None:
        with self._lock:
            if self._matcher.set_eye_frame(gray):
                self._eye_ts = time.monotonic()
                self.eye_frames += 1
                self._eye_version += 1

    def target(self, frame_bgr: np.ndarray) -> Target | None:
        t0 = time.perf_counter()
        try:
            return self._target(frame_bgr)
        finally:
            self.last_ms = (time.perf_counter() - t0) * 1000

    def _target(self, frame_bgr: np.ndarray) -> Target | None:
        with self._lock:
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
            need_register = self._eye_version != self._registered_version or not self._tracker.alive
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
            h, w = gray.shape[:2]
            if need_register:
                m = self._matcher.locate(frame_bgr, self._gaze)
                if m is None:
                    # Registration failed on this frame: keep tracking the
                    # previous anchor if we still have one.
                    if self._tracker.alive:
                        p = self._tracker.update(gray)
                        if p is not None:
                            self.mode = "tracking"
                            return Target(x=p[0] / w, y=p[1] / h, label="gaze")
                    self.last_inliers = 0
                    self.mode = "idle"
                    return None
                self.last_inliers = m.inliers
                self._registered_version = self._eye_version
                self._tracker.reset(gray, (m.x * w, m.y * h))
                self.mode = "registered"
                return Target(x=m.x, y=m.y, label="gaze")
            p = self._tracker.update(gray)
        if p is None:
            # Lost the local track; next tick re-registers.
            self.mode = "registered"
            return None
        self.mode = "tracking"
        return Target(x=p[0] / w, y=p[1] / h, label="gaze")

    def status(self) -> str:
        if self.eye_frames == 0:
            return "waiting eye"
        return "locked" if self.last_inliers else "searching"
