"""The arm camera as a latest-frame source.

A capture thread keeps only the newest frame: the aim loop must never work
on a queue of stale images. ``MockCamera`` is the same surface for tests
and the simulated arm - push frames in, the loop reads them out.
"""

import logging
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

from lstk_eye.errors import HardwareError

log = logging.getLogger(__name__)


class FrameSource(ABC):
    @abstractmethod
    def latest(self) -> tuple[np.ndarray, float] | None:
        """Newest BGR frame and its monotonic timestamp, or None before the
        first frame."""
        ...

    def close(self) -> None:  # noqa: B027 - optional hook
        pass


class MockCamera(FrameSource):
    def __init__(self, frame: np.ndarray | None = None):
        self._frame = frame
        self._ts = time.monotonic() if frame is not None else 0.0
        self._lock = threading.Lock()

    def push(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self._ts = time.monotonic()

    def latest(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            if self._frame is None:
                return None
            return self._frame, self._ts


class Cv2Camera(FrameSource):
    def __init__(
        self, index: int, width: int = 640, height: int = 480, fps: int = 30, name: str = ""
    ):
        import cv2

        if name:
            # USB re-plugs reshuffle AVFoundation indices; the device name is
            # stable. Fall back to the configured index if the name is not
            # found or the resolved device will not open.
            resolved = resolve_camera_index(name)
            if resolved is not None and resolved != index:
                probe = cv2.VideoCapture(resolved)
                if probe.isOpened():
                    probe.release()
                    log.info("arm camera '%s' resolved to index %d (config had %d)", name, resolved, index)
                    index = resolved
                else:
                    probe.release()
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise HardwareError(
                f"arm camera {index} could not be opened (check the index and macOS camera permission)"
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._fps_actual = self._cap.get(cv2.CAP_PROP_FPS)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._cap.release()
            raise HardwareError(f"arm camera {index} opened but delivers no frames")
        self._frame = frame
        self._ts = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.frames = 0
        self._thread = threading.Thread(target=self._run, name="arm-camera", daemon=True)
        self._thread.start()
        log.info(
            "arm camera %d up: %dx%d @ %.0f fps (requested %d)",
            index, frame.shape[1], frame.shape[0], self._fps_actual, fps,
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ok, frame = self._cap.read()
            except Exception:  # a driver hiccup must not end the capture thread
                log.exception("arm camera read failed")
                time.sleep(0.05)
                continue
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            with self._lock:
                self._frame = frame
                self._ts = time.monotonic()
                self.frames += 1

    def latest(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            return self._frame, self._ts

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._cap.release()


def list_cameras() -> list[tuple[int, str]]:
    """(index, name) of the video devices in the order OpenCV/AVFoundation
    enumerates them (macOS). Empty when ffmpeg is unavailable."""
    import re
    import subprocess

    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=10,
        ).stderr
    except (OSError, subprocess.SubprocessError):
        return []
    cams: list[tuple[int, str]] = []
    in_video = False
    for line in out.splitlines():
        if "AVFoundation video devices" in line:
            in_video = True
            continue
        if "AVFoundation audio devices" in line:
            break
        if in_video:
            m = re.search(r"\[(\d+)\]\s+(.+)$", line)
            if m:
                cams.append((int(m.group(1)), m.group(2).strip()))
    return cams


def resolve_camera_index(name: str) -> int | None:
    """Index of the camera whose name contains ``name`` (case-insensitive).
    Device order changes when USB is re-plugged; the name does not."""
    needle = name.lower()
    for idx, cam_name in list_cameras():
        if needle in cam_name.lower():
            return idx
    return None
