"""Head-motion fast channel: gyro datagrams from the glasses (MPU6050).

The glasses send "G seq ms gx gy gz ax ay az" (deg/s, g) at ~100 Hz over
UDP. Vision registration is exact but slow (a few Hz, ~80 ms); the gyro is
noisy in absolute terms but instant. Head-aim uses the gyro as
feed-forward: every head rotation moves the arm goal at once, and the next
registration re-anchors absolutely, so gyro drift never accumulates.

Axis mapping is a config string per axis ("x", "-y", ...) because the
sensor's mounting on the temple decides which body axis is head yaw.
Bias is learned from samples with (nearly) no rotation and refreshed
continuously; the first second after start is bias-only.
"""

import logging
import math
import socket
import threading
import time
from dataclasses import dataclass

log = logging.getLogger(__name__)

_AXES = {"x": 0, "y": 1, "z": 2}


def _axis(spec: str) -> tuple[int, float]:
    spec = spec.strip().lower()
    sign = -1.0 if spec.startswith("-") else 1.0
    return _AXES[spec.lstrip("+-")], sign


@dataclass
class ImuSample:
    seq: int
    t_ms: int
    gyro: tuple[float, float, float]
    accel: tuple[float, float, float]


class HeadGyro:
    """UDP listener + integrator. ``pop_delta()`` returns the head rotation
    (yaw, pitch, degrees) accumulated since the previous call."""

    def __init__(
        self,
        port: int = 8322,
        yaw_axis: str = "z",
        pitch_axis: str = "y",
        still_dps: float = 1.5,
        bias_warmup_s: float = 1.0,
        stale_s: float = 0.5,
    ):
        self._port = port
        self._yaw = _axis(yaw_axis)
        self._pitch = _axis(pitch_axis)
        self._still = still_dps
        self._warmup = bias_warmup_s
        self._stale_s = stale_s
        self._lock = threading.Lock()
        self._bias = [0.0, 0.0, 0.0]
        self._bias_n = 0
        self._warm_buf: list[list[float]] = []
        self._acc_yaw = 0.0
        self._acc_pitch = 0.0
        self._last_t_ms: int | None = None
        self._last_rx = 0.0
        self._t0 = time.monotonic()
        self.samples = 0
        self.rate_hz = 0.0
        self.last_gyro = (0.0, 0.0, 0.0)
        self.last_accel = (0.0, 0.0, 0.0)
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    # --- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("0.0.0.0", self._port))
        self._sock.settimeout(0.5)
        self._thread = threading.Thread(target=self._loop, name="head-gyro", daemon=True)
        self._thread.start()
        log.info("head gyro listening on udp/%d", self._port)

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass

    def _loop(self) -> None:
        assert self._sock is not None
        rate_win: list[float] = []
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(256)
            except TimeoutError:
                continue
            except OSError:
                return
            s = parse_datagram(data)
            if s is None:
                continue
            now = time.monotonic()
            rate_win.append(now)
            rate_win[:] = [t for t in rate_win if now - t < 1.0]
            self.rate_hz = float(len(rate_win))
            self.feed(s, now)

    # --- integration ------------------------------------------------------------

    def feed(self, s: ImuSample, now: float | None = None) -> None:
        """Integrate one sample (also the test entry point)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            self.samples += 1
            self.last_gyro = s.gyro
            self.last_accel = s.accel
            self._last_rx = now
            dt = 0.0
            if self._last_t_ms is not None:
                dt = max(0.0, min((s.t_ms - self._last_t_ms) / 1000.0, 0.1))
            self._last_t_ms = s.t_ms
            g = list(s.gyro)
            # Bias: robust warm-up (median of the first samples - immune to a
            # head that moves while the server starts), then a slow follow on
            # still samples so temperature drift is tracked without eating
            # real motion.
            warm = self._bias_n < 100
            if warm:
                self._warm_buf.append(g)
                self._bias_n += 1
                if self._bias_n == 100:
                    for i in range(3):
                        vals = sorted(v[i] for v in self._warm_buf)
                        self._bias[i] = vals[len(vals) // 2]
                    self._warm_buf.clear()
                return
            mag = max(abs(g[i] - self._bias[i]) for i in range(3))
            if mag < self._still:
                for i in range(3):
                    self._bias[i] += 0.005 * (g[i] - self._bias[i])
            if dt == 0.0:
                return
            corr = [g[i] - self._bias[i] for i in range(3)]
            (yi, ys), (pi, ps) = self._yaw, self._pitch
            self._acc_yaw += ys * corr[yi] * dt
            self._acc_pitch += ps * corr[pi] * dt

    def pop_delta(self) -> tuple[float, float]:
        """(dyaw, dpitch) in degrees since the last call. (0, 0) when the
        stream is stale (glasses off / WiFi gap)."""
        with self._lock:
            if time.monotonic() - self._last_rx > self._stale_s:
                self._acc_yaw = self._acc_pitch = 0.0
                return 0.0, 0.0
            d = (self._acc_yaw, self._acc_pitch)
            self._acc_yaw = self._acc_pitch = 0.0
            return d

    @property
    def alive(self) -> bool:
        return time.monotonic() - self._last_rx < self._stale_s

    @property
    def bias(self) -> tuple[float, float, float]:
        return tuple(self._bias)  # type: ignore[return-value]


def parse_datagram(data: bytes) -> ImuSample | None:
    try:
        parts = data.decode("ascii", "ignore").split()
        if len(parts) < 9 or parts[0] != "G":
            return None
        seq, t_ms = int(parts[1]), int(parts[2])
        vals = [float(v) for v in parts[3:9]]
        if not all(math.isfinite(v) for v in vals):
            return None  # one 'nan' would poison the integrator for good
    except (ValueError, IndexError):
        return None
    return ImuSample(seq=seq, t_ms=t_ms, gyro=(vals[0], vals[1], vals[2]), accel=(vals[3], vals[4], vals[5]))
