"""Joint I/O for the arm, in degrees.

The Feetech implementation talks to STS3215 servos over the half-duplex
serial bus using lerobot's calibration file and degree convention, so an arm
calibrated with lerobot works here without re-calibration:

    degrees = (ticks - mid) * 360 / 4095,  mid = (range_min + range_max) / 2

Homing offsets already live in the servos' EEPROM (lerobot writes them at
calibration time), so raw Present_Position is already offset-corrected.
"""

import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

from lstk_eye.errors import DependencyError, HardwareError

log = logging.getLogger(__name__)

_RESOLUTION = 4096
_MAX_RES = _RESOLUTION - 1

# STS3215 control table (protocol 0), addresses and byte lengths.
_ADDR_TORQUE_ENABLE = 40
_ADDR_ACCELERATION = 41
_ADDR_GOAL_POSITION = 42
_ADDR_PRESENT_POSITION = 56
_ADDR_PRESENT_VOLTAGE = 62
_ADDR_PRESENT_TEMPERATURE = 63
_ADDR_P_COEFFICIENT = 21
_ADDR_D_COEFFICIENT = 22
_ADDR_I_COEFFICIENT = 23


class JointCalibration:
    __slots__ = ("id", "range_min", "range_max")

    def __init__(self, id: int, range_min: int, range_max: int):
        self.id = id
        self.range_min = range_min
        self.range_max = range_max

    @property
    def mid(self) -> float:
        return (self.range_min + self.range_max) / 2

    def to_deg(self, ticks: int) -> float:
        return (ticks - self.mid) * 360.0 / _MAX_RES

    def to_ticks(self, deg: float) -> int:
        ticks = int(round(deg * _MAX_RES / 360.0 + self.mid))
        return min(max(ticks, self.range_min), self.range_max)

    @property
    def min_deg(self) -> float:
        return self.to_deg(self.range_min)

    @property
    def max_deg(self) -> float:
        return self.to_deg(self.range_max)


def load_calibration(path: str | Path) -> dict[str, JointCalibration]:
    raw = json.loads(Path(path).read_text())
    return {
        name: JointCalibration(int(c["id"]), int(c["range_min"]), int(c["range_max"]))
        for name, c in raw.items()
    }


class ArmBus(ABC):
    """Degrees in, degrees out. Implementations own their transport."""

    @property
    @abstractmethod
    def joints(self) -> list[str]: ...

    @abstractmethod
    def limits(self, joint: str) -> tuple[float, float]:
        """Hard travel limits (min_deg, max_deg) from calibration."""
        ...

    @abstractmethod
    def read_positions(self) -> dict[str, float]: ...

    @abstractmethod
    def write_goals(self, goals: dict[str, float]) -> None: ...

    @abstractmethod
    def set_torque(self, enabled: bool) -> None: ...

    def close(self) -> None:  # noqa: B027 - optional hook
        pass


class MockArm(ArmBus):
    """Simulated arm: goals become positions after a first-order lag so
    servo-loop tests see realistic (not instantaneous) convergence."""

    def __init__(
        self,
        joints: dict[str, tuple[float, float]] | None = None,
        start: dict[str, float] | None = None,
        lag: float = 0.0,
    ):
        self._limits = joints or {
            "shoulder_pan": (-110.0, 110.0),
            "shoulder_lift": (-100.0, 100.0),
            "elbow_flex": (-95.0, 95.0),
            "wrist_flex": (-100.0, 100.0),
            "wrist_roll": (-180.0, 180.0),
            "gripper": (0.0, 100.0),
        }
        self._pos = {j: 0.0 for j in self._limits}
        self._pos.update(start or {})
        self._goal = dict(self._pos)
        self.lag = lag  # fraction of the remaining distance NOT covered per read
        self.torque = False
        self.writes: list[dict[str, float]] = []

    @property
    def joints(self) -> list[str]:
        return list(self._limits)

    def limits(self, joint: str) -> tuple[float, float]:
        return self._limits[joint]

    def read_positions(self) -> dict[str, float]:
        for j, g in self._goal.items():
            self._pos[j] = g + (self._pos[j] - g) * self.lag
        return dict(self._pos)

    def write_goals(self, goals: dict[str, float]) -> None:
        for j, v in goals.items():
            lo, hi = self._limits[j]
            self._goal[j] = min(max(v, lo), hi)
        self.writes.append(dict(goals))

    def set_torque(self, enabled: bool) -> None:
        self.torque = enabled


class FeetechArm(ArmBus):
    def __init__(self, port: str, calibration_path: str, baudrate: int = 1_000_000):
        try:
            import scservo_sdk as scs
        except ImportError as e:  # pragma: no cover - import guard
            raise DependencyError(
                "feetech-servo-sdk is not installed (needed for arm.backend=feetech)",
                install_hint='pip install "lstk-eye[arm]"',
            ) from e
        if not port:
            raise HardwareError("arm.port is empty - set the servo bus serial port")
        if not calibration_path:
            raise HardwareError("arm.calibration_path is empty - point it at the lerobot JSON")
        self._scs = scs
        self._cal = load_calibration(calibration_path)
        self._port = scs.PortHandler(port)
        if not self._port.openPort():
            raise HardwareError(f"could not open arm port {port}")
        if not self._port.setBaudRate(baudrate):
            raise HardwareError(f"could not set baudrate {baudrate} on {port}")
        self._ph = scs.PacketHandler(0)
        self._reader = scs.GroupSyncRead(self._port, self._ph, _ADDR_PRESENT_POSITION, 2)
        for c in self._cal.values():
            self._reader.addParam(c.id)
        for name, c in self._cal.items():
            model, res, err = self._ph.ping(self._port, c.id)
            if res != scs.COMM_SUCCESS:
                raise HardwareError(f"servo '{name}' (id {c.id}) does not answer on {port}")
        log.info("arm bus up on %s: %s", port, ", ".join(self._cal))

    @property
    def joints(self) -> list[str]:
        return list(self._cal)

    def limits(self, joint: str) -> tuple[float, float]:
        c = self._cal[joint]
        return (c.min_deg, c.max_deg)

    _RETRIES = 3  # half-duplex bus: a dropped reply now and then is normal
    _io_lock = threading.Lock()  # loop thread reads, follower thread writes

    def read_positions(self) -> dict[str, float]:
        with self._io_lock:
            return self._read_positions()

    def _read_positions(self) -> dict[str, float]:
        last = None
        for _ in range(self._RETRIES):
            res = self._reader.txRxPacket()
            if res == self._scs.COMM_SUCCESS:
                out = {}
                ok = True
                for name, c in self._cal.items():
                    if not self._reader.isAvailable(c.id, _ADDR_PRESENT_POSITION, 2):
                        ok = False
                        last = f"no position from servo '{name}'"
                        break
                    ticks = self._reader.getData(c.id, _ADDR_PRESENT_POSITION, 2)
                    out[name] = c.to_deg(ticks & 0x7FFF)
                if ok:
                    return out
            else:
                last = f"comm result {res}"
            time.sleep(0.005)
        raise HardwareError(f"arm position read failed ({last})")

    def write_goals(self, goals: dict[str, float]) -> None:
        with self._io_lock:
            self._write_goals(goals)

    def _write_goals(self, goals: dict[str, float]) -> None:
        writer = self._scs.GroupSyncWrite(self._port, self._ph, _ADDR_GOAL_POSITION, 2)
        for name, deg in goals.items():
            c = self._cal[name]
            ticks = c.to_ticks(deg)
            writer.addParam(c.id, [self._scs.SCS_LOBYTE(ticks), self._scs.SCS_HIBYTE(ticks)])
        for _ in range(self._RETRIES):
            if writer.txPacket() == self._scs.COMM_SUCCESS:
                return
            time.sleep(0.005)
        raise HardwareError("arm goal write failed")

    def set_torque(self, enabled: bool) -> None:
        for c in self._cal.values():
            self._ph.write1ByteTxRx(self._port, c.id, _ADDR_TORQUE_ENABLE, 1 if enabled else 0)

    def configure(
        self,
        acceleration: int = 254,
        p_coefficient: int = 16,
        d_coefficient: int = 32,
        i_coefficient: int = 0,
        i_joints: tuple[str, ...] = (),
    ) -> None:
        """Servo-side loop tuning. P=16/D=32 are the values lerobot uses for
        the SO-101 follower: a hotter P hunts on a heavy wrist load; D damps
        it. Acceleration is left high - smoothness comes from the trajectory
        generator feeding the goals, not from throttling the servo.

        The integral term (register 23, factory 0) is what removes a P
        controller's steady-state sag under load; measured on this arm the
        tilt joint held 1 deg short of its goal with I=0 and within 0.25 deg
        with I=16, no hunting. Enabled only on the aiming joints."""
        for name, c in self._cal.items():
            self._ph.write1ByteTxRx(self._port, c.id, _ADDR_ACCELERATION, acceleration)
            self._ph.write1ByteTxRx(self._port, c.id, _ADDR_P_COEFFICIENT, p_coefficient)
            self._ph.write1ByteTxRx(self._port, c.id, _ADDR_D_COEFFICIENT, d_coefficient)
            self._ph.write1ByteTxRx(
                self._port, c.id, _ADDR_I_COEFFICIENT, i_coefficient if name in i_joints else 0
            )

    def health(self) -> dict[str, dict[str, float]]:
        out = {}
        with self._io_lock:  # shares the port with the follower thread
            for name, c in self._cal.items():
                v, _, _ = self._ph.read1ByteTxRx(self._port, c.id, _ADDR_PRESENT_VOLTAGE)
                t, _, _ = self._ph.read1ByteTxRx(self._port, c.id, _ADDR_PRESENT_TEMPERATURE)
                out[name] = {"volt": v / 10.0, "temp_c": float(t)}
        return out

    def close(self) -> None:
        try:
            self._port.closePort()
        except Exception:  # pragma: no cover
            log.debug("arm port close failed", exc_info=True)


def glide(bus: ArmBus, goal: dict[str, float], seconds: float = 2.0, hz: float = 30.0) -> None:
    """Smoothstep interpolation from the current pose to ``goal`` - the
    non-loop way to move between stances (CLI, shutdown)."""
    start = bus.read_positions()
    if all(abs(start.get(j, g) - g) <= 0.5 for j, g in goal.items()):
        return
    steps = max(int(seconds * hz), 1)
    for i in range(1, steps + 1):
        k = i / steps
        e = k * k * (3 - 2 * k)
        bus.write_goals({j: start.get(j, g) + (g - start.get(j, g)) * e for j, g in goal.items()})
        time.sleep(1.0 / hz)


def wait_settled(bus: ArmBus, goals: dict[str, float], tol_deg: float = 1.5, timeout_s: float = 3.0) -> bool:
    """Block until every goal joint is within tol of its goal (or timeout)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        pos = bus.read_positions()
        if all(abs(pos[j] - g) <= tol_deg for j, g in goals.items()):
            return True
        time.sleep(0.05)
    return False
