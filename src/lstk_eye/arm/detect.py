"""Person detection for the arm camera.

YOLO (ultralytics, already a dependency of the FastSAM segmenter) at nano
size runs 20-40 ms per 480 px frame on Apple silicon - fast enough for the
30 Hz aim loop and far more solid than OpenCV's HOG detector. Only class 0
(person) is requested; the model handles the rest.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    """Normalized box (x, y, w, h) in 0..1 with detector confidence."""

    x: float
    y: float
    w: float
    h: float
    conf: float
    track_id: int | None = None
    # Preferred aim point (normalized) when the detector knows body layout
    # (torso center from pose keypoints); None = box center.
    aim: tuple[float, float] | None = None

    @property
    def center(self) -> tuple[float, float]:
        return self.aim if self.aim is not None else (self.x + self.w / 2, self.y + self.h / 2)

    @property
    def area(self) -> float:
        return self.w * self.h


class PersonDetector(ABC):
    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]: ...


class MockPersonDetector(PersonDetector):
    """Returns whatever the test set; ``script`` pops one list per call."""

    def __init__(self, detections: list[Detection] | None = None):
        self.detections = detections or []
        self.script: list[list[Detection]] = []
        self.calls = 0

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        self.calls += 1
        if self.script:
            return self.script.pop(0)
        return list(self.detections)


# COCO keypoint indices used to decide "this is a person, not a coat":
# nose, eyes, shoulders, hips. A jacket on a hook or a plaid on a chair
# gets a person-shaped box from a plain detector but no confident face or
# hip keypoints from a pose model.
_KP_FACE_TORSO = (0, 1, 2, 5, 6, 11, 12)
_KP_SHOULDERS = (5, 6)
_KP_HIPS = (11, 12)


class YoloPersonDetector(PersonDetector):
    """YOLO person detection with ByteTrack ids. With a *-pose model, boxes
    without enough confident keypoints are rejected and the aim point is the
    torso center (mid shoulders/hips) rather than the box center."""

    def __init__(
        self,
        model: str = "yolo11n-pose.pt",
        imgsz: int = 480,
        conf: float = 0.4,
        device: str = "auto",
        min_keypoints: int = 5,
        kp_conf: float = 0.5,
    ):
        self._pose = "pose" in model
        self._min_kp = min_keypoints
        self._kp_conf = kp_conf
        from ultralytics import YOLO

        self._model = YOLO(model)
        self._imgsz = imgsz
        if device == "auto":
            try:
                import torch

                device = "mps" if torch.backends.mps.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self._device = device
        self._conf = conf
        # Warm up: the first call compiles/loads and would stall the loop.
        self._model.predict(
            np.zeros((imgsz, imgsz, 3), dtype=np.uint8), imgsz=imgsz, classes=[0], verbose=False,
            device=self._device,
        )
        log.info("person detector %s ready (imgsz=%d, device=%s)", model, imgsz, self._device)

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        # persist=True keeps ByteTrack state so the same person keeps an id
        # across frames - lock-on survives a second person walking through.
        results = self._model.track(
            frame_bgr, imgsz=self._imgsz, conf=self._conf, classes=[0],
            persist=True, verbose=False, tracker="bytetrack.yaml", device=self._device,
        )
        out: list[Detection] = []
        if not results:
            return out
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
        kps = results[0].keypoints if self._pose else None
        kp_xy = kps.xyn.cpu().numpy() if kps is not None and kps.conf is not None else None
        kp_c = kps.conf.cpu().numpy() if kps is not None and kps.conf is not None else None
        for i, ((x0, y0, x1, y1), c, tid) in enumerate(zip(xyxy, confs, ids, strict=True)):
            aim = None
            if kp_c is not None and i < len(kp_c):
                good = int((kp_c[i][list(_KP_FACE_TORSO)] > self._kp_conf).sum())
                if good < self._min_kp:
                    continue  # person-shaped, but no face/torso: not a person
                pts = [
                    kp_xy[i][j]
                    for j in (*_KP_SHOULDERS, *_KP_HIPS)
                    if kp_c[i][j] > self._kp_conf
                ]
                if len(pts) >= 3:
                    aim = (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))
            out.append(
                Detection(
                    x=float(x0 / w), y=float(y0 / h),
                    w=float((x1 - x0) / w), h=float((y1 - y0) / h),
                    conf=float(c), track_id=None if tid is None else int(tid),
                    aim=aim,
                )
            )
        return out
