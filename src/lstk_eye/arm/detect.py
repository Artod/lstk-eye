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

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)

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


class YoloPersonDetector(PersonDetector):
    def __init__(
        self, model: str = "yolo11n.pt", imgsz: int = 480, conf: float = 0.4, device: str = "auto"
    ):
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
        for (x0, y0, x1, y1), c, tid in zip(xyxy, confs, ids, strict=True):
            out.append(
                Detection(
                    x=float(x0 / w), y=float(y0 / h),
                    w=float((x1 - x0) / w), h=float((y1 - y0) / h),
                    conf=float(c), track_id=None if tid is None else int(tid),
                )
            )
        return out
