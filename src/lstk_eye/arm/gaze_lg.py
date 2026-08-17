"""SuperPoint + LightGlue matcher for gaze registration (torch, MPS/CUDA).

Learned matching handles what SIFT cannot on this rig: a wide baseline
between the glasses and the arm camera, low-texture walls, JPEG-soft eye
frames. Measured on 100 live pairs: 100% registrations vs 42% for SIFT,
3x the locally supported ones. ~50 ms per registration on Apple silicon
(arm-frame extraction 22 ms + matching 13 ms at 512 keypoints; the eye
frame is extracted once when it arrives). Same interface as :class:`GazeMatcher`.
"""

import logging
import threading

import cv2
import numpy as np

from lstk_eye.arm.gaze import GazeMatch, carry_point

log = logging.getLogger(__name__)


class LightGlueMatcher:
    def __init__(
        self,
        max_keypoints: int = 512,
        min_inliers: int = 10,
        local_sigma: float = 0.12,
        work_width: int = 640,
        device: str = "auto",
    ):
        import torch
        from lightglue import LightGlue, SuperPoint

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        self._torch = torch
        self._dev = device
        self._ext = SuperPoint(max_num_keypoints=max_keypoints).eval().to(device)
        # No adaptive pruning: dynamic shapes are slower on MPS than the full pass.
        self._lg = LightGlue(features="superpoint", depth_confidence=-1, width_confidence=-1).eval().to(device)
        self._min_inliers = min_inliers
        self._sigma = local_sigma
        self._work_width = work_width
        self._lock = threading.Lock()  # torch modules are not re-entrant
        self._eye = None  # (gray, feats)
        self._eye_shape = (0, 0)
        self._sharp_ref = 0.0
        # Warm-up: the first pass compiles kernels and would stall the loop.
        z = np.zeros((240, 320), np.uint8)
        with torch.no_grad():
            f = self._extract(z)
            self._lg({"image0": f, "image1": f})
        log.info("LightGlue matcher ready on %s (%d keypoints)", device, max_keypoints)

    def _tensor(self, gray: np.ndarray):
        return self._torch.from_numpy(np.ascontiguousarray(gray)).float().div_(255.0)[None, None].to(self._dev)

    def _extract(self, gray: np.ndarray):
        return self._ext.extract(self._tensor(gray))

    def set_eye_frame(self, gray: np.ndarray) -> bool:
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        if self._eye is not None:
            self._sharp_ref = max(self._sharp_ref * 0.98, sharp)
            if sharp < 0.35 * self._sharp_ref:
                return False  # head mid-turn: keep the previous sharp frame
        else:
            self._sharp_ref = sharp
        with self._lock, self._torch.no_grad():
            feats = self._extract(gray)
        if feats["keypoints"].shape[1] < self._min_inliers:
            return False
        self._eye = (gray, feats)
        self._eye_shape = gray.shape[:2]
        return True

    @property
    def has_eye_frame(self) -> bool:
        return self._eye is not None

    @property
    def eye_gray(self) -> np.ndarray | None:
        return self._eye[0] if self._eye is not None else None

    def locate(self, arm_bgr: np.ndarray, gaze_xy: tuple[float, float]) -> GazeMatch | None:
        if self._eye is None:
            return None
        gray = cv2.cvtColor(arm_bgr, cv2.COLOR_BGR2GRAY) if arm_bgr.ndim == 3 else arm_bgr
        h, w = gray.shape[:2]
        if w > self._work_width:
            gray = cv2.resize(gray, (self._work_width, int(h * self._work_width / w)), interpolation=cv2.INTER_AREA)
        from lightglue.utils import rbd

        with self._lock, self._torch.no_grad():
            f1 = self._extract(gray)
            _, f0 = self._eye
            m = self._lg({"image0": f0, "image1": f1})
            f0r, f1r, mr = rbd(f0), rbd(f1), rbd(m)
            idx = mr["matches"]
            if idx.shape[0] < self._min_inliers:
                return None
            k0 = f0r["keypoints"][idx[:, 0]].float().cpu().numpy()
            k1 = f1r["keypoints"][idx[:, 1]].float().cpu().numpy()
        return carry_point(
            np.float32(k0), np.float32(k1), gaze_xy, self._eye_shape, gray.shape[:2],
            self._min_inliers, self._sigma,
        )
