"""Where is the wearer looking, seen from the arm camera?

Two cameras look at the same scene from nearby viewpoints: the glasses
camera (whose calibrated display center IS the wearer's line of sight) and
the arm camera. SIFT features are matched between the two frames, a RANSAC
homography rejects outliers, and the gaze point is carried across as the
homography image plus a local parallax correction from the inlier matches
around it - so a scene with depth (desk in front, wall behind) still maps
the point the wearer actually looks at rather than the dominant plane.

No IMU, no external tracking: the arm follows the head with computer vision
alone, at the rate the glasses stream previews.
"""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GazeMatch:
    x: float  # normalized target in the arm frame
    y: float
    inliers: int
    local_support: int


class GazeMatcher:
    def __init__(
        self,
        n_features: int = 800,
        ratio: float = 0.75,
        min_inliers: int = 12,
        local_sigma: float = 0.12,
        work_width: int = 480,
    ):
        self._sift = cv2.SIFT_create(nfeatures=n_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._ratio = ratio
        self._min_inliers = min_inliers
        self._sigma = local_sigma
        self._work_width = work_width
        self._eye: tuple[np.ndarray, list, np.ndarray] | None = None  # gray, kps, desc
        self._eye_shape: tuple[int, int] = (0, 0)

    def set_eye_frame(self, gray: np.ndarray) -> bool:
        """Cache features of the wearer's latest frame. Returns False if the
        frame is too flat to work with."""
        kps, desc = self._sift.detectAndCompute(gray, None)
        if desc is None or len(kps) < self._min_inliers:
            # A blurred/dark preview must not erase a working frame; the
            # caller's staleness timer decides when the old one expires.
            return False
        self._eye = (gray, kps, desc)
        self._eye_shape = gray.shape[:2]
        return True

    @property
    def has_eye_frame(self) -> bool:
        return self._eye is not None

    def locate(self, arm_bgr: np.ndarray, gaze_xy: tuple[float, float]) -> GazeMatch | None:
        """Map the normalized gaze point of the eye frame into the arm frame."""
        if self._eye is None:
            return None
        gray = cv2.cvtColor(arm_bgr, cv2.COLOR_BGR2GRAY) if arm_bgr.ndim == 3 else arm_bgr
        h, w = gray.shape[:2]
        scale = 1.0
        if w > self._work_width:
            scale = self._work_width / w
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        kps, desc = self._sift.detectAndCompute(gray, None)
        if desc is None or len(kps) < self._min_inliers:
            return None
        _, eye_kps, eye_desc = self._eye
        pairs = self._matcher.knnMatch(eye_desc, desc, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < self._ratio * n.distance]
        if len(good) < self._min_inliers:
            return None
        src = np.float32([eye_kps[m.queryIdx].pt for m in good])
        dst = np.float32([kps[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
        if H is None or mask is None:
            return None
        inl = mask.ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl < self._min_inliers:
            return None
        src_in, dst_in = src[inl], dst[inl]

        eh, ew = self._eye_shape
        p = np.float32([[gaze_xy[0] * ew, gaze_xy[1] * eh]])
        hp = cv2.perspectiveTransform(p.reshape(1, 1, 2), H).reshape(2)
        # Local parallax correction: residuals of nearby inliers, Gaussian
        # weighted by their distance to the gaze point in the eye image.
        d2 = ((src_in - p) ** 2).sum(axis=1)
        sigma_px = self._sigma * ew
        wts = np.exp(-d2 / (2 * sigma_px**2))
        support = int((wts > 0.3).sum())
        if wts.sum() > 1e-6:
            pred = cv2.perspectiveTransform(src_in.reshape(-1, 1, 2), H).reshape(-1, 2)
            resid = ((dst_in - pred) * wts[:, None]).sum(axis=0) / wts.sum()
            hp = hp + resid
        x = float(hp[0] / (gray.shape[1]))
        y = float(hp[1] / (gray.shape[0]))
        return GazeMatch(x=x, y=y, inliers=n_inl, local_support=support)
