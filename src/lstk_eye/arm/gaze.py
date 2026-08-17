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
        n_features: int = 2000,
        ratio: float = 0.8,
        min_inliers: int = 10,
        local_sigma: float = 0.12,
        work_width: int = 480,
    ):
        self._sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=0.03)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        # Local contrast normalization: the ESP32 previews are dark and
        # flat next to the arm camera; equalizing both before SIFT roughly
        # doubles the usable matches on indoor scenes.
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self._ratio = ratio
        self._min_inliers = min_inliers
        self._sigma = local_sigma
        self._work_width = work_width
        self._eye: tuple[np.ndarray, list, np.ndarray] | None = None  # gray, kps, desc
        self._eye_shape: tuple[int, int] = (0, 0)
        self._sharp_ref = 0.0

    def _features(self, gray: np.ndarray):
        kps, desc = self._sift.detectAndCompute(self._clahe.apply(gray), None)
        if desc is not None:
            # RootSIFT: Hellinger kernel via L1-normalize + sqrt - a well-known
            # free accuracy gain for SIFT matching.
            desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-7)).astype(np.float32)
        return kps, desc

    def set_eye_frame(self, gray: np.ndarray) -> bool:
        """Cache features of the wearer's latest frame. Returns False if the
        frame is too flat or too blurred (a head mid-turn) to work with."""
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        if self._eye is not None:
            # Motion blur kills SIFT: keep the previous sharp frame rather
            # than replacing it with a smear. Threshold relative to what this
            # camera produced when still.
            self._sharp_ref = max(self._sharp_ref * 0.98, sharp)
            if sharp < 0.35 * self._sharp_ref:
                return False
        else:
            self._sharp_ref = sharp
        kps, desc = self._features(gray)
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

    @property
    def eye_gray(self) -> np.ndarray | None:
        return self._eye[0] if self._eye is not None else None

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
        kps, desc = self._features(gray)
        if desc is None or len(kps) < self._min_inliers:
            return None
        _, eye_kps, eye_desc = self._eye
        pairs = self._matcher.knnMatch(eye_desc, desc, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < self._ratio * n.distance]
        if len(good) < self._min_inliers:
            return None
        src = np.float32([eye_kps[m.queryIdx].pt for m in good])
        dst = np.float32([kps[m.trainIdx].pt for m in good])
        return carry_point(
            src, dst, gaze_xy, self._eye_shape, gray.shape[:2], self._min_inliers, self._sigma
        )


def carry_point(
    src: np.ndarray,
    dst: np.ndarray,
    gaze_xy: tuple[float, float],
    eye_shape: tuple[int, int],
    arm_shape: tuple[int, int],
    min_inliers: int,
    local_sigma: float,
) -> GazeMatch | None:
    """Shared geometry for every matcher: RANSAC homography over matched
    points (eye px -> arm px), then carry the normalized gaze point across
    with a local parallax correction from the inliers around it."""
    if len(src) < min_inliers:
        return None
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    if H is None or mask is None:
        return None
    inl = mask.ravel().astype(bool)
    n_inl = int(inl.sum())
    if n_inl < min_inliers:
        return None
    src_in, dst_in = src[inl], dst[inl]

    eh, ew = eye_shape
    p = np.float32([[gaze_xy[0] * ew, gaze_xy[1] * eh]])
    hp = cv2.perspectiveTransform(p.reshape(1, 1, 2), H).reshape(2)
    d2 = ((src_in - p) ** 2).sum(axis=1)
    sigma_px = local_sigma * ew
    wts = np.exp(-d2 / (2 * sigma_px**2))
    support = int((wts > 0.3).sum())
    # Depth-aware mapping. The global homography follows the dominant plane
    # (a wall); a nearer object on the gaze ray sits elsewhere in the arm
    # view (the two cameras are 30-40 cm apart). If the object itself has
    # matches - inliers close to the gaze point - fit a LOCAL model on them
    # and map through that; the wall's homography is only the fallback.
    near = d2 < (0.10 * ew) ** 2
    if near.sum() >= 6:
        M, ok = cv2.estimateAffinePartial2D(src_in[near], dst_in[near], method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if M is not None and ok is not None and int(ok.sum()) >= 5:
            hp = (M @ np.float32([p[0, 0], p[0, 1], 1.0]).reshape(3, 1)).reshape(2)
            support = max(support, int(ok.sum()))
        elif wts.sum() > 1e-6:
            pred = cv2.perspectiveTransform(src_in.reshape(-1, 1, 2), H).reshape(-1, 2)
            hp = hp + ((dst_in - pred) * wts[:, None]).sum(axis=0) / wts.sum()
    elif wts.sum() > 1e-6:
        # Local parallax correction: residuals of nearby inliers, Gaussian
        # weighted by their distance to the gaze point in the eye image.
        pred = cv2.perspectiveTransform(src_in.reshape(-1, 1, 2), H).reshape(-1, 2)
        hp = hp + ((dst_in - pred) * wts[:, None]).sum(axis=0) / wts.sum()
    ah, aw = arm_shape
    return GazeMatch(x=float(hp[0] / aw), y=float(hp[1] / ah), inliers=n_inl, local_support=support)


class PointTracker:
    """Fast local tracking of one image point between consecutive arm
    frames (pyramidal Lucas-Kanade on corners around the point). Runs at
    camera rate in a few milliseconds; the slow SIFT registration re-anchors
    it whenever a new eye frame arrives. Standard AR structure: slow global
    registration + fast local tracking."""

    def __init__(self, win: int = 48, max_corners: int = 40, min_alive: int = 6):
        self._win = win
        self._max = max_corners
        self._min_alive = min_alive
        self._prev: np.ndarray | None = None
        self._pts: np.ndarray | None = None  # Nx1x2 float32
        self._offsets: np.ndarray | None = None  # Nx2: point - corner
        self.point: tuple[float, float] | None = None  # pixels in the tracked frame

    def reset(self, gray: np.ndarray, point_px: tuple[float, float]) -> bool:
        h, w = gray.shape[:2]
        x, y = point_px
        x0, y0 = int(max(x - self._win, 0)), int(max(y - self._win, 0))
        x1, y1 = int(min(x + self._win, w)), int(min(y + self._win, h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            self._pts = None
            return False
        roi = gray[y0:y1, x0:x1]
        corners = cv2.goodFeaturesToTrack(roi, self._max, 0.01, 4)
        if corners is None or len(corners) < self._min_alive:
            self._pts = None
            return False
        corners = corners.astype(np.float32) + np.float32([x0, y0])
        self._pts = corners.reshape(-1, 1, 2)
        self._offsets = np.float32([x, y]) - self._pts.reshape(-1, 2)
        self._prev = gray
        self.point = (float(x), float(y))
        return True

    @property
    def alive(self) -> bool:
        return self._pts is not None and self.point is not None

    def update(self, gray: np.ndarray) -> tuple[float, float] | None:
        if not self.alive or self._prev is None:
            return None
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(
            self._prev, gray, self._pts, None, winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if nxt is None:
            self._pts = None
            return None
        ok = st.reshape(-1) == 1
        if ok.sum() < self._min_alive:
            self._pts = None
            return None
        nxt = nxt[ok]
        offs = self._offsets[ok]
        # Each surviving corner votes for where the point went; the median
        # ignores corners that latched onto something else.
        votes = nxt.reshape(-1, 2) + offs
        px, py = float(np.median(votes[:, 0])), float(np.median(votes[:, 1]))
        self._pts, self._offsets, self._prev = nxt, offs, gray
        self.point = (px, py)
        return self.point
