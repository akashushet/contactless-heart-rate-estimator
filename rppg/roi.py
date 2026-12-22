"""MediaPipe Face Mesh ROI extraction, adaptive skin masking, motion, and head pose."""

from __future__ import annotations

import logging
import math
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# MediaPipe 468-landmark indices verified from FaceLandmarksConnections.
# Forehead: mid-forehead above eyebrows (104-69-108-151-337-299-333) up to
# upper forehead (297-338-10-109-67), with the top edge inset downward to avoid hair/bangs.
FOREHEAD_LANDMARKS: Tuple[int, ...] = (104, 69, 108, 151, 337, 299, 333, 297, 338, 10, 109, 67)
FOREHEAD_TOP_INDICES: Tuple[int, ...] = (67, 109, 10, 338, 297)

# Right cheek (subject's right, image-left) and Left cheek (subject's left, image-right):
# Positioned on the upper-to-mid malar cheek, below lower eyelids, lateral to nostrils,
# and above the mouth/jaw/beard area.
RIGHT_CHEEK_LANDMARKS: Tuple[int, ...] = (117, 118, 101, 205, 187, 123)
LEFT_CHEEK_LANDMARKS: Tuple[int, ...] = (346, 347, 330, 425, 411, 352)

ROI_NAMES: Tuple[str, ...] = ("forehead", "left_cheek", "right_cheek")

# Explicit exclusion polygons (subtracted after slight dilation) to guarantee
# eyes, eyebrows, mouth, and nose/nostrils are excluded even during expressions.
EXCLUSION_POLYGONS: Tuple[Tuple[int, ...], ...] = (
    # Right eye contour
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
    # Left eye contour
    (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382),
    # Right eyebrow
    (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
    # Left eyebrow
    (300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
    # Outer lips / mouth
    (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146),
    # Nose bridge + nostrils / alae
    (168, 197, 5, 4, 1, 2, 94, 326, 327, 294, 278, 344, 440, 275, 45, 220, 115, 48, 64, 98, 97),
)

# Rigid, blink-free landmarks (nose tip/bridge, forehead, cheeks) for motion tracking.
MOTION_LANDMARK_INDICES: Tuple[int, ...] = (1, 6, 197, 151, 108, 337, 50, 280)

# Cheekbone/temple span for face width normalization; eye corners for inter-ocular size.
RIGHT_CHEEK_EDGE_IDX = 234
LEFT_CHEEK_EDGE_IDX = 454
RIGHT_EYE_OUTER_IDX = 33
LEFT_EYE_OUTER_IDX = 263

# 6-point canonical 3D face model (mm) in OpenCV camera-facing coordinates:
# +X to image-right (subject's left), +Y downward, +Z away from camera (into face).
POSE_LANDMARK_INDICES: Tuple[int, ...] = (1, 152, 33, 263, 61, 291)
CANONICAL_3D_FACE_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],          # Nose tip (1)
        [0.0, 63.6, 12.5],        # Chin (152)
        [-43.3, -32.7, 26.0],     # Subject's right eye outer corner (33, image-left)
        [43.3, -32.7, 26.0],      # Subject's left eye outer corner (263, image-right)
        [-28.9, 28.9, 20.0],      # Right mouth corner (61, image-left)
        [28.9, 28.9, 20.0],       # Left mouth corner (291, image-right)
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class ROIMeasurement:
    """Extracted RGB statistics and pixel counts for one skin ROI."""

    name: str
    mean_rgb: Tuple[float, float, float]
    valid_pixels: int
    total_pixels: int
    mean_luma: float
    polygon: np.ndarray  # shape (N, 2), int32 image coordinates
    quality_score: float = 1.0
    quality_status: str = "good"


@dataclass(frozen=True)
class HeadPose:
    """Estimated 3D head orientation in degrees (0, 0, 0 for frontal upright face)."""

    yaw: float
    pitch: float
    roll: float


@dataclass(frozen=True)
class FrameROIResult:
    """Per-frame output of face detection, 3 skin ROIs, motion, and head pose."""

    face_detected: bool
    rois: Dict[str, ROIMeasurement]
    face_size_px: float
    normalized_movement: float
    movement_valid: bool
    head_pose: Optional[HeadPose]
    landmarks_px: Optional[np.ndarray] = None  # shape (N, 2), float32
    num_faces_detected: int = 0
    tracking_reset: bool = False
    face_width_px: float = 0.0
    tracking_stability: float = 1.0
    detection_backend: str = "mediapipe"


def ensure_face_landmarker_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Return path to face_landmarker.task, downloading it if missing."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MediaPipe FaceLandmarker model to %s ...", model_path)
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, model_path)
    return model_path


def _inset_forehead_polygon(pts: np.ndarray, top_inset_frac: float = 0.22) -> np.ndarray:
    """Pull the upper hairline landmarks slightly toward the forehead center to avoid hair."""
    pts_f = pts.astype(np.float64).copy()
    centroid = pts_f.mean(axis=0)
    # FOREHEAD_LANDMARKS has top landmarks in indices 7..11 (297, 338, 10, 109, 67).
    for idx in range(7, len(pts_f)):
        pts_f[idx] = pts_f[idx] + top_inset_frac * (centroid - pts_f[idx])
    return np.round(pts_f).astype(np.int32)


def _expand_polygon(poly: np.ndarray, scale: float) -> np.ndarray:
    """Scale polygon vertices outward around centroid (used to enlarge ROI in dim light)."""
    pts = poly.astype(np.float64)
    center = pts.mean(axis=0)
    expanded = center + scale * (pts - center)
    return np.round(expanded).astype(np.int32)


def build_roi_polygons(
    landmarks_px: np.ndarray,
    expand_for_dim_light: bool = False,
) -> Dict[str, np.ndarray]:
    """Construct forehead, left_cheek, and right_cheek integer polygons from landmarks."""
    forehead_raw = landmarks_px[list(FOREHEAD_LANDMARKS)]
    forehead = _inset_forehead_polygon(forehead_raw)
    left_cheek = np.round(landmarks_px[list(LEFT_CHEEK_LANDMARKS)]).astype(np.int32)
    right_cheek = np.round(landmarks_px[list(RIGHT_CHEEK_LANDMARKS)]).astype(np.int32)

    if expand_for_dim_light:
        # Enlarge effective skin averaging area in dim light (exclusion masks still guard eyes/mouth/nose).
        forehead = _expand_polygon(forehead, scale=1.15)
        left_cheek = _expand_polygon(left_cheek, scale=1.22)
        right_cheek = _expand_polygon(right_cheek, scale=1.22)

    return {
        "forehead": forehead,
        "left_cheek": left_cheek,
        "right_cheek": right_cheek,
    }


def select_primary_face(
    faces_px: Sequence[np.ndarray],
    image_shape: Tuple[int, int],
) -> np.ndarray:
    """Select the single largest, most central face from detected landmark arrays."""
    if len(faces_px) == 1:
        return faces_px[0]

    height, width = max(1, image_shape[0]), max(1, image_shape[1])
    best_face = faces_px[0]
    best_score = -1.0
    for pts in faces_px:
        x_min, y_min = np.min(pts, axis=0)
        x_max, y_max = np.max(pts, axis=0)
        area_norm = float(max(1.0, x_max - x_min) * max(1.0, y_max - y_min)) / float(width * height)
        cx = 0.5 * float(x_min + x_max) / float(width)
        cy = 0.5 * float(y_min + y_max) / float(height)
        center_dist = math.hypot(cx - 0.5, cy - 0.5)
        score = area_norm * max(0.2, 1.0 - 1.2 * center_dist)
        if score > best_score:
            best_score = score
            best_face = pts
    return best_face


def compute_face_width(landmarks_px: np.ndarray) -> float:
    """Return face width in pixels between cheek edges (fallback to landmark x-span)."""
    p_right = landmarks_px[RIGHT_CHEEK_EDGE_IDX]
    p_left = landmarks_px[LEFT_CHEEK_EDGE_IDX]
    width = float(np.linalg.norm(p_left - p_right))
    if width > 1.0:
        return width

    x_span = float(np.max(landmarks_px[:, 0]) - np.min(landmarks_px[:, 0]))
    return max(x_span, 1.0)


def compute_face_size(landmarks_px: np.ndarray) -> float:
    """Return inter-ocular distance in pixels (fallback to bbox diagonal)."""
    p_right = landmarks_px[RIGHT_EYE_OUTER_IDX]
    p_left = landmarks_px[LEFT_EYE_OUTER_IDX]
    interocular = float(np.linalg.norm(p_left - p_right))
    if interocular > 1.0:
        return interocular

    mins = landmarks_px.min(axis=0)
    maxs = landmarks_px.max(axis=0)
    diag = float(np.linalg.norm(maxs - mins))
    return max(diag, 1.0)


def compute_normalized_movement(
    prev_landmarks_px: Optional[np.ndarray],
    curr_landmarks_px: np.ndarray,
    face_width_px: float,
) -> Tuple[float, bool]:
    """Compute mean displacement of stable nose/forehead/cheek landmarks divided by face width."""
    if prev_landmarks_px is None or face_width_px <= 1e-6:
        return 0.0, False

    idx = list(MOTION_LANDMARK_INDICES)
    diffs = curr_landmarks_px[idx] - prev_landmarks_px[idx]
    mean_disp = float(np.mean(np.linalg.norm(diffs, axis=1)))
    return mean_disp / face_width_px, True


def _wrap_angle_deg(angle: float) -> float:
    """Wrap angle into [-180, 180)."""
    return ((angle + 180.0) % 360.0) - 180.0


def estimate_head_pose(
    landmarks_px: np.ndarray,
    image_shape: Tuple[int, int],
) -> Optional[HeadPose]:
    """Estimate head yaw, pitch, roll (degrees) via PnP on 6 rigid facial landmarks."""
    height, width = image_shape
    if width <= 0 or height <= 0:
        return None

    image_points = landmarks_px[list(POSE_LANDMARK_INDICES)].astype(np.float64)
    focal = float(max(width, height))
    camera_matrix = np.array(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        CANONICAL_3D_FACE_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    # Extract Euler angles from rotation matrix; check determinant & decompose cleanly.
    proj_matrix = np.hstack((rmat, tvec))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

    pitch = _wrap_angle_deg(float(euler_angles[0, 0]))
    yaw = _wrap_angle_deg(float(euler_angles[1, 0]))
    roll = _wrap_angle_deg(float(euler_angles[2, 0]))
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll)


def _brightness_adaptive_skin_mask(roi_bgr: np.ndarray, poly_mask: np.ndarray) -> np.ndarray:
    """Keep valid skin pixels inside poly_mask without any fixed skin-color thresholds.

    Rejects:
    - Saturated/clipped pixels (any channel >= 250 or luma >= 248)
    - Crushed/extremely dark pixels (luma <= 12 or max channel <= 15)
    - Adaptive intensity outliers far darker/brighter than the ROI's own median
      luma (e.g., stray hair, eyebrow edge, stubble, or specular glare spots),
      adapting automatically to any skin tone and lighting level.
    """
    inside = poly_mask > 0
    if not np.any(inside):
        return inside

    pixels_bgr = roi_bgr[inside].astype(np.float32)
    b = pixels_bgr[:, 0]
    g = pixels_bgr[:, 1]
    r = pixels_bgr[:, 2]

    luma = 0.299 * r + 0.587 * g + 0.114 * b
    max_ch = np.maximum(np.maximum(r, g), b)

    # Physical dynamic-range clipping / dark-floor checks (skin-tone agnostic).
    not_saturated = (max_ch < 250.0) & (luma < 248.0)
    not_crushed = (luma > 12.0) & (max_ch > 15.0)
    base_valid = not_saturated & not_crushed

    if np.count_nonzero(base_valid) < 8:
        valid_mask = np.zeros_like(inside, dtype=bool)
        valid_mask[inside] = base_valid
        return valid_mask

    luma_base = luma[base_valid]
    l_med = float(np.median(luma_base))
    mad = float(np.median(np.abs(luma_base - l_med)))
    sigma_l = 1.4826 * mad

    # Adaptive bounds relative to the ROI's own skin luminance distribution.
    low_tol = max(2.5 * sigma_l, 0.45 * l_med, 12.0)
    high_tol = max(2.5 * sigma_l, 0.50 * l_med, 18.0)

    adaptive_ok = (luma >= max(12.0, l_med - low_tol)) & (
        luma <= min(248.0, l_med + high_tol)
    )
    final_inside = base_valid & adaptive_ok

    valid_mask = np.zeros_like(inside, dtype=bool)
    valid_mask[inside] = final_inside
    return valid_mask


def score_roi_quality(
    *,
    crop_bgr: np.ndarray,
    poly_mask: np.ndarray,
    valid_mask: np.ndarray,
    valid_pixels: int,
    total_pixels: int,
    mean_luma: float,
) -> Tuple[float, str]:
    """Score one facial ROI in [0, 1] by coverage, hair/shadow occlusion, and specular glare."""
    if total_pixels <= 0 or valid_pixels <= 0:
        return 0.0, "empty_or_occluded"

    coverage = float(valid_pixels) / float(max(total_pixels, 1))
    inside_poly = poly_mask > 0
    poly_cnt = int(np.count_nonzero(inside_poly))
    glare_ratio = 0.0
    if poly_cnt > 0 and crop_bgr.size > 0:
        px = crop_bgr[inside_poly]
        sat = np.max(px, axis=1) >= 245
        glare_ratio = float(np.count_nonzero(sat)) / float(poly_cnt)

    # Pixel count & coverage score
    px_score = float(np.clip(valid_pixels / 140.0, 0.0, 1.0))
    cov_score = float(np.clip(coverage / 0.65, 0.0, 1.0))

    # Luma score penalizing deep shadows/hair (<28) and clipped bright highlights (>232)
    if mean_luma < 28.0:
        luma_score = float(np.clip(mean_luma / 28.0, 0.0, 1.0)) * 0.5
    elif mean_luma > 232.0:
        luma_score = float(np.clip((255.0 - mean_luma) / 23.0, 0.0, 1.0)) * 0.5
    else:
        luma_score = 1.0

    score = float(np.clip((0.40 * px_score + 0.35 * cov_score + 0.25 * luma_score) * (1.0 - 0.6 * glare_ratio), 0.0, 1.0))

    if valid_pixels < 15:
        return score, "low_pixels"
    if glare_ratio > 0.28 or mean_luma > 235.0:
        return score, "specular_glare"
    if mean_luma < 28.0 or coverage < 0.25:
        return score, "hair_or_shadow"
    if score >= 0.60:
        return score, "good"
    if score >= 0.30:
        return score, "fair"
    return score, "poor"


def extract_roi_measurements(
    frame_bgr: np.ndarray,
    landmarks_px: np.ndarray,
    expand_for_dim_light: bool = False,
) -> Dict[str, ROIMeasurement]:
    """Compute skin-masked mean RGB, valid pixel count, and quality score for the 3 facial ROIs."""
    height, width = frame_bgr.shape[:2]
    polygons = build_roi_polygons(landmarks_px, expand_for_dim_light=expand_for_dim_light)

    # Build a combined exclusion mask (eyes, eyebrows, mouth, nose/nostrils) once per frame.
    exclusion_mask = np.zeros((height, width), dtype=np.uint8)
    for ex_indices in EXCLUSION_POLYGONS:
        ex_poly = np.round(landmarks_px[list(ex_indices)]).astype(np.int32)
        cv2.fillPoly(exclusion_mask, [ex_poly], 255)
    # Dilate slightly so boundary pixels around eyes/brows/mouth/nostrils are excluded.
    kernel = np.ones((5, 5), dtype=np.uint8)
    exclusion_mask = cv2.dilate(exclusion_mask, kernel, iterations=1)

    measurements: Dict[str, ROIMeasurement] = {}
    for name, poly in polygons.items():
        x_min = max(0, int(np.min(poly[:, 0])))
        y_min = max(0, int(np.min(poly[:, 1])))
        x_max = min(width, int(np.max(poly[:, 0])) + 1)
        y_max = min(height, int(np.max(poly[:, 1])) + 1)

        if x_max <= x_min or y_max <= y_min:
            measurements[name] = ROIMeasurement(
                name=name,
                mean_rgb=(0.0, 0.0, 0.0),
                valid_pixels=0,
                total_pixels=0,
                mean_luma=0.0,
                polygon=poly,
                quality_score=0.0,
                quality_status="out_of_frame",
            )
            continue

        crop_bgr = frame_bgr[y_min:y_max, x_min:x_max]
        crop_ex = exclusion_mask[y_min:y_max, x_min:x_max]

        local_poly = poly - np.array([x_min, y_min], dtype=np.int32)
        poly_mask = np.zeros((y_max - y_min, x_max - x_min), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [local_poly], 255)
        poly_mask[crop_ex > 0] = 0

        total_pixels = int(np.count_nonzero(poly_mask))
        valid_mask = _brightness_adaptive_skin_mask(crop_bgr, poly_mask)
        valid_pixels = int(np.count_nonzero(valid_mask))

        if valid_pixels == 0:
            measurements[name] = ROIMeasurement(
                name=name,
                mean_rgb=(0.0, 0.0, 0.0),
                valid_pixels=0,
                total_pixels=total_pixels,
                mean_luma=0.0,
                polygon=poly,
                quality_score=0.0,
                quality_status="empty_or_occluded",
            )
            continue

        valid_bgr = crop_bgr[valid_mask].astype(np.float64)
        mean_b, mean_g, mean_r = valid_bgr.mean(axis=0)
        mean_luma = float(0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b)
        q_score, q_status = score_roi_quality(
            crop_bgr=crop_bgr,
            poly_mask=poly_mask,
            valid_mask=valid_mask,
            valid_pixels=valid_pixels,
            total_pixels=total_pixels,
            mean_luma=mean_luma,
        )

        measurements[name] = ROIMeasurement(
            name=name,
            mean_rgb=(float(mean_r), float(mean_g), float(mean_b)),
            valid_pixels=valid_pixels,
            total_pixels=total_pixels,
            mean_luma=mean_luma,
            polygon=poly,
            quality_score=q_score,
            quality_status=q_status,
        )

    return measurements


class _SharedFaceLandmarker:
    """Process-wide FaceLandmarker wrapper to avoid Windows C++ dispatcher handle crashes."""

    def __init__(self, landmarker: object) -> None:
        self.landmarker = landmarker
        self.lock = threading.Lock()
        self.last_ts_ms: int = -1

    def detect(self, mp_image: mp.Image, timestamp_s: Optional[float]):
        with self.lock:
            if timestamp_s is not None and math.isfinite(timestamp_s):
                ts_ms = int(round(timestamp_s * 1000.0))
            else:
                ts_ms = self.last_ts_ms + 33
            if ts_ms <= self.last_ts_ms:
                ts_ms = self.last_ts_ms + 1
            self.last_ts_ms = ts_ms
            return self.landmarker.detect_for_video(mp_image, ts_ms)


_LANDMARKER_CACHE: Dict[Tuple[str, float, float], _SharedFaceLandmarker] = {}
_LANDMARKER_CACHE_LOCK = threading.Lock()
_HAAR_LOCK = threading.Lock()
_HAAR_CASCADE: Optional[cv2.CascadeClassifier] = None


def _get_haar_cascade() -> Optional[cv2.CascadeClassifier]:
    """Lazily load OpenCV frontal-face Haar cascade as fallback when MediaPipe misses."""
    global _HAAR_CASCADE
    with _HAAR_LOCK:
        if _HAAR_CASCADE is None:
            cascade_path = Path(getattr(cv2.data, "haarcascades", "")) / "haarcascade_frontalface_default.xml"
            if cascade_path.exists():
                cls = cv2.CascadeClassifier(str(cascade_path))
                if not cls.empty():
                    _HAAR_CASCADE = cls
        return _HAAR_CASCADE


def _pseudo_landmarks_from_face_box(x: int, y: int, w: int, h: int) -> np.ndarray:
    """Construct proportional 468-point facial pseudo-landmarks from an OpenCV face box."""
    pts = np.full((468, 2), [x + 0.5 * w, y + 0.5 * h], dtype=np.float32)

    def _p(rx: float, ry: float) -> Tuple[float, float]:
        return (x + rx * w, y + ry * h)

    anchors = {
        234: _p(0.10, 0.50), 454: _p(0.90, 0.50), 33: _p(0.28, 0.38), 263: _p(0.72, 0.38),
        1: _p(0.50, 0.56), 6: _p(0.50, 0.36), 197: _p(0.50, 0.45), 151: _p(0.50, 0.19),
        108: _p(0.36, 0.19), 337: _p(0.64, 0.19), 50: _p(0.28, 0.58), 280: _p(0.72, 0.58),
        152: _p(0.50, 0.94), 61: _p(0.37, 0.77), 291: _p(0.63, 0.77),
    }
    for idx, xy in anchors.items():
        pts[idx] = xy

    fh_coords = {
        104: _p(0.30, 0.23), 69: _p(0.38, 0.22), 108: _p(0.44, 0.21), 151: _p(0.50, 0.20),
        337: _p(0.56, 0.21), 299: _p(0.62, 0.22), 333: _p(0.70, 0.23),
        297: _p(0.68, 0.08), 338: _p(0.58, 0.06), 10: _p(0.50, 0.05), 109: _p(0.42, 0.06), 67: _p(0.32, 0.08),
    }
    rc_coords = {
        117: _p(0.21, 0.49), 118: _p(0.30, 0.49), 101: _p(0.38, 0.52),
        205: _p(0.37, 0.65), 187: _p(0.28, 0.66), 123: _p(0.20, 0.62),
    }
    lc_coords = {
        346: _p(0.79, 0.49), 347: _p(0.70, 0.49), 330: _p(0.62, 0.52),
        425: _p(0.63, 0.65), 411: _p(0.72, 0.66), 352: _p(0.80, 0.62),
    }
    for idx, xy in {**fh_coords, **rc_coords, **lc_coords}.items():
        pts[idx] = xy

    for ex_idx, center, rad in (
        (EXCLUSION_POLYGONS[0], _p(0.34, 0.38), (0.06 * w, 0.04 * h)),
        (EXCLUSION_POLYGONS[1], _p(0.66, 0.38), (0.06 * w, 0.04 * h)),
        (EXCLUSION_POLYGONS[2], _p(0.34, 0.31), (0.07 * w, 0.02 * h)),
        (EXCLUSION_POLYGONS[3], _p(0.66, 0.31), (0.07 * w, 0.02 * h)),
        (EXCLUSION_POLYGONS[4], _p(0.50, 0.77), (0.12 * w, 0.05 * h)),
        (EXCLUSION_POLYGONS[5], _p(0.50, 0.50), (0.06 * w, 0.11 * h)),
    ):
        for k, idx in enumerate(ex_idx):
            ang = 2.0 * math.pi * k / max(len(ex_idx), 1)
            pts[idx] = (center[0] + rad[0] * math.cos(ang), center[1] + rad[1] * math.sin(ang))
    return pts


def _detect_opencv_fallback_landmarks(
    frame_bgr: np.ndarray,
    *,
    min_box_px: int = 56,
) -> Tuple[Optional[np.ndarray], int]:
    """OpenCV Haar fallback for challenging lighting/frames when MediaPipe returns no landmarks."""
    cascade = _get_haar_cascade()
    if cascade is None or frame_bgr is None or frame_bgr.size == 0:
        return None, 0

    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray)) < 8.0:
        return None, 0

    scale = 1.0
    det_gray = gray
    if w > 480:
        scale = 480.0 / float(w)
        det_gray = cv2.resize(gray, (480, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

    boxes = cascade.detectMultiScale(
        det_gray,
        scaleFactor=1.15,
        minNeighbors=6,
        minSize=(max(32, int(round(min_box_px * scale))), max(32, int(round(min_box_px * scale)))),
    )
    if len(boxes) == 0:
        return None, 0

    faces: List[np.ndarray] = []
    for bx, by, bw, bh in boxes:
        inv = 1.0 / scale
        rx, ry, rw, rh = int(round(bx * inv)), int(round(by * inv)), int(round(bw * inv)), int(round(bh * inv))
        roi_g = gray[max(0, ry):min(h, ry + rh), max(0, rx):min(w, rx + rw)]
        if roi_g.size == 0 or float(np.std(roi_g)) < 8.0:
            continue
        faces.append(_pseudo_landmarks_from_face_box(rx, ry, rw, rh))

    if not faces:
        return None, 0
    return select_primary_face(faces, (h, w)), len(faces)


class FaceROIExtractor:
    """Tracks MediaPipe Face Mesh landmarks and extracts 3 skin ROIs, motion, and pose."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        landmark_detect_width: Optional[int] = 480,
        detect_interval_s: float = 0.0,
        haar_fallback_interval_s: float = 0.5,
    ) -> None:
        self._min_det_conf = min_detection_confidence
        self._min_trk_conf = min_tracking_confidence
        self.landmark_detect_width = int(landmark_detect_width) if landmark_detect_width is not None else None
        self.detect_interval_s = max(0.0, float(detect_interval_s))
        self.haar_fallback_interval_s = max(0.0, float(haar_fallback_interval_s))
        self._prev_landmarks_px: Optional[np.ndarray] = None
        self._prev_gray_small: Optional[np.ndarray] = None
        self._prev_gray_scale: float = 1.0
        self._last_detect_ts: Optional[float] = None
        self._last_haar_ts: Optional[float] = None
        self._last_num_faces: int = 0
        self._last_det_backend: str = "mediapipe"

        self._backend: str
        self._solutions_mesh = None
        self._shared_landmarker: Optional[_SharedFaceLandmarker] = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._backend = "solutions"
            # Allow up to 2 faces so a second person can be detected and ignored
            # while locking ROI tracking strictly to the largest, most central face.
            self._solutions_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=2,
                refine_landmarks=False,
                min_detection_confidence=self._min_det_conf,
                min_tracking_confidence=self._min_trk_conf,
            )
        elif hasattr(mp, "tasks"):
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            self._backend = "tasks"
            resolved_model = ensure_face_landmarker_model(model_path or DEFAULT_MODEL_PATH)
            cache_key = (str(resolved_model.resolve()), float(self._min_det_conf), float(self._min_trk_conf))
            with _LANDMARKER_CACHE_LOCK:
                shared = _LANDMARKER_CACHE.get(cache_key)
                if shared is None:
                    running_mode_enum = getattr(vision, "RunningMode", None)
                    if running_mode_enum is None:
                        from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
                            VisionTaskRunningMode as running_mode_enum,
                        )
                    options = vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(resolved_model)),
                        running_mode=running_mode_enum.VIDEO,
                        num_faces=2,
                        min_face_detection_confidence=self._min_det_conf,
                        min_face_presence_confidence=self._min_det_conf,
                        min_tracking_confidence=self._min_trk_conf,
                    )
                    shared = _SharedFaceLandmarker(vision.FaceLandmarker.create_from_options(options))
                    _LANDMARKER_CACHE[cache_key] = shared
                self._shared_landmarker = shared
        else:
            raise RuntimeError("Unsupported mediapipe installation: neither solutions nor tasks found.")

    def __enter__(self) -> "FaceROIExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Reset state and release per-instance MediaPipe solutions resources."""
        if self._solutions_mesh is not None:
            self._solutions_mesh.close()
            self._solutions_mesh = None
        self._prev_landmarks_px = None
        self._prev_gray_small = None
        self._last_detect_ts = None
        self._last_haar_ts = None
        self._last_num_faces = 0
        self._shared_landmarker = None

    def reset_tracking(self) -> None:
        """Reset previous-frame landmark state (e.g. when switching video sources)."""
        self._prev_landmarks_px = None
        self._prev_gray_small = None
        self._last_detect_ts = None
        self._last_haar_ts = None
        self._last_num_faces = 0

    def _prepare_track_gray(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Downscale BGR frame to compact grayscale (<= 320px wide) for fast LK tracking."""
        height, width = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if width > 320:
            scale = 320.0 / float(width)
            small = cv2.resize(
                gray,
                (320, max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            return small, scale
        return gray, 1.0

    def _track_landmarks_between_detections(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: Optional[float],
    ) -> Optional[np.ndarray]:
        """Track rigid facial keypoints via sparse Lucas-Kanade flow between MediaPipe runs."""
        if self.detect_interval_s <= 0.0 or timestamp_s is None or not math.isfinite(timestamp_s):
            return None

        gray_small, scale = self._prepare_track_gray(frame_bgr)
        prev_gray = self._prev_gray_small
        prev_lms = self._prev_landmarks_px
        self._prev_gray_small = gray_small
        self._prev_gray_scale = scale

        if (
            prev_gray is None
            or prev_lms is None
            or prev_gray.shape != gray_small.shape
            or self._last_detect_ts is None
            or self._last_num_faces != 1
        ):
            return None

        dt = float(timestamp_s) - float(self._last_detect_ts)
        if dt < 0.0 or dt >= self.detect_interval_s:
            return None

        idx = list(MOTION_LANDMARK_INDICES)
        pts_prev = (prev_lms[idx] * scale).astype(np.float32).reshape(-1, 1, 2)
        pts_next, status, err = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            gray_small,
            pts_prev,
            None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        if pts_next is None or status is None:
            return None

        good_mask = status.reshape(-1) == 1
        if err is not None:
            good_mask &= np.isfinite(err.reshape(-1)) & (err.reshape(-1) < 18.0)
        if int(np.count_nonzero(good_mask)) < 5:
            return None

        disp_full = (pts_next.reshape(-1, 2)[good_mask] - pts_prev.reshape(-1, 2)[good_mask]) / float(scale)
        dx = float(np.median(disp_full[:, 0]))
        dy = float(np.median(disp_full[:, 1]))
        step_mag = float(math.hypot(dx, dy))

        face_w = max(compute_face_width(prev_lms), 30.0)
        if step_mag > 0.15 * face_w:
            return None

        # Reject non-rigid flow breakdown (e.g., sudden occlusion or scene cut)
        resid = np.linalg.norm(disp_full - np.array([dx, dy], dtype=np.float32), axis=1)
        if float(np.median(resid)) > max(3.5, 0.04 * face_w):
            return None

        tracked = prev_lms + np.array([dx, dy], dtype=np.float32)
        h, w = frame_bgr.shape[:2]
        cx = float(np.mean(tracked[idx, 0]))
        cy = float(np.mean(tracked[idx, 1]))
        if not (0.0 <= cx < float(w) and 0.0 <= cy < float(h)):
            return None

        tracked[:, 0] = np.clip(tracked[:, 0], 0.0, max(0.0, float(w - 1)))
        tracked[:, 1] = np.clip(tracked[:, 1], 0.0, max(0.0, float(h - 1)))
        return tracked.astype(np.float32)

    def _prepare_detect_rgb(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Downscale to landmark_detect_width (preserving aspect) and convert BGR->RGB."""
        height, width = frame_bgr.shape[:2]
        if self.landmark_detect_width is not None and self.landmark_detect_width > 0 and width > self.landmark_detect_width:
            target_w = self.landmark_detect_width
            target_h = max(1, int(round(height * (target_w / float(width)))))
            small_bgr = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def _can_run_haar_fallback(self, timestamp_s: Optional[float]) -> bool:
        if self.haar_fallback_interval_s <= 0.0 or timestamp_s is None or not math.isfinite(timestamp_s):
            return True
        if self._last_haar_ts is None or (float(timestamp_s) - float(self._last_haar_ts)) >= self.haar_fallback_interval_s:
            self._last_haar_ts = float(timestamp_s)
            return True
        return False

    def _detect_landmarks(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: Optional[float],
    ) -> Tuple[Optional[np.ndarray], int, str]:
        """Run MediaPipe Face Mesh (with OpenCV Haar fallback) and map back to full-res coords."""
        height, width = frame_bgr.shape[:2]
        frame_rgb = self._prepare_detect_rgb(frame_bgr)

        if self._backend == "solutions":
            res = self._solutions_mesh.process(frame_rgb)
            if res.multi_face_landmarks:
                faces = [
                    np.array([[lm.x * width, lm.y * height] for lm in f.landmark], dtype=np.float32)
                    for f in res.multi_face_landmarks
                ]
                return select_primary_face(faces, (height, width)), len(faces), "mediapipe"
            if self._can_run_haar_fallback(timestamp_s):
                fb_lms, fb_cnt = _detect_opencv_fallback_landmarks(frame_bgr)
                if fb_lms is not None:
                    return fb_lms, fb_cnt, "opencv_haar_fallback"
            return None, 0, "none"

        if self._shared_landmarker is None:
            raise RuntimeError("FaceROIExtractor has been closed.")
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        res = self._shared_landmarker.detect(mp_image, timestamp_s)
        if res.face_landmarks:
            faces = [
                np.array([[lm.x * width, lm.y * height] for lm in f], dtype=np.float32)
                for f in res.face_landmarks
            ]
            return select_primary_face(faces, (height, width)), len(faces), "mediapipe"

        if self._can_run_haar_fallback(timestamp_s):
            fb_lms, fb_cnt = _detect_opencv_fallback_landmarks(frame_bgr)
            if fb_lms is not None:
                return fb_lms, fb_cnt, "opencv_haar_fallback"
        return None, 0, "none"

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: Optional[float] = None,
        expand_for_dim_light: bool = False,
    ) -> FrameROIResult:
        """Process a BGR frame and return skin ROIs, motion, and head pose."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty.")

        tracked_lms = self._track_landmarks_between_detections(frame_bgr, timestamp_s=timestamp_s)
        if tracked_lms is not None:
            landmarks_px = tracked_lms
            num_faces = max(1, int(self._last_num_faces))
            det_backend = f"{self._last_det_backend}_lk"
        else:
            landmarks_px, num_faces, det_backend = self._detect_landmarks(frame_bgr, timestamp_s=timestamp_s)
            if timestamp_s is not None and math.isfinite(timestamp_s):
                self._last_detect_ts = float(timestamp_s)
            self._last_num_faces = int(num_faces)
            self._last_det_backend = str(det_backend)

        if landmarks_px is None:
            self._prev_landmarks_px = None
            return FrameROIResult(
                face_detected=False,
                rois={},
                face_size_px=0.0,
                normalized_movement=0.0,
                movement_valid=False,
                head_pose=None,
                landmarks_px=None,
                num_faces_detected=0,
                tracking_reset=False,
                tracking_stability=0.0,
                detection_backend="none",
            )

        return self.process_landmarks(
            frame_bgr,
            landmarks_px,
            expand_for_dim_light=expand_for_dim_light,
            num_faces_detected=num_faces,
            detection_backend=det_backend,
        )

    def process_landmarks(
        self,
        frame_bgr: np.ndarray,
        landmarks_px: np.ndarray,
        expand_for_dim_light: bool = False,
        num_faces_detected: int = 1,
        detection_backend: str = "mediapipe",
    ) -> FrameROIResult:
        """Compute ROI stats, motion, and head pose from precomputed pixel landmarks."""
        height, width = frame_bgr.shape[:2]
        face_size_px = compute_face_size(landmarks_px)
        face_width_px = compute_face_width(landmarks_px)

        tracking_reset = False
        if self._prev_landmarks_px is not None:
            idx = list(MOTION_LANDMARK_INDICES)
            curr_pts = landmarks_px[idx]
            prev_pts = self._prev_landmarks_px[idx]
            prev_width_px = compute_face_width(self._prev_landmarks_px)
            curr_center = np.mean(curr_pts, axis=0)
            prev_center = np.mean(prev_pts, axis=0)
            jump_px = float(np.linalg.norm(curr_center - prev_center))
            if jump_px > 0.5 * max(face_width_px, prev_width_px, face_size_px):
                tracking_reset = True

        if tracking_reset:
            norm_move, move_valid = 0.0, False
        else:
            norm_move, move_valid = compute_normalized_movement(
                self._prev_landmarks_px, landmarks_px, face_width_px
            )

        # Lightly stabilize ROI placement against sub-pixel landmark jitter without altering raw motion metrics
        roi_landmarks = landmarks_px
        if not tracking_reset and self._prev_landmarks_px is not None and norm_move < 0.025:
            roi_landmarks = (0.75 * landmarks_px + 0.25 * self._prev_landmarks_px).astype(np.float32)

        self._prev_landmarks_px = landmarks_px.copy()
        stability = 1.0 if tracking_reset or not move_valid else float(np.clip(1.0 - norm_move / 0.06, 0.0, 1.0))

        head_pose = estimate_head_pose(landmarks_px, (height, width))
        rois = extract_roi_measurements(
            frame_bgr, roi_landmarks, expand_for_dim_light=expand_for_dim_light
        )

        return FrameROIResult(
            face_detected=True,
            rois=rois,
            face_size_px=face_size_px,
            normalized_movement=norm_move,
            movement_valid=move_valid,
            head_pose=head_pose,
            landmarks_px=landmarks_px,
            num_faces_detected=int(num_faces_detected),
            tracking_reset=tracking_reset,
            face_width_px=face_width_px,
            tracking_stability=stability,
            detection_backend=str(detection_backend),
        )
