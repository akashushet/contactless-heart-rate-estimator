"""Phase 5 Movement and Posture Intelligence using MediaPipe Pose + Motion Fusion.

Classifies the person's posture and activity into four clear states:
1. RESTING / STATIONARY  (sub-states: Seated, Standing still, Lying down, Upper-body resting)
2. ACTIVE                (Walking / moving around / household activity)
3. POSSIBLE FALL EVENT   (Handled by dedicated FallEventDetector confirmation)
4. UNKNOWN               (Person not visible, landmarks unreliable, or unsuitable view)

Tracks head, shoulders, hips, and upper-body landmarks with MediaPipe PoseLandmarker
(when available) and safely falls back to existing face-motion telemetry for close-ups
while honestly reporting whether full-body pose estimation is reliable.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from rppg.estimator import PipelineFrameOutput

logger = logging.getLogger(__name__)

POSE_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_lite.task"
POSE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

STATE_RESTING = "RESTING / STATIONARY"
STATE_ACTIVE = "ACTIVE"
STATE_POSSIBLE_FALL = "POSSIBLE FALL EVENT"
STATE_UNKNOWN = "UNKNOWN"

# Standard MediaPipe 33-landmark pose indices
POSE_NOSE = 0
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_HIP = 23
POSE_RIGHT_HIP = 24
POSE_LEFT_KNEE = 25
POSE_RIGHT_KNEE = 26
POSE_LEFT_ANKLE = 27
POSE_RIGHT_ANKLE = 28


@dataclass(frozen=True)
class PoseFeatures:
    """Normalized body landmark features (0..1 image coords, top-left origin)."""

    person_visible: bool
    pose_landmarks_reliable: bool
    full_body_visible: bool
    head_y: Optional[float] = None
    shoulder_center: Optional[Tuple[float, float]] = None
    hip_center: Optional[Tuple[float, float]] = None
    ankle_center: Optional[Tuple[float, float]] = None
    torso_angle_deg: Optional[float] = None      # 0 deg = vertical upright, 90 deg = horizontal
    torso_length_norm: Optional[float] = None
    body_height_norm: Optional[float] = None
    bbox_bottom_y: Optional[float] = None
    posture_hint: str = "Unknown"


@dataclass(frozen=True)
class PostureStatus:
    """Classified Phase 5 activity & posture telemetry."""

    state: str                          # STATE_RESTING | STATE_ACTIVE | STATE_POSSIBLE_FALL | STATE_UNKNOWN
    sub_state: str                      # Seated | Standing still | Lying down | Walking / Moving | Unknown ...
    classifier_reliable: bool
    full_body_visible: bool
    rppg_allowed: bool
    status_banner: str                  # e.g. "In Motion – BPM Measurement Paused" when ACTIVE
    movement_score: float               # Normalized landmark displacement/sec
    active_delta_sec: float             # Reliable active seconds since previous tick
    pose_features: PoseFeatures


def extract_pose_features_from_landmarks(
    landmarks_norm: Optional[np.ndarray],
    visibilities: Optional[np.ndarray] = None,
    *,
    min_vis: float = 0.45,
) -> PoseFeatures:
    """Extract head, shoulder, hip, upper-body geometry from 33x3 normalized pose landmarks."""
    if landmarks_norm is None or len(landmarks_norm) < 29:
        return PoseFeatures(
            person_visible=False,
            pose_landmarks_reliable=False,
            full_body_visible=False,
            posture_hint="No body landmarks",
        )

    def _vis(idx: int) -> bool:
        if visibilities is None or idx >= len(visibilities):
            return True
        return float(visibilities[idx]) >= min_vis

    def _pt(idx: int) -> Optional[Tuple[float, float]]:
        if not _vis(idx):
            return None
        x, y = float(landmarks_norm[idx, 0]), float(landmarks_norm[idx, 1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return (x, y)

    def _mid(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if a is not None and b is not None:
            return (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
        return a or b

    nose = _pt(POSE_NOSE)
    ls, rs = _pt(POSE_LEFT_SHOULDER), _pt(POSE_RIGHT_SHOULDER)
    lh, rh = _pt(POSE_LEFT_HIP), _pt(POSE_RIGHT_HIP)
    lk, rk = _pt(POSE_LEFT_KNEE), _pt(POSE_RIGHT_KNEE)
    la, ra = _pt(POSE_LEFT_ANKLE), _pt(POSE_RIGHT_ANKLE)

    shoulder_c = _mid(ls, rs)
    hip_c = _mid(lh, rh)
    knee_c = _mid(lk, rk)
    ankle_c = _mid(la, ra)
    head_y = nose[1] if nose is not None else (shoulder_c[1] - 0.08 if shoulder_c is not None else None)

    upper_visible = (shoulder_c is not None) and (nose is not None or hip_c is not None)
    full_visible = (shoulder_c is not None) and (hip_c is not None)

    torso_angle_deg: Optional[float] = None
    torso_len: Optional[float] = None
    if shoulder_c is not None and hip_c is not None:
        dx = abs(hip_c[0] - shoulder_c[0])
        dy = abs(hip_c[1] - shoulder_c[1])
        torso_len = float(math.hypot(dx, dy))
        # Angle from vertical axis (0 = upright, 90 = horizontal)
        torso_angle_deg = float(math.degrees(math.atan2(dx, max(dy, 1e-5))))

    visible_pts = [p for p in (nose, ls, rs, lh, rh, lk, rk, la, ra) if p is not None]
    if not visible_pts or not upper_visible:
        return PoseFeatures(
            person_visible=bool(visible_pts),
            pose_landmarks_reliable=False,
            full_body_visible=False,
            posture_hint="Pose landmarks unreliable",
        )

    ys = [p[1] for p in visible_pts]
    body_h = float(max(ys) - min(ys))
    bottom_y = float(max(ys))

    # Static posture classification from torso angle + lower-body vertical span
    hint = "Resting (Upper Body)"
    if torso_angle_deg is not None and torso_angle_deg >= 52.0:
        hint = "Lying down"
    elif full_visible and shoulder_c is not None and hip_c is not None:
        if knee_c is not None and ankle_c is not None:
            leg_span_y = abs(ankle_c[1] - hip_c[1])
            thigh_span_y = abs(knee_c[1] - hip_c[1])
            if torso_len and thigh_span_y < 0.58 * torso_len:
                hint = "Seated"
            elif torso_len and leg_span_y >= 0.72 * torso_len:
                hint = "Standing still"
            else:
                hint = "Seated"
        elif bottom_y < 0.85 and body_h < 0.50:
            hint = "Seated"
        else:
            hint = "Seated"

    return PoseFeatures(
        person_visible=True,
        pose_landmarks_reliable=True,
        full_body_visible=full_visible,
        head_y=head_y,
        shoulder_center=shoulder_c,
        hip_center=hip_c,
        ankle_center=ankle_c,
        torso_angle_deg=torso_angle_deg,
        torso_length_norm=torso_len,
        body_height_norm=body_h,
        bbox_bottom_y=bottom_y,
        posture_hint=hint,
    )


class _SharedPoseLandmarker:
    """Process-wide PoseLandmarker wrapper to avoid Windows C++ dispatcher handle crashes."""

    def __init__(self, landmarker: object) -> None:
        self.landmarker = landmarker
        self.lock = threading.Lock()

    def detect(self, mp_image: mp.Image):
        with self.lock:
            return self.landmarker.detect(mp_image)


_POSE_CACHE: Dict[str, _SharedPoseLandmarker] = {}
_POSE_CACHE_LOCK = threading.Lock()


class MediaPipePoseEstimator:
    """Thin wrapper over MediaPipe PoseLandmarker (IMAGE mode on downscaled RGB)."""

    def __init__(self, model_path: Path = POSE_MODEL_PATH, detect_width: int = 384) -> None:
        self.model_path = Path(model_path)
        self.detect_width = int(detect_width)
        self._shared_landmarker: Optional[_SharedPoseLandmarker] = None
        self._load_error: Optional[str] = None
        if self.model_path.exists() and self.model_path.stat().st_size > 0:
            key = str(self.model_path.resolve())
            with _POSE_CACHE_LOCK:
                shared = _POSE_CACHE.get(key)
                if shared is None:
                    try:
                        base = mp.tasks.BaseOptions(model_asset_path=key)
                        opts = mp.tasks.vision.PoseLandmarkerOptions(
                            base_options=base,
                            running_mode=mp.tasks.vision.RunningMode.IMAGE,
                            num_poses=1,
                            min_pose_detection_confidence=0.45,
                            min_pose_presence_confidence=0.45,
                            min_tracking_confidence=0.45,
                        )
                        raw = mp.tasks.vision.PoseLandmarker.create_from_options(opts)
                        shared = _SharedPoseLandmarker(raw)
                        _POSE_CACHE[key] = shared
                    except Exception as exc:
                        self._load_error = str(exc)
                        logger.warning("PoseLandmarker failed to load: %s", exc)
                self._shared_landmarker = shared
        else:
            self._load_error = f"Pose model missing at {self.model_path}"

    @property
    def available(self) -> bool:
        return self._shared_landmarker is not None

    def estimate(self, frame_bgr: np.ndarray) -> PoseFeatures:
        """Run MediaPipe Pose on a BGR frame and return normalized PoseFeatures."""
        if self._shared_landmarker is None or frame_bgr is None or frame_bgr.size == 0:
            return PoseFeatures(person_visible=False, pose_landmarks_reliable=False, full_body_visible=False)

        h, w = frame_bgr.shape[:2]
        if w > self.detect_width:
            tw = self.detect_width
            th = max(1, int(round(h * (tw / float(w)))))
            small = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        else:
            small = frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._shared_landmarker.detect(mp_img)
        if not res.pose_landmarks:
            return PoseFeatures(person_visible=False, pose_landmarks_reliable=False, full_body_visible=False)

        pose0 = res.pose_landmarks[0]
        coords = np.array([[lm.x, lm.y, lm.z] for lm in pose0], dtype=np.float32)
        vis = np.array([getattr(lm, "visibility", 1.0) for lm in pose0], dtype=np.float32)
        return extract_pose_features_from_landmarks(coords, vis)

    def close(self) -> None:
        # Process-wide handle stays cached to prevent MediaPipe Windows C++ dispatcher crashes on GC
        self._shared_landmarker = None


class PostureActivityMonitor:
    """Stateful classifier combining MediaPipe Pose displacement and existing rPPG motion."""

    def __init__(
        self,
        *,
        pose_estimator: Optional[object] = None,
        pose_interval_sec: float = 0.12,
        active_vel_threshold: float = 0.085,   # Normalized body displacement per second
        rest_vel_threshold: float = 0.045,     # Hysteresis return-to-rest threshold
        active_confirm_sec: float = 0.6,
        rest_confirm_sec: float = 1.5,
    ) -> None:
        self._pose_estimator = pose_estimator if pose_estimator is not None else MediaPipePoseEstimator()
        self.pose_interval_sec = float(pose_interval_sec)
        self.active_vel_threshold = float(active_vel_threshold)
        self.rest_vel_threshold = float(rest_vel_threshold)
        self.active_confirm_sec = float(active_confirm_sec)
        self.rest_confirm_sec = float(rest_confirm_sec)

        self._last_pose_eval_t: Optional[float] = None
        self._last_pose: PoseFeatures = PoseFeatures(False, False, False)
        self._history: Deque[Tuple[float, Tuple[float, float]]] = deque(maxlen=25)
        self._active_since_t: Optional[float] = None
        self._still_since_t: Optional[float] = None
        self._is_active_state: bool = False
        self._last_update_t: Optional[float] = None

    def close(self) -> None:
        close_fn = getattr(self._pose_estimator, "close", None)
        if callable(close_fn):
            close_fn()

    def _track_anchor(self, feat: PoseFeatures) -> Optional[Tuple[float, float]]:
        if feat.shoulder_center is not None and feat.hip_center is not None:
            return (
                0.5 * (feat.shoulder_center[0] + feat.hip_center[0]),
                0.5 * (feat.shoulder_center[1] + feat.hip_center[1]),
            )
        if feat.shoulder_center is not None:
            return feat.shoulder_center
        if feat.head_y is not None:
            return (0.5, feat.head_y)
        return None

    def update(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        timestamp_s: float,
        rppg_out: Optional[PipelineFrameOutput] = None,
        fall_active: bool = False,
    ) -> PostureStatus:
        """Update posture and activity classification for one frame."""
        dt = max(0.0, float(timestamp_s - self._last_update_t)) if self._last_update_t is not None else 0.0
        dt = min(dt, 2.0)  # Guard against paused gaps inflating active time
        self._last_update_t = float(timestamp_s)

        if frame_bgr is not None and (
            self._last_pose_eval_t is None or (timestamp_s - self._last_pose_eval_t) >= self.pose_interval_sec
        ):
            self._last_pose_eval_t = float(timestamp_s)
            self._last_pose = self._pose_estimator.estimate(frame_bgr)

        feat = self._last_pose
        face_detected = bool(rppg_out is not None and rppg_out.roi_result.face_detected)
        face_motion = float(rppg_out.roi_result.normalized_movement) if (rppg_out is not None and face_detected) else 0.0
        rppg_moving = bool(
            rppg_out is not None
            and face_detected
            and (not rppg_out.quality.motion_usable or rppg_out.quality.frame_unstable)
        )

        anchor = self._track_anchor(feat) if feat.pose_landmarks_reliable else None
        vel_score = 0.0
        if anchor is not None:
            self._history.append((float(timestamp_s), anchor))
            # Compare against anchor ~0.35s ago for smooth velocity estimate
            ref = None
            for ht, hpt in self._history:
                if (timestamp_s - ht) >= 0.25:
                    ref = (ht, hpt)
            if ref is not None and (timestamp_s - ref[0]) > 0.1:
                disp = math.hypot(anchor[0] - ref[1][0], anchor[1] - ref[1][1])
                vel_score = float(disp / (timestamp_s - ref[0]))

        # Determine reliability: full pose reliable OR close-up face tracking reliable
        reliable = bool(feat.pose_landmarks_reliable or face_detected)
        if not reliable:
            self._active_since_t = None
            self._still_since_t = None
            self._is_active_state = False
            return PostureStatus(
                state=STATE_UNKNOWN,
                sub_state="Person not visible / landmarks unreliable",
                classifier_reliable=False,
                full_body_visible=False,
                rppg_allowed=False,
                status_banner="Status Unknown – Person not clearly visible",
                movement_score=0.0,
                active_delta_sec=0.0,
                pose_features=feat,
            )

        motion_high = (vel_score >= self.active_vel_threshold) or rppg_moving
        motion_low = (vel_score <= self.rest_vel_threshold) and (not rppg_moving)

        if motion_high:
            self._still_since_t = None
            if self._active_since_t is None:
                self._active_since_t = float(timestamp_s)
            if (timestamp_s - self._active_since_t) >= self.active_confirm_sec or rppg_moving:
                self._is_active_state = True
        elif motion_low:
            self._active_since_t = None
            if self._still_since_t is None:
                self._still_since_t = float(timestamp_s)
            if (timestamp_s - self._still_since_t) >= self.rest_confirm_sec:
                self._is_active_state = False

        if fall_active:
            return PostureStatus(
                state=STATE_POSSIBLE_FALL,
                sub_state="Sustained low / horizontal posture after sudden drop",
                classifier_reliable=bool(feat.pose_landmarks_reliable and feat.full_body_visible),
                full_body_visible=feat.full_body_visible,
                rppg_allowed=False,
                status_banner="Possible Fall Detected – Caregiver Check Required",
                movement_score=max(vel_score, face_motion),
                active_delta_sec=0.0,
                pose_features=feat,
            )

        if self._is_active_state:
            return PostureStatus(
                state=STATE_ACTIVE,
                sub_state="Walking / Moving around",
                classifier_reliable=reliable,
                full_body_visible=feat.full_body_visible,
                rppg_allowed=False,
                status_banner="In Motion – BPM Measurement Paused",
                movement_score=max(vel_score, face_motion),
                active_delta_sec=dt if reliable else 0.0,
                pose_features=feat,
            )

        sub = feat.posture_hint if feat.pose_landmarks_reliable else "Resting (Close-up Face)"
        return PostureStatus(
            state=STATE_RESTING,
            sub_state=sub,
            classifier_reliable=reliable,
            full_body_visible=feat.full_body_visible,
            rppg_allowed=True,
            status_banner=f"Resting / Stationary ({sub}) — rPPG Enabled",
            movement_score=max(vel_score, face_motion),
            active_delta_sec=0.0,
            pose_features=feat,
        )
