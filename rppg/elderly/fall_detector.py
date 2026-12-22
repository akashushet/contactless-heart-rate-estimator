"""Phase 5 Visual Fall-Event Detector (Experimental Safety Aid).

Implements a separate multi-factor temporal fall detector using tracked
body landmarks (`PoseFeatures`).

Detection requires ALL of:
1. Sudden downward movement of head/shoulders (slow intentional lying down does NOT trigger).
2. Significant posture/orientation shift toward horizontal or collapsed frame height.
3. Floor-level / lower-frame body position.
4. Multi-frame temporal confirmation across consecutive frames & sustained low posture.

Never triggers on a single low-position frame. Provides caregiver Acknowledge and Resolve controls.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from rppg.elderly.posture_monitor import PoseFeatures

FALL_ALERT_MESSAGE = "Possible Fall Detected – Caregiver Check Required"
FALL_DETECTION_DISCLAIMER = (
    "Experimental visual safety feature, not a medically validated fall detector. "
    "A camera cannot detect events outside its field of view; furniture, pets, occlusion, "
    "camera angles, or intentional lying down may affect detection."
)


@dataclass(frozen=True)
class FallDetectorConfig:
    """Thresholds for multi-frame visual fall confirmation."""

    sudden_drop_delta_y: float = 0.14         # Minimum downward normalized Y drop in lookback
    sudden_drop_vel_y_per_s: float = 0.25     # Minimum downward velocity (~25% frame height/s)
    horizontal_angle_deg: float = 50.0        # Torso tilt from vertical indicating horizontal body
    angle_change_deg: float = 28.0            # Sudden torso tilt increase
    low_frame_y_threshold: float = 0.58       # Head/hip lower-frame position threshold (0=top, 1=bottom)
    confirm_duration_sec: float = 1.5         # Sustained low posture required after drop
    confirm_min_frames: int = 5               # Minimum confirming frames (never single-frame)
    drop_memory_sec: float = 3.0              # Window to pair a drop with sustained low posture


@dataclass(frozen=True)
class FallStatus:
    """Current state of the Phase 5 visual fall detector."""

    alert_active: bool
    status_label: str              # "Normal" | "Confirming Posture" | "Possible Fall Detected – Caregiver Check Required"
    acknowledged: bool
    confirm_progress: float        # 0..1 while holding low posture after a sudden drop
    disclaimer: str = FALL_DETECTION_DISCLAIMER


class FallEventDetector:
    """Separate multi-frame visual fall-event state machine."""

    def __init__(self, config: Optional[FallDetectorConfig] = None) -> None:
        self.cfg = config or FallDetectorConfig()
        self._history: Deque[Tuple[float, float, float, Optional[float]]] = deque(maxlen=60)
        self._drop_detected_at: Optional[float] = None
        self._low_posture_since: Optional[float] = None
        self._low_confirm_frames: int = 0
        self._alert_active: bool = False
        self._acknowledged: bool = False

    def acknowledge(self) -> None:
        """Mark active fall event as acknowledged by caregiver."""
        self._acknowledged = True

    def resolve(self) -> None:
        """Clear and resolve the current fall event cleanly."""
        self._alert_active = False
        self._acknowledged = False
        self._drop_detected_at = None
        self._low_posture_since = None
        self._low_confirm_frames = 0

    def _is_low_or_horizontal(self, feat: PoseFeatures) -> bool:
        if not (feat.pose_landmarks_reliable and feat.full_body_visible):
            return False
        head_y = feat.head_y if feat.head_y is not None else 0.0
        hip_y = feat.hip_center[1] if feat.hip_center is not None else 0.0
        angle = feat.torso_angle_deg if feat.torso_angle_deg is not None else 0.0
        collapsed = bool(feat.body_height_norm is not None and feat.body_height_norm < 0.28)
        in_lower_frame = (head_y >= self.cfg.low_frame_y_threshold) or (hip_y >= self.cfg.low_frame_y_threshold + 0.06)
        horizontal = angle >= self.cfg.horizontal_angle_deg
        return bool(in_lower_frame and (horizontal or collapsed))

    def update(self, feat: PoseFeatures, *, timestamp_s: float) -> FallStatus:
        """Evaluate one pose observation and return current fall-event status."""
        if self._alert_active:
            return FallStatus(
                alert_active=True,
                status_label=FALL_ALERT_MESSAGE,
                acknowledged=self._acknowledged,
                confirm_progress=1.0,
            )

        if not (feat.pose_landmarks_reliable and feat.full_body_visible):
            return FallStatus(
                alert_active=False,
                status_label="Normal (Full Body Pose Unavailable)",
                acknowledged=False,
                confirm_progress=0.0,
            )

        ref_y = feat.head_y if feat.head_y is not None else (
            feat.shoulder_center[1] if feat.shoulder_center is not None else 0.0
        )
        hip_y = feat.hip_center[1] if feat.hip_center is not None else ref_y
        angle = feat.torso_angle_deg

        # Check recent lookback (0.2s .. 1.8s ago) for sudden downward displacement & tilt change
        sudden_drop_now = False
        for pt, p_ref_y, _p_hip_y, p_ang in self._history:
            dt = timestamp_s - pt
            if 0.2 <= dt <= 1.8:
                dy = ref_y - p_ref_y
                vel = dy / dt
                ang_delta = (angle - p_ang) if (angle is not None and p_ang is not None) else 0.0
                if dy >= self.cfg.sudden_drop_delta_y and vel >= self.cfg.sudden_drop_vel_y_per_s:
                    if (angle is not None and angle >= self.cfg.horizontal_angle_deg) or ang_delta >= self.cfg.angle_change_deg:
                        sudden_drop_now = True
                        break

        self._history.append((float(timestamp_s), float(ref_y), float(hip_y), angle))

        if sudden_drop_now:
            self._drop_detected_at = float(timestamp_s)

        low_horizontal = self._is_low_or_horizontal(feat)
        if not low_horizontal:
            # Person is upright / recovered -> clear pending drop after grace window
            self._low_posture_since = None
            self._low_confirm_frames = 0
            if self._drop_detected_at is not None and (timestamp_s - self._drop_detected_at) > self.cfg.drop_memory_sec:
                self._drop_detected_at = None
            return FallStatus(
                alert_active=False,
                status_label="Normal",
                acknowledged=False,
                confirm_progress=0.0,
            )

        # Low/horizontal posture only confirms a POSSIBLE FALL if preceded by a sudden drop!
        # Intentional slow lying down has no sudden_drop_now and will NOT trigger here.
        if self._drop_detected_at is None or (timestamp_s - self._drop_detected_at) > (self.cfg.drop_memory_sec + self.cfg.confirm_duration_sec):
            return FallStatus(
                alert_active=False,
                status_label="Low / Horizontal Posture (No Sudden Fall Detected)",
                acknowledged=False,
                confirm_progress=0.0,
            )

        if self._low_posture_since is None:
            self._low_posture_since = float(timestamp_s)
            self._low_confirm_frames = 1
        else:
            self._low_confirm_frames += 1

        sustained_s = float(timestamp_s - self._low_posture_since)
        dur_prog = min(1.0, sustained_s / max(0.2, self.cfg.confirm_duration_sec))
        frm_prog = min(1.0, float(self._low_confirm_frames) / max(1, self.cfg.confirm_min_frames))
        progress = min(dur_prog, frm_prog)

        if sustained_s >= self.cfg.confirm_duration_sec and self._low_confirm_frames >= self.cfg.confirm_min_frames:
            self._alert_active = True
            self._acknowledged = False
            return FallStatus(
                alert_active=True,
                status_label=FALL_ALERT_MESSAGE,
                acknowledged=False,
                confirm_progress=1.0,
            )

        return FallStatus(
            alert_active=False,
            status_label="Confirming Posture",
            acknowledged=False,
            confirm_progress=progress,
        )
