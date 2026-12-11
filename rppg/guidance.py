"""Priority-ordered live user guidance state machine for rPPG."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Deque, Optional, Tuple

import numpy as np

from rppg.quality import BackgroundSample, QualityMetrics
from rppg.roi import FrameROIResult

if TYPE_CHECKING:
    from rppg.estimator import BPMEstimate


@dataclass(frozen=True)
class GuidanceOutput:
    """Single prioritized user instruction with measuring-window progress."""

    state: str
    priority: int
    message: str
    show_bpm: bool
    bpm: Optional[float]
    confidence: float
    warmup_progress: float       # 0.0 -> 1.0 over min_window_sec (8 s)
    window_progress: float       # 0.0 -> 1.0 over active window (12 s / 20 s)
    countdown_sec: float         # remaining seconds until first BPM
    progress_text: str
    stale_bpm: Optional[float] = None
    stale_age_s: Optional[float] = None


MESSAGES = {
    "no_face": "I can't see your face. Look at the camera.",
    "multiple_faces": "Only one person in the frame",
    "face_too_small": "Move closer to the camera.",
    "face_off_center": "Move to the centre of the frame.",
    "too_dark": "Too dark. Face a window or turn on a light in front of you.",
    "overexposed": "Too bright. Move away from direct light or dim your screen.",
    "uneven_light": "Light is behind you or on one side. Face the light.",
    "flickering_light": "Light is flickering. Try a different light or move near a window.",
    "too_much_movement": "Please hold still and keep your head steady.",
    "head_turned": "Face the camera straight.",
    "looking_down": "Look straight at the camera, not down at a phone.",
    "low_signal_quality": "Reading unclear. Stay still a few more seconds.",
    "good": "Good. Measuring... keep still.",
}


def check_face_framing(
    roi_result: FrameROIResult,
    frame_shape: Tuple[int, int],
    *,
    min_width_ratio: float = 0.14,
    min_height_ratio: float = 0.18,
    min_face_size_px: float = 40.0,
    border_margin_ratio: float = 0.02,
    max_center_offset_ratio: float = 0.25,
) -> Tuple[bool, bool]:
    """Check whether detected face is too small/far or off-center/cut off.

    Returns (too_small, off_center_or_cut_off).
    """
    if not roi_result.face_detected or roi_result.landmarks_px is None:
        return False, False

    height, width = frame_shape[:2]
    if width <= 0 or height <= 0:
        return False, False

    lms = roi_result.landmarks_px
    x_min = float(np.min(lms[:, 0]))
    y_min = float(np.min(lms[:, 1]))
    x_max = float(np.max(lms[:, 0]))
    y_max = float(np.max(lms[:, 1]))

    w_ratio = (x_max - x_min) / float(width)
    h_ratio = (y_max - y_min) / float(height)
    too_small = (
        w_ratio < min_width_ratio
        or h_ratio < min_height_ratio
        or roi_result.face_size_px < min_face_size_px
    )

    cut_off = (
        x_min <= border_margin_ratio * width
        or x_max >= (1.0 - border_margin_ratio) * width
        or y_min <= border_margin_ratio * height
        or y_max >= (1.0 - border_margin_ratio) * height
    )

    cx = 0.5 * (x_min + x_max) / float(width)
    cy = 0.5 * (y_min + y_max) / float(height)
    off_center = (
        abs(cx - 0.5) > max_center_offset_ratio
        or abs(cy - 0.5) > max_center_offset_ratio
    )

    return bool(too_small), bool(cut_off or off_center)


class GuidanceStateMachine:
    """Evaluates conditions in strict priority order 1..10 and emits one live message."""

    def __init__(
        self,
        min_window_sec: float = 8.0,
        normal_window_sec: float = 12.0,
        dim_window_sec: float = 20.0,
        min_confidence: float = 0.35,
        recent_motion_sec: float = 1.5,
        max_abs_yaw_deg: float = 30.0,
        max_abs_pitch_deg: float = 25.0,
        max_abs_roll_deg: float = 30.0,
        min_message_dwell_sec: float = 2.0,
    ) -> None:
        self.min_window_sec = float(min_window_sec)
        self.normal_window_sec = float(normal_window_sec)
        self.dim_window_sec = float(dim_window_sec)
        self.min_confidence = float(min_confidence)
        self.recent_motion_sec = float(recent_motion_sec)
        self.max_abs_yaw_deg = float(max_abs_yaw_deg)
        self.max_abs_pitch_deg = float(max_abs_pitch_deg)
        self.max_abs_roll_deg = float(max_abs_roll_deg)
        self.min_message_dwell_sec = max(0.0, float(min_message_dwell_sec))

        # Recent instability events (timestamp_s, reason) for live user feedback.
        self._recent_instability: Deque[Tuple[float, str]] = deque()
        self._last_unstable_ts: Optional[float] = None
        self._last_ts: Optional[float] = None
        self._last_good_bpm: Optional[float] = None
        self._last_good_ts: Optional[float] = None
        self._held_state: Optional[str] = None
        self._held_priority: Optional[int] = None
        self._held_message: Optional[str] = None
        self._held_since_ts: Optional[float] = None

    def reset(self) -> None:
        """Reset recent motion state and held guidance message."""
        self._recent_instability.clear()
        self._last_unstable_ts = None
        self._last_ts = None
        self._last_good_bpm = None
        self._last_good_ts = None
        self._held_state = None
        self._held_priority = None
        self._held_message = None
        self._held_since_ts = None

    def _update_recent_motion(
        self,
        timestamp_s: float,
        quality: Optional[QualityMetrics],
    ) -> Tuple[bool, bool, bool]:
        """Track recent movement/rotation over the last ~1.5 s for live responsiveness."""
        if self._last_ts is not None and timestamp_s < self._last_ts:
            self.reset()
        self._last_ts = timestamp_s

        if quality is not None and quality.frame_unstable:
            self._recent_instability.append((timestamp_s, quality.frame_instability_reason))
            self._last_unstable_ts = timestamp_s

        cutoff = timestamp_s - self.recent_motion_sec
        while self._recent_instability and self._recent_instability[0][0] < cutoff:
            self._recent_instability.popleft()

        move_count = sum(1 for _, r in self._recent_instability if r == "movement")
        rot_count = sum(1 for _, r in self._recent_instability if r in ("rotation", "pose_angle"))
        # Require >= 3 recent movement/rotation frames so a single isolated spike
        # (< 20% window gate) is discarded silently without flashing warnings.
        recent_move = move_count >= 3
        recent_rot = rot_count >= 3
        recently_settled = (
            self._last_unstable_ts is not None
            and (timestamp_s - self._last_unstable_ts) >= self.recent_motion_sec
        )
        return recent_move, recent_rot, recently_settled

    def _build_progress(
        self,
        buffer_duration_s: float,
        quality: Optional[QualityMetrics],
    ) -> Tuple[float, float, float, str]:
        is_dim = bool(quality is not None and quality.dim_light)
        target_window = self.dim_window_sec if is_dim else self.normal_window_sec
        warmup_progress = float(np.clip(buffer_duration_s / self.min_window_sec, 0.0, 1.0))
        window_progress = float(np.clip(buffer_duration_s / target_window, 0.0, 1.0))
        countdown_sec = max(0.0, self.min_window_sec - buffer_duration_s)

        if countdown_sec > 0.05:
            progress_text = f"Measuring window: {countdown_sec:.1f}s remaining ({warmup_progress * 100:.0f}%)"
        else:
            progress_text = (
                f"Window: {min(buffer_duration_s, target_window):.1f}s / "
                f"{target_window:.0f}s ({window_progress * 100:.0f}%)"
            )
        return warmup_progress, window_progress, countdown_sec, progress_text

    def evaluate(
        self,
        *,
        timestamp_s: float,
        frame_shape: Tuple[int, int],
        roi_result: FrameROIResult,
        quality: Optional[QualityMetrics],
        estimate: BPMEstimate,
        bg_sample: Optional[BackgroundSample] = None,
    ) -> GuidanceOutput:
        """Return ONE prioritized GuidanceOutput for the current frame."""
        out = self._evaluate_priority(
            timestamp_s=timestamp_s,
            frame_shape=frame_shape,
            roi_result=roi_result,
            quality=quality,
            estimate=estimate,
            bg_sample=bg_sample,
        )

        # Hold the active message for at least min_message_dwell_sec (default 2s)
        # to avoid visual flicker while keeping telemetry/safety flags live.
        if (
            self._held_state is None
            or self._held_since_ts is None
            or self.min_message_dwell_sec <= 0.0
        ):
            self._held_state = out.state
            self._held_priority = out.priority
            self._held_message = out.message
            self._held_since_ts = float(timestamp_s)
        elif out.state != self._held_state:
            if (float(timestamp_s) - self._held_since_ts) >= self.min_message_dwell_sec:
                self._held_state = out.state
                self._held_priority = out.priority
                self._held_message = out.message
                self._held_since_ts = float(timestamp_s)
            else:
                assert self._held_message is not None and self._held_priority is not None
                out = replace(
                    out,
                    state=self._held_state,
                    priority=self._held_priority,
                    message=self._held_message,
                )

        if out.show_bpm and out.bpm is not None:
            self._last_good_bpm = float(out.bpm)
            self._last_good_ts = float(timestamp_s)
            return out

        stale_bpm = self._last_good_bpm if self._last_good_bpm is not None else estimate.last_good_bpm
        stale_age = (
            max(0.0, float(timestamp_s) - self._last_good_ts)
            if self._last_good_ts is not None
            else estimate.last_good_age_s
        )
        if stale_bpm is not None:
            return replace(out, stale_bpm=stale_bpm, stale_age_s=stale_age)
        return out

    def _evaluate_priority(
        self,
        *,
        timestamp_s: float,
        frame_shape: Tuple[int, int],
        roi_result: FrameROIResult,
        quality: Optional[QualityMetrics],
        estimate: BPMEstimate,
        bg_sample: Optional[BackgroundSample] = None,
    ) -> GuidanceOutput:
        recent_move, recent_rot, recently_settled = self._update_recent_motion(timestamp_s, quality)
        warmup_p, window_p, countdown_s, progress_text = self._build_progress(
            estimate.clean_duration_s if estimate.clean_duration_s > 0.0 else estimate.buffer_duration_s,
            quality,
        )

        # 1. No face found
        if not roi_result.face_detected:
            return GuidanceOutput(
                state="no_face",
                priority=1,
                message=MESSAGES["no_face"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        # 1b. Second face detected (primary face stays locked; warn user)
        if roi_result.num_faces_detected > 1:
            can_show = bool(
                estimate.bpm is not None
                and estimate.confidence >= self.min_confidence
            )
            return GuidanceOutput(
                state="multiple_faces",
                priority=1,
                message=MESSAGES["multiple_faces"],
                show_bpm=can_show,
                bpm=estimate.bpm if can_show else None,
                confidence=float(estimate.confidence) if can_show else 0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        too_small, off_center = check_face_framing(roi_result, frame_shape)

        # 2. Face too far / too small
        if too_small:
            return GuidanceOutput(
                state="face_too_small",
                priority=2,
                message=MESSAGES["face_too_small"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        # 3. Face off centre or cut off
        if off_center:
            return GuidanceOutput(
                state="face_off_center",
                priority=3,
                message=MESSAGES["face_off_center"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        # 4. Too dark (or overexposed)
        if quality is not None and quality.lighting_state == "too_dark":
            return GuidanceOutput(
                state="too_dark",
                priority=4,
                message=MESSAGES["too_dark"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        if quality is not None and quality.lighting_state == "overexposed":
            return GuidanceOutput(
                state="overexposed",
                priority=4,
                message=MESSAGES["overexposed"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        # 5. Uneven light / backlight
        has_backlight = (
            bg_sample is not None
            and quality is not None
            and bg_sample.mean_luma >= 150.0
            and quality.face_brightness < 75.0
            and bg_sample.mean_luma > 2.2 * max(quality.face_brightness, 1.0)
        )
        if (quality is not None and quality.lighting_state == "uneven") or has_backlight:
            return GuidanceOutput(
                state="uneven_light",
                priority=5,
                message=MESSAGES["uneven_light"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        # 6. Flickering light
        if quality is not None and quality.flicker_detected:
            return GuidanceOutput(
                state="flickering_light",
                priority=6,
                message=MESSAGES["flickering_light"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        # 7. Too much movement
        excessive_move = recent_move or (
            not recently_settled
            and quality is not None
            and quality.motion_state == "unstable"
        )
        if excessive_move:
            return GuidanceOutput(
                state="too_much_movement",
                priority=7,
                message=MESSAGES["too_much_movement"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        # 8. Head turned or looking down at a phone
        pose = roi_result.head_pose
        looking_down = pose is not None and abs(pose.pitch) > self.max_abs_pitch_deg
        pose_turned = pose is not None and (
            abs(pose.yaw) > self.max_abs_yaw_deg
            or abs(pose.roll) > self.max_abs_roll_deg
        )
        if looking_down and not pose_turned:
            return GuidanceOutput(
                state="looking_down",
                priority=8,
                message=MESSAGES["looking_down"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )
        if looking_down or pose_turned or recent_rot or (
            not recently_settled
            and quality is not None
            and quality.motion_state == "excessive_rotation"
        ):
            return GuidanceOutput(
                state="head_turned",
                priority=8,
                message=MESSAGES["head_turned"],
                show_bpm=False,
                bpm=None,
                confidence=0.0,
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        # 9. Low signal quality (includes initial warmup before first BPM and low SNR)
        if (
            estimate.bpm is None
            or estimate.status in ("collecting", "insufficient_signal", "no_face", "unstable", "excessive_rotation")
            or estimate.confidence < self.min_confidence
        ):
            return GuidanceOutput(
                state="low_signal_quality",
                priority=9,
                message=MESSAGES["low_signal_quality"],
                show_bpm=False,
                bpm=None,
                confidence=float(estimate.confidence),
                warmup_progress=warmup_p,
                window_progress=window_p,
                countdown_sec=countdown_s,
                progress_text=progress_text,
            )

        # 10. Good
        return GuidanceOutput(
            state="good",
            priority=10,
            message=MESSAGES["good"],
            show_bpm=True,
            bpm=estimate.bpm,
            confidence=float(estimate.confidence),
            warmup_progress=warmup_p,
            window_progress=window_p,
            countdown_sec=0.0,
            progress_text=progress_text,
        )
