"""Lighting, motion, and stability checks with background subtraction."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np
from scipy import signal

from rppg.roi import FrameROIResult, HeadPose

_EPS = 1e-8


@dataclass(frozen=True)
class BackgroundSample:
    """Mean RGB and luminance sampled from non-face background pixels."""

    mean_rgb: Tuple[float, float, float]
    mean_luma: float
    pixel_count: int


@dataclass(frozen=True)
class MotionCheckResult:
    """Per-frame motion/rotation check and rolling window instability stats."""

    frame_unstable: bool
    reason: str  # "ok", "movement", "rotation", "pose_angle", "face_lost"
    unstable_ratio: float
    unstable_pct: float
    motion_state: str  # "stable", "unstable", "excessive_rotation", "no_face"
    motion_usable: bool
    guidance: str
    smoothed_motion: float = 0.0
    median_motion_1s: float = 0.0


@dataclass(frozen=True)
class QualityMetrics:
    """Combined lighting, noise, flicker, and motion stability diagnostics."""

    face_detected: bool
    face_brightness: float
    face_contrast: float
    noise_level: float
    unevenness: float
    roi_brightness: Dict[str, float]
    flicker_detected: bool
    flicker_freq_hz: Optional[float]
    flicker_strength: float
    dim_light: bool
    lighting_state: str  # "good", "dim", "too_dark", "overexposed", "uneven", "no_face"
    is_usable: bool
    guidance: str
    frame_unstable: bool = False
    frame_instability_reason: str = "ok"
    unstable_ratio: float = 0.0
    unstable_pct: float = 0.0
    motion_state: str = "stable"
    motion_usable: bool = True
    lighting_usable: bool = True
    face_tracking_stability: float = 1.0
    roi_quality_score: float = 1.0
    illumination_stability: float = 1.0
    motion_level: str = "still"  # "still", "minor_movement", "major_movement", "excessive_rotation", "face_lost"


def extract_background_patch(
    frame_bgr: np.ndarray,
    landmarks_px: Optional[np.ndarray],
    face_margin: float = 0.35,
) -> BackgroundSample:
    """Sample non-face background pixels (avoiding face, hair, and upper torso).

    Never modifies frame intensities (no histogram equalization or enhancement).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty.")

    h, w = frame_bgr.shape[:2]
    mask = np.ones((h, w), dtype=bool)

    if landmarks_px is not None and landmarks_px.size > 0:
        x1 = float(np.min(landmarks_px[:, 0]))
        y1 = float(np.min(landmarks_px[:, 1]))
        x2 = float(np.max(landmarks_px[:, 0]))
        y2 = float(np.max(landmarks_px[:, 1]))
        fw = max(1.0, x2 - x1)
        fh = max(1.0, y2 - y1)

        ex1 = max(0, int(math.floor(x1 - face_margin * fw)))
        ex2 = min(w, int(math.ceil(x2 + face_margin * fw)))
        ey1 = max(0, int(math.floor(y1 - face_margin * fh)))
        # Extend downward more to exclude neck/shoulders/shirt movement.
        ey2 = min(h, int(math.ceil(y2 + 0.8 * fh)))
        mask[ey1:ey2, ex1:ex2] = False

    sub_frame = frame_bgr[::2, ::2]
    sub_mask = mask[::2, ::2]
    pixels = sub_frame[sub_mask]

    if pixels.shape[0] < 32:
        border = max(4, min(h, w) // 12)
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:border, :] = True
        border_mask[:, :border] = True
        border_mask[:, -border:] = True
        pixels = frame_bgr[border_mask]

    if pixels.shape[0] == 0:
        return BackgroundSample(mean_rgb=(0.0, 0.0, 0.0), mean_luma=0.0, pixel_count=0)

    pix_f = pixels.astype(np.float64)
    mean_b, mean_g, mean_r = pix_f.mean(axis=0)
    mean_luma = float(0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b)
    return BackgroundSample(
        mean_rgb=(float(mean_r), float(mean_g), float(mean_b)),
        mean_luma=mean_luma,
        pixel_count=int(pixels.shape[0]),
    )


def estimate_spatial_noise(gray_patch: np.ndarray) -> float:
    """Estimate high-frequency camera/shot noise (sigma) via Immerkaer's 3x3 operator."""
    if gray_patch.ndim != 2 or gray_patch.shape[0] < 5 or gray_patch.shape[1] < 5:
        return 0.0

    img = gray_patch.astype(np.float64)
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64)
    resp = cv2.filter2D(img, ddepth=cv2.CV_64F, kernel=kernel, borderType=cv2.BORDER_REFLECT)
    inner = resp[1:-1, 1:-1]
    if inner.size == 0:
        return 0.0
    mad = float(np.median(np.abs(inner)))
    sigma = (1.4826 * mad) / 6.0
    return float(sigma)


def detect_background_flicker(
    timestamps: np.ndarray,
    bg_luma: np.ndarray,
    target_fps: float = 30.0,
    min_ac_rms: float = 0.006,
    min_peak_ratio: float = 0.22,
) -> Tuple[bool, Optional[float], float]:
    """Detect periodic lighting flicker (0.7-4 Hz or 50/100 Hz aliased up to Nyquist)."""
    ts = np.asarray(timestamps, dtype=np.float64)
    vals = np.asarray(bg_luma, dtype=np.float64)
    if ts.size < 32 or vals.size != ts.size or (ts[-1] - ts[0]) < 2.0:
        return False, None, 0.0

    mean_val = float(np.mean(vals))
    if mean_val <= 1.0:
        return False, None, 0.0

    grid_t = np.arange(ts[0], ts[-1] + 1e-9, 1.0 / target_fps, dtype=np.float64)
    if grid_t.size < 32:
        return False, None, 0.0

    _, uniq = np.unique(ts, return_index=True)
    if uniq.size < 16:
        return False, None, 0.0
    uniform_bg = np.interp(grid_t, ts[uniq], vals[uniq])
    rel = (uniform_bg / mean_val) - 1.0
    rel = signal.detrend(rel, type="linear")

    nyquist = 0.5 * target_fps
    sos = signal.butter(4, 0.7 / nyquist, btype="highpass", output="sos")
    padlen = min(3 * (2 * sos.shape[0] + 1), rel.size - 1)
    if padlen < 1 or np.allclose(rel, rel[0], atol=1e-12):
        return False, None, 0.0
    hp = signal.sosfiltfilt(sos, rel, padlen=padlen)

    ac_rms = float(np.std(hp))
    if ac_rms < min_ac_rms:
        return False, None, ac_rms

    nperseg = min(hp.size, max(64, int(round(4.0 * target_fps))))
    noverlap = int(round(0.75 * nperseg))
    if noverlap >= nperseg:
        noverlap = nperseg - 1

    freqs, psd = signal.welch(
        hp,
        fs=target_fps,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=max(1024, nperseg),
        detrend="constant",
    )
    band = (freqs >= 0.7) & (freqs <= 0.48 * target_fps)
    if not np.any(band):
        return False, None, ac_rms

    band_f = freqs[band]
    band_p = psd[band]
    total_p = float(np.sum(band_p))
    if total_p <= 1e-20:
        return False, None, ac_rms

    peak_idx = int(np.argmax(band_p))
    peak_f = float(band_f[peak_idx])
    peak_band = np.abs(band_f - peak_f) <= 0.25
    peak_frac = float(np.sum(band_p[peak_band]) / total_p)

    detected = peak_frac >= min_peak_ratio
    return bool(detected), (peak_f if detected else None), ac_rms


def subtract_background_signal(
    roi_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    max_gain: float = 2.0,
) -> np.ndarray:
    """Cancel global lighting changes by adaptive subtraction of background modulation."""
    roi = np.asarray(roi_rgb, dtype=np.float64)
    bg = np.asarray(bg_rgb, dtype=np.float64)
    if roi.shape != bg.shape or roi.ndim != 2 or roi.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {roi.shape} and {bg.shape}")
    if roi.shape[0] < 4:
        return roi.copy()

    corrected = roi.copy()
    for c in range(3):
        roi_mean = float(np.mean(roi[:, c]))
        bg_mean = float(np.mean(bg[:, c]))
        if roi_mean <= _EPS or bg_mean <= _EPS:
            continue

        r_rel = (roi[:, c] / roi_mean) - 1.0
        b_rel = (bg[:, c] / bg_mean) - 1.0

        b_var = float(np.var(b_rel))
        if b_var <= 1e-10:
            continue

        cov = float(np.mean((r_rel - np.mean(r_rel)) * (b_rel - np.mean(b_rel))))
        beta = float(np.clip(cov / b_var, 0.0, max_gain))
        if beta > 0.0:
            corrected[:, c] = np.maximum(roi[:, c] - beta * roi_mean * b_rel, 1e-3)

    return corrected


class QualityMonitor:
    """Tracks per-second lighting quality and per-frame motion/pose stability."""

    def __init__(
        self,
        too_dark_threshold: float = 25.0,
        dim_threshold: float = 70.0,
        overexposed_threshold: float = 235.0,
        unevenness_threshold: float = 0.65,
        high_noise_threshold: float = 12.0,
        motion_high_threshold: Optional[float] = None,
        motion_low_threshold: Optional[float] = None,
        movement_threshold: float = 0.045,
        movement_rate_threshold: float = 0.90,
        motion_smooth_sec: float = 0.5,
        motion_median_sec: float = 1.0,
        motion_history_sec: Optional[float] = None,
        max_abs_yaw_deg: float = 30.0,
        max_abs_pitch_deg: float = 25.0,
        max_abs_roll_deg: float = 30.0,
        max_rotation_step_deg: float = 8.0,
        max_rotation_rate_deg_s: float = 75.0,
        max_unstable_ratio: float = 0.20,
        eval_interval_sec: float = 1.0,
        history_sec: float = 12.0,
    ) -> None:
        self.too_dark_threshold = float(too_dark_threshold)
        self.dim_threshold = float(dim_threshold)
        self.overexposed_threshold = float(overexposed_threshold)
        self.unevenness_threshold = float(unevenness_threshold)
        self.high_noise_threshold = float(high_noise_threshold)

        high_thr = float(motion_high_threshold if motion_high_threshold is not None else movement_threshold)
        low_thr = float(
            motion_low_threshold
            if motion_low_threshold is not None
            else (0.025 if motion_high_threshold is None and movement_threshold == 0.045 else 0.55 * high_thr)
        )
        self.motion_high_threshold = high_thr
        self.motion_low_threshold = min(low_thr, high_thr)
        self.movement_threshold = self.motion_high_threshold
        self.movement_rate_threshold = float(movement_rate_threshold)
        self.motion_smooth_sec = float(motion_smooth_sec)
        self.motion_median_sec = float(motion_median_sec)

        self.max_abs_yaw_deg = float(max_abs_yaw_deg)
        self.max_abs_pitch_deg = float(max_abs_pitch_deg)
        self.max_abs_roll_deg = float(max_abs_roll_deg)
        self.max_rotation_step_deg = float(max_rotation_step_deg)
        self.max_rotation_rate_deg_s = float(max_rotation_rate_deg_s)
        self.max_unstable_ratio = float(max_unstable_ratio)

        self.eval_interval_sec = float(eval_interval_sec)
        self.history_sec = float(history_sec)
        self.motion_history_sec = (
            float(motion_history_sec)
            if motion_history_sec is not None
            else min(7.0, float(history_sec))
        )

        self._bg_history: Deque[Tuple[float, float, float, float, float]] = deque()
        self._stability_history: Deque[Tuple[float, bool, str]] = deque()
        self._motion_ma_history: Deque[Tuple[float, float]] = deque()
        self._motion_1s_history: Deque[Tuple[float, float]] = deque()
        self._pose_ma_history: Deque[Tuple[float, float, float, float]] = deque()
        self._motion_hysteresis_unstable: bool = False
        self._last_smoothed_motion: float = 0.0
        self._last_median_motion: float = 0.0
        self._prev_pose: Optional[HeadPose] = None
        self._prev_motion_ts: Optional[float] = None
        self._last_dt_s: float = 0.0
        self._last_rotation_step_deg: float = 0.0
        self._last_eval_ts: Optional[float] = None
        self._last_lighting_report: Optional[QualityMetrics] = None

    def reset(self) -> None:
        """Reset cached quality reports, background history, and motion state."""
        self._bg_history.clear()
        self._stability_history.clear()
        self._motion_ma_history.clear()
        self._motion_1s_history.clear()
        self._pose_ma_history.clear()
        self._motion_hysteresis_unstable = False
        self._last_smoothed_motion = 0.0
        self._last_median_motion = 0.0
        self._prev_pose = None
        self._prev_motion_ts = None
        self._last_dt_s = 0.0
        self._last_rotation_step_deg = 0.0
        self._last_eval_ts = None
        self._last_lighting_report = None

    def get_debug_stats(self) -> Dict[str, object]:
        """Return live diagnostic thresholds, deltas, and per-reason instability %."""
        total = len(self._stability_history)
        counts = {"movement": 0, "rotation": 0, "pose_angle": 0, "face_lost": 0}
        for _, unstable, reason in self._stability_history:
            if unstable and reason in counts:
                counts[reason] += 1
        pcts = {k: (100.0 * v / total if total > 0 else 0.0) for k, v in counts.items()}
        return {
            "movement_threshold": self.motion_high_threshold,
            "motion_high_threshold": self.motion_high_threshold,
            "motion_low_threshold": self.motion_low_threshold,
            "smoothed_motion": self._last_smoothed_motion,
            "median_motion_1s": self._last_median_motion,
            "motion_hysteresis_unstable": self._motion_hysteresis_unstable,
            "movement_rate_threshold": self.movement_rate_threshold,
            "max_abs_yaw_deg": self.max_abs_yaw_deg,
            "max_abs_pitch_deg": self.max_abs_pitch_deg,
            "max_abs_roll_deg": self.max_abs_roll_deg,
            "max_rotation_step_deg": self.max_rotation_step_deg,
            "max_rotation_rate_deg_s": self.max_rotation_rate_deg_s,
            "max_unstable_pct": 100.0 * self.max_unstable_ratio,
            "last_dt_s": self._last_dt_s,
            "last_rotation_step_deg": self._last_rotation_step_deg,
            "window_frames": total,
            "reason_pcts": pcts,
        }

    def update_motion(
        self,
        timestamp_s: float,
        roi_result: FrameROIResult,
        window_sec: Optional[float] = None,
    ) -> MotionCheckResult:
        """Evaluate smoothed landmark/rotation stability with 1s median and hysteresis."""
        ts = float(timestamp_s)
        if self._stability_history and ts < self._stability_history[-1][0]:
            self.reset()

        dt = (
            max(1e-3, ts - self._prev_motion_ts)
            if self._prev_motion_ts is not None
            else None
        )
        self._last_dt_s = float(dt) if dt is not None else 0.0
        self._last_rotation_step_deg = 0.0

        frame_unstable = False
        reason = "ok"

        if not roi_result.face_detected:
            frame_unstable = True
            reason = "face_lost"
            self._prev_pose = None
            self._pose_ma_history.clear()
        elif roi_result.tracking_reset:
            # Tracking re-initialized after >0.5 face-width jump; do not flag as motion.
            self._pose_ma_history.clear()
            if roi_result.head_pose is not None:
                p = roi_result.head_pose
                self._pose_ma_history.append((ts, p.yaw, p.pitch, p.roll))
                self._prev_pose = p
            else:
                self._prev_pose = None
        else:
            # 1. Landmark motion: 0.5s moving average -> 1.0s median -> two-threshold hysteresis.
            if roi_result.movement_valid:
                raw_move = float(roi_result.normalized_movement)
                self._motion_ma_history.append((ts, raw_move))
                while self._motion_ma_history and self._motion_ma_history[0][0] < (ts - self.motion_smooth_sec):
                    self._motion_ma_history.popleft()

                smoothed_move = float(np.mean([m for _, m in self._motion_ma_history]))
                self._motion_1s_history.append((ts, smoothed_move))
                while self._motion_1s_history and self._motion_1s_history[0][0] < (ts - self.motion_median_sec):
                    self._motion_1s_history.popleft()

                median_move = float(np.median([m for _, m in self._motion_1s_history]))
                self._last_smoothed_motion = smoothed_move
                self._last_median_motion = median_move

                if self._motion_hysteresis_unstable:
                    if median_move < self.motion_low_threshold:
                        self._motion_hysteresis_unstable = False
                elif median_move > self.motion_high_threshold:
                    self._motion_hysteresis_unstable = True

                if self._motion_hysteresis_unstable:
                    frame_unstable = True
                    reason = "movement"

            # 2. Smoothed head pose (~0.5s moving average) so PnP jitter & small sway are ignored.
            pose = roi_result.head_pose
            if pose is not None:
                self._pose_ma_history.append((ts, pose.yaw, pose.pitch, pose.roll))
                while self._pose_ma_history and self._pose_ma_history[0][0] < (ts - self.motion_smooth_sec):
                    self._pose_ma_history.popleft()

                arr_p = np.asarray(self._pose_ma_history, dtype=np.float64)
                sm_pose = HeadPose(
                    yaw=float(np.mean(arr_p[:, 1])),
                    pitch=float(np.mean(arr_p[:, 2])),
                    roll=float(np.mean(arr_p[:, 3])),
                )
                if (
                    abs(sm_pose.yaw) > self.max_abs_yaw_deg
                    or abs(sm_pose.pitch) > self.max_abs_pitch_deg
                    or abs(sm_pose.roll) > self.max_abs_roll_deg
                ):
                    frame_unstable = True
                    if reason == "ok":
                        reason = "pose_angle"
                elif self._prev_pose is not None:
                    max_delta = max(
                        abs(sm_pose.yaw - self._prev_pose.yaw),
                        abs(sm_pose.pitch - self._prev_pose.pitch),
                        abs(sm_pose.roll - self._prev_pose.roll),
                    )
                    self._last_rotation_step_deg = float(max_delta)
                    if max_delta > self.max_rotation_step_deg or (
                        dt is not None and (max_delta / dt) > self.max_rotation_rate_deg_s
                    ):
                        frame_unstable = True
                        if reason == "ok":
                            reason = "rotation"
                self._prev_pose = sm_pose
            else:
                self._prev_pose = None

        self._prev_motion_ts = ts
        self._stability_history.append((ts, frame_unstable, reason))

        eff_window = float(window_sec) if window_sec is not None else self.motion_history_sec
        cutoff = ts - eff_window
        while self._stability_history and self._stability_history[0][0] < cutoff:
            self._stability_history.popleft()

        total = len(self._stability_history)
        unstable_count = sum(1 for _, u, _ in self._stability_history if u)
        unstable_ratio = float(unstable_count / total) if total > 0 else 0.0
        unstable_pct = 100.0 * unstable_ratio

        if not roi_result.face_detected:
            motion_state = "no_face"
            motion_usable = False
            guidance = "Face lost. Center your face directly in front of the camera."
        elif unstable_ratio > self.max_unstable_ratio:
            # Pick the most common instability cause in the window for clear guidance.
            reasons = [r for _, u, r in self._stability_history if u]
            rot_count = sum(1 for r in reasons if r in ("rotation", "pose_angle"))
            move_count = sum(1 for r in reasons if r == "movement")
            if rot_count > move_count:
                motion_state = "excessive_rotation"
                guidance = (
                    f"Too much head turning ({unstable_pct:.0f}% of frames unstable). "
                    "Look straight at the camera and hold steady."
                )
            else:
                motion_state = "unstable"
                guidance = (
                    f"Too much movement ({unstable_pct:.0f}% of frames unstable). "
                    "Sit still and avoid talking or shaking the camera."
                )
            motion_usable = False
        else:
            motion_state = "stable"
            motion_usable = True
            guidance = ""

        return MotionCheckResult(
            frame_unstable=frame_unstable,
            reason=reason,
            unstable_ratio=unstable_ratio,
            unstable_pct=unstable_pct,
            motion_state=motion_state,
            motion_usable=motion_usable,
            guidance=guidance,
            smoothed_motion=self._last_smoothed_motion,
            median_motion_1s=self._last_median_motion,
        )

    def _compute_face_contrast_and_noise(
        self,
        frame_bgr: np.ndarray,
        roi_result: FrameROIResult,
    ) -> Tuple[float, float]:
        if not roi_result.face_detected or roi_result.landmarks_px is None:
            return 0.0, 0.0

        h, w = frame_bgr.shape[:2]
        lms = roi_result.landmarks_px
        x1 = max(0, int(math.floor(float(np.min(lms[:, 0])))))
        y1 = max(0, int(math.floor(float(np.min(lms[:, 1])))))
        x2 = min(w, int(math.ceil(float(np.max(lms[:, 0])))))
        y2 = min(h, int(math.ceil(float(np.max(lms[:, 1])))))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return 0.0, 0.0

        crop = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        contrast = float(np.std(gray))
        noise = estimate_spatial_noise(gray)
        return contrast, noise

    def _evaluate_lighting(
        self,
        ts: float,
        frame_bgr: np.ndarray,
        roi_result: FrameROIResult,
    ) -> QualityMetrics:
        should_eval = (
            self._last_lighting_report is None
            or self._last_eval_ts is None
            or (ts - self._last_eval_ts) >= self.eval_interval_sec
        )
        if not should_eval and self._last_lighting_report is not None:
            return self._last_lighting_report

        self._last_eval_ts = ts

        if not roi_result.face_detected or not roi_result.rois:
            report = QualityMetrics(
                face_detected=False,
                face_brightness=0.0,
                face_contrast=0.0,
                noise_level=0.0,
                unevenness=0.0,
                roi_brightness={},
                flicker_detected=False,
                flicker_freq_hz=None,
                flicker_strength=0.0,
                dim_light=False,
                lighting_state="no_face",
                is_usable=False,
                guidance="No face detected. Center your face in the camera frame.",
                lighting_usable=False,
            )
            self._last_lighting_report = report
            return report

        roi_lumas: Dict[str, float] = {}
        weights = []
        lumas = []
        for name, roi in roi_result.rois.items():
            if roi.valid_pixels > 0:
                roi_lumas[name] = float(roi.mean_luma)
                weights.append(float(roi.valid_pixels))
                lumas.append(float(roi.mean_luma))

        if not lumas:
            report = QualityMetrics(
                face_detected=True,
                face_brightness=0.0,
                face_contrast=0.0,
                noise_level=0.0,
                unevenness=0.0,
                roi_brightness={},
                flicker_detected=False,
                flicker_freq_hz=None,
                flicker_strength=0.0,
                dim_light=False,
                lighting_state="too_dark",
                is_usable=False,
                guidance="Skin pixels are too dark or saturated. Adjust your lighting.",
                lighting_usable=False,
            )
            self._last_lighting_report = report
            return report

        face_brightness = float(np.average(lumas, weights=weights))
        unevenness = (
            float((max(lumas) - min(lumas)) / max(face_brightness, 1.0))
            if len(lumas) >= 2
            else 0.0
        )
        face_contrast, noise_level = self._compute_face_contrast_and_noise(frame_bgr, roi_result)

        bg_arr = np.asarray(self._bg_history, dtype=np.float64)
        flicker_detected, flicker_freq, flicker_strength = detect_background_flicker(
            bg_arr[:, 0], bg_arr[:, 4]
        )

        dim_light = False
        if face_brightness < self.too_dark_threshold:
            state = "too_dark"
            usable = False
            guidance = "Lighting is too dark. Turn on a room light or face a brighter light source."
        elif face_brightness > self.overexposed_threshold:
            state = "overexposed"
            usable = False
            guidance = "Face is overexposed. Move away from direct bright light or dim your screen."
        elif unevenness > self.unevenness_threshold or (
            len(self._bg_history) > 0
            and self._bg_history[-1][4] >= 150.0
            and face_brightness < 75.0
            and self._bg_history[-1][4] > 2.2 * max(face_brightness, 1.0)
        ):
            state = "uneven"
            usable = False
            guidance = (
                "Lighting on your face is uneven (behind you or on one side). "
                "Face a light source directly instead of sitting sideways or backlit."
            )
        elif face_brightness < self.dim_threshold:
            state = "dim"
            usable = True
            dim_light = True
            if flicker_detected:
                guidance = (
                    "Lighting is dim with noticeable light flicker; using extended averaging. "
                    "Adding steady front light will improve accuracy."
                )
            else:
                guidance = (
                    "Lighting is dim; enlarging skin area and using a longer averaging window. "
                    "Hold still for best accuracy."
                )
        else:
            state = "good"
            usable = True
            if flicker_detected and flicker_freq is not None:
                guidance = (
                    f"Background light flicker detected (~{flicker_freq:.1f} Hz); "
                    "background subtraction active."
                )
            elif noise_level > self.high_noise_threshold:
                guidance = "Camera noise is elevated. Slightly brighter steady light may help."
            else:
                guidance = "Lighting looks good."

        report = QualityMetrics(
            face_detected=True,
            face_brightness=face_brightness,
            face_contrast=face_contrast,
            noise_level=noise_level,
            unevenness=unevenness,
            roi_brightness=roi_lumas,
            flicker_detected=flicker_detected,
            flicker_freq_hz=flicker_freq,
            flicker_strength=flicker_strength,
            dim_light=dim_light,
            lighting_state=state,
            is_usable=usable,
            guidance=guidance,
            lighting_usable=usable,
        )
        self._last_lighting_report = report
        return report

    def update(
        self,
        timestamp_s: float,
        frame_bgr: np.ndarray,
        roi_result: FrameROIResult,
    ) -> Tuple[QualityMetrics, BackgroundSample]:
        """Record background + motion samples and return combined QualityMetrics."""
        ts = float(timestamp_s)
        if self._bg_history and ts < self._bg_history[-1][0]:
            self.reset()

        motion = self.update_motion(ts, roi_result)

        bg = extract_background_patch(frame_bgr, roi_result.landmarks_px)
        # Only append background sample if frame is not severely motion-corrupted
        # (prevents camera-shake artifacts from corrupting background reference).
        if not motion.frame_unstable:
            self._bg_history.append(
                (ts, bg.mean_rgb[0], bg.mean_rgb[1], bg.mean_rgb[2], bg.mean_luma)
            )
            cutoff = ts - self.history_sec
            while self._bg_history and self._bg_history[0][0] < cutoff:
                self._bg_history.popleft()

        light = self._evaluate_lighting(ts, frame_bgr, roi_result)

        # Combine lighting and motion checks; surface most urgent guidance first.
        combined_usable = bool(light.lighting_usable and motion.motion_usable)
        if not roi_result.face_detected:
            guidance = motion.guidance
        elif not motion.motion_usable:
            guidance = motion.guidance
        elif not light.lighting_usable:
            guidance = light.guidance
        else:
            guidance = light.guidance

        avg_roi_q = 0.0
        if roi_result.face_detected and roi_result.rois:
            roi_qs = [float(getattr(r, "quality_score", 1.0)) for r in roi_result.rois.values() if r.valid_pixels > 0]
            if roi_qs:
                avg_roi_q = float(np.mean(roi_qs))

        illum_stab = 1.0
        if not light.lighting_usable:
            illum_stab = 0.15
        elif light.flicker_detected:
            illum_stab = float(np.clip(0.75 - 0.5 * light.flicker_strength, 0.25, 0.75))
        elif light.dim_light or light.unevenness > 0.35:
            illum_stab = float(np.clip(1.0 - light.unevenness, 0.45, 0.90))

        if not roi_result.face_detected:
            motion_lvl = "face_lost"
        elif motion.motion_state == "excessive_rotation":
            motion_lvl = "excessive_rotation"
        elif motion.motion_state == "unstable" or motion.frame_unstable:
            motion_lvl = "major_movement"
        elif motion.median_motion_1s > 0.5 * self.motion_low_threshold:
            motion_lvl = "minor_movement"
        else:
            motion_lvl = "still"

        combined = QualityMetrics(
            face_detected=roi_result.face_detected,
            face_brightness=light.face_brightness,
            face_contrast=light.face_contrast,
            noise_level=light.noise_level,
            unevenness=light.unevenness,
            roi_brightness=light.roi_brightness,
            flicker_detected=light.flicker_detected,
            flicker_freq_hz=light.flicker_freq_hz,
            flicker_strength=light.flicker_strength,
            dim_light=light.dim_light,
            lighting_state=light.lighting_state,
            is_usable=combined_usable,
            guidance=guidance,
            frame_unstable=motion.frame_unstable,
            frame_instability_reason=motion.reason,
            unstable_ratio=motion.unstable_ratio,
            unstable_pct=motion.unstable_pct,
            motion_state=motion.motion_state,
            motion_usable=motion.motion_usable,
            lighting_usable=light.lighting_usable,
            face_tracking_stability=float(getattr(roi_result, "tracking_stability", 1.0)),
            roi_quality_score=avg_roi_q,
            illumination_stability=illum_stab,
            motion_level=motion_lvl,
        )
        return combined, bg
