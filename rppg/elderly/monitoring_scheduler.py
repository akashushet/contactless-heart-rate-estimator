"""Autonomous zero-touch check-in & scheduler for Passive Elderly Monitoring (Phase 3).

Runs independently of Streamlit page refreshes or browser disconnects inside a dedicated
background `threading.Thread` reading frames from `BackgroundCameraManager`.

Reuses the existing `RPPGPipeline` (GREEN/CHROM/POS, QualityMonitor, FaceROIExtractor)
and `MeasurementSession` (30-60s continuous clean sequence) without inventing a second
BPM estimator or calculating BPM from a single frame.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from rppg.elderly.camera_manager import BackgroundCameraManager
from rppg.elderly.camera_quality import (
    CameraQualityReport,
    assess_camera_quality,
    compute_face_crop_rect,
)
from rppg.elderly.caregiver_settings import (
    list_caregiver_contacts,
    load_person_profile,
)
from rppg.elderly.fall_detector import (
    FALL_ALERT_MESSAGE,
    FallEventDetector,
    FallStatus,
)
from rppg.elderly.inactivity_monitor import (
    INACTIVITY_ALERT_MESSAGE,
    InactivityConfig,
    InactivityMonitor,
    InactivityStatus,
)
from rppg.elderly.incident_manager import (
    CATEGORY_CAMERA_DISCONNECTED,
    CATEGORY_FALL,
    CATEGORY_HIGH_HR,
    CATEGORY_INACTIVITY,
    CATEGORY_LOW_HR,
    CATEGORY_MONITORING_UNAVAILABLE,
    normalize_incident_category,
)
from rppg.elderly.notifier import (
    CaregiverNotifier,
    DispatchResult,
    NotificationPayload,
)
from rppg.elderly.posture_monitor import (
    STATE_ACTIVE,
    STATE_POSSIBLE_FALL,
    STATE_RESTING,
    PostureActivityMonitor,
    PostureStatus,
)
from rppg.elderly.privacy_security import (
    get_monitoring_paused,
    purge_expired_records,
    set_monitoring_paused,
)
from rppg.elderly.service import (
    clear_runtime_heartbeat,
    register_shutdown_hooks,
    write_runtime_heartbeat,
)
from rppg.elderly.storage import (
    append_activity_duration,
    append_elderly_measurement,
    get_consent_state,
    get_latest_incident_epoch,
    list_active_incidents,
    load_measurements_window,
    record_elderly_incident,
)
from rppg.elderly.wellness_trends import (
    BaselineConfig,
    BaselineDriftReport,
    RestingHRAlertConfig,
    RestingHRAlertDecision,
    evaluate_personal_baseline_and_drift,
    evaluate_resting_hr_alert,
)
from rppg.estimator import (
    MeasurementResult,
    MeasurementSession,
    PipelineFrameOutput,
    RPPGPipeline,
    snr_db_to_confidence,
)
from rppg.modes import estimate_breathing_rate_bpm, snr_db_to_bar_ratio

logger = logging.getLogger(__name__)

# Standardized Phase 3 unsuitable / suspension reasons
REASON_FACE_NOT_DETECTED = "Face Not Detected"
REASON_FACE_TOO_FAR = "Face Too Far Away"
REASON_POOR_LIGHTING = "Poor Lighting"
REASON_TOO_MUCH_MOVEMENT = "Too Much Movement"
REASON_INSUFFICIENT_QUALITY = "Insufficient Signal Quality"
REASON_CAMERA_DISCONNECTED = "Camera Disconnected"


@dataclass(frozen=True)
class SchedulerConfig:
    """Caregiver-configurable check-in timing and measurement thresholds."""

    schedule_interval_min: float = 30.0      # Default demonstration check-in interval: 30 min
    retry_delay_sec: float = 60.0            # Retry wait if person absent or unsuitable
    target_clean_sec: float = 30.0           # 30-60s continuous clean capture target
    max_total_sec: float = 60.0
    stable_trigger_sec: float = 2.0          # Continuous stable face required to auto-trigger
    absence_grace_sec: float = 20.0          # Wait before logging missed check-in & retrying later
    min_face_width_px: float = 75.0
    min_valid_roi_pixels: int = 40
    min_segment_snr_db: float = 0.0
    motion_high_threshold: float = 0.045
    motion_low_threshold: float = 0.025
    max_jump_bpm_per_sec: float = 8.0
    digital_zoom_enabled: bool = False
    inactivity_threshold_min: float = 120.0
    active_start_hour: int = 7
    active_end_hour: int = 22
    inactivity_cooldown_min: float = 30.0
    baseline_period_days: int = 14
    min_baseline_readings: int = 5
    hr_low_threshold: float = 50.0
    hr_high_threshold: float = 110.0
    hr_min_confidence: float = 0.65
    hr_min_consecutive_readings: int = 3
    hr_min_persistence_sec: float = 120.0
    hr_cooldown_min: float = 30.0
    hr_alerts_enabled: bool = True
    inactivity_alerts_enabled: bool = True
    fall_alerts_enabled: bool = True
    disconnect_alerts_enabled: bool = True
    allow_snapshot_attachments: bool = False
    snapshot_consent_granted: bool = False
    dashboard_ref: str = "http://localhost:8501"
    owner_mode: str = "embedded"
    monitoring_paused: bool = False


@dataclass(frozen=True)
class ConditionAssessment:
    """Result of Phase 3 suitability gate for starting/continuing rPPG measurement."""

    suitable: bool
    reason: str                    # "Suitable" or one of the standardized REASON_* strings
    face_detected: bool
    face_width_px: float
    valid_roi_pixels: int
    lighting_usable: bool
    motion_usable: bool


@dataclass(frozen=True)
class SchedulerViewSnapshot:
    """Thread-safe snapshot exposed to the Streamlit dashboard."""

    scheduler_running: bool
    phase_state: str               # "STOPPED" | "IDLE_WAITING" | "CHECK_IN_DUE" | "MEASURING"
    latest_frame_bgr: Optional[np.ndarray]
    latest_frame_fps: Optional[float]
    latest_frame_index: int
    latest_out: Optional[PipelineFrameOutput]
    condition: Optional[ConditionAssessment]
    measurement_clean_sec: float
    measurement_target_sec: float
    measurement_elapsed_sec: float
    measurement_paused: bool
    suspension_reason: str
    next_check_in_epoch: Optional[float]
    next_check_in_text: str
    last_completed_status: str
    last_completed_bpm: Optional[float]
    last_completed_time: str
    quality_report: Optional[CameraQualityReport] = None
    digital_zoom_active: bool = False
    digital_zoom_rect: Optional[Tuple[int, int, int, int]] = None
    posture_status: Optional[PostureStatus] = None
    fall_status: Optional[FallStatus] = None
    inactivity_status: Optional[InactivityStatus] = None
    last_respiratory_bpm: Optional[float] = None
    baseline_report: Optional[BaselineDriftReport] = None
    hr_alert_decision: Optional[RestingHRAlertDecision] = None
    last_dispatch_result: Optional[DispatchResult] = None


def evaluate_check_in_conditions(
    out: Optional[PipelineFrameOutput],
    *,
    min_face_width_px: float = 75.0,
    min_valid_roi_pixels: int = 40,
) -> ConditionAssessment:
    """Evaluate Phase 3 suitability rules cleanly using existing ROI + Quality metrics."""
    if out is None or not out.roi_result.face_detected:
        return ConditionAssessment(
            suitable=False,
            reason=REASON_FACE_NOT_DETECTED,
            face_detected=False,
            face_width_px=0.0,
            valid_roi_pixels=0,
            lighting_usable=False,
            motion_usable=False,
        )

    fw = float(out.roi_result.face_width_px)
    valid_px = sum(r.valid_pixels for r in out.roi_result.rois.values()) if out.roi_result.rois else 0
    light_ok = bool(out.quality.lighting_usable)
    motion_ok = bool(out.quality.motion_usable and not out.quality.frame_unstable)

    if fw > 0.0 and fw < float(min_face_width_px):
        return ConditionAssessment(False, REASON_FACE_TOO_FAR, True, fw, valid_px, light_ok, motion_ok)
    if valid_px < int(min_valid_roi_pixels):
        return ConditionAssessment(False, REASON_INSUFFICIENT_QUALITY, True, fw, valid_px, light_ok, motion_ok)
    if not light_ok:
        return ConditionAssessment(False, REASON_POOR_LIGHTING, True, fw, valid_px, light_ok, motion_ok)
    if not motion_ok:
        return ConditionAssessment(False, REASON_TOO_MUCH_MOVEMENT, True, fw, valid_px, light_ok, motion_ok)

    return ConditionAssessment(True, "Suitable", True, fw, valid_px, True, True)


def map_failure_to_standard_reason(result: Optional[MeasurementResult], last_cond: Optional[ConditionAssessment]) -> str:
    """Map MeasurementSession failure strings onto clear Phase 3 standardized reasons."""
    raw = (result.failure_reason if result else "").lower()
    if "face" in raw:
        return REASON_FACE_NOT_DETECTED
    if "dark" in raw or "bright" in raw or "light" in raw or "overexposed" in raw:
        return REASON_POOR_LIGHTING
    if "move" in raw:
        return REASON_TOO_MUCH_MOVEMENT
    if last_cond is not None and not last_cond.suitable:
        return last_cond.reason
    return REASON_INSUFFICIENT_QUALITY


class PassiveMonitoringScheduler:
    """Background passive zero-touch check-in scheduler running independently of UI reruns."""

    def __init__(
        self,
        *,
        db_path: Path,
        camera_manager: BackgroundCameraManager,
        config: Optional[SchedulerConfig] = None,
        pipeline_factory: Optional[Callable[[SchedulerConfig], Any]] = None,
        clock_fn: Callable[[], float] = time.time,
        pose_estimator: Optional[object] = None,
        fall_detector: Optional[FallEventDetector] = None,
        inactivity_monitor: Optional[InactivityMonitor] = None,
        notifier: Optional[CaregiverNotifier] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.camera_manager = camera_manager
        self._cfg = config or SchedulerConfig()
        self._clock_fn = clock_fn
        self._notifier = notifier or CaregiverNotifier(
            db_path=self.db_path,
            env_path=self.db_path.parent.parent / ".env",
            clock_fn=clock_fn,
        )
        self._pipeline_factory = pipeline_factory or (
            lambda c: RPPGPipeline(
                pulse_refresh_sec=1.0,
                motion_high_threshold=c.motion_high_threshold,
                motion_low_threshold=c.motion_low_threshold,
                max_jump_bpm_per_sec=c.max_jump_bpm_per_sec,
                landmark_detect_width=480,
            )
        )

        self._posture_monitor = PostureActivityMonitor(pose_estimator=pose_estimator)
        self._fall_detector = fall_detector or FallEventDetector()
        self._inactivity_monitor = inactivity_monitor or InactivityMonitor(
            InactivityConfig(
                inactivity_threshold_min=self._cfg.inactivity_threshold_min,
                active_start_hour=self._cfg.active_start_hour,
                active_end_hour=self._cfg.active_end_hour,
                cooldown_min=self._cfg.inactivity_cooldown_min,
            )
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._pipeline: Any = None
        self._meas_session: Optional[MeasurementSession] = None
        self._phase_state: str = "STOPPED"
        self._last_frame_idx: int = -1
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_frame_fps: Optional[float] = None
        self._latest_out: Optional[PipelineFrameOutput] = None
        self._last_cond: Optional[ConditionAssessment] = None

        self._stable_since_epoch: Optional[float] = None
        self._due_started_epoch: Optional[float] = None
        self._next_check_epoch: Optional[float] = None
        self._suspension_reason: str = ""
        self._last_completed_status: str = ""
        self._last_completed_bpm: Optional[float] = None
        self._last_completed_time: str = ""
        self._last_disconnect_logged_epoch: float = 0.0
        self._last_zoom_rect: Optional[Tuple[int, int, int, int]] = None
        self._digital_zoom_active: bool = False
        self._last_quality_report: Optional[CameraQualityReport] = None

        self._last_posture_status: Optional[PostureStatus] = None
        self._last_fall_status: Optional[FallStatus] = None
        self._last_inactivity_status: Optional[InactivityStatus] = None
        self._last_respiratory_bpm: Optional[float] = None
        self._resp_ts: List[float] = []
        self._resp_rgb: List[Tuple[float, float, float]] = []
        self._pending_active_sec: float = 0.0
        self._prev_fall_alert: bool = False
        self._prev_inactivity_alert: bool = False
        self._last_baseline_report: Optional[BaselineDriftReport] = None
        self._last_hr_alert_decision: Optional[RestingHRAlertDecision] = None
        self._last_dispatch_result: Optional[DispatchResult] = None
        self._last_heartbeat_epoch: float = 0.0
        self._loop_error_count: int = 0
        self._last_loop_error: str = ""

    def get_config(self) -> SchedulerConfig:
        with self._lock:
            return self._cfg

    def update_config(self, **kwargs) -> SchedulerConfig:
        """Update caregiver schedule / threshold settings without duplicating threads."""
        with self._lock:
            old_motion = (self._cfg.motion_high_threshold, self._cfg.motion_low_threshold, self._cfg.max_jump_bpm_per_sec)
            self._cfg = replace(self._cfg, **kwargs)
            new_motion = (self._cfg.motion_high_threshold, self._cfg.motion_low_threshold, self._cfg.max_jump_bpm_per_sec)
            if not self._cfg.digital_zoom_enabled:
                self._last_zoom_rect = None
                self._digital_zoom_active = False
            self._inactivity_monitor.update_config(
                InactivityConfig(
                    inactivity_threshold_min=self._cfg.inactivity_threshold_min,
                    active_start_hour=self._cfg.active_start_hour,
                    active_end_hour=self._cfg.active_end_hour,
                    cooldown_min=self._cfg.inactivity_cooldown_min,
                )
            )
            if self._pipeline is not None and old_motion != new_motion:
                try:
                    self._pipeline.close()
                except Exception:
                    pass
                self._pipeline = None
            return self._cfg

    def start(self) -> None:
        """Start background scheduler thread idempotently and enforce data retention."""
        register_shutdown_hooks()
        try:
            purge_expired_records(self.db_path)
        except Exception:
            logger.debug("Retention prune skipped on startup.")
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set():
                return
            self._stop_event.clear()
            now = self._clock_fn()
            if self._next_check_epoch is None:
                # Attempt first zero-touch check-in right away when monitoring starts
                self._next_check_epoch = now
            self._cfg = replace(self._cfg, monitoring_paused=get_monitoring_paused(self.db_path))
            self._phase_state = "PAUSED" if self._cfg.monitoring_paused else "IDLE_WAITING"
            t = threading.Thread(
                target=self._loop,
                name="ElderlyPassiveScheduler",
                daemon=True,
            )
            self._thread = t
            t.start()

    def pause(self) -> None:
        """Pause passive monitoring without disconnecting camera hardware."""
        set_monitoring_paused(self.db_path, True)
        with self._lock:
            self._cfg = replace(self._cfg, monitoring_paused=True)
            self._meas_session = None
            self._phase_state = "PAUSED"
            self._suspension_reason = "Monitoring Paused by Caregiver"

    def resume(self) -> None:
        """Resume passive monitoring after caregiver pause."""
        set_monitoring_paused(self.db_path, False)
        with self._lock:
            self._cfg = replace(self._cfg, monitoring_paused=False)
            self._phase_state = "IDLE_WAITING"
            self._suspension_reason = ""
            self._next_check_epoch = self._clock_fn()

    def stop(self) -> None:
        """Stop scheduler thread cleanly and release pipeline resources."""
        self._stop_event.set()
        with self._lock:
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        with self._lock:
            self._thread = None
            self._phase_state = "STOPPED"
            self._meas_session = None
            if self._pipeline is not None:
                try:
                    self._pipeline.close()
                except Exception:
                    pass
                self._pipeline = None
        clear_runtime_heartbeat(self.db_path, expected_pid=os.getpid())

    def _dispatch_alert(
        self,
        *,
        event_category: str,
        incident_id: str,
        now_epoch: float,
        bpm: Optional[float],
        confidence: Optional[float],
        monitoring_status: str,
        cooldown_min: float,
        dedup_key: Optional[str] = None,
        frame_bgr: Optional[np.ndarray] = None,
        cfg: Optional[SchedulerConfig] = None,
        is_test: bool = False,
    ) -> DispatchResult:
        cfg_use = cfg or self.get_config()
        prof = load_person_profile(self.db_path)
        contacts = list_caregiver_contacts(self.db_path)
        snap_bytes: Optional[bytes] = None
        if (
            cfg_use.allow_snapshot_attachments
            and cfg_use.snapshot_consent_granted
            and frame_bgr is not None
            and frame_bgr.size > 0
        ):
            ok_enc, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok_enc:
                snap_bytes = bytes(buf)

        payload = NotificationPayload(
            event_category=event_category,
            person_name=prof.person_name or "Elderly Resident",
            timestamp_str=datetime.fromtimestamp(now_epoch).strftime("%Y-%m-%d %H:%M:%S"),
            latest_valid_bpm=bpm,
            signal_confidence=confidence,
            monitoring_status=monitoring_status,
            dashboard_ref=cfg_use.dashboard_ref,
            incident_id=incident_id,
            snapshot_jpeg=snap_bytes,
        )
        dres = self._notifier.dispatch(
            payload,
            contacts=contacts,
            cooldown_min=cooldown_min,
            dedup_key=dedup_key,
            allow_snapshot_attachments=cfg_use.allow_snapshot_attachments,
            snapshot_consent_granted=cfg_use.snapshot_consent_granted,
            is_test=is_test,
        )
        with self._lock:
            self._last_dispatch_result = dres
        return dres

    def send_test_notification(self) -> DispatchResult:
        """Send (or simulate in DEMO MODE) a caregiver test notification immediately."""
        snap = self.get_view_snapshot()
        return self._dispatch_alert(
            event_category="TEST NOTIFICATION",
            incident_id="",
            now_epoch=self._clock_fn(),
            bpm=snap.last_completed_bpm,
            confidence=(snap.latest_out.guidance.confidence if snap.latest_out else None),
            monitoring_status=f"{snap.phase_state} ({snap.next_check_in_text})",
            cooldown_min=0.0,
            dedup_key=f"TEST:{int(self._clock_fn() * 1000)}",
            frame_bgr=snap.latest_frame_bgr,
            is_test=True,
        )

    def acknowledge_fall(self) -> None:
        with self._lock:
            self._fall_detector.acknowledge()
            if self._last_fall_status is not None:
                self._last_fall_status = replace(self._last_fall_status, acknowledged=True)

    def resolve_fall(self) -> None:
        with self._lock:
            self._fall_detector.resolve()
            self._prev_fall_alert = False
            if self._last_fall_status is not None:
                self._last_fall_status = replace(
                    self._last_fall_status,
                    alert_active=False,
                    acknowledged=False,
                    status_label="Normal",
                    confirm_progress=0.0,
                )

    def acknowledge_inactivity(self) -> None:
        now = self._clock_fn()
        with self._lock:
            self._inactivity_monitor.acknowledge(now)
            self._prev_inactivity_alert = False
            if self._last_inactivity_status is not None:
                self._last_inactivity_status = replace(
                    self._last_inactivity_status,
                    alert_active=False,
                    acknowledged=True,
                    alert_message="",
                    accumulated_still_sec=0.0,
                )

    def trigger_check_in_now(self) -> Tuple[bool, str]:
        """Request an immediate check-in if not paused or already measuring."""
        with self._lock:
            if self._phase_state == "PAUSED":
                return False, "Monitoring is paused by caregiver; resume monitoring before triggering a check-in."
            if self._phase_state == "MEASURING":
                return False, "A passive measurement session is already running; skipping overlapping trigger."
            self._next_check_epoch = self._clock_fn()
            self._due_started_epoch = None
            self._stable_since_epoch = None
            return True, "Scheduled immediate passive check-in."

    def process_step(
        self,
        *,
        now_epoch: float,
        frame_bgr: Optional[np.ndarray],
        frame_timestamp_s: float,
        frame_index: int,
        frame_fps: Optional[float],
        camera_connected: bool,
        camera_label: str,
        consent_granted: bool,
        frame_drops: int = 0,
    ) -> None:
        """Execute one deterministic tick of the passive scheduler state machine (thread-safe & testable)."""
        if not consent_granted:
            with self._lock:
                self._meas_session = None
                self._stable_since_epoch = None
                self._due_started_epoch = None
                self._suspension_reason = "Consent Required"
                self._phase_state = "IDLE_WAITING"
            return

        with self._lock:
            cfg = self._cfg
            if self._next_check_epoch is None:
                self._next_check_epoch = now_epoch

        if cfg.monitoring_paused:
            with self._lock:
                self._meas_session = None
                self._stable_since_epoch = None
                self._due_started_epoch = None
                self._suspension_reason = "Monitoring Paused by Caregiver"
                self._phase_state = "PAUSED"
            return

        # Handle camera disconnect cleanly (and never record 0 BPM)
        if not camera_connected:
            inact_disc = self._inactivity_monitor.update(
                now_epoch=now_epoch,
                camera_connected=False,
                person_visible=False,
                is_moving=False,
            )
            with self._lock:
                self._last_inactivity_status = inact_disc
                was_measuring = self._phase_state == "MEASURING"
                should_log_disc = was_measuring or (
                    self._phase_state == "CHECK_IN_DUE" and (now_epoch - self._last_disconnect_logged_epoch) >= cfg.retry_delay_sec
                )
                if was_measuring or self._phase_state == "CHECK_IN_DUE":
                    self._meas_session = None
                    self._stable_since_epoch = None
                    self._due_started_epoch = None
                    self._phase_state = "IDLE_WAITING"
                    self._next_check_epoch = now_epoch + cfg.retry_delay_sec
                self._suspension_reason = REASON_CAMERA_DISCONNECTED
                if should_log_disc:
                    self._last_disconnect_logged_epoch = now_epoch
                    self._last_completed_status = REASON_CAMERA_DISCONNECTED
                    self._last_completed_bpm = None
                    self._last_completed_time = datetime.fromtimestamp(now_epoch).strftime("%Y-%m-%d %H:%M:%S")
            if should_log_disc:
                append_elderly_measurement(
                    self.db_path,
                    bpm=None,
                    signal_confidence=0.0,
                    confidence_label="Disconnected",
                    duration_sec=0.0,
                    motion_state="UNKNOWN",
                    camera_source=camera_label,
                    is_valid=False,
                    rejection_reason=REASON_CAMERA_DISCONNECTED,
                    epoch_s=now_epoch,
                )
                if cfg.disconnect_alerts_enabled:
                    inc_disc = record_elderly_incident(
                        self.db_path,
                        incident_type=CATEGORY_CAMERA_DISCONNECTED,
                        measurement_value=camera_label,
                        signal_quality="Camera Disconnected",
                        notification_status="New",
                        epoch_s=now_epoch,
                    )
                    self._dispatch_alert(
                        event_category="CAMERA DISCONNECTED",
                        incident_id=inc_disc,
                        now_epoch=now_epoch,
                        bpm=None,
                        confidence=None,
                        monitoring_status=REASON_CAMERA_DISCONNECTED,
                        cooldown_min=max(10.0, float(cfg.inactivity_cooldown_min)),
                        dedup_key="CAMERA DISCONNECTED",
                        frame_bgr=None,
                        cfg=cfg,
                    )
            return

        if frame_bgr is None or frame_index == self._last_frame_idx:
            return

        with self._lock:
            if self._pipeline is None:
                self._pipeline = self._pipeline_factory(cfg)
            pipe = self._pipeline
            prev_zoom_rect = self._last_zoom_rect if cfg.digital_zoom_enabled else None

        proc_frame = frame_bgr
        zoom_offset = (0, 0)
        zoom_active = False
        if cfg.digital_zoom_enabled and prev_zoom_rect is not None:
            x1, y1, x2, y2 = prev_zoom_rect
            fh, fw = frame_bgr.shape[:2]
            if 0 <= x1 < x2 <= fw and 0 <= y1 < y2 <= fh:
                proc_frame = frame_bgr[y1:y2, x1:x2]
                zoom_offset = (x1, y1)
                zoom_active = True

        out: PipelineFrameOutput = pipe.process_frame(proc_frame, frame_timestamp_s)

        # Update anchored digital-zoom crop box in full-frame coordinates for next frame
        next_zoom_rect: Optional[Tuple[int, int, int, int]] = None
        if cfg.digital_zoom_enabled:
            if out.roi_result.face_detected and out.roi_result.landmarks_px is not None:
                lm_full = out.roi_result.landmarks_px.copy()
                lm_full[:, 0] += float(zoom_offset[0])
                lm_full[:, 1] += float(zoom_offset[1])
                next_zoom_rect = compute_face_crop_rect(
                    frame_bgr.shape,
                    lm_full,
                    prev_rect=prev_zoom_rect,
                )
            else:
                # Immediately drop zoom anchor if face leaves crop so full frame re-acquires
                next_zoom_rect = None

        cond_raw = evaluate_check_in_conditions(
            out,
            min_face_width_px=cfg.min_face_width_px,
            min_valid_roi_pixels=cfg.min_valid_roi_pixels,
        )
        q_report = assess_camera_quality(
            proc_frame,
            out,
            fps=float(frame_fps or 0.0),
            frame_drops=int(frame_drops),
            digital_zoom_active=zoom_active,
            min_face_width_px=cfg.min_face_width_px,
            min_roi_pixels=cfg.min_valid_roi_pixels,
        )

        posture_st = self._posture_monitor.update(
            frame_bgr,
            timestamp_s=frame_timestamp_s,
            rppg_out=out,
            fall_active=False,
        )
        fall_st = self._fall_detector.update(posture_st.pose_features, timestamp_s=frame_timestamp_s)
        if not cfg.fall_alerts_enabled and fall_st.alert_active:
            fall_st = replace(fall_st, alert_active=False, status_label="Disabled by Caregiver Settings")
        if fall_st.alert_active:
            posture_st = replace(
                posture_st,
                state=STATE_POSSIBLE_FALL,
                sub_state="Sustained low / horizontal posture after sudden drop",
                rppg_allowed=False,
                status_banner=FALL_ALERT_MESSAGE,
            )
        inact_st = self._inactivity_monitor.update(
            now_epoch=now_epoch,
            camera_connected=True,
            person_visible=bool(posture_st.pose_features.person_visible or out.roi_result.face_detected),
            is_moving=(posture_st.state == STATE_ACTIVE),
        )
        if not cfg.inactivity_alerts_enabled and inact_st.alert_active:
            inact_st = replace(inact_st, alert_active=False, alert_message="", tracking_paused_reason="Alerts Disabled")

        if posture_st.state == STATE_ACTIVE and posture_st.classifier_reliable:
            self._pending_active_sec += posture_st.active_delta_sec
            if self._pending_active_sec >= 5.0:
                append_activity_duration(
                    self.db_path,
                    activity_state=STATE_ACTIVE,
                    duration_sec=self._pending_active_sec,
                    is_reliable=True,
                    epoch_s=now_epoch,
                )
                self._pending_active_sec = 0.0
        elif self._pending_active_sec >= 0.5:
            append_activity_duration(
                self.db_path,
                activity_state=STATE_ACTIVE,
                duration_sec=self._pending_active_sec,
                is_reliable=True,
                epoch_s=now_epoch,
            )
            self._pending_active_sec = 0.0

        if fall_st.alert_active and not self._prev_fall_alert and cfg.fall_alerts_enabled:
            inc_fall = record_elderly_incident(
                self.db_path,
                incident_type=CATEGORY_FALL,
                measurement_value=FALL_ALERT_MESSAGE,
                signal_quality=q_report.confidence_tier,
                notification_status="New",
                epoch_s=now_epoch,
            )
            self._dispatch_alert(
                event_category="POSSIBLE FALL",
                incident_id=inc_fall,
                now_epoch=now_epoch,
                bpm=self._last_completed_bpm,
                confidence=float(out.guidance.confidence),
                monitoring_status=FALL_ALERT_MESSAGE,
                cooldown_min=0.0,
                dedup_key=f"POSSIBLE FALL:{inc_fall}",
                frame_bgr=frame_bgr,
                cfg=cfg,
            )
        self._prev_fall_alert = bool(fall_st.alert_active)

        if inact_st.alert_active and not self._prev_inactivity_alert and cfg.inactivity_alerts_enabled:
            inc_inact = record_elderly_incident(
                self.db_path,
                incident_type=CATEGORY_INACTIVITY,
                measurement_value=f"{inact_st.accumulated_still_sec / 60.0:.0f} min daytime stillness",
                signal_quality=INACTIVITY_ALERT_MESSAGE,
                notification_status="New",
                epoch_s=now_epoch,
            )
            self._dispatch_alert(
                event_category="INACTIVITY",
                incident_id=inc_inact,
                now_epoch=now_epoch,
                bpm=self._last_completed_bpm,
                confidence=float(out.guidance.confidence),
                monitoring_status=INACTIVITY_ALERT_MESSAGE,
                cooldown_min=float(cfg.inactivity_cooldown_min),
                dedup_key="INACTIVITY",
                frame_bgr=frame_bgr,
                cfg=cfg,
            )
        self._prev_inactivity_alert = bool(inact_st.alert_active)

        if posture_st.state in (STATE_ACTIVE, STATE_POSSIBLE_FALL):
            cond = ConditionAssessment(
                suitable=False,
                reason=posture_st.status_banner,
                face_detected=cond_raw.face_detected,
                face_width_px=cond_raw.face_width_px,
                valid_roi_pixels=cond_raw.valid_roi_pixels,
                lighting_usable=cond_raw.lighting_usable,
                motion_usable=False,
            )
            out_for_meas = replace(
                out,
                quality=replace(
                    out.quality,
                    is_usable=False,
                    motion_usable=False,
                    frame_unstable=True,
                    motion_state="moving",
                ),
            )
        else:
            cond = cond_raw
            out_for_meas = out

        record_to_save: Optional[Dict[str, Any]] = None
        with self._lock:
            self._last_frame_idx = frame_index
            self._latest_frame_bgr = proc_frame
            self._latest_frame_fps = frame_fps
            self._latest_out = out
            self._last_cond = cond
            self._last_zoom_rect = next_zoom_rect
            self._digital_zoom_active = zoom_active
            self._last_quality_report = q_report
            self._last_posture_status = posture_st
            self._last_fall_status = fall_st
            self._last_inactivity_status = inact_st

            if self._phase_state == "STOPPED":
                self._phase_state = "IDLE_WAITING"

            # 1. Check whether scheduled time has arrived
            if self._phase_state == "IDLE_WAITING":
                self._resp_ts.clear()
                self._resp_rgb.clear()
                if self._next_check_epoch is not None and now_epoch >= self._next_check_epoch:
                    self._phase_state = "CHECK_IN_DUE"
                    self._due_started_epoch = now_epoch
                    self._stable_since_epoch = now_epoch if cond.suitable else None
                    self._suspension_reason = "" if cond.suitable else cond.reason

            # 2. Automatic face & stability gating before starting a 30-60s MeasurementSession
            elif self._phase_state == "CHECK_IN_DUE":
                if cond.suitable:
                    self._suspension_reason = ""
                    if self._stable_since_epoch is None:
                        self._stable_since_epoch = now_epoch
                    if (now_epoch - self._stable_since_epoch) >= cfg.stable_trigger_sec:
                        # Prevent overlapping sessions cleanly
                        ms = MeasurementSession(
                            target_clean_sec=cfg.target_clean_sec,
                            max_total_sec=cfg.max_total_sec,
                            min_segment_snr_db=cfg.min_segment_snr_db,
                        )
                        ms.start()
                        self._meas_session = ms
                        self._phase_state = "MEASURING"
                        self._stable_since_epoch = None
                        self._resp_ts.clear()
                        self._resp_rgb.clear()
                else:
                    self._stable_since_epoch = None
                    self._suspension_reason = cond.reason
                    if self._due_started_epoch is not None and (now_epoch - self._due_started_epoch) >= cfg.absence_grace_sec:
                        # Person absent or unsuitable past grace window -> log missed slot & retry later
                        self._phase_state = "IDLE_WAITING"
                        self._due_started_epoch = None
                        self._next_check_epoch = now_epoch + cfg.retry_delay_sec
                        self._last_completed_status = f"Missed ({cond.reason})"
                        self._last_completed_bpm = None
                        self._last_completed_time = datetime.fromtimestamp(now_epoch).strftime("%Y-%m-%d %H:%M:%S")
                        record_to_save = {
                            "bpm": None,
                            "signal_confidence": float(out.guidance.confidence),
                            "confidence_label": "Missed",
                            "duration_sec": 0.0,
                            "motion_state": posture_st.state,
                            "camera_source": camera_label,
                            "is_valid": False,
                            "rejection_reason": cond.reason,
                            "epoch_s": now_epoch,
                        }

            # 3. Active 30-60s continuous clean rPPG sequence collection
            elif self._phase_state == "MEASURING":
                ms = self._meas_session
                if ms is None:
                    self._phase_state = "IDLE_WAITING"
                else:
                    if not cond.suitable:
                        self._suspension_reason = cond.reason
                    else:
                        self._suspension_reason = ""
                        if posture_st.state == STATE_RESTING and out.roi_result.rois:
                            roi_obj = out.roi_result.rois.get("forehead") or next(iter(out.roi_result.rois.values()))
                            self._resp_ts.append(float(out.timestamp_s))
                            self._resp_rgb.append(tuple(float(v) for v in roi_obj.mean_rgb))
                    m_state = ms.update(out_for_meas)
                    if m_state in ("completed", "failed"):
                        res = ms.result
                        self._meas_session = None
                        self._phase_state = "IDLE_WAITING"
                        self._due_started_epoch = None

                        if res is not None and res.status == "completed" and res.final_bpm is not None:
                            kept_snrs = [s.snr_db for s in res.segments if s.kept]
                            kept_confs = [snr_db_to_confidence(s_db) for s_db in kept_snrs]
                            mean_conf = float(np.mean(kept_confs)) if kept_confs else float(out.estimate.confidence)
                            mean_snr = float(np.mean(kept_snrs)) if kept_snrs else out.estimate.snr_db
                            _, snr_lbl = snr_db_to_bar_ratio(mean_snr)
                            resp_bpm = (
                                estimate_breathing_rate_bpm(
                                    np.asarray(self._resp_ts, dtype=np.float64),
                                    np.asarray(self._resp_rgb, dtype=np.float64),
                                )
                                if len(self._resp_ts) >= 32
                                else None
                            )
                            self._last_respiratory_bpm = resp_bpm
                            self._next_check_epoch = now_epoch + cfg.schedule_interval_min * 60.0
                            self._suspension_reason = ""
                            self._last_completed_status = "Measurement Successful"
                            self._last_completed_bpm = float(res.final_bpm)
                            self._last_completed_time = datetime.fromtimestamp(now_epoch).strftime("%Y-%m-%d %H:%M:%S")
                            record_to_save = {
                                "bpm": float(res.final_bpm),
                                "signal_confidence": mean_conf,
                                "confidence_label": snr_lbl,
                                "duration_sec": float(res.clean_seconds),
                                "motion_state": posture_st.state,
                                "camera_source": camera_label,
                                "is_valid": True,
                                "rejection_reason": "",
                                "respiratory_bpm": resp_bpm,
                                "epoch_s": now_epoch,
                            }
                        else:
                            rej = map_failure_to_standard_reason(res, cond)
                            self._next_check_epoch = now_epoch + cfg.retry_delay_sec
                            self._suspension_reason = rej
                            self._last_completed_status = f"Measurement Unavailable ({rej})"
                            self._last_completed_bpm = None
                            self._last_completed_time = datetime.fromtimestamp(now_epoch).strftime("%Y-%m-%d %H:%M:%S")
                            record_to_save = {
                                "bpm": None,
                                "signal_confidence": float(out.guidance.confidence),
                                "confidence_label": "Rejected",
                                "duration_sec": float(res.elapsed_seconds if res else 0.0),
                                "motion_state": posture_st.state,
                                "camera_source": camera_label,
                                "is_valid": False,
                                "rejection_reason": rej,
                                "epoch_s": now_epoch,
                            }
                        self._resp_ts.clear()
                        self._resp_rgb.clear()

        if record_to_save is not None:
            append_elderly_measurement(self.db_path, **record_to_save)
            if record_to_save.get("is_valid"):
                rows = load_measurements_window(
                    self.db_path,
                    days_back=cfg.baseline_period_days,
                    now_epoch=now_epoch,
                )
                base_rep = evaluate_personal_baseline_and_drift(
                    rows,
                    now_epoch=now_epoch,
                    config=BaselineConfig(
                        baseline_period_days=cfg.baseline_period_days,
                        min_baseline_readings=cfg.min_baseline_readings,
                    ),
                )
                has_open = any(
                    normalize_incident_category(str(i.get("incident_type") or "")) in (CATEGORY_HIGH_HR, CATEGORY_LOW_HR)
                    for i in list_active_incidents(self.db_path)
                )
                last_hi = get_latest_incident_epoch(self.db_path, CATEGORY_HIGH_HR)
                last_lo = get_latest_incident_epoch(self.db_path, CATEGORY_LOW_HR)
                last_leg = get_latest_incident_epoch(self.db_path, "Resting Heart Rate Screening")
                ep_cands = [e for e in (last_hi, last_lo, last_leg) if e is not None]
                last_hr_ep = max(ep_cands) if ep_cands else None
                hr_dec = evaluate_resting_hr_alert(
                    rows,
                    now_epoch=now_epoch,
                    config=RestingHRAlertConfig(
                        low_bpm_threshold=cfg.hr_low_threshold,
                        high_bpm_threshold=cfg.hr_high_threshold,
                        min_confidence=cfg.hr_min_confidence,
                        min_consecutive_readings=cfg.hr_min_consecutive_readings,
                        min_persistence_sec=cfg.hr_min_persistence_sec,
                        cooldown_min=cfg.hr_cooldown_min,
                    ),
                    last_alert_epoch=last_hr_ep,
                    has_open_hr_incident=has_open,
                )
                if hr_dec.should_alert and hr_dec.trigger_bpm is not None and cfg.hr_alerts_enabled:
                    cat_hr = CATEGORY_HIGH_HR if hr_dec.direction == "High" else CATEGORY_LOW_HR
                    inc_hr = record_elderly_incident(
                        self.db_path,
                        incident_type=cat_hr,
                        measurement_value=f"{hr_dec.trigger_bpm:.1f} BPM ({hr_dec.confirming_count} readings, {hr_dec.persistence_sec / 60.0:.1f} min)",
                        signal_quality=hr_dec.alert_message,
                        notification_status="New",
                        epoch_s=now_epoch,
                    )
                    self._dispatch_alert(
                        event_category="HEART RATE TREND",
                        incident_id=inc_hr,
                        now_epoch=now_epoch,
                        bpm=float(hr_dec.trigger_bpm),
                        confidence=float(out.guidance.confidence),
                        monitoring_status="Monitoring Active",
                        cooldown_min=max(10.0, float(cfg.hr_cooldown_min)),
                        dedup_key="HEART RATE TREND",
                        frame_bgr=frame_bgr,
                        cfg=cfg,
                    )
                with self._lock:
                    self._last_baseline_report = base_rep
                    self._last_hr_alert_decision = hr_dec
            elif not record_to_save.get("is_valid"):
                # Record a deduplicated 'Monitoring unavailable' incident if none open recently
                has_unavail = any(
                    normalize_incident_category(str(i.get("incident_type") or "")) == CATEGORY_MONITORING_UNAVAILABLE
                    for i in list_active_incidents(self.db_path)
                )
                last_unavail = get_latest_incident_epoch(self.db_path, CATEGORY_MONITORING_UNAVAILABLE)
                if not has_unavail and (last_unavail is None or (now_epoch - last_unavail) >= max(300.0, cfg.inactivity_cooldown_min * 60.0)):
                    record_elderly_incident(
                        self.db_path,
                        incident_type=CATEGORY_MONITORING_UNAVAILABLE,
                        measurement_value=str(record_to_save.get("rejection_reason") or "Check-in Unavailable"),
                        signal_quality=q_report.confidence_tier,
                        notification_status="New",
                        epoch_s=now_epoch,
                    )

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                now_ep = self._clock_fn()
                consent = get_consent_state(self.db_path)
                cam_st = self.camera_manager.get_status()
                snap = self.camera_manager.get_latest_frame()

                if not cam_st.worker_alive:
                    # Wait quietly if no camera worker was started yet
                    time.sleep(0.15)
                    continue

                cam_connected = bool(
                    cam_st.connected
                    and snap is not None
                    and (snap.capture_epoch <= 0 or (now_ep - snap.capture_epoch) <= 4.0)
                )
                self.process_step(
                    now_epoch=now_ep,
                    frame_bgr=snap.frame_bgr if snap is not None else None,
                    frame_timestamp_s=snap.timestamp_s if snap is not None else 0.0,
                    frame_index=snap.frame_index if snap is not None else -1,
                    frame_fps=snap.fps if snap is not None else cam_st.fps,
                    camera_connected=cam_connected,
                    camera_label=cam_st.masked_source,
                    consent_granted=consent,
                    frame_drops=cam_st.frame_drops,
                )
                if (now_ep - self._last_heartbeat_epoch) >= 1.0:
                    self._last_heartbeat_epoch = now_ep
                    v_snap = self.get_view_snapshot()
                    write_runtime_heartbeat(
                        self.db_path,
                        owner_mode=self._cfg.owner_mode,
                        pid=os.getpid(),
                        camera_label=cam_st.masked_source,
                        camera_connected=cam_connected,
                        phase_state=v_snap.phase_state,
                        suspension_reason=v_snap.suspension_reason,
                        next_check_in_text=v_snap.next_check_in_text,
                        last_bpm=v_snap.last_completed_bpm,
                        error_count=self._loop_error_count,
                        last_error=self._last_loop_error,
                        now_epoch=now_ep,
                    )
            except Exception as exc:
                self._loop_error_count += 1
                self._last_loop_error = f"{type(exc).__name__}: {exc}"
                self._last_heartbeat_epoch = 0.0
                logger.exception("PassiveMonitoringScheduler step failed.")
            self._stop_event.wait(timeout=0.04)

    def get_view_snapshot(self) -> SchedulerViewSnapshot:
        """Return instant thread-safe snapshot for Streamlit UI without touching capture state."""
        now_ep = self._clock_fn()
        with self._lock:
            alive = bool(self._thread is not None and self._thread.is_alive())
            ms = self._meas_session
            clean_s = float(ms.clean_seconds) if ms is not None else 0.0
            target_s = float(ms.target_clean_sec) if ms is not None else float(self._cfg.target_clean_sec)
            elap_s = float(ms.elapsed_seconds) if ms is not None else 0.0
            paused = bool(ms.paused) if ms is not None else False

            if self._phase_state == "PAUSED":
                next_txt = "Monitoring Paused by Caregiver"
            elif self._phase_state == "MEASURING":
                next_txt = f"Measuring now ({clean_s:.1f}s / {target_s:.0f}s clean)"
            elif self._phase_state == "CHECK_IN_DUE":
                next_txt = (
                    f"Paused/Waiting: {self._suspension_reason}"
                    if self._suspension_reason
                    else "Due now — verifying stable face..."
                )
            elif self._next_check_epoch is not None and alive:
                rem = max(0, int(round(self._next_check_epoch - now_ep)))
                mins, secs = divmod(rem, 60)
                next_txt = f"In {mins}m {secs:02d}s"
            else:
                next_txt = "Paused (scheduler stopped)"

            return SchedulerViewSnapshot(
                scheduler_running=alive,
                phase_state=self._phase_state,
                latest_frame_bgr=self._latest_frame_bgr,
                latest_frame_fps=self._latest_frame_fps,
                latest_frame_index=self._last_frame_idx,
                latest_out=self._latest_out,
                condition=self._last_cond,
                measurement_clean_sec=clean_s,
                measurement_target_sec=target_s,
                measurement_elapsed_sec=elap_s,
                measurement_paused=paused,
                suspension_reason=self._suspension_reason,
                next_check_in_epoch=self._next_check_epoch,
                next_check_in_text=next_txt,
                last_completed_status=self._last_completed_status,
                last_completed_bpm=self._last_completed_bpm,
                last_completed_time=self._last_completed_time,
                quality_report=self._last_quality_report,
                digital_zoom_active=self._digital_zoom_active,
                digital_zoom_rect=self._last_zoom_rect,
                posture_status=self._last_posture_status,
                fall_status=self._last_fall_status,
                inactivity_status=self._last_inactivity_status,
                last_respiratory_bpm=self._last_respiratory_bpm,
                baseline_report=self._last_baseline_report,
                hr_alert_decision=self._last_hr_alert_decision,
                last_dispatch_result=self._last_dispatch_result,
            )


_SCHED_LOCK = threading.Lock()
_SCHEDULERS: Dict[str, PassiveMonitoringScheduler] = {}


def get_monitoring_scheduler(
    db_path: Path,
    camera_manager: BackgroundCameraManager,
) -> PassiveMonitoringScheduler:
    """Return process-wide singleton PassiveMonitoringScheduler keyed by DB path."""
    key = str(Path(db_path).resolve())
    with _SCHED_LOCK:
        sched = _SCHEDULERS.get(key)
        if sched is None:
            sched = PassiveMonitoringScheduler(db_path=db_path, camera_manager=camera_manager)
            _SCHEDULERS[key] = sched
        return sched


def stop_all_monitoring_schedulers() -> None:
    """Stop every active background PassiveMonitoringScheduler cleanly."""
    with _SCHED_LOCK:
        scheds = list(_SCHEDULERS.values())
        _SCHEDULERS.clear()
    for s in scheds:
        s.stop()
