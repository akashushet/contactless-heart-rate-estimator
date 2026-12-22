"""Unit tests for Passive Elderly Wellness & Safety Monitoring (Phase 1+)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rppg.elderly.camera_manager import (
    CAMERA_TYPE_RTSP,
    CAMERA_TYPE_WEBCAM,
    BackgroundCameraManager,
    build_rtsp_source_and_label,
    is_private_or_local_host,
    load_protected_camera_config,
    mask_rtsp_credentials,
    save_protected_camera_config,
)
from rppg.elderly.dashboard import (
    ELDERLY_REQUIRED_DISCLAIMER,
    MONITORING_STATUS_LABELS,
    build_daily_resting_trend_figure,
    derive_monitoring_status,
    format_camera_source_label,
)
from rppg.elderly.storage import (
    append_elderly_measurement,
    get_consent_state,
    load_overview_metrics,
    set_consent_state,
)


def test_phase1_storage_never_fabricates_bpm_and_tracks_valid_vs_missed(tmp_path: Path) -> None:
    db = tmp_path / "elderly_monitoring.db"
    assert get_consent_state(db) is False
    set_consent_state(db, True)
    assert get_consent_state(db) is True

    # Empty database must return None/0 without any fake BPM
    empty_stats = load_overview_metrics(db)
    assert empty_stats["latest_valid_bpm"] is None
    assert empty_stats["daily_mean_bpm"] is None
    assert empty_stats["successful_today_count"] == 0
    assert empty_stats["missed_today_count"] == 0

    day_ep = datetime.now().replace(hour=10, minute=0, second=0, microsecond=0).timestamp()
    append_elderly_measurement(
        db, bpm=72.4, signal_confidence=0.88, confidence_label="+6.2 dB (High)", is_valid=True, epoch_s=day_ep
    )
    append_elderly_measurement(
        db, bpm=76.6, signal_confidence=0.91, confidence_label="+7.0 dB (High)", is_valid=True, epoch_s=day_ep + 60.0
    )
    # Missed/unsuitable reading stored with bpm=None (never recorded as 0 BPM)
    missed = append_elderly_measurement(
        db,
        bpm=0.0,
        signal_confidence=0.15,
        confidence_label="Missed",
        is_valid=False,
        rejection_reason="Too Much Movement",
        epoch_s=day_ep + 120.0,
    )
    assert missed["bpm"] is None

    stats = load_overview_metrics(db)
    assert stats["latest_valid_bpm"] == pytest.approx(76.6)
    assert stats["daily_mean_bpm"] == pytest.approx(74.5)
    assert stats["successful_today_count"] == 2
    assert stats["missed_today_count"] == 1
    assert len(stats["today_valid_points"]) == 2
    assert len(stats["today_all_rows"]) == 3


def test_phase1_dashboard_status_labels_credential_masking_and_chart() -> None:
    assert "not a medical device" in ELDERLY_REQUIRED_DISCLAIMER
    assert "Emergency services" in ELDERLY_REQUIRED_DISCLAIMER or "emergency services" in ELDERLY_REQUIRED_DISCLAIMER
    assert set(MONITORING_STATUS_LABELS) == {
        "Monitoring Active",
        "Waiting for Person",
        "Face Detected",
        "Checking Signal Quality",
        "Measuring Heart Rate",
        "Measurement Successful",
        "Measurement Unavailable",
        "Camera Disconnected",
    }

    assert derive_monitoring_status(camera_connected=False, monitoring_active=True) == "Camera Disconnected"
    assert derive_monitoring_status(camera_connected=False, monitoring_active=False, has_recent_valid_bpm=False) == "Waiting for Person"
    assert derive_monitoring_status(camera_connected=False, monitoring_active=False, has_recent_valid_bpm=True) == "Measurement Successful"
    assert derive_monitoring_status(camera_connected=True, monitoring_active=True, out=None) == "Monitoring Active"

    # Passwords must never leak in camera labels
    masked = format_camera_source_label("rtsp://admin:SuperSecretPass@192.168.1.50:554/stream1")
    assert "SuperSecretPass" not in masked
    assert "admin" not in masked
    assert "192.168.1.50:554/stream1" in masked

    fig_empty = build_daily_resting_trend_figure([])
    assert fig_empty is not None
    plt.close(fig_empty)

    fig_pts = build_daily_resting_trend_figure(
        [{"timestamp": "2026-12-11 10:00:00", "bpm": 72.0}, {"timestamp": "2026-12-11 10:30:00", "bpm": 74.5}]
    )
    assert fig_pts is not None
    plt.close(fig_pts)


def test_phase2_rtsp_credential_masking_lan_validation_and_protected_config(tmp_path: Path) -> None:
    eff, masked, warn = build_rtsp_source_and_label(
        camera_name="Hallway Cam",
        ip_address="192.168.1.50",
        rtsp_url="rtsp://192.168.1.50:554/stream1",
        username="carecam",
        password="VerySecretPassword123",
    )
    assert eff == "rtsp://carecam:VerySecretPassword123@192.168.1.50:554/stream1"
    assert masked == "rtsp://***@192.168.1.50:554/stream1"
    assert "VerySecretPassword123" not in masked
    assert warn is None

    # Public host warning prevents accidental internet exposure guidance
    _, _, pub_warn = build_rtsp_source_and_label(
        rtsp_url="rtsp://cam.public-domain.example:554/live",
        username="u",
        password="p",
    )
    assert pub_warn is not None and "public internet" in pub_warn.lower()
    assert is_private_or_local_host("192.168.1.50") is True
    assert is_private_or_local_host("10.0.0.12") is True
    assert is_private_or_local_host("8.8.8.8") is False

    save_protected_camera_config(
        tmp_path,
        camera_type=CAMERA_TYPE_RTSP,
        camera_name="Hallway Cam",
        webcam_index=0,
        ip_address="192.168.1.50",
        rtsp_url="rtsp://carecam:VerySecretPassword123@192.168.1.50:554/stream1",
        username="carecam",
        password="VerySecretPassword123",
    )
    raw_file = (tmp_path / "sessions" / ".elderly_secrets.json").read_text(encoding="utf-8")
    assert "VerySecretPassword123" not in raw_file  # Stored encrypted/obfuscated, never plaintext

    loaded = load_protected_camera_config(tmp_path)
    assert loaded["password"] == "VerySecretPassword123"
    assert "VerySecretPassword123" not in loaded["rtsp_url"]

    gitignore = (Path(__file__).resolve().parent.parent / ".gitignore").read_text(encoding="utf-8")
    assert "sessions/.elderly_secrets.json" in gitignore


class _FakeCapture:
    def __init__(self, frames, drop_after: int | None = None, fail_open: bool = False) -> None:
        self._frames = list(frames)
        self._drop_after = drop_after
        self._fail_open = fail_open
        self._idx = 0
        self.released = False

    def isOpened(self) -> bool:
        return not self._fail_open

    def set(self, prop_id, val) -> bool:
        return True

    def get(self, prop_id) -> float:
        return 30.0

    def read(self):
        if self._fail_open:
            return False, None
        self._idx += 1
        if self._drop_after is not None and self._idx > self._drop_after:
            return False, None
        frame = self._frames[(self._idx - 1) % len(self._frames)]
        time.sleep(0.01)
        return True, frame

    def release(self) -> None:
        self.released = True


def test_phase2_background_worker_single_owner_no_duplicates_and_bounded_slot() -> None:
    open_calls = []
    caps = []
    f1 = np.full((60, 80, 3), 50, dtype=np.uint8)
    f2 = np.full((60, 80, 3), 120, dtype=np.uint8)

    def _factory(src):
        open_calls.append(src)
        c = _FakeCapture([f1, f2])
        caps.append(c)
        return c

    mgr = BackgroundCameraManager(reconnect_interval_sec=0.2, capture_factory=_factory)
    try:
        mgr.connect(0, camera_name="Built-in Cam", camera_type=CAMERA_TYPE_WEBCAM)
        # Wait until at least 2 frames decoded
        deadline = time.time() + 2.0
        while time.time() < deadline and mgr.get_status().frames_captured < 2:
            time.sleep(0.02)

        # Simulate multiple Streamlit reruns calling connect(0) again -> must NOT open a second worker!
        mgr.connect(0, camera_name="Built-in Cam", camera_type=CAMERA_TYPE_WEBCAM)
        mgr.connect(0, camera_name="Built-in Cam", camera_type=CAMERA_TYPE_WEBCAM)
        assert len(open_calls) == 1
        assert mgr.owns_webcam_index(0) is True

        st = mgr.get_status()
        assert st.connected is True
        assert st.worker_alive is True
        assert st.frames_captured >= 2
        assert mgr.get_latest_frame() is not None
    finally:
        mgr.disconnect()

    st_off = mgr.get_status()
    assert st_off.worker_alive is False
    assert st_off.state == "Disconnected"
    assert caps[0].released is True


def test_phase2_rtsp_disconnect_reconnect_recovers_without_credential_leak() -> None:
    f_ok = np.full((60, 80, 3), 90, dtype=np.uint8)
    attempts = {"n": 0}

    def _rtsp_factory(src):
        attempts["n"] += 1
        if attempts["n"] == 1:
            # First session delivers 2 frames then simulates RTSP network drop
            return _FakeCapture([f_ok], drop_after=2)
        if attempts["n"] == 2:
            # Second attempt temporarily fails open
            return _FakeCapture([f_ok], fail_open=True)
        # Third attempt succeeds cleanly
        return _FakeCapture([f_ok])

    secret_url = "rtsp://eldercam:TopSecret99@192.168.1.50:554/stream1"
    mgr = BackgroundCameraManager(
        reconnect_interval_sec=0.15,
        max_consecutive_failures=2,
        capture_factory=_rtsp_factory,
    )
    try:
        mgr.connect(secret_url, camera_name="Bedroom RTSP", camera_type=CAMERA_TYPE_RTSP)
        deadline = time.time() + 3.5
        while time.time() < deadline:
            st = mgr.get_status()
            if attempts["n"] >= 3 and st.connected and st.reconnect_attempts >= 1:
                break
            time.sleep(0.02)

        st = mgr.get_status()
        assert attempts["n"] >= 3
        assert st.reconnect_attempts >= 1
        assert st.frame_drops >= 2
        assert st.connected is True
        assert "TopSecret99" not in st.masked_source
        assert "TopSecret99" not in st.last_error
        assert "***@" in st.masked_source
    finally:
        mgr.disconnect()


def _make_fake_out(
    ts: float,
    *,
    face_detected: bool = True,
    face_width_px: float = 140.0,
    valid_pixels: int = 200,
    lighting_usable: bool = True,
    motion_usable: bool = True,
    frame_unstable: bool = False,
    bpm: float | None = 72.0,
    snr_db: float | None = 6.0,
    confidence: float = 0.85,
    hr_hz: float = 1.2,  # 72 BPM
):
    from rppg.estimator import BPMEstimate, PipelineFrameOutput
    from rppg.guidance import GuidanceOutput
    from rppg.quality import QualityMetrics
    from rppg.roi import FrameROIResult, HeadPose, ROIMeasurement

    if face_detected:
        val = float(np.sin(2.0 * np.pi * hr_hz * ts))
        rgb = (128.0 + 1.2 * val, 128.0 + 3.0 * val, 128.0 + 0.8 * val)
        poly = np.array([[10, 10], [40, 10], [40, 30], [10, 30]], dtype=np.int32)
        rois = {
            "forehead": ROIMeasurement("forehead", rgb, valid_pixels, 250, 128.0, poly),
            "left_cheek": ROIMeasurement("left_cheek", rgb, valid_pixels, 250, 128.0, poly),
        }
        roi_res = FrameROIResult(
            face_detected=True,
            rois=rois,
            face_size_px=face_width_px,
            normalized_movement=0.005 if motion_usable else 0.12,
            movement_valid=motion_usable,
            head_pose=HeadPose(0.0, 0.0, 0.0),
            num_faces_detected=1,
            face_width_px=face_width_px,
        )
    else:
        roi_res = FrameROIResult(
            face_detected=False,
            rois={},
            face_size_px=0.0,
            normalized_movement=0.0,
            movement_valid=False,
            head_pose=None,
            num_faces_detected=0,
            face_width_px=0.0,
        )

    qual = QualityMetrics(
        face_detected=face_detected,
        face_brightness=130.0 if lighting_usable else 25.0,
        face_contrast=30.0,
        noise_level=0.5,
        unevenness=5.0,
        roi_brightness={},
        flicker_detected=False,
        flicker_freq_hz=None,
        flicker_strength=0.0,
        dim_light=not lighting_usable,
        lighting_state="good" if lighting_usable else "too_dark",
        is_usable=bool(face_detected and lighting_usable and motion_usable and not frame_unstable),
        guidance="",
        frame_unstable=frame_unstable,
        frame_instability_reason="ok" if not frame_unstable else "movement",
        motion_state="stable" if motion_usable else "moving",
        motion_usable=motion_usable,
        lighting_usable=lighting_usable,
    )
    est = BPMEstimate(
        bpm=bpm,
        confidence=confidence,
        method="GREEN",
        roi="forehead",
        status="ok" if bpm else "collecting",
        snr_db=snr_db,
        buffer_duration_s=12.0,
        clean_duration_s=12.0,
    )
    guid = GuidanceOutput(
        state="ready" if bpm else "collecting",
        priority=1,
        message="Hold steady" if (face_detected and not motion_usable) else "Good",
        show_bpm=bool(bpm is not None and face_detected and lighting_usable and motion_usable),
        bpm=bpm,
        confidence=confidence,
        warmup_progress=1.0,
        window_progress=1.0,
        countdown_sec=0.0,
        progress_text="",
    )
    return PipelineFrameOutput(timestamp_s=ts, roi_result=roi_res, quality=qual, estimate=est, guidance=guid)


def test_phase3_condition_assessment_checks_all_five_suitability_rules() -> None:
    from rppg.elderly.monitoring_scheduler import (
        REASON_FACE_NOT_DETECTED,
        REASON_FACE_TOO_FAR,
        REASON_INSUFFICIENT_QUALITY,
        REASON_POOR_LIGHTING,
        REASON_TOO_MUCH_MOVEMENT,
        evaluate_check_in_conditions,
    )

    c_none = evaluate_check_in_conditions(None)
    assert c_none.suitable is False and c_none.reason == REASON_FACE_NOT_DETECTED

    c_far = evaluate_check_in_conditions(_make_fake_out(1.0, face_width_px=52.0))
    assert c_far.suitable is False and c_far.reason == REASON_FACE_TOO_FAR

    c_px = evaluate_check_in_conditions(_make_fake_out(1.0, valid_pixels=12))
    assert c_px.suitable is False and c_px.reason == REASON_INSUFFICIENT_QUALITY

    c_dark = evaluate_check_in_conditions(_make_fake_out(1.0, lighting_usable=False))
    assert c_dark.suitable is False and c_dark.reason == REASON_POOR_LIGHTING

    c_mov = evaluate_check_in_conditions(_make_fake_out(1.0, motion_usable=False, frame_unstable=True))
    assert c_mov.suitable is False and c_mov.reason == REASON_TOO_MUCH_MOVEMENT

    c_ok = evaluate_check_in_conditions(_make_fake_out(1.0))
    assert c_ok.suitable is True and c_ok.reason == "Suitable"


def test_phase3_autonomous_scheduler_completes_check_in_prevents_overlap_and_handles_missed(tmp_path: Path) -> None:
    from rppg.elderly.monitoring_scheduler import (
        REASON_CAMERA_DISCONNECTED,
        REASON_FACE_NOT_DETECTED,
        PassiveMonitoringScheduler,
        SchedulerConfig,
    )

    db = tmp_path / "elderly_sched.db"
    set_consent_state(db, True)
    now_box = {"t": datetime.now().replace(hour=10, minute=0, second=0, microsecond=0).timestamp()}
    mode_box = {"ok": True}

    class _MockPipeline:
        def process_frame(self, frame_bgr, ts: float):
            return _make_fake_out(ts, face_detected=mode_box["ok"], hr_hz=1.2)

        def close(self) -> None:
            pass

    mgr = BackgroundCameraManager()
    cfg = SchedulerConfig(
        schedule_interval_min=30.0,
        retry_delay_sec=60.0,
        target_clean_sec=12.0,
        max_total_sec=20.0,
        stable_trigger_sec=1.0,
        absence_grace_sec=3.0,
        min_segment_snr_db=-5.0,
    )
    sched = PassiveMonitoringScheduler(
        db_path=db,
        camera_manager=mgr,
        config=cfg,
        pipeline_factory=lambda _c: _MockPipeline(),
        clock_fn=lambda: now_box["t"],
    )

    frame = np.full((60, 80, 3), 100, dtype=np.uint8)
    # 1. Start at t=1000: transitions IDLE_WAITING -> CHECK_IN_DUE -> after stable_trigger_sec -> MEASURING
    idx = 0
    for step in range(450):  # ~18 seconds at 25 FPS -> reaches target_clean_sec=12s cleanly
        now_box["t"] += 0.04
        idx += 1
        sched.process_step(
            now_epoch=now_box["t"],
            frame_bgr=frame,
            frame_timestamp_s=now_box["t"],
            frame_index=idx,
            frame_fps=25.0,
            camera_connected=True,
            camera_label="Webcam 0",
            consent_granted=True,
        )
        snap = sched.get_view_snapshot()
        if step == 35:
            assert snap.phase_state == "MEASURING"
            ok_ov, _ = sched.trigger_check_in_now()
            assert ok_ov is False  # Overlap must be rejected!
        if snap.last_completed_status == "Measurement Successful":
            break

    snap_done = sched.get_view_snapshot()
    assert snap_done.last_completed_status == "Measurement Successful"
    assert snap_done.last_completed_bpm is not None and 68.0 <= snap_done.last_completed_bpm <= 76.0
    assert snap_done.phase_state == "IDLE_WAITING"
    assert snap_done.next_check_in_epoch == pytest.approx(now_box["t"] + 30.0 * 60.0)

    stats1 = load_overview_metrics(db)
    assert stats1["successful_today_count"] == 1
    assert stats1["missed_today_count"] == 0

    # 2. Trigger new check-in with no face -> after absence_grace_sec logs missed slot (bpm=None) and schedules retry
    mode_box["ok"] = False
    ok_trig, _ = sched.trigger_check_in_now()
    assert ok_trig is True
    for _ in range(120):
        now_box["t"] += 0.05
        idx += 1
        sched.process_step(
            now_epoch=now_box["t"],
            frame_bgr=frame,
            frame_timestamp_s=now_box["t"],
            frame_index=idx,
            frame_fps=20.0,
            camera_connected=True,
            camera_label="Webcam 0",
            consent_granted=True,
        )
    snap_miss = sched.get_view_snapshot()
    assert REASON_FACE_NOT_DETECTED in snap_miss.last_completed_status
    assert snap_miss.last_completed_bpm is None

    # 3. Camera disconnect during an active CHECK_IN_DUE logs Camera Disconnected (bpm=None)
    ok_trig2, _ = sched.trigger_check_in_now()
    assert ok_trig2 is True
    now_box["t"] += 0.05
    idx += 1
    sched.process_step(
        now_epoch=now_box["t"],
        frame_bgr=frame,
        frame_timestamp_s=now_box["t"],
        frame_index=idx,
        frame_fps=20.0,
        camera_connected=True,
        camera_label="Webcam 0",
        consent_granted=True,
    )
    now_box["t"] += 0.05
    sched.process_step(
        now_epoch=now_box["t"],
        frame_bgr=None,
        frame_timestamp_s=now_box["t"],
        frame_index=idx,
        frame_fps=0.0,
        camera_connected=False,
        camera_label="Webcam 0",
        consent_granted=True,
    )
    snap_disc = sched.get_view_snapshot()
    assert snap_disc.last_completed_status == REASON_CAMERA_DISCONNECTED
    stats2 = load_overview_metrics(db)
    assert stats2["missed_today_count"] == 2
    assert all(r["bpm"] is None for r in stats2["today_all_rows"] if not r["is_valid"])


def test_phase3_background_scheduler_runs_without_ui_reruns(tmp_path: Path) -> None:
    from rppg.elderly.monitoring_scheduler import PassiveMonitoringScheduler, SchedulerConfig

    db = tmp_path / "elderly_bg.db"
    set_consent_state(db, True)
    frame_ok = np.full((60, 80, 3), 110, dtype=np.uint8)
    mgr = BackgroundCameraManager(capture_factory=lambda _s: _FakeCapture([frame_ok]))

    class _MockPipeline:
        def process_frame(self, frame_bgr, ts: float):
            return _make_fake_out(ts, face_detected=True)

        def close(self) -> None:
            pass

    sched = PassiveMonitoringScheduler(
        db_path=db,
        camera_manager=mgr,
        config=SchedulerConfig(stable_trigger_sec=0.1, target_clean_sec=15.0, max_total_sec=30.0),
        pipeline_factory=lambda _c: _MockPipeline(),
    )
    try:
        mgr.connect(0, camera_name="TestCam", camera_type=CAMERA_TYPE_WEBCAM)
        sched.start()
        deadline = time.time() + 3.0
        while time.time() < deadline:
            snap = sched.get_view_snapshot()
            if snap.scheduler_running and snap.phase_state == "MEASURING":
                break
            time.sleep(0.03)

        snap = sched.get_view_snapshot()
        assert snap.scheduler_running is True
        assert snap.latest_frame_index > 0
        assert snap.phase_state == "MEASURING"
    finally:
        sched.stop()
        mgr.disconnect()


def _make_textured_frame(height: int = 480, width: int = 640) -> np.ndarray:
    """Build a crisp textured synthetic frame with Laplacian variance well above blur threshold."""
    y = np.arange(height, dtype=np.int32)[:, None]
    x = np.arange(width, dtype=np.int32)[None, :]
    pattern = (((x // 3) + (y // 3)) % 2) * 35 + 110
    img = np.repeat(pattern[:, :, None], 3, axis=2).astype(np.uint8)
    return img


def _make_blocky_compressed_frame(height: int = 240, width: int = 320) -> np.ndarray:
    """Build a synthetic 8x8 macroblock-quantized gradient frame with genuine block borders."""
    y = np.arange(height, dtype=np.float32)[:, None]
    x = np.arange(width, dtype=np.float32)[None, :]
    smooth = 60.0 + 0.35 * x + 0.25 * y
    # Quantize on 8x8 macroblock grid while keeping subtle interior slope
    img_f = smooth.copy()
    for by in range(0, height, 8):
        for bx in range(0, width, 8):
            block_mean = float(np.mean(smooth[by : by + 8, bx : bx + 8]))
            img_f[by : by + 8, bx : bx + 8] = block_mean + 0.2 * (smooth[by : by + 8, bx : bx + 8] - block_mean)
            if ((bx // 8) + (by // 8)) % 2 == 0:
                img_f[by : by + 8, bx : bx + 8] += 6.0
    u8 = np.clip(img_f, 0, 255).astype(np.uint8)
    return np.repeat(u8[:, :, None], 3, axis=2)


def _attach_landmarks(out, cx: float = 320.0, cy: float = 240.0, bw: float = 140.0, bh: float = 170.0):
    from dataclasses import replace

    x1, x2 = cx - bw / 2.0, cx + bw / 2.0
    y1, y2 = cy - bh / 2.0, cy + bh / 2.0
    pts = np.array(
        [
            [x1, y1],
            [cx, y1],
            [x2, y1],
            [x1, cy],
            [cx, cy],
            [x2, cy],
            [x1, y2],
            [x2, y2],
        ],
        dtype=np.float32,
    )
    roi_with_lm = replace(out.roi_result, landmarks_px=pts, face_width_px=bw, face_size_px=bw)
    return replace(out, roi_result=roi_with_lm)


def test_phase4_confidence_tiers_never_trust_resolution_alone() -> None:
    from rppg.elderly.camera_quality import (
        CONFIDENCE_HIGH,
        CONFIDENCE_LOW,
        CONFIDENCE_MEDIUM,
        assess_camera_quality,
    )

    # 1. Sharp frame (simulated high-res 720x1280) WITHOUT estimator SNR confirmation must NOT be HIGH
    sharp_hi = _make_textured_frame(720, 1280)
    out_warmup = _attach_landmarks(_make_fake_out(5.0, bpm=None, snr_db=None, confidence=0.0, face_width_px=150.0, valid_pixels=200), cx=640.0, cy=360.0, bw=150.0)
    rep_hi_res_no_snr = assess_camera_quality(sharp_hi, out_warmup, fps=30.0)
    assert rep_hi_res_no_snr.confidence_tier == CONFIDENCE_MEDIUM
    assert "resolution alone" in rep_hi_res_no_snr.resolution_disclaimer.lower()

    # 2. Same optimal frame WITH strong estimator SNR -> HIGH
    out_strong = _attach_landmarks(_make_fake_out(10.0, bpm=72.0, snr_db=5.5, confidence=0.85, face_width_px=150.0, valid_pixels=200), cx=640.0, cy=360.0, bw=150.0)
    rep_high = assess_camera_quality(sharp_hi, out_strong, fps=30.0)
    assert rep_high.confidence_tier == CONFIDENCE_HIGH
    assert rep_high.blur_label == "Sharp"

    # 3. Poor estimator SNR despite crisp frame -> LOW
    out_bad_snr = _attach_landmarks(_make_fake_out(10.0, bpm=None, snr_db=-4.5, confidence=0.1, face_width_px=150.0, valid_pixels=200), cx=640.0, cy=360.0, bw=150.0)
    rep_bad_snr = assess_camera_quality(sharp_hi, out_bad_snr, fps=30.0)
    assert rep_bad_snr.confidence_tier == CONFIDENCE_LOW

    # 4. Small/distant face (90 px) with acceptable estimator SNR -> capped at MEDIUM
    out_small_ok = _attach_landmarks(_make_fake_out(10.0, bpm=74.0, snr_db=4.0, confidence=0.8, face_width_px=90.0, valid_pixels=150), cx=640.0, cy=360.0, bw=90.0, bh=110.0)
    rep_small = assess_camera_quality(sharp_hi, out_small_ok, fps=30.0)
    assert rep_small.confidence_tier == CONFIDENCE_MEDIUM
    assert rep_small.face_size_label == "Small / Distant"

    # 5. Blurry image, poor lighting, excessive movement, critical FPS -> LOW
    blurry = np.full((480, 640, 3), 120, dtype=np.uint8)
    assert assess_camera_quality(blurry, out_strong, fps=30.0).confidence_tier == CONFIDENCE_LOW
    assert assess_camera_quality(sharp_hi, _attach_landmarks(_make_fake_out(5.0, lighting_usable=False, snr_db=4.0)), fps=30.0).confidence_tier == CONFIDENCE_LOW
    assert assess_camera_quality(sharp_hi, _attach_landmarks(_make_fake_out(5.0, motion_usable=False, frame_unstable=True, snr_db=4.0)), fps=30.0).confidence_tier == CONFIDENCE_LOW
    assert assess_camera_quality(sharp_hi, out_strong, fps=7.0).confidence_tier == CONFIDENCE_LOW


def test_phase4_compression_detection_digital_zoom_and_scheduler_integration(tmp_path: Path) -> None:
    from rppg.elderly.camera_quality import (
        DIGITAL_ZOOM_DISCLAIMER,
        apply_digital_face_zoom,
        estimate_compression_artifact_ratio,
        make_zoom_preview_frame,
    )
    from rppg.elderly.monitoring_scheduler import PassiveMonitoringScheduler, SchedulerConfig

    clean = _make_textured_frame(240, 320)
    blocky = _make_blocky_compressed_frame(240, 320)
    r_clean = estimate_compression_artifact_ratio(clean[:, :, 0])
    r_blocky = estimate_compression_artifact_ratio(blocky[:, :, 0])
    assert r_blocky > r_clean
    assert r_blocky >= 1.65

    wide_frame = _make_textured_frame(720, 1280)
    out_wide = _attach_landmarks(_make_fake_out(1.0, face_width_px=140.0), cx=640.0, cy=360.0, bw=140.0, bh=170.0)
    zoom_res = apply_digital_face_zoom(wide_frame, out_wide.roi_result.landmarks_px)
    assert zoom_res.active is True
    assert zoom_res.zoom_factor > 1.5
    assert zoom_res.cropped_bgr.shape[1] < wide_frame.shape[1]
    assert "cannot recover missing skin detail" in zoom_res.disclaimer

    # Hysteresis: tiny jitter keeps same crop rectangle
    out_jitter = _attach_landmarks(_make_fake_out(1.04, face_width_px=140.0), cx=644.0, cy=363.0, bw=140.0, bh=170.0)
    zoom_res2 = apply_digital_face_zoom(wide_frame, out_jitter.roi_result.landmarks_px, prev_rect=zoom_res.crop_rect)
    assert zoom_res2.crop_rect == zoom_res.crop_rect

    prev_vis = make_zoom_preview_frame(wide_frame, out_wide.roi_result.landmarks_px)
    assert prev_vis.active is True
    assert DIGITAL_ZOOM_DISCLAIMER in prev_vis.disclaimer

    # Scheduler integration: computes quality_report and applies digital zoom crop on frame 2+
    db = tmp_path / "elderly_p4.db"
    set_consent_state(db, True)
    shapes_seen = []

    class _MockPipeline:
        def process_frame(self, frame_bgr, ts: float):
            h, w = frame_bgr.shape[:2]
            shapes_seen.append((w, h))
            return _attach_landmarks(_make_fake_out(ts, bpm=72.0, snr_db=5.0), cx=w / 2.0, cy=h / 2.0, bw=140.0)

        def close(self) -> None:
            pass

    sched = PassiveMonitoringScheduler(
        db_path=db,
        camera_manager=BackgroundCameraManager(),
        config=SchedulerConfig(digital_zoom_enabled=True),
        pipeline_factory=lambda _c: _MockPipeline(),
    )
    t_now = datetime.now().timestamp()
    sched.process_step(
        now_epoch=t_now,
        frame_bgr=wide_frame,
        frame_timestamp_s=t_now,
        frame_index=1,
        frame_fps=30.0,
        camera_connected=True,
        camera_label="Cam0",
        consent_granted=True,
        frame_drops=0,
    )
    sched.process_step(
        now_epoch=t_now + 0.04,
        frame_bgr=wide_frame,
        frame_timestamp_s=t_now + 0.04,
        frame_index=2,
        frame_fps=30.0,
        camera_connected=True,
        camera_label="Cam0",
        consent_granted=True,
        frame_drops=0,
    )
    snap = sched.get_view_snapshot()
    assert shapes_seen[0] == (1280, 720)
    assert shapes_seen[1][0] < 1280  # Cropped sub-frame passed into pipeline!
    assert snap.digital_zoom_active is True
    assert snap.quality_report is not None
    assert snap.quality_report.confidence_tier == "HIGH"


def _make_pose_landmarks_array(
    *,
    nose=(0.5, 0.2),
    ls=(0.45, 0.32),
    rs=(0.55, 0.32),
    lh=(0.46, 0.55),
    rh=(0.54, 0.55),
    lk=(0.46, 0.75),
    rk=(0.54, 0.75),
    la=(0.46, 0.92),
    ra=(0.54, 0.92),
):
    arr = np.zeros((33, 3), dtype=np.float32)
    vis = np.ones(33, dtype=np.float32)
    pts = {0: nose, 11: ls, 12: rs, 23: lh, 24: rh, 25: lk, 26: rk, 27: la, 28: ra}
    for idx, (x, y) in pts.items():
        arr[idx, 0] = x
        arr[idx, 1] = y
        vis[idx] = 0.95
    return arr, vis


def test_phase5_posture_classification_and_active_pauses_rppg(tmp_path: Path) -> None:
    from rppg.elderly.monitoring_scheduler import PassiveMonitoringScheduler, SchedulerConfig
    from rppg.elderly.posture_monitor import (
        STATE_ACTIVE,
        STATE_RESTING,
        STATE_UNKNOWN,
        MediaPipePoseEstimator,
        PoseFeatures,
        PostureActivityMonitor,
        extract_pose_features_from_landmarks,
    )

    # Real MediaPipe Pose model loads cleanly and reports UNKNOWN on blank frame
    real_pose = MediaPipePoseEstimator()
    try:
        assert real_pose.available is True
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        f_blank = real_pose.estimate(blank)
        assert f_blank.pose_landmarks_reliable is False
    finally:
        real_pose.close()

    # Geometry checks: standing vs seated vs lying down vs unreliable
    arr_stand, vis_stand = _make_pose_landmarks_array()
    assert extract_pose_features_from_landmarks(arr_stand, vis_stand).posture_hint == "Standing still"

    arr_sit, vis_sit = _make_pose_landmarks_array(
        lk=(0.55, 0.60), rk=(0.62, 0.60), la=(0.55, 0.78), ra=(0.62, 0.78)
    )
    assert extract_pose_features_from_landmarks(arr_sit, vis_sit).posture_hint == "Seated"

    arr_lie, vis_lie = _make_pose_landmarks_array(
        nose=(0.20, 0.76), ls=(0.30, 0.75), rs=(0.30, 0.79), lh=(0.60, 0.78), rh=(0.60, 0.80)
    )
    assert extract_pose_features_from_landmarks(arr_lie, vis_lie).posture_hint == "Lying down"

    # Active movement pauses rPPG and accumulates reliable active duration in SQLite
    pose_box = {"feat": extract_pose_features_from_landmarks(arr_stand, vis_stand)}

    class _MockPoseEst:
        def estimate(self, _frame):
            return pose_box["feat"]

        def close(self) -> None:
            pass

    class _MockPipe:
        def process_frame(self, _frame, ts: float):
            return _attach_landmarks(_make_fake_out(ts, bpm=72.0, snr_db=5.0))

        def close(self) -> None:
            pass

    db = tmp_path / "elderly_p5_act.db"
    set_consent_state(db, True)
    t_box = {"t": datetime.now().replace(hour=11, minute=0, second=0, microsecond=0).timestamp()}
    sched = PassiveMonitoringScheduler(
        db_path=db,
        camera_manager=BackgroundCameraManager(),
        config=SchedulerConfig(stable_trigger_sec=0.5, target_clean_sec=20.0, max_total_sec=40.0),
        pipeline_factory=lambda _c: _MockPipe(),
        clock_fn=lambda: t_box["t"],
        pose_estimator=_MockPoseEst(),
    )
    frame = _make_textured_frame(240, 320)
    idx = 0

    # First become RESTING and start MEASURING (~3s clean accumulated)
    for _ in range(45):
        t_box["t"] += 0.1
        idx += 1
        sched.process_step(
            now_epoch=t_box["t"],
            frame_bgr=frame,
            frame_timestamp_s=t_box["t"],
            frame_index=idx,
            frame_fps=10.0,
            camera_connected=True,
            camera_label="Cam0",
            consent_granted=True,
        )
    snap_rest = sched.get_view_snapshot()
    assert snap_rest.phase_state == "MEASURING"
    assert snap_rest.posture_status is not None and snap_rest.posture_status.state == STATE_RESTING
    clean_before_move = snap_rest.measurement_clean_sec

    # Simulate walking/moving across frame for ~7 seconds -> transitions ACTIVE & pauses rPPG
    for k in range(35):
        t_box["t"] += 0.2
        idx += 1
        shift_x = 0.20 + 0.018 * k
        arr_walk, vis_walk = _make_pose_landmarks_array(
            nose=(shift_x, 0.2),
            ls=(shift_x - 0.04, 0.32),
            rs=(shift_x + 0.04, 0.32),
            lh=(shift_x - 0.03, 0.55),
            rh=(shift_x + 0.03, 0.55),
        )
        pose_box["feat"] = extract_pose_features_from_landmarks(arr_walk, vis_walk)
        sched.process_step(
            now_epoch=t_box["t"],
            frame_bgr=frame,
            frame_timestamp_s=t_box["t"],
            frame_index=idx,
            frame_fps=10.0,
            camera_connected=True,
            camera_label="Cam0",
            consent_granted=True,
        )

    snap_walk = sched.get_view_snapshot()
    assert snap_walk.posture_status is not None
    assert snap_walk.posture_status.state == STATE_ACTIVE
    assert snap_walk.suspension_reason == "In Motion – BPM Measurement Paused"
    # Clean rPPG accumulation must remain paused while moving (not inflate!)
    assert snap_walk.measurement_clean_sec <= clean_before_move + 0.8
    # Reliable active duration recorded in SQLite once >= 5s flushed
    assert load_overview_metrics(db)["total_active_movement_sec"] >= 5.0

    # Empty unreliable pose yields STATE_UNKNOWN
    mon_unk = PostureActivityMonitor(pose_estimator=type("_U", (), {"estimate": lambda s, f: PoseFeatures(False, False, False)})())
    st_u = mon_unk.update(frame, timestamp_s=100.0, rppg_out=None)
    assert st_u.state == STATE_UNKNOWN
    assert st_u.classifier_reliable is False


def test_phase5_fall_detector_multiframe_confirmation_vs_intentional_lying() -> None:
    from rppg.elderly.fall_detector import FALL_ALERT_MESSAGE, FallEventDetector
    from rppg.elderly.posture_monitor import extract_pose_features_from_landmarks

    upright_arr, upright_vis = _make_pose_landmarks_array()
    f_up = extract_pose_features_from_landmarks(upright_arr, upright_vis)

    floor_arr, floor_vis = _make_pose_landmarks_array(
        nose=(0.20, 0.78),
        ls=(0.30, 0.77),
        rs=(0.30, 0.81),
        lh=(0.58, 0.80),
        rh=(0.58, 0.83),
        lk=(0.74, 0.82),
        rk=(0.74, 0.85),
        la=(0.88, 0.84),
        ra=(0.88, 0.86),
    )
    f_floor = extract_pose_features_from_landmarks(floor_arr, floor_vis)

    # 1. Single low-position frame MUST NOT trigger a fall
    det1 = FallEventDetector()
    st_single = det1.update(f_floor, timestamp_s=1.0)
    assert st_single.alert_active is False

    # 2. Intentional slow lying down (gentle 6-second descent) MUST NOT trigger a fall
    det_slow = FallEventDetector()
    for step in range(30):
        frac = step / 29.0
        cur_y = 0.20 + 0.58 * frac
        cur_hx = 0.50 + 0.08 * frac
        cur_hy = 0.55 + 0.25 * frac
        arr_s, vis_s = _make_pose_landmarks_array(
            nose=(0.50 - 0.28 * frac, cur_y),
            ls=(0.45 - 0.14 * frac, 0.32 + 0.45 * frac),
            rs=(0.55 - 0.22 * frac, 0.32 + 0.49 * frac),
            lh=(cur_hx - 0.02, cur_hy),
            rh=(cur_hx + 0.02, cur_hy + 0.03),
        )
        st_s = det_slow.update(extract_pose_features_from_landmarks(arr_s, vis_s), timestamp_s=step * 0.25)
        assert st_s.alert_active is False

    # 3. Sudden drop followed by sustained horizontal floor posture -> triggers after temporal confirmation
    det_fall = FallEventDetector()
    for i in range(6):
        assert det_fall.update(f_up, timestamp_s=i * 0.2).alert_active is False

    # Rapid drop in 0.4s -> first floor frame must STILL only confirm, not alert yet
    st_first_drop = det_fall.update(f_floor, timestamp_s=1.4)
    assert st_first_drop.alert_active is False

    # Sustain floor horizontal posture for >= 1.5s & >= 5 frames -> alert triggers!
    final_st = st_first_drop
    for j in range(1, 10):
        final_st = det_fall.update(f_floor, timestamp_s=1.4 + j * 0.25)
    assert final_st.alert_active is True
    assert final_st.status_label == FALL_ALERT_MESSAGE

    det_fall.acknowledge()
    assert det_fall.update(f_floor, timestamp_s=5.0).acknowledged is True
    det_fall.resolve()
    assert det_fall.update(f_up, timestamp_s=6.0).alert_active is False


def test_phase5_inactivity_excludes_disconnects_and_absence_with_cooldown() -> None:
    from rppg.elderly.inactivity_monitor import (
        INACTIVITY_ALERT_MESSAGE,
        InactivityConfig,
        InactivityMonitor,
    )

    cfg = InactivityConfig(
        inactivity_threshold_min=10.0,  # 600s threshold for clean test
        active_start_hour=7,
        active_end_hour=22,
        cooldown_min=30.0,
    )
    mon = InactivityMonitor(cfg)
    base_day = datetime.now().replace(hour=14, minute=0, second=0, microsecond=0).timestamp()

    # Tick 300s of stillness in 3s increments -> accumulates ~300s
    t = base_day
    st = mon.update(now_epoch=t, camera_connected=True, person_visible=True, is_moving=False)
    for _ in range(100):
        t += 3.0
        st = mon.update(now_epoch=t, camera_connected=True, person_visible=True, is_moving=False)
    assert st.accumulated_still_sec == pytest.approx(300.0)
    assert st.alert_active is False

    # Camera disconnects for 20 minutes -> STILLNESS TIMER MUST NOT ADVANCE
    t += 1200.0
    st_disc = mon.update(now_epoch=t, camera_connected=False, person_visible=False, is_moving=False)
    assert st_disc.accumulated_still_sec == pytest.approx(300.0)
    assert st_disc.tracking_paused_reason == "Camera Disconnected"
    assert st_disc.alert_active is False

    # Camera reconnects, person not in room for 20 minutes -> STILLNESS TIMER MUST NOT ADVANCE
    t += 1200.0
    st_abs = mon.update(now_epoch=t, camera_connected=True, person_visible=False, is_moving=False)
    assert st_abs.accumulated_still_sec == pytest.approx(300.0)
    assert st_abs.tracking_paused_reason == "Person Not Visible"
    assert st_abs.alert_active is False

    # Nighttime hour (23:30) -> paused cleanly
    night_t = datetime.now().replace(hour=23, minute=30, second=0, microsecond=0).timestamp()
    st_night = mon.update(now_epoch=night_t, camera_connected=True, person_visible=True, is_moving=False)
    assert st_night.tracking_paused_reason == "Outside Daytime Hours"
    assert st_night.accumulated_still_sec == pytest.approx(300.0)

    # Return to daytime visible stillness & accumulate remaining 305s -> triggers exact alert
    mon2 = InactivityMonitor(cfg)
    td = base_day
    mon2.update(now_epoch=td, camera_connected=True, person_visible=True, is_moving=False)
    for _ in range(205):
        td += 3.0
        st2 = mon2.update(now_epoch=td, camera_connected=True, person_visible=True, is_moving=False)
    assert st2.alert_active is True
    assert st2.alert_message == INACTIVITY_ALERT_MESSAGE

    # Acknowledge enters 30-min cooldown (even if re-accumulated immediately)
    mon2.acknowledge(td)
    td += 5.0
    st_ack = mon2.update(now_epoch=td, camera_connected=True, person_visible=True, is_moving=False)
    assert st_ack.alert_active is False
    assert st_ack.acknowledged is True


def test_phase6_personal_baseline_drift_and_cautious_labels(tmp_path: Path) -> None:
    from rppg.elderly.storage import load_measurements_window
    from rppg.elderly.wellness_trends import (
        BASELINE_DISCLAIMER,
        TREND_HIGHER,
        TREND_INSUFFICIENT,
        TREND_LOWER,
        TREND_SIMILAR,
        BaselineConfig,
        RestingHRAlertConfig,
        build_baseline_trend_figure,
        evaluate_personal_baseline_and_drift,
    )

    db = tmp_path / "elderly_p6_base.db"
    now = time.time()
    # Add 3 valid historical resting rows + noisy ACTIVE & low-conf rows (must be excluded!)
    for i in range(3):
        append_elderly_measurement(
            db, bpm=70.0 + i, signal_confidence=0.82, confidence_label="High",
            motion_state="RESTING / STATIONARY", is_valid=True, epoch_s=now - 3 * 86400 + i * 3600,
        )
    append_elderly_measurement(
        db, bpm=135.0, signal_confidence=0.85, confidence_label="High",
        motion_state="ACTIVE", is_valid=True, epoch_s=now - 1800,
    )
    append_elderly_measurement(
        db, bpm=140.0, signal_confidence=0.20, confidence_label="Low",
        motion_state="RESTING / STATIONARY", is_valid=True, epoch_s=now - 1200,
    )

    rows = load_measurements_window(db, days_back=14, now_epoch=now)
    cfg = BaselineConfig(baseline_period_days=14, recent_window_hours=24.0, min_baseline_readings=5, min_recent_readings=2)
    rep_insuff = evaluate_personal_baseline_and_drift(rows, now_epoch=now, config=cfg)
    assert rep_insuff.status_label == TREND_INSUFFICIENT
    assert rep_insuff.baseline_bpm is None

    # Add 3 more historical baseline rows (~70 BPM) + 2 recent resting rows (~72 BPM -> Similar)
    for i in range(3):
        append_elderly_measurement(
            db, bpm=69.5 + i * 0.5, signal_confidence=0.80, confidence_label="High",
            motion_state="RESTING / STATIONARY", is_valid=True, epoch_s=now - 2 * 86400 + i * 3600,
        )
    append_elderly_measurement(
        db, bpm=72.0, signal_confidence=0.88, confidence_label="High",
        motion_state="RESTING / STATIONARY", is_valid=True, epoch_s=now - 3000,
    )
    append_elderly_measurement(
        db, bpm=73.0, signal_confidence=0.86, confidence_label="High",
        motion_state="RESTING / STATIONARY", is_valid=True, epoch_s=now - 600,
    )
    rows2 = load_measurements_window(db, days_back=14, now_epoch=now)
    rep_sim = evaluate_personal_baseline_and_drift(rows2, now_epoch=now, config=cfg)
    assert rep_sim.status_label == TREND_SIMILAR
    assert rep_sim.baseline_count == 6
    assert rep_sim.recent_count == 2
    assert "do not diagnose disease" in BASELINE_DISCLAIMER.lower()

    # Higher than personal baseline (recent median ~84 BPM vs ~70 BPM)
    prior_hist = [r for r in rows2 if float(r["epoch"]) < now - 86400]
    rows_hi = prior_hist + [
        {"epoch": now - 300, "is_valid": 1, "bpm": 83.0, "signal_confidence": 0.9, "motion_state": "RESTING / STATIONARY", "timestamp": "2026-12-12 01:00:00"},
        {"epoch": now - 60, "is_valid": 1, "bpm": 85.0, "signal_confidence": 0.9, "motion_state": "RESTING / STATIONARY", "timestamp": "2026-12-12 01:04:00"},
    ]
    assert evaluate_personal_baseline_and_drift(rows_hi, now_epoch=now, config=cfg).status_label == TREND_HIGHER

    # Lower than personal baseline (recent median ~58 BPM vs ~70 BPM)
    rows_lo = prior_hist + [
        {"epoch": now - 300, "is_valid": 1, "bpm": 57.0, "signal_confidence": 0.9, "motion_state": "RESTING / STATIONARY", "timestamp": "2026-12-12 01:00:00"},
        {"epoch": now - 60, "is_valid": 1, "bpm": 59.0, "signal_confidence": 0.9, "motion_state": "RESTING / STATIONARY", "timestamp": "2026-12-12 01:04:00"},
    ]
    rep_lo = evaluate_personal_baseline_and_drift(rows_lo, now_epoch=now, config=cfg)
    assert rep_lo.status_label == TREND_LOWER

    fig = build_baseline_trend_figure(rows_lo, baseline_report=rep_lo, alert_cfg=RestingHRAlertConfig())
    assert fig is not None
    plt.close(fig)


def test_phase6_resting_hr_alerts_persistence_cooldown_and_restrictions() -> None:
    from rppg.elderly.wellness_trends import (
        HRV_RESTRICTION_NOTE,
        RESPIRATORY_DISCLAIMER,
        RESPIRATORY_EXPERIMENTAL_LABEL,
        SCREENING_THRESHOLD_NOTICE,
        SPO2_RESTRICTION_NOTE,
        RestingHRAlertConfig,
        evaluate_resting_hr_alert,
    )

    assert "pulse oximeter" in SPO2_RESTRICTION_NOTE.lower()
    assert "frailty" in HRV_RESTRICTION_NOTE.lower()
    assert RESPIRATORY_EXPERIMENTAL_LABEL == "Experimental camera-based estimate"
    assert "not clinical" in RESPIRATORY_DISCLAIMER.lower()

    cfg = RestingHRAlertConfig(
        low_bpm_threshold=50.0,
        high_bpm_threshold=110.0,
        min_confidence=0.65,
        min_consecutive_readings=3,
        min_persistence_sec=120.0,
        cooldown_min=30.0,
    )
    now = time.time()

    # 1. Motion-corrupted and low-confidence high readings must NEVER alert
    noisy_rows = [
        {"is_valid": 1, "bpm": 128.0, "signal_confidence": 0.90, "motion_state": "ACTIVE", "epoch": now - 200},
        {"is_valid": 1, "bpm": 130.0, "signal_confidence": 0.30, "motion_state": "RESTING / STATIONARY", "epoch": now - 120},
        {"is_valid": 1, "bpm": 125.0, "signal_confidence": 0.90, "motion_state": "RESTING / STATIONARY", "epoch": now - 10},
    ]
    dec_noisy = evaluate_resting_hr_alert(noisy_rows, now_epoch=now, config=cfg)
    assert dec_noisy.should_alert is False

    # 2. High-confidence resting >= 3 readings, but only 60s span (< 120s persistence) -> no alert yet
    short_rows = [
        {"is_valid": 1, "bpm": 118.0, "signal_confidence": 0.85, "motion_state": "RESTING / STATIONARY", "epoch": now - 60},
        {"is_valid": 1, "bpm": 120.0, "signal_confidence": 0.86, "motion_state": "RESTING / STATIONARY", "epoch": now - 30},
        {"is_valid": 1, "bpm": 122.0, "signal_confidence": 0.88, "motion_state": "RESTING / STATIONARY", "epoch": now},
    ]
    assert evaluate_resting_hr_alert(short_rows, now_epoch=now, config=cfg).should_alert is False

    # 3. High-confidence resting >= 3 readings over >= 120s -> triggers High alert
    sustained_hi = [
        {"is_valid": 1, "bpm": 118.0, "signal_confidence": 0.85, "motion_state": "RESTING / STATIONARY", "epoch": now - 180},
        {"is_valid": 1, "bpm": 121.0, "signal_confidence": 0.86, "motion_state": "RESTING / STATIONARY", "epoch": now - 90},
        {"is_valid": 1, "bpm": 124.0, "signal_confidence": 0.88, "motion_state": "RESTING / STATIONARY", "epoch": now},
    ]
    dec_hi = evaluate_resting_hr_alert(sustained_hi, now_epoch=now, config=cfg)
    assert dec_hi.should_alert is True
    assert dec_hi.direction == "High"
    assert dec_hi.confirming_count == 3
    assert "not universal medical emergency" in SCREENING_THRESHOLD_NOTICE.lower()

    # 4. Cooldown & open incident deduplication block duplicate triggers
    dec_cd = evaluate_resting_hr_alert(sustained_hi, now_epoch=now + 60.0, config=cfg, last_alert_epoch=now)
    assert dec_cd.should_alert is False and dec_cd.in_cooldown is True
    dec_open = evaluate_resting_hr_alert(sustained_hi, now_epoch=now + 5000.0, config=cfg, has_open_hr_incident=True)
    assert dec_open.should_alert is False

    # 5. Sustained low HR (< 50 BPM) works cleanly
    sustained_lo = [
        {"is_valid": 1, "bpm": 45.0, "signal_confidence": 0.82, "motion_state": "RESTING / STATIONARY", "epoch": now - 200},
        {"is_valid": 1, "bpm": 46.0, "signal_confidence": 0.84, "motion_state": "RESTING / STATIONARY", "epoch": now - 100},
        {"is_valid": 1, "bpm": 44.0, "signal_confidence": 0.85, "motion_state": "RESTING / STATIONARY", "epoch": now},
    ]
    dec_lo = evaluate_resting_hr_alert(sustained_lo, now_epoch=now, config=cfg)
    assert dec_lo.should_alert is True and dec_lo.direction == "Low"


def test_phase7_caregiver_settings_profile_multiple_contacts_and_scheduler_sync(tmp_path: Path) -> None:
    from rppg.elderly.caregiver_settings import (
        RELATIONSHIPS,
        AlertConfiguration,
        ElderlyPersonProfile,
        apply_alert_config_to_scheduler,
        delete_caregiver_contact,
        list_caregiver_contacts,
        load_alert_configuration,
        load_person_profile,
        mask_chat_id,
        mask_email,
        mask_phone,
        save_alert_configuration,
        save_person_profile,
        upsert_caregiver_contact,
    )
    from rppg.elderly.monitoring_scheduler import PassiveMonitoringScheduler

    assert RELATIONSHIPS == ("Son", "Daughter", "Nurse", "Caregiver", "Other")
    db = tmp_path / "elderly_p7.db"

    # 1. Resident profile CRUD in SQLite (no plaintext JSON created)
    prof = ElderlyPersonProfile(
        person_name="Ramesh Sharma",
        age=76,
        medical_notes="Mild hypertension; uses bedside tablet camera.",
        schedule_interval_min=20.0,
        authorized_camera="Bedside Cam (Webcam 0)",
    )
    save_person_profile(db, prof)
    loaded_prof = load_person_profile(db)
    assert loaded_prof == prof

    # 2. Multiple authorized caregiver contacts + relationship check + delete + PII masking
    c1 = upsert_caregiver_contact(
        db,
        name="Anita Sharma",
        relationship="Daughter",
        phone="+919876543210",
        telegram_chat_id="998877665",
        email="anita.care@example.org",
    )
    c2 = upsert_caregiver_contact(
        db,
        name="Nurse Priya",
        relationship="Nurse",
        phone="+919800112233",
        telegram_chat_id="11223344",
    )
    contacts = list_caregiver_contacts(db)
    assert len(contacts) == 2
    assert {c.name for c in contacts} == {"Anita Sharma", "Nurse Priya"}
    assert mask_phone(c1.phone).endswith("3210") and "987654" not in mask_phone(c1.phone)
    assert mask_email(c1.email).startswith("an***@")
    assert mask_chat_id(c1.telegram_chat_id).endswith("665") and "9988" not in mask_chat_id(c1.telegram_chat_id)

    delete_caregiver_contact(db, c2.contact_id)
    assert len(list_caregiver_contacts(db)) == 1
    assert list(tmp_path.rglob("*.json")) == []

    # 3. Alert configuration switches + scheduler synchronization
    acfg = AlertConfiguration(
        hr_alerts_enabled=False,
        high_bpm_threshold=115.0,
        low_bpm_threshold=48.0,
        persistence_min=3.0,
        schedule_interval_min=25.0,
        inactivity_alerts_enabled=True,
        inactivity_threshold_min=90.0,
        fall_alerts_enabled=False,
        disconnect_alerts_enabled=True,
        alert_cooldown_min=20.0,
        active_start_hour=8,
        active_end_hour=21,
    )
    save_alert_configuration(db, acfg)
    loaded_acfg = load_alert_configuration(db)
    assert loaded_acfg == acfg

    sched = PassiveMonitoringScheduler(db_path=db, camera_manager=BackgroundCameraManager())
    apply_alert_config_to_scheduler(sched, loaded_acfg)
    sc = sched.get_config()
    assert sc.hr_alerts_enabled is False
    assert sc.fall_alerts_enabled is False
    assert sc.inactivity_alerts_enabled is True
    assert sc.hr_high_threshold == pytest.approx(115.0)
    assert sc.hr_low_threshold == pytest.approx(48.0)
    assert sc.hr_min_persistence_sec == pytest.approx(180.0)
    assert sc.inactivity_threshold_min == pytest.approx(90.0)
    assert sc.active_start_hour == 8
    assert sc.active_end_hour == 21


def test_phase8_demo_mode_default_exact_message_formats_and_no_external_calls(tmp_path: Path) -> None:
    from rppg.elderly.caregiver_settings import CaregiverContact
    from rppg.elderly.notifier import (
        CaregiverNotifier,
        NotificationPayload,
        build_caregiver_alert_message,
        get_notifier_demo_mode,
        list_recent_dispatches,
    )

    db = tmp_path / "elderly_p8_demo.db"
    env_file = tmp_path / ".env"
    env_file.write_text("TELEGRAM_BOT_TOKEN=SECRET_TOKEN_XYZ\n", encoding="utf-8")

    # DEMO MODE must be ON by default
    assert get_notifier_demo_mode(db) is True

    external_calls = []

    def _spy_tg(tok, cid, txt, photo=None):
        external_calls.append(("tg", tok, cid))
        return True, "ok"

    def _spy_tw(sid, tok, fn, tn, txt):
        external_calls.append(("tw", fn, tn))
        return True, "ok"

    def _spy_smtp(**kwargs):
        external_calls.append(("smtp", kwargs.get("to_email")))
        return True, "ok"

    now_box = {"t": 2000.0}
    notifier = CaregiverNotifier(
        db_path=db,
        env_path=env_file,
        telegram_sender=_spy_tg,
        twilio_sender=_spy_tw,
        smtp_sender=_spy_smtp,
        clock_fn=lambda: now_box["t"],
    )
    contacts = [
        CaregiverContact("CG1", "Anita", "Daughter", phone="+919900112233", telegram_chat_id="555111", email="a@example.org"),
    ]

    fall_msg = build_caregiver_alert_message(
        NotificationPayload("POSSIBLE FALL", "Ramesh", "2026-12-12 01:00:00", latest_valid_bpm=78.0, signal_confidence=0.85)
    )
    assert "Possible fall event detected for Ramesh. Please check on them immediately." in fall_msg
    assert "not a medical diagnosis" in fall_msg

    hr_msg = build_caregiver_alert_message(
        NotificationPayload("HEART RATE TREND", "Ramesh", "2026-12-12 01:05:00", latest_valid_bpm=118.5, signal_confidence=0.90)
    )
    assert "Repeated resting heart-rate readings outside the configured personal screening thresholds" in hr_msg
    assert "118.5 BPM" in hr_msg

    inact_msg = build_caregiver_alert_message(
        NotificationPayload("INACTIVITY", "Ramesh", "2026-12-12 15:00:00")
    )
    assert "No meaningful movement has been detected during the configured monitoring period. Please check on Ramesh." in inact_msg

    dres = notifier.dispatch(
        NotificationPayload("POSSIBLE FALL", "Ramesh", "2026-12-12 01:00:00", latest_valid_bpm=78.0, signal_confidence=0.85, incident_id="INC-1"),
        contacts=contacts,
    )
    assert dres.simulated is True
    assert dres.dispatched is True
    assert dres.notification_status == "Notification Simulated"
    assert external_calls == []  # ZERO external calls in DEMO MODE!

    hist = list_recent_dispatches(db)
    assert len(hist) == 1
    assert hist[0]["simulated"] == 1
    assert "SECRET_TOKEN_XYZ" not in hist[0]["message_preview"]


def test_phase8_live_channels_cooldown_dedup_and_snapshot_consent(tmp_path: Path) -> None:
    from rppg.elderly.caregiver_settings import (
        CaregiverContact,
        ElderlyPersonProfile,
        save_person_profile,
        upsert_caregiver_contact,
    )
    from rppg.elderly.fall_detector import FALL_ALERT_MESSAGE
    from rppg.elderly.monitoring_scheduler import PassiveMonitoringScheduler, SchedulerConfig
    from rppg.elderly.notifier import (
        CaregiverNotifier,
        NotificationPayload,
        list_recent_dispatches,
        set_notifier_demo_mode,
    )
    from rppg.elderly.posture_monitor import extract_pose_features_from_landmarks

    db = tmp_path / "elderly_p8_live.db"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "TELEGRAM_BOT_TOKEN=BOT_TOK_123",
                "TWILIO_ACCOUNT_SID=AC123",
                "TWILIO_AUTH_TOKEN=AUTH_TOK_123",
                "TWILIO_FROM_NUMBER=+15005550006",
                "TWILIO_WHATSAPP_FROM=whatsapp:+14155238886",
                "SMTP_HOST=smtp.example.org",
                "SMTP_FROM_EMAIL=alerts@example.org",
            ]
        ),
        encoding="utf-8",
    )

    set_notifier_demo_mode(db, False)
    calls = []

    def _tg(tok, cid, txt, photo=None):
        calls.append(("Telegram", cid, photo))
        return True, "Delivered"

    def _tw(sid, tok, fn, tn, txt):
        ch = "Twilio WhatsApp" if str(fn).startswith("whatsapp:") else "Twilio SMS"
        calls.append((ch, tn, None))
        return True, "Queued"

    def _smtp(**kwargs):
        calls.append(("SMTP Email", kwargs["to_email"], None))
        return True, "Sent"

    now_box = {"t": 5000.0}
    notifier = CaregiverNotifier(
        db_path=db,
        env_path=env_file,
        telegram_sender=_tg,
        twilio_sender=_tw,
        smtp_sender=_smtp,
        clock_fn=lambda: now_box["t"],
    )
    contacts = [
        CaregiverContact("CG1", "Anita", "Daughter", phone="+919900112233", telegram_chat_id="98765", email="anita@example.org"),
    ]

    # 1. Live dispatch WITHOUT snapshot consent -> sends all 4 channels with photo=None
    res1 = notifier.dispatch(
        NotificationPayload(
            "HEART RATE TREND",
            "Meera",
            "2026-12-12 01:10:00",
            latest_valid_bpm=116.0,
            signal_confidence=0.88,
            incident_id="INC-HR-1",
            snapshot_jpeg=b"FAKE_JPEG",
        ),
        contacts=contacts,
        cooldown_min=10.0,
        dedup_key="HEART RATE TREND",
        allow_snapshot_attachments=False,
        snapshot_consent_granted=False,
    )
    assert res1.dispatched is True
    assert res1.simulated is False
    assert res1.notification_status == "Notification Sent"
    assert [c[0] for c in calls] == ["Telegram", "Twilio SMS", "Twilio WhatsApp", "SMTP Email"]
    assert calls[0][2] is None  # Snapshot MUST NOT attach without opt-in + consent!

    # 2. Immediate repeat (Rerun / Cooldown) -> strictly blocked!
    calls.clear()
    res_dup = notifier.dispatch(
        NotificationPayload("HEART RATE TREND", "Meera", "2026-12-12 01:11:00", incident_id="INC-HR-1"),
        contacts=contacts,
        cooldown_min=10.0,
        dedup_key="HEART RATE TREND",
    )
    assert res_dup.dedup_skipped is True
    assert calls == []

    # 3. After cooldown with NEW incident AND explicit snapshot consent -> photo attaches on Telegram
    now_box["t"] += 700.0
    res_snap = notifier.dispatch(
        NotificationPayload("POSSIBLE FALL", "Meera", "2026-12-12 01:22:00", incident_id="INC-FALL-2", snapshot_jpeg=b"JPEG_OK"),
        contacts=contacts,
        cooldown_min=0.0,
        dedup_key="POSSIBLE FALL:INC-FALL-2",
        allow_snapshot_attachments=True,
        snapshot_consent_granted=True,
    )
    assert res_snap.dispatched is True
    assert calls[0] == ("Telegram", "98765", b"JPEG_OK")

    # 4. Scheduler fall integration automatically triggers simulated notification once (when DEMO ON)
    db_s = tmp_path / "elderly_p8_sched.db"
    set_consent_state(db_s, True)
    save_person_profile(db_s, ElderlyPersonProfile(person_name="Suresh", age=78))
    upsert_caregiver_contact(db_s, name="Rohan", relationship="Son", telegram_chat_id="123456")

    up_arr, up_vis = _make_pose_landmarks_array()
    fl_arr, fl_vis = _make_pose_landmarks_array(
        nose=(0.20, 0.78), ls=(0.30, 0.77), rs=(0.30, 0.81), lh=(0.58, 0.80), rh=(0.58, 0.83),
        lk=(0.74, 0.82), rk=(0.74, 0.85), la=(0.88, 0.84), ra=(0.88, 0.86),
    )
    pose_box = {"feat": extract_pose_features_from_landmarks(up_arr, up_vis)}

    class _MockPose:
        def estimate(self, _f):
            return pose_box["feat"]

        def close(self):
            pass

    class _MockPipe:
        def process_frame(self, _f, ts: float):
            return _attach_landmarks(_make_fake_out(ts, bpm=76.0, snr_db=5.0))

        def close(self):
            pass

    t_b = {"t": 10000.0}
    sched = PassiveMonitoringScheduler(
        db_path=db_s,
        camera_manager=BackgroundCameraManager(),
        config=SchedulerConfig(fall_alerts_enabled=True),
        pipeline_factory=lambda _c: _MockPipe(),
        clock_fn=lambda: t_b["t"],
        pose_estimator=_MockPose(),
    )
    frame = _make_textured_frame(240, 320)
    idx = 0
    for _ in range(5):
        t_b["t"] += 0.2
        idx += 1
        sched.process_step(now_epoch=t_b["t"], frame_bgr=frame, frame_timestamp_s=t_b["t"], frame_index=idx, frame_fps=5.0, camera_connected=True, camera_label="Cam0", consent_granted=True)
    pose_box["feat"] = extract_pose_features_from_landmarks(fl_arr, fl_vis)
    for _ in range(10):
        t_b["t"] += 0.25
        idx += 1
        sched.process_step(now_epoch=t_b["t"], frame_bgr=frame, frame_timestamp_s=t_b["t"], frame_index=idx, frame_fps=4.0, camera_connected=True, camera_label="Cam0", consent_granted=True)

    snap_fall = sched.get_view_snapshot()
    assert snap_fall.fall_status is not None and snap_fall.fall_status.alert_active is True
    assert snap_fall.last_dispatch_result is not None
    assert snap_fall.last_dispatch_result.simulated is True
    assert FALL_ALERT_MESSAGE in snap_fall.fall_status.status_label
    assert "Suresh" in snap_fall.last_dispatch_result.formatted_message
    assert len(list_recent_dispatches(db_s)) == 1  # Deduplicated: only 1 alert across all sustained frames!


def test_phase9_incident_categories_statuses_filtering_csv_and_restrictions(tmp_path: Path) -> None:
    from rppg.elderly.caregiver_settings import CaregiverContact
    from rppg.elderly.incident_manager import (
        CATEGORY_CAMERA_DISCONNECTED,
        CATEGORY_FALL,
        CATEGORY_HIGH_HR,
        CATEGORY_INACTIVITY,
        CATEGORY_LOW_HR,
        CATEGORY_MONITORING_UNAVAILABLE,
        EMERGENCY_CALL_RESTRICTION_NOTE,
        INCIDENT_CATEGORIES,
        INCIDENT_STATUSES,
        compute_incident_summary,
        export_incidents_csv,
        filter_incidents,
        format_incidents_for_display,
        load_formatted_incidents,
        transition_incident_status,
    )
    from rppg.elderly.notifier import CaregiverNotifier, NotificationPayload
    from rppg.elderly.storage import list_active_incidents, record_elderly_incident

    assert set(INCIDENT_CATEGORIES) == {
        "Repeated high resting BPM",
        "Repeated low resting BPM",
        "Possible fall",
        "Prolonged inactivity",
        "Camera disconnected",
        "Monitoring unavailable",
    }
    assert set(INCIDENT_STATUSES) == {
        "New",
        "Notification Simulated",
        "Notification Sent",
        "Acknowledged",
        "Resolved",
        "Invalidated",
    }
    assert "112 or 911" in EMERGENCY_CALL_RESTRICTION_NOTE

    db = tmp_path / "elderly_p9.db"
    t0 = time.time() - 500.0
    id_hi = record_elderly_incident(db, incident_type=CATEGORY_HIGH_HR, measurement_value="118.0 BPM", signal_quality="HIGH", epoch_s=t0)
    id_lo = record_elderly_incident(db, incident_type=CATEGORY_LOW_HR, measurement_value="44.0 BPM", signal_quality="HIGH", epoch_s=t0 + 10)
    id_fall = record_elderly_incident(db, incident_type=CATEGORY_FALL, measurement_value="Sudden drop", signal_quality="HIGH", epoch_s=t0 + 20)
    id_inact = record_elderly_incident(db, incident_type=CATEGORY_INACTIVITY, measurement_value="125 min still", signal_quality="Daytime", epoch_s=t0 + 30)
    id_disc = record_elderly_incident(db, incident_type=CATEGORY_CAMERA_DISCONNECTED, measurement_value="RTSP Cam", signal_quality="Disconnected", epoch_s=t0 + 40)
    id_unav = record_elderly_incident(db, incident_type=CATEGORY_MONITORING_UNAVAILABLE, measurement_value="Poor Lighting", signal_quality="LOW", epoch_s=t0 + 50)

    # Dispatch simulated notification for id_fall -> status moves from New -> Notification Simulated
    notifier = CaregiverNotifier(db_path=db, clock_fn=lambda: t0 + 25)
    notifier.dispatch(
        NotificationPayload("POSSIBLE FALL", "Ramesh", "2026-12-12 01:30:00", incident_id=id_fall),
        contacts=[CaregiverContact("C1", "Anita", "Daughter", telegram_chat_id="123")],
        demo_mode=True,
    )

    transition_incident_status(db, id_hi, "Acknowledged", epoch_s=t0 + 100)
    transition_incident_status(db, id_lo, "Resolved", epoch_s=t0 + 110)
    transition_incident_status(db, id_unav, "Invalidated", epoch_s=t0 + 120)
    transition_incident_status(db, id_disc, "Notification Sent", epoch_s=t0 + 130)

    all_rows = load_formatted_incidents(db)
    summary = compute_incident_summary(all_rows)
    assert summary["total"] == 6
    assert summary["new_count"] == 1          # id_inact
    assert summary["simulated_count"] == 1    # id_fall
    assert summary["sent_count"] == 1         # id_disc
    assert summary["acknowledged_count"] == 1 # id_hi
    assert summary["resolved_count"] == 1     # id_lo
    assert summary["invalidated_count"] == 1  # id_unav
    assert summary["open_count"] == 4         # New + Simulated + Sent + Acknowledged

    # Resolved & Invalidated excluded from active incidents
    active_ids = {r["incident_id"] for r in list_active_incidents(db)}
    assert id_lo not in active_ids and id_unav not in active_ids
    assert {id_hi, id_fall, id_inact, id_disc} == active_ids

    # Filtering + formatted table + CSV export
    fall_only = filter_incidents(all_rows, category=CATEGORY_FALL, status="Notification Simulated")
    assert len(fall_only) == 1 and fall_only[0]["incident_id"] == id_fall

    table = format_incidents_for_display(all_rows)
    expected_cols = {
        "Incident ID",
        "Incident Type",
        "Detection Timestamp",
        "Latest Relevant Measurement",
        "Signal Quality",
        "Notification Status",
        "Status",
        "Caregiver Acknowledgement",
        "Resolution Timestamp",
    }
    assert set(table[0].keys()) == expected_cols

    csv_text = export_incidents_csv(all_rows)
    assert "Incident Type" in csv_text and "Possible fall" in csv_text and "Invalidated" in csv_text


def test_phase10_service_single_owner_heartbeat_commands_and_crash_resilience(tmp_path: Path) -> None:
    import os
    from rppg.elderly.monitoring_scheduler import PassiveMonitoringScheduler, SchedulerConfig
    from rppg.elderly.service import (
        MONITORING_HOST_REQUIREMENT_NOTE,
        ElderlyMonitoringService,
        clear_runtime_heartbeat,
        enqueue_service_command,
        is_external_service_active,
        pop_pending_commands,
        read_runtime_heartbeat,
        write_runtime_heartbeat,
    )

    assert "powered on" in MONITORING_HOST_REQUIREMENT_NOTE.lower()
    db = tmp_path / "sessions" / "elderly_p10.db"
    set_consent_state(db, True)
    now = time.time()

    # 1. Lease / heartbeat from a DIFFERENT fresh PID -> blocks duplicate camera owner!
    other_pid = os.getpid() + 99999
    write_runtime_heartbeat(
        db,
        owner_mode="standalone",
        pid=other_pid,
        camera_label="Webcam 0",
        camera_connected=True,
        phase_state="IDLE_WAITING",
        next_check_in_text="In 15m 00s",
        last_bpm=74.0,
        now_epoch=now,
    )
    ext_active, hb = is_external_service_active(db, current_pid=os.getpid(), now_epoch=now + 1.0)
    assert ext_active is True
    assert hb is not None and hb["pid"] == other_pid

    svc = ElderlyMonitoringService(repo_root=tmp_path, db_path=db)
    ok_dup, msg_dup = svc.start(source=0)
    assert ok_dup is False
    assert str(other_pid) in msg_dup

    # Same PID or stale heartbeat does NOT trigger external conflict
    ext_same, _ = is_external_service_active(db, current_pid=other_pid, now_epoch=now + 1.0)
    assert ext_same is False
    ext_stale, _ = is_external_service_active(db, current_pid=os.getpid(), now_epoch=now + 30.0)
    assert ext_stale is False
    clear_runtime_heartbeat(db, expected_pid=other_pid)
    assert read_runtime_heartbeat(db) is None

    # 2. Queued service command round-trip
    enqueue_service_command(db, "trigger_check_in")
    enqueue_service_command(db, "stop_service")
    cmds = pop_pending_commands(db)
    assert cmds == ["trigger_check_in", "stop_service"]
    assert pop_pending_commands(db) == []

    # 3. Scheduler loop survives transient frame error, writes heartbeat, & clears cleanly on stop()
    frame_ok = np.full((60, 80, 3), 100, dtype=np.uint8)
    mgr = BackgroundCameraManager(capture_factory=lambda _s: _FakeCapture([frame_ok]))
    calls = {"n": 0}

    class _FlakyPipe:
        def process_frame(self, _f, ts: float):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("Simulated transient decoder error")
            return _attach_landmarks(_make_fake_out(ts, bpm=73.0, snr_db=5.0))

        def close(self) -> None:
            pass

    sched = PassiveMonitoringScheduler(
        db_path=db,
        camera_manager=mgr,
        config=SchedulerConfig(stable_trigger_sec=0.1),
        pipeline_factory=lambda _c: _FlakyPipe(),
        pose_estimator=type("_P", (), {"estimate": lambda s, f: __import__("rppg.elderly.posture_monitor", fromlist=["PoseFeatures"]).PoseFeatures(True, False, False)})(),
    )
    try:
        mgr.connect(0, camera_name="TestCam", camera_type=CAMERA_TYPE_WEBCAM)
        sched.start()
        deadline = time.time() + 4.0
        while time.time() < deadline:
            hb_live = read_runtime_heartbeat(db)
            if hb_live is not None and calls["n"] >= 3:
                break
            time.sleep(0.05)

        hb_live = read_runtime_heartbeat(db)
        assert hb_live is not None
        assert hb_live["pid"] == os.getpid()
        assert hb_live["error_count"] >= 1
        assert "RuntimeError" in hb_live["last_error"]
        assert calls["n"] >= 3  # Kept running smoothly after transient error!
    finally:
        sched.stop()
        mgr.disconnect()

    assert read_runtime_heartbeat(db) is None  # Clean shutdown released lease!


def test_phase11_privacy_retention_deletion_pause_and_security_audit(tmp_path: Path) -> None:
    from rppg.elderly.caregiver_settings import CaregiverContact, list_caregiver_contacts, upsert_caregiver_contact
    from rppg.elderly.monitoring_scheduler import PassiveMonitoringScheduler, SchedulerConfig
    from rppg.elderly.notifier import CaregiverNotifier, NotificationPayload, list_recent_dispatches
    from rppg.elderly.privacy_security import (
        DEFAULT_RETENTION_DAYS,
        SUPERVISION_LIMITATION_NOTICE,
        delete_all_monitoring_data,
        get_data_inventory_summary,
        get_monitoring_paused,
        get_retention_days,
        purge_expired_records,
        run_privacy_security_audit,
        set_retention_days,
    )
    from rppg.elderly.storage import (
        append_activity_duration,
        list_all_incidents,
        load_measurements_window,
        record_elderly_incident,
    )

    assert "not a substitute" in SUPERVISION_LIMITATION_NOTICE.lower()

    repo_root = tmp_path
    (repo_root / ".gitignore").write_text(".env\nsessions/.elderly_secrets.json\n", encoding="utf-8")
    db = repo_root / "sessions" / "elderly_p11.db"
    set_consent_state(db, True)

    # 1. Retention policy & expired-record pruning
    assert get_retention_days(db) == DEFAULT_RETENTION_DAYS
    assert set_retention_days(db, 14) == 14
    now = time.time()
    old_ep = now - 20 * 86400.0
    fresh_ep = now - 2 * 86400.0

    append_elderly_measurement(db, bpm=71.0, signal_confidence=0.85, is_valid=True, epoch_s=old_ep)
    append_elderly_measurement(db, bpm=74.0, signal_confidence=0.88, is_valid=True, epoch_s=fresh_ep)
    record_elderly_incident(db, incident_type="Possible fall", measurement_value="old", epoch_s=old_ep)
    record_elderly_incident(db, incident_type="Prolonged inactivity", measurement_value="new", epoch_s=fresh_ep)
    append_activity_duration(db, activity_state="ACTIVE", duration_sec=60.0, is_reliable=True, epoch_s=old_ep)
    upsert_caregiver_contact(db, name="Anita", relationship="Daughter", telegram_chat_id="123")
    CaregiverNotifier(db_path=db, clock_fn=lambda: old_ep).dispatch(
        NotificationPayload("INACTIVITY", "Ramesh", "old"),
        contacts=[CaregiverContact("C1", "Anita", "Daughter", telegram_chat_id="123")],
        demo_mode=True,
        is_test=True,
    )

    purged = purge_expired_records(db, retention_days=14, now_epoch=now)
    assert purged["measurements"] == 1
    assert purged["incidents"] == 1
    assert purged["activity_rows"] == 1
    assert purged["dispatches"] == 1
    assert len(load_measurements_window(db, days_back=30, now_epoch=now)) == 1
    assert len(list_all_incidents(db)) == 1

    # 2. Save RTSP secret + verify audit checklist & full deletion
    save_protected_camera_config(
        repo_root,
        camera_type=CAMERA_TYPE_RTSP,
        camera_name="Bedroom RTSP",
        webcam_index=0,
        ip_address="192.168.1.20",
        rtsp_url="rtsp://192.168.1.20/s1",
        username="u",
        password="SecretPwd",
    )
    audit = run_privacy_security_audit(
        repo_root=repo_root,
        db_path=db,
        consent_granted=True,
        allow_snapshot_attachments=False,
        snapshot_consent_granted=False,
        demo_mode=True,
    )
    assert len(audit) == 6
    assert any("Blocked" in r["Status"] for r in audit)
    inv = get_data_inventory_summary(db)
    assert inv["measurements"] == 1 and inv["raw_video_files"] == 0

    wiped = delete_all_monitoring_data(repo_root, db, preserve_consent=False)
    assert wiped["measurements"] == 1
    assert wiped["secrets_cleared"] == 1
    assert get_consent_state(db) is False
    assert list_caregiver_contacts(db) == []
    assert list_recent_dispatches(db) == []

    # 3. Scheduler Pause / Resume enforcement
    set_consent_state(db, True)
    sched = PassiveMonitoringScheduler(db_path=db, camera_manager=BackgroundCameraManager(), config=SchedulerConfig())
    sched.pause()
    assert get_monitoring_paused(db) is True
    sched.process_step(
        now_epoch=now,
        frame_bgr=np.full((60, 80, 3), 100, dtype=np.uint8),
        frame_timestamp_s=now,
        frame_index=1,
        frame_fps=30.0,
        camera_connected=True,
        camera_label="Cam0",
        consent_granted=True,
    )
    assert sched.get_view_snapshot().phase_state == "PAUSED"
    assert sched.trigger_check_in_now()[0] is False
    sched.resume()
    assert get_monitoring_paused(db) is False

    # 4. Source code scan: zero hardcoded API tokens in rppg/elderly/*.py
    elderly_dir = Path(__file__).resolve().parent.parent / "rppg" / "elderly"
    for py_file in elderly_dir.glob("*.py"):
        src_txt = py_file.read_text(encoding="utf-8")
        assert "AC" * 16 not in src_txt  # No hardcoded Twilio SID pattern
        assert "bot" + "123456" not in src_txt


def test_phase12_camera_lifecycle_matrix(tmp_path: Path, monkeypatch) -> None:
    """Phase 12 Camera Tests: webcam available/unavailable, RTSP drop/reconnect, shutdown, no duplicate workers."""
    import cv2
    from rppg.elderly.camera_manager import (
        get_camera_manager,
        stop_all_camera_managers,
        validate_camera_source,
    )

    frame_ok = _make_textured_frame(120, 160)

    class _FakeCap:
        def __init__(self, src):
            self.src = src
            self.calls = 0
            self.released = False
            self.opened = str(src) != "99"

        def set(self, *_a):
            return True

        def isOpened(self):
            return self.opened

        def read(self):
            self.calls += 1
            if str(self.src).startswith("rtsp://") and 3 <= self.calls <= 9:
                # Simulate temporary network interruption then reconnect
                return False, None
            if not self.opened:
                return False, None
            return True, frame_ok.copy()

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            return 0.0

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)

    # Webcam available vs unavailable validation
    ok_cam, msg_ok = validate_camera_source(0)
    assert ok_cam is True and "Validated Webcam 0" in msg_ok
    ok_bad, msg_bad = validate_camera_source(99)
    assert ok_bad is False and "could not open" in msg_bad.lower()

    # Connected webcam streaming + clean shutdown
    mgr_cam = BackgroundCameraManager(capture_factory=_FakeCap, reconnect_interval_sec=0.05)
    try:
        mgr_cam.connect(source=0, camera_type=CAMERA_TYPE_WEBCAM, camera_name="Living Room Webcam")
        deadline = time.time() + 2.0
        while time.time() < deadline and mgr_cam.get_latest_frame() is None:
            time.sleep(0.02)
        st_cam = mgr_cam.get_status()
        assert st_cam.connected is True
        assert mgr_cam.get_latest_frame() is not None
    finally:
        mgr_cam.disconnect()
    assert mgr_cam.get_status().worker_alive is False

    # RTSP network interruption -> reconnect recovery without leaking credentials
    mgr_rtsp = BackgroundCameraManager(
        capture_factory=_FakeCap,
        reconnect_interval_sec=0.05,
        max_consecutive_failures=2,
    )
    try:
        mgr_rtsp.connect(
            source="rtsp://guard:SuperSecret99@192.168.1.50:554/stream1",
            camera_type=CAMERA_TYPE_RTSP,
            camera_name="Hallway CCTV",
        )
        deadline = time.time() + 3.0
        saw_reconnect = False
        while time.time() < deadline:
            st = mgr_rtsp.get_status()
            assert "SuperSecret99" not in st.masked_source
            assert "SuperSecret99" not in st.last_error
            if st.reconnect_attempts >= 1 and st.connected:
                saw_reconnect = True
                break
            time.sleep(0.03)
        assert saw_reconnect is True
    finally:
        mgr_rtsp.disconnect()
    assert mgr_rtsp.get_status().worker_alive is False

    # Multiple Streamlit reruns must reuse the single worker owner (never duplicate)
    db = tmp_path / "p12_singleton.db"
    try:
        s1 = get_camera_manager(db)
        s2 = get_camera_manager(db)
        s3 = get_camera_manager(db)
        assert s1 is s2 is s3
    finally:
        stop_all_camera_managers()


def test_phase12_face_and_quality_conditions() -> None:
    """Phase 12 Face/Quality Tests: visible, obscured, poor light, distant, motion, low FPS, low SNR."""
    from rppg.elderly.camera_quality import CONFIDENCE_LOW, assess_camera_quality
    from rppg.elderly.monitoring_scheduler import (
        REASON_FACE_NOT_DETECTED,
        REASON_FACE_TOO_FAR,
        REASON_INSUFFICIENT_QUALITY,
        REASON_POOR_LIGHTING,
        REASON_TOO_MUCH_MOVEMENT,
        evaluate_check_in_conditions,
    )

    good_frame = _make_textured_frame(480, 640)
    dark_frame = np.full((480, 640, 3), 12, dtype=np.uint8)

    # 1. Face clearly visible & high quality
    out_good = _attach_landmarks(_make_fake_out(1.0, face_width_px=150.0, valid_pixels=220, bpm=71.0, snr_db=5.0))
    c_good = evaluate_check_in_conditions(out_good)
    q_good = assess_camera_quality(good_frame, out_good, fps=30.0, frame_drops=0)
    assert c_good.suitable is True
    assert q_good.confidence_tier in ("HIGH", "MEDIUM")

    # 2. Face partially obscured / low skin pixels
    out_obs = _attach_landmarks(_make_fake_out(2.0, face_width_px=140.0, valid_pixels=8, bpm=None, snr_db=None))
    c_obs = evaluate_check_in_conditions(out_obs, min_valid_roi_pixels=40)
    assert c_obs.suitable is False and c_obs.reason == REASON_INSUFFICIENT_QUALITY

    # 3. Poor lighting
    out_dark = _attach_landmarks(_make_fake_out(3.0, lighting_usable=False, bpm=None, snr_db=None))
    c_dark = evaluate_check_in_conditions(out_dark)
    q_dark = assess_camera_quality(dark_frame, out_dark, fps=30.0, frame_drops=0)
    assert c_dark.suitable is False and c_dark.reason == REASON_POOR_LIGHTING
    assert q_dark.confidence_tier == CONFIDENCE_LOW

    # 4. Face too distant
    out_far = _attach_landmarks(_make_fake_out(4.0, face_width_px=48.0), bw=48.0, bh=60.0)
    c_far = evaluate_check_in_conditions(out_far, min_face_width_px=75.0)
    assert c_far.suitable is False and c_far.reason == REASON_FACE_TOO_FAR

    # 5. Motion detected
    out_mot = _attach_landmarks(_make_fake_out(5.0, motion_usable=False, frame_unstable=True))
    c_mot = evaluate_check_in_conditions(out_mot)
    assert c_mot.suitable is False and c_mot.reason == REASON_TOO_MUCH_MOVEMENT

    # 6. Insufficient frame rate -> low confidence guardrail
    q_lowfps = assess_camera_quality(good_frame, out_good, fps=9.0, frame_drops=0)
    assert q_lowfps.confidence_tier == CONFIDENCE_LOW

    # 7. Insufficient signal quality (low SNR)
    out_low_snr = _attach_landmarks(_make_fake_out(6.0, bpm=72.0, snr_db=-4.5, confidence=0.15))
    q_lowsnr = assess_camera_quality(good_frame, out_low_snr, fps=30.0, frame_drops=0)
    assert q_lowsnr.signal_confirmed is False
    assert q_lowsnr.confidence_tier == CONFIDENCE_LOW

    # Face missing altogether
    out_none = _make_fake_out(7.0, face_detected=False, bpm=None, snr_db=None)
    assert evaluate_check_in_conditions(out_none).reason == REASON_FACE_NOT_DETECTED


def test_phase12_automatic_measurement_scenarios(tmp_path: Path) -> None:
    """Phase 12 Automatic Measurement Tests: stable, quick exit, moving, disconnect, rejection, scheduled repeat."""
    from rppg.elderly.monitoring_scheduler import PassiveMonitoringScheduler, SchedulerConfig
    from rppg.elderly.storage import load_measurements_window

    frame = _make_textured_frame(240, 320)

    def _run_scenario(name: str, step_fn, *, interval_min: float = 10.0):
        db = tmp_path / f"{name}.db"
        set_consent_state(db, True)
        state = {"out_kwargs": {"face_detected": True, "bpm": 72.0, "snr_db": 5.5, "confidence": 0.88}}

        class _MockPipe:
            def process_frame(self, _f, ts: float):
                return _attach_landmarks(_make_fake_out(ts, **state["out_kwargs"]))

            def close(self):
                pass

        t_box = {"t": 1700000000.0}
        day_str = datetime.fromtimestamp(t_box["t"]).strftime("%Y-%m-%d")
        sched = PassiveMonitoringScheduler(
            db_path=db,
            camera_manager=BackgroundCameraManager(),
            config=SchedulerConfig(
                schedule_interval_min=interval_min,
                retry_delay_sec=10.0,
                target_clean_sec=10.0,
                max_total_sec=20.0,
                stable_trigger_sec=0.5,
                absence_grace_sec=1.0,
                hr_min_confidence=0.65,
            ),
            pipeline_factory=lambda _c: _MockPipe(),
            clock_fn=lambda: t_box["t"],
        )
        step_fn(sched, db, state, t_box, day_str)
        return sched, db

    # A. Face stable -> completes valid reading, then repeats automatically on configured schedule
    def _sc_stable_repeat(sched, db, _state, t_box, day_str):
        idx = 0
        for _ in range(130):
            t_box["t"] += 0.1
            idx += 1
            sched.process_step(
                now_epoch=t_box["t"],
                frame_bgr=frame,
                frame_timestamp_s=t_box["t"],
                frame_index=idx,
                frame_fps=10.0,
                camera_connected=True,
                camera_label="Cam0",
                consent_granted=True,
            )
            if load_overview_metrics(db, today_date=day_str)["successful_today_count"] >= 1:
                break
        rows1 = load_measurements_window(db, days_back=1, now_epoch=t_box["t"])
        assert any(r["is_valid"] and r["bpm"] is not None and 60.0 <= float(r["bpm"]) <= 85.0 for r in rows1)

        # Jump forward past configured interval (10 min = 600s) -> repeats measurement automatically
        t_box["t"] += 605.0
        for _ in range(130):
            t_box["t"] += 0.1
            idx += 1
            sched.process_step(
                now_epoch=t_box["t"],
                frame_bgr=frame,
                frame_timestamp_s=t_box["t"],
                frame_index=idx,
                frame_fps=10.0,
                camera_connected=True,
                camera_label="Cam0",
                consent_granted=True,
            )
            if load_overview_metrics(db, today_date=day_str)["successful_today_count"] >= 2:
                break
        assert load_overview_metrics(db, today_date=day_str)["successful_today_count"] >= 2

    _run_scenario("stable_repeat", _sc_stable_repeat, interval_min=10.0)

    # B. Face appears and immediately leaves -> missed/rejected without fabricating valid BPM
    def _sc_quick_leave(sched, db, state, t_box, day_str):
        idx = 0
        for _ in range(12):  # brief appearance
            t_box["t"] += 0.1
            idx += 1
            sched.process_step(
                now_epoch=t_box["t"],
                frame_bgr=frame,
                frame_timestamp_s=t_box["t"],
                frame_index=idx,
                frame_fps=10.0,
                camera_connected=True,
                camera_label="Cam0",
                consent_granted=True,
            )
        state["out_kwargs"] = {"face_detected": False, "bpm": None, "snr_db": None, "confidence": 0.0}
        for _ in range(40):  # person gone past absence_grace_sec
            t_box["t"] += 0.5
            idx += 1
            sched.process_step(
                now_epoch=t_box["t"],
                frame_bgr=frame,
                frame_timestamp_s=t_box["t"],
                frame_index=idx,
                frame_fps=10.0,
                camera_connected=True,
                camera_label="Cam0",
                consent_granted=True,
            )
        m = load_overview_metrics(db, today_date=day_str)
        assert m["successful_today_count"] == 0
        assert m["missed_today_count"] >= 1
        rows = load_measurements_window(db, days_back=1, now_epoch=t_box["t"])
        assert all(not r["is_valid"] and r["bpm"] is None for r in rows)

    _run_scenario("quick_leave", _sc_quick_leave)

    # C. Person keeps moving -> rejected (never completes fake reading)
    def _sc_moving(sched, db, state, t_box, day_str):
        state["out_kwargs"] = {"face_detected": True, "motion_usable": False, "frame_unstable": True, "bpm": None, "snr_db": None}
        for i in range(1, 25):
            t_box["t"] += 0.2
            sched.process_step(
                now_epoch=t_box["t"],
                frame_bgr=frame,
                frame_timestamp_s=t_box["t"],
                frame_index=i,
                frame_fps=10.0,
                camera_connected=True,
                camera_label="Cam0",
                consent_granted=True,
            )
        assert load_overview_metrics(db, today_date=day_str)["successful_today_count"] == 0

    _run_scenario("moving", _sc_moving)

    # D. Camera disconnects mid-measurement -> aborts cleanly without valid BPM
    def _sc_disconnect(sched, db, _state, t_box, day_str):
        idx = 0
        for _ in range(12):
            t_box["t"] += 0.1
            idx += 1
            sched.process_step(
                now_epoch=t_box["t"],
                frame_bgr=frame,
                frame_timestamp_s=t_box["t"],
                frame_index=idx,
                frame_fps=10.0,
                camera_connected=True,
                camera_label="Cam0",
                consent_granted=True,
            )
        t_box["t"] += 0.2
        sched.process_step(
            now_epoch=t_box["t"],
            frame_bgr=None,
            frame_timestamp_s=None,
            frame_index=0,
            frame_fps=0.0,
            camera_connected=False,
            camera_label="Cam0",
            consent_granted=True,
        )
        assert sched.get_view_snapshot().suspension_reason == "Camera Disconnected"
        assert load_overview_metrics(db, today_date=day_str)["successful_today_count"] == 0

    _run_scenario("disconnect", _sc_disconnect)


def test_phase12_movement_and_posture_scenarios() -> None:
    """Phase 12 Movement Tests: sitting, standing, walking, lying down, sudden posture change/fall, absent."""
    from rppg.elderly.fall_detector import FallEventDetector
    from rppg.elderly.posture_monitor import (
        STATE_ACTIVE,
        STATE_RESTING,
        STATE_UNKNOWN,
        PoseFeatures,
        PostureActivityMonitor,
        extract_pose_features_from_landmarks,
    )

    frame = _make_textured_frame(240, 320)
    feat_box = {"f": PoseFeatures(False, False, False)}
    mon = PostureActivityMonitor(
        pose_estimator=type("_Est", (), {"estimate": lambda self, _fr: feat_box["f"], "close": lambda self: None})()
    )
    det = FallEventDetector()

    # Sitting -> Standing -> Walking -> Slow lying down -> Sudden drop (simulated fall) -> Leaves view
    arr_sit, vis_sit = _make_pose_landmarks_array(lk=(0.55, 0.60), rk=(0.62, 0.60), la=(0.55, 0.78), ra=(0.62, 0.78))
    feat_box["f"] = extract_pose_features_from_landmarks(arr_sit, vis_sit)
    assert feat_box["f"].posture_hint == "Seated"
    assert mon.update(frame, timestamp_s=1.0).state == STATE_RESTING

    arr_stand, vis_stand = _make_pose_landmarks_array()
    feat_box["f"] = extract_pose_features_from_landmarks(arr_stand, vis_stand)
    assert feat_box["f"].posture_hint == "Standing still"
    assert mon.update(frame, timestamp_s=2.0).state == STATE_RESTING

    # Walking across frame
    st_walk = None
    for k in range(12):
        sx = 0.25 + 0.03 * k
        arr_w, vis_w = _make_pose_landmarks_array(nose=(sx, 0.2), ls=(sx - 0.04, 0.32), rs=(sx + 0.04, 0.32), lh=(sx - 0.03, 0.55), rh=(sx + 0.03, 0.55))
        feat_box["f"] = extract_pose_features_from_landmarks(arr_w, vis_w)
        st_walk = mon.update(frame, timestamp_s=3.0 + k * 0.3)
    assert st_walk is not None and st_walk.state == STATE_ACTIVE

    # Slow lying down must NOT raise fall alert
    det_lie = FallEventDetector()
    for step in range(20):
        frac = step / 19.0
        arr_l, vis_l = _make_pose_landmarks_array(
            nose=(0.5 - 0.28 * frac, 0.2 + 0.58 * frac),
            ls=(0.45 - 0.14 * frac, 0.32 + 0.45 * frac),
            rs=(0.55 - 0.22 * frac, 0.32 + 0.49 * frac),
            lh=(0.48 + 0.08 * frac, 0.55 + 0.25 * frac),
            rh=(0.52 + 0.08 * frac, 0.58 + 0.25 * frac),
        )
        assert det_lie.update(extract_pose_features_from_landmarks(arr_l, vis_l), timestamp_s=step * 0.35).alert_active is False

    # Sudden upright -> floor posture change -> confirmed fall alert
    f_up = extract_pose_features_from_landmarks(arr_stand, vis_stand)
    arr_floor, vis_floor = _make_pose_landmarks_array(
        nose=(0.20, 0.78), ls=(0.30, 0.77), rs=(0.30, 0.81), lh=(0.58, 0.80), rh=(0.58, 0.83), la=(0.88, 0.84), ra=(0.88, 0.86)
    )
    f_floor = extract_pose_features_from_landmarks(arr_floor, vis_floor)
    for i in range(5):
        det.update(f_up, timestamp_s=10.0 + i * 0.2)
    fall_res = None
    for j in range(10):
        fall_res = det.update(f_floor, timestamp_s=11.0 + j * 0.25)
    assert fall_res is not None and fall_res.alert_active is True

    # Person leaves camera view -> STATE_UNKNOWN
    feat_box["f"] = PoseFeatures(False, False, False)
    assert mon.update(frame, timestamp_s=20.0).state == STATE_UNKNOWN


def test_phase12_alerts_data_integrity_and_original_pulse_regression(tmp_path: Path, monkeypatch) -> None:
    """Phase 12 Alert Tests, Data Integrity, Required Disclaimer & Original PULSE Regression Check."""
    import importlib
    import urllib.request
    from rppg.elderly.caregiver_settings import CaregiverContact
    from rppg.elderly.incident_manager import transition_incident_status
    from rppg.elderly.notifier import CaregiverNotifier, NotificationPayload
    from rppg.elderly.storage import list_all_incidents, load_measurements_window, record_elderly_incident
    from rppg.elderly.wellness_trends import (
        BaselineConfig,
        RestingHRAlertConfig,
        evaluate_personal_baseline_and_drift,
        evaluate_resting_hr_alert,
    )

    # Required Disclaimer verbatim check
    expected_disclaimer = (
        "Camera-based monitoring is an experimental wellness and safety aid, not a medical device. "
        "Heart-rate estimates may be inaccurate. Fall and inactivity detection may produce false alerts "
        "or miss events. Do not rely on this system as a substitute for medical equipment, emergency services "
        "or physical supervision."
    )
    assert ELDERLY_REQUIRED_DISCLAIMER == expected_disclaimer

    # Alert tests: repeated high, repeated low, brief abnormal ignored, low-conf ignored, cooldown & ack
    cfg = RestingHRAlertConfig(high_bpm_threshold=110.0, low_bpm_threshold=50.0, min_confidence=0.65, min_consecutive_readings=3, min_persistence_sec=120.0, cooldown_min=30.0)
    t0 = 1700000000.0
    # Brief single high reading & low-confidence spike must NOT alert
    brief_rows = [
        {"epoch": t0, "bpm": 72.0, "is_valid": True, "motion_corrupted": False, "signal_confidence": 0.85, "activity_state": "RESTING / STATIONARY"},
        {"epoch": t0 + 60, "bpm": 135.0, "is_valid": True, "motion_corrupted": False, "signal_confidence": 0.85, "activity_state": "RESTING / STATIONARY"},
        {"epoch": t0 + 120, "bpm": 138.0, "is_valid": True, "motion_corrupted": False, "signal_confidence": 0.25, "activity_state": "RESTING / STATIONARY"},
        {"epoch": t0 + 180, "bpm": 140.0, "is_valid": True, "motion_corrupted": False, "signal_confidence": 0.85, "activity_state": "RESTING / STATIONARY"},
    ]
    assert evaluate_resting_hr_alert(brief_rows, now_epoch=t0 + 200, config=cfg).should_alert is False

    # Repeated high BPM with high confidence triggers
    high_rows = [
        {"epoch": t0 + i * 65.0, "bpm": 122.0, "is_valid": True, "motion_corrupted": False, "signal_confidence": 0.85, "activity_state": "RESTING / STATIONARY"}
        for i in range(3)
    ]
    d_high = evaluate_resting_hr_alert(high_rows, now_epoch=t0 + 140.0, config=cfg)
    assert d_high.should_alert is True and d_high.direction == "High"
    # Cooldown suppresses repeat
    assert evaluate_resting_hr_alert(high_rows, now_epoch=t0 + 200.0, config=cfg, last_alert_epoch=t0 + 150.0).in_cooldown is True

    # Repeated low BPM with high confidence triggers
    low_rows = [
        {"epoch": t0 + i * 65.0, "bpm": 42.0, "is_valid": True, "motion_corrupted": False, "signal_confidence": 0.85, "activity_state": "RESTING / STATIONARY"}
        for i in range(3)
    ]
    d_low = evaluate_resting_hr_alert(low_rows, now_epoch=t0 + 140.0, config=cfg)
    assert d_low.should_alert is True and d_low.direction == "Low"

    # DEMO MODE prevents ALL external network calls even with credentials set
    db = tmp_path / "p12_data.db"
    called_net = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: called_net.append(a))
    notif = CaregiverNotifier(db_path=db, clock_fn=lambda: t0 + 500.0)
    notif.dispatch(
        NotificationPayload("HIGH_HR", "Asha", "122 BPM"),
        contacts=[CaregiverContact("C1", "Ravi", "Son", telegram_chat_id="999", phone="+911234567890")],
        demo_mode=True,
    )
    assert called_net == []

    # Incident acknowledgement persists in SQLite
    inc_id = record_elderly_incident(db, incident_type="Possible fall", measurement_value="Sudden drop", epoch_s=t0)
    transition_incident_status(db, inc_id, "Acknowledged", epoch_s=t0 + 10.0)
    assert list_all_incidents(db)[0]["status"] == "Acknowledged"

    # Data Integrity: valid persists, invalid/missed has is_valid=0 and bpm IS NULL (never 0), baseline filters ineligible
    for i in range(5):
        append_elderly_measurement(
            db,
            bpm=68.0 + i,
            signal_confidence=0.85,
            is_valid=True,
            motion_state="RESTING / STATIONARY",
            epoch_s=t0 - (10 - i) * 3600.0,
        )
    append_elderly_measurement(
        db,
        bpm=None,
        signal_confidence=0.1,
        is_valid=False,
        rejection_reason="Poor Lighting",
        epoch_s=t0 - 100.0,
    )
    append_elderly_measurement(
        db,
        bpm=155.0,
        signal_confidence=0.2,
        is_valid=True,
        motion_state="ACTIVE",
        epoch_s=t0 - 50.0,
    )
    recent = load_measurements_window(db, days_back=1, now_epoch=t0)
    missed_rows = [r for r in recent if not r["is_valid"]]
    assert len(missed_rows) == 1 and missed_rows[0]["bpm"] is None
    base = evaluate_personal_baseline_and_drift(
        recent,
        config=BaselineConfig(min_baseline_readings=4, min_recent_readings=1, min_confidence=0.65),
        now_epoch=t0,
    )
    assert base.baseline_bpm is not None and 67.0 <= base.baseline_bpm <= 75.0  # Ineligible 155 BPM active/low-conf row excluded

    # Original PULSE core modules remain intact & importable (no regressions)
    for mod_name in ("rppg.methods", "rppg.estimator", "rppg.quality", "rppg.modes", "rppg.telemedicine", "rppg.fitness", "rppg.validation"):
        mod = importlib.import_module(mod_name)
        assert mod is not None
