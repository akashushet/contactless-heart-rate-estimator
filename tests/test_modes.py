"""Unit tests for Part 4 use-case modes (Telemedicine, Driver, Elderly, Fitness, EAR, PDF/CSV)."""

from __future__ import annotations

import base64
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rppg.estimator import BPMEstimate, MeasurementResult, PipelineFrameOutput, SegmentEstimate
from rppg.guidance import MESSAGES, GuidanceOutput
from rppg.modes import (
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
    SESSION_HISTORY_COLUMNS,
    DriverMonitor,
    ElderlyMonitor,
    append_session_history,
    build_fitness_recovery_figure,
    build_telemedicine_csv_text,
    build_telemedicine_pdf_bytes,
    compute_eye_aspect_ratio,
    compute_hrv_rmssd_ms,
    estimate_breathing_rate_bpm,
    load_session_history,
    make_alert_beep_wav_base64,
    session_history_to_csv_text,
    simulate_low_bandwidth_frame,
    snr_db_to_bar_ratio,
    summarize_fitness_recovery,
)
from rppg.quality import QualityMetrics
from rppg.roi import FrameROIResult, HeadPose


def _eye_landmarks(open_eyes: bool = True) -> np.ndarray:
    lms = np.zeros((468, 2), dtype=np.float32)
    h_gap = 9.0 if open_eyes else 1.5  # vertical vs horizontal width 30 -> EAR 0.30 vs 0.05
    for idx_tuple, cx in ((RIGHT_EYE_EAR_INDICES, 200.0), (LEFT_EYE_EAR_INDICES, 400.0)):
        p1, p2, p3, p4, p5, p6 = idx_tuple
        lms[p1] = (cx - 15.0, 200.0)
        lms[p4] = (cx + 15.0, 200.0)
        lms[p2] = (cx - 5.0, 200.0 - h_gap * 0.5)
        lms[p6] = (cx - 5.0, 200.0 + h_gap * 0.5)
        lms[p3] = (cx + 5.0, 200.0 - h_gap * 0.5)
        lms[p5] = (cx + 5.0, 200.0 + h_gap * 0.5)
    return lms


def _driver_frame(t: float, *, open_eyes: bool = True, pitch: float = 0.0, bpm: float = 72.0) -> PipelineFrameOutput:
    lms = _eye_landmarks(open_eyes=open_eyes)
    roi = FrameROIResult(True, {}, 120.0, 0.002, True, HeadPose(0.0, pitch, 0.0), lms)
    q = QualityMetrics(True, 130.0, 20.0, 2.0, 0.05, {}, False, None, 0.0, False, "good", True, "ok")
    est = BPMEstimate(bpm, 0.9, "POS", "forehead", "ready")
    g = GuidanceOutput("good", 10, MESSAGES["good"], True, bpm, 0.9, 1.0, 1.0, 0.0, "")
    return PipelineFrameOutput(t, roi, q, est, g)


def test_telemedicine_breathing_rate_low_bandwidth_and_pdf_csv() -> None:
    # 15 breaths/min = 0.25 Hz respiratory oscillation in green channel
    fps = 20.0
    ts = np.arange(0.0, 25.0, 1.0 / fps)
    resp = 1.0 + 0.01 * np.sin(2.0 * np.pi * (15.0 / 60.0) * ts)
    cardiac = 1.0 + 0.004 * np.sin(2.0 * np.pi * (72.0 / 60.0) * ts)
    rgb = np.column_stack([160.0 * resp, 130.0 * resp * cardiac, 105.0 * resp])
    br = estimate_breathing_rate_bpm(ts, rgb)
    assert br is not None
    assert br == pytest.approx(15.0, abs=1.8)

    # Low-bandwidth frame simulation preserves brightness (no contrast enhancement)
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    deg = simulate_low_bandwidth_frame(frame, severity_pct=80)
    assert deg.shape == frame.shape
    assert float(np.mean(deg)) == pytest.approx(128.0, abs=3.0)

    res = MeasurementResult(
        status="completed",
        final_bpm=74.2,
        bpm_min=71.0,
        bpm_max=77.0,
        confidence_level="High",
        clean_seconds=30.0,
        elapsed_seconds=32.0,
        segments=(SegmentEstimate(0, 0.0, 10.0, 74.2, "POS", "forehead", 6.5, True),),
    )
    pdf_bytes = build_telemedicine_pdf_bytes(res, breathing_bpm=br, mean_snr_db=6.5, date_str="2026-12-07 12:00:00")
    assert pdf_bytes.startswith(b"%PDF-")

    csv_text = build_telemedicine_csv_text(res, breathing_bpm=br, mean_snr_db=6.5, date_str="2026-12-07 12:00:00")
    assert "Screening only, not a diagnosis" in csv_text
    assert "74.2" in csv_text


def test_driver_monitor_ear_blink_closure_alert_nod_and_beep() -> None:
    open_ear = compute_eye_aspect_ratio(_eye_landmarks(open_eyes=True))
    closed_ear = compute_eye_aspect_ratio(_eye_landmarks(open_eyes=False))
    assert open_ear is not None and open_ear > 0.25
    assert closed_ear is not None and closed_ear < 0.10

    drv = DriverMonitor(ear_threshold=0.21, closure_alert_sec=1.5, nod_pitch_deg=22.0)
    # Normal blink (0.2s closed then open) -> counted as blink, NO alert
    drv.update(_driver_frame(0.0, open_eyes=True))
    drv.update(_driver_frame(0.2, open_eyes=False))
    st_open = drv.update(_driver_frame(0.4, open_eyes=True))
    assert st_open.blink_rate_per_min == 1.0
    assert not st_open.alert_active

    # Prolonged eye closure (> 1.5s) triggers drowsiness alert
    drv.update(_driver_frame(1.0, open_eyes=False))
    st_mid = drv.update(_driver_frame(2.0, open_eyes=False))
    assert not st_mid.alert_active  # 1.0s < 1.5s
    st_alert = drv.update(_driver_frame(2.7, open_eyes=False))
    assert st_alert.alert_active
    assert "Eyes closed" in st_alert.alert_reason

    # Head nod down while eyes open also triggers alert
    st_nod = drv.update(_driver_frame(4.0, open_eyes=True, pitch=-28.0))
    assert st_nod.alert_active
    assert st_nod.head_nod_down

    wav_b64 = make_alert_beep_wav_base64()
    raw_wav = base64.b64decode(wav_b64)
    assert raw_wav.startswith(b"RIFF")


def test_elderly_monitor_minute_logging_and_3_consecutive_alert(tmp_path: Path) -> None:
    log_csv = tmp_path / "elderly_day.csv"
    mon = ElderlyMonitor(log_interval_sec=60.0, high_bpm=110.0, low_bpm=45.0, consecutive_needed=3)

    # First log at t=0 -> 115 BPM (1/3)
    assert mon.maybe_log(0.0, 115.0, 0.9, csv_path=log_csv)
    # Ignored at t=30s (< 60s)
    assert not mon.maybe_log(30.0, 118.0, 0.9, csv_path=log_csv)
    # Second log at t=60s -> 116 BPM (2/3, still no alert)
    assert mon.maybe_log(60.0, 116.0, 0.9, csv_path=log_csv)
    assert mon.check_alert() is None
    # Third consecutive > 110 at t=120s -> raises alert
    assert mon.maybe_log(120.0, 119.0, 0.9, csv_path=log_csv)
    alert_hi = mon.check_alert()
    assert alert_hi is not None and "above 110" in alert_hi

    # Also alerts on 3 consecutive < 45 BPM
    mon2 = ElderlyMonitor(log_interval_sec=60.0)
    for k, bpm in enumerate((42.0, 41.0, 43.0)):
        mon2.maybe_log(k * 60.0, bpm, 0.9)
    alert_lo = mon2.check_alert()
    assert alert_lo is not None and "below 45" in alert_lo


def test_fitness_recovery_and_hrv_rmssd() -> None:
    summary = summarize_fitness_recovery(66.0, [(0.0, 128.0), (20.0, 110.0), (40.0, 94.0), (60.0, 82.0)])
    assert summary is not None
    assert summary.peak_after_bpm == pytest.approx(128.0)
    assert summary.exercise_delta_bpm == pytest.approx(62.0)
    assert summary.recovery_drop_bpm == pytest.approx(46.0)

    fig = build_fitness_recovery_figure(66.0, [(0.0, 128.0), (60.0, 82.0)])
    assert fig is not None
    plt.close(fig)

    t = np.arange(0.0, 12.0, 1.0 / 30.0)
    rmssd = compute_hrv_rmssd_ms(np.sin(2.0 * np.pi * (72.0 / 60.0) * t), fps=30.0)
    assert rmssd is not None and rmssd >= 0.0


def test_part5_snr_bar_and_session_history(tmp_path: Path) -> None:
    r_na, lbl_na = snr_db_to_bar_ratio(None)
    assert r_na == 0.0 and lbl_na == "N/A"
    r_hi, lbl_hi = snr_db_to_bar_ratio(7.0)
    assert r_hi > 0.7 and "High" in lbl_hi
    r_lo, lbl_lo = snr_db_to_bar_ratio(-1.0)
    assert 0.0 < r_lo < 0.5 and "Low" in lbl_lo

    hist_csv = tmp_path / "session_history.csv"
    res = MeasurementResult(
        status="completed",
        final_bpm=73.4,
        bpm_min=71.0,
        bpm_max=76.0,
        confidence_level="High",
        clean_seconds=30.0,
        elapsed_seconds=31.0,
        segments=(SegmentEstimate(0, 0.0, 10.0, 73.4, "POS", "forehead", 7.0, True),),
    )
    append_session_history(
        hist_csv,
        mode="Live Estimator",
        result=res,
        breathing_bpm=14.8,
        hrv_rmssd_ms=34.2,
        mean_snr_db=7.0,
        method_used="POS",
    )
    rows = load_session_history(hist_csv)
    assert len(rows) == 1
    for col in SESSION_HISTORY_COLUMNS:
        assert col in rows[0]
    assert rows[0]["final_bpm"] == "73.4"
    assert rows[0]["hrv_rmssd_ms_experimental"] == "34.2"
    csv_text = session_history_to_csv_text(rows)
    assert "breathing_bpm" in csv_text and "hrv_rmssd_ms_experimental" in csv_text


def test_phase1_3d_assets_and_glb_valid() -> None:
    from rppg.three_bridge import _FRONTEND_DIR, frontend_assets_status

    status = frontend_assets_status()
    assert all(status.values()), f"Missing frontend assets: {status}"
    glb_bytes = (_FRONTEND_DIR / "assets" / "heart.glb").read_bytes()
    assert glb_bytes[:4] == b"glTF"
    assert len(glb_bytes) > 50_000
