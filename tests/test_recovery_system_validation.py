"""Module 10 Validation & Testing Suite for the improved rPPG & Exercise Recovery System.

Covers Tests 1–10:
1. Stationary quality-weighted multi-ROI extraction & high-HR (no 58-60 BPM subharmonic lock)
2. Before-exercise baseline multi-point storage & average
3. After-exercise recovery tracking (10s window / 2s step) + genuine Peak detection
4. Interactive HTML/SVG recovery graph with draggable vertical cursor & toggles
5. Minor head movement tolerance vs keeping tracking alive
6. Major head movement rejection with explicit reasons
7. Low illumination rejection without fabricating BPM
8. Variable-FPS uploaded video timestamp accuracy
9. Independent Session History persistence & rehydration (no cross-session mixing)
10. Camera disconnection / invalid source safe error handling
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from rppg.camera import VideoSource, parse_source
from rppg.estimator import HeartRateEstimator, compute_welch_snr
from rppg.fitness import (
    RecoverySample,
    append_fitness_session,
    baseline_samples_from_history_record,
    build_exercise_config,
    build_exercise_recovery_figure,
    build_fitness_summary_csv_text,
    build_fitness_summary_pdf_bytes,
    build_interactive_recovery_chart_html,
    check_sample_reliability,
    compute_exercise_recovery_metrics,
    create_fitness_session_record,
    load_fitness_sessions,
    metrics_and_samples_from_history_record,
)
from rppg.mode_pages import _build_tech_debug_snapshot
from rppg.quality import QualityMonitor
from rppg.roi import FrameROIResult, HeadPose, ROIMeasurement, score_roi_quality
from rppg.signal_ext import SignalTraceBuffer


def _make_roi_frame_result(
    t: float,
    hr_bpm: float,
    *,
    face_detected: bool = True,
    norm_move: float = 0.002,
    head_pose: HeadPose | None = None,
    forehead_quality: float = 0.90,
    cheek_quality: float = 0.90,
    forehead_noise: float = 0.0,
    drift_hz: float = 0.0,
    drift_amp: float = 0.0,
) -> FrameROIResult:
    if not face_detected:
        return FrameROIResult(
            face_detected=False,
            rois={},
            face_size_px=0.0,
            normalized_movement=0.0,
            movement_valid=False,
            head_pose=None,
            tracking_stability=0.0,
        )

    p = math.sin(2.0 * math.pi * (hr_bpm / 60.0) * t)
    drift = drift_amp * math.sin(2.0 * math.pi * drift_hz * t) if drift_amp > 0.0 and drift_hz > 0.0 else 0.0
    rel = np.array([-0.25, -1.0, -0.5]) * 0.012

    base_fh = np.array([170.0, 130.0, 110.0]) * (1.0 + p * rel + drift + forehead_noise * math.sin(17.3 * t))
    base_ck = np.array([165.0, 125.0, 105.0]) * (1.0 + p * rel + drift)
    poly = np.array([[10, 10], [40, 10], [40, 30]], dtype=np.int32)

    rois = {
        "forehead": ROIMeasurement(
            "forehead",
            (float(base_fh[0]), float(base_fh[1]), float(base_fh[2])),
            220 if forehead_quality >= 0.3 else 20,
            300,
            135.0,
            poly,
            quality_score=forehead_quality,
            quality_status="good" if forehead_quality >= 0.6 else "hair_or_shadow",
        ),
        "left_cheek": ROIMeasurement(
            "left_cheek",
            (float(base_ck[0]), float(base_ck[1]), float(base_ck[2])),
            240,
            260,
            130.0,
            poly,
            quality_score=cheek_quality,
            quality_status="good",
        ),
        "right_cheek": ROIMeasurement(
            "right_cheek",
            (float(base_ck[0]), float(base_ck[1]), float(base_ck[2])),
            240,
            260,
            130.0,
            poly,
            quality_score=cheek_quality,
            quality_status="good",
        ),
    }
    return FrameROIResult(
        face_detected=True,
        rois=rois,
        face_size_px=155.0,
        normalized_movement=norm_move,
        movement_valid=True,
        head_pose=head_pose or HeadPose(0.0, 0.0, 0.0),
        num_faces_detected=1,
        face_width_px=145.0,
        tracking_stability=float(np.clip(1.0 - norm_move / 0.06, 0.0, 1.0)),
    )


def test_1_stationary_quality_weighted_roi_and_high_hr_subharmonic_fix() -> None:
    """TEST 1: Quality-weighted ROI fusion ignores noisy forehead & avoids 58-60 BPM lock at >115 BPM."""
    # Verify score_roi_quality rejects specular glare & dark hair/shadow ROIs
    poly_mask = np.ones((20, 20), dtype=np.uint8) * 255
    good_crop = np.full((20, 20, 3), 135, dtype=np.uint8)
    s_good, lbl_good = score_roi_quality(
        crop_bgr=good_crop, poly_mask=poly_mask, valid_mask=(poly_mask > 0), valid_pixels=360, total_pixels=400, mean_luma=135.0
    )
    assert s_good >= 0.6 and lbl_good == "good"

    glare_crop = np.full((20, 20, 3), 252, dtype=np.uint8)
    s_glare, lbl_glare = score_roi_quality(
        crop_bgr=glare_crop, poly_mask=poly_mask, valid_mask=(poly_mask > 0), valid_pixels=360, total_pixels=400, mean_luma=252.0
    )
    assert s_glare < s_good and lbl_glare == "specular_glare"

    # Subharmonic 58-60 BPM regression test: 120 BPM (2.0 Hz) pulse with 1.0 Hz (~60 BPM) sway leakage
    fps = 30.0
    t = np.arange(int(12.0 * fps), dtype=np.float64) / fps
    # Comparable 1.0 Hz subharmonic energy that previously caused 58-60 BPM locking!
    pulse_120_with_leak = np.sin(2.0 * np.pi * 2.0 * t) + 0.92 * np.sin(2.0 * np.pi * 1.0 * t)
    est_bpm, peak_hz, _, _, _, _ = compute_welch_snr(pulse_120_with_leak, fps=fps)
    assert est_bpm == pytest.approx(120.0, abs=3.0)
    assert peak_hz == pytest.approx(2.0, abs=0.06)

    # Multi-ROI quality-weighted estimator recovering elevated post-exercise HR (138 BPM) cleanly
    est = HeartRateEstimator(
        window_sec=10.0,
        min_window_sec=6.0,
        update_interval_sec=2.0,
        max_jump_bpm_per_sec=18.0,
        use_quality_weighted_roi=True,
    )
    out = None
    for i in range(int(11.0 * 30)):
        ts = i / 30.0
        # Noisy forehead (hair) vs clean cheeks carrying 138 BPM
        roi_res = _make_roi_frame_result(
            ts,
            hr_bpm=138.0,
            forehead_quality=0.15,
            cheek_quality=0.95,
            forehead_noise=0.05,
        )
        out = est.update(ts, roi_res)
    assert out is not None and out.bpm is not None
    assert out.bpm == pytest.approx(138.0, abs=3.0)
    assert out.confidence >= 0.40


def test_2_and_3_baseline_then_exercise_recovery_10s_rolling_peak_detection() -> None:
    """TEST 2 & 3: Timestamped baseline samples (<0s) + separate fast 10s/2s Stage 2 recovery peak."""
    # Stage 1 Baseline ~68 BPM
    base_samples = [
        RecoverySample(-20.0, 67.5, 0.85, series="baseline", signal_quality_label="High"),
        RecoverySample(-14.0, 68.2, 0.88, series="baseline", signal_quality_label="High"),
        RecoverySample(-8.0, 68.0, 0.86, series="baseline", signal_quality_label="High"),
        RecoverySample(-2.0, 67.8, 0.87, series="baseline", signal_quality_label="High"),
    ]
    baseline_avg = float(np.mean([s.bpm for s in base_samples]))

    # Stage 2 Recovery starts fresh at high rate (134 BPM peak at t=4s, then settling to 98 BPM by t=62s)
    est = HeartRateEstimator(
        window_sec=10.0,
        min_window_sec=6.0,
        update_interval_sec=2.0,
        max_jump_bpm_per_sec=18.0,
        use_quality_weighted_roi=True,
    )
    rec_samples: list[RecoverySample] = []
    last_tick = -10.0
    # Feed 16s segment stepping from 126 -> 136 -> 124 BPM
    for i in range(int(16.0 * 30)):
        ts = i / 30.0
        hr = 126.0 if ts < 4.0 else (136.0 if ts < 10.0 else 124.0)
        out = est.update(ts, _make_roi_frame_result(ts, hr_bpm=hr))
        if (ts - last_tick) >= 2.0 and out.bpm is not None and out.confidence >= 0.40:
            last_tick = ts
            rec_samples.append(
                RecoverySample(
                    elapsed_sec=round(ts, 1),
                    bpm=float(out.bpm),
                    confidence=float(out.confidence),
                    series="recovery",
                )
            )
    assert len(rec_samples) >= 3
    assert max(s.bpm for s in rec_samples) > 120.0  # Never stuck at 58-60 BPM!

    # Peak detection must select the highest valid reading (not assume t=0 is peak)
    explicit_rec = [
        RecoverySample(2.0, 128.0, 0.82, series="recovery"),
        RecoverySample(8.0, 141.5, 0.90, series="recovery"),  # True peak after 8s!
        RecoverySample(30.0, 121.0, 0.88, series="recovery"),
        RecoverySample(60.0, 103.5, 0.89, series="recovery"),
    ]
    metrics = compute_exercise_recovery_metrics(
        baseline_bpm=baseline_avg,
        baseline_confidence=0.86,
        baseline_confidence_level="High",
        samples=explicit_rec,
        baseline_samples=base_samples,
    )
    assert metrics.sufficient_data is True
    assert metrics.peak_after_bpm == pytest.approx(141.5)
    assert metrics.peak_time_sec == pytest.approx(8.0)
    assert metrics.hrr_1min_bpm == pytest.approx(141.5 - 103.5)
    assert metrics.baseline_points_count == 4


def test_4_interactive_recovery_graph_and_pdf_combined_series() -> None:
    """TEST 4: Interactive HTML/SVG chart renders Green baseline + Blue recovery + draggable cursor."""
    base = [
        RecoverySample(-16.0, 68.0, 0.84, series="baseline"),
        RecoverySample(-8.0, 69.0, 0.86, series="baseline"),
    ]
    rec = [
        RecoverySample(2.0, 132.0, 0.85, series="recovery"),
        RecoverySample(12.0, 139.0, 0.90, series="recovery"),
        RecoverySample(30.0, 121.0, 0.88, series="recovery"),
        RecoverySample(60.0, 102.0, 0.91, series="recovery"),
    ]
    metrics = compute_exercise_recovery_metrics(
        baseline_bpm=68.5,
        baseline_confidence=0.85,
        samples=rec,
        baseline_samples=base,
    )
    html_out = build_interactive_recovery_chart_html(metrics, rec, baseline_samples=base)
    assert "#22C55E" in html_out  # Green baseline line
    assert "#38BDF8" in html_out  # Blue recovery line
    assert "pointerdown" in html_out and "pointermove" in html_out  # Draggable cursor
    assert "Zoom +" in html_out and "Reset Zoom" in html_out
    assert "Selected Time" in html_out and "Selected BPM" in html_out and "Change From Peak" in html_out

    # Extract embedded JSON payload to verify real baseline & recovery separation
    start_tok = "const D = "
    idx = html_out.index(start_tok) + len(start_tok)
    end_idx = html_out.index(";\n", idx)
    parsed = json.loads(html_out[idx:end_idx])
    assert len(parsed["baseline"]) == 2 and all(p["t"] < 0 for p in parsed["baseline"])
    assert len(parsed["recovery"]) == 4 and parsed["peakBpm"] == pytest.approx(139.0)

    # Matplotlib PDF summary also includes combined baseline + recovery without error
    pdf = build_fitness_summary_pdf_bytes(metrics=metrics, samples=rec, baseline_samples=base, config=build_exercise_config(category="MODERATE CARDIO"))
    csv_txt = build_fitness_summary_csv_text(metrics=metrics, samples=rec, baseline_samples=base, config=build_exercise_config(category="MODERATE CARDIO"))
    assert pdf.startswith(b"%PDF")
    assert "baseline,-16.0,68.0" in csv_txt and "recovery,12.0,139.0" in csv_txt


def test_5_and_6_minor_vs_major_movement_gating() -> None:
    """TEST 5 & 6: Minor sway stays usable; major movement rejects with explicit reason."""
    qm = QualityMonitor(motion_high_threshold=0.045, motion_low_threshold=0.025)
    bright_frame = np.full((120, 160, 3), 140, dtype=np.uint8)

    # TEST 5: Minor subtle sway (0.016 < 0.045) stays usable & marked minor_movement
    last_q = None
    for i in range(30):
        ts = i * 0.05
        res = _make_roi_frame_result(ts, 75.0, norm_move=0.016, head_pose=HeadPose(3.0, -5.0, 1.5))
        last_q, _ = qm.update(ts, bright_frame, res)
    assert last_q is not None
    assert last_q.motion_usable is True
    assert last_q.frame_unstable is False
    assert last_q.motion_level == "minor_movement"

    # TEST 6: Major sustained movement (0.095 > 0.045) rejects cleanly with explicit reason
    for i in range(30, 80):
        ts = i * 0.05
        res = _make_roi_frame_result(ts, 75.0, norm_move=0.095, head_pose=HeadPose(3.0, -5.0, 1.5))
        last_q, _ = qm.update(ts, bright_frame, res)
    assert last_q.frame_unstable is True
    assert last_q.motion_level == "major_movement"
    ok, rej = check_sample_reliability(
        bpm=75.0,
        confidence=0.80,
        face_detected=True,
        frame_unstable=last_q.frame_unstable,
        motion_usable=last_q.motion_usable,
        lighting_usable=last_q.lighting_usable,
        show_bpm=True,
    )
    assert ok is False and rej == "motion_corrupted"


def test_7_low_illumination_rejects_without_fabricating_bpm() -> None:
    """TEST 7: Extremely dark illumination reports too_dark and rejects recovery reading."""
    qm = QualityMonitor()
    dark_frame = np.full((120, 160, 3), 10, dtype=np.uint8)
    poly = np.array([[10, 10], [40, 10], [40, 30]], dtype=np.int32)
    dark_rois = {
        "forehead": ROIMeasurement("forehead", (12.0, 11.0, 10.0), 120, 150, 11.2, poly, quality_score=0.2, quality_status="hair_or_shadow")
    }
    roi_dark = FrameROIResult(face_detected=True, rois=dark_rois, face_size_px=120.0, normalized_movement=0.002, movement_valid=True, head_pose=HeadPose(0.0, 0.0, 0.0))
    q, _ = qm.update(1.0, dark_frame, roi_dark)
    assert q.lighting_state == "too_dark"
    assert q.lighting_usable is False
    ok, reason = check_sample_reliability(
        bpm=None,
        confidence=0.0,
        face_detected=True,
        frame_unstable=q.frame_unstable,
        motion_usable=q.motion_usable,
        lighting_usable=q.lighting_usable,
        show_bpm=False,
    )
    assert ok is False and reason == "lighting_unusable"


def test_8_variable_fps_video_respects_actual_timestamps(tmp_path: Path) -> None:
    """TEST 8: 18 FPS uploaded video clip uses true frame timestamps -> accurate BPM regardless of playback rate."""
    clip_path = tmp_path / "pulse_18fps.avi"
    fps_actual = 18.0
    true_hr = 90.0  # 1.5 Hz
    n_frames = int(12.0 * fps_actual)

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(clip_path), fourcc, fps_actual, (160, 120))
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            t = i / fps_actual
            # Embed cardiac signal strongly into BGR uint8 pixels (R=170, G=130, B=110)
            p = math.sin(2.0 * math.pi * (true_hr / 60.0) * t)
            g_val = int(np.clip(round(135.0 - 12.0 * p), 0, 255))
            r_val = int(np.clip(round(170.0 - 3.0 * p), 0, 255))
            b_val = int(np.clip(round(115.0 - 6.0 * p), 0, 255))
            img = np.full((120, 160, 3), (b_val, g_val, r_val), dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()

    buf = SignalTraceBuffer(window_sec=20.0, target_fps=30.0)
    with VideoSource(clip_path, threaded=False) as src:
        assert src.source_kind == "file"
        assert src.effective_fps == pytest.approx(18.0, abs=1.5)
        for pkt in src.frames():
            b, g, r = pkt.frame[40:80, 50:110].mean(axis=(0, 1))
            buf.add_rgb_sample(pkt.timestamp, {"forehead": (float(r), float(g), float(b))})

    tr = buf.get_resampled_traces(min_duration_sec=8.0)["forehead"]
    assert tr.actual_input_fps == pytest.approx(18.0, abs=2.5)
    bpm_est, _, _, _, _, _ = compute_welch_snr(tr.rgb[:, 1] / np.mean(tr.rgb[:, 1]) - 1.0, fps=tr.fps)
    assert bpm_est == pytest.approx(true_hr, abs=3.5)


def test_9_and_10_session_history_isolation_and_camera_disconnect(tmp_path: Path) -> None:
    """TEST 9 & 10: Independent sessions never mix data; camera disconnect fails safely."""
    hist_path = tmp_path / "sessions" / "fitness_sessions.json"

    s1_base = [RecoverySample(-10.0, 64.0, 0.85, series="baseline")]
    s1_rec = [RecoverySample(5.0, 128.0, 0.88, series="recovery"), RecoverySample(35.0, 110.0, 0.89, series="recovery"), RecoverySample(62.0, 95.0, 0.90, series="recovery")]
    m1 = compute_exercise_recovery_metrics(baseline_bpm=64.0, baseline_confidence=0.85, samples=s1_rec, baseline_samples=s1_base)
    rec1 = append_fitness_session(hist_path, create_fitness_session_record(metrics=m1, samples=s1_rec, baseline_samples=s1_base, config=build_exercise_config(category="MODERATE CARDIO", selected_exercise="Jogging"), camera_source_type="Webcam"))

    s2_base = [RecoverySample(-10.0, 74.0, 0.82, series="baseline")]
    s2_rec = [RecoverySample(4.0, 152.0, 0.86, series="recovery"), RecoverySample(32.0, 134.0, 0.87, series="recovery"), RecoverySample(60.0, 118.0, 0.88, series="recovery")]
    m2 = compute_exercise_recovery_metrics(baseline_bpm=74.0, baseline_confidence=0.82, samples=s2_rec, baseline_samples=s2_base)
    rec2 = append_fitness_session(hist_path, create_fitness_session_record(metrics=m2, samples=s2_rec, baseline_samples=s2_base, config=build_exercise_config(category="HIGH-INTENSITY CARDIO", selected_exercise="HIIT / Burpees"), camera_source_type="Uploaded Video"))

    loaded = load_fitness_sessions(hist_path)
    assert len(loaded) == 2
    assert loaded[0]["session_id"] != loaded[1]["session_id"]
    m1_re, s1_re, cfg1_re = metrics_and_samples_from_history_record(loaded[0])
    b1_re = baseline_samples_from_history_record(loaded[0])
    m2_re, s2_re, cfg2_re = metrics_and_samples_from_history_record(loaded[1])
    b2_re = baseline_samples_from_history_record(loaded[1])

    assert cfg1_re["exercise"] == "Jogging" and m1_re.peak_after_bpm == pytest.approx(128.0) and len(b1_re) == 1 and b1_re[0].bpm == pytest.approx(64.0)
    assert cfg2_re["exercise"] == "HIIT / Burpees" and m2_re.peak_after_bpm == pytest.approx(152.0) and len(b2_re) == 1 and b2_re[0].bpm == pytest.approx(74.0)

    # Also verify Module 6 technical debug snapshot builds all 19 expected telemetry keys
    from rppg.guidance import GuidanceOutput
    from rppg.estimator import BPMEstimate, PipelineFrameOutput
    from rppg.quality import QualityMetrics

    fake_out = PipelineFrameOutput(
        timestamp_s=10.0,
        roi_result=_make_roi_frame_result(10.0, 130.0),
        quality=QualityMetrics(True, 135.0, 28.0, 1.0, 0.05, {}, False, None, 0.0, False, "good", True, "Good"),
        estimate=BPMEstimate(bpm=130.0, confidence=0.88, method="POS", roi="combined_skin", status="ready", snr_db=6.2, peak_freq_hz=2.167),
        guidance=GuidanceOutput("good", 10, "Good", True, 130.0, 0.88, 1.0, 1.0, 0.0, "100%"),
    )
    snap = _build_tech_debug_snapshot(
        fake_out, video_fps=29.8, processing_fps=28.5, frames_collected=300, meas_duration_s=10.0, valid_count=5, rejected_count=1, latest_rej_reason="motion_corrupted"
    )
    assert len(snap) == 19
    assert snap["Face detected"].startswith("YES")
    assert snap["Current estimated BPM"] == "130.0 BPM"

    # TEST 10: Disconnected/missing camera source fails cleanly with informative exception
    with pytest.raises((FileNotFoundError, RuntimeError)):
        with VideoSource(tmp_path / "does_not_exist.mp4") as _bad:
            pass
    assert parse_source("rtsp://user:pass@192.168.1.10/stream")[1] == "stream"
