"""Step 10 synthetic end-to-end tests: 72 BPM pulse + noise + drift + motion spikes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from rppg.app import _render_final_result
from rppg.cli_video import main as cli_main
from rppg.estimator import BPMEstimate, HeartRateEstimator, MeasurementSession, PipelineFrameOutput
from rppg.guidance import MESSAGES, GuidanceOutput, GuidanceStateMachine
from rppg.quality import QualityMetrics
from rppg.roi import FaceROIExtractor, FrameROIResult, HeadPose, ROIMeasurement, select_primary_face


def _make_roi_frame(
    rgb: tuple[float, float, float],
    *,
    normalized_movement: float = 0.002,
) -> FrameROIResult:
    poly = np.array([[220, 80], [420, 80], [320, 140]], dtype=np.int32)
    lms = np.zeros((468, 2), dtype=np.float32)
    lms[:, 0] = 320.0
    lms[:, 1] = 240.0
    lms[10] = (320.0, 100.0)
    lms[152] = (320.0, 380.0)
    lms[234] = (210.0, 240.0)
    lms[454] = (430.0, 240.0)

    luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    rois = {
        name: ROIMeasurement(name, rgb, 350, 350, float(luma), poly)
        for name in ("forehead", "left_cheek", "right_cheek")
    }
    return FrameROIResult(
        face_detected=True,
        rois=rois,
        face_size_px=150.0,
        normalized_movement=normalized_movement,
        movement_valid=True,
        head_pose=HeadPose(0.0, 0.0, 0.0),
        landmarks_px=lms,
    )


def _good_quality(face_brightness: float = 135.0, frame_unstable: bool = False) -> QualityMetrics:
    return QualityMetrics(
        face_detected=True,
        face_brightness=face_brightness,
        face_contrast=22.0,
        noise_level=2.0,
        unevenness=0.05,
        roi_brightness={"forehead": face_brightness, "left_cheek": face_brightness, "right_cheek": face_brightness},
        flicker_detected=False,
        flicker_freq_hz=None,
        flicker_strength=0.0,
        dim_light=False,
        lighting_state="good",
        is_usable=True,
        guidance="Lighting looks good.",
        frame_unstable=frame_unstable,
        frame_instability_reason="movement" if frame_unstable else "ok",
        unstable_ratio=0.05 if frame_unstable else 0.0,
        unstable_pct=5.0 if frame_unstable else 0.0,
        motion_state="stable",
        motion_usable=True,
        lighting_usable=True,
    )


def test_synthetic_72_bpm_with_noise_drift_and_motion_spikes() -> None:
    """Fake 72 BPM skin RGB + Gaussian noise + slow drift + motion spikes -> 72 +/- 2 BPM."""
    rng = np.random.default_rng(2026)
    fps = 30.0
    duration_s = 14.0
    true_bpm = 72.0  # 1.2 Hz

    est = HeartRateEstimator(window_sec=12.0, min_window_sec=8.0, update_interval_sec=1.0)
    gm = GuidanceStateMachine(min_window_sec=8.0, normal_window_sec=12.0)

    base = np.array([175.0, 135.0, 112.0], dtype=np.float64)
    rel_pulse = np.array([-0.25, -1.0, -0.5], dtype=np.float64) * 0.012

    last_guide = None
    for i in range(int(duration_s * fps)):
        t = i / fps
        pulse = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
        # Slow ambient/exposure drift (linear ramp + 0.12 Hz wave)
        slow_drift = 1.0 + 0.008 * t + 0.04 * np.sin(2.0 * np.pi * 0.12 * t)
        # Sensor noise
        noise = rng.normal(0.0, 0.25, size=3)

        # Isolated motion spikes (~6% of frames, well below 20% instability gate)
        is_spike = (i % 18 == 9)
        if is_spike:
            rgb_vals = (245.0, 20.0, 245.0)
            roi_res = _make_roi_frame(rgb_vals, normalized_movement=0.07)
            qual = _good_quality(frame_unstable=True)
        else:
            rgb_vec = base * slow_drift * (1.0 + pulse * rel_pulse) + noise
            rgb_vals = (float(rgb_vec[0]), float(rgb_vec[1]), float(rgb_vec[2]))
            roi_res = _make_roi_frame(rgb_vals, normalized_movement=0.002)
            qual = _good_quality(frame_unstable=False)

        bp_out = est.update(t, roi_res, quality=qual)
        last_guide = gm.evaluate(
            timestamp_s=t,
            frame_shape=(480, 640),
            roi_result=roi_res,
            quality=qual,
            estimate=bp_out,
        )

    assert last_guide is not None
    assert last_guide.state == "good"
    assert last_guide.show_bpm
    assert last_guide.bpm == pytest.approx(72.0, abs=2.0)
    assert last_guide.confidence > 0.5


def test_increasing_noise_triggers_low_signal_guidance() -> None:
    """When noise overwhelms the 72 BPM pulse, guidance triggers low_signal_quality."""
    rng = np.random.default_rng(77)
    fps = 30.0
    duration_s = 14.0
    true_bpm = 72.0

    est = HeartRateEstimator(window_sec=12.0, min_window_sec=8.0, update_interval_sec=1.0)
    gm = GuidanceStateMachine(min_window_sec=8.0, normal_window_sec=12.0, min_confidence=0.35)

    base = np.array([175.0, 135.0, 112.0], dtype=np.float64)
    rel_pulse = np.array([-0.25, -1.0, -0.5], dtype=np.float64) * 0.004

    last_guide = None
    for i in range(int(duration_s * fps)):
        t = i / fps
        pulse = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
        # Heavy noise overwhelming the subtle 0.4% pulse
        heavy_noise = rng.normal(0.0, 8.0, size=3)
        rgb_vec = np.clip(base * (1.0 + pulse * rel_pulse) + heavy_noise, 20.0, 240.0)
        rgb_vals = (float(rgb_vec[0]), float(rgb_vec[1]), float(rgb_vec[2]))
        roi_res = _make_roi_frame(rgb_vals, normalized_movement=0.002)
        qual = _good_quality(frame_unstable=False)

        bp_out = est.update(t, roi_res, quality=qual)
        last_guide = gm.evaluate(
            timestamp_s=t,
            frame_shape=(480, 640),
            roi_result=roi_res,
            quality=qual,
            estimate=bp_out,
        )

    assert last_guide is not None
    assert last_guide.state == "low_signal_quality"
    assert last_guide.message == MESSAGES["low_signal_quality"]
    assert not last_guide.show_bpm
    assert last_guide.bpm is None


def test_cli_video_runs_cleanly_on_synthetic_clip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    vid = tmp_path / "sample.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (160, 120))
    for _ in range(20):
        w.write(np.zeros((120, 160, 3), dtype=np.uint8))
    w.release()

    rc = cli_main([str(vid)])
    captured = capsys.readouterr().out
    assert rc == 1  # No face in blank frames -> exits 1 cleanly with guidance
    assert "Screening tool, not a medical device." in captured
    assert "Guidance" in captured


def test_step9_72bpm_with_30pct_motion_spikes_pauses_progress_without_reset() -> None:
    """72 BPM + 30% motion spikes -> final BPM 72 +/- 3, progress pauses without resetting."""
    rng = np.random.default_rng(909)
    fps = 30.0
    true_bpm = 72.0
    total_frames = int(46.0 * fps)  # 46 s * 70% clean = ~32.2 s clean

    est = HeartRateEstimator(window_sec=12.0, min_window_sec=10.0, update_interval_sec=1.0)
    gm = GuidanceStateMachine(min_window_sec=10.0, normal_window_sec=12.0)
    sess = MeasurementSession(target_clean_sec=30.0, max_total_sec=60.0)
    sess.start()

    base = np.array([175.0, 135.0, 112.0], dtype=np.float64)
    rel_pulse = np.array([-0.25, -1.0, -0.5], dtype=np.float64) * 0.012

    spike_count = 0
    saw_pause_during_spike = False
    clean_history: list[float] = []

    for i in range(total_frames):
        t = i / fps
        # Exact 30% motion spike frames (3 out of every 10 frames: 0.3s spike per 1s)
        is_spike = (i % 10) >= 7
        if is_spike:
            spike_count += 1
            rgb_vals = (245.0, 5.0, 245.0)
            roi_res = _make_roi_frame(rgb_vals, normalized_movement=0.08)
            qual = _good_quality(frame_unstable=True)
        else:
            pulse = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
            drift = 1.0 + 0.005 * t + 0.03 * np.sin(2.0 * np.pi * 0.1 * t)
            noise = rng.normal(0.0, 0.2, size=3)
            rgb_vec = base * drift * (1.0 + pulse * rel_pulse) + noise
            rgb_vals = (float(rgb_vec[0]), float(rgb_vec[1]), float(rgb_vec[2]))
            roi_res = _make_roi_frame(rgb_vals, normalized_movement=0.002)
            qual = _good_quality(frame_unstable=False)

        bp_out = est.update(t, roi_res, quality=qual)
        guide_out = gm.evaluate(
            timestamp_s=t,
            frame_shape=(480, 640),
            roi_result=roi_res,
            quality=qual,
            estimate=bp_out,
        )
        frame_out = PipelineFrameOutput(t, roi_res, qual, bp_out, guide_out)

        if sess.state in ("settling", "measuring"):
            prev_clean = sess.clean_seconds
            state = sess.update(frame_out)
            clean_history.append(sess.clean_seconds)
            # Progress must never decrease/reset even during 30% motion spikes
            assert sess.clean_seconds >= prev_clean - 1e-9
            if is_spike and state == "measuring" and sess.paused:
                saw_pause_during_spike = True
            if state == "completed":
                break

    spike_fraction = spike_count / float(i + 1)
    assert spike_fraction == pytest.approx(0.30, abs=0.02)
    assert saw_pause_during_spike
    assert sess.state == "completed"
    assert sess.result is not None
    assert sess.result.final_bpm is not None
    assert abs(sess.result.final_bpm - true_bpm) <= 3.0
    print(
        f"\n[Step 9] 72 BPM + 30% spikes -> final={sess.result.final_bpm:.2f} BPM "
        f"(range {sess.result.bpm_min:.1f}-{sess.result.bpm_max:.1f}, "
        f"conf={sess.result.confidence_level}, clean={sess.result.clean_seconds:.1f}s)"
    )


def test_step9_two_faces_in_frame_do_not_cause_reset() -> None:
    """Introducing a second face keeps primary lock and never resets buffer or session."""
    frame = np.full((480, 640, 3), 130, dtype=np.uint8)
    lms_primary = _make_roi_frame((160.0, 130.0, 105.0)).landmarks_px
    assert lms_primary is not None

    # Smaller secondary face in corner
    lms_second = lms_primary.copy() * 0.45
    lms_second[:, 0] -= 180.0
    lms_second[:, 1] -= 80.0

    chosen = select_primary_face([lms_second, lms_primary], (480, 640))
    assert np.allclose(chosen, lms_primary)

    extractor = FaceROIExtractor()
    est = HeartRateEstimator(window_sec=12.0, min_window_sec=10.0)
    gm = GuidanceStateMachine(min_window_sec=10.0, normal_window_sec=12.0)
    sess = MeasurementSession(target_clean_sec=30.0, max_total_sec=60.0)
    sess.start()

    try:
        prev_span = 0.0
        prev_clean_sess = 0.0
        last_guide_msg = ""

        for i in range(480):  # 16 s at 30 Hz: 12s 1-face + 4s 2-faces
            t = i / 30.0
            two_faces = i >= 360
            selected_lms = select_primary_face(
                [lms_second, lms_primary] if two_faces else [lms_primary],
                (480, 640),
            )
            roi_res = extractor.process_landmarks(
                frame,
                selected_lms,
                num_faces_detected=2 if two_faces else 1,
            )
            assert not roi_res.tracking_reset

            # Inject synthetic 75 BPM modulation directly on ROI RGB while keeping quality usable
            pulse = 1.0 + 0.012 * np.sin(2.0 * np.pi * (75.0 / 60.0) * t)
            mod_rois = {
                k: ROIMeasurement(k, (165.0, 130.0 * pulse, 105.0), v.valid_pixels, v.total_pixels, v.mean_luma, v.polygon)
                for k, v in roi_res.rois.items()
            }
            roi_mod = FrameROIResult(
                face_detected=True,
                rois=mod_rois,
                face_size_px=roi_res.face_size_px,
                normalized_movement=roi_res.normalized_movement,
                movement_valid=roi_res.movement_valid,
                head_pose=HeadPose(0.0, 0.0, 0.0),
                landmarks_px=roi_res.landmarks_px,
                num_faces_detected=2 if two_faces else 1,
                tracking_reset=roi_res.tracking_reset,
                face_width_px=roi_res.face_width_px,
            )
            qual = _good_quality(frame_unstable=False)
            bp_out = est.update(t, roi_mod, quality=qual)
            guide = gm.evaluate(
                timestamp_s=t,
                frame_shape=(480, 640),
                roi_result=roi_mod,
                quality=qual,
                estimate=bp_out,
            )
            last_guide_msg = guide.message
            sess.update(PipelineFrameOutput(t, roi_mod, qual, bp_out, guide))

            assert est.buffer.span_sec >= prev_span - 1e-9
            assert sess.clean_seconds >= prev_clean_sess - 1e-9
            prev_span = est.buffer.span_sec
            prev_clean_sess = sess.clean_seconds

        assert est.buffer.span_sec >= 15.0
        assert sess.clean_seconds >= 15.0
        assert last_guide_msg == "Only one person in the frame"
        print(
            f"[Step 9] 2-face lock preserved: buffer={est.buffer.span_sec:.1f}s, "
            f"clean={sess.clean_seconds:.1f}s, msg='{last_guide_msg}'"
        )
    finally:
        extractor.close()


def test_step9_final_result_stays_frozen_after_display() -> None:
    """Once displayed, frozen final result never changes even if bad/different frames arrive."""
    class _FakePlaceholder:
        def __init__(self) -> None:
            self.html = ""

        def markdown(self, text: str, unsafe_allow_html: bool = False) -> None:
            self.html = text

    sess = MeasurementSession(target_clean_sec=30.0, max_total_sec=60.0)
    sess.start()
    fps = 30.0
    true_bpm = 72.0
    base = np.array([175.0, 135.0, 112.0], dtype=np.float64)
    rel_pulse = np.array([-0.25, -1.0, -0.5], dtype=np.float64) * 0.012

    for i in range(int(32.0 * fps)):
        t = i / fps
        pulse = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
        rgb = tuple(float(v) for v in base * (1.0 + pulse * rel_pulse))
        roi_res = _make_roi_frame(rgb)
        qual = _good_quality()
        bp = PipelineFrameOutput(
            t,
            roi_res,
            qual,
            BPMEstimate(72.0, 0.9, "POS", "forehead", "ready"),
            GuidanceOutput("good", 10, MESSAGES["good"], True, 72.0, 0.9, 1.0, 1.0, 0.0, ""),
        )
        if sess.update(bp) == "completed":
            break

    assert sess.state == "completed"
    frozen_res = sess.result
    assert frozen_res is not None
    p = _FakePlaceholder()
    _render_final_result(p, frozen_res)
    initial_html = p.html
    assert "Final Measurement Result" in initial_html

    # Feed blank/noisy/high-rate frames afterwards: frozen result must NOT change
    for extra in range(100):
        t = 35.0 + extra / 10.0
        bad_roi = FrameROIResult(False, {}, 0.0, 0.0, False, None)
        bad_q = _good_quality(frame_unstable=True)
        bad_bp = BPMEstimate(110.0, 0.1, "GREEN", "forehead", "no_face")
        bad_g = GuidanceOutput("no_face", 1, MESSAGES["no_face"], False, None, 0.0, 0.0, 0.0, 10.0, "")
        sess.update(PipelineFrameOutput(t, bad_roi, bad_q, bad_bp, bad_g))

    assert sess.state == "completed"
    assert sess.result == frozen_res
    p2 = _FakePlaceholder()
    _render_final_result(p2, sess.result)
    assert p2.html == initial_html
    print(f"[Step 9] Frozen result unchanged: {frozen_res.final_bpm:.1f} BPM ({frozen_res.confidence_level})")
