"""Unit tests for rppg.quality and dim-light / background-subtraction integration."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.estimator import HeartRateEstimator, compute_welch_snr
from rppg.methods import green_rppg
from rppg.quality import (
    QualityMonitor,
    detect_background_flicker,
    estimate_spatial_noise,
    extract_background_patch,
    subtract_background_signal,
)
from rppg.roi import FrameROIResult, ROIMeasurement, extract_roi_measurements
from tests.test_roi import _make_synthetic_landmarks


def test_background_patch_excludes_face_region() -> None:
    frame = np.full((480, 640, 3), 210, dtype=np.uint8)
    lms = _make_synthetic_landmarks()
    # Paint dark face area inside landmarks
    frame[60:380, 200:440] = (30, 30, 30)

    bg = extract_background_patch(frame, lms)
    assert bg.pixel_count > 1000
    assert bg.mean_luma == pytest.approx(210.0, abs=1.0)


def test_spatial_noise_estimator_distinguishes_clean_and_noisy() -> None:
    rng = np.random.default_rng(11)
    clean = np.full((120, 120), 128.0, dtype=np.uint8)
    noisy_f = np.clip(128.0 + rng.normal(0.0, 10.0, size=(120, 120)), 0, 255).astype(np.uint8)

    assert estimate_spatial_noise(clean) < 1.0
    assert estimate_spatial_noise(noisy_f) == pytest.approx(10.0, abs=2.0)


@pytest.mark.parametrize("flicker_hz", [2.0, 10.0])  # 2 Hz in-band and 10 Hz aliased 50/100 Hz
def test_flicker_detection_in_band_and_aliased(flicker_hz: float) -> None:
    fps = 30.0
    ts = np.arange(int(8.0 * fps), dtype=np.float64) / fps
    bg_luma = 160.0 * (1.0 + 0.04 * np.sin(2.0 * np.pi * flicker_hz * ts))

    detected, freq, strength = detect_background_flicker(ts, bg_luma, target_fps=fps)
    assert detected
    assert freq is not None
    assert freq == pytest.approx(flicker_hz, abs=0.4)
    assert strength > 0.015

    # Steady background has no flicker
    steady = np.full_like(ts, 160.0)
    det_steady, _, _ = detect_background_flicker(ts, steady, target_fps=fps)
    assert not det_steady


def test_background_subtraction_cancels_global_flicker_for_green() -> None:
    """Global lighting modulation subtracted via background patch rescues GREEN BPM."""
    fps = 30.0
    t = np.arange(int(12.0 * fps), dtype=np.float64) / fps
    true_bpm = 75.0  # 1.25 Hz
    flicker_hz = 2.1  # 126 BPM global room-light flicker

    pulse = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
    rel_pulse = np.array([-0.25, -1.0, -0.5]) * 0.008
    global_mod = 1.0 + 0.06 * np.sin(2.0 * np.pi * flicker_hz * t)

    roi_rgb = np.array([170.0, 130.0, 110.0]) * (1.0 + pulse[:, None] * rel_pulse) * global_mod[:, None]
    bg_rgb = np.array([200.0, 200.0, 200.0]) * global_mod[:, None]

    # Without subtraction, GREEN locks onto the 126 BPM flicker
    bpm_raw_green, *_ = compute_welch_snr(green_rppg(roi_rgb, fps), fps)
    assert bpm_raw_green == pytest.approx(flicker_hz * 60.0, abs=3.0)

    # With background subtraction, GREEN recovers the true 75 BPM pulse
    roi_corr = subtract_background_signal(roi_rgb, bg_rgb)
    bpm_corr_green, *_ = compute_welch_snr(green_rppg(roi_corr, fps), fps)
    assert bpm_corr_green == pytest.approx(true_bpm, abs=2.0)


def test_dim_light_enlarges_roi_and_uses_20s_window() -> None:
    lms = _make_synthetic_landmarks()
    frame_dim = np.full((480, 640, 3), (38, 46, 58), dtype=np.uint8)  # dim even lighting (~48 luma)

    normal_rois = extract_roi_measurements(frame_dim, lms, expand_for_dim_light=False)
    dim_rois = extract_roi_measurements(frame_dim, lms, expand_for_dim_light=True)

    for name in ("forehead", "left_cheek", "right_cheek"):
        assert dim_rois[name].valid_pixels > normal_rois[name].valid_pixels

    # Feed 20 s of dim skin trace and verify estimator uses >12 s (up to 20 s) + combined_skin
    est = HeartRateEstimator(window_sec=12.0, dim_window_sec=20.0, min_window_sec=8.0)
    monitor = QualityMonitor()
    roi_res = FrameROIResult(
        face_detected=True,
        rois=dim_rois,
        face_size_px=150.0,
        normalized_movement=0.0,
        movement_valid=True,
        head_pose=None,
        landmarks_px=lms,
    )
    quality, bg = monitor.update(0.0, frame_dim, roi_res)
    assert quality.lighting_state == "dim"
    assert quality.dim_light
    assert quality.is_usable

    for i in range(int(20.0 * 30)):
        t = i / 30.0
        p = np.sin(2.0 * np.pi * (72.0 / 60.0) * t)
        rgb = (
            float(58.0 * (1.0 - 0.003 * p)),
            float(46.0 * (1.0 - 0.010 * p)),
            float(38.0 * (1.0 - 0.005 * p)),
        )
        out = est.update_rgb(
            t,
            {"forehead": rgb, "left_cheek": rgb, "right_cheek": rgb},
            quality=quality,
        )

    assert out.bpm == pytest.approx(72.0, abs=1.5)
    assert out.buffer_duration_s > 18.0
    assert any(c.roi == "combined_skin" for c in out.candidates)


def test_too_dark_and_uneven_lighting_give_guidance_instead_of_bpm() -> None:
    lms = _make_synthetic_landmarks()
    monitor = QualityMonitor()

    # Case 1: Too dark (luma ~ 15)
    dark_frame = np.full((480, 640, 3), 15, dtype=np.uint8)
    dark_rois = {
        name: ROIMeasurement(name, (15.0, 15.0, 15.0), 300, 300, 15.0, np.zeros((3, 2), np.int32))
        for name in ("forehead", "left_cheek", "right_cheek")
    }
    dark_res = FrameROIResult(True, dark_rois, 150.0, 0.0, True, None, lms)
    q_dark, _ = monitor.update(1.0, dark_frame, dark_res)
    assert q_dark.lighting_state == "too_dark"
    assert not q_dark.is_usable
    assert "dark" in q_dark.guidance.lower()

    est = HeartRateEstimator()
    out_dark = est.update(1.0, dark_res, frame_bgr=dark_frame, quality=q_dark)
    assert out_dark.bpm is None
    assert out_dark.status == "too_dark"
    assert out_dark.guidance == q_dark.guidance

    # Case 2: Uneven side lighting (left cheek bright 185, right cheek dark 40)
    monitor.reset()
    uneven_rois = {
        "forehead": ROIMeasurement("forehead", (110.0, 110.0, 110.0), 300, 300, 110.0, np.zeros((3, 2), np.int32)),
        "left_cheek": ROIMeasurement("left_cheek", (185.0, 185.0, 185.0), 300, 300, 185.0, np.zeros((3, 2), np.int32)),
        "right_cheek": ROIMeasurement("right_cheek", (40.0, 40.0, 40.0), 300, 300, 40.0, np.zeros((3, 2), np.int32)),
    }
    uneven_res = FrameROIResult(True, uneven_rois, 150.0, 0.0, True, None, lms)
    q_uneven, _ = monitor.update(1.0, np.full((480, 640, 3), 110, dtype=np.uint8), uneven_res)
    assert q_uneven.lighting_state == "uneven"
    assert not q_uneven.is_usable
    assert "uneven" in q_uneven.guidance.lower()

    out_uneven = est.update(2.0, uneven_res, quality=q_uneven)
    assert out_uneven.bpm is None
    assert out_uneven.status == "uneven"
