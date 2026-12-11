"""Unit tests for rppg.signal_ext and rppg.estimator."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.estimator import (
    CandidateResult,
    HeartRateEstimator,
    compute_ibi_bpm,
    compute_welch_snr,
    select_adaptive_bpm,
    snr_db_to_confidence,
)
from rppg.roi import FrameROIResult, ROIMeasurement
from rppg.signal_ext import SignalTraceBuffer


def _pulse_rgb(
    t: float,
    hr_bpm: float,
    base_rgb: tuple[float, float, float] = (170.0, 130.0, 110.0),
    strength: float = 0.012,
    flicker_hz: float = 0.0,
    flicker_amp: float = 0.0,
) -> tuple[float, float, float]:
    p = np.sin(2.0 * np.pi * (hr_bpm / 60.0) * t)
    rel = np.array([-0.25, -1.0, -0.5]) * strength
    rgb = np.asarray(base_rgb, dtype=np.float64) * (1.0 + p * rel)
    if flicker_amp > 0.0 and flicker_hz > 0.0:
        rgb = rgb * (1.0 + flicker_amp * np.sin(2.0 * np.pi * flicker_hz * t))
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))


def test_welch_snr_resolution_and_noise_discrimination() -> None:
    fps = 30.0
    t = np.arange(int(12.0 * fps), dtype=np.float64) / fps
    # 68.5 BPM = 1.1417 Hz + 1st harmonic at 2.2833 Hz
    f0 = 68.5 / 60.0
    clean = np.sin(2.0 * np.pi * f0 * t) + 0.3 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
    bpm, peak_hz, snr_lin, snr_db, freqs, psd = compute_welch_snr(clean, fps, nfft=4096)

    assert (freqs[1] - freqs[0]) <= 0.01
    assert bpm == pytest.approx(68.5, abs=0.8)
    assert snr_db > 10.0
    assert snr_db_to_confidence(snr_db) > 0.95

    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, size=t.size)
    _, _, _, noise_snr_db, _, _ = compute_welch_snr(noise, fps, nfft=4096)
    assert noise_snr_db < 0.0
    assert snr_db_to_confidence(noise_snr_db) < 0.35


def test_warmup_and_variable_fps_resampling() -> None:
    """Requires >= 8 s before first BPM and accurately handles variable frame rate."""
    est = HeartRateEstimator(window_sec=12.0, min_window_sec=8.0, update_interval_sec=1.0)
    rng = np.random.default_rng(7)
    true_bpm = 78.0

    t = 0.0
    first_ready_t = None
    last_out = None
    while t <= 13.0:
        # Variable frame interval between 28 ms and 55 ms (~24 Hz avg)
        dt = float(rng.uniform(0.028, 0.055))
        t += dt
        rgb = _pulse_rgb(t, hr_bpm=true_bpm, base_rgb=(60.0, 42.0, 34.0))
        out = est.update_rgb(
            t,
            {"forehead": rgb, "left_cheek": rgb, "right_cheek": rgb},
        )
        last_out = out
        if t < 7.9:
            assert out.bpm is None
            assert out.status == "collecting"
            assert out.confidence == 0.0
        elif first_ready_t is None and out.bpm is not None:
            first_ready_t = t

    assert first_ready_t is not None and first_ready_t >= 8.0
    assert last_out is not None and last_out.bpm is not None
    assert last_out.status == "ready"
    assert last_out.bpm == pytest.approx(true_bpm, abs=1.5)
    assert 0.5 < last_out.confidence <= 1.0
    assert last_out.method in ("GREEN", "CHROM", "POS")
    assert last_out.roi in ("forehead", "left_cheek", "right_cheek")


def test_adaptive_selection_picks_clean_roi_and_flicker_resistant_method() -> None:
    """Estimator avoids noisy forehead and flicker-corrupted GREEN, choosing clean signal."""
    est = HeartRateEstimator(window_sec=12.0, min_window_sec=8.0, update_interval_sec=1.0)
    rng = np.random.default_rng(123)
    true_bpm = 75.0

    for i in range(int(12.5 * 30)):
        t = i / 30.0
        # Forehead: heavy random noise (hair/glare)
        fh = tuple(float(v) for v in (150.0 + rng.normal(0.0, 8.0, size=3)))
        # Left cheek: strong 2.3 Hz illumination flicker + pulse
        lc = _pulse_rgb(
            t, hr_bpm=true_bpm, base_rgb=(170.0, 130.0, 110.0), flicker_hz=2.3, flicker_amp=0.05
        )
        # Right cheek: clean dark-skin pulse
        rc = _pulse_rgb(t, hr_bpm=true_bpm, base_rgb=(58.0, 42.0, 34.0))

        out = est.update_rgb(t, {"forehead": fh, "left_cheek": lc, "right_cheek": rc})

    assert out.bpm is not None
    assert out.bpm == pytest.approx(true_bpm, abs=1.5)
    assert out.roi != "forehead"
    assert out.confidence > 0.8


def test_temporal_smoothing_rejects_low_snr_jump_and_allows_high_snr_shift() -> None:
    est = HeartRateEstimator(
        window_sec=10.0,
        min_window_sec=8.0,
        update_interval_sec=1.0,
        max_jump_bpm_per_sec=10.0,
        high_snr_override_db=6.0,
        ema_alpha=0.5,
    )

    # Establish initial baseline at 72 BPM
    _, status_init = est._apply_temporal_smoothing(72.0, snr_db=5.0, timestamp_s=8.0)
    est._last_bpm = 72.0
    est._last_eval_ts = 8.0
    assert status_init == "ready"

    # Low-SNR sudden jump to 112 BPM (+40 BPM in 1 s) should be rejected
    bpm_after_spike, status_spike = est._apply_temporal_smoothing(
        112.0, snr_db=2.0, timestamp_s=9.0
    )
    assert status_spike == "jump_rejected"
    assert bpm_after_spike == pytest.approx(72.0)

    # High-SNR shift to 100 BPM should be accepted and EMA-smoothed (0.5*100 + 0.5*72 = 86)
    bpm_high_snr, status_high = est._apply_temporal_smoothing(
        100.0, snr_db=9.0, timestamp_s=10.0
    )
    assert status_high == "ready"
    assert bpm_high_snr == pytest.approx(86.0)


def test_gap_rejection_on_prolonged_face_loss() -> None:
    buf = SignalTraceBuffer(window_sec=12.0, target_fps=30.0, max_gap_sec=1.5)
    # 4 s valid, 2.5 s missing forehead, then 4 s valid
    for i in range(120):
        t = i / 30.0
        buf.add_rgb_sample(t, {"forehead": (150.0, 120.0, 100.0), "left_cheek": (150.0, 120.0, 100.0)})
    for i in range(120, 195):
        t = i / 30.0
        # Forehead occluded; left_cheek still visible
        buf.add_rgb_sample(t, {"left_cheek": (150.0, 120.0, 100.0)})
    for i in range(195, 315):
        t = i / 30.0
        buf.add_rgb_sample(t, {"forehead": (150.0, 120.0, 100.0), "left_cheek": (150.0, 120.0, 100.0)})

    traces = buf.get_resampled_traces(min_duration_sec=8.0)
    assert "forehead" not in traces
    assert "left_cheek" in traces


def test_select_adaptive_bpm_ignores_distant_outlier() -> None:
    f = np.array([1.0])
    p = np.array([1.0])
    c1 = CandidateResult("POS", "right_cheek", 74.0, 74.0 / 60.0, 8.0, 9.0, 0.95, f, p)
    c2 = CandidateResult("CHROM", "left_cheek", 76.0, 76.0 / 60.0, 6.0, 7.8, 0.92, f, p)
    c_outlier = CandidateResult("GREEN", "forehead", 145.0, 145.0 / 60.0, 2.0, 3.0, 0.65, f, p)

    bpm, best = select_adaptive_bpm([c_outlier, c2, c1])
    assert best is c1
    # Weighted average of 74 (w=8) and 76 (w=6) = 74.857; 145 BPM outlier excluded
    assert bpm == pytest.approx((74.0 * 8.0 + 76.0 * 6.0) / 14.0, rel=1e-4)


def test_estimator_handles_no_face_frames_cleanly() -> None:
    est = HeartRateEstimator(window_sec=10.0, min_window_sec=8.0, update_interval_sec=1.0)
    empty_roi = FrameROIResult(
        face_detected=False,
        rois={},
        face_size_px=0.0,
        normalized_movement=0.0,
        movement_valid=False,
        head_pose=None,
    )
    out = None
    lost = None
    for i in range(300):
        lost = est.update(i / 30.0, empty_roi)
    assert lost is not None
    assert lost.bpm is None
    assert lost.status == "no_face"
    assert lost.confidence == 0.0


def test_clean_accumulation_across_motion_pause_reaches_10s_without_reset() -> None:
    """5s clean + 2.5s bad motion + 5.5s clean accumulates >=10s clean without resetting."""
    est = HeartRateEstimator(window_sec=12.0, min_window_sec=10.0, update_interval_sec=1.0, enable_quality_gating=False)
    true_bpm = 72.0

    # 5.0 s clean
    for i in range(150):
        t = i / 30.0
        rgb = _pulse_rgb(t, hr_bpm=true_bpm)
        out = est.update_rgb(t, {"forehead": rgb, "left_cheek": rgb, "right_cheek": rgb})
    assert out.clean_duration_s == pytest.approx(5.0, abs=0.2)
    assert out.bpm is None

    # 2.5 s bad motion frames (garbage RGB, flagged corrupted) -> buffer NOT reset, clean_duration pauses
    for i in range(150, 225):
        t = i / 30.0
        out = est.update_rgb(
            t,
            {"forehead": (250.0, 5.0, 250.0), "left_cheek": (250.0, 5.0, 250.0), "right_cheek": (250.0, 5.0, 250.0)},
            is_motion_corrupted=True,
        )
    assert out.clean_duration_s == pytest.approx(5.0, abs=0.25)

    # 5.5 s more clean -> total clean >= 10.0 s (non-continuous!) -> produces 72 BPM
    for i in range(225, 390):
        t = i / 30.0
        rgb = _pulse_rgb(t, hr_bpm=true_bpm)
        out = est.update_rgb(t, {"forehead": rgb, "left_cheek": rgb, "right_cheek": rgb})

    assert out.clean_duration_s >= 10.0
    assert out.bpm == pytest.approx(true_bpm, abs=2.0)


def test_short_motion_spikes_interpolated_over_under_1s_gaps() -> None:
    """Short <1s motion spike gaps are linearly interpolated instead of dropping the window."""
    buf = SignalTraceBuffer(window_sec=30.0, target_fps=30.0)
    true_bpm = 76.0
    for i in range(360):  # 12 s
        t = i / 30.0
        # Two 0.5s (<1s) motion spike gaps at t=3..3.5s and t=7..7.5s
        bad = (90 <= i < 105) or (210 <= i < 225)
        rgb = (250.0, 0.0, 250.0) if bad else _pulse_rgb(t, hr_bpm=true_bpm)
        buf.add_rgb_sample(t, {"forehead": rgb}, is_motion_corrupted=bad)

    traces = buf.get_resampled_traces(min_duration_sec=10.0)
    assert "forehead" in traces
    assert traces["forehead"].clean_duration_s >= 10.0
    from rppg.methods import pos_rppg
    bpm, *_ = compute_welch_snr(pos_rppg(traces["forehead"].rgb, 30.0), 30.0)
    assert bpm == pytest.approx(true_bpm, abs=2.0)


def test_default_jump_limit_8_bpm_per_sec_and_last_good_bpm_preserved() -> None:
    est = HeartRateEstimator(window_sec=10.0, min_window_sec=8.0, update_interval_sec=1.0, ema_alpha=0.5)
    assert est.max_jump_bpm_per_sec == pytest.approx(8.0)

    # Low-SNR jump of +12 BPM/s (> 8 BPM/s) is rejected cleanly
    est._apply_temporal_smoothing(72.0, snr_db=5.0, timestamp_s=8.0)
    est._last_bpm = 72.0
    est._last_eval_ts = 8.0
    bpm_jump, status_jump = est._apply_temporal_smoothing(84.0, snr_db=2.0, timestamp_s=9.0)
    assert status_jump == "jump_rejected"
    assert bpm_jump == pytest.approx(72.0)

    # High-SNR jump IS accepted smoothly via EMA
    bpm_hi, status_hi = est._apply_temporal_smoothing(92.0, snr_db=9.0, timestamp_s=10.0)
    assert status_hi == "ready"
    assert bpm_hi == pytest.approx(82.0)

    # When a good reading exists and gating blocks temporarily, last_good_bpm and age are kept
    est._last_good_bpm = 74.0
    est._last_good_ts = 10.0
    bad_roi = FrameROIResult(
        face_detected=False,
        rois={},
        face_size_px=0.0,
        normalized_movement=0.0,
        movement_valid=False,
        head_pose=None,
    )
    bad_est = est.update(15.0, bad_roi)
    assert bad_est.bpm is None
    assert bad_est.last_good_bpm == pytest.approx(74.0)
    assert bad_est.last_good_age_s == pytest.approx(5.0)


def test_band_edge_rejection_and_smoothness_priors_detrending() -> None:
    from rppg.methods import smoothness_priors_detrend

    fps = 30.0
    t = np.arange(int(16.0 * fps), dtype=np.float64) / fps
    # Slow nonlinear drift + strong edge peak at 0.77 Hz (within 0.05 Hz of 0.75 Hz edge)
    edge_drift = 1.6 * np.sin(2.0 * np.pi * 0.77 * t)
    true_pulse = 1.0 * np.sin(2.0 * np.pi * (84.0 / 60.0) * t)
    bpm, f0, *_ = compute_welch_snr(edge_drift + true_pulse, fps, nfft=4096)
    assert bpm == pytest.approx(84.0, abs=1.5)
    assert f0 >= 0.80

    # Smoothness-priors detrending strips 0.25 Hz nonlinear baseline drift
    slow = 5.0 * np.sin(2.0 * np.pi * 0.25 * t) + 0.2 * (t / 16.0) ** 2
    cleaned = smoothness_priors_detrend(slow + true_pulse, fps=fps)
    corr_pulse = np.corrcoef(cleaned[30:-30], true_pulse[30:-30])[0, 1]
    assert corr_pulse > 0.95


def test_harmonic_check_rejects_half_subharmonic_peak() -> None:
    fps = 30.0
    t = np.arange(int(16.0 * fps), dtype=np.float64) / fps
    # 110 BPM (1.833 Hz) stronger true pulse vs 55 BPM (0.917 Hz) weaker subharmonic artifact
    sig = 1.4 * np.sin(2.0 * np.pi * (110.0 / 60.0) * t) + 0.9 * np.sin(2.0 * np.pi * (55.0 / 60.0) * t)
    bpm, *_ = compute_welch_snr(sig, fps, nfft=4096)
    assert bpm == pytest.approx(110.0, abs=1.5)


def test_ibi_crosscheck_lowers_confidence_when_disagreeing_over_8bpm() -> None:
    fps = 30.0
    t = np.arange(int(16.0 * fps), dtype=np.float64) / fps
    clean = np.sin(2.0 * np.pi * (75.0 / 60.0) * t)
    ibi = compute_ibi_bpm(clean, fps)
    assert ibi is not None
    assert ibi == pytest.approx(75.0, abs=1.0)

    # Full estimator: two equal-power frequencies (1.25 Hz & 2.15 Hz) where IBI & peak disagree
    est_clean = HeartRateEstimator(window_sec=16.0, min_window_sec=10.0, enable_quality_gating=False)
    for ti in t:
        rgb = _pulse_rgb(float(ti), hr_bpm=75.0)
        out_clean = est_clean.update_rgb(float(ti), {"forehead": rgb})
    assert not out_clean.ibi_disagreement
    assert out_clean.confidence > 0.8

    # Inject interfering 2.15 Hz (129 BPM) modulation that splits time peaks without dominating 1.25 Hz
    est_mixed = HeartRateEstimator(window_sec=16.0, min_window_sec=10.0, enable_quality_gating=False)
    for ti in t:
        p1 = np.sin(2.0 * np.pi * (75.0 / 60.0) * ti)
        p2 = 0.85 * np.sin(2.0 * np.pi * (129.0 / 60.0) * ti)
        rel = np.array([-0.25, -1.0, -0.5]) * 0.012
        vec = np.array([170.0, 130.0, 110.0]) * (1.0 + (p1 + p2) * rel)
        out_mixed = est_mixed.update_rgb(float(ti), {"forehead": (float(vec[0]), float(vec[1]), float(vec[2]))})
    assert out_mixed.ibi_disagreement
    assert out_mixed.confidence <= 0.45


def test_part1_diagnostic_all_five_rates_under_3bpm_error() -> None:
    from diagnostics.diagnose_bpm import run_diagnostic

    results = run_diagnostic((60.0, 72.0, 90.0, 110.0, 130.0))
    assert len(results) == 5
    for true_bpm, est_bpm, err, _ in results:
        assert est_bpm is not None
        assert err is not None
        assert abs(err) < 3.0, f"Rate {true_bpm} had error {err:.2f} BPM"
