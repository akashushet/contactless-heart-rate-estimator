"""Unit tests for rppg.methods (GREEN, CHROM, POS, bandpass filtering)."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.methods import (
    METHODS,
    bandpass_filter,
    chrom_rppg,
    compute_rppg,
    green_rppg,
    pos_rppg,
)


def _dominant_freq_hz(sig: np.ndarray, fps: float) -> float:
    """Find peak FFT frequency (with Hann window and zero-padding) in 0.7-4.0 Hz."""
    n = sig.size
    windowed = (sig - np.mean(sig)) * np.hanning(n)
    nfft = max(4096, 1 << int(np.ceil(np.log2(n * 8))))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fps)
    mag = np.abs(np.fft.rfft(windowed, n=nfft))
    mask = (freqs >= 0.7) & (freqs <= 4.0)
    idx = int(np.argmax(mag[mask]))
    return float(freqs[mask][idx])


def _synthetic_rppg_rgb(
    *,
    duration_s: float = 12.0,
    fps: float = 30.0,
    hr_bpm: float = 72.0,
    base_rgb: tuple[float, float, float] = (180.0, 140.0, 120.0),
    pulse_strength: float = 0.01,
    flicker_hz: float = 0.0,
    flicker_strength: float = 0.0,
) -> np.ndarray:
    """Create synthetic RGB trace with physiological hemoglobin absorption weights."""
    n = int(round(duration_s * fps))
    t = np.arange(n, dtype=np.float64) / fps
    pulse = np.sin(2.0 * np.pi * (hr_bpm / 60.0) * t)

    # Hemoglobin absorption is strongest in green, moderate in blue, weakest in red.
    # Relative modulation vector ~ [-0.25, -1.0, -0.5] * pulse_strength.
    rel_weights = np.array([-0.25, -1.0, -0.5], dtype=np.float64) * pulse_strength
    base = np.asarray(base_rgb, dtype=np.float64)[None, :]
    rgb = base * (1.0 + pulse[:, None] * rel_weights[None, :])

    if flicker_strength > 0.0 and flicker_hz > 0.0:
        flicker = np.sin(2.0 * np.pi * flicker_hz * t + 0.4)
        rgb = rgb * (1.0 + flicker_strength * flicker[:, None])

    return rgb


@pytest.mark.parametrize("method_name", ["GREEN", "CHROM", "POS"])
@pytest.mark.parametrize("hr_bpm,fps", [(54.0, 15.0), (72.0, 24.0), (96.0, 30.0), (126.0, 60.0)])
def test_methods_recover_heart_rate_across_fps(
    method_name: str,
    hr_bpm: float,
    fps: float,
) -> None:
    rgb = _synthetic_rppg_rgb(duration_s=12.0, fps=fps, hr_bpm=hr_bpm)
    pulse = compute_rppg(rgb, fps=fps, method=method_name)

    assert pulse.shape == (rgb.shape[0],)
    assert np.all(np.isfinite(pulse))

    peak_hz = _dominant_freq_hz(pulse, fps)
    est_bpm = peak_hz * 60.0
    assert est_bpm == pytest.approx(hr_bpm, abs=2.0)


@pytest.mark.parametrize("method_fn", [green_rppg, chrom_rppg, pos_rppg])
def test_intensity_and_skin_tone_independence(method_fn) -> None:
    """Light skin vs dark skin with same relative modulation yields matching pulse."""
    fps = 30.0
    rgb_light = _synthetic_rppg_rgb(fps=fps, hr_bpm=78.0, base_rgb=(225.0, 190.0, 175.0))
    rgb_dark = _synthetic_rppg_rgb(fps=fps, hr_bpm=78.0, base_rgb=(55.0, 40.0, 32.0))

    p_light = method_fn(rgb_light, fps)
    p_dark = method_fn(rgb_dark, fps)

    corr = float(np.corrcoef(p_light, p_dark)[0, 1])
    assert corr > 0.999
    assert np.std(p_light) == pytest.approx(np.std(p_dark), rel=1e-3)


def test_chrom_and_pos_reject_common_mode_illumination_flicker() -> None:
    """CHROM and POS cancel strong common-mode brightness flicker that fools GREEN."""
    fps = 30.0
    true_bpm = 72.0  # 1.2 Hz
    flicker_hz = 2.4  # 144 BPM artifact, 5x stronger than the pulse
    rgb = _synthetic_rppg_rgb(
        duration_s=15.0,
        fps=fps,
        hr_bpm=true_bpm,
        pulse_strength=0.008,
        flicker_hz=flicker_hz,
        flicker_strength=0.05,
    )

    bpm_green = _dominant_freq_hz(green_rppg(rgb, fps), fps) * 60.0
    bpm_chrom = _dominant_freq_hz(chrom_rppg(rgb, fps), fps) * 60.0
    bpm_pos = _dominant_freq_hz(pos_rppg(rgb, fps), fps) * 60.0

    # GREEN sees the dominant brightness oscillation at 144 BPM
    assert bpm_green == pytest.approx(flicker_hz * 60.0, abs=3.0)
    # CHROM and POS suppress the common-mode flicker and recover 72 BPM
    assert bpm_chrom == pytest.approx(true_bpm, abs=2.5)
    assert bpm_pos == pytest.approx(true_bpm, abs=2.5)


def test_bandpass_attenuates_out_of_band_frequencies() -> None:
    fps = 30.0
    t = np.arange(int(12.0 * fps), dtype=np.float64) / fps
    low_drift = np.sin(2.0 * np.pi * 0.2 * t)
    in_band = np.sin(2.0 * np.pi * 1.3 * t)
    high_noise = np.sin(2.0 * np.pi * 6.5 * t)

    f_low = bandpass_filter(low_drift, fps)
    f_in = bandpass_filter(in_band, fps)
    f_high = bandpass_filter(high_noise, fps)

    # Check steady-state interior (away from 1s edge reflection transient)
    sl = slice(30, -30)
    assert np.std(f_in[sl]) > 0.65
    assert np.std(f_low[sl]) < 0.02 * np.std(f_in[sl])
    assert np.std(f_high[sl]) < 0.03 * np.std(f_in[sl])


def test_edge_cases_and_validation() -> None:
    fps = 30.0
    # Flat signal should return zeros without NaNs
    flat = np.full((120, 3), 128.0, dtype=np.float64)
    for fn in METHODS.values():
        out = fn(flat, fps)
        assert out.shape == (120,)
        assert np.allclose(out, 0.0)

    # Short signal (< 1.6 s window) should work cleanly
    short_rgb = _synthetic_rppg_rgb(duration_s=1.0, fps=30.0, hr_bpm=75.0)
    for fn in METHODS.values():
        out = fn(short_rgb, fps)
        assert out.shape == (30,)
        assert np.all(np.isfinite(out))

    # Very low fps (< 8 Hz) clamps high cutoff gracefully instead of crashing
    slow_rgb = _synthetic_rppg_rgb(duration_s=10.0, fps=6.0, hr_bpm=72.0)
    for fn in METHODS.values():
        out = fn(slow_rgb, 6.0)
        assert np.all(np.isfinite(out))

    with pytest.raises(ValueError):
        compute_rppg(flat, fps, method="INVALID")
    with pytest.raises(ValueError):
        pos_rppg(np.zeros((10, 2)), fps)
    with pytest.raises(ValueError):
        pos_rppg(flat, 0.0)
    bad = flat.copy()
    bad[5, 1] = np.nan
    with pytest.raises(ValueError):
        chrom_rppg(bad, fps)
