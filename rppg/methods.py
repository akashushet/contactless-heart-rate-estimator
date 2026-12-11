"""rPPG pulse extraction methods: GREEN, CHROM, and POS."""

from __future__ import annotations

import logging
import math
from typing import Callable, Dict, Tuple

import numpy as np
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve

logger = logging.getLogger(__name__)

DEFAULT_LOW_HZ = 0.75   # 45 BPM (avoids respiratory/drift contamination below 0.75 Hz)
DEFAULT_HIGH_HZ = 3.5   # 210 BPM
DEFAULT_WINDOW_SEC = 1.6
DEFAULT_FILTER_ORDER = 4
_EPS = 1e-8


def smoothness_priors_detrend(
    trace: np.ndarray,
    fps: float = 30.0,
    base_lam: float = 65.0,
) -> np.ndarray:
    """Remove slow nonlinear lighting/motion drift (Tarvainen smoothness-priors method).

    Solves (I + lam^2 * D2^T D2) z = x for the smooth baseline trend z, then returns
    x - z so slow drift (< ~0.6 Hz) cannot ring or leak into low-BPM spectral bins.
    """
    x = np.asarray(trace, dtype=np.float64)
    n = x.size
    if n < 6 or np.allclose(x, x[0], atol=1e-12):
        return x - float(np.mean(x)) if n > 0 else x

    # Scale regularization quadratically with fps so the ~0.58 Hz cutoff stays consistent.
    lam = float(base_lam) * ((max(5.0, float(fps)) / 30.0) ** 2)
    diag0 = np.ones(n - 2, dtype=np.float64)
    d2 = sparse.diags([diag0, -2.0 * diag0, diag0], [0, 1, 2], shape=(n - 2, n), format="csc")
    identity = sparse.eye(n, dtype=np.float64, format="csc")
    trend = spsolve(identity + (lam * lam) * (d2.T @ d2), x)
    return x - trend


def _validate_rgb_and_fps(rgb: np.ndarray, fps: float) -> Tuple[np.ndarray, float]:
    """Validate and coerce an (N, 3) RGB trace and positive fps."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected rgb array of shape (N, 3), got {arr.shape}")
    if arr.shape[0] < 4:
        raise ValueError(f"Need at least 4 samples to compute rPPG, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input rgb array contains NaN or Inf values.")

    fps_val = float(fps)
    if not math.isfinite(fps_val) or fps_val <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps}")
    return arr, fps_val


def bandpass_filter(
    trace: np.ndarray,
    fps: float,
    low_hz: float = DEFAULT_LOW_HZ,
    high_hz: float = DEFAULT_HIGH_HZ,
    order: int = DEFAULT_FILTER_ORDER,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter (0.75-3.5 Hz by default) using filtfilt."""
    x = np.asarray(trace, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"Expected 1D trace, got shape {x.shape}")
    if x.size < 4:
        return x - np.mean(x)

    nyquist = 0.5 * float(fps)
    eff_high = min(float(high_hz), 0.90 * nyquist)
    eff_low = float(low_hz)

    if eff_low >= nyquist:
        raise ValueError(
            f"fps={fps:.2f} Hz is too low for bandpass low cutoff {eff_low:.2f} Hz."
        )
    if eff_high <= eff_low:
        raise ValueError(
            f"Invalid bandpass range [{eff_low:.2f}, {eff_high:.2f}] Hz at fps={fps:.2f}."
        )
    if eff_high < high_hz:
        logger.warning(
            "Clamped bandpass upper cutoff from %.2f Hz to %.2f Hz for fps=%.2f Hz.",
            high_hz,
            eff_high,
            fps,
        )

    sos = signal.butter(
        order,
        [eff_low / nyquist, eff_high / nyquist],
        btype="bandpass",
        output="sos",
    )
    default_padlen = 3 * (2 * sos.shape[0] + 1)
    padlen = min(default_padlen, x.size - 1)
    if padlen < 1:
        return x - np.mean(x)

    if np.allclose(x, x[0], atol=1e-12):
        return np.zeros_like(x)

    return signal.sosfiltfilt(sos, x, padlen=padlen)


def _window_mean_normalize(
    rgb: np.ndarray,
    fps: float,
    window_sec: float = DEFAULT_WINDOW_SEC,
) -> np.ndarray:
    """Normalize each sliding window by its temporal mean (intensity-independent).

    Uses a 1.6 s sliding window with Hann-weighted overlap-add so slow brightness
    drift and skin-tone DC differences are factored out uniformly.
    """
    # Temporal-mean normalization: C(t) = I_dc * (1 + p(t)), so dividing by
    # mean(C) cancels skin-tone melanin & ambient brightness scale I_dc.
    n = rgb.shape[0]
    win_len = max(4, int(round(window_sec * fps)))

    if n <= win_len:
        mean_rgb = np.mean(rgb, axis=0, keepdims=True)
        safe_mean = np.where(np.abs(mean_rgb) < _EPS, 1.0, mean_rgb)
        return (rgb / safe_mean) - 1.0

    hop = max(1, win_len // 4)
    starts = list(range(0, n - win_len + 1, hop))
    if starts[-1] != n - win_len:
        starts.append(n - win_len)

    hann = np.hanning(win_len)[:, None]
    # Avoid zero weights at exact endpoints if a sample sits only at an edge
    hann = np.maximum(hann, 1e-3)

    acc = np.zeros((n, 3), dtype=np.float64)
    weights = np.zeros((n, 1), dtype=np.float64)

    for s in starts:
        win = rgb[s : s + win_len]
        mean_win = np.mean(win, axis=0, keepdims=True)
        safe_mean = np.where(np.abs(mean_win) < _EPS, 1.0, mean_win)
        norm_win = (win / safe_mean) - 1.0
        acc[s : s + win_len] += norm_win * hann
        weights[s : s + win_len] += hann

    return acc / np.maximum(weights, _EPS)


def green_rppg(
    rgb: np.ndarray,
    fps: float,
    window_sec: float = DEFAULT_WINDOW_SEC,
    low_hz: float = DEFAULT_LOW_HZ,
    high_hz: float = DEFAULT_HIGH_HZ,
) -> np.ndarray:
    """GREEN method: window-mean-normalized green channel (RGB col 1), detrended & bandpassed."""
    arr, fps_val = _validate_rgb_and_fps(rgb, fps)
    norm_rgb = _window_mean_normalize(arr, fps_val, window_sec=window_sec)
    # Channel 1 is Green in (R, G, B) column order.
    green = norm_rgb[:, 1]
    detrended = smoothness_priors_detrend(green, fps=fps_val)
    return bandpass_filter(detrended, fps_val, low_hz=low_hz, high_hz=high_hz)


def chrom_rppg(
    rgb: np.ndarray,
    fps: float,
    window_sec: float = DEFAULT_WINDOW_SEC,
    low_hz: float = DEFAULT_LOW_HZ,
    high_hz: float = DEFAULT_HIGH_HZ,
) -> np.ndarray:
    """CHROM method (de Haan & Jeanne, 2013) with temporal-mean window normalization.

    Builds chrominance projections X = 3*Rn - 2*Gn and Y = 1.5*Rn + Gn - 1.5*Bn,
    bandpass-filters both, combines with adaptive alpha = std(Xf)/std(Yf) via
    sliding-window Hann overlap-add, and applies the final 0.75-3.5 Hz bandpass.
    """
    arr, fps_val = _validate_rgb_and_fps(rgb, fps)
    norm_rgb = _window_mean_normalize(arr, fps_val, window_sec=window_sec)

    # Channel order is RGB: col 0 = R, col 1 = G, col 2 = B.
    rn = smoothness_priors_detrend(norm_rgb[:, 0], fps=fps_val)
    gn = smoothness_priors_detrend(norm_rgb[:, 1], fps=fps_val)
    bn = smoothness_priors_detrend(norm_rgb[:, 2], fps=fps_val)

    # Chrominance axes orthogonal to skin-tone DC; common-mode specular/light
    # changes [k, k, k] project equally into Xs and Ys and cancel in Xf - alpha*Yf.
    xs = 3.0 * rn - 2.0 * gn
    ys = 1.5 * rn + gn - 1.5 * bn

    xf = bandpass_filter(xs, fps_val, low_hz=low_hz, high_hz=high_hz)
    yf = bandpass_filter(ys, fps_val, low_hz=low_hz, high_hz=high_hz)

    n = arr.shape[0]
    win_len = max(4, int(round(window_sec * fps_val)))
    if n <= win_len:
        std_y = float(np.std(yf))
        alpha = float(np.std(xf)) / std_y if std_y > _EPS else 0.0
        raw_s = xf - alpha * yf
        return bandpass_filter(raw_s, fps_val, low_hz=low_hz, high_hz=high_hz)

    hop = max(1, win_len // 2)
    starts = list(range(0, n - win_len + 1, hop))
    if starts[-1] != n - win_len:
        starts.append(n - win_len)

    hann = np.maximum(np.hanning(win_len), 1e-3)
    out = np.zeros(n, dtype=np.float64)
    weights = np.zeros(n, dtype=np.float64)

    for s in starts:
        xw = xf[s : s + win_len]
        yw = yf[s : s + win_len]
        std_y = float(np.std(yw))
        alpha = float(np.std(xw)) / std_y if std_y > _EPS else 0.0
        sw = xw - alpha * yw
        sw = sw - float(np.mean(sw))
        out[s : s + win_len] += sw * hann
        weights[s : s + win_len] += hann

    combined = out / np.maximum(weights, _EPS)
    return bandpass_filter(combined, fps_val, low_hz=low_hz, high_hz=high_hz)


def pos_rppg(
    rgb: np.ndarray,
    fps: float,
    window_sec: float = DEFAULT_WINDOW_SEC,
    low_hz: float = DEFAULT_LOW_HZ,
    high_hz: float = DEFAULT_HIGH_HZ,
) -> np.ndarray:
    """POS method (Wang et al., 2017) with 1.6 s sliding window and overlap-add.

    For each sliding window:
      Cn = C / mean(C, axis=0)
      S1 = Gn - Bn
      S2 = -2*Rn + Gn + Bn
      alpha = std(S1) / std(S2)
      h = (S1 + alpha * S2) - mean(S1 + alpha * S2)
    Overlap-adds h across the trace, then bandpasses 0.75-3.5 Hz with filtfilt.
    """
    arr, fps_val = _validate_rgb_and_fps(rgb, fps)
    n = arr.shape[0]
    win_len = max(4, int(round(window_sec * fps_val)))

    def _pos_window(win: np.ndarray) -> np.ndarray:
        mean_win = np.mean(win, axis=0, keepdims=True)
        safe_mean = np.where(np.abs(mean_win) < _EPS, 1.0, mean_win)
        cn = win / safe_mean

        # Project onto the plane orthogonal to [1, 1, 1] (intensity axis) so equal
        # relative brightness changes vanish; alpha balances residual motion projection.
        s1 = cn[:, 1] - cn[:, 2]
        s2 = -2.0 * cn[:, 0] + cn[:, 1] + cn[:, 2]

        std2 = float(np.std(s2))
        alpha = float(np.std(s1)) / std2 if std2 > _EPS else 0.0
        h = s1 + alpha * s2
        return h - float(np.mean(h))

    if n <= win_len:
        raw_h = _pos_window(arr)
        return bandpass_filter(raw_h, fps_val, low_hz=low_hz, high_hz=high_hz)

    out = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)

    for s in range(0, n - win_len + 1):
        h = _pos_window(arr[s : s + win_len])
        out[s : s + win_len] += h
        counts[s : s + win_len] += 1.0

    combined = out / np.maximum(counts, 1.0)
    combined = smoothness_priors_detrend(combined, fps=fps_val)
    return bandpass_filter(combined, fps_val, low_hz=low_hz, high_hz=high_hz)


METHODS: Dict[str, Callable[..., np.ndarray]] = {
    "GREEN": green_rppg,
    "CHROM": chrom_rppg,
    "POS": pos_rppg,
}


def compute_rppg(
    rgb: np.ndarray,
    fps: float,
    method: str = "POS",
    window_sec: float = DEFAULT_WINDOW_SEC,
    low_hz: float = DEFAULT_LOW_HZ,
    high_hz: float = DEFAULT_HIGH_HZ,
) -> np.ndarray:
    """Compute filtered rPPG pulse wave using 'GREEN', 'CHROM', or 'POS'."""
    key = method.strip().upper()
    if key not in METHODS:
        raise ValueError(f"Unknown rPPG method {method!r}. Expected one of {list(METHODS)}.")
    return METHODS[key](
        rgb,
        fps,
        window_sec=window_sec,
        low_hz=low_hz,
        high_hz=high_hz,
    )
