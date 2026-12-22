"""Sliding-window Welch SNR BPM estimation with adaptive method/ROI selection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from rppg.guidance import GuidanceOutput, GuidanceStateMachine
from rppg.methods import METHODS, compute_rppg
from rppg.quality import BackgroundSample, MotionCheckResult, QualityMetrics, QualityMonitor, subtract_background_signal
from rppg.roi import ROI_NAMES, FaceROIExtractor, FrameROIResult
from rppg.signal_ext import ResampledROITrace, SignalTraceBuffer, compute_clean_duration

DEFAULT_LOW_HZ = 0.75
DEFAULT_HIGH_HZ = 3.5
DEFAULT_EDGE_MARGIN_HZ = 0.05
DEFAULT_NFFT = 4096
DEFAULT_HARMONIC_BW_HZ = 0.15


@dataclass(frozen=True)
class CandidateResult:
    """Spectral BPM and SNR evaluation for one (method, roi) pair."""

    method: str
    roi: str
    bpm: float
    peak_hz: float
    snr_linear: float
    snr_db: float
    confidence: float
    freqs: np.ndarray = field(repr=False)
    psd: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class BPMEstimate:
    """Estimator output returned per frame / update tick."""

    bpm: Optional[float]
    confidence: float
    method: Optional[str]
    roi: Optional[str]
    status: str
    raw_bpm: Optional[float] = None
    snr_db: Optional[float] = None
    buffer_duration_s: float = 0.0
    clean_duration_s: float = 0.0
    unstable_pct: float = 0.0
    guidance: str = ""
    quality: Optional[QualityMetrics] = None
    candidates: Tuple[CandidateResult, ...] = field(default=(), repr=False)
    last_good_bpm: Optional[float] = None
    last_good_age_s: Optional[float] = None
    ibi_bpm: Optional[float] = None
    ibi_disagreement: bool = False
    actual_fps: float = 0.0
    frames_collected: int = 0
    window_duration_s: float = 0.0
    peak_freq_hz: Optional[float] = None
    roi_statuses: Dict[str, str] = field(default_factory=dict)


def snr_db_to_confidence(snr_db: float) -> float:
    """Map spectral SNR (dB) to a [0, 1] confidence score."""
    if not math.isfinite(snr_db) or snr_db <= -8.0:
        return 0.0
    # Logistic mapping centered at +1.5 dB:
    # -4 dB -> ~0.10, +1.5 dB -> 0.50, +6 dB -> ~0.86, +10 dB -> ~0.97
    conf = 1.0 / (1.0 + math.exp(-(snr_db - 1.5) / 2.5))
    return float(np.clip(conf, 0.0, 1.0))


def compute_ibi_bpm(
    pulse_signal: np.ndarray,
    fps: float,
    low_hz: float = DEFAULT_LOW_HZ,
    high_hz: float = DEFAULT_HIGH_HZ,
) -> Optional[float]:
    """Compute time-domain BPM from the median inter-beat interval of filtered peaks."""
    x = np.asarray(pulse_signal, dtype=np.float64)
    if x.ndim != 1 or x.size < 32 or fps <= 0.0:
        return None
    # Lightly smooth (~0.16 s Hann kernel) so high-frequency shot noise or a
    # dicrotic notch does not split a single heartbeat into double peaks.
    win_len = max(3, int(round(0.16 * float(fps))) | 1)
    if x.size > win_len * 2:
        kernel = np.hanning(win_len + 2)[1:-1]
        kernel = kernel / max(float(np.sum(kernel)), 1e-12)
        x_clean = np.convolve(x, kernel, mode="same")
    else:
        x_clean = x

    std = float(np.std(x_clean))
    if std <= 1e-12:
        return None

    # Enforce physiological refractory distance and require clear beat prominence.
    min_dist = max(1, int(round(float(fps) / float(high_hz))))
    peaks, _ = signal.find_peaks(x_clean, distance=min_dist, prominence=0.50 * std)
    if peaks.size < 4:
        return None

    ibis_sec = np.diff(peaks) / float(fps)
    min_ibi = 1.0 / float(high_hz)
    max_ibi = 1.0 / float(low_hz)
    valid = ibis_sec[(ibis_sec >= min_ibi) & (ibis_sec <= max_ibi)]
    if valid.size < 3:
        return None

    med_ibi = float(np.median(valid))
    if med_ibi <= 1e-6:
        return None
    return float(60.0 / med_ibi)


def _select_harmonic_peak_hz(
    band_freqs: np.ndarray,
    band_psd: np.ndarray,
    low_hz: float,
    nyquist_lim: float,
    harmonic_bw_hz: float,
    edge_margin_hz: float,
) -> float:
    """Pick fundamental pulse peak: reject band edges and 1/2 subharmonics, prefer 2*f0."""
    inner_low = float(low_hz) + float(edge_margin_hz)
    inner_high = float(nyquist_lim) - float(edge_margin_hz)
    if inner_high <= inner_low:
        inner_low, inner_high = float(low_hz), float(nyquist_lim)

    inner_idx = np.where((band_freqs >= inner_low) & (band_freqs <= inner_high))[0]
    if inner_idx.size == 0:
        inner_idx = np.arange(band_freqs.size)

    inner_psd = band_psd[inner_idx]
    local_peaks, _ = signal.find_peaks(inner_psd)
    if local_peaks.size == 0:
        cand_indices = [int(inner_idx[int(np.argmax(inner_psd))])]
    else:
        max_h = float(np.max(inner_psd))
        cand_indices = [
            int(inner_idx[p])
            for p in local_peaks
            if float(inner_psd[p]) >= 0.15 * max_h
        ]
        if not cand_indices:
            cand_indices = [int(inner_idx[int(np.argmax(inner_psd))])]

    # Step 1: Reject any candidate f that is a 1/2 subharmonic of a real cardiac peak at 2*f.
    # Crucially, for elevated heart rates >105 BPM (f > 1.75 Hz), 2*f > 3.5 Hz lies outside
    # the bandpass, so a genuine 120 BPM peak has no 2nd harmonic while its ~60 BPM
    # subharmonic leakage would otherwise borrow 2*f energy unless rejected here.
    filtered_indices: List[int] = []
    for idx in cand_indices:
        f = float(band_freqs[idx])
        p_f = float(band_psd[idx])
        dbl_f = 2.0 * f
        if dbl_f <= inner_high:
            dbl_mask = np.abs(band_freqs - dbl_f) <= 0.14
            if np.any(dbl_mask):
                dbl_peak = float(np.max(band_psd[dbl_mask]))
                dbl_out_of_harm_band = (2.0 * dbl_f) > nyquist_lim
                if dbl_peak > 1.15 * p_f or (dbl_out_of_harm_band and dbl_peak >= 0.72 * p_f):
                    continue
        filtered_indices.append(idx)

    if not filtered_indices:
        filtered_indices = cand_indices

    # Step 2: Score surviving peaks by fundamental energy plus second-harmonic confirmation
    # ONLY when candidate f clearly dominates 2*f (prevents subharmonics from stealing 2*f power).
    best_f = float(band_freqs[filtered_indices[0]])
    best_score = -1.0
    for idx in filtered_indices:
        f = float(band_freqs[idx])
        p_f = float(band_psd[idx])
        fund_mask = np.abs(band_freqs - f) <= harmonic_bw_hz
        fund_pow = float(np.sum(band_psd[fund_mask]))
        harm_pow = 0.0
        if 2.0 * f <= nyquist_lim:
            harm_mask = np.abs(band_freqs - 2.0 * f) <= harmonic_bw_hz
            dbl_peak = float(np.max(band_psd[harm_mask])) if np.any(harm_mask) else 0.0
            if p_f > 1.35 * dbl_peak:
                harm_pow = float(np.sum(band_psd[harm_mask]))
        score = fund_pow + 0.5 * harm_pow
        if score > best_score:
            best_score = score
            best_f = f
    return best_f


def compute_welch_snr(
    pulse_signal: np.ndarray,
    fps: float,
    low_hz: float = DEFAULT_LOW_HZ,
    high_hz: float = DEFAULT_HIGH_HZ,
    nfft: int = DEFAULT_NFFT,
    harmonic_bw_hz: float = DEFAULT_HARMONIC_BW_HZ,
    edge_margin_hz: float = DEFAULT_EDGE_MARGIN_HZ,
) -> Tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """Compute Welch PSD, harmonic-checked BPM in [0.75, 3.5] Hz, and harmonic SNR.

    Rejects peaks within 0.05 Hz of band edges, rejects 1/2 subharmonics of stronger
    peaks, prefers fundamentals with 2*f0 energy, and scores SNR = (f0 + 2*f0) / rest.
    """
    x = np.asarray(pulse_signal, dtype=np.float64)
    if x.ndim != 1 or x.size < 16:
        raise ValueError(f"Expected 1D pulse signal with >= 16 samples, got {x.shape}")

    if np.allclose(x, x[0], atol=1e-12):
        freqs = np.fft.rfftfreq(max(nfft, x.size), d=1.0 / fps)
        psd = np.zeros_like(freqs)
        return 0.0, 0.0, 0.0, -30.0, freqs, psd

    nperseg = min(x.size, max(64, int(round(12.0 * fps))))
    noverlap = int(round(0.75 * nperseg))
    if noverlap >= nperseg:
        noverlap = nperseg - 1

    eff_nfft = max(int(nfft), nperseg)
    freqs, psd = signal.welch(
        x,
        fs=float(fps),
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=eff_nfft,
        detrend="constant",
    )

    nyquist_lim = min(float(high_hz), 0.45 * float(fps))
    band_mask = (freqs >= low_hz) & (freqs <= nyquist_lim)
    if not np.any(band_mask):
        return 0.0, 0.0, 0.0, -30.0, freqs, psd

    band_freqs = freqs[band_mask]
    band_psd = psd[band_mask]
    total_band_power = float(np.sum(band_psd))
    if total_band_power <= 1e-20:
        return 0.0, 0.0, 0.0, -30.0, freqs, psd

    f0 = _select_harmonic_peak_hz(
        band_freqs,
        band_psd,
        low_hz=low_hz,
        nyquist_lim=nyquist_lim,
        harmonic_bw_hz=harmonic_bw_hz,
        edge_margin_hz=edge_margin_hz,
    )

    # Harmonic SNR: cardiac pulse concentrates energy at fundamental f0 and 1st
    # harmonic 2*f0, while motion/sensor noise spreads across remaining [0.75, 3.5] Hz.
    fund_mask = np.abs(band_freqs - f0) <= harmonic_bw_hz
    harm_mask = np.abs(band_freqs - 2.0 * f0) <= harmonic_bw_hz
    sig_mask = fund_mask | harm_mask
    noise_mask = ~sig_mask

    sig_power = float(np.sum(band_psd[sig_mask]))
    noise_power = float(np.sum(band_psd[noise_mask]))

    snr_linear = sig_power / max(noise_power, 1e-20)
    snr_db = 10.0 * math.log10(max(snr_linear, 1e-12))
    bpm = f0 * 60.0
    return bpm, f0, snr_linear, snr_db, freqs, psd


def evaluate_candidates(
    traces: Dict[str, ResampledROITrace],
    methods: Sequence[str] = tuple(METHODS.keys()),
    low_hz: float = DEFAULT_LOW_HZ,
    high_hz: float = DEFAULT_HIGH_HZ,
    nfft: int = DEFAULT_NFFT,
    harmonic_bw_hz: float = DEFAULT_HARMONIC_BW_HZ,
) -> List[CandidateResult]:
    """Run GREEN, CHROM, and POS across all available ROIs and score each by SNR."""
    candidates: List[CandidateResult] = []
    for roi_name, trace in traces.items():
        if trace.rgb.shape[0] < 32:
            continue
        for method_name in methods:
            pulse = compute_rppg(
                trace.rgb,
                trace.fps,
                method=method_name,
                low_hz=low_hz,
                high_hz=high_hz,
            )
            bpm, peak_hz, snr_lin, snr_db, freqs, psd = compute_welch_snr(
                pulse,
                trace.fps,
                low_hz=low_hz,
                high_hz=high_hz,
                nfft=nfft,
                harmonic_bw_hz=harmonic_bw_hz,
            )
            if bpm <= 0.0:
                continue
            candidates.append(
                CandidateResult(
                    method=method_name,
                    roi=roi_name,
                    bpm=bpm,
                    peak_hz=peak_hz,
                    snr_linear=snr_lin,
                    snr_db=snr_db,
                    confidence=snr_db_to_confidence(snr_db),
                    freqs=freqs,
                    psd=psd,
                )
            )
    candidates.sort(key=lambda c: c.snr_db, reverse=True)
    return candidates


def select_adaptive_bpm(
    candidates: Sequence[CandidateResult],
    agreement_bpm_tol: float = 6.0,
) -> Tuple[float, CandidateResult]:
    """Select the highest-SNR (method, ROI) and SNR-weight agreeing candidates.

    Combining only candidates within +/- 6 BPM of the strongest SNR peak preserves
    multi-ROI / multi-method robustness without averaging in artifact frequencies.
    """
    if not candidates:
        raise ValueError("Cannot select BPM from empty candidate list.")

    best = max(candidates, key=lambda c: c.snr_db)
    agreeing = [c for c in candidates if abs(c.bpm - best.bpm) <= agreement_bpm_tol]
    weights = np.array([max(c.snr_linear, 1e-6) for c in agreeing], dtype=np.float64)
    bpms = np.array([c.bpm for c in agreeing], dtype=np.float64)
    weighted_bpm = float(np.average(bpms, weights=weights))
    return weighted_bpm, best


class HeartRateEstimator:
    """End-to-end sliding-window rPPG BPM estimator with temporal smoothing."""

    def __init__(
        self,
        window_sec: float = 16.0,
        dim_window_sec: float = 20.0,
        min_window_sec: float = 10.0,
        update_interval_sec: float = 1.0,
        target_fps: float = 30.0,
        nfft: int = DEFAULT_NFFT,
        low_hz: float = DEFAULT_LOW_HZ,
        high_hz: float = DEFAULT_HIGH_HZ,
        harmonic_bw_hz: float = DEFAULT_HARMONIC_BW_HZ,
        max_jump_bpm_per_sec: float = 8.0,
        high_snr_override_db: float = 6.0,
        ema_alpha: float = 0.35,
        min_good_confidence: float = 0.35,
        min_valid_pixels: int = 30,
        use_background_subtraction: bool = True,
        enable_quality_gating: bool = True,
        motion_high_threshold: Optional[float] = None,
        motion_low_threshold: Optional[float] = None,
        use_quality_weighted_roi: bool = False,
    ) -> None:
        if min_window_sec < 4.0:
            raise ValueError(f"min_window_sec should be >= 4.0 s, got {min_window_sec}")
        if window_sec < min_window_sec:
            raise ValueError(
                f"window_sec ({window_sec}) must be >= min_window_sec ({min_window_sec})."
            )
        if dim_window_sec < window_sec:
            raise ValueError(
                f"dim_window_sec ({dim_window_sec}) must be >= window_sec ({window_sec})."
            )
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")

        self.window_sec = float(window_sec)
        self.dim_window_sec = float(dim_window_sec)
        self.min_window_sec = float(min_window_sec)
        self.update_interval_sec = float(update_interval_sec)
        self.target_fps = float(target_fps)
        self.nfft = int(nfft)
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.harmonic_bw_hz = float(harmonic_bw_hz)
        self.max_jump_bpm_per_sec = float(max_jump_bpm_per_sec)
        self.high_snr_override_db = float(high_snr_override_db)
        self.ema_alpha = float(ema_alpha)
        self.min_good_confidence = float(min_good_confidence)
        self.use_background_subtraction = bool(use_background_subtraction)
        self.enable_quality_gating = bool(enable_quality_gating)
        self.use_quality_weighted_roi = bool(use_quality_weighted_roi)

        self.buffer = SignalTraceBuffer(
            window_sec=max(45.0, self.dim_window_sec * 2.0),
            target_fps=self.target_fps,
            min_valid_pixels=min_valid_pixels,
        )
        self.quality_monitor = QualityMonitor(
            history_sec=self.window_sec,
            motion_high_threshold=motion_high_threshold,
            motion_low_threshold=motion_low_threshold,
        )

        self._last_eval_ts: Optional[float] = None
        self._last_bpm: Optional[float] = None
        self._last_good_bpm: Optional[float] = None
        self._last_good_ts: Optional[float] = None
        self._last_estimate: Optional[BPMEstimate] = None
        self._rejected_streak_bpms: List[float] = []

    def reset(self) -> None:
        """Clear trace buffers, quality history, and temporal smoothing history."""
        self.buffer.clear()
        self.quality_monitor.reset()
        self._last_eval_ts = None
        self._last_bpm = None
        self._last_good_bpm = None
        self._last_good_ts = None
        self._last_estimate = None
        self._rejected_streak_bpms.clear()

    def _last_good_fields(self, timestamp_s: float) -> Tuple[Optional[float], Optional[float]]:
        if self._last_good_bpm is None or self._last_good_ts is None:
            return None, None
        return self._last_good_bpm, max(0.0, float(timestamp_s) - self._last_good_ts)

    def _apply_temporal_smoothing(
        self,
        raw_bpm: float,
        snr_db: float,
        timestamp_s: float,
    ) -> Tuple[float, str]:
        """Limit live jumps to ~8 BPM/s unless SNR is high, then apply EMA."""
        if self._last_bpm is None or self._last_eval_ts is None:
            self._rejected_streak_bpms.clear()
            return raw_bpm, "ready"

        dt = max(0.25, timestamp_s - self._last_eval_ts)
        max_allowed_jump = self.max_jump_bpm_per_sec * dt
        delta = abs(raw_bpm - self._last_bpm)

        if delta > max_allowed_jump and snr_db < self.high_snr_override_db:
            # Track consecutive windows agreeing on a shifted rate so legitimate
            # slower shifts can recover smoothly without sudden jumps.
            self._rejected_streak_bpms.append(raw_bpm)
            if (
                len(self._rejected_streak_bpms) >= 3
                and max(self._rejected_streak_bpms[-3:]) - min(self._rejected_streak_bpms[-3:]) <= 6.0
            ):
                self._rejected_streak_bpms.clear()
                smoothed = self.ema_alpha * raw_bpm + (1.0 - self.ema_alpha) * self._last_bpm
                step = float(np.clip(smoothed - self._last_bpm, -max_allowed_jump, max_allowed_jump))
                return float(self._last_bpm + step), "ready"
            return self._last_bpm, "jump_rejected"
        else:
            self._rejected_streak_bpms.clear()

        smoothed = self.ema_alpha * raw_bpm + (1.0 - self.ema_alpha) * self._last_bpm
        return float(smoothed), "ready"

    @staticmethod
    def _gating_status(
        quality: Optional[QualityMetrics],
        motion: Optional[MotionCheckResult],
    ) -> Tuple[bool, str, str, float]:
        """Return (is_usable, status, guidance, unstable_pct)."""
        if quality is not None:
            if not quality.face_detected:
                return False, "no_face", quality.guidance, quality.unstable_pct
            if not quality.motion_usable:
                return False, quality.motion_state, quality.guidance, quality.unstable_pct
            if not quality.lighting_usable:
                return False, quality.lighting_state, quality.guidance, quality.unstable_pct
            return True, "ok", quality.guidance, quality.unstable_pct
        if motion is not None:
            if not motion.motion_usable:
                return False, motion.motion_state, motion.guidance, motion.unstable_pct
            return True, "ok", motion.guidance, motion.unstable_pct
        return True, "ok", "", 0.0

    def _evaluate_window(
        self,
        timestamp_s: float,
        quality: Optional[QualityMetrics] = None,
        motion: Optional[MotionCheckResult] = None,
    ) -> BPMEstimate:
        span = self.buffer.span_sec
        clean_sec = self.buffer.clean_duration_sec
        lg_bpm, lg_age = self._last_good_fields(timestamp_s)
        usable, gate_status, gate_guidance, unstable_pct = self._gating_status(quality, motion)
        if self.enable_quality_gating and not usable:
            return BPMEstimate(
                bpm=None,
                confidence=0.0,
                method=None,
                roi=None,
                status=gate_status,
                buffer_duration_s=span,
                clean_duration_s=clean_sec,
                unstable_pct=unstable_pct,
                guidance=gate_guidance,
                quality=quality,
                last_good_bpm=lg_bpm,
                last_good_age_s=lg_age,
            )

        if clean_sec < self.min_window_sec:
            return BPMEstimate(
                bpm=self._last_bpm,
                confidence=0.0,
                method=None,
                roi=None,
                status="collecting",
                buffer_duration_s=span,
                clean_duration_s=clean_sec,
                unstable_pct=unstable_pct,
                guidance=gate_guidance,
                quality=quality,
                last_good_bpm=lg_bpm,
                last_good_age_s=lg_age,
            )

        is_dim = bool(quality is not None and quality.dim_light)
        active_window = self.dim_window_sec if is_dim else self.window_sec
        traces = self.buffer.get_resampled_traces(
            min_duration_sec=self.min_window_sec,
            active_window_sec=active_window,
            subtract_background=self.use_background_subtraction,
            include_combined_roi=bool(is_dim or self.use_quality_weighted_roi),
        )
        if not traces:
            status = "no_face" if self.buffer.face_presence_ratio < 0.25 else "insufficient_signal"
            return BPMEstimate(
                bpm=self._last_bpm,
                confidence=0.0,
                method=None,
                roi=None,
                status=status,
                buffer_duration_s=span,
                clean_duration_s=clean_sec,
                unstable_pct=unstable_pct,
                guidance=gate_guidance,
                quality=quality,
                last_good_bpm=lg_bpm,
                last_good_age_s=lg_age,
            )

        candidates = evaluate_candidates(
            traces,
            low_hz=self.low_hz,
            high_hz=self.high_hz,
            nfft=self.nfft,
            harmonic_bw_hz=self.harmonic_bw_hz,
        )
        if not candidates:
            return BPMEstimate(
                bpm=self._last_bpm,
                confidence=0.0,
                method=None,
                roi=None,
                status="insufficient_signal",
                buffer_duration_s=span,
                clean_duration_s=clean_sec,
                unstable_pct=unstable_pct,
                guidance=gate_guidance,
                quality=quality,
                last_good_bpm=lg_bpm,
                last_good_age_s=lg_age,
            )

        raw_bpm, best = select_adaptive_bpm(candidates)

        # Peak-based time-domain cross-check: lower confidence if IBI BPM disagrees > 8 BPM.
        ibi_bpm: Optional[float] = None
        ibi_disagree = False
        confidence = float(best.confidence)
        if best.roi in traces:
            win_tr = traces[best.roi]
            win_pulse = compute_rppg(
                win_tr.rgb,
                win_tr.fps,
                method=best.method,
                low_hz=self.low_hz,
                high_hz=self.high_hz,
            )
            ibi_bpm = compute_ibi_bpm(
                win_pulse,
                win_tr.fps,
                low_hz=self.low_hz,
                high_hz=self.high_hz,
            )
            if ibi_bpm is not None and abs(ibi_bpm - raw_bpm) > 8.0:
                ibi_disagree = True
                confidence = min(confidence * 0.5, 0.45)

        smoothed_bpm, status = self._apply_temporal_smoothing(
            raw_bpm=raw_bpm,
            snr_db=best.snr_db,
            timestamp_s=timestamp_s,
        )
        self._last_bpm = smoothed_bpm
        self._last_eval_ts = timestamp_s
        if confidence >= self.min_good_confidence:
            self._last_good_bpm = smoothed_bpm
            self._last_good_ts = float(timestamp_s)
        lg_bpm, lg_age = self._last_good_fields(timestamp_s)

        roi_statuses = {
            name: f"{tr.roi_quality_score * 100:.0f}% ({tr.raw_frame_count}f)"
            for name, tr in traces.items()
        }
        chosen_tr = traces.get(best.roi) or next(iter(traces.values()))
        return BPMEstimate(
            bpm=smoothed_bpm,
            confidence=confidence,
            method=best.method,
            roi=best.roi,
            status=status,
            raw_bpm=raw_bpm,
            snr_db=best.snr_db,
            buffer_duration_s=span,
            clean_duration_s=clean_sec,
            unstable_pct=unstable_pct,
            guidance=gate_guidance,
            quality=quality,
            candidates=tuple(candidates),
            last_good_bpm=lg_bpm,
            last_good_age_s=lg_age,
            ibi_bpm=ibi_bpm,
            ibi_disagreement=ibi_disagree,
            actual_fps=float(getattr(chosen_tr, "actual_input_fps", 0.0)),
            frames_collected=int(chosen_tr.raw_frame_count),
            window_duration_s=float(chosen_tr.duration_s),
            peak_freq_hz=float(best.peak_hz),
            roi_statuses=roi_statuses,
        )

    def update(
        self,
        timestamp_s: float,
        roi_result: FrameROIResult,
        frame_bgr: Optional[np.ndarray] = None,
        quality: Optional[QualityMetrics] = None,
        bg_sample: Optional[BackgroundSample] = None,
    ) -> BPMEstimate:
        """Ingest one frame's ROI result (and optional frame/quality) and return BPMEstimate."""
        prev_ts = self.buffer.latest_timestamp
        if prev_ts is not None and timestamp_s < prev_ts:
            self.reset()

        motion: Optional[MotionCheckResult] = None
        if frame_bgr is not None and quality is None:
            quality, computed_bg = self.quality_monitor.update(timestamp_s, frame_bgr, roi_result)
            if bg_sample is None:
                bg_sample = computed_bg
        elif quality is None and self.enable_quality_gating:
            motion = self.quality_monitor.update_motion(timestamp_s, roi_result)

        is_corrupted = (
            quality.frame_unstable
            if quality is not None
            else (motion.frame_unstable if motion is not None else False)
        )
        self.buffer.add_frame(
            timestamp_s,
            roi_result,
            bg_sample=bg_sample,
            is_motion_corrupted=is_corrupted,
        )
        return self._step_estimate(timestamp_s, quality=quality, motion=motion)

    def update_rgb(
        self,
        timestamp_s: float,
        roi_rgb: Dict[str, Tuple[float, float, float]],
        valid_pixels: int = 200,
        bg_rgb: Optional[Tuple[float, float, float]] = None,
        quality: Optional[QualityMetrics] = None,
        is_motion_corrupted: bool = False,
    ) -> BPMEstimate:
        """Ingest pre-extracted per-ROI RGB values (useful for tests/offline traces)."""
        prev_ts = self.buffer.latest_timestamp
        if prev_ts is not None and timestamp_s < prev_ts:
            self.reset()

        self.buffer.add_rgb_sample(
            timestamp_s,
            roi_rgb,
            valid_pixels=valid_pixels,
            bg_rgb=bg_rgb,
            is_motion_corrupted=is_motion_corrupted,
        )
        return self._step_estimate(timestamp_s, quality=quality)

    def _step_estimate(
        self,
        timestamp_s: float,
        quality: Optional[QualityMetrics] = None,
        motion: Optional[MotionCheckResult] = None,
    ) -> BPMEstimate:
        span = self.buffer.span_sec
        clean_sec = self.buffer.clean_duration_sec
        lg_bpm, lg_age = self._last_good_fields(timestamp_s)
        usable, gate_status, gate_guidance, unstable_pct = self._gating_status(quality, motion)
        if self.enable_quality_gating and not usable:
            est = BPMEstimate(
                bpm=None,
                confidence=0.0,
                method=None,
                roi=None,
                status=gate_status,
                buffer_duration_s=span,
                clean_duration_s=clean_sec,
                unstable_pct=unstable_pct,
                guidance=gate_guidance,
                quality=quality,
                last_good_bpm=lg_bpm,
                last_good_age_s=lg_age,
            )
            self._last_estimate = est
            return est

        if clean_sec < self.min_window_sec:
            est = BPMEstimate(
                bpm=None,
                confidence=0.0,
                method=None,
                roi=None,
                status="collecting",
                buffer_duration_s=span,
                clean_duration_s=clean_sec,
                unstable_pct=unstable_pct,
                guidance=gate_guidance,
                quality=quality,
                last_good_bpm=lg_bpm,
                last_good_age_s=lg_age,
            )
            self._last_estimate = est
            return est

        should_eval = (
            self._last_eval_ts is None
            or (timestamp_s - self._last_eval_ts) >= self.update_interval_sec
        )
        if should_eval:
            est = self._evaluate_window(timestamp_s, quality=quality, motion=motion)
            if self._last_eval_ts is None:
                self._last_eval_ts = timestamp_s
            self._last_estimate = est
            return est

        assert self._last_estimate is not None
        return BPMEstimate(
            bpm=self._last_estimate.bpm,
            confidence=self._last_estimate.confidence,
            method=self._last_estimate.method,
            roi=self._last_estimate.roi,
            status=self._last_estimate.status,
            raw_bpm=self._last_estimate.raw_bpm,
            snr_db=self._last_estimate.snr_db,
            buffer_duration_s=span,
            clean_duration_s=clean_sec,
            unstable_pct=unstable_pct,
            guidance=gate_guidance or self._last_estimate.guidance,
            quality=quality if quality is not None else self._last_estimate.quality,
            candidates=self._last_estimate.candidates,
            last_good_bpm=lg_bpm,
            last_good_age_s=lg_age,
            ibi_bpm=self._last_estimate.ibi_bpm,
            ibi_disagreement=self._last_estimate.ibi_disagreement,
            actual_fps=self._last_estimate.actual_fps,
            frames_collected=self._last_estimate.frames_collected,
            window_duration_s=self._last_estimate.window_duration_s,
            peak_freq_hz=self._last_estimate.peak_freq_hz,
            roi_statuses=self._last_estimate.roi_statuses,
        )


@dataclass(frozen=True)
class PipelineFrameOutput:
    """Complete per-frame output tying ROI, quality, BPM estimation, and guidance together."""

    timestamp_s: float
    roi_result: FrameROIResult
    quality: QualityMetrics
    estimate: BPMEstimate
    guidance: GuidanceOutput
    pulse_timestamps: Optional[np.ndarray] = None
    pulse_wave: Optional[np.ndarray] = None
    pulse_method: Optional[str] = None
    pulse_roi: Optional[str] = None
    bg_sample: Optional[BackgroundSample] = None


class RPPGPipeline:
    """High-level rPPG pipeline tying together ROI extraction, quality, BPM, and guidance."""

    def __init__(
        self,
        window_sec: float = 16.0,
        dim_window_sec: float = 20.0,
        min_window_sec: float = 10.0,
        update_interval_sec: float = 1.0,
        target_fps: float = 30.0,
        pulse_refresh_sec: float = 1.0,
        motion_high_threshold: Optional[float] = None,
        motion_low_threshold: Optional[float] = None,
        max_jump_bpm_per_sec: float = 8.0,
        landmark_detect_width: Optional[int] = 480,
        detect_interval_s: float = 0.25,
        low_hz: float = DEFAULT_LOW_HZ,
        high_hz: float = DEFAULT_HIGH_HZ,
        use_quality_weighted_roi: bool = True,
        min_good_confidence: float = 0.35,
    ) -> None:
        self.roi_extractor = FaceROIExtractor(
            landmark_detect_width=landmark_detect_width,
            detect_interval_s=detect_interval_s,
        )
        self.estimator = HeartRateEstimator(
            window_sec=window_sec,
            dim_window_sec=dim_window_sec,
            min_window_sec=min_window_sec,
            update_interval_sec=update_interval_sec,
            target_fps=target_fps,
            low_hz=low_hz,
            high_hz=high_hz,
            motion_high_threshold=motion_high_threshold,
            motion_low_threshold=motion_low_threshold,
            max_jump_bpm_per_sec=max_jump_bpm_per_sec,
            min_good_confidence=min_good_confidence,
            use_quality_weighted_roi=use_quality_weighted_roi,
        )
        self.guidance = GuidanceStateMachine(
            min_window_sec=min_window_sec,
            normal_window_sec=window_sec,
            dim_window_sec=dim_window_sec,
        )
        self.pulse_refresh_sec = float(pulse_refresh_sec)
        self._dim_active = False
        self._last_pulse_ts: Optional[float] = None
        self._cached_pulse: Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str], Optional[str]] = (
            None,
            None,
            None,
            None,
        )

    def __enter__(self) -> "RPPGPipeline":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying face mesh resources."""
        self.roi_extractor.close()

    def reset(self) -> None:
        """Reset tracking, estimation buffers, and guidance state."""
        self.roi_extractor.reset_tracking()
        self.estimator.reset()
        self.guidance.reset()
        self._dim_active = False
        self._last_pulse_ts = None
        self._cached_pulse = (None, None, None, None)

    def _maybe_refresh_pulse_wave(
        self,
        timestamp_s: float,
        estimate: BPMEstimate,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str], Optional[str]]:
        if self.estimator.buffer.span_sec < 3.0:
            self._cached_pulse = (None, None, None, None)
            return self._cached_pulse

        should_refresh = (
            self._last_pulse_ts is None
            or (timestamp_s - self._last_pulse_ts) >= self.pulse_refresh_sec
        )
        if not should_refresh:
            return self._cached_pulse

        self._last_pulse_ts = timestamp_s
        traces = self.estimator.buffer.get_resampled_traces(
            min_duration_sec=3.0,
            active_window_sec=self.estimator.window_sec,
            subtract_background=self.estimator.use_background_subtraction,
            include_combined_roi=bool(self._dim_active or self.estimator.use_quality_weighted_roi),
        )
        if not traces:
            self._cached_pulse = (None, None, None, None)
            return self._cached_pulse

        roi_name = estimate.roi if estimate.roi in traces else next(iter(traces))
        method_name = estimate.method if estimate.method in METHODS else "POS"
        tr = traces[roi_name]
        if tr.rgb.shape[0] < 16:
            return self._cached_pulse

        wave = compute_rppg(
            tr.rgb,
            tr.fps,
            method=method_name,
            low_hz=self.estimator.low_hz,
            high_hz=self.estimator.high_hz,
        )
        self._cached_pulse = (tr.timestamps, wave, method_name, roi_name)
        return self._cached_pulse

    def process_frame(self, frame_bgr: np.ndarray, timestamp_s: float) -> PipelineFrameOutput:
        """Process one BGR frame and return full ROI, quality, BPM, and guidance output."""
        roi_res = self.roi_extractor.process_frame(
            frame_bgr,
            timestamp_s=timestamp_s,
            expand_for_dim_light=self._dim_active,
        )
        quality, bg = self.estimator.quality_monitor.update(timestamp_s, frame_bgr, roi_res)
        self._dim_active = quality.dim_light

        est = self.estimator.update(timestamp_s, roi_res, quality=quality, bg_sample=bg)
        guide = self.guidance.evaluate(
            timestamp_s=timestamp_s,
            frame_shape=frame_bgr.shape[:2],
            roi_result=roi_res,
            quality=quality,
            estimate=est,
            bg_sample=bg,
        )
        p_ts, p_wave, p_method, p_roi = self._maybe_refresh_pulse_wave(timestamp_s, est)
        return PipelineFrameOutput(
            timestamp_s=timestamp_s,
            roi_result=roi_res,
            quality=quality,
            estimate=est,
            guidance=guide,
            pulse_timestamps=p_ts,
            pulse_wave=p_wave,
            pulse_method=p_method,
            pulse_roi=p_roi,
            bg_sample=bg,
        )


@dataclass(frozen=True)
class SegmentEstimate:
    """Best-SNR BPM estimate from one 10-second clean measurement segment."""

    segment_index: int
    clean_start_s: float
    clean_end_s: float
    bpm: float
    method: str
    roi: str
    snr_db: float
    kept: bool


@dataclass(frozen=True)
class MeasurementResult:
    """Frozen final result of a 30-second clean measurement session."""

    status: str  # "completed" or "failed"
    final_bpm: Optional[float]
    bpm_min: Optional[float]
    bpm_max: Optional[float]
    confidence_level: str  # "High", "Medium", "Low", or "None"
    clean_seconds: float
    elapsed_seconds: float
    segments: Tuple[SegmentEstimate, ...]
    failure_reason: str = ""
    summary_text: str = ""


class MeasurementSession:
    """Manages settling -> 30s clean measurement -> frozen final BPM result."""

    def __init__(
        self,
        target_clean_sec: float = 30.0,
        max_total_sec: float = 60.0,
        segment_sec: float = 10.0,
        segment_overlap: float = 0.5,
        min_segment_snr_db: float = 0.0,
        target_fps: float = 30.0,
        min_valid_pixels: int = 30,
    ) -> None:
        self.target_clean_sec = float(target_clean_sec)
        self.max_total_sec = float(max_total_sec)
        self.segment_sec = float(segment_sec)
        self.segment_step_sec = float(segment_sec) * (1.0 - float(segment_overlap))
        self.min_segment_snr_db = float(min_segment_snr_db)
        self.target_fps = float(target_fps)
        self.min_valid_pixels = int(min_valid_pixels)

        self.state: str = "idle"  # "idle", "settling", "measuring", "completed", "failed"
        self.clean_seconds: float = 0.0
        self.elapsed_seconds: float = 0.0
        self.paused: bool = False
        self.pause_message: str = ""
        self.result: Optional[MeasurementResult] = None

        self._session_start_ts: Optional[float] = None
        self._last_frame_ts: Optional[float] = None
        self._clean_roi_samples: Dict[str, List[Tuple[float, float, float, float, float]]] = {
            name: [] for name in ROI_NAMES
        }
        self._clean_bg_samples: List[Tuple[float, float, float, float]] = []
        self._issue_counts: Dict[str, int] = {
            "too_dark": 0,
            "uneven": 0,
            "movement": 0,
            "no_face": 0,
            "overexposed": 0,
        }

    def start(self) -> None:
        """Start (or restart) a measurement session in settling state."""
        self.state = "settling"
        self.clean_seconds = 0.0
        self.elapsed_seconds = 0.0
        self.paused = False
        self.pause_message = ""
        self.result = None
        self._session_start_ts = None
        self._last_frame_ts = None
        for lst in self._clean_roi_samples.values():
            lst.clear()
        self._clean_bg_samples.clear()
        for k in self._issue_counts:
            self._issue_counts[k] = 0

    @staticmethod
    def _is_frame_clean(out: PipelineFrameOutput) -> bool:
        q = out.quality
        return bool(
            out.roi_result.face_detected
            and q.lighting_usable
            and not q.frame_unstable
        )

    def _record_issue(self, out: PipelineFrameOutput) -> str:
        q = out.quality
        if not out.roi_result.face_detected:
            self._issue_counts["no_face"] += 1
            return "Face not visible"
        if not q.lighting_usable:
            key = q.lighting_state if q.lighting_state in self._issue_counts else "uneven"
            self._issue_counts[key] += 1
            if q.lighting_state == "too_dark":
                return "Too dark"
            if q.lighting_state == "overexposed":
                return "Too bright"
            return "Lighting uneven"
        if q.frame_unstable:
            self._issue_counts["movement"] += 1
            return "Hold still"
        return ""

    def _dominant_failure_reason(self) -> str:
        if not any(self._issue_counts.values()):
            return "Insufficient clean signal collected within 60 seconds."
        top_key = max(self._issue_counts, key=self._issue_counts.get)
        labels = {
            "too_dark": "too dark",
            "overexposed": "too bright / overexposed",
            "uneven": "uneven or backlit lighting",
            "movement": "too much movement",
            "no_face": "face not visible",
        }
        return labels.get(top_key, "unstable signal")

    def _finalize(self) -> MeasurementResult:
        """Evaluate 10s clean segments (50% overlap), discard low-SNR, compute median."""
        segments: List[SegmentEstimate] = []
        seg_idx = 0
        start_c = 0.0

        while start_c + self.segment_sec <= self.clean_seconds + 0.25:
            end_c = start_c + self.segment_sec
            traces: Dict[str, ResampledROITrace] = {}

            for roi_name, rows in self._clean_roi_samples.items():
                seg_rows = [r for r in rows if start_c <= r[0] <= end_c]
                if len(seg_rows) < 24:
                    continue
                arr = np.asarray(seg_rows, dtype=np.float64)
                real_ts = arr[:, 1]
                _, uniq = np.unique(real_ts, return_index=True)
                if uniq.size < 24:
                    continue
                ts_u = real_ts[uniq]
                rgb_u = arr[uniq, 2:5]
                grid_t = np.arange(ts_u[0], ts_u[-1] + 1e-9, 1.0 / self.target_fps, dtype=np.float64)
                if grid_t.size < 32:
                    continue
                interp_rgb = np.column_stack([np.interp(grid_t, ts_u, rgb_u[:, c]) for c in range(3)])

                # Subtract background modulation if available over this segment
                if len(self._clean_bg_samples) >= 24:
                    bg_arr = np.asarray(self._clean_bg_samples, dtype=np.float64)
                    bg_seg = bg_arr[(bg_arr[:, 0] >= ts_u[0] - 0.5) & (bg_arr[:, 0] <= ts_u[-1] + 0.5)]
                    if bg_seg.shape[0] >= 16:
                        _, bg_uniq = np.unique(bg_seg[:, 0], return_index=True)
                        if bg_uniq.size >= 16:
                            bg_u_t = bg_seg[bg_uniq, 0]
                            bg_u_rgb = bg_seg[bg_uniq, 1:4]
                            interp_bg = np.column_stack(
                                [np.interp(grid_t, bg_u_t, bg_u_rgb[:, c]) for c in range(3)]
                            )
                            interp_rgb = subtract_background_signal(interp_rgb, interp_bg)

                traces[roi_name] = ResampledROITrace(
                    roi_name=roi_name,
                    timestamps=grid_t,
                    rgb=interp_rgb,
                    fps=self.target_fps,
                    duration_s=float(grid_t[-1] - grid_t[0]),
                    clean_duration_s=float(end_c - start_c),
                    raw_frame_count=len(seg_rows),
                    median_valid_pixels=200.0,
                    coverage_ratio=1.0,
                )

            if traces:
                cands = evaluate_candidates(traces)
                if cands:
                    best = cands[0]
                    kept = best.snr_db >= self.min_segment_snr_db
                    segments.append(
                        SegmentEstimate(
                            segment_index=seg_idx,
                            clean_start_s=start_c,
                            clean_end_s=min(end_c, self.clean_seconds),
                            bpm=float(best.bpm),
                            method=best.method,
                            roi=best.roi,
                            snr_db=float(best.snr_db),
                            kept=kept,
                        )
                    )
            seg_idx += 1
            start_c += self.segment_step_sec

        valid_segs = [s for s in segments if s.kept]
        if not valid_segs:
            reason = self._dominant_failure_reason()
            self.state = "failed"
            self.result = MeasurementResult(
                status="failed",
                final_bpm=None,
                bpm_min=None,
                bpm_max=None,
                confidence_level="None",
                clean_seconds=self.clean_seconds,
                elapsed_seconds=self.elapsed_seconds,
                segments=tuple(segments),
                failure_reason=reason,
                summary_text=f"Could not get a reliable reading ({reason}; low signal SNR).",
            )
            return self.result

        bpms = [s.bpm for s in valid_segs]
        snrs = [s.snr_db for s in valid_segs]
        final_bpm = float(np.median(bpms))
        bpm_min = float(np.min(bpms))
        bpm_max = float(np.max(bpms))
        med_snr = float(np.median(snrs))
        spread = bpm_max - bpm_min

        if len(valid_segs) >= 3 and med_snr >= 4.0 and spread <= 8.0:
            conf_level = "High"
        elif len(valid_segs) >= 2 and med_snr >= 1.5 and spread <= 14.0:
            conf_level = "Medium"
        else:
            conf_level = "Low"

        self.state = "completed"
        self.result = MeasurementResult(
            status="completed",
            final_bpm=final_bpm,
            bpm_min=bpm_min,
            bpm_max=bpm_max,
            confidence_level=conf_level,
            clean_seconds=self.clean_seconds,
            elapsed_seconds=self.elapsed_seconds,
            segments=tuple(segments),
            summary_text=f"{final_bpm:.0f} BPM, range {bpm_min:.0f}-{bpm_max:.0f}",
        )
        return self.result

    def update(
        self,
        out: PipelineFrameOutput,
        bg_sample: Optional[BackgroundSample] = None,
    ) -> str:
        """Advance settling/measuring state. Freezes once completed or failed."""
        if self.state in ("idle", "completed", "failed"):
            return self.state

        ts = float(out.timestamp_s)
        dt = (
            max(0.0, min(ts - self._last_frame_ts, 0.25))
            if self._last_frame_ts is not None
            else (1.0 / self.target_fps)
        )
        self._last_frame_ts = ts

        clean = self._is_frame_clean(out)

        if self.state == "settling":
            if clean:
                self.state = "measuring"
                self._session_start_ts = ts
            else:
                self.paused = True
                self.pause_message = self._record_issue(out) or out.guidance.message
                return self.state

        if self._session_start_ts is None:
            self._session_start_ts = ts
        self.elapsed_seconds = max(0.0, ts - self._session_start_ts)

        if clean:
            self.paused = False
            self.pause_message = ""
            self.clean_seconds += dt
            eff_bg = bg_sample if bg_sample is not None else out.bg_sample
            for name in ROI_NAMES:
                roi = out.roi_result.rois.get(name)
                if roi is not None and roi.valid_pixels >= self.min_valid_pixels:
                    r, g, b = roi.mean_rgb
                    self._clean_roi_samples[name].append(
                        (self.clean_seconds, ts, float(r), float(g), float(b))
                    )
            if eff_bg is not None and eff_bg.pixel_count > 0:
                br, bg_v, bb = eff_bg.mean_rgb
                self._clean_bg_samples.append((ts, float(br), float(bg_v), float(bb)))
        else:
            self.paused = True
            self.pause_message = self._record_issue(out)

        if self.clean_seconds >= self.target_clean_sec:
            self._finalize()
            return self.state

        if self.elapsed_seconds >= self.max_total_sec:
            if self.clean_seconds >= self.segment_sec:
                # Try finalizing if at least one full 10s segment was gathered,
                # otherwise fail with explicit cause.
                res = self._finalize()
                if res.status == "completed":
                    return self.state
            reason = self._dominant_failure_reason()
            self.state = "failed"
            self.result = MeasurementResult(
                status="failed",
                final_bpm=None,
                bpm_min=None,
                bpm_max=None,
                confidence_level="None",
                clean_seconds=self.clean_seconds,
                elapsed_seconds=self.elapsed_seconds,
                segments=(),
                failure_reason=reason,
                summary_text=f"Could not get a reliable reading ({reason}).",
            )
            return self.state

        return self.state
