"""Use-case logic for Telemedicine, Driver Monitoring, Elderly Monitoring, and Fitness modes."""

from __future__ import annotations

import base64
import csv
import io
import math
import wave
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from rppg.estimator import MeasurementResult, PipelineFrameOutput, compute_ibi_bpm

# MediaPipe Face Mesh landmark indices for Left & Right eyes (6 points each for EAR).
RIGHT_EYE_EAR_INDICES = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR_INDICES = (362, 385, 387, 263, 373, 380)

BREATH_LOW_HZ = 0.10   # 6 breaths/min
BREATH_HIGH_HZ = 0.50  # 30 breaths/min


def estimate_breathing_rate_bpm(
    timestamps: np.ndarray,
    rgb_trace: np.ndarray,
    *,
    min_duration_sec: float = 12.0,
    target_fps: float = 15.0,
) -> Optional[float]:
    """Estimate breathing rate (breaths/min) from 0.1-0.5 Hz modulation of green trace."""
    ts = np.asarray(timestamps, dtype=np.float64)
    rgb = np.asarray(rgb_trace, dtype=np.float64)
    if ts.ndim != 1 or rgb.ndim != 2 or ts.size < 32 or rgb.shape[0] != ts.size:
        return None
    if (ts[-1] - ts[0]) < min_duration_sec:
        return None

    _, uniq = np.unique(ts, return_index=True)
    if uniq.size < 32:
        return None
    ts_u = ts[uniq]
    green_u = rgb[uniq, 1]

    # Resample evenly before low-frequency respiratory filtering
    grid_t = np.arange(ts_u[0], ts_u[-1] + 1e-9, 1.0 / target_fps, dtype=np.float64)
    if grid_t.size < int(min_duration_sec * target_fps * 0.8):
        return None
    g_interp = np.interp(grid_t, ts_u, green_u)
    mean_g = float(np.mean(g_interp))
    if abs(mean_g) <= 1e-9:
        return None
    norm = signal.detrend((g_interp / mean_g) - 1.0, type="linear")
    if np.allclose(norm, norm[0], atol=1e-12):
        return None

    nyquist = 0.5 * target_fps
    sos = signal.butter(
        3,
        [BREATH_LOW_HZ / nyquist, min(BREATH_HIGH_HZ, 0.45 * target_fps) / nyquist],
        btype="bandpass",
        output="sos",
    )
    padlen = min(3 * (2 * sos.shape[0] + 1), norm.size - 1)
    if padlen < 1:
        return None
    resp_wave = signal.sosfiltfilt(sos, norm, padlen=padlen)

    nperseg = min(resp_wave.size, max(64, int(round(12.0 * target_fps))))
    noverlap = int(round(0.75 * nperseg))
    if noverlap >= nperseg:
        noverlap = nperseg - 1
    freqs, psd = signal.welch(
        resp_wave,
        fs=target_fps,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=4096,
        detrend="constant",
    )
    mask = (freqs >= BREATH_LOW_HZ) & (freqs <= BREATH_HIGH_HZ)
    if not np.any(mask):
        return None
    band_f = freqs[mask]
    band_p = psd[mask]
    if float(np.max(band_p)) <= 1e-20:
        return None
    peak_hz = float(band_f[int(np.argmax(band_p))])
    return float(peak_hz * 60.0)


def compute_hrv_rmssd_ms(
    pulse_wave: Optional[np.ndarray],
    fps: float,
    low_hz: float = 0.75,
    high_hz: float = 3.5,
) -> Optional[float]:
    """Compute experimental RMSSD (ms) from successive systolic peak inter-beat intervals."""
    if pulse_wave is None or fps <= 0.0:
        return None
    x = np.asarray(pulse_wave, dtype=np.float64)
    if x.ndim != 1 or x.size < int(6.0 * fps):
        return None

    win_len = max(3, int(round(0.16 * float(fps))) | 1)
    if x.size > win_len * 2:
        k = np.hanning(win_len + 2)[1:-1]
        k /= max(float(np.sum(k)), 1e-12)
        x = np.convolve(x, k, mode="same")

    std = float(np.std(x))
    if std <= 1e-12:
        return None
    min_dist = max(1, int(round(float(fps) / float(high_hz))))
    peaks, _ = signal.find_peaks(x, distance=min_dist, prominence=0.45 * std)
    if peaks.size < 5:
        return None

    ibis_ms = (np.diff(peaks) / float(fps)) * 1000.0
    valid = ibis_ms[(ibis_ms >= 1000.0 / high_hz) & (ibis_ms <= 1000.0 / low_hz)]
    if valid.size < 4:
        return None
    diffs = np.diff(valid)
    rmssd = float(np.sqrt(np.mean(diffs ** 2)))
    return rmssd


# ---------------------------------------------------------------------------
# Telemedicine helpers: low-bandwidth simulation + one-page PDF/CSV report
# ---------------------------------------------------------------------------

def low_bandwidth_params(severity_pct: int) -> Tuple[int, float, int]:
    """Map bandwidth degradation severity (0..100) to (width_px, max_fps, jpeg_quality)."""
    sev = int(np.clip(severity_pct, 0, 100))
    if sev == 0:
        return (0, 30.0, 95)
    t = sev / 100.0
    target_w = int(round(480 - t * 320))    # 480 px -> 160 px
    max_fps = float(round(24.0 - t * 16.0, 1))  # 24 FPS -> 8 FPS
    jpeg_q = int(round(85 - t * 67))        # JPEG Q=85 -> Q=18
    return (max(120, target_w), max(6.0, max_fps), max(15, jpeg_q))


def simulate_low_bandwidth_frame(
    frame_bgr: np.ndarray,
    severity_pct: int,
) -> np.ndarray:
    """Degrade frame via downscaling and JPEG compression (no contrast manipulation)."""
    if severity_pct <= 0:
        return frame_bgr
    target_w, _, jpeg_q = low_bandwidth_params(severity_pct)
    h, w = frame_bgr.shape[:2]
    if target_w > 0 and w > target_w:
        target_h = max(1, int(round(h * (target_w / float(w)))))
        small = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr

    ok, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_q)])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is not None:
            small = dec

    if small.shape[1] != w or small.shape[0] != h:
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return small


def build_telemedicine_csv_text(
    result: MeasurementResult,
    *,
    breathing_bpm: Optional[float],
    mean_snr_db: Optional[float],
    date_str: Optional[str] = None,
) -> str:
    """Serialize one-page Telemedicine screening check summary to CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["field", "value"])
    writer.writerow(["disclaimer", "Screening only, not a diagnosis"])
    writer.writerow(["date", date_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    writer.writerow(["status", result.status])
    writer.writerow(["bpm", f"{result.final_bpm:.1f}" if result.final_bpm is not None else "N/A"])
    if result.bpm_min is not None and result.bpm_max is not None:
        writer.writerow(["range_bpm", f"{result.bpm_min:.1f} - {result.bpm_max:.1f}"])
    else:
        writer.writerow(["range_bpm", "N/A"])
    writer.writerow(["confidence", result.confidence_level])
    writer.writerow(["breathing_rate_bpm", f"{breathing_bpm:.1f}" if breathing_bpm is not None else "N/A"])
    writer.writerow(["signal_quality_snr_db", f"{mean_snr_db:.2f}" if mean_snr_db is not None else "N/A"])
    writer.writerow(["clean_seconds", f"{result.clean_seconds:.1f}"])
    return buf.getvalue()


def build_telemedicine_pdf_bytes(
    result: MeasurementResult,
    *,
    breathing_bpm: Optional[float],
    mean_snr_db: Optional[float],
    date_str: Optional[str] = None,
) -> bytes:
    """Render a one-page vector PDF screening report (no diagnosis)."""
    stamp = date_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
    ax = fig.add_axes([0.08, 0.08, 0.84, 0.84])
    ax.axis("off")

    ax.text(0.0, 0.96, "Telemedicine Contactless Vital Screening Report", fontsize=17, fontweight="bold", color="#0F172A")
    ax.text(0.0, 0.92, "Screening only, not a diagnosis.", fontsize=11, fontweight="bold", color="#B91C1C")
    ax.axhline(y=0.90, xmin=0.0, xmax=1.0, color="#CBD5E1", linewidth=1.2)

    bpm_txt = f"{result.final_bpm:.1f} BPM" if result.final_bpm is not None else "Unavailable"
    range_txt = (
        f"{result.bpm_min:.1f} - {result.bpm_max:.1f} BPM"
        if (result.bpm_min is not None and result.bpm_max is not None)
        else "N/A"
    )
    br_txt = f"{breathing_bpm:.1f} breaths/min" if breathing_bpm is not None else "Not enough clean window"
    snr_txt = f"{mean_snr_db:.2f} dB" if mean_snr_db is not None else "N/A"

    lines = [
        ("Date & Time:", stamp),
        ("Heart Rate (Final Median):", bpm_txt),
        ("Observed Range:", range_txt),
        ("Confidence Level:", result.confidence_level),
        ("Breathing Rate (0.1-0.5 Hz):", br_txt),
        ("Signal Quality (Mean SNR):", snr_txt),
        ("Clean Measurement Time:", f"{result.clean_seconds:.1f} s / {result.elapsed_seconds:.1f} s elapsed"),
    ]
    y = 0.84
    for k, v in lines:
        ax.text(0.02, y, k, fontsize=11.5, fontweight="bold", color="#334155")
        ax.text(0.42, y, v, fontsize=11.5, color="#0F172A")
        y -= 0.055

    # Plot segment BPM breakdown on lower half of the one-page report
    kept_segs = [s for s in result.segments if s.kept]
    if kept_segs:
        sub_ax = fig.add_axes([0.12, 0.16, 0.76, 0.25])
        idxs = [s.segment_index + 1 for s in kept_segs]
        bpms = [s.bpm for s in kept_segs]
        sub_ax.plot(idxs, bpms, marker="o", color="#1565C0", linewidth=1.8)
        if result.final_bpm is not None:
            sub_ax.axhline(result.final_bpm, color="#2E7D32", linestyle="--", linewidth=1.2, label="Median")
            sub_ax.legend(fontsize=8)
        sub_ax.set_title("10s Overlapping Clean Segment Estimates", fontsize=10)
        sub_ax.set_xlabel("Segment #", fontsize=9)
        sub_ax.set_ylabel("BPM", fontsize=9)
        sub_ax.grid(True, linestyle="--", alpha=0.35)

    ax.text(
        0.0,
        0.02,
        "Generated from unenhanced camera skin ROI photoplethysmography. Screening only, not a diagnosis.",
        fontsize=8.5,
        color="#64748B",
    )
    out = io.BytesIO()
    fig.savefig(out, format="pdf")
    plt.close(fig)
    return out.getvalue()


# ---------------------------------------------------------------------------
# Driver Monitoring: Eye Aspect Ratio (EAR), blinks, head nod, beep alert
# ---------------------------------------------------------------------------

def _single_eye_ear(pts: np.ndarray) -> float:
    """EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)."""
    v1 = float(np.linalg.norm(pts[1] - pts[5]))
    v2 = float(np.linalg.norm(pts[2] - pts[4]))
    horiz = float(np.linalg.norm(pts[0] - pts[3]))
    if horiz <= 1e-6:
        return 0.0
    return (v1 + v2) / (2.0 * horiz)


def compute_eye_aspect_ratio(landmarks_px: Optional[np.ndarray]) -> Optional[float]:
    """Compute average Eye Aspect Ratio across both eyes from MediaPipe landmarks."""
    if landmarks_px is None or landmarks_px.ndim != 2 or landmarks_px.shape[0] <= max(LEFT_EYE_EAR_INDICES):
        return None
    right_ear = _single_eye_ear(landmarks_px[list(RIGHT_EYE_EAR_INDICES)])
    left_ear = _single_eye_ear(landmarks_px[list(LEFT_EYE_EAR_INDICES)])
    return float(0.5 * (right_ear + left_ear))


def make_alert_beep_wav_base64(freq_hz: float = 880.0, duration_s: float = 0.28) -> str:
    """Generate a short in-memory WAV tone encoded as base64 for HTML5 audio alert."""
    sample_rate = 16000
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / sample_rate
    env = np.minimum(1.0, np.minimum(t * 25.0, (duration_s - t) * 25.0))
    samples = np.int16(np.clip(0.45 * env * np.sin(2.0 * np.pi * freq_hz * t), -1.0, 1.0) * 32767)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass(frozen=True)
class DriverStatus:
    """Real-time driver drowsiness telemetry snapshot."""

    ear: Optional[float]
    eyes_closed: bool
    eyes_closed_sec: float
    blink_rate_per_min: float
    head_nod_down: bool
    head_pitch_deg: Optional[float]
    alert_active: bool
    alert_reason: str


class DriverMonitor:
    """Tracks EAR eye closure (>1.5s), blink rate/min, and downward head nod alerts."""

    def __init__(
        self,
        ear_threshold: float = 0.21,
        closure_alert_sec: float = 1.5,
        nod_pitch_deg: float = 22.0,
    ) -> None:
        self.ear_threshold = float(ear_threshold)
        self.closure_alert_sec = float(closure_alert_sec)
        self.nod_pitch_deg = float(nod_pitch_deg)
        self._closed_since_ts: Optional[float] = None
        self._was_closed: bool = False
        self._blink_timestamps: Deque[float] = deque()

    def reset(self) -> None:
        self._closed_since_ts = None
        self._was_closed = False
        self._blink_timestamps.clear()

    def update(self, out: PipelineFrameOutput) -> DriverStatus:
        ts = float(out.timestamp_s)
        ear = compute_eye_aspect_ratio(out.roi_result.landmarks_px)
        pose = out.roi_result.head_pose
        pitch = float(pose.pitch) if pose is not None else None

        eyes_closed = bool(ear is not None and ear < self.ear_threshold)
        closed_sec = 0.0
        if eyes_closed:
            if self._closed_since_ts is None:
                self._closed_since_ts = ts
            closed_sec = max(0.0, ts - self._closed_since_ts)
            self._was_closed = True
        else:
            # Count brief physiological blink when eye reopens after < 0.8s closure
            if self._was_closed and self._closed_since_ts is not None:
                blink_dur = ts - self._closed_since_ts
                if 0.04 <= blink_dur <= 0.8:
                    self._blink_timestamps.append(ts)
            self._closed_since_ts = None
            self._was_closed = False

        cutoff = ts - 60.0
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()
        blink_rate = float(len(self._blink_timestamps))

        head_nod_down = bool(pitch is not None and abs(pitch) > self.nod_pitch_deg)

        reasons: List[str] = []
        if closed_sec > self.closure_alert_sec:
            reasons.append(f"Eyes closed for {closed_sec:.1f} s (> {self.closure_alert_sec:.1f} s)")
        if head_nod_down and pitch is not None:
            reasons.append(f"Head nodded down/tilted ({pitch:+.1f}°)")

        return DriverStatus(
            ear=ear,
            eyes_closed=eyes_closed,
            eyes_closed_sec=closed_sec,
            blink_rate_per_min=blink_rate,
            head_nod_down=head_nod_down,
            head_pitch_deg=pitch,
            alert_active=bool(reasons),
            alert_reason=" | ".join(reasons),
        )


# ---------------------------------------------------------------------------
# Elderly / Home Monitoring: 1-minute logger + 3-consecutive threshold alert
# ---------------------------------------------------------------------------

class ElderlyMonitor:
    """Logs one BPM reading per minute and alerts on 3 consecutive >110 or <45 BPM."""

    def __init__(
        self,
        log_interval_sec: float = 60.0,
        high_bpm: float = 110.0,
        low_bpm: float = 45.0,
        consecutive_needed: int = 3,
    ) -> None:
        self.log_interval_sec = float(log_interval_sec)
        self.high_bpm = float(high_bpm)
        self.low_bpm = float(low_bpm)
        self.consecutive_needed = int(consecutive_needed)
        self.last_log_ts: Optional[float] = None
        self.entries: List[Dict[str, object]] = []

    def check_alert(self) -> Optional[str]:
        """Return alert message if last 3 consecutive logged readings stay >110 or <45."""
        if len(self.entries) < self.consecutive_needed:
            return None
        tail = [float(e["bpm"]) for e in self.entries[-self.consecutive_needed :]]
        if all(b > self.high_bpm for b in tail):
            return (
                f"ALERT: Heart rate stayed above {self.high_bpm:.0f} BPM for "
                f"{self.consecutive_needed} consecutive readings ({tail[-3]:.0f}, {tail[-2]:.0f}, {tail[-1]:.0f} BPM)."
            )
        if all(b < self.low_bpm for b in tail):
            return (
                f"ALERT: Heart rate stayed below {self.low_bpm:.0f} BPM for "
                f"{self.consecutive_needed} consecutive readings ({tail[-3]:.0f}, {tail[-2]:.0f}, {tail[-1]:.0f} BPM)."
            )
        return None

    def maybe_log(
        self,
        timestamp_s: float,
        bpm: Optional[float],
        confidence: float,
        csv_path: Optional[Path] = None,
    ) -> bool:
        """Record one entry when interval has elapsed and BPM is available."""
        if bpm is None or not math.isfinite(bpm):
            return False
        if self.last_log_ts is not None and (timestamp_s - self.last_log_ts) < self.log_interval_sec:
            return False

        self.last_log_ts = float(timestamp_s)
        entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "timestamp_s": round(float(timestamp_s), 1),
            "bpm": round(float(bpm), 1),
            "confidence": round(float(confidence), 2),
        }
        self.entries.append(entry)
        if csv_path is not None:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            exists = csv_path.exists()
            with csv_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=("time", "timestamp_s", "bpm", "confidence"))
                if not exists:
                    writer.writeheader()
                writer.writerow(entry)
        return True


# ---------------------------------------------------------------------------
# Fitness / Wellness: before/after exercise comparison & recovery curve
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FitnessSummary:
    before_bpm: float
    peak_after_bpm: float
    latest_after_bpm: float
    exercise_delta_bpm: float
    recovery_drop_bpm: float


def summarize_fitness_recovery(
    before_bpm: Optional[float],
    recovery_points: Sequence[Tuple[float, float]],
) -> Optional[FitnessSummary]:
    """Summarize pre-exercise resting BPM vs post-exercise peak & recovery drop."""
    if before_bpm is None or not recovery_points:
        return None
    bpms = [float(b) for _, b in recovery_points]
    peak = max(bpms)
    latest = bpms[-1]
    return FitnessSummary(
        before_bpm=float(before_bpm),
        peak_after_bpm=peak,
        latest_after_bpm=latest,
        exercise_delta_bpm=peak - float(before_bpm),
        recovery_drop_bpm=peak - latest,
    )


def build_fitness_recovery_figure(
    before_bpm: Optional[float],
    recovery_points: Sequence[Tuple[float, float]],
) -> plt.Figure:
    """Plot Before-Exercise baseline line against Post-Exercise HR recovery curve."""
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=100)
    if not recovery_points:
        ax.text(
            0.5,
            0.5,
            "Record post-exercise recovery to plot your recovery curve.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#64748B",
        )
        ax.set_title("Post-Exercise Heart-Rate Recovery Curve", fontsize=10)
        fig.tight_layout()
        return fig

    ts = [float(t) for t, _ in recovery_points]
    bpms = [float(b) for _, b in recovery_points]
    ax.plot(ts, bpms, marker="o", markersize=3.5, color="#D97706", linewidth=1.8, label="Post-Exercise HR")
    if before_bpm is not None:
        ax.axhline(before_bpm, color="#2E7D32", linestyle="--", linewidth=1.4, label=f"Before Exercise ({before_bpm:.0f} BPM)")
    ax.set_title("Before vs. After Exercise Recovery Curve", fontsize=10)
    ax.set_xlabel("Recovery Time (s)", fontsize=9)
    ax.set_ylabel("BPM", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Part 5: Signal quality SNR bar & Session History persistence
# ---------------------------------------------------------------------------

SESSION_HISTORY_COLUMNS = (
    "timestamp",
    "mode",
    "status",
    "final_bpm",
    "bpm_min",
    "bpm_max",
    "confidence_level",
    "breathing_bpm",
    "hrv_rmssd_ms_experimental",
    "mean_snr_db",
    "clean_seconds",
    "method_used",
    "session_id",
    "appointment_id",
    "patient_id",
    "signal_quality_pct",
    "elapsed_seconds",
)


def snr_db_to_bar_ratio(snr_db: Optional[float]) -> Tuple[float, str]:
    """Map spectral SNR (dB) to (0..1 bar ratio, qualitative quality label)."""
    if snr_db is None or not math.isfinite(snr_db):
        return 0.0, "N/A"
    # Scale [-5 dB .. +10 dB] cleanly to [0.0 .. 1.0]
    ratio = float(np.clip((float(snr_db) + 5.0) / 15.0, 0.0, 1.0))
    if snr_db >= 5.0:
        label = f"{snr_db:+.1f} dB (High)"
    elif snr_db >= 1.0:
        label = f"{snr_db:+.1f} dB (Medium)"
    else:
        label = f"{snr_db:+.1f} dB (Low)"
    return ratio, label


def load_session_history(history_path: Path) -> List[Dict[str, object]]:
    """Load saved measurement session summaries from CSV (backwards-compatible with older schemas)."""
    if not history_path.exists():
        return []
    rows: List[Dict[str, object]] = []
    try:
        with history_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for r in reader:
                item = {col: (r.get(col, "") or "") for col in SESSION_HISTORY_COLUMNS}
                rows.append(item)
    except OSError:
        return []
    return rows


def append_session_history(
    history_path: Path,
    *,
    mode: str,
    result: MeasurementResult,
    breathing_bpm: Optional[float] = None,
    hrv_rmssd_ms: Optional[float] = None,
    mean_snr_db: Optional[float] = None,
    method_used: str = "",
    timestamp: Optional[str] = None,
    session_id: str = "",
    appointment_id: str = "",
    patient_id: str = "",
    signal_quality_pct: Optional[float] = None,
) -> Dict[str, object]:
    """Append a completed or timed-out measurement summary to session_history.csv."""
    row: Dict[str, object] = {
        "timestamp": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": str(mode),
        "status": result.status,
        "final_bpm": f"{result.final_bpm:.1f}" if result.final_bpm is not None else "",
        "bpm_min": f"{result.bpm_min:.1f}" if result.bpm_min is not None else "",
        "bpm_max": f"{result.bpm_max:.1f}" if result.bpm_max is not None else "",
        "confidence_level": result.confidence_level,
        "breathing_bpm": f"{breathing_bpm:.1f}" if breathing_bpm is not None else "",
        "hrv_rmssd_ms_experimental": f"{hrv_rmssd_ms:.1f}" if hrv_rmssd_ms is not None else "",
        "mean_snr_db": f"{mean_snr_db:.2f}" if mean_snr_db is not None else "",
        "clean_seconds": f"{result.clean_seconds:.1f}",
        "method_used": str(method_used),
        "session_id": str(session_id),
        "appointment_id": str(appointment_id),
        "patient_id": str(patient_id),
        "signal_quality_pct": f"{signal_quality_pct:.1f}" if signal_quality_pct is not None else "",
        "elapsed_seconds": f"{result.elapsed_seconds:.1f}",
    }
    existing = load_session_history(history_path)
    existing.append(row)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SESSION_HISTORY_COLUMNS)
        writer.writeheader()
        for r in existing:
            writer.writerow({k: r.get(k, "") for k in SESSION_HISTORY_COLUMNS})
    return row


def session_history_to_csv_text(rows: Sequence[Dict[str, object]]) -> str:
    """Serialize session history rows to downloadable CSV text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=SESSION_HISTORY_COLUMNS)
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in SESSION_HISTORY_COLUMNS})
    return buf.getvalue()
