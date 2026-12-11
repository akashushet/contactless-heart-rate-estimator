"""Clinical readiness evaluation, waveform dark plotting, and 17-field PDF/CSV reports."""

from __future__ import annotations

import csv
import io
import math
from datetime import datetime
from typing import Any, Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from rppg.estimator import MeasurementResult, PipelineFrameOutput

TELEMED_CONSOLIDATED_DISCLAIMER = (
    "Disclaimer: Screening tool, not a medical device. Not intended for medical diagnosis. "
    "For emergencies, contact local emergency services immediately."
)

SIGNAL_UNAVAILABLE_MSG = "Not Available – Current Pipeline Does Not Support Reliable Estimation."


def compute_signal_quality_pct_and_status(
    snr_db: Optional[float],
    unstable_pct: Optional[float] = None,
) -> Tuple[float, str]:
    """Convert real spectral SNR (dB) and motion instability % to (0..100%, 'Good'|'Fair'|'Poor')."""
    if snr_db is None or not math.isfinite(snr_db):
        return 0.0, "Poor"
    # Map SNR [-4 dB .. +9 dB] cleanly to [0 .. 100]%
    snr_score = float(np.clip((float(snr_db) + 4.0) / 13.0, 0.0, 1.0)) * 100.0
    if unstable_pct is not None and math.isfinite(unstable_pct):
        stability_factor = float(np.clip(1.0 - float(unstable_pct) / 100.0, 0.25, 1.0))
        pct = float(np.clip(snr_score * (0.65 + 0.35 * stability_factor), 0.0, 100.0))
    else:
        pct = float(np.clip(snr_score, 0.0, 100.0))

    if pct >= 65.0 and snr_db >= 3.5:
        return round(pct, 1), "Good"
    if pct >= 35.0 and snr_db >= 0.5:
        return round(pct, 1), "Fair"
    return round(pct, 1), "Poor"


def evaluate_readiness(
    out: Optional[PipelineFrameOutput],
    real_fps: Optional[float],
) -> Dict[str, Tuple[str, str]]:
    """Compute live Lighting Quality, Face Alignment, and Camera FPS readiness strictly from telemetry.

    Returns dict with keys 'lighting', 'alignment', 'fps' mapped to (text_label, 'good'|'warning'|'poor').
    """
    if out is None:
        return {
            "lighting": ("Waiting for camera", "warning"),
            "alignment": ("Waiting for face", "warning"),
            "fps": ("Measuring...", "warning"),
        }

    q = out.quality
    # 1. Lighting Quality from actual QualityMetrics
    if not out.roi_result.face_detected:
        light_res = ("No face frame", "poor")
    elif q.lighting_state == "good" and not q.flicker_detected:
        light_res = (f"Good ({q.face_brightness:.0f} luma)", "good")
    elif q.lighting_state in ("dim",) or (q.lighting_state == "good" and q.flicker_detected):
        note = "Flicker" if q.flicker_detected else "Dim light"
        light_res = (f"Warning ({note})", "warning")
    else:
        light_res = (f"Poor ({q.lighting_state.replace('_', ' ')})", "poor")

    # 2. Face Alignment from multiple-face / framing guidance + head_pose + motion stability
    if not out.roi_result.face_detected:
        align_res = ("Poor (Face not detected)", "poor")
    elif out.roi_result.num_faces_detected > 1 or out.guidance.state == "multiple_faces":
        align_res = ("Warning (One person only)", "warning")
    elif out.guidance.state in ("edge_cutoff", "too_far", "too_close", "tilt_head"):
        align_res = (f"Warning ({out.guidance.state.replace('_', ' ')})", "warning")
    elif q.frame_unstable or q.motion_state != "stable":
        align_res = ("Warning (Hold still)", "warning")
    else:
        pose = out.roi_result.head_pose
        if pose is not None and (abs(pose.yaw) > 20.0 or pose.pitch > 20.0 or pose.pitch < -18.0):
            align_res = ("Warning (Look straight)", "warning")
        else:
            align_res = ("Good (Centered)", "good")

    # 3. Camera FPS from measured timestamps
    if real_fps is None or not math.isfinite(real_fps) or real_fps <= 0.0:
        fps_res = ("Poor (0 FPS)", "poor")
    elif real_fps >= 22.0:
        fps_res = (f"Good ({real_fps:.1f} FPS)", "good")
    elif real_fps >= 14.0:
        fps_res = (f"Warning ({real_fps:.1f} FPS)", "warning")
    else:
        fps_res = (f"Poor ({real_fps:.1f} FPS)", "poor")

    return {
        "lighting": light_res,
        "alignment": align_res,
        "fps": fps_res,
    }


def evaluate_bpm_threshold_alert(
    bpm: Optional[float],
    quality_status: str,
) -> Optional[Tuple[str, str]]:
    """Return subtle screening observation alert ONLY when signal quality is Good or Fair.

    Never presents medical diagnosis and suppresses alerts on Poor signal quality.
    """
    if bpm is None or not math.isfinite(bpm):
        return None
    if quality_status not in ("Good", "Fair"):
        return None
    if bpm > 100.0:
        return (
            "Elevated Resting Screening Observation",
            f"Observed value ({bpm:.1f} BPM) is above the general 60–100 BPM adult resting reference range "
            "during a sufficiently clear signal window. Screening observation only — verify with a clinical device.",
        )
    if bpm < 50.0:
        return (
            "Low Resting Screening Observation",
            f"Observed value ({bpm:.1f} BPM) is below 50 BPM against the general 60–100 BPM adult resting reference range "
            "during a sufficiently clear signal window. Screening observation only — not a medical diagnosis.",
        )
    return None


def build_dark_rppg_waveform_figure(
    timestamps: Optional[np.ndarray],
    wave: Optional[np.ndarray],
    method: Optional[str],
    roi: Optional[str],
    *,
    empty_message: str = "Insufficient valid frames (waiting for >= 3.0s clean pulse buffer).",
) -> plt.Figure:
    """Render dark-theme filtered rPPG blood-volume pulse waveform from real signal arrays."""
    fig, ax = plt.subplots(figsize=(6.8, 2.35), dpi=115)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1220")

    if (
        timestamps is not None
        and wave is not None
        and wave.size >= 4
        and timestamps.size == wave.size
        and np.all(np.isfinite(wave))
        and float(np.std(wave)) > 1e-10
    ):
        rel_t = timestamps - timestamps[-1]
        ax.plot(rel_t, wave, color="#F43F5E", linewidth=1.7, alpha=0.96)
        ax.fill_between(rel_t, wave, color="#E11D48", alpha=0.14)
        ax.axhline(0.0, color="#334155", linewidth=0.8, linestyle="--")
        title = f"Live Filtered rPPG Waveform ({method or 'AUTO'} • {roi or 'ROI'})"
    else:
        ax.text(
            0.5,
            0.5,
            empty_message,
            ha="center",
            va="center",
            color="#94A3B8",
            fontsize=10,
            transform=ax.transAxes,
        )
        title = "Live Filtered rPPG Waveform"

    ax.set_title(title, fontsize=9.5, fontweight="bold", color="#F1F5F9", pad=8)
    ax.set_xlabel("Relative Time (s)", fontsize=8.2, color="#94A3B8")
    ax.set_ylabel("Normalized Amplitude", fontsize=8.2, color="#94A3B8")
    ax.tick_params(colors="#94A3B8", labelsize=7.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    ax.grid(True, linestyle="--", alpha=0.22, color="#64748B")
    fig.tight_layout()
    return fig


def build_consultation_csv_text(
    *,
    appointment: Optional[Dict[str, Any]],
    result: Optional[MeasurementResult],
    signal_quality_pct: Optional[float],
    signal_quality_status: str,
    mean_snr_db: Optional[float],
    bandwidth_sim_pct: int,
    breathing_bpm: Optional[float],
    hrv_rmssd_ms: Optional[float],
    consultation_summary: str,
) -> str:
    """Serialize all 17 Telemedicine Consultation Report fields to CSV."""
    appt = appointment or {}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["field", "value"])

    avg_bpm = f"{result.final_bpm:.1f}" if (result and result.final_bpm is not None) else "Unavailable"
    min_bpm = f"{result.bpm_min:.1f}" if (result and result.bpm_min is not None) else "Unavailable"
    max_bpm = f"{result.bpm_max:.1f}" if (result and result.bpm_max is not None) else "Unavailable"
    dur_str = (
        f"{result.clean_seconds:.1f}s clean / {result.elapsed_seconds:.1f}s total"
        if result
        else "0.0s"
    )
    sq_str = (
        f"{signal_quality_pct:.1f}% ({signal_quality_status}, SNR={mean_snr_db:.2f} dB)"
        if (signal_quality_pct is not None and mean_snr_db is not None)
        else signal_quality_status
    )
    snaps = appt.get("snapshots") or []
    snap_str = "; ".join(
        f"{s.get('timestamp')}: {s.get('bpm') or 'N/A'} BPM ({s.get('signal_quality_status')})"
        for s in snaps
    ) or "None"

    rows = [
        ("patient_name", appt.get("patient_name", "Walk-in Demonstration Patient")),
        ("patient_id", appt.get("patient_id", "DEMO-PT")),
        ("patient_intake_state", appt.get("patient_intake", "Resting")),
        ("doctor_name", appt.get("doctor_name", "Unassigned Clinician (Demo)")),
        ("doctor_specialty", appt.get("specialty", "General Physician")),
        ("appointment_id", appt.get("appointment_id", "N/A")),
        ("room_id", appt.get("room_id", "N/A")),
        ("consultation_date", appt.get("appointment_date", datetime.now().strftime("%Y-%m-%d"))),
        ("consultation_time", appt.get("time_slot", datetime.now().strftime("%H:%M"))),
        ("symptoms", ", ".join(appt.get("symptoms") or []) or "None reported"),
        ("patient_notes", appt.get("patient_notes", "") or "None"),
        ("average_bpm", avg_bpm),
        ("minimum_bpm", min_bpm),
        ("maximum_bpm", max_bpm),
        ("signal_quality", sq_str),
        ("measurement_duration", dur_str),
        ("bandwidth_simulation_pct", f"{int(bandwidth_sim_pct)}%"),
        ("respiratory_rate_rpm", f"{breathing_bpm:.1f}" if breathing_bpm is not None else SIGNAL_UNAVAILABLE_MSG),
        ("hrv_rmssd_ms_experimental", f"{hrv_rmssd_ms:.1f}" if hrv_rmssd_ms is not None else SIGNAL_UNAVAILABLE_MSG),
        ("estimated_spo2", SIGNAL_UNAVAILABLE_MSG),
        ("vital_snapshots", snap_str),
        ("doctor_observations", appt.get("doctor_observations", "") or "None"),
        ("recommendations", appt.get("recommendations", "") or "None"),
        ("consultation_summary", consultation_summary or (result.summary_text if result else "Incomplete")),
        ("medical_disclaimer", TELEMED_CONSOLIDATED_DISCLAIMER),
    ]
    for k, v in rows:
        writer.writerow([k, v])
    return buf.getvalue()


def build_consultation_pdf_bytes(
    *,
    appointment: Optional[Dict[str, Any]],
    result: Optional[MeasurementResult],
    signal_quality_pct: Optional[float],
    signal_quality_status: str,
    mean_snr_db: Optional[float],
    bandwidth_sim_pct: int,
    breathing_bpm: Optional[float],
    hrv_rmssd_ms: Optional[float],
    consultation_summary: str,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Render a full 17-item vector PDF Consultation Report. Returns (pdf_bytes, error_msg)."""
    try:
        appt = appointment or {}
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
        ax = fig.add_axes([0.06, 0.04, 0.88, 0.92])
        ax.axis("off")

        ax.text(0.0, 0.975, "PULSE — Telemedicine & Contactless Vital Screening Report", fontsize=14.5, fontweight="bold", color="#0F172A")
        ax.text(0.0, 0.948, TELEMED_CONSOLIDATED_DISCLAIMER, fontsize=8.5, fontweight="bold", color="#B91C1C")
        ax.axhline(y=0.935, xmin=0.0, xmax=1.0, color="#CBD5E1", linewidth=1.1)

        avg_bpm = f"{result.final_bpm:.1f} BPM" if (result and result.final_bpm is not None) else "Unavailable"
        min_bpm = f"{result.bpm_min:.1f} BPM" if (result and result.bpm_min is not None) else "Unavailable"
        max_bpm = f"{result.bpm_max:.1f} BPM" if (result and result.bpm_max is not None) else "Unavailable"
        dur_str = (
            f"{result.clean_seconds:.1f}s valid / {result.elapsed_seconds:.1f}s total"
            if result
            else "No screening recorded"
        )
        sq_str = (
            f"{signal_quality_pct:.1f}% ({signal_quality_status} | SNR: {mean_snr_db:.2f} dB)"
            if (signal_quality_pct is not None and mean_snr_db is not None)
            else f"{signal_quality_status}"
        )
        symptoms_str = ", ".join(appt.get("symptoms") or []) or "None reported"
        p_notes = (appt.get("patient_notes", "") or "None")[:110]
        d_obs = (appt.get("doctor_observations", "") or "None")[:110]
        recs = (appt.get("recommendations", "") or "None")[:110]
        snaps = appt.get("snapshots") or []

        sections = [
            ("1. Patient Info:", f"{appt.get('patient_name', 'Walk-in Demo Patient')} (ID: {appt.get('patient_id', 'DEMO-PT')}) | Intake: {appt.get('patient_intake', 'Resting')}"),
            ("2. Doctor Info:", f"{appt.get('doctor_name', 'Unassigned Demo Clinician')} ({appt.get('specialty', 'General Physician')})"),
            ("3. Appointment ID:", str(appt.get("appointment_id", "N/A"))),
            ("4. Room ID:", str(appt.get("room_id", "N/A"))),
            ("5. Consultation Date:", f"{appt.get('appointment_date', datetime.now().strftime('%Y-%m-%d'))} {appt.get('time_slot', '')}".strip()),
            ("6. Symptoms:", symptoms_str[:100]),
            ("7. Patient Notes:", p_notes),
            ("8. Average BPM:", avg_bpm),
            ("9. Minimum BPM:", min_bpm),
            ("10. Maximum BPM:", max_bpm),
            ("11. Signal Quality:", sq_str),
            ("12. Duration:", dur_str),
            ("13. Bandwidth Sim:", f"{int(bandwidth_sim_pct)}% simulated degradation"),
            ("Respiratory Rate:", f"{breathing_bpm:.1f} RPM" if breathing_bpm is not None else "Not Available (<12s clean window)"),
            ("HRV (RMSSD Exp.):", f"{hrv_rmssd_ms:.1f} ms" if hrv_rmssd_ms is not None else "Not Available"),
            ("Estimated SpO2:", SIGNAL_UNAVAILABLE_MSG),
            ("14. Vital Snapshots:", f"{len(snaps)} recorded snapshot(s)"),
            ("15. Doctor Obs.:", d_obs),
            ("Recommendations:", recs),
            ("16. Summary:", (consultation_summary or (result.summary_text if result else "Incomplete"))[:110]),
        ]

        y = 0.91
        for k, v in sections:
            ax.text(0.01, y, k, fontsize=9.2, fontweight="bold", color="#334155")
            ax.text(0.28, y, str(v), fontsize=9.2, color="#0F172A")
            y -= 0.032

        if snaps:
            ax.text(0.01, y - 0.01, "Vital Snapshots Timeline:", fontsize=9.5, fontweight="bold", color="#1E293B")
            y -= 0.035
            for s in snaps[:5]:
                s_bpm = f"{s.get('bpm')} BPM" if s.get("bpm") is not None else "N/A"
                ax.text(0.03, y, f"- {s.get('timestamp')}  |  {s_bpm}  |  Quality: {s.get('signal_quality_status')} ({s.get('signal_quality_pct')}%)", fontsize=8.4, color="#334155")
                y -= 0.025

        kept_segs = [s for s in (result.segments if result else ()) if s.kept]
        if kept_segs:
            sub_ax = fig.add_axes([0.11, 0.08, 0.78, 0.14])
            idxs = [s.segment_index + 1 for s in kept_segs]
            bpms = [s.bpm for s in kept_segs]
            sub_ax.plot(idxs, bpms, marker="o", color="#DC2626", linewidth=1.6)
            if result and result.final_bpm is not None:
                sub_ax.axhline(result.final_bpm, color="#16A34A", linestyle="--", linewidth=1.1, label="Final Median BPM")
                sub_ax.legend(fontsize=7.5)
            sub_ax.set_title("Clean 10s Overlapping Segment Estimates", fontsize=8.5)
            sub_ax.set_xlabel("Segment #", fontsize=7.5)
            sub_ax.set_ylabel("BPM", fontsize=7.5)
            sub_ax.grid(True, linestyle="--", alpha=0.35)

        ax.text(
            0.0,
            0.008,
            f"17. Medical Disclaimer: {TELEMED_CONSOLIDATED_DISCLAIMER}",
            fontsize=7.5,
            color="#64748B",
        )
        out = io.BytesIO()
        fig.savefig(out, format="pdf")
        plt.close(fig)
        return out.getvalue(), None
    except Exception as exc:
        return None, f"PDF generation failed: {exc}"
