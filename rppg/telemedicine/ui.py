"""Dark healthcare Telemedicine Portal UI across 3 structured tabs.

Reuses the existing VideoSource, RPPGPipeline (GREEN/CHROM/POS + MediaPipe ROIs),
and MeasurementSession without duplicating rPPG signal processing.
"""

from __future__ import annotations

import html
import time
import uuid
from collections import deque
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from rppg.camera import VideoSource, estimate_fps_from_timestamps, open_video_source, parse_source
from rppg.webrtc_camera import (
    is_browser_camera_ready,
    iter_pipeline_outputs,
    render_live_overlay_frame,
)
from rppg.estimator import MeasurementResult, MeasurementSession, PipelineFrameOutput, RPPGPipeline
from rppg.modes import (
    append_session_history,
    compute_hrv_rmssd_ms,
    estimate_breathing_rate_bpm,
    low_bandwidth_params,
    simulate_low_bandwidth_frame,
)
from rppg.telemedicine.diagnostics import (
    REASON_BACKEND_MISSING,
    REASON_CAMERA_NOT_CAPTURING,
    collect_rppg_diagnostics,
    draw_debug_roi_rectangles,
    render_diagnostics_html,
)
from rppg.telemedicine.doctors import (
    DOCTOR_SPECIALTIES,
    DemoDoctor,
    filter_doctors,
    get_demo_doctors,
    get_doctor_by_id,
)
from rppg.telemedicine.live_store import (
    default_live_db_path,
    publish_patient_vitals,
    read_appointment_vitals,
    update_patient_consent,
)
from rppg.telemedicine.reports import (
    SIGNAL_UNAVAILABLE_MSG,
    TELEMED_CONSOLIDATED_DISCLAIMER,
    build_consultation_csv_text,
    build_consultation_pdf_bytes,
    build_dark_rppg_waveform_figure,
    compute_signal_quality_pct_and_status,
    evaluate_bpm_threshold_alert,
    evaluate_readiness,
)
from rppg.telemedicine.storage import (
    CONSULTATION_TYPES,
    PATIENT_INTAKE_STATES,
    SYMPTOM_OPTIONS,
    add_chat_message,
    add_doctor_message,
    add_vital_snapshot,
    cancel_appointment,
    create_appointment,
    default_appointments_path,
    load_appointments,
    reschedule_appointment,
    save_clinical_notes,
    save_screening_to_appointment,
    split_appointments_by_group,
    update_appointment_status,
)
from rppg.telemedicine.video_call import DEFAULT_JITSI_DOMAIN, render_jitsi_consultation_embed
from rppg.validation import dominant_method_from_result

_TAB_NAMES: Tuple[str, ...] = (
    "Book & Contact Doctor",
    "Active Consultation",
    "My Appointments",
)

_TELEMED_CSS = """
<style>
.telemed-banner {
  background: linear-gradient(135deg, rgba(153, 27, 27, 0.24), rgba(15, 23, 42, 0.92));
  border: 1px solid rgba(239, 68, 68, 0.42);
  border-radius: 12px;
  padding: 12px 16px;
  color: #FEE2E2;
  font-size: 0.90rem;
  margin-bottom: 14px;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
}
.telemed-card {
  background: linear-gradient(180deg, rgba(17, 24, 39, 0.96), rgba(11, 18, 32, 0.98));
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 14px;
  padding: 16px 18px;
  margin-bottom: 12px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.30);
}
.telemed-header-card {
  background: linear-gradient(135deg, rgba(30, 41, 59, 0.90), rgba(15, 23, 42, 0.96));
  border: 1px solid rgba(244, 63, 94, 0.28);
  border-radius: 14px;
  padding: 14px 18px;
  margin-bottom: 14px;
}
.doc-avatar {
  width: 46px;
  height: 46px;
  border-radius: 12px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-size: 16px;
  color: #FFFFFF;
  flex-shrink: 0;
}
.badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.02em;
}
.badge-good { background: rgba(16, 185, 129, 0.16); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.42); }
.badge-warning { background: rgba(245, 158, 11, 0.16); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.42); }
.badge-poor { background: rgba(239, 68, 68, 0.18); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.45); }
.badge-info { background: rgba(59, 130, 246, 0.16); color: #93C5FD; border: 1px solid rgba(59, 130, 246, 0.42); }
.badge-muted { background: rgba(100, 116, 139, 0.18); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.35); }
.readiness-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
  margin: 8px 0 12px 0;
}
.readiness-pill {
  background: rgba(15, 23, 42, 0.95);
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 10px;
  padding: 9px 12px;
}
.readiness-title {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #94A3B8;
  margin-bottom: 4px;
}
.vitals-hero-num {
  font-size: 2.3rem;
  font-weight: 800;
  line-height: 1.08;
  color: #F8FAFC;
}
.vitals-sub {
  font-size: 0.80rem;
  color: #94A3B8;
}
@media (max-width: 768px) {
  .readiness-grid { grid-template-columns: 1fr; }
}
</style>
"""


def _init_telemed_state() -> None:
    defaults: Dict[str, Any] = {
        "telemed_active_tab": _TAB_NAMES[0],
        "telemed_active_appointment_id": None,
        "telemed_view_role": "Patient View",
        "telemed_consent_by_appt": {},
        "telemed_consult_started_epoch": None,
        "telemed_call_ended": False,
        "telemed_jitsi_domain": DEFAULT_JITSI_DOMAIN,
        "telemed_jitsi_retry": 0,
        "telemed_msg_doctor_id": None,
        "telemed_call_doctor_id": None,
        "telemed_email_doctor_id": None,
        "telemed_selected_doctor_for_booking": "DR-DEMO-01",
        "telemed_last_booking_id": None,
        "telemed_reschedule_id": None,
        "telemed_live_bpm": None,
        "telemed_live_avg_bpm": None,
        "telemed_live_min_bpm": None,
        "telemed_live_max_bpm": None,
        "telemed_live_snr": None,
        "telemed_live_unstable_pct": None,
        "telemed_live_sq_pct": 0.0,
        "telemed_live_sq_status": "Poor",
        "telemed_live_br": None,
        "telemed_live_hrv": None,
        "telemed_bw_severity": 0,
        "telemed_preview_active": False,
        "telemed_session_id": None,
        "telemed_result": None,
        "telemed_pdf": None,
        "telemed_pdf_error": None,
        "telemed_csv": None,
        "telemed_breathing": None,
        "telemed_hrv": None,
        "telemed_snr": None,
        "telemed_date": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _status_badge_class(status: str) -> str:
    s = status.lower()
    if s in ("available now", "confirmed", "completed", "measurement completed", "good"):
        return "badge-good"
    if s in ("waiting room open", "in progress", "recording", "calibrating", "camera initializing"):
        return "badge-info"
    if s in ("next available slot", "currently in call", "fair", "warning", "waiting for patient"):
        return "badge-warning"
    if s in ("cancelled", "poor", "signal unstable", "stopped", "error"):
        return "badge-poor"
    return "badge-muted"


def classify_measurement_status(
    out: Optional[PipelineFrameOutput],
    m_state: Optional[str],
    clean_seconds: float,
    is_preview_only: bool,
) -> str:
    """Map current rPPG pipeline & session state to exact Telemedicine measurement status."""
    if out is None:
        return "Camera Initializing"
    if not out.roi_result.face_detected or not out.quality.lighting_usable or out.quality.frame_unstable:
        return "Signal Unstable"
    if is_preview_only:
        return "Calibrating"
    if m_state == "completed":
        return "Completed"
    if m_state == "settling" or clean_seconds < 5.0:
        return "Calibrating"
    return "Recording"


def _render_readiness_html(readiness: Dict[str, Tuple[str, str]]) -> str:
    def _cell(title: str, item: Tuple[str, str]) -> str:
        text, level = item
        cls = _status_badge_class(level)
        return (
            f'<div class="readiness-pill">'
            f'<div class="readiness-title">{html.escape(title)}</div>'
            f'<span class="badge {cls}">{html.escape(text)}</span>'
            f"</div>"
        )

    return (
        '<div class="readiness-grid">'
        + _cell("1. Lighting Quality", readiness["lighting"])
        + _cell("2. Face Alignment", readiness["alignment"])
        + _cell("3. Camera FPS", readiness["fps"])
        + "</div>"
    )


def _render_live_vitals_card_html(
    *,
    curr_bpm: Optional[float],
    avg_bpm: Optional[float],
    min_bpm: Optional[float],
    max_bpm: Optional[float],
    sq_pct: float,
    sq_status: str,
    snr_db: Optional[float],
    active_method: Optional[str] = None,
    measurement_status: str = "Waiting for Patient",
    last_updated: str = "",
) -> str:
    curr_txt = f"{curr_bpm:.1f}" if curr_bpm is not None else "--"
    avg_txt = f"{avg_bpm:.1f}" if avg_bpm is not None else "--"
    min_txt = f"{min_bpm:.1f}" if min_bpm is not None else "--"
    max_txt = f"{max_bpm:.1f}" if max_bpm is not None else "--"
    snr_txt = f"{snr_db:+.1f} dB" if snr_db is not None else "N/A"
    sq_cls = _status_badge_class(sq_status)
    ms_cls = _status_badge_class(measurement_status)
    method_tag = f" • Method: {html.escape(active_method)}" if active_method else ""
    upd_tag = html.escape(last_updated) if last_updated else "Not updated yet"

    return f"""
    <div class="telemed-card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;margin-bottom:8px;">
        <span style="font-size:0.85rem;font-weight:700;color:#CBD5E1;letter-spacing:0.04em;text-transform:uppercase;">Live Vitals Card</span>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <span class="badge {ms_cls}">{html.escape(measurement_status)}</span>
          <span class="badge {sq_cls}">Signal: {html.escape(sq_status)} ({sq_pct:.0f}%)</span>
        </div>
      </div>
      <div style="display:flex;align-items:baseline;gap:10px;margin:4px 0 12px 0;">
        <span class="vitals-hero-num">{curr_txt}</span>
        <span style="font-size:1.05rem;font-weight:600;color:#F43F5E;">BPM</span>
        <span class="vitals-sub" style="margin-left:auto;">SNR: {snr_txt}{method_tag}</span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding-top:10px;border-top:1px solid rgba(148,163,184,0.16);">
        <div><div class="vitals-sub">Average BPM</div><div style="font-weight:700;color:#F1F5F9;">{avg_txt}</div></div>
        <div><div class="vitals-sub">Minimum BPM</div><div style="font-weight:700;color:#F1F5F9;">{min_txt}</div></div>
        <div><div class="vitals-sub">Maximum BPM</div><div style="font-weight:700;color:#F1F5F9;">{max_txt}</div></div>
      </div>
      <div class="vitals-sub" style="margin-top:8px;">
        <strong>Last Updated:</strong> {upd_tag}
      </div>
      <div class="vitals-sub" style="margin-top:6px;line-height:1.4;">
        General adult resting reference range: <strong>60–100 BPM</strong> (general reference only, not a diagnosis).
      </div>
    </div>
    """


def _render_extra_metrics_html(br_val: Optional[float], hrv_val: Optional[float]) -> str:
    br_txt = f"{br_val:.1f} RPM" if br_val is not None else SIGNAL_UNAVAILABLE_MSG
    hrv_txt = f"{hrv_val:.1f} ms (Experimental)" if hrv_val is not None else SIGNAL_UNAVAILABLE_MSG
    return f"""
    <div class="telemed-card" style="padding:13px 16px;">
      <div style="font-size:0.82rem;font-weight:700;color:#CBD5E1;text-transform:uppercase;margin-bottom:8px;">Additional Screening Metrics</div>
      <div style="font-size:0.85rem;color:#E2E8F0;line-height:1.65;">
        <strong>Respiratory Rate (RPM):</strong> {html.escape(br_txt)}<br/>
        <strong>HRV (RMSSD):</strong> {html.escape(hrv_txt)}<br/>
        <strong>Estimated SpO2:</strong> <span style="color:#94A3B8;">{html.escape(SIGNAL_UNAVAILABLE_MSG)}</span>
      </div>
    </div>
    """


def _render_patient_screening_panel_html(
    *,
    camera_status: str,
    consent_ok: bool,
    face_detected: bool,
    lighting_status: str,
    sq_pct: float,
    sq_status: str,
    curr_bpm: Optional[float],
    meas_status: str,
) -> str:
    consent_txt = "Granted" if consent_ok else "Required"
    consent_cls = "badge-good" if consent_ok else "badge-poor"
    face_txt = "Detected" if face_detected else ("No Face" if camera_status == "Active" else "Waiting")
    face_cls = "badge-good" if face_detected else ("badge-poor" if camera_status == "Active" else "badge-muted")
    cam_cls = "badge-good" if camera_status == "Active" else ("badge-info" if camera_status == "Initializing" else "badge-muted")
    sq_cls = _status_badge_class(sq_status)
    ms_cls = _status_badge_class(meas_status)
    bpm_txt = f"{curr_bpm:.1f} BPM" if curr_bpm is not None else "--"

    return f"""
    <div class="telemed-card" style="padding:13px 16px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:6px;">
        <span style="font-size:0.84rem;font-weight:700;color:#F1F5F9;text-transform:uppercase;letter-spacing:0.04em;">Patient Screening Panel</span>
        <span class="badge {ms_cls}">{html.escape(meas_status)}</span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;font-size:0.82rem;">
        <div><div class="vitals-sub">Camera Status</div><span class="badge {cam_cls}">{html.escape(camera_status)}</span></div>
        <div><div class="vitals-sub">Consent Status</div><span class="badge {consent_cls}">{consent_txt}</span></div>
        <div><div class="vitals-sub">Face Detection</div><span class="badge {face_cls}">{face_txt}</span></div>
        <div><div class="vitals-sub">Lighting Status</div><strong style="color:#E2E8F0;">{html.escape(lighting_status)}</strong></div>
        <div><div class="vitals-sub">Signal Quality</div><span class="badge {sq_cls}">{html.escape(sq_status)} ({sq_pct:.0f}%)</span></div>
        <div><div class="vitals-sub">Current BPM</div><strong style="color:#F43F5E;font-size:0.98rem;">{bpm_txt}</strong></div>
      </div>
    </div>
    """


def _render_jitsi_box(
    *,
    room_id: str,
    display_name: str,
    default_cam_muted: bool,
) -> None:
    with st.expander("Video Consultation Call (Configurable Jitsi Meet)", expanded=True):
        jc1, jc2, jc3, jc4 = st.columns([1.4, 0.8, 0.8, 0.7])
        jitsi_domain = jc1.text_input(
            "Meeting Provider Domain",
            value=st.session_state.telemed_jitsi_domain,
            key="telemed_jitsi_domain_input",
        )
        st.session_state.telemed_jitsi_domain = jitsi_domain.strip() or DEFAULT_JITSI_DOMAIN
        mute_jitsi_cam = jc2.checkbox(
            "Mute Jitsi Cam",
            value=default_cam_muted,
            help="Keep Jitsi camera off when sharing one OS webcam with OpenCV rPPG.",
        )
        mute_jitsi_mic = jc3.checkbox("Mute Mic", value=False)
        if jc4.button("Retry Video", use_container_width=True):
            st.session_state.telemed_jitsi_retry += 1
            st.session_state.telemed_call_ended = False

        st.caption(
            "Webcam note: Jitsi video and local rPPG OpenCV processing are independent pipelines. "
            "Keep **Mute Jitsi Cam** checked during local rPPG screening if using one webcam, or select Camo Studio / another source in the sidebar."
        )
        if st.session_state.telemed_call_ended:
            st.info("Video consultation ended cleanly. Click **Retry Video** to reopen the room if needed.")
        else:
            render_jitsi_consultation_embed(
                room_id=room_id,
                display_name=display_name,
                domain=st.session_state.telemed_jitsi_domain,
                start_with_audio_muted=mute_jitsi_mic,
                start_with_video_muted=mute_jitsi_cam,
                height_px=400,
                retry_token=st.session_state.telemed_jitsi_retry,
            )


def _effective_result_for_exports(
    *,
    active_appt: Optional[Dict[str, Any]],
    shared_live: Optional[Dict[str, Any]],
    session_result: Optional[MeasurementResult],
) -> Tuple[Optional[MeasurementResult], float, str, Optional[float], Optional[float], Optional[float], int]:
    """Assemble most recent real screening result from session, live SQLite store, or saved summary."""
    if session_result is not None:
        return (
            session_result,
            float(st.session_state.telemed_live_sq_pct or 0.0),
            str(st.session_state.telemed_live_sq_status or "Poor"),
            st.session_state.telemed_snr,
            st.session_state.telemed_breathing,
            st.session_state.telemed_hrv,
            int(st.session_state.telemed_bw_severity or 0),
        )

    if shared_live is not None and (
        shared_live.get("average_bpm") is not None or shared_live.get("current_bpm") is not None
    ):
        avg_v = shared_live.get("average_bpm")
        if avg_v is None:
            avg_v = shared_live.get("current_bpm")
        min_v = shared_live.get("minimum_bpm") if shared_live.get("minimum_bpm") is not None else avg_v
        max_v = shared_live.get("maximum_bpm") if shared_live.get("maximum_bpm") is not None else avg_v
        status_str = "completed" if shared_live.get("measurement_status") in ("Completed", "Measurement Completed") else "partial"
        res_live = MeasurementResult(
            status=status_str,
            final_bpm=float(avg_v) if avg_v is not None else None,
            bpm_min=float(min_v) if min_v is not None else None,
            bpm_max=float(max_v) if max_v is not None else None,
            confidence_level="High" if shared_live.get("signal_quality_status") == "Good" else ("Medium" if shared_live.get("signal_quality_status") == "Fair" else "Low"),
            clean_seconds=float(shared_live.get("clean_seconds") or 0.0),
            elapsed_seconds=float(shared_live.get("elapsed_seconds") or 0.0),
            segments=(),
            summary_text=f"{avg_v:.0f} BPM, range {min_v:.0f}-{max_v:.0f}" if (avg_v is not None and min_v is not None and max_v is not None) else "",
        )
        return (
            res_live,
            float(shared_live.get("signal_quality_pct") or 0.0),
            str(shared_live.get("signal_quality_status") or "Poor"),
            shared_live.get("snr_db"),
            shared_live.get("breathing_bpm"),
            shared_live.get("hrv_rmssd_ms"),
            int(st.session_state.telemed_bw_severity or 0),
        )

    saved = (active_appt or {}).get("screening_summary") or {}
    if saved:
        res_saved = MeasurementResult(
            status=str(saved.get("status", "completed")),
            final_bpm=saved.get("avg_bpm"),
            bpm_min=saved.get("min_bpm"),
            bpm_max=saved.get("max_bpm"),
            confidence_level=str(saved.get("confidence_level", "None")),
            clean_seconds=float(saved.get("clean_duration_s") or 0.0),
            elapsed_seconds=float(saved.get("total_duration_s") or 0.0),
            segments=(),
            summary_text=str(saved.get("summary_text", "")),
        )
        return (
            res_saved,
            float(saved.get("signal_quality_pct") or 0.0),
            str(saved.get("signal_quality_status") or "Poor"),
            saved.get("mean_snr_db"),
            saved.get("breathing_bpm"),
            saved.get("hrv_rmssd_ms"),
            int(saved.get("bandwidth_sim_pct") or 0),
        )

    return None, 0.0, "Poor", None, None, None, int(st.session_state.telemed_bw_severity or 0)


def _render_clinical_assessment_and_exports(
    *,
    storage_path: Path,
    live_db_path: Path,
    active_appt: Optional[Dict[str, Any]],
    appt_id: str,
    role_view: str,
) -> Optional[Dict[str, Any]]:
    """Render Snapshot button (reading shared live telemetry), clinical notes, quick chat, and PDF/CSV exports."""
    shared_live = read_appointment_vitals(live_db_path, appt_id)

    st.markdown("#### Clinical Assessment & Notes")
    if st.button("Take Vital Snapshot", use_container_width=True, key=f"snap_btn_{role_view}_{appt_id}"):
        if active_appt is None:
            st.warning("Book or select an appointment to persist vital snapshots.")
        else:
            if shared_live is not None and (
                shared_live.get("current_bpm") is not None or shared_live.get("average_bpm") is not None
            ):
                snap_bpm = shared_live.get("current_bpm") or shared_live.get("average_bpm")
                snap_sq_pct = float(shared_live.get("signal_quality_pct") or 0.0)
                snap_sq_stat = str(shared_live.get("signal_quality_status") or "Poor")
                snap_snr = shared_live.get("snr_db")
            else:
                res_sess: Optional[MeasurementResult] = st.session_state.telemed_result
                snap_bpm = st.session_state.telemed_live_bpm or (res_sess.final_bpm if res_sess else None)
                snap_sq_pct = float(st.session_state.telemed_live_sq_pct or 0.0)
                snap_sq_stat = str(st.session_state.telemed_live_sq_status or "Poor")
                snap_snr = st.session_state.telemed_live_snr

            updated, err = add_vital_snapshot(
                storage_path,
                appt_id,
                bpm=snap_bpm,
                signal_quality_pct=snap_sq_pct,
                signal_quality_status=snap_sq_stat,
                snr_db=snap_snr,
            )
            if err:
                st.error(err)
            elif updated is not None:
                active_appt = updated
                st.success("Vital snapshot saved to appointment timeline.")

    if active_appt is not None:
        snaps = active_appt.get("snapshots") or []
        if snaps:
            with st.expander(f"Saved Vital Snapshots Timeline ({len(snaps)})", expanded=False):
                for s in reversed(snaps):
                    b_str = f"{s['bpm']:.1f} BPM" if s.get("bpm") is not None else "No valid BPM"
                    st.markdown(
                        f"- `{s['timestamp']}` — **{b_str}** | Quality: **{s['signal_quality_status']} "
                        f"({s['signal_quality_pct']}%)** | `{s['appointment_id']}`"
                    )

        syms_text = ", ".join(active_appt.get("symptoms") or []) or "None reported"
        st.caption(f"**Patient Symptoms:** {syms_text} | **Intake:** {active_appt.get('patient_intake', 'Resting')}")
        with st.form(f"clinical_notes_form_{appt_id}_{role_view}"):
            p_notes_in = st.text_area("Consultation / Patient Notes", value=active_appt.get("patient_notes", ""), height=65)
            d_obs_in = st.text_area("Doctor Observations", value=active_appt.get("doctor_observations", ""), height=65)
            recs_in = st.text_area("Recommendations / Advice", value=active_appt.get("recommendations", ""), height=65)
            if st.form_submit_button("Save Clinical Notes", use_container_width=True):
                updated, err = save_clinical_notes(
                    storage_path,
                    appt_id,
                    doctor_observations=d_obs_in,
                    recommendations=recs_in,
                    patient_notes=p_notes_in,
                )
                if err:
                    st.error(err)
                else:
                    active_appt = updated
                    st.success("Clinical notes saved locally.")

        with st.expander("In-Call Quick Chat (Local Demonstration)", expanded=False):
            st.caption("Local demonstration chat stored per appointment — not connected to external SMS/messaging servers.")
            chat_msgs = active_appt.get("chat_messages") or []
            for msg in chat_msgs[-10:]:
                st.markdown(f"**{html.escape(str(msg['sender_role']))}** (`{msg['timestamp']}`): {html.escape(str(msg['text']))}")
            with st.form(f"chat_form_{appt_id}_{role_view}", clear_on_submit=True):
                sender_role = st.selectbox("Sender Role", ("Patient (Demo)", "Doctor (Demo)"), index=0 if role_view == "Patient View" else 1)
                chat_txt = st.text_input("Message", placeholder="Type demonstration chat note...")
                if st.form_submit_button("Send Demo Message"):
                    _u, err = add_chat_message(storage_path, appt_id, sender_role=sender_role, text=chat_txt)
                    if err:
                        st.error(err)
                    else:
                        st.rerun()

    st.markdown("#### Consultation Report Exports")
    cur_res, sq_pct_exp, sq_stat_exp, snr_exp, br_exp, hrv_exp, bw_exp = _effective_result_for_exports(
        active_appt=active_appt,
        shared_live=shared_live,
        session_result=st.session_state.telemed_result,
    )
    cur_summary = cur_res.summary_text if cur_res else "Screening pending or waiting for patient data."
    cur_csv = build_consultation_csv_text(
        appointment=active_appt,
        result=cur_res,
        signal_quality_pct=sq_pct_exp,
        signal_quality_status=sq_stat_exp,
        mean_snr_db=snr_exp,
        bandwidth_sim_pct=bw_exp,
        breathing_bpm=br_exp,
        hrv_rmssd_ms=hrv_exp,
        consultation_summary=cur_summary,
    )
    cur_pdf, pdf_err = build_consultation_pdf_bytes(
        appointment=active_appt,
        result=cur_res,
        signal_quality_pct=sq_pct_exp,
        signal_quality_status=sq_stat_exp,
        mean_snr_db=snr_exp,
        bandwidth_sim_pct=bw_exp,
        breathing_bpm=br_exp,
        hrv_rmssd_ms=hrv_exp,
        consultation_summary=cur_summary,
    )

    dl1, dl2 = st.columns(2)
    if cur_pdf is not None:
        dl1.download_button(
            "Download Consultation Report (PDF)",
            data=cur_pdf,
            file_name=f"consultation_{appt_id}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key=f"dl_pdf_{role_view}_{appt_id}",
        )
    else:
        dl1.warning(pdf_err or "PDF unavailable — use CSV fallback.")
    dl2.download_button(
        "Download Consultation Data (CSV)",
        data=cur_csv,
        file_name=f"consultation_{appt_id}.csv",
        mime="text/csv",
        use_container_width=True,
        key=f"dl_csv_{role_view}_{appt_id}",
    )
    return active_appt


def _render_doctor_live_consultation_view(
    *,
    storage_path: Path,
    live_db_path: Path,
    active_appt: Optional[Dict[str, Any]],
    appt_id: str,
    doctor_name: str,
    room_id: str,
) -> None:
    """Doctor View: Jitsi video outside polling fragment + live auto-updating Patient Vitals & Waveform."""
    st.info(
        f"**Doctor Live Monitoring Mode** — Viewing appointment **`{appt_id}`**. "
        "Patient vital telemetry, screening status, progress bar, and waveform below synchronize automatically from the patient's browser session every 1.5s."
    )
    _render_jitsi_box(room_id=room_id, display_name=doctor_name, default_cam_muted=False)

    @st.fragment(run_every=1.0)
    def _doctor_live_telemetry_fragment() -> None:
        live = read_appointment_vitals(live_db_path, appt_id)
        d_left, d_right = st.columns([1.5, 1.0], gap="large")

        if live is None:
            with d_left:
                st.markdown("#### Live Patient Screening Stream")
                st.info("**Waiting for Patient to Start Screening.**")
                st.progress(0.0, text="Status: Waiting for Patient")
                fig_empty = build_dark_rppg_waveform_figure(
                    None,
                    None,
                    None,
                    None,
                    empty_message=f"Waiting for Patient to Start Screening.\n({REASON_BACKEND_MISSING})",
                )
                st.pyplot(fig_empty, use_container_width=True)
                plt.close(fig_empty)
            with d_right:
                st.markdown("#### Clinical Vitals & Assessment Panel")
                st.info("**Waiting for Patient to Start Screening.**")
                st.markdown(
                    _render_live_vitals_card_html(
                        curr_bpm=None,
                        avg_bpm=None,
                        min_bpm=None,
                        max_bpm=None,
                        sq_pct=0.0,
                        sq_status="Poor",
                        snr_db=None,
                        measurement_status="Waiting for Patient",
                        last_updated="Waiting for patient session",
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(_render_extra_metrics_html(None, None), unsafe_allow_html=True)
            return

        meas_status = str(live.get("measurement_status") or "Waiting for Patient")
        cam_stat = str(live.get("camera_status") or "Off")
        sq_pct = float(live.get("signal_quality_pct") or 0.0)
        sq_stat = str(live.get("signal_quality_status") or "Poor")
        curr_bpm = live.get("current_bpm")
        avg_bpm = live.get("average_bpm")
        min_bpm = live.get("minimum_bpm")
        max_bpm = live.get("maximum_bpm")
        snr_db = live.get("snr_db")
        br_val = live.get("breathing_bpm")
        hrv_val = live.get("hrv_rmssd_ms")
        prog_ratio = float(live.get("progress_ratio") or 0.0)
        clean_s = float(live.get("clean_seconds") or 0.0)
        rem_s = float(live.get("remaining_seconds") or 0.0)
        updated_at = str(live.get("updated_at") or "")
        method_used = str(live.get("method_used") or "")
        roi_used = str(live.get("roi_used") or "")
        guidance_msg = str(live.get("guidance_message") or "")

        with d_left:
            st.markdown("#### Live Patient Screening Stream")
            face_ok = bool(live.get("face_detected"))
            light_stat = str(live.get("lighting_status") or "Unknown")
            fps_val = live.get("fps")
            fps_txt = f"{fps_val:.1f} FPS" if fps_val is not None else "Measuring..."
            st.markdown(
                _render_patient_screening_panel_html(
                    camera_status=cam_stat,
                    consent_ok=bool(live.get("consent_granted")),
                    face_detected=face_ok,
                    lighting_status=light_stat,
                    sq_pct=sq_pct,
                    sq_status=sq_stat,
                    curr_bpm=curr_bpm,
                    meas_status=meas_status,
                ),
                unsafe_allow_html=True,
            )
            st.caption(f"Patient Camera FPS: **{fps_txt}** | Status Note: {guidance_msg or meas_status}")

            if meas_status == "Waiting for Patient":
                st.info("**Waiting for Patient to Start Screening.**")
            elif meas_status == "Stopped" or cam_stat in ("Stopped", "Off", "Error"):
                st.warning(f"**Patient Camera is Not Active.** ({guidance_msg or cam_stat})")
            elif meas_status == "Signal Unstable":
                st.warning(f"**Signal Unstable:** {guidance_msg or 'Patient movement or face loss detected.'}")
            elif meas_status in ("Completed", "Measurement Completed"):
                st.success(f"**Completed:** Avg {avg_bpm:.1f} BPM (Valid {clean_s:.1f}s)" if avg_bpm is not None else "**Completed**")
            st.progress(
                float(np.clip(prog_ratio, 0.0, 1.0)),
                text=f"Status: {meas_status} | Valid: {clean_s:.1f}s / 30.0s | Remaining: {rem_s:.1f}s",
            )

            empty_wave_msg = (
                "Patient Camera is Not Active."
                if (meas_status == "Stopped" or cam_stat in ("Stopped", "Off", "Error"))
                else (guidance_msg or "Waiting for >= 3.0s of clean facial ROI frames.")
            )
            fig_live = build_dark_rppg_waveform_figure(
                live.get("waveform_timestamps"),
                live.get("waveform_values"),
                method_used or None,
                roi_used or None,
                empty_message=empty_wave_msg,
            )
            st.pyplot(fig_live, use_container_width=True)
            plt.close(fig_live)

        with d_right:
            st.markdown("#### Clinical Vitals & Assessment Panel")
            if meas_status == "Waiting for Patient":
                st.info("**Waiting for Patient to Start Screening.**")
            elif meas_status == "Stopped" or cam_stat in ("Stopped", "Off", "Error"):
                st.warning("**Patient Camera is Not Active.**")
            elif sq_stat == "Poor" and meas_status in ("Calibrating", "Recording", "Signal Unstable"):
                st.warning("**Insufficient Signal Quality – Please Improve Lighting and Hold Still.**")

            st.markdown(
                _render_live_vitals_card_html(
                    curr_bpm=curr_bpm,
                    avg_bpm=avg_bpm,
                    min_bpm=min_bpm,
                    max_bpm=max_bpm,
                    sq_pct=sq_pct,
                    sq_status=sq_stat,
                    snr_db=snr_db,
                    active_method=method_used or None,
                    measurement_status=meas_status,
                    last_updated=updated_at,
                ),
                unsafe_allow_html=True,
            )
            alert = evaluate_bpm_threshold_alert(avg_bpm if avg_bpm is not None else curr_bpm, sq_stat)
            if alert is not None:
                st.warning(f"**{alert[0]}:** {alert[1]}")
            st.markdown(_render_extra_metrics_html(br_val, hrv_val), unsafe_allow_html=True)

    _doctor_live_telemetry_fragment()

    # Interactive forms & downloads outside auto-polling fragment so typing & clicks remain rock-solid
    b_left, b_right = st.columns([1.5, 1.0], gap="large")
    with b_left:
        live_now = read_appointment_vitals(live_db_path, appt_id)
        if live_now is not None and live_now.get("measurement_status") in ("Completed", "Measurement Completed"):
            st.markdown("#### Screening Summary (Patient Session)")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Avg BPM", f"{live_now['average_bpm']:.1f}" if live_now.get("average_bpm") is not None else "N/A")
            m2.metric("Min BPM", f"{live_now['minimum_bpm']:.1f}" if live_now.get("minimum_bpm") is not None else "N/A")
            m3.metric("Max BPM", f"{live_now['maximum_bpm']:.1f}" if live_now.get("maximum_bpm") is not None else "N/A")
            m4.metric("Signal Quality", f"{live_now['signal_quality_pct']:.0f}% ({live_now['signal_quality_status']})")
    with b_right:
        _render_clinical_assessment_and_exports(
            storage_path=storage_path,
            live_db_path=live_db_path,
            active_appt=active_appt,
            appt_id=appt_id,
            role_view="Doctor View",
        )


def _sync_live_metrics_to_state(
    out: PipelineFrameOutput,
    running_bpms: List[float],
    br_live: Optional[float],
    hrv_live: Optional[float],
) -> Tuple[Optional[float], Optional[float], Optional[float], float, str]:
    curr = out.estimate.bpm
    if curr is not None:
        running_bpms.append(float(curr))
    avg_b = float(np.mean(running_bpms)) if running_bpms else None
    min_b = float(np.min(running_bpms)) if running_bpms else None
    max_b = float(np.max(running_bpms)) if running_bpms else None
    sq_pct, sq_status = compute_signal_quality_pct_and_status(out.estimate.snr_db, out.quality.unstable_pct)

    st.session_state.telemed_live_bpm = curr
    st.session_state.telemed_live_avg_bpm = avg_b
    st.session_state.telemed_live_min_bpm = min_b
    st.session_state.telemed_live_max_bpm = max_b
    st.session_state.telemed_live_snr = out.estimate.snr_db
    st.session_state.telemed_live_unstable_pct = out.quality.unstable_pct
    st.session_state.telemed_live_sq_pct = sq_pct
    st.session_state.telemed_live_sq_status = sq_status
    st.session_state.telemed_live_br = br_live
    st.session_state.telemed_live_hrv = hrv_live
    return avg_b, min_b, max_b, sq_pct, sq_status


def _render_tab_book_doctor(storage_path: Path) -> None:
    st.markdown("### Demonstration Doctor Directory")
    st.info(
        "**Demonstration Directory Notice:** Profiles listed below are configurable demonstration clinicians "
        "created for portal workflow testing. They are **not** real physicians and are **not** connected to an active medical practice."
    )

    f_col, _ = st.columns([1.2, 1.8])
    selected_specialty = f_col.selectbox("Filter by Specialty", DOCTOR_SPECIALTIES, key="telemed_doc_specialty_filter")
    doctors = filter_doctors(selected_specialty)

    cols = st.columns(2)
    for idx, doc in enumerate(doctors):
        with cols[idx % 2]:
            avail_cls = _status_badge_class(doc.availability_status)
            langs = ", ".join(doc.languages)
            st.markdown(
                f"""
                <div class="telemed-card">
                  <div style="display:flex;align-items:center;gap:12px;margin-bottom:10px;">
                    <div class="doc-avatar" style="background:{doc.avatar_accent};">{html.escape(doc.avatar_initials)}</div>
                    <div style="flex:1;">
                      <div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;">{html.escape(doc.name)}</div>
                      <div style="font-size:0.84rem;color:#94A3B8;">{html.escape(doc.qualification)}</div>
                    </div>
                    <span class="badge {avail_cls}">{html.escape(doc.availability_status)}</span>
                  </div>
                  <div style="font-size:0.86rem;color:#CBD5E1;line-height:1.55;">
                    <strong>Specialty:</strong> {html.escape(doc.specialty)} &bull; <strong>Experience:</strong> {doc.experience_years} yrs<br/>
                    <strong>Hospital / Clinic:</strong> {html.escape(doc.clinic)}<br/>
                    <strong>Languages:</strong> {html.escape(langs)} &bull; <strong>Fee:</strong> {html.escape(doc.consultation_fee)}<br/>
                    <strong>Next Slot:</strong> {html.escape(doc.next_available_slot)}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("Message Doctor", key=f"msg_{doc.doctor_id}", use_container_width=True):
                st.session_state.telemed_msg_doctor_id = (
                    None if st.session_state.telemed_msg_doctor_id == doc.doctor_id else doc.doctor_id
                )
            if b2.button("Call Clinic", key=f"call_{doc.doctor_id}", use_container_width=True):
                st.session_state.telemed_call_doctor_id = (
                    None if st.session_state.telemed_call_doctor_id == doc.doctor_id else doc.doctor_id
                )
            if b3.button("Email Support", key=f"email_{doc.doctor_id}", use_container_width=True):
                st.session_state.telemed_email_doctor_id = (
                    None if st.session_state.telemed_email_doctor_id == doc.doctor_id else doc.doctor_id
                )
            if b4.button("Select to Book", key=f"sel_{doc.doctor_id}", type="primary", use_container_width=True):
                st.session_state.telemed_selected_doctor_for_booking = doc.doctor_id

            if st.session_state.telemed_msg_doctor_id == doc.doctor_id:
                with st.form(key=f"msg_form_{doc.doctor_id}"):
                    st.caption(f"In-App Local Demonstration Message to {doc.name} (not transmitted externally)")
                    m_sender = st.text_input("Your Name", key=f"ms_{doc.doctor_id}")
                    m_subj = st.text_input("Subject", value="Pre-Consultation Question", key=f"msub_{doc.doctor_id}")
                    m_body = st.text_area("Message", key=f"mbody_{doc.doctor_id}")
                    if st.form_submit_button("Save Local Draft Message"):
                        entry, err = add_doctor_message(
                            storage_path,
                            doc.doctor_id,
                            sender_name=m_sender,
                            subject=m_subj,
                            message_text=m_body,
                        )
                        if err:
                            st.error(err)
                        else:
                            st.info(
                                f"Saved local demonstration inquiry `{entry['message_id']}`. "
                                "Note: No external SMS or messaging gateway is connected."
                            )

            if st.session_state.telemed_call_doctor_id == doc.doctor_id:
                st.info(
                    f"Configured Demonstration Clinic Line: **{doc.clinic_phone}** — "
                    f"[Open Phone Dialer (tel:{doc.clinic_phone})](tel:{doc.clinic_phone}). "
                    "(No live telephony call is placed inside the browser.)"
                )

            if st.session_state.telemed_email_doctor_id == doc.doctor_id:
                st.info(
                    f"Configured Demonstration Support Email: **{doc.support_email}** — "
                    f"[Compose in Mail App](mailto:{doc.support_email}). "
                    "(No remote SMTP server is connected.)"
                )

    st.divider()
    st.markdown("### Book Consultation + rPPG Screening Appointment")

    all_docs = get_demo_doctors()
    doc_labels = {d.doctor_id: f"{d.name} — {d.specialty} ({d.availability_status})" for d in all_docs}
    default_doc_idx = 0
    doc_ids = list(doc_labels.keys())
    if st.session_state.telemed_selected_doctor_for_booking in doc_ids:
        default_doc_idx = doc_ids.index(st.session_state.telemed_selected_doctor_for_booking)

    selected_doc_id = st.selectbox(
        "Select Doctor",
        options=doc_ids,
        index=default_doc_idx,
        format_func=lambda did: doc_labels[did],
        key="telemed_book_doctor_select",
    )
    chosen_doc: Optional[DemoDoctor] = get_doctor_by_id(selected_doc_id)
    slot_options = chosen_doc.available_slots if chosen_doc else ("09:00 AM", "11:00 AM", "03:00 PM")

    with st.form("telemed_booking_form", clear_on_submit=False):
        r1c1, r1c2 = st.columns(2)
        patient_name = r1c1.text_input("Patient Name *", placeholder="e.g. Ananya Sharma")
        patient_id = r1c2.text_input("Patient ID *", placeholder="e.g. PT-2026-104")

        r2c1, r2c2, r2c3 = st.columns(3)
        appt_date = r2c1.date_input("Appointment Date *", value=date.today(), min_value=date.today())
        time_slot = r2c2.selectbox("Available Time Slot *", slot_options)
        consult_type = r2c3.selectbox("Consultation Type *", CONSULTATION_TYPES)

        r3c1, r3c2 = st.columns([1.0, 1.5])
        intake_state = r3c1.radio("Current Patient State (Intake)", PATIENT_INTAKE_STATES, horizontal=True)
        symptoms = r3c2.multiselect("Symptoms Checklist", SYMPTOM_OPTIONS)

        patient_notes = st.text_area(
            "Patient Notes",
            placeholder="Describe relevant context, medications, or reason for remote rPPG screening...",
            height=80,
        )
        submitted = st.form_submit_button("Confirm & Book Appointment", type="primary", use_container_width=True)

        if submitted:
            record, err = create_appointment(
                storage_path,
                patient_name=patient_name,
                patient_id=patient_id,
                doctor_id=selected_doc_id,
                appointment_date=appt_date,
                time_slot=time_slot,
                consultation_type=consult_type,
                patient_intake=intake_state,
                symptoms=symptoms,
                patient_notes=patient_notes,
            )
            if err:
                st.error(err)
            elif record is not None:
                st.session_state.telemed_last_booking_id = record["appointment_id"]
                st.session_state.telemed_active_appointment_id = record["appointment_id"]
                st.session_state.telemed_consult_started_epoch = None
                st.session_state.telemed_call_ended = False
                st.success(
                    f"Appointment Confirmed! **ID:** `{record['appointment_id']}` | "
                    f"**Room:** `{record['room_id']}` | **Doctor:** {record['doctor_name']} | "
                    f"**Date:** {record['appointment_date']} at {record['time_slot']}"
                )

    if st.session_state.telemed_last_booking_id:
        ca, cb = st.columns(2)
        if ca.button("Launch Active Consultation Now", type="primary", use_container_width=True):
            st.session_state.telemed_active_appointment_id = st.session_state.telemed_last_booking_id
            st.session_state.telemed_active_tab = _TAB_NAMES[1]
            st.rerun()
        if cb.button("View in My Appointments", use_container_width=True):
            st.session_state.telemed_active_tab = _TAB_NAMES[2]
            st.rerun()


def _format_duration_clock(seconds: float) -> str:
    sec = max(0, int(seconds))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _render_tab_active_consultation(
    *,
    repo_root: Path,
    storage_path: Path,
    appointments: List[Dict[str, Any]],
    selected_source: Optional[object],
    temp_upload_path: Optional[Path],
    motion_high_thr: float,
    motion_low_thr: float,
    min_seg_snr_db: float,
    max_jump_bpm_per_sec: float,
    draw_overlay_fn: Callable,
    should_refresh_fn: Callable,
) -> None:
    selectable = [a for a in appointments if a.get("status") != "Cancelled"]
    active_appt: Optional[Dict[str, Any]] = None
    if st.session_state.telemed_active_appointment_id:
        for a in appointments:
            if a.get("appointment_id") == st.session_state.telemed_active_appointment_id:
                active_appt = a
                break
    if active_appt is None and selectable:
        active_appt = selectable[-1]
        st.session_state.telemed_active_appointment_id = active_appt["appointment_id"]

    if selectable:
        appt_map = {
            a["appointment_id"]: f"{a['appointment_id']} — {a['patient_name']} with {a['doctor_name']} ({a['status']})"
            for a in reversed(selectable)
        }
        ids = list(appt_map.keys())
        cur_idx = ids.index(active_appt["appointment_id"]) if (active_appt and active_appt["appointment_id"] in ids) else 0
        chosen_id = st.selectbox(
            "Active Appointment Record",
            options=ids,
            index=cur_idx,
            format_func=lambda k: appt_map[k],
            key="telemed_consult_appt_selector",
        )
        if chosen_id != st.session_state.telemed_active_appointment_id:
            st.session_state.telemed_active_appointment_id = chosen_id
            st.session_state.telemed_call_ended = False
            st.session_state.telemed_consult_started_epoch = None
            st.session_state.telemed_result = None
            st.session_state.telemed_pdf = None
            st.session_state.telemed_pdf_error = None
            st.session_state.telemed_csv = None
            st.session_state.telemed_live_bpm = None
            st.session_state.telemed_live_avg_bpm = None
            st.session_state.telemed_live_min_bpm = None
            st.session_state.telemed_live_max_bpm = None
            st.session_state.telemed_live_snr = None
            st.session_state.telemed_live_sq_pct = 0.0
            st.session_state.telemed_live_sq_status = "Poor"
            st.rerun()
    else:
        st.warning(
            "No scheduled appointment found yet. You can run a walk-in demonstration screening below "
            "or book an appointment in **Book & Contact Doctor**."
        )
        if st.button("Go to Book & Contact Doctor", type="primary"):
            st.session_state.telemed_active_tab = _TAB_NAMES[0]
            st.rerun()

    appt_id = active_appt["appointment_id"] if active_appt else "WALKIN-DEMO"
    patient_name = active_appt["patient_name"] if active_appt else "Walk-in Demo Patient"
    patient_id = active_appt["patient_id"] if active_appt else "DEMO-PT"
    doctor_name = active_appt["doctor_name"] if active_appt else "Clinician (Demo)"
    room_id = active_appt["room_id"] if active_appt else "pulse-telemed-walkin"
    appt_status = active_appt.get("status", "Waiting Room Open") if active_appt else "Waiting Room Open"

    if not st.session_state.telemed_call_ended and st.session_state.telemed_consult_started_epoch is None:
        st.session_state.telemed_consult_started_epoch = time.time()

    elapsed_consult_s = (
        time.time() - st.session_state.telemed_consult_started_epoch
        if (st.session_state.telemed_consult_started_epoch and not st.session_state.telemed_call_ended)
        else 0.0
    )

    # A. Consultation Header
    hdr_c1, hdr_c2, hdr_c3 = st.columns([2.2, 1.0, 0.8])
    with hdr_c1:
        status_cls = _status_badge_class("Cancelled" if st.session_state.telemed_call_ended else appt_status)
        call_status_label = "Consultation Ended" if st.session_state.telemed_call_ended else appt_status
        st.markdown(
            f"""
            <div class="telemed-header-card">
              <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-bottom:6px;">
                <span style="font-size:1.08rem;font-weight:800;color:#F8FAFC;">Consultation Room</span>
                <span class="badge {status_cls}">{html.escape(call_status_label)}</span>
                <span class="badge badge-muted">ID: {html.escape(appt_id)}</span>
                <span class="badge badge-muted">Room: {html.escape(room_id)}</span>
              </div>
              <div style="font-size:0.88rem;color:#CBD5E1;">
                <strong>Patient:</strong> {html.escape(patient_name)} ({html.escape(patient_id)}) &nbsp;&bull;&nbsp;
                <strong>Clinician:</strong> {html.escape(doctor_name)} &nbsp;&bull;&nbsp;
                <strong>Duration:</strong> {_format_duration_clock(elapsed_consult_s)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hdr_c2:
        role_view = st.radio(
            "Role View (Demo Toggle)",
            ("Patient View", "Doctor View"),
            index=0 if st.session_state.telemed_view_role == "Patient View" else 1,
            horizontal=True,
            key="telemed_role_toggle",
        )
        st.session_state.telemed_view_role = role_view
        st.caption("Demonstration role view only — not authentication.")
    with hdr_c3:
        if st.button("End Consultation", use_container_width=True):
            st.session_state.running = False
            st.session_state.telemed_preview_active = False
            st.session_state.telemed_call_ended = True
            if active_appt is not None:
                update_appointment_status(storage_path, appt_id, "Completed")
            st.rerun()

    live_db_path = default_live_db_path(repo_root)

    if role_view == "Doctor View":
        _render_doctor_live_consultation_view(
            storage_path=storage_path,
            live_db_path=live_db_path,
            active_appt=active_appt,
            appt_id=appt_id,
            doctor_name=doctor_name,
            room_id=room_id,
        )
        return

    # B. Consent Gate Before Screening (Patient View — persisted per appointment across reruns/tabs)
    consent_map: Dict[str, bool] = st.session_state.telemed_consent_by_appt
    if appt_id not in consent_map:
        existing_live = read_appointment_vitals(live_db_path, appt_id)
        consent_map[appt_id] = bool(existing_live.get("consent_granted")) if existing_live else False

    consent_key = f"telemed_consent_chk_{appt_id}"
    prev_consent = bool(consent_map.get(appt_id, False))
    consent_ok = st.checkbox(
        "I consent to live video consultation and contactless rPPG vital screening.",
        value=prev_consent,
        key=consent_key,
    )
    if consent_ok != prev_consent:
        consent_map[appt_id] = bool(consent_ok)
        update_patient_consent(
            live_db_path,
            appointment_id=appt_id,
            room_id=room_id,
            patient_id=patient_id,
            consent_granted=bool(consent_ok),
        )
    if not consent_ok:
        st.warning("Screening cannot start until consent is checked above.")

    # Split-Screen Dashboard: Left ~60%, Right ~40%
    left_col, right_col = st.columns([1.5, 1.0], gap="large")

    # Right column live placeholders (updated live during screening & rendered cleanly below)
    with right_col:
        st.markdown("#### Clinical Vitals & Assessment Panel")
        vitals_card_ph = st.empty()
        threshold_alert_ph = st.empty()
        extra_metrics_ph = st.empty()

    with left_col:
        st.markdown("#### Two-Way Video Call & Patient Screening Panel")
        _render_jitsi_box(room_id=room_id, display_name=f"{patient_name} (Patient)", default_cam_muted=True)

        # Low-bandwidth simulator slider preserved from original Telemedicine mode
        bw_severity = int(
            st.slider(
                "Low-bandwidth test (0% = full quality, 100% = severe low-res / low-FPS / JPEG compression)",
                min_value=0,
                max_value=100,
                value=int(st.session_state.telemed_bw_severity),
                step=10,
                key="telemed_bw_slider",
            )
        )
        st.session_state.telemed_bw_severity = bw_severity
        sim_w, sim_fps, sim_q = low_bandwidth_params(bw_severity)
        if bw_severity > 0:
            st.info(
                f"Low-bandwidth simulation active: **{sim_w}px width**, **~{sim_fps:.0f} FPS cap**, "
                f"**JPEG quality {sim_q}**. Baseline vs Low-Bandwidth comparison is shown live."
            )

        camera_error_ph = st.empty()
        patient_panel_ph = st.empty()

        # Clear indicator of configured rPPG camera source (independent of Jitsi browser camera)
        if selected_source is None:
            src_desc = "None selected"
        else:
            _sa, _sk = parse_source(selected_source)
            src_desc = "Browser Camera (WebRTC)" if _sk == "browser" else f"{_sk.title()} ({_sa})"
        st.caption(
            f"**Selected rPPG Video Source (Sidebar):** `{src_desc}` — Keep **Mute Jitsi Cam** checked when using one physical webcam, or choose Camo Studio / IP Stream / Video File."
        )

        # Screening action controls
        c_start, c_prev, c_stop = st.columns([1.4, 1.1, 0.8])
        start_clicked = c_start.button(
            "Start Patient Screening",
            type="primary",
            disabled=not consent_ok,
            use_container_width=True,
        )
        preview_clicked = c_prev.button(
            "Local ROI Preview",
            disabled=not consent_ok,
            use_container_width=True,
        )
        stop_clicked = c_stop.button(
            "Stop Screening",
            use_container_width=True,
        )

        if start_clicked:
            if not consent_ok:
                st.error("Consent is required before starting screening.")
            else:
                st.session_state.telemed_result = None
                st.session_state.telemed_pdf = None
                st.session_state.telemed_pdf_error = None
                st.session_state.telemed_csv = None
                st.session_state.telemed_session_id = f"SES-{uuid.uuid4().hex[:8].upper()}"
                st.session_state.telemed_preview_active = False
                st.session_state.telemed_call_ended = False
                st.session_state.running = True
                if active_appt is not None:
                    update_appointment_status(storage_path, appt_id, "In Progress")
                publish_patient_vitals(
                    live_db_path,
                    appointment_id=appt_id,
                    room_id=room_id,
                    patient_id=patient_id,
                    session_id=st.session_state.telemed_session_id,
                    consent_granted=True,
                    camera_status="Initializing",
                    measurement_status="Camera Initializing",
                    guidance_message="Opening camera for 30s screening...",
                )

        if preview_clicked:
            st.session_state.telemed_preview_active = True
            st.session_state.running = True
            publish_patient_vitals(
                live_db_path,
                appointment_id=appt_id,
                room_id=room_id,
                patient_id=patient_id,
                session_id=st.session_state.telemed_session_id or "",
                consent_granted=True,
                camera_status="Initializing",
                measurement_status="Camera Initializing",
                guidance_message="Local ROI alignment preview initializing...",
            )

        if stop_clicked:
            st.session_state.running = False
            st.session_state.telemed_preview_active = False
            res_existing: Optional[MeasurementResult] = st.session_state.telemed_result
            is_done = bool(res_existing is not None and res_existing.status == "completed")
            publish_patient_vitals(
                live_db_path,
                appointment_id=appt_id,
                room_id=room_id,
                patient_id=patient_id,
                session_id=st.session_state.telemed_session_id or "",
                consent_granted=consent_ok,
                camera_status="Completed" if is_done else "Stopped",
                face_detected=False,
                lighting_status="Stopped",
                current_bpm=st.session_state.telemed_live_bpm,
                average_bpm=res_existing.final_bpm if res_existing else st.session_state.telemed_live_avg_bpm,
                minimum_bpm=res_existing.bpm_min if res_existing else st.session_state.telemed_live_min_bpm,
                maximum_bpm=res_existing.bpm_max if res_existing else st.session_state.telemed_live_max_bpm,
                signal_quality_pct=float(st.session_state.telemed_live_sq_pct or 0.0),
                signal_quality_status=str(st.session_state.telemed_live_sq_status or "Poor"),
                snr_db=st.session_state.telemed_live_snr,
                measurement_status="Completed" if is_done else "Stopped",
                progress_ratio=1.0 if is_done else 0.0,
                clean_seconds=res_existing.clean_seconds if res_existing else 0.0,
                remaining_seconds=0.0 if is_done else 30.0,
                guidance_message="Screening stopped by patient.",
            )

        c_ov1, c_ov2 = st.columns(2)
        show_local_overlay = c_ov1.checkbox(
            "Show local webcam feed with facial ROI overlay",
            value=True,
            key="telemed_show_local_roi",
        )
        show_roi_debug = c_ov2.checkbox(
            "Show ROI Debug Rectangles (Forehead & Cheeks)",
            value=True,
            key="telemed_show_roi_debug",
        )
        readiness_ph = st.empty()
        video_ph = st.empty()
        guidance_ph = st.empty()
        prog_ph = st.empty()
        bw_diff_ph = st.empty()
        plot_ph = st.empty()
        with st.expander("Advanced rPPG Diagnostics", expanded=True):
            diag_ph = st.empty()

    # Helper to refresh right-hand telemetry placeholders cleanly
    def _paint_right_live_cards(
        curr_bpm: Optional[float],
        avg_bpm: Optional[float],
        min_bpm: Optional[float],
        max_bpm: Optional[float],
        sq_pct: float,
        sq_status: str,
        snr_db: Optional[float],
        br_val: Optional[float],
        hrv_val: Optional[float],
        method_name: Optional[str] = None,
        measurement_status: str = "Waiting for Patient",
        last_updated: str = "",
    ) -> None:
        vitals_card_ph.markdown(
            _render_live_vitals_card_html(
                curr_bpm=curr_bpm,
                avg_bpm=avg_bpm,
                min_bpm=min_bpm,
                max_bpm=max_bpm,
                sq_pct=sq_pct,
                sq_status=sq_status,
                snr_db=snr_db,
                active_method=method_name,
                measurement_status=measurement_status,
                last_updated=last_updated,
            ),
            unsafe_allow_html=True,
        )
        alert = evaluate_bpm_threshold_alert(avg_bpm if avg_bpm is not None else curr_bpm, sq_status)
        if alert is not None:
            threshold_alert_ph.warning(f"**{alert[0]}:** {alert[1]}")
        else:
            threshold_alert_ph.empty()
        extra_metrics_ph.markdown(_render_extra_metrics_html(br_val, hrv_val), unsafe_allow_html=True)

    # Active capture & rPPG processing using existing VideoSource + RPPGPipeline + MeasurementSession
    if st.session_state.running and consent_ok:
        if selected_source is None:
            camera_error_ph.error("Camera is not capturing frames. Select a valid camera, IP stream, or video file in the sidebar.")
            st.session_state.running = False
            st.session_state.telemed_preview_active = False
        elif parse_source(selected_source)[1] == "browser" and not is_browser_camera_ready(st.session_state)[0]:
            camera_error_ph.warning(is_browser_camera_ready(st.session_state)[1])
            st.session_state.running = False
            st.session_state.telemed_preview_active = False
        else:
            is_preview_only = bool(st.session_state.telemed_preview_active)
            meas = MeasurementSession(
                target_clean_sec=30.0,
                max_total_sec=60.0,
                min_segment_snr_db=min_seg_snr_db,
            )
            if not is_preview_only:
                meas.start()

            last_ui_ts: Optional[float] = None
            last_preview_ts_tm: Optional[float] = None
            last_bw_ts: Optional[float] = None
            last_bw_out: Optional[PipelineFrameOutput] = None
            running_bpms: List[float] = []
            frame_count = 0
            tm_kind = parse_source(selected_source)[1]
            use_threaded = tm_kind in ("camera", "stream")
            bw_pipe: Optional[RPPGPipeline] = None
            if bw_severity > 0:
                bw_pipe = RPPGPipeline(
                    pulse_refresh_sec=1.0,
                    motion_high_threshold=motion_high_thr,
                    motion_low_threshold=motion_low_thr,
                    max_jump_bpm_per_sec=max_jump_bpm_per_sec,
                    landmark_detect_width=480,
                    detect_interval_s=0.25,
                )

            try:
                with open_video_source(
                    selected_source,
                    threaded=use_threaded,
                    webrtc_processor=st.session_state.get("browser_webrtc_processor"),
                ) as src, RPPGPipeline(
                    pulse_refresh_sec=1.0,
                    motion_high_threshold=motion_high_thr,
                    motion_low_threshold=motion_low_thr,
                    max_jump_bpm_per_sec=max_jump_bpm_per_sec,
                    landmark_detect_width=480,
                    detect_interval_s=0.25,
                ) as base_pipe:
                    for ev in iter_pipeline_outputs(
                        src,
                        base_pipe,
                        is_running_fn=lambda: bool(st.session_state.running),
                        sleep_for_file=False,
                    ):
                        pkt = ev.pkt
                        out = ev.out
                        real_fps = ev.real_fps
                        frame_count += 1
                        display_frame = pkt.frame
                        if bw_severity > 0 and bw_pipe is not None:
                            if last_bw_ts is None or (pkt.timestamp - last_bw_ts) >= (1.0 / max(sim_fps, 1.0)):
                                last_bw_ts = pkt.timestamp
                                deg_bgr = simulate_low_bandwidth_frame(pkt.frame, bw_severity)
                                last_bw_out = bw_pipe.process_frame(deg_bgr, pkt.timestamp)
                                display_frame = deg_bgr

                        if show_local_overlay:
                            last_preview_ts_tm = render_live_overlay_frame(
                                video_ph,
                                display_frame,
                                out,
                                fps=real_fps,
                                is_browser=(tm_kind == "browser"),
                                last_preview_ts=last_preview_ts_tm,
                                draw_overlay_fn=draw_overlay_fn,
                                extra_overlay_fn=(draw_debug_roi_rectangles if show_roi_debug else None),
                            )
                        else:
                            video_ph.info("Local video preview hidden. rPPG pipeline continues running silently.")

                        if not is_preview_only:
                            m_state = meas.update(out)
                            if m_state in ("completed", "failed"):
                                res = meas.result
                                assert res is not None
                                ts_c, rgb_c = base_pipe.estimator.buffer.get_clean_frame_arrays("forehead")
                                if ts_c.size < 32:
                                    ts_c, rgb_c = base_pipe.estimator.buffer.get_clean_frame_arrays("left_cheek")
                                br_bpm = estimate_breathing_rate_bpm(ts_c, rgb_c)
                                hrv_ms = compute_hrv_rmssd_ms(out.pulse_wave, fps=30.0)
                                kept_snrs = [s.snr_db for s in res.segments if s.kept]
                                mean_snr = float(np.mean(kept_snrs)) if kept_snrs else out.estimate.snr_db
                                sq_pct, sq_status = compute_signal_quality_pct_and_status(mean_snr, out.quality.unstable_pct)
                                date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                session_id = st.session_state.telemed_session_id or f"SES-{uuid.uuid4().hex[:8].upper()}"

                                append_session_history(
                                    repo_root / "sessions" / "session_history.csv",
                                    mode="Telemedicine",
                                    result=res,
                                    breathing_bpm=br_bpm,
                                    hrv_rmssd_ms=hrv_ms,
                                    mean_snr_db=mean_snr,
                                    method_used=dominant_method_from_result(res),
                                    timestamp=date_str,
                                    session_id=session_id,
                                    appointment_id=appt_id if active_appt else "",
                                    patient_id=patient_id if active_appt else "",
                                    signal_quality_pct=sq_pct,
                                )

                                summary_payload = {
                                    "session_id": session_id,
                                    "recorded_at": date_str,
                                    "status": res.status,
                                    "avg_bpm": res.final_bpm,
                                    "min_bpm": res.bpm_min,
                                    "max_bpm": res.bpm_max,
                                    "signal_quality_pct": sq_pct,
                                    "signal_quality_status": sq_status,
                                    "mean_snr_db": mean_snr,
                                    "clean_duration_s": res.clean_seconds,
                                    "total_duration_s": res.elapsed_seconds,
                                    "bandwidth_sim_pct": bw_severity,
                                    "breathing_bpm": br_bpm,
                                    "hrv_rmssd_ms": hrv_ms,
                                    "method_used": dominant_method_from_result(res),
                                    "confidence_level": res.confidence_level,
                                    "summary_text": res.summary_text,
                                }
                                if active_appt is not None:
                                    updated_appt, _ = save_screening_to_appointment(
                                        storage_path,
                                        appt_id,
                                        summary_payload,
                                        mark_completed=(res.status == "completed"),
                                    )
                                    if updated_appt is not None:
                                        active_appt = updated_appt

                                final_meas_status = (
                                    "Completed" if res.status == "completed" else "Signal Unstable"
                                )
                                publish_patient_vitals(
                                    live_db_path,
                                    appointment_id=appt_id,
                                    room_id=room_id,
                                    patient_id=patient_id,
                                    session_id=session_id,
                                    consent_granted=True,
                                    camera_status="Completed" if res.status == "completed" else "Finished",
                                    face_detected=bool(out.roi_result.face_detected),
                                    lighting_status=str(out.quality.lighting_state),
                                    current_bpm=res.final_bpm,
                                    average_bpm=res.final_bpm,
                                    minimum_bpm=res.bpm_min,
                                    maximum_bpm=res.bpm_max,
                                    signal_quality_pct=sq_pct,
                                    signal_quality_status=sq_status,
                                    snr_db=mean_snr,
                                    measurement_status=final_meas_status,
                                    progress_ratio=float(np.clip(res.clean_seconds / 30.0, 0.0, 1.0)),
                                    clean_seconds=res.clean_seconds,
                                    elapsed_seconds=res.elapsed_seconds,
                                    remaining_seconds=0.0,
                                    fps=real_fps,
                                    method_used=dominant_method_from_result(res),
                                    roi_used=out.pulse_roi or "",
                                    breathing_bpm=br_bpm,
                                    hrv_rmssd_ms=hrv_ms,
                                    waveform_timestamps=out.pulse_timestamps,
                                    waveform_values=out.pulse_wave,
                                    guidance_message=res.summary_text,
                                    updated_at=date_str,
                                )

                                st.session_state.telemed_result = res
                                st.session_state.telemed_breathing = br_bpm
                                st.session_state.telemed_hrv = hrv_ms
                                st.session_state.telemed_snr = mean_snr
                                st.session_state.telemed_live_avg_bpm = res.final_bpm
                                st.session_state.telemed_live_min_bpm = res.bpm_min
                                st.session_state.telemed_live_max_bpm = res.bpm_max
                                st.session_state.telemed_live_sq_pct = sq_pct
                                st.session_state.telemed_live_sq_status = sq_status
                                st.session_state.telemed_date = date_str

                                pdf_bytes, pdf_err = build_consultation_pdf_bytes(
                                    appointment=active_appt,
                                    result=res,
                                    signal_quality_pct=sq_pct,
                                    signal_quality_status=sq_status,
                                    mean_snr_db=mean_snr,
                                    bandwidth_sim_pct=bw_severity,
                                    breathing_bpm=br_bpm,
                                    hrv_rmssd_ms=hrv_ms,
                                    consultation_summary=res.summary_text,
                                )
                                st.session_state.telemed_pdf = pdf_bytes
                                st.session_state.telemed_pdf_error = pdf_err
                                st.session_state.telemed_csv = build_consultation_csv_text(
                                    appointment=active_appt,
                                    result=res,
                                    signal_quality_pct=sq_pct,
                                    signal_quality_status=sq_status,
                                    mean_snr_db=mean_snr,
                                    bandwidth_sim_pct=bw_severity,
                                    breathing_bpm=br_bpm,
                                    hrv_rmssd_ms=hrv_ms,
                                    consultation_summary=res.summary_text,
                                )
                                st.session_state.running = False
                                st.rerun()

                        if should_refresh_fn(pkt.timestamp, last_ui_ts, 1.0):
                            last_ui_ts = pkt.timestamp
                            readiness = evaluate_readiness(out, real_fps)
                            readiness_ph.markdown(_render_readiness_html(readiness), unsafe_allow_html=True)

                            if out.quality.frame_unstable:
                                guidance_ph.warning("**Please hold still.** Motion exceeds Unstable Threshold — noisy frames are excluded.")
                            elif not out.roi_result.face_detected:
                                guidance_ph.error("**Face not detected.** Look straight at the camera in even lighting.")
                            else:
                                guidance_ph.success(f"**Signal Status:** {out.guidance.message}")

                            ts_c, rgb_c = base_pipe.estimator.buffer.get_clean_frame_arrays("forehead")
                            br_live = estimate_breathing_rate_bpm(ts_c, rgb_c)
                            hrv_live = compute_hrv_rmssd_ms(out.pulse_wave, fps=30.0)
                            avg_b, min_b, max_b, sq_pct, sq_status = _sync_live_metrics_to_state(
                                out, running_bpms, br_live, hrv_live
                            )
                            m_state_cur = "settling" if is_preview_only else meas.state
                            clean_s_cur = 0.0 if is_preview_only else float(meas.clean_seconds)
                            elapsed_s_cur = 0.0 if is_preview_only else float(meas.elapsed_seconds)
                            rem_s_cur = 30.0 if is_preview_only else float(max(0.0, meas.target_clean_sec - meas.clean_seconds))
                            prog_r_cur = 0.0 if is_preview_only else float(np.clip(meas.clean_seconds / meas.target_clean_sec, 0.0, 1.0))
                            live_meas_status = classify_measurement_status(out, m_state_cur, clean_s_cur, is_preview_only)
                            now_stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            light_label = readiness["lighting"][0]

                            patient_panel_ph.markdown(
                                _render_patient_screening_panel_html(
                                    camera_status="Active",
                                    consent_ok=consent_ok,
                                    face_detected=out.roi_result.face_detected,
                                    lighting_status=light_label,
                                    sq_pct=sq_pct,
                                    sq_status=sq_status,
                                    curr_bpm=out.estimate.bpm,
                                    meas_status=live_meas_status,
                                ),
                                unsafe_allow_html=True,
                            )

                            diag = collect_rppg_diagnostics(
                                src=src,
                                selected_source=selected_source,
                                pipeline=base_pipe,
                                out=out,
                                frame_shape=pkt.frame.shape[:2],
                                real_fps=real_fps,
                                captured_frames=frame_count,
                                avg_bpm=avg_b,
                                sq_pct=sq_pct,
                                sq_status=sq_status,
                            )
                            diag_reason = str(diag["heart_rate"]["reason"])
                            diag_ph.markdown(render_diagnostics_html(diag), unsafe_allow_html=True)

                            publish_patient_vitals(
                                live_db_path,
                                appointment_id=appt_id,
                                room_id=room_id,
                                patient_id=patient_id,
                                session_id=st.session_state.telemed_session_id or "",
                                consent_granted=consent_ok,
                                camera_status="Active",
                                face_detected=bool(out.roi_result.face_detected),
                                lighting_status=light_label,
                                current_bpm=out.estimate.bpm,
                                average_bpm=avg_b,
                                minimum_bpm=min_b,
                                maximum_bpm=max_b,
                                signal_quality_pct=sq_pct,
                                signal_quality_status=sq_status,
                                snr_db=out.estimate.snr_db,
                                measurement_status=live_meas_status,
                                progress_ratio=prog_r_cur,
                                clean_seconds=clean_s_cur,
                                elapsed_seconds=elapsed_s_cur,
                                remaining_seconds=rem_s_cur,
                                fps=real_fps,
                                method_used=out.estimate.method or out.pulse_method or "",
                                roi_used=out.pulse_roi or "",
                                breathing_bpm=br_live,
                                hrv_rmssd_ms=hrv_live,
                                waveform_timestamps=out.pulse_timestamps,
                                waveform_values=out.pulse_wave,
                                guidance_message=diag_reason if out.estimate.bpm is None else out.guidance.message,
                                updated_at=now_stamp,
                            )

                            _paint_right_live_cards(
                                curr_bpm=out.estimate.bpm,
                                avg_bpm=avg_b,
                                min_bpm=min_b,
                                max_bpm=max_b,
                                sq_pct=sq_pct,
                                sq_status=sq_status,
                                snr_db=out.estimate.snr_db,
                                br_val=br_live,
                                hrv_val=hrv_live,
                                method_name=out.estimate.method,
                                measurement_status=live_meas_status,
                                last_updated=now_stamp,
                            )

                            if is_preview_only:
                                prog_ph.info("Local ROI Preview active. Click **Start 30-Second Screening** when ready.")
                            else:
                                stage_label = (
                                    "PHASE 1 (0–5s): Signal Calibration"
                                    if (m_state == "settling" or meas.clean_seconds < 5.0)
                                    else "PHASE 2 (5–30s): Recording Vital Signals"
                                )
                                pause_note = " — Paused (Please hold still)" if meas.paused else ""
                                prog_ph.progress(
                                    prog_r_cur,
                                    text=f"{stage_label}{pause_note} | Valid: {clean_s_cur:.1f}s / 30.0s | Remaining: {rem_s_cur:.1f}s",
                                )

                            if bw_severity > 0 and last_bw_out is not None:
                                b_bpm = out.estimate.bpm
                                d_bpm = last_bw_out.estimate.bpm
                                if b_bpm is not None and d_bpm is not None:
                                    bw_diff_ph.warning(
                                        f"Bandwidth Impact: Baseline **{b_bpm:.1f} BPM** vs. Low-BW **{d_bpm:.1f} BPM** "
                                        f"(Δ = **{d_bpm - b_bpm:+.1f} BPM**)"
                                    )
                                else:
                                    bw_diff_ph.caption("Low-bandwidth comparison collecting clean frames...")
                            else:
                                bw_diff_ph.empty()

                            fig = build_dark_rppg_waveform_figure(
                                out.pulse_timestamps,
                                out.pulse_wave,
                                out.pulse_method,
                                out.pulse_roi,
                                empty_message=diag_reason,
                            )
                            plot_ph.pyplot(fig, use_container_width=True)
                            plt.close(fig)

                        if src.source_kind == "file":
                            time.sleep(min(0.04, 0.5 / (src.effective_fps or 25.0)))

                    if frame_count == 0 and st.session_state.running:
                        raise RuntimeError(
                            "Camera is not capturing frames. Opened source returned 0 frames — if Jitsi browser video is using your webcam, mute/disable the Jitsi camera or select Camo Studio / IP Stream / Video File in the sidebar."
                        )
            except Exception as exc:
                err_msg = f"{REASON_CAMERA_NOT_CAPTURING} ({exc})"
                camera_error_ph.error(f"{err_msg} Verify camera permissions or choose another camera / Camo Studio / Video File in the sidebar.")
                diag_err = collect_rppg_diagnostics(
                    src=None,
                    selected_source=selected_source,
                    pipeline=None,
                    out=None,
                    frame_shape=(0, 0),
                    real_fps=None,
                    captured_frames=frame_count,
                    avg_bpm=None,
                    sq_pct=0.0,
                    sq_status="Poor",
                )
                diag_ph.markdown(render_diagnostics_html(diag_err), unsafe_allow_html=True)
                publish_patient_vitals(
                    live_db_path,
                    appointment_id=appt_id,
                    room_id=room_id,
                    patient_id=patient_id,
                    consent_granted=consent_ok,
                    camera_status="Error",
                    measurement_status="Stopped",
                    guidance_message=err_msg,
                )
            finally:
                if bw_pipe is not None:
                    bw_pipe.close()
                st.session_state.running = False
                st.session_state.telemed_preview_active = False
                if temp_upload_path is not None and temp_upload_path.exists():
                    temp_upload_path.unlink(missing_ok=True)
    else:
        idle_diag = collect_rppg_diagnostics(
            src=None,
            selected_source=selected_source,
            pipeline=None,
            out=None,
            frame_shape=(0, 0),
            real_fps=None,
            captured_frames=0,
            avg_bpm=st.session_state.telemed_live_avg_bpm,
            sq_pct=float(st.session_state.telemed_live_sq_pct or 0.0),
            sq_status=str(st.session_state.telemed_live_sq_status or "Poor"),
        )
        diag_ph.markdown(render_diagnostics_html(idle_diag), unsafe_allow_html=True)
        # Static / post-screening display without fake camera numbers
        res_done: Optional[MeasurementResult] = st.session_state.telemed_result
        idle_meas_status = (
            "Completed"
            if (res_done is not None and res_done.status == "completed")
            else ("Signal Unstable" if (res_done is not None and res_done.status == "failed") else "Waiting for Patient")
        )
        patient_panel_ph.markdown(
            _render_patient_screening_panel_html(
                camera_status="Off" if res_done is None else "Completed",
                consent_ok=consent_ok,
                face_detected=False,
                lighting_status="Standby",
                sq_pct=float(st.session_state.telemed_live_sq_pct or 0.0),
                sq_status=str(st.session_state.telemed_live_sq_status or "Poor"),
                curr_bpm=(res_done.final_bpm if res_done else st.session_state.telemed_live_bpm),
                meas_status=idle_meas_status,
            ),
            unsafe_allow_html=True,
        )
        readiness_ph.markdown(_render_readiness_html(evaluate_readiness(None, None)), unsafe_allow_html=True)
        video_ph.info(
            "Consent to screening above and click **Start Patient Screening** (or **Local ROI Preview**) "
            "to stream live contactless rPPG vitals to the clinician dashboard."
        )
        if res_done is not None:
            _paint_right_live_cards(
                curr_bpm=res_done.final_bpm,
                avg_bpm=res_done.final_bpm,
                min_bpm=res_done.bpm_min,
                max_bpm=res_done.bpm_max,
                sq_pct=float(st.session_state.telemed_live_sq_pct or 0.0),
                sq_status=str(st.session_state.telemed_live_sq_status or "Poor"),
                snr_db=st.session_state.telemed_snr,
                br_val=st.session_state.telemed_breathing,
                hrv_val=st.session_state.telemed_hrv,
                method_name=dominant_method_from_result(res_done),
                measurement_status=idle_meas_status,
                last_updated=str(st.session_state.telemed_date or ""),
            )
        else:
            _paint_right_live_cards(
                curr_bpm=st.session_state.telemed_live_bpm,
                avg_bpm=st.session_state.telemed_live_avg_bpm,
                min_bpm=st.session_state.telemed_live_min_bpm,
                max_bpm=st.session_state.telemed_live_max_bpm,
                sq_pct=float(st.session_state.telemed_live_sq_pct or 0.0),
                sq_status=str(st.session_state.telemed_live_sq_status or "Poor"),
                snr_db=st.session_state.telemed_live_snr,
                br_val=st.session_state.telemed_live_br,
                hrv_val=st.session_state.telemed_live_hrv,
                measurement_status="Waiting for Patient",
            )

    # Screening Completion Summary Card (Left column bottom)
    res: Optional[MeasurementResult] = st.session_state.telemed_result
    with left_col:
        if res is not None:
            st.markdown("#### Screening Result Summary")
            if res.status == "failed" or res.final_bpm is None:
                st.error(
                    f"**Measurement Insufficient / Unreliable:** {res.summary_text} "
                    f"(Valid signal: {res.clean_seconds:.1f}s / Total: {res.elapsed_seconds:.1f}s)"
                )
            elif res.confidence_level == "Low":
                st.warning(f"Completed with **Low Confidence**: {res.summary_text}. Consider repeating in steadier lighting.")
            else:
                st.success(f"Completed ({res.confidence_level} Confidence): **{res.summary_text}**")

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Avg BPM", f"{res.final_bpm:.1f}" if res.final_bpm is not None else "N/A")
            m2.metric("Min BPM", f"{res.bpm_min:.1f}" if res.bpm_min is not None else "N/A")
            m3.metric("Max BPM", f"{res.bpm_max:.1f}" if res.bpm_max is not None else "N/A")
            m4.metric("Quality Index", f"{st.session_state.telemed_live_sq_pct:.0f}% ({st.session_state.telemed_live_sq_status})")
            m5.metric("Valid Duration", f"{res.clean_seconds:.1f}s")
            m6.metric("Total Duration", f"{res.elapsed_seconds:.1f}s")

    # Right column clinical notes, vital snapshots, quick chat, and PDF/CSV downloads
    with right_col:
        _render_clinical_assessment_and_exports(
            storage_path=storage_path,
            live_db_path=live_db_path,
            active_appt=active_appt,
            appt_id=appt_id,
            role_view=role_view,
        )


def _render_appointment_card(
    appt: Dict[str, Any],
    *,
    storage_path: Path,
    group_key: str,
) -> None:
    aid = str(appt["appointment_id"])
    status = str(appt.get("status", "Confirmed"))
    cls = _status_badge_class(status)
    st.markdown(
        f"""
        <div class="telemed-card">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
            <div>
              <strong style="color:#F8FAFC;font-size:1.0rem;">{html.escape(str(appt.get('doctor_name', 'Doctor')))}</strong>
              <span style="color:#94A3B8;font-size:0.86rem;"> ({html.escape(str(appt.get('specialty', '')))})</span>
            </div>
            <span class="badge {cls}">{html.escape(status)}</span>
          </div>
          <div style="margin-top:8px;font-size:0.86rem;color:#CBD5E1;line-height:1.55;">
            <strong>Appointment ID:</strong> <code>{html.escape(aid)}</code> &bull;
            <strong>Patient:</strong> {html.escape(str(appt.get('patient_name', '')))} ({html.escape(str(appt.get('patient_id', '')))})<br/>
            <strong>Schedule:</strong> {html.escape(str(appt.get('appointment_date', '')))} at {html.escape(str(appt.get('time_slot', '')))} &bull;
            <strong>Type:</strong> {html.escape(str(appt.get('consultation_type', '')))} &bull;
            <strong>Room:</strong> <code>{html.escape(str(appt.get('room_id', '')))}</code>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if group_key == "upcoming":
        a1, a2, a3 = st.columns(3)
        if a1.button("Join Video Call", key=f"join_{aid}", type="primary", use_container_width=True):
            update_appointment_status(storage_path, aid, "Waiting Room Open")
            st.session_state.telemed_active_appointment_id = aid
            st.session_state.telemed_call_ended = False
            st.session_state.telemed_consult_started_epoch = None
            st.session_state.telemed_active_tab = _TAB_NAMES[1]
            st.rerun()
        if a2.button("Reschedule", key=f"resched_btn_{aid}", use_container_width=True):
            st.session_state.telemed_reschedule_id = (
                None if st.session_state.telemed_reschedule_id == aid else aid
            )
        if a3.button("Cancel Appointment", key=f"cancel_{aid}", use_container_width=True):
            _, err = cancel_appointment(storage_path, aid, reason="Cancelled by user from My Appointments")
            if err:
                st.error(err)
            else:
                st.info(f"Appointment `{aid}` marked Cancelled (history preserved).")
                st.rerun()

        if st.session_state.telemed_reschedule_id == aid:
            doc = get_doctor_by_id(str(appt.get("doctor_id", "")))
            slots = doc.available_slots if doc else ("09:00 AM", "11:00 AM", "03:00 PM")
            with st.form(f"resched_form_{aid}"):
                rc1, rc2 = st.columns(2)
                new_d = rc1.date_input("New Date", value=date.today(), min_value=date.today(), key=f"rd_{aid}")
                new_s = rc2.selectbox("New Slot", slots, key=f"rs_{aid}")
                if st.form_submit_button("Confirm Reschedule"):
                    _, err = reschedule_appointment(storage_path, aid, new_d, new_s)
                    if err:
                        st.error(err)
                    else:
                        st.session_state.telemed_reschedule_id = None
                        st.success(f"Rescheduled `{aid}` to {new_d.isoformat()} at {new_s}.")
                        st.rerun()

    elif group_key == "completed":
        summary = appt.get("screening_summary") or {}
        if summary:
            st.caption(
                f"Recorded Screening: **Avg {summary.get('avg_bpm') or 'N/A'} BPM** "
                f"(Range {summary.get('min_bpm') or 'N/A'}–{summary.get('max_bpm') or 'N/A'}) | "
                f"Quality: **{summary.get('signal_quality_status', 'N/A')}**"
            )
        # Reconstruct MeasurementResult lightly if completed summary exists for export
        res_stub: Optional[MeasurementResult] = None
        if summary:
            res_stub = MeasurementResult(
                status=str(summary.get("status", "completed")),
                final_bpm=summary.get("avg_bpm"),
                bpm_min=summary.get("min_bpm"),
                bpm_max=summary.get("max_bpm"),
                confidence_level=str(summary.get("confidence_level", "None")),
                clean_seconds=float(summary.get("clean_duration_s") or 0.0),
                elapsed_seconds=float(summary.get("total_duration_s") or 0.0),
                segments=(),
                summary_text=str(summary.get("summary_text", "")),
            )
        pdf_b, _ = build_consultation_pdf_bytes(
            appointment=appt,
            result=res_stub,
            signal_quality_pct=summary.get("signal_quality_pct"),
            signal_quality_status=str(summary.get("signal_quality_status", "N/A")),
            mean_snr_db=summary.get("mean_snr_db"),
            bandwidth_sim_pct=int(summary.get("bandwidth_sim_pct") or 0),
            breathing_bpm=summary.get("breathing_bpm"),
            hrv_rmssd_ms=summary.get("hrv_rmssd_ms"),
            consultation_summary=str(summary.get("summary_text", "Completed consultation")),
        )
        csv_s = build_consultation_csv_text(
            appointment=appt,
            result=res_stub,
            signal_quality_pct=summary.get("signal_quality_pct"),
            signal_quality_status=str(summary.get("signal_quality_status", "N/A")),
            mean_snr_db=summary.get("mean_snr_db"),
            bandwidth_sim_pct=int(summary.get("bandwidth_sim_pct") or 0),
            breathing_bpm=summary.get("breathing_bpm"),
            hrv_rmssd_ms=summary.get("hrv_rmssd_ms"),
            consultation_summary=str(summary.get("summary_text", "Completed consultation")),
        )
        d1, d2, d3 = st.columns(3)
        if pdf_b is not None:
            d1.download_button(
                "Download Consultation Summary (PDF)",
                data=pdf_b,
                file_name=f"summary_{aid}.pdf",
                mime="application/pdf",
                key=f"sum_pdf_{aid}",
                use_container_width=True,
            )
        d2.download_button(
            "Download Summary (CSV)",
            data=csv_s,
            file_name=f"summary_{aid}.csv",
            mime="text/csv",
            key=f"sum_csv_{aid}",
            use_container_width=True,
        )
        if d3.button("Open Room Record", key=f"reopen_{aid}", use_container_width=True):
            st.session_state.telemed_active_appointment_id = aid
            st.session_state.telemed_active_tab = _TAB_NAMES[1]
            st.rerun()


def _render_tab_my_appointments(storage_path: Path, appointments: List[Dict[str, Any]]) -> None:
    st.markdown("### My Appointments")
    grouped = split_appointments_by_group(appointments)

    s1, s2, s3 = st.tabs(
        [
            f"Upcoming Appointments ({len(grouped['upcoming'])})",
            f"Completed Appointments ({len(grouped['completed'])})",
            f"Cancelled Appointments ({len(grouped['cancelled'])})",
        ]
    )
    with s1:
        if not grouped["upcoming"]:
            st.info("No upcoming appointments. Book one in **Book & Contact Doctor**.")
        for appt in grouped["upcoming"]:
            _render_appointment_card(appt, storage_path=storage_path, group_key="upcoming")
    with s2:
        if not grouped["completed"]:
            st.info("No completed consultations yet.")
        for appt in grouped["completed"]:
            _render_appointment_card(appt, storage_path=storage_path, group_key="completed")
    with s3:
        if not grouped["cancelled"]:
            st.info("No cancelled appointments.")
        for appt in grouped["cancelled"]:
            _render_appointment_card(appt, storage_path=storage_path, group_key="cancelled")


def render_telemedicine_portal(
    *,
    repo_root: Path,
    selected_source: Optional[object],
    temp_upload_path: Optional[Path],
    motion_high_thr: float,
    motion_low_thr: float,
    min_seg_snr_db: float,
    max_jump_bpm_per_sec: float,
    draw_overlay_fn: Callable,
    render_bpm_fn: Callable,
    render_guidance_fn: Callable,
    build_pulse_fn: Callable,
    should_refresh_fn: Callable,
) -> None:
    """Render the upgraded 3-tab Telemedicine & Contactless Vital Screening Portal."""
    _init_telemed_state()
    st.markdown(_TELEMED_CSS, unsafe_allow_html=True)

    st.subheader("Telemedicine & Contactless Vital Screening Portal")
    st.markdown(
        f'<div class="telemed-banner"><strong>{html.escape(TELEMED_CONSOLIDATED_DISCLAIMER)}</strong></div>',
        unsafe_allow_html=True,
    )

    storage_path = default_appointments_path(repo_root)
    appointments, load_warn = load_appointments(storage_path)
    if load_warn:
        st.warning(load_warn)

    # Interactive 3-tab selector supporting 1-click programmatic transitions from Booking / My Appointments
    t_cols = st.columns(3)
    for idx, tab_label in enumerate(_TAB_NAMES):
        is_active = st.session_state.telemed_active_tab == tab_label
        btn_type = "primary" if is_active else "secondary"
        label_with_num = f"{idx + 1}. {tab_label}"
        if t_cols[idx].button(label_with_num, type=btn_type, use_container_width=True, key=f"telemed_nav_tab_{idx}"):
            if not is_active:
                st.session_state.running = False
                st.session_state.telemed_preview_active = False
                st.session_state.telemed_active_tab = tab_label
                st.rerun()

    st.divider()

    active_tab = st.session_state.telemed_active_tab
    if active_tab == _TAB_NAMES[0]:
        _render_tab_book_doctor(storage_path)
    elif active_tab == _TAB_NAMES[1]:
        _render_tab_active_consultation(
            repo_root=repo_root,
            storage_path=storage_path,
            appointments=appointments,
            selected_source=selected_source,
            temp_upload_path=temp_upload_path,
            motion_high_thr=motion_high_thr,
            motion_low_thr=motion_low_thr,
            min_seg_snr_db=min_seg_snr_db,
            max_jump_bpm_per_sec=max_jump_bpm_per_sec,
            draw_overlay_fn=draw_overlay_fn,
            should_refresh_fn=should_refresh_fn,
        )
    else:
        _render_tab_my_appointments(storage_path, appointments)
