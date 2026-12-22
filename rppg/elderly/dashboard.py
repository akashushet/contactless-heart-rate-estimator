"""Phase 1–3 UI Dashboard for Passive Elderly Wellness & Safety Monitoring.

Features:
- Informed consent gate + Required Disclaimer + obvious Active Monitoring banner
- Phase 2 Camera Source Configuration: Built-in/USB Webcams & IP/RTSP cameras with
  connection validation, protected credential storage, Connect/Disconnect/Reconnect,
  and non-blocking background thread capture (`BackgroundCameraManager`).
- Phase 3 Autonomous Zero-Touch Check-In Scheduler (`PassiveMonitoringScheduler`):
  runs independently of UI reruns/page navigation, checks person/distance/lighting/motion
  suitability before starting a 30s clean rPPG check-in, logs valid or missed attempts,
  and automatically schedules the next check-in or retry.
- A. Monitoring Overview (all 9 live telemetry fields + exact standardized status labels)
- B. Live Camera Preview (video, face bbox, ROI status, connection, lighting, motion, guidance)
- C. Wellness Timeline (real stored data cards & daily resting trend chart only)
"""

from __future__ import annotations

import html
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import cv2
import matplotlib.pyplot as plt
import streamlit as st

from rppg.camera import parse_source
from rppg.elderly.camera_manager import (
    CAMERA_TYPE_RTSP,
    CAMERA_TYPE_WEBCAM,
    BackgroundCameraManager,
    CameraStatusSnapshot,
    build_rtsp_source_and_label,
    detect_available_webcams_safe,
    get_camera_manager,
    load_protected_camera_config,
    mask_rtsp_credentials,
    save_protected_camera_config,
    validate_camera_source,
)
from rppg.elderly.camera_quality import (
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    CONFIDENCE_MEDIUM,
    DIGITAL_ZOOM_DISCLAIMER,
    RESOLUTION_CONFIDENCE_DISCLAIMER,
)
from rppg.elderly.caregiver_settings import (
    RELATIONSHIPS,
    AlertConfiguration,
    ElderlyPersonProfile,
    apply_alert_config_to_scheduler,
    delete_caregiver_contact,
    list_caregiver_contacts,
    load_alert_configuration,
    load_person_profile,
    mask_chat_id,
    mask_email,
    mask_phone,
    save_alert_configuration,
    save_person_profile,
    upsert_caregiver_contact,
)
from rppg.elderly.fall_detector import FALL_ALERT_MESSAGE, FALL_DETECTION_DISCLAIMER
from rppg.elderly.inactivity_monitor import INACTIVITY_ALERT_MESSAGE
from rppg.elderly.incident_manager import (
    CATEGORY_FALL,
    CATEGORY_HIGH_HR,
    CATEGORY_INACTIVITY,
    CATEGORY_LOW_HR,
    EMERGENCY_CALL_RESTRICTION_NOTE,
    INCIDENT_CATEGORIES,
    INCIDENT_STATUSES,
    compute_incident_summary,
    export_incidents_csv,
    filter_incidents,
    format_incidents_for_display,
    load_formatted_incidents,
    normalize_incident_category,
    transition_incident_status,
)
from rppg.elderly.monitoring_scheduler import (
    PassiveMonitoringScheduler,
    SchedulerViewSnapshot,
    get_monitoring_scheduler,
)
from rppg.elderly.notifier import (
    SNAPSHOT_PRIVACY_WARNING,
    get_notifier_demo_mode,
    list_recent_dispatches,
    load_env_credentials,
    set_notifier_demo_mode,
)
from rppg.elderly.posture_monitor import STATE_ACTIVE, STATE_POSSIBLE_FALL
from rppg.elderly.privacy_security import (
    SUPERVISION_LIMITATION_NOTICE,
    delete_all_monitoring_data,
    get_data_inventory_summary,
    get_monitoring_paused,
    get_retention_days,
    purge_expired_records,
    run_privacy_security_audit,
    set_retention_days,
)
from rppg.elderly.service import (
    MONITORING_HOST_REQUIREMENT_NOTE,
    enqueue_service_command,
    is_external_service_active,
    read_runtime_heartbeat,
)
from rppg.elderly.storage import (
    default_elderly_db_path,
    get_consent_state,
    list_active_incidents,
    load_measurements_window,
    load_overview_metrics,
    set_consent_state,
    update_incident_status,
)
from rppg.elderly.wellness_trends import (
    BASELINE_DISCLAIMER,
    HRV_RESTRICTION_NOTE,
    RESPIRATORY_DISCLAIMER,
    RESPIRATORY_EXPERIMENTAL_LABEL,
    SCREENING_THRESHOLD_NOTICE,
    SPO2_RESTRICTION_NOTE,
    BaselineConfig,
    RestingHRAlertConfig,
    build_baseline_trend_figure,
    evaluate_personal_baseline_and_drift,
)
from rppg.estimator import PipelineFrameOutput
from rppg.modes import snr_db_to_bar_ratio

ELDERLY_REQUIRED_DISCLAIMER = (
    "Camera-based monitoring is an experimental wellness and safety aid, not a medical device. "
    "Heart-rate estimates may be inaccurate. Fall and inactivity detection may produce false alerts "
    "or miss events. Do not rely on this system as a substitute for medical equipment, emergency services "
    "or physical supervision."
)

MONITORING_STATUS_LABELS = (
    "Monitoring Active",
    "Waiting for Person",
    "Face Detected",
    "Checking Signal Quality",
    "Measuring Heart Rate",
    "Measurement Successful",
    "Measurement Unavailable",
    "Camera Disconnected",
)


def derive_monitoring_status(
    *,
    camera_connected: bool,
    monitoring_active: bool,
    out: Optional[PipelineFrameOutput] = None,
    has_recent_valid_bpm: bool = False,
    scheduler_phase: Optional[str] = None,
    suspension_reason: Optional[str] = None,
    last_completed_status: Optional[str] = None,
) -> str:
    """Map real capture, scheduler, and pipeline state onto standardized status labels."""
    if monitoring_active and not camera_connected:
        return "Camera Disconnected"
    if not monitoring_active:
        return "Measurement Successful" if has_recent_valid_bpm else "Waiting for Person"
    if scheduler_phase == "MEASURING":
        if suspension_reason:
            return "Measurement Unavailable"
        return "Measuring Heart Rate"
    if scheduler_phase == "CHECK_IN_DUE":
        if suspension_reason:
            return "Measurement Unavailable"
        if out is not None and out.roi_result.face_detected:
            return "Checking Signal Quality"
        return "Waiting for Person"
    if scheduler_phase == "IDLE_WAITING":
        if out is not None and out.roi_result.face_detected:
            return "Face Detected"
        if last_completed_status == "Measurement Successful" and has_recent_valid_bpm:
            return "Measurement Successful"
        return "Monitoring Active"
    if out is None:
        return "Monitoring Active"
    if not out.roi_result.face_detected:
        return "Waiting for Person"
    if out.guidance.show_bpm and out.estimate.bpm is not None:
        return "Measuring Heart Rate"
    if not out.quality.lighting_usable or out.quality.frame_unstable:
        return "Measurement Unavailable"
    if out.guidance.state in ("collecting", "dim_light", "warmup"):
        return "Checking Signal Quality"
    return "Face Detected"


def format_camera_source_label(selected_source: Optional[object]) -> str:
    """Format camera label safely without ever exposing passwords/credentials."""
    if selected_source is None:
        return "None selected"
    arg, kind = parse_source(selected_source)
    if kind == "browser":
        return "Browser Camera (WebRTC — separate from Elderly background service)"
    if kind == "camera":
        return f"Webcam Index {arg}"
    if kind == "file":
        return f"Video File ({Path(str(arg)).name})"
    return mask_rtsp_credentials(str(arg))


def format_distance_face_guidance(out: Optional[PipelineFrameOutput]) -> str:
    """Return actionable face visibility and distance guidance from real ROI & guidance state."""
    if out is None:
        return "Connect a camera source to evaluate camera distance and face framing."
    if not out.roi_result.face_detected:
        return "Person not detected — ensure face is inside the camera view."
    if out.roi_result.face_width_px > 0 and out.roi_result.face_width_px < 75.0:
        return f"Face too far away (~{out.roi_result.face_width_px:.0f} px wide) — move closer for rPPG ROIs."
    return out.guidance.message or "Face framed clearly."


def build_daily_resting_trend_figure(valid_points: list[Dict[str, Any]]) -> plt.Figure:
    """Plot dark-theme daily resting BPM trend strictly from stored valid database rows."""
    fig, ax = plt.subplots(figsize=(6.2, 2.7), dpi=100)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1220")
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(True, linestyle="--", alpha=0.25, color="#64748B")

    if not valid_points:
        ax.text(
            0.5,
            0.5,
            "No valid measurements stored today yet.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#94A3B8",
            fontsize=9.5,
        )
        ax.set_title("Daily Valid Resting BPM Trend", fontsize=10, color="#F1F5F9")
        ax.set_xlabel("Time", fontsize=8.5, color="#94A3B8")
        ax.set_ylabel("BPM", fontsize=8.5, color="#94A3B8")
        fig.tight_layout()
        return fig

    xs = list(range(len(valid_points)))
    ys = [float(p["bpm"]) for p in valid_points]
    labels = [str(p["timestamp"])[11:16] for p in valid_points]
    ax.plot(xs, ys, marker="o", markersize=4.5, color="#38BDF8", linewidth=1.9, label="Valid Resting BPM")
    ax.axhline(110.0, color="#EF4444", linestyle="--", linewidth=1.0, alpha=0.75, label="Upper Reference (110)")
    ax.axhline(50.0, color="#3B82F6", linestyle="--", linewidth=1.0, alpha=0.75, label="Lower Reference (50)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, fontsize=7.5)
    ax.set_title("Daily Valid Resting BPM Trend (Actual Stored Readings)", fontsize=10, color="#F1F5F9")
    ax.set_ylabel("BPM", fontsize=8.5, color="#94A3B8")
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    return fig


def _render_overview_html(overview_ctx: Dict[str, str]) -> str:
    """Render responsive 9-tile dark glass overview card for Section A."""
    items = [
        ("Monitoring Status", overview_ctx["monitoring_status"], "#38BDF8"),
        ("Connected Camera", overview_ctx["connected_camera"], "#E2E8F0"),
        ("Person Presence", overview_ctx["person_detected"], "#22C55E" if overview_ctx["person_detected"] == "Person Detected" else "#F59E0B"),
        ("Current Activity State", overview_ctx["activity_state"], "#CBD5E1"),
        ("Last Successful HR", overview_ctx["last_bpm"], "#F43F5E"),
        ("Last Timestamp", overview_ctx["last_timestamp"], "#CBD5E1"),
        ("Signal Quality", overview_ctx["signal_quality"], "#22C55E" if "High" in overview_ctx["signal_quality"] or "Good" in overview_ctx["signal_quality"] else "#F59E0B"),
        ("Next Scheduled Check", overview_ctx["next_scheduled"], "#94A3B8"),
        ("Caregiver Alert Status", overview_ctx["caregiver_alert_status"], "#F87171" if overview_ctx["alert_active"] == "1" else "#22C55E"),
    ]
    cards = []
    for title, val, accent in items:
        cards.append(
            f"""
            <div style="
                background: rgba(15, 23, 42, 0.88);
                border: 1px solid rgba(148, 163, 184, 0.20);
                border-radius: 12px;
                padding: 11px 13px;
            ">
                <div style="font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; color: #94A3B8;">
                    {html.escape(title)}
                </div>
                <div style="font-size: 1.05rem; font-weight: 700; color: {accent}; margin-top: 4px; word-break: break-word;">
                    {html.escape(val)}
                </div>
            </div>
            """
        )
    return (
        '<div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap:10px; margin-bottom:14px;">'
        + "".join(cards)
        + "</div>"
    )


def _render_active_monitoring_banner(placeholder, *, cam_status: CameraStatusSnapshot) -> None:
    """Render an obvious live monitoring indicator banner while background camera worker runs."""
    is_conn = cam_status.connected
    border = "#22C55E" if is_conn else "#F59E0B"
    title_c = "#86EFAC" if is_conn else "#FDE68A"
    dot_txt = "● CAMERA MONITORING ACTIVE — Background Worker Running" if is_conn else f"◐ CAMERA {cam_status.state.upper()} — Attempting Recovery"
    fps_txt = f"{cam_status.fps:.1f} FPS" if cam_status.fps else "Measuring FPS..."
    placeholder.markdown(
        f"""
        <div style="
            background: linear-gradient(90deg, rgba(22, 163, 74, 0.20) 0%, rgba(15, 23, 42, 0.94) 100%);
            border: 2px solid {border};
            border-radius: 12px;
            padding: 10px 16px;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
        ">
            <div style="font-weight: 800; color: {title_c}; font-size: 1.0rem;">
                {html.escape(dot_txt)}
            </div>
            <div style="font-size: 0.86rem; color: #E2E8F0;">
                <b>{html.escape(cam_status.camera_name)}</b> ({html.escape(cam_status.masked_source)})
                &nbsp;|&nbsp; {html.escape(fps_txt)} &nbsp;|&nbsp; Drops: {cam_status.frame_drops}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_camera_configuration_section(
    *,
    repo_root: Path,
    mgr: BackgroundCameraManager,
    sched: PassiveMonitoringScheduler,
    consent_ok: bool,
    sidebar_source: Optional[object],
) -> None:
    """Phase 2 Camera Source Configuration UI (Webcam / USB / IP CCTV / RTSP + Connect/Disconnect/Reconnect)."""
    saved_cfg = load_protected_camera_config(repo_root)
    if "elderly_cam_probed" not in st.session_state:
        st.session_state.elderly_cam_probed = []
    if "elderly_cam_validation_msg" not in st.session_state:
        st.session_state.elderly_cam_validation_msg = None

    with st.expander("Camera Source Configuration (Built-in / USB Webcam / IP CCTV / RTSP)", expanded=True):
        st.caption(
            "Dedicated background camera thread stays active across page changes and Streamlit reruns. "
            "Passwords are never printed in logs or stored in ordinary session history."
        )
        cam_status = mgr.get_status()

        cam_types = (CAMERA_TYPE_WEBCAM, CAMERA_TYPE_RTSP)
        default_type_idx = 1 if saved_cfg["camera_type"] == CAMERA_TYPE_RTSP else 0
        sel_type = st.radio("Camera Source Type", cam_types, index=default_type_idx, horizontal=True, key="el_cam_type_radio")

        chosen_source: Optional[object] = None
        chosen_name = saved_cfg.get("camera_name") or "Primary Camera"
        net_warn: Optional[str] = None
        ip_val = str(saved_cfg.get("ip_address") or "")
        rtsp_val = str(saved_cfg.get("rtsp_url") or "")
        user_val = str(saved_cfg.get("username") or "")
        pwd_val = str(saved_cfg.get("password") or "")
        cam_idx_val = int(saved_cfg.get("webcam_index") or 0)

        if sel_type == CAMERA_TYPE_WEBCAM:
            wc1, wc2, wc3 = st.columns([1.1, 1.3, 1.1])
            chosen_name = wc1.text_input("Camera Label", value=str(saved_cfg.get("camera_name") or "Bedside Webcam"), key="el_wc_name")
            if wc1.button("Scan Webcams (0–3)", use_container_width=True, key="el_scan_wc_btn"):
                st.session_state.elderly_cam_probed = detect_available_webcams_safe(mgr, (0, 1, 2, 3))
            probed = st.session_state.elderly_cam_probed
            if probed:
                labels = {
                    p.index: (
                        f"Webcam {p.index} (Active in Monitor)"
                        if mgr.owns_webcam_index(p.index)
                        else f"Webcam {p.index} ({p.width}x{p.height} @ {p.reported_fps:.0f} fps)"
                    )
                    for p in probed
                }
                cam_idx_val = int(
                    wc2.selectbox("Detected Webcams", options=list(labels.keys()), format_func=lambda k: labels[k], key="el_wc_sel")
                )
            else:
                sb_default = sidebar_source if isinstance(sidebar_source, int) else cam_idx_val
                cam_idx_val = int(
                    wc2.number_input("Webcam Index (Built-in / USB)", min_value=0, max_value=10, value=int(sb_default), step=1, key="el_wc_idx")
                )
            chosen_source = cam_idx_val
            wc3.write("")
            if isinstance(sidebar_source, str) and sidebar_source:
                if wc3.button("Use Sidebar Stream / File", use_container_width=True, key="el_use_sb_btn"):
                    if consent_ok:
                        mgr.connect(sidebar_source, camera_name="Sidebar Video Source", camera_type=CAMERA_TYPE_RTSP)
                        st.rerun()
        else:
            r1, r2, r3 = st.columns([1.0, 1.0, 1.4])
            chosen_name = r1.text_input("Camera Name", value=str(saved_cfg.get("camera_name") or "Living Room RTSP"), key="el_rtsp_name")
            ip_val = r2.text_input("Camera IP Address", value=ip_val, placeholder="192.168.1.50", key="el_rtsp_ip")
            rtsp_val = r3.text_input(
                "RTSP Stream URL (path varies by manufacturer)",
                value=rtsp_val,
                placeholder="rtsp://192.168.1.50:554/stream1",
                key="el_rtsp_url",
            )
            r4, r5, r6 = st.columns([1.0, 1.0, 1.4])
            user_val = r4.text_input("Username", value=user_val, key="el_rtsp_user")
            pwd_val = r5.text_input("Password", value=pwd_val, type="password", key="el_rtsp_pwd")

            eff_url, masked_url, net_warn = build_rtsp_source_and_label(
                camera_name=chosen_name,
                ip_address=ip_val,
                rtsp_url=rtsp_val,
                username=user_val,
                password=pwd_val,
            )
            chosen_source = eff_url
            r6.markdown(f"**Masked Stream Preview:**\n\n`{masked_url}`")
            if net_warn:
                st.warning(net_warn)

        # Control buttons row: Validate, Connect, Disconnect, Reconnect
        b_val, b_conn, b_disc, b_reconn = st.columns(4)
        if b_val.button("Validate Connection", use_container_width=True, key="el_cam_val_btn"):
            if chosen_source is None:
                st.session_state.elderly_cam_validation_msg = (False, "Configure a valid webcam index or RTSP stream first.")
            else:
                ok_v, msg_v = validate_camera_source(chosen_source, manager=mgr)
                st.session_state.elderly_cam_validation_msg = (ok_v, msg_v)

        if b_conn.button(
            "Connect & Start Monitoring",
            type="primary",
            disabled=not consent_ok,
            use_container_width=True,
            key="el_cam_conn_btn",
        ):
            ext_alive, ext_hb = is_external_service_active(default_elderly_db_path(repo_root))
            if ext_alive and ext_hb is not None:
                st.session_state.elderly_cam_validation_msg = (
                    False,
                    f"External background service (PID {ext_hb.get('pid')}) already owns this camera stream.",
                )
            elif chosen_source is None:
                st.session_state.elderly_cam_validation_msg = (False, "Configure a valid camera index or RTSP URL before connecting.")
            else:
                save_protected_camera_config(
                    repo_root,
                    camera_type=sel_type,
                    camera_name=chosen_name,
                    webcam_index=cam_idx_val,
                    ip_address=ip_val,
                    rtsp_url=rtsp_val,
                    username=user_val,
                    password=pwd_val,
                )
                mgr.connect(chosen_source, camera_name=chosen_name, camera_type=sel_type)
                st.rerun()

        if b_disc.button("Disconnect", use_container_width=True, key="el_cam_disc_btn"):
            sched.stop()
            mgr.disconnect()
            st.rerun()

        if b_reconn.button("Reconnect", disabled=not consent_ok, use_container_width=True, key="el_cam_reconn_btn"):
            if mgr.get_status().masked_source != "None":
                mgr.reconnect()
            elif chosen_source is not None:
                mgr.connect(chosen_source, camera_name=chosen_name, camera_type=sel_type)
            st.rerun()

        if st.session_state.elderly_cam_validation_msg is not None:
            ok_flag, val_msg = st.session_state.elderly_cam_validation_msg
            if ok_flag:
                st.success(val_msg)
            else:
                st.error(val_msg)

        st.caption(
            f"**Worker State:** `{cam_status.state}` | **Frames:** `{cam_status.frames_captured}` | "
            f"**Frame Drops:** `{cam_status.frame_drops}` | **Reconnects:** `{cam_status.reconnect_attempts}`"
            + (f" | **Note:** `{cam_status.last_error}`" if cam_status.last_error else "")
        )


def _render_scheduler_section(
    *,
    sched: PassiveMonitoringScheduler,
    consent_ok: bool,
    cam_active: bool,
) -> None:
    """Render Phase 3 Passive Zero-Touch Check-In configuration & immediate trigger."""
    cfg = sched.get_config()
    if "elderly_sched_msg" not in st.session_state:
        st.session_state.elderly_sched_msg = None

    with st.expander("Passive Zero-Touch Check-In Schedule", expanded=False):
        st.caption(
            "When monitoring is active, check-ins run automatically in the background without pressing "
            "Start Measurement repeatedly, and stay running even if you switch pages."
        )
        c1, c2, c3, c4 = st.columns(4)
        interval_min = float(
            c1.number_input(
                "Interval (min)",
                min_value=1.0,
                max_value=120.0,
                value=float(cfg.schedule_interval_min),
                step=5.0,
                key="el_sched_interval_min",
            )
        )
        clean_sec = float(
            c2.slider(
                "Target Clean (s)",
                min_value=15.0,
                max_value=30.0,
                value=float(cfg.target_clean_sec),
                step=5.0,
                key="el_sched_clean_s",
            )
        )
        max_sec = float(
            c3.slider(
                "Max Window (s)",
                min_value=30.0,
                max_value=60.0,
                value=float(cfg.max_total_sec),
                step=5.0,
                key="el_sched_max_s",
            )
        )
        retry_sec = float(
            c4.number_input(
                "Retry After Miss (s)",
                min_value=10.0,
                max_value=300.0,
                value=float(cfg.retry_delay_sec),
                step=10.0,
                key="el_sched_retry_s",
            )
        )

        a1, a2 = st.columns(2)
        if a1.button("Apply Schedule", use_container_width=True, key="el_sched_apply_btn"):
            sched.update_config(
                schedule_interval_min=interval_min,
                target_clean_sec=clean_sec,
                max_total_sec=max(max_sec, clean_sec),
                retry_delay_sec=retry_sec,
            )
            st.session_state.elderly_sched_msg = (
                True,
                f"Schedule updated: every {interval_min:.0f} min ({clean_sec:.0f}s clean / {max(max_sec, clean_sec):.0f}s max).",
            )
        if a2.button(
            "Trigger Check-In Now",
            disabled=not (consent_ok and cam_active),
            use_container_width=True,
            key="el_sched_trigger_btn",
        ):
            ok_t, msg_t = sched.trigger_check_in_now()
            st.session_state.elderly_sched_msg = (ok_t, msg_t)

        st.markdown("---")
        st.caption("**Daytime Prolonged Inactivity Rules** (excludes camera disconnections & person-not-visible periods)")
        i1, i2, i3, i4 = st.columns(4)
        inact_min = float(
            i1.number_input(
                "Inactivity Limit (min)",
                min_value=5.0,
                max_value=720.0,
                value=float(cfg.inactivity_threshold_min),
                step=15.0,
                key="el_inact_min",
            )
        )
        start_hr = int(
            i2.number_input("Daytime Start (0–23h)", min_value=0, max_value=23, value=int(cfg.active_start_hour), key="el_inact_start")
        )
        end_hr = int(
            i3.number_input("Daytime End (0–23h)", min_value=0, max_value=23, value=int(cfg.active_end_hour), key="el_inact_end")
        )
        cd_min = float(
            i4.number_input("Alert Cooldown (min)", min_value=1.0, max_value=180.0, value=float(cfg.inactivity_cooldown_min), step=5.0, key="el_inact_cd")
        )
        if st.button("Apply Inactivity Rules", use_container_width=True, key="el_apply_inact_btn"):
            sched.update_config(
                inactivity_threshold_min=inact_min,
                active_start_hour=start_hr,
                active_end_hour=end_hr,
                inactivity_cooldown_min=cd_min,
            )
            st.session_state.elderly_sched_msg = (
                True,
                f"Inactivity rules saved: {inact_min:.0f} min limit ({start_hr:02d}:00–{end_hr:02d}:00, cooldown {cd_min:.0f} min).",
            )

        st.markdown("---")
        st.caption(f"**Resting Heart-Rate Screening & Baseline Rules** ({SCREENING_THRESHOLD_NOTICE})")
        h1, h2, h3, h4, h5 = st.columns(5)
        base_days = int(
            h1.number_input("Baseline Window (d)", min_value=1, max_value=90, value=int(cfg.baseline_period_days), key="el_base_days")
        )
        base_min_n = int(
            h2.number_input("Min Baseline Readings", min_value=3, max_value=30, value=int(cfg.min_baseline_readings), key="el_base_min_n")
        )
        hr_low = float(
            h3.number_input("Low Screening BPM", min_value=30.0, max_value=80.0, value=float(cfg.hr_low_threshold), step=5.0, key="el_hr_low")
        )
        hr_high = float(
            h4.number_input("High Screening BPM", min_value=85.0, max_value=180.0, value=float(cfg.hr_high_threshold), step=5.0, key="el_hr_high")
        )
        hr_pers_min = float(
            h5.number_input("Persistence (min)", min_value=0.5, max_value=60.0, value=float(cfg.hr_min_persistence_sec) / 60.0, step=0.5, key="el_hr_pers_min")
        )
        if st.button("Apply HR & Baseline Rules", use_container_width=True, key="el_apply_hr_btn"):
            sched.update_config(
                baseline_period_days=base_days,
                min_baseline_readings=base_min_n,
                hr_low_threshold=hr_low,
                hr_high_threshold=hr_high,
                hr_min_persistence_sec=hr_pers_min * 60.0,
            )
            st.session_state.elderly_sched_msg = (
                True,
                f"Screening limits saved (<{hr_low:.0f} or >{hr_high:.0f} BPM sustained {hr_pers_min:.1f} min; {base_days}-day personal baseline).",
            )

        zoom_on = st.checkbox(
            "Enable Digital Face Zoom (crop around detected face for processing & preview)",
            value=bool(cfg.digital_zoom_enabled),
            key="el_digital_zoom_chk",
        )
        if zoom_on != bool(cfg.digital_zoom_enabled):
            sched.update_config(digital_zoom_enabled=zoom_on)
        st.caption(f"**Guardrail Note:** {DIGITAL_ZOOM_DISCLAIMER}")

        if st.session_state.elderly_sched_msg is not None:
            ok_s, msg_s = st.session_state.elderly_sched_msg
            if ok_s:
                st.success(msg_s)
            else:
                st.warning(msg_s)


def _render_caregiver_settings_expander(
    *,
    repo_root: Path,
    db_path: Path,
    sched: PassiveMonitoringScheduler,
    default_camera_label: str,
) -> None:
    """Render Phase 7–8 Caregiver Settings: Profile, Multiple Contacts, Alert Switches, Notifier."""
    with st.expander("Caregiver Settings & Authorized Contacts", expanded=False):
        st.caption(
            "Stored locally in SQLite (no plaintext JSON export). "
            "Configure the monitored person profile, authorized caregiver contacts, category alert switches, and notifications."
        )
        tab_prof, tab_contacts, tab_alerts, tab_notif = st.tabs(
            ["Elderly Person Profile", "Caregiver Contacts", "Alert Configuration", "Notifications (DEMO MODE)"]
        )

        with tab_prof:
            prof = load_person_profile(db_path)
            p1, p2 = st.columns([1.4, 0.7])
            p_name = p1.text_input("Person Name", value=prof.person_name, key="el_prof_name")
            p_age = int(p2.number_input("Age", min_value=1, max_value=125, value=int(prof.age), key="el_prof_age"))
            p_notes = st.text_area("Optional Medical Notes (local only)", value=prof.medical_notes, height=68, key="el_prof_notes")
            p3, p4 = st.columns(2)
            p_sched = float(
                p3.number_input(
                    "Default Monitoring Schedule (min)",
                    min_value=1.0,
                    max_value=1440.0,
                    value=float(prof.schedule_interval_min),
                    step=5.0,
                    key="el_prof_sched",
                )
            )
            p_cam = p4.text_input(
                "Authorized Camera Label",
                value=prof.authorized_camera or default_camera_label,
                key="el_prof_cam",
            )
            if st.button("Save Person Profile", use_container_width=True, key="el_save_prof_btn"):
                save_person_profile(
                    db_path,
                    ElderlyPersonProfile(
                        person_name=p_name,
                        age=p_age,
                        medical_notes=p_notes,
                        schedule_interval_min=p_sched,
                        authorized_camera=p_cam,
                    ),
                )
                sched.update_config(schedule_interval_min=p_sched)
                st.success("Elderly person profile saved locally.")

        with tab_contacts:
            contacts = list_caregiver_contacts(db_path)
            if contacts:
                for c in contacts:
                    cc1, cc2 = st.columns([3.5, 0.8])
                    details = [f"**{c.name}** ({c.relationship})"]
                    if c.phone:
                        details.append(f"Phone: `{mask_phone(c.phone)}`")
                    if c.telegram_chat_id:
                        details.append(f"Telegram: `{mask_chat_id(c.telegram_chat_id)}`")
                    if c.email:
                        details.append(f"Email: `{mask_email(c.email)}`")
                    details.append("Active" if c.enabled else "Muted")
                    cc1.markdown(" | ".join(details))
                    if cc2.button("Remove", key=f"el_del_cg_{c.contact_id}"):
                        delete_caregiver_contact(db_path, c.contact_id)
                        st.rerun()
            else:
                st.info("No authorized caregiver contacts added yet.")

            st.markdown("---")
            st.caption("Add Authorized Caregiver Contact")
            a1, a2, a3 = st.columns([1.2, 1.0, 0.6])
            cg_name = a1.text_input("Caregiver Name", key="el_cg_add_name")
            cg_rel = a2.selectbox("Relationship", RELATIONSHIPS, key="el_cg_add_rel")
            cg_en = a3.checkbox("Enabled", value=True, key="el_cg_add_en")
            b1, b2, b3 = st.columns(3)
            cg_phone = b1.text_input("Phone Number", key="el_cg_add_phone")
            cg_tg = b2.text_input("Telegram Chat ID", key="el_cg_add_tg")
            cg_email = b3.text_input("Email Address", key="el_cg_add_email")
            if st.button("Add Caregiver Contact", use_container_width=True, key="el_cg_add_btn"):
                if not cg_name.strip():
                    st.warning("Enter a caregiver name before saving.")
                else:
                    upsert_caregiver_contact(
                        db_path,
                        name=cg_name,
                        relationship=cg_rel,
                        phone=cg_phone,
                        telegram_chat_id=cg_tg,
                        email=cg_email,
                        enabled=cg_en,
                    )
                    st.success(f"Added authorized caregiver: {cg_name.strip()} ({cg_rel}).")
                    st.rerun()

        with tab_alerts:
            acfg = load_alert_configuration(db_path)
            st.caption("**Alert Category Enable / Disable Switches**")
            s1, s2, s3, s4 = st.columns(4)
            sw_hr = s1.checkbox("Resting HR Alerts", value=acfg.hr_alerts_enabled, key="el_sw_hr")
            sw_fall = s2.checkbox("Fall Notifications", value=acfg.fall_alerts_enabled, key="el_sw_fall")
            sw_inact = s3.checkbox("Prolonged Inactivity", value=acfg.inactivity_alerts_enabled, key="el_sw_inact")
            sw_disc = s4.checkbox("Camera Disconnected", value=acfg.disconnect_alerts_enabled, key="el_sw_disc")

            r1, r2, r3, r4 = st.columns(4)
            v_high = float(r1.number_input("High BPM Limit", min_value=85.0, max_value=180.0, value=float(acfg.high_bpm_threshold), step=5.0, key="el_ac_high"))
            v_low = float(r2.number_input("Low BPM Limit", min_value=30.0, max_value=80.0, value=float(acfg.low_bpm_threshold), step=5.0, key="el_ac_low"))
            v_pers = float(r3.number_input("HR Persistence (min)", min_value=0.5, max_value=60.0, value=float(acfg.persistence_min), step=0.5, key="el_ac_pers"))
            v_sched = float(r4.number_input("Schedule Interval (min)", min_value=1.0, max_value=1440.0, value=float(acfg.schedule_interval_min), step=5.0, key="el_ac_sched"))

            r5, r6, r7, r8 = st.columns(4)
            v_inact = float(r5.number_input("Inactivity Limit (min)", min_value=5.0, max_value=720.0, value=float(acfg.inactivity_threshold_min), step=15.0, key="el_ac_inact"))
            v_cd = float(r6.number_input("Alert Cooldown (min)", min_value=1.0, max_value=180.0, value=float(acfg.alert_cooldown_min), step=5.0, key="el_ac_cd"))
            v_sh = int(r7.number_input("Active Start (0–23h)", min_value=0, max_value=23, value=int(acfg.active_start_hour), key="el_ac_sh"))
            v_eh = int(r8.number_input("Active End (0–23h)", min_value=0, max_value=23, value=int(acfg.active_end_hour), key="el_ac_eh"))

            if st.button("Save & Apply Alert Configuration", use_container_width=True, key="el_ac_save_btn"):
                new_acfg = AlertConfiguration(
                    hr_alerts_enabled=sw_hr,
                    high_bpm_threshold=v_high,
                    low_bpm_threshold=v_low,
                    persistence_min=v_pers,
                    schedule_interval_min=v_sched,
                    inactivity_alerts_enabled=sw_inact,
                    inactivity_threshold_min=v_inact,
                    fall_alerts_enabled=sw_fall,
                    disconnect_alerts_enabled=sw_disc,
                    alert_cooldown_min=v_cd,
                    active_start_hour=v_sh,
                    active_end_hour=v_eh,
                )
                save_alert_configuration(db_path, new_acfg)
                apply_alert_config_to_scheduler(sched, new_acfg)
                st.success("Alert thresholds, switches, and monitoring schedule saved & applied.")

        with tab_notif:
            demo_now = get_notifier_demo_mode(db_path)
            creds = load_env_credentials(repo_root / ".env")
            ch_status = (
                f"- **Telegram Bot API:** `{'Configured' if creds.get('TELEGRAM_BOT_TOKEN') else 'Not Configured'}`\n"
                f"- **Twilio SMS:** `{'Configured' if (creds.get('TWILIO_ACCOUNT_SID') and creds.get('TWILIO_AUTH_TOKEN') and creds.get('TWILIO_FROM_NUMBER')) else 'Disabled / Missing .env keys'}`\n"
                f"- **Twilio WhatsApp:** `{'Configured' if (creds.get('TWILIO_ACCOUNT_SID') and creds.get('TWILIO_AUTH_TOKEN') and creds.get('TWILIO_WHATSAPP_FROM')) else 'Disabled / Missing .env keys'}`\n"
                f"- **SMTP Email:** `{'Configured' if (creds.get('SMTP_HOST') and (creds.get('SMTP_FROM_EMAIL') or creds.get('SMTP_USER'))) else 'Disabled / Missing .env keys'}`"
            )
            st.markdown(ch_status)
            st.caption("Credentials are loaded solely from `.env` or environment variables and are never shown or logged.")

            live_confirm = st.checkbox(
                "Explicit Caregiver Action: I confirm I want to permit external notifications when DEMO MODE is turned OFF (never initiates emergency voice calls).",
                value=not demo_now,
                key="el_live_notif_confirm",
            )
            want_demo = st.toggle(
                "DEMO MODE (ON by default — no external API calls, displays exact simulated message)",
                value=demo_now,
                key="el_demo_mode_toggle",
            )
            if not want_demo and not live_confirm:
                st.warning("Check the explicit caregiver confirmation box above before disabling DEMO MODE.")
                want_demo = True
            if want_demo != demo_now:
                set_notifier_demo_mode(db_path, want_demo)
                st.rerun()

            if want_demo:
                st.info("**DEMO MODE is ON:** No Telegram, SMS, WhatsApp, or Email messages will be dispatched externally.")
            else:
                st.warning("**LIVE NOTIFICATION MODE ACTIVE:** Enabled contacts with matching `.env` credentials will receive automated alerts.")

            st.markdown("---")
            st.warning(SNAPSHOT_PRIVACY_WARNING)
            scfg = sched.get_config()
            snap_opt_in = st.checkbox(
                "Attach optional JPEG snapshot on alerts (OFF by default)",
                value=bool(scfg.allow_snapshot_attachments),
                key="el_snap_attach_chk",
            )
            snap_consent = st.checkbox(
                "Resident/caregiver explicitly consented to alert snapshot transmission",
                value=bool(scfg.snapshot_consent_granted),
                disabled=not snap_opt_in,
                key="el_snap_consent_chk",
            )
            if snap_opt_in != scfg.allow_snapshot_attachments or snap_consent != scfg.snapshot_consent_granted:
                sched.update_config(
                    allow_snapshot_attachments=snap_opt_in,
                    snapshot_consent_granted=(snap_opt_in and snap_consent),
                )

            if st.button("Send Test Notification", type="primary", use_container_width=True, key="el_send_test_notif_btn"):
                dres = sched.send_test_notification()
                if dres.simulated:
                    st.info(f"**Simulated Notification (DEMO MODE ON):**\n\n```\n{dres.formatted_message}\n```")
                elif dres.dispatched:
                    st.success(f"Test notification status: **{dres.notification_status}**")
                else:
                    st.warning(f"Test notification result: **{dres.notification_status}** — add enabled contacts & `.env` credentials or enable DEMO MODE.")

            recent_disps = list_recent_dispatches(db_path, limit=10)
            if recent_disps:
                st.caption("Recent Notification Dispatch / Simulation Log")
                st.dataframe(recent_disps, use_container_width=True)


def render_elderly_dashboard(
    *,
    repo_root: Path,
    selected_source: Optional[object],
    temp_upload_path: Optional[Path],
    motion_high_thr: float,
    motion_low_thr: float,
    max_jump_bpm_per_sec: float,
    draw_overlay_fn: Callable,
    should_refresh_fn: Callable,
) -> None:
    """Render Elderly / Home Monitoring Dashboard backed by decoupled Camera + Passive Scheduler."""
    if temp_upload_path is not None and temp_upload_path.exists():
        # Clean unused temp path from generic sidebar uploader if not actively connected
        pass

    st.subheader("Elderly / Home Monitoring — Passive Wellness & Safety Portal")
    st.warning(f"**Disclaimer:** {ELDERLY_REQUIRED_DISCLAIMER}")

    db_path = default_elderly_db_path(repo_root)
    mgr = get_camera_manager(db_path)
    sched = get_monitoring_scheduler(db_path, mgr)
    if not st.session_state.get("elderly_saved_cfg_loaded"):
        apply_alert_config_to_scheduler(sched, load_alert_configuration(db_path))
        st.session_state.elderly_saved_cfg_loaded = True
    sched.update_config(
        motion_high_threshold=float(motion_high_thr),
        motion_low_threshold=float(motion_low_thr),
        max_jump_bpm_per_sec=float(max_jump_bpm_per_sec),
    )

    # Global Rule 18: Require explicit informed consent before camera monitoring
    stored_consent = get_consent_state(db_path)
    consent_ok = st.checkbox(
        "Informed Consent: I confirm the elderly resident/household has consented to local camera wellness monitoring (no automatic video upload).",
        value=stored_consent,
        key="elderly_informed_consent_chk",
    )
    if consent_ok != stored_consent:
        set_consent_state(db_path, consent_ok)
    if not consent_ok:
        sched.stop()
        if mgr.get_status().worker_alive:
            mgr.disconnect()

    if not consent_ok:
        st.info("Grant informed consent above before connecting a camera or starting monitoring.")

    _render_camera_configuration_section(
        repo_root=repo_root,
        mgr=mgr,
        sched=sched,
        consent_ok=consent_ok,
        sidebar_source=selected_source,
    )

    cam_status_now = mgr.get_status()
    if consent_ok and cam_status_now.worker_alive:
        sched.start()
    else:
        sched.stop()

    _render_scheduler_section(
        sched=sched,
        consent_ok=consent_ok,
        cam_active=bool(cam_status_now.worker_alive),
    )

    default_cam_lbl = (
        f"{cam_status_now.camera_name} ({cam_status_now.masked_source})"
        if cam_status_now.masked_source != "None"
        else format_camera_source_label(selected_source)
    )
    _render_caregiver_settings_expander(
        repo_root=repo_root,
        db_path=db_path,
        sched=sched,
        default_camera_label=default_cam_lbl,
    )

    ext_alive, ext_hb = is_external_service_active(db_path)
    hb_row = read_runtime_heartbeat(db_path)
    with st.expander("Background Service & System Architecture", expanded=False):
        st.info(MONITORING_HOST_REQUIREMENT_NOTE)
        mode_lbl = (
            f"Standalone OS Service (PID {ext_hb.get('pid')})"
            if ext_alive and ext_hb is not None
            else (f"Embedded Background Runtime (PID {os.getpid()})" if cam_status_now.worker_alive else "Standby (No active camera)")
        )
        hb_age_txt = (
            f"{max(0.0, time.time() - float(hb_row['heartbeat_epoch'])):.1f}s ago"
            if hb_row and hb_row.get("heartbeat_epoch")
            else "None yet"
        )
        err_cnt = int(hb_row.get("error_count") or 0) if hb_row else 0
        st.markdown(
            f"- **Active Owner Mode:** `{mode_lbl}`\n"
            f"- **SQLite Heartbeat:** `{hb_age_txt}` (Errors recovered: `{err_cnt}`)\n"
            f"- **Storage Architecture:** Local SQLite WAL (`sessions/elderly_monitoring.db`) — persists across Streamlit page changes, reruns, and browser closes.\n"
            f"- **Optional Headless OS Service:** `python -m rppg.elderly.service`"
        )
        if ext_alive and ext_hb is not None:
            sc1, sc2 = st.columns(2)
            if sc1.button("Trigger Check-In (External Service)", use_container_width=True, key="el_ext_trig_btn"):
                enqueue_service_command(db_path, "trigger_check_in")
                st.success("Queued check-in trigger for background service.")
            if sc2.button("Stop External Service", use_container_width=True, key="el_ext_stop_btn"):
                enqueue_service_command(db_path, "stop_service")
                st.warning("Queued graceful shutdown command for background service.")

    with st.expander("Privacy, Security & Data Retention", expanded=False):
        st.warning(SUPERVISION_LIMITATION_NOTICE)
        scfg_priv = sched.get_config()
        audit_rows = run_privacy_security_audit(
            repo_root=repo_root,
            db_path=db_path,
            consent_granted=consent_ok,
            allow_snapshot_attachments=scfg_priv.allow_snapshot_attachments,
            snapshot_consent_granted=scfg_priv.snapshot_consent_granted,
            demo_mode=get_notifier_demo_mode(db_path),
        )
        st.dataframe(audit_rows, use_container_width=True)

        inv = get_data_inventory_summary(db_path)
        st.caption(
            f"**Local Storage Inventory:** `{inv['measurements']}` HR records | `{inv['incidents']}` incidents | "
            f"`{inv['activity_rows']}` activity logs | `{inv['dispatches']}` dispatch entries | "
            f"`{inv['contacts']}` caregiver contacts | `{inv['db_size_kb']:.1f} KB` DB | "
            f"`{inv['raw_video_files']}` raw video files stored"
        )

        pr1, pr2 = st.columns([1.0, 1.4])
        ret_days = int(
            pr1.number_input(
                "Data Retention Policy (Days)",
                min_value=1,
                max_value=3650,
                value=int(get_retention_days(db_path)),
                step=7,
                key="el_ret_days_input",
            )
        )
        if pr2.button("Apply Retention & Purge Expired Records", use_container_width=True, key="el_purge_btn"):
            saved_d = set_retention_days(db_path, ret_days)
            purged = purge_expired_records(db_path, retention_days=saved_d)
            st.success(f"Retention set to {saved_d} days. Purged {sum(purged.values())} expired rows.")

        del_confirm = st.checkbox(
            "I confirm I want to permanently delete all local elderly monitoring measurements, incidents, logs, and protected camera secrets.",
            value=False,
            key="el_del_all_confirm",
        )
        if st.button(
            "Delete All Local Elderly Monitoring Data",
            disabled=not del_confirm,
            use_container_width=True,
            key="el_del_all_btn",
        ):
            sched.stop()
            mgr.disconnect()
            wiped = delete_all_monitoring_data(repo_root, db_path, preserve_consent=False)
            st.warning(
                f"Cleared local monitoring data ({wiped['measurements']} measurements, "
                f"{wiped['incidents']} incidents, {wiped['contacts']} contacts, {wiped['secrets_cleared']} secret files)."
            )
            st.rerun()

    # Clear Pause / Resume / Stop Monitoring controls
    is_paused = get_monitoring_paused(db_path)
    if cam_status_now.worker_alive:
        mc1, mc2, mc3 = st.columns(3)
        if is_paused:
            if mc1.button("Resume Monitoring", type="primary", use_container_width=True, key="el_btn_resume"):
                sched.resume()
                st.rerun()
        else:
            if mc1.button("Pause Monitoring", use_container_width=True, key="el_btn_pause"):
                sched.pause()
                st.rerun()
        if mc2.button("Trigger Immediate Check-In", disabled=is_paused, use_container_width=True, key="el_btn_quick_trig"):
            sched.trigger_check_in_now()
        if mc3.button("Stop Monitoring Completely", use_container_width=True, key="el_btn_stop_all"):
            sched.stop()
            mgr.disconnect()
            st.rerun()

    indicator_ph = st.empty()
    safety_alert_ph = st.empty()
    progress_ph = st.empty()
    st.markdown("### A. Monitoring Overview")
    overview_ph = st.empty()

    st.markdown("### B. Live Camera Preview")
    col_prev, col_tele = st.columns([1.25, 1.0])
    with col_prev:
        video_ph = st.empty()
        guidance_ph = st.empty()
    with col_tele:
        telemetry_ph = st.empty()

    st.markdown("### C. Wellness Timeline")
    timeline_cards_ph = st.empty()
    timeline_chart_ph = st.empty()
    timeline_table_ph = st.empty()

    def _render_sections(*, cam_st: CameraStatusSnapshot, snap: Optional[SchedulerViewSnapshot]) -> None:
        out = snap.latest_out if snap is not None else None
        stats = load_overview_metrics(db_path)
        has_valid = stats["latest_valid_bpm"] is not None
        monitoring_active = bool(consent_ok and cam_st.worker_alive)
        cam_label = (
            f"{cam_st.camera_name} ({cam_st.masked_source})"
            if cam_st.masked_source != "None"
            else format_camera_source_label(selected_source)
        )
        status_label = derive_monitoring_status(
            camera_connected=cam_st.connected,
            monitoring_active=monitoring_active,
            out=out,
            has_recent_valid_bpm=has_valid,
            scheduler_phase=snap.phase_state if snap is not None else None,
            suspension_reason=snap.suspension_reason if snap is not None else None,
            last_completed_status=snap.last_completed_status if snap is not None else None,
        )
        ps = snap.posture_status if snap is not None else None
        fs = snap.fall_status if snap is not None else None
        ins = snap.inactivity_status if snap is not None else None

        person_present = bool(
            (out is not None and out.roi_result.face_detected)
            or (ps is not None and ps.pose_features.person_visible)
        )
        person_str = "Person Detected" if person_present else "Person Not Detected"
        if ps is not None:
            act_str = f"{ps.state} — {ps.sub_state}"
        elif out is not None and out.roi_result.face_detected:
            act_str = "In Motion (Pausing rPPG)" if (out.quality.frame_unstable or not out.quality.motion_usable) else "RESTING / STATIONARY"
        else:
            act_str = "UNKNOWN"

        alert_msgs = []
        if fs is not None and fs.alert_active:
            alert_msgs.append(FALL_ALERT_MESSAGE)
        if ins is not None and ins.alert_active:
            alert_msgs.append(INACTIVITY_ALERT_MESSAGE)
        alert_str = " | ".join(alert_msgs) if alert_msgs else "No active alerts"

        last_bpm_str = f"{stats['latest_valid_bpm']:.1f} BPM" if has_valid else "-- (No valid reading)"
        last_ts_str = stats["last_measurement_timestamp"] or "None recorded"
        qr = snap.quality_report if snap is not None else None
        if qr is not None:
            qual_str = f"{qr.confidence_tier} — {qr.roi_quality_label} ROIs"
        elif out is not None:
            _, sq_lbl = snr_db_to_bar_ratio(out.estimate.snr_db)
            qual_str = sq_lbl if sq_lbl != "N/A" else ("Unstable" if out.quality.frame_unstable else "Evaluating")
        elif stats["last_signal_quality_label"]:
            qual_str = stats["last_signal_quality_label"]
        else:
            qual_str = "Not yet evaluated"

        next_str = snap.next_check_in_text if snap is not None else "Starts when connected"
        overview_ctx = {
            "monitoring_status": status_label,
            "connected_camera": cam_label,
            "person_detected": person_str,
            "activity_state": act_str,
            "last_bpm": last_bpm_str,
            "last_timestamp": last_ts_str,
            "signal_quality": qual_str,
            "next_scheduled": next_str,
            "caregiver_alert_status": alert_str,
            "alert_active": "1" if alert_msgs else "0",
        }
        overview_ph.markdown(_render_overview_html(overview_ctx), unsafe_allow_html=True)

        with safety_alert_ph.container():
            active_incidents = list_active_incidents(db_path)
            hr_open_inc = [
                i for i in active_incidents
                if normalize_incident_category(str(i.get("incident_type") or "")) in (CATEGORY_HIGH_HR, CATEGORY_LOW_HR)
            ]
            if hr_open_inc:
                latest_hr_inc = hr_open_inc[0]
                st.warning(
                    f"**{normalize_incident_category(str(latest_hr_inc.get('incident_type') or ''))}:** "
                    f"{latest_hr_inc.get('measurement_value', '')} — {latest_hr_inc.get('signal_quality', '')}"
                )
                hc1, hc2 = st.columns(2)
                if latest_hr_inc.get("status") in ("New", "Notification Simulated", "Notification Sent") and hc1.button("Acknowledge HR Screening Alert", use_container_width=True, key="el_ack_hr_btn"):
                    update_incident_status(db_path, latest_hr_inc["incident_id"], "Acknowledged")
                if hc2.button("Resolve HR Screening Alert", use_container_width=True, key="el_res_hr_btn"):
                    for item in hr_open_inc:
                        update_incident_status(db_path, item["incident_id"], "Resolved")
            if fs is not None and fs.alert_active:
                st.error(f"**{FALL_ALERT_MESSAGE}**" + (" _(Acknowledged — awaiting resolution)_" if fs.acknowledged else ""))
                fc1, fc2 = st.columns(2)
                if not fs.acknowledged and fc1.button("Acknowledge Fall Alert", use_container_width=True, key="el_ack_fall_btn"):
                    sched.acknowledge_fall()
                    for inc in active_incidents:
                        if normalize_incident_category(str(inc.get("incident_type") or "")) == CATEGORY_FALL and inc.get("status") in ("New", "Notification Simulated", "Notification Sent"):
                            update_incident_status(db_path, inc["incident_id"], "Acknowledged")
                if fc2.button("Resolve Fall Alert", use_container_width=True, key="el_res_fall_btn"):
                    sched.resolve_fall()
                    for inc in active_incidents:
                        if normalize_incident_category(str(inc.get("incident_type") or "")) == CATEGORY_FALL:
                            update_incident_status(db_path, inc["incident_id"], "Resolved")
                st.caption(f"**Safety Limitation:** {FALL_DETECTION_DISCLAIMER}")
            if ins is not None and ins.alert_active:
                st.warning(f"**{INACTIVITY_ALERT_MESSAGE}** (Still {ins.accumulated_still_sec / 60.0:.0f} min during daytime hours; never assume fainting solely from stillness.)")
                if st.button("Acknowledge Inactivity Check-In", key="el_ack_inact_btn"):
                    sched.acknowledge_inactivity()
                    for inc in active_incidents:
                        if normalize_incident_category(str(inc.get("incident_type") or "")) == CATEGORY_INACTIVITY:
                            update_incident_status(db_path, inc["incident_id"], "Resolved")
            if ps is not None and ps.state == STATE_ACTIVE:
                st.info("**In Motion – BPM Measurement Paused** (rPPG resumes cleanly when person settles).")

        cfg_now = sched.get_config()
        win_rows = load_measurements_window(db_path, days_back=cfg_now.baseline_period_days)
        base_rep = evaluate_personal_baseline_and_drift(
            win_rows,
            now_epoch=time.time(),
            config=BaselineConfig(
                baseline_period_days=cfg_now.baseline_period_days,
                min_baseline_readings=cfg_now.min_baseline_readings,
            ),
        )
        alert_cfg_now = RestingHRAlertConfig(
            low_bpm_threshold=cfg_now.hr_low_threshold,
            high_bpm_threshold=cfg_now.hr_high_threshold,
            min_confidence=cfg_now.hr_min_confidence,
            min_consecutive_readings=cfg_now.hr_min_consecutive_readings,
            min_persistence_sec=cfg_now.hr_min_persistence_sec,
            cooldown_min=cfg_now.hr_cooldown_min,
        )

        with timeline_cards_ph.container():
            t1, t2, t3 = st.columns(3)
            t1.metric("Latest Valid BPM", f"{stats['latest_valid_bpm']:.1f} BPM" if has_valid else "--")
            t2.metric(
                f"Personal Baseline ({cfg_now.baseline_period_days}d)",
                f"{base_rep.baseline_bpm:.1f} BPM (n={base_rep.baseline_count})" if base_rep.baseline_bpm is not None else f"Pending (n={base_rep.baseline_count})",
            )
            t3.metric(
                "Baseline Drift Status",
                base_rep.status_label,
                delta=(f"{base_rep.delta_bpm:+.1f} BPM" if base_rep.delta_bpm is not None else None),
            )

            t4, t5, t6 = st.columns(3)
            t4.metric("Successful / Missed Today", f"{int(stats['successful_today_count'])} / {int(stats['missed_today_count'])}")
            act_sec = float(stats["total_active_movement_sec"])
            t5.metric("Active Movement Time", f"{act_sec / 60.0:.1f} min")
            resp_val = snap.last_respiratory_bpm if snap is not None else None
            t6.metric(
                f"Resp. Rate ({RESPIRATORY_EXPERIMENTAL_LABEL})",
                f"{resp_val:.1f} br/min" if resp_val is not None else "--",
            )
            st.caption(f"**Trend Note:** {base_rep.explanation} _{BASELINE_DISCLAIMER}_")

        with timeline_chart_ph.container():
            ch1, ch2 = st.columns(2)
            fig_day = build_daily_resting_trend_figure(stats["today_valid_points"])
            ch1.pyplot(fig_day, use_container_width=True)
            plt.close(fig_day)

            fig_base = build_baseline_trend_figure(win_rows, baseline_report=base_rep, alert_cfg=alert_cfg_now)
            ch2.pyplot(fig_base, use_container_width=True)
            plt.close(fig_base)

        with timeline_table_ph.container():
            st.info(
                f"- **{RESPIRATORY_EXPERIMENTAL_LABEL}:** {RESPIRATORY_DISCLAIMER}\n"
                f"- **{SPO2_RESTRICTION_NOTE}**\n"
                f"- **{HRV_RESTRICTION_NOTE}**\n"
                f"- **Screening Thresholds Notice:** {SCREENING_THRESHOLD_NOTICE}"
            )
            rows_to_show = win_rows if win_rows else stats["today_all_rows"]
            if rows_to_show:
                st.dataframe(list(reversed(rows_to_show[-50:])), use_container_width=True)

    if consent_ok and cam_status_now.worker_alive:
        @st.fragment(run_every=0.5)
        def _live_worker_preview_fragment() -> None:
            cam_st = mgr.get_status()
            if not cam_st.worker_alive:
                sched.stop()
                st.rerun(scope="app")
                return
            _render_active_monitoring_banner(indicator_ph, cam_status=cam_st)
            snap = sched.get_view_snapshot()
            out_to_show = snap.latest_out

            if snap.phase_state == "MEASURING":
                pct = min(1.0, max(0.0, snap.measurement_clean_sec / max(1.0, snap.measurement_target_sec)))
                if snap.measurement_paused and snap.suspension_reason:
                    progress_ph.progress(
                        pct,
                        text=f"Check-in paused ({snap.suspension_reason}) — {snap.measurement_clean_sec:.1f}s / {snap.measurement_target_sec:.0f}s clean",
                    )
                else:
                    progress_ph.progress(
                        pct,
                        text=f"Passive 30s Check-In running — {snap.measurement_clean_sec:.1f}s / {snap.measurement_target_sec:.0f}s clean (elapsed {snap.measurement_elapsed_sec:.0f}s)",
                    )
            elif snap.phase_state == "CHECK_IN_DUE" and snap.suspension_reason:
                progress_ph.warning(f"Check-in waiting: {snap.suspension_reason}")
            elif snap.last_completed_status:
                progress_ph.caption(f"Last check-in outcome: {snap.last_completed_status}")
            else:
                progress_ph.empty()

            if snap.latest_frame_bgr is not None and out_to_show is not None:
                vis = draw_overlay_fn(snap.latest_frame_bgr, out_to_show, fps=snap.latest_frame_fps)
                video_ph.image(vis, channels="RGB", use_container_width=True)
            elif snap.latest_frame_bgr is not None:
                vis_rgb = cv2.cvtColor(snap.latest_frame_bgr, cv2.COLOR_BGR2RGB)
                video_ph.image(vis_rgb, channels="RGB", use_container_width=True)
            elif cam_st.state in ("Connecting", "Reconnecting"):
                video_ph.warning(
                    f"Camera state: **{cam_st.state}** (reconnect attempt #{cam_st.reconnect_attempts}). "
                    "Dashboard remains responsive while background worker retries..."
                )
            else:
                video_ph.info("Connected — waiting for first decoded video frame...")

            _render_sections(cam_st=cam_st, snap=snap)
            qr = snap.quality_report
            ps = snap.posture_status
            ins = snap.inactivity_status
            roi_count = len(out_to_show.roi_result.rois) if (out_to_show and out_to_show.roi_result.face_detected) else 0
            valid_px = sum(r.valid_pixels for r in out_to_show.roi_result.rois.values()) if (out_to_show and roi_count) else 0
            face_w_txt = f"{out_to_show.roi_result.face_width_px:.0f} px" if (out_to_show and out_to_show.roi_result.face_detected) else "N/A"
            posture_line = (
                f"- **Posture & Activity:** `{ps.state}` ({ps.sub_state}, full-body=`{ps.full_body_visible}`)"
                if ps is not None
                else "- **Posture & Activity:** `Initializing`"
            )
            inact_line = (
                f"- **Daytime Stillness Timer:** `{ins.accumulated_still_sec / 60.0:.1f} / {ins.threshold_sec / 60.0:.0f} min`"
                + (f" _(Paused: {ins.tracking_paused_reason})_" if ins.tracking_paused_reason else "")
                if ins is not None
                else ""
            )
            resp_line = (
                f"- **Resp. Rate (Experimental):** `{snap.last_respiratory_bpm:.1f} breaths/min`"
                if snap.last_respiratory_bpm is not None
                else "- **Resp. Rate (Experimental):** `Requires >=12s resting pulse trace`"
            )
            if qr is not None:
                tier_badge = {
                    CONFIDENCE_HIGH: "🟢 HIGH",
                    CONFIDENCE_MEDIUM: "🟡 MEDIUM",
                    CONFIDENCE_LOW: "🔴 LOW",
                }.get(qr.confidence_tier, qr.confidence_tier)
                zoom_line = (
                    "- **Digital Zoom:** `ACTIVE (Face Crop Preview/Process — No Sensor Resolution Gain)`"
                    if snap.digital_zoom_active
                    else "- **Digital Zoom:** `Off (Full Frame)`"
                )
                telemetry_ph.markdown(
                    f"""
- **Confidence Indicator:** `{tier_badge}` — {qr.guidance}
- **Camera Connection:** `{cam_st.state}` ({cam_st.masked_source}) | `{qr.frame_resolution[0]}x{qr.frame_resolution[1]}`
- **Scheduler State:** `{snap.phase_state}` ({snap.next_check_in_text})
{posture_line}
{inact_line}
- **Face Size & Visibility:** `{qr.face_size_label}` (`{face_w_txt}`, `{qr.face_area_ratio * 100.0:.1f}% frame`) | `{qr.face_visibility_label}`
- **Skin ROIs & Brightness:** `{qr.roi_count}/3 ROIs` (`{qr.valid_roi_pixels} px` — `{qr.roi_quality_label}`) | Lighting `{qr.lighting_state}` (`{qr.brightness_mean:.0f}`)
- **Sharpness & Compression:** `{qr.blur_label}` (Lap `{qr.blur_laplacian_var:.1f}`) | Compression `{qr.compression_label}` (`{qr.compression_score:.2f}`)
- **FPS & Frame Drops:** `{qr.fps:.1f} FPS ({qr.fps_label})` | Drops `{qr.frame_drops} ({qr.frame_drop_label})`
- **Live Estimate:** `{f'{out_to_show.estimate.bpm:.1f} BPM' if (out_to_show and out_to_show.guidance.show_bpm and out_to_show.estimate.bpm is not None) else 'Unavailable / Collecting'}`
{resp_line}
{zoom_line}
                    """
                )
                guidance_ph.info(f"**Distance & Safety Guardrails:** {qr.guidance}\n\n_{RESOLUTION_CONFIDENCE_DISCLAIMER}_\n\n_{FALL_DETECTION_DISCLAIMER}_")
            else:
                telemetry_ph.markdown(
                    f"""
- **Camera Connection:** `{cam_st.state}` ({cam_st.masked_source})
- **Scheduler State:** `{snap.phase_state}` ({snap.next_check_in_text})
{posture_line}
{inact_line}
- **Face / ROI Tracking:** `{roi_count}/3 skin ROIs` (`{valid_px} valid px`, face width `{face_w_txt}`)
- **Lighting Quality:** `{out_to_show.quality.lighting_state if out_to_show else 'Pending'}`
- **Live Estimate:** `{f'{out_to_show.estimate.bpm:.1f} BPM' if (out_to_show and out_to_show.guidance.show_bpm and out_to_show.estimate.bpm is not None) else 'Unavailable / Collecting'}`
{resp_line}
                    """
                )
                guidance_ph.info(f"**Distance & Visibility Guidance:** {format_distance_face_guidance(out_to_show)}\n\n_{FALL_DETECTION_DISCLAIMER}_")

        _live_worker_preview_fragment()
    else:
        if ext_alive and ext_hb is not None:
            indicator_ph.success(
                f"● STANDALONE BACKGROUND SERVICE RUNNING (PID {ext_hb.get('pid')}) — "
                f"Camera `{ext_hb.get('camera_label')}` | Phase `{ext_hb.get('phase_state')}` | "
                f"{ext_hb.get('next_check_in_text')}"
            )
            progress_ph.empty()
            _render_sections(cam_st=cam_status_now, snap=sched.get_view_snapshot())
            video_ph.info("Camera stream is owned by the independent headless service (`python -m rppg.elderly.service`) to maintain a single owner per stream.")
            telemetry_ph.markdown(
                f"""
- **Service Mode:** `Standalone OS Process (PID {ext_hb.get('pid')})`
- **Camera Label:** `{ext_hb.get('camera_label')}` (Connected: `{bool(ext_hb.get('camera_connected'))}`)
- **Scheduler Phase:** `{ext_hb.get('phase_state')}` ({ext_hb.get('next_check_in_text')})
- **Last Completed BPM:** `{f"{ext_hb['last_bpm']:.1f} BPM" if ext_hb.get('last_bpm') is not None else 'Pending'}`
                """
            )
            guidance_ph.caption(MONITORING_HOST_REQUIREMENT_NOTE)
        else:
            indicator_ph.info("Camera disconnected. Configure a webcam or IP/RTSP stream above and click **Connect & Start Monitoring**.")
            progress_ph.empty()
            _render_sections(cam_st=cam_status_now, snap=sched.get_view_snapshot())
            video_ph.info("Preview starts cleanly once a camera connects — UI reruns and page changes will not stop the background camera worker or scheduler.")
            telemetry_ph.markdown(
                f"""
- **Camera Connection:** `{cam_status_now.state}` ({cam_status_now.masked_source})
- **Scheduler State:** `STOPPED`
- **Face / ROI Tracking:** `Waiting for camera`
- **Lighting Quality:** `Not evaluated`
- **Motion Status:** `Not evaluated`
                """
            )
            guidance_ph.caption(format_distance_face_guidance(None))

    st.markdown("### D. Alert & Incident Management")
    st.caption(EMERGENCY_CALL_RESTRICTION_NOTE)
    all_incidents = load_formatted_incidents(db_path, limit=100)
    inc_sum = compute_incident_summary(all_incidents)
    ic1, ic2, ic3, ic4, ic5 = st.columns(5)
    ic1.metric("Total Incidents", inc_sum["total"])
    ic2.metric("Open / Unresolved", inc_sum["open_count"])
    ic3.metric("Simulated / Sent", inc_sum["simulated_count"] + inc_sum["sent_count"])
    ic4.metric("Acknowledged", inc_sum["acknowledged_count"])
    ic5.metric("Resolved / Invalidated", inc_sum["resolved_count"] + inc_sum["invalidated_count"])

    f1, f2 = st.columns(2)
    sel_cat = f1.selectbox("Filter Category", ("All",) + INCIDENT_CATEGORIES, key="el_inc_cat_filter")
    sel_st = f2.selectbox("Filter Status", ("All",) + INCIDENT_STATUSES, key="el_inc_st_filter")
    filtered_incidents = filter_incidents(all_incidents, category=sel_cat, status=sel_st)

    if filtered_incidents:
        options_map = {
            f"{r['incident_id']} — {normalize_incident_category(str(r.get('incident_type') or ''))} ({r.get('status')}) [{r.get('detected_at')}]": r
            for r in filtered_incidents
        }
        chosen_lbl = st.selectbox("Select Incident to Manage", list(options_map.keys()), key="el_inc_pick")
        chosen_row = options_map[chosen_lbl]
        chosen_id = str(chosen_row["incident_id"])
        chosen_cat = normalize_incident_category(str(chosen_row.get("incident_type") or ""))

        ab1, ab2, ab3, ab4 = st.columns(4)
        if ab1.button("Acknowledge Incident", use_container_width=True, key="el_inc_btn_ack"):
            transition_incident_status(db_path, chosen_id, "Acknowledged")
            if chosen_cat == CATEGORY_FALL:
                sched.acknowledge_fall()
            st.rerun()
        if ab2.button("Resolve Incident", use_container_width=True, key="el_inc_btn_res"):
            transition_incident_status(db_path, chosen_id, "Resolved")
            if chosen_cat == CATEGORY_FALL:
                sched.resolve_fall()
            elif chosen_cat == CATEGORY_INACTIVITY:
                sched.acknowledge_inactivity()
            st.rerun()
        if ab3.button("Mark Invalidated", use_container_width=True, key="el_inc_btn_inv"):
            transition_incident_status(db_path, chosen_id, "Invalidated")
            if chosen_cat == CATEGORY_FALL:
                sched.resolve_fall()
            st.rerun()
        ab4.download_button(
            "Download Incidents CSV",
            data=export_incidents_csv(filtered_incidents),
            file_name="elderly_incidents.csv",
            mime="text/csv",
            use_container_width=True,
            key="el_inc_dl_csv",
        )

        st.dataframe(format_incidents_for_display(filtered_incidents), use_container_width=True)
    else:
        st.info("No caregiver incidents recorded matching the selected filters.")
