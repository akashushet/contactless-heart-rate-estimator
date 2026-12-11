"""Dedicated Streamlit UI renderers for Home, Telemedicine, Driver, Elderly, and Fitness modes."""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from rppg.camera import VideoSource, estimate_fps_from_timestamps, parse_source
from rppg.estimator import MeasurementResult, MeasurementSession, RPPGPipeline
from rppg.modes import (
    DriverMonitor,
    ElderlyMonitor,
    append_session_history,
    build_fitness_recovery_figure,
    build_telemedicine_csv_text,
    build_telemedicine_pdf_bytes,
    compute_hrv_rmssd_ms,
    estimate_breathing_rate_bpm,
    load_session_history,
    low_bandwidth_params,
    make_alert_beep_wav_base64,
    session_history_to_csv_text,
    simulate_low_bandwidth_frame,
    snr_db_to_bar_ratio,
    summarize_fitness_recovery,
)
from rppg.three_bridge import render_pulse_3d_hero
from rppg.telemedicine.ui import render_telemedicine_portal
from rppg.validation import dominant_method_from_result


def _init_mode_state() -> None:
    defaults = {
        "telemed_result": None,
        "telemed_pdf": None,
        "telemed_csv": None,
        "telemed_breathing": None,
        "telemed_snr": None,
        "telemed_date": None,
        "driver_bpm_history": [],
        "elderly_entries": [],
        "elderly_alert": None,
        "fitness_before_bpm": None,
        "fitness_recovery_points": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_home_page() -> None:
    """Cinematic 3D anatomical heart hero landing page + smooth scroll to dashboard."""
    render_pulse_3d_hero(
        bpm=60.0,
        camera_active=False,
        confidence=0.0,
        height=720,
        key="pulse_hero_3d",
    )
    st.markdown('<div id="pulse-dashboard-anchor"></div>', unsafe_allow_html=True)
    st.subheader("Contactless Photoplethysmography (rPPG) Overview")
    st.write(
        "This application estimates heart rate and related physiological trends using a standard camera. "
        "Subtle cardiac blood-volume changes in facial skin modulate reflected green and chrominance light "
        "at each heartbeat. MediaPipe tracks facial landmarks (forehead and cheeks), signals are detrended "
        "with smoothness-priors filtering and resampled to a uniform 30 Hz, and GREEN / CHROM / POS "
        "spectra are scored with harmonic validation — with zero skin-color assumptions, zero contrast enhancement, "
        "and zero fabricated BPM values."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            **Live Estimator**
            - Continuous real-time BPM overlay directly on video with 1-second metrics updates and frozen 30s clean results.

            **Telemedicine Mode**
            - *Real-world problem:* Remote clinical consultations where patients lack finger pulse oximeters at home.
            - Runs a 30s guided check, exports a one-page PDF & CSV summary, and tests low-bandwidth video resilience.

            **Driver Monitoring Mode**
            - *Real-world problem:* Preventing fatigue-related crashes caused by microsleep and head nodding.
            - Primary check uses MediaPipe Eye Aspect Ratio (`EAR` closure > 1.5 s) and head pitch, with BPM trend as supporting info.
            """
        )
    with c2:
        st.markdown(
            """
            **Elderly / Home Monitoring Mode**
            - *Real-world problem:* Unobtrusive ambient check-ins for older adults who forget or dislike wearing straps.
            - Logs a BPM reading every minute to a daily trend chart and alerts after 3 consecutive >110 or <45 BPM readings.

            **Fitness / Wellness Mode**
            - *Real-world problem:* Measuring resting vs. post-exercise cardiovascular surge and recovery drop without wearables.
            - Captures baseline BPM before exercise and plots your post-exercise recovery curve.

            **Validation Mode**
            - Side-by-side comparison against your pulse oximeter (`MAE`, `% within 5 BPM`, scatter plot, and opt-in personal calibration).
            """
        )


def render_telemedicine_page(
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
    """Telemedicine & Contactless Vital Screening Portal."""
    _init_mode_state()
    render_telemedicine_portal(
        repo_root=repo_root,
        selected_source=selected_source,
        temp_upload_path=temp_upload_path,
        motion_high_thr=motion_high_thr,
        motion_low_thr=motion_low_thr,
        min_seg_snr_db=min_seg_snr_db,
        max_jump_bpm_per_sec=max_jump_bpm_per_sec,
        draw_overlay_fn=draw_overlay_fn,
        render_bpm_fn=render_bpm_fn,
        render_guidance_fn=render_guidance_fn,
        build_pulse_fn=build_pulse_fn,
        should_refresh_fn=should_refresh_fn,
    )


def render_driver_monitoring_page(
    *,
    selected_source: Optional[object],
    temp_upload_path: Optional[Path],
    motion_high_thr: float,
    motion_low_thr: float,
    max_jump_bpm_per_sec: float,
    draw_overlay_fn: Callable,
    should_refresh_fn: Callable,
) -> None:
    """Driver drowsiness monitoring: EAR eye closure (>1.5s), blink rate, nod pitch + beep."""
    _init_mode_state()
    st.subheader("Driver Monitoring Mode — Drowsiness & Attention Alert")
    st.caption(
        "Solves the real-world problem of detecting microsleep and drowsy head nodding before an accident occurs."
    )
    st.warning(
        "**Honest Clinical Note:** MediaPipe **Eye Aspect Ratio (eye closure > 1.5 s)** and **head-nod pitch** are the "
        "primary drowsiness detectors. Live BPM changes are shown only as a secondary supporting indicator."
    )

    c_ctrl1, c_ctrl2 = st.columns(2)
    ear_thr = float(c_ctrl1.slider("Eye closed EAR threshold", 0.14, 0.28, 0.21, 0.01))
    nod_thr = float(c_ctrl2.slider("Head nod pitch threshold (deg)", 15.0, 35.0, 22.0, 1.0))

    b1, b2 = st.columns(2)
    if b1.button("Start Driver Monitoring", type="primary", use_container_width=True):
        st.session_state.driver_bpm_history = []
        st.session_state.running = True
    if b2.button("Stop Monitoring", use_container_width=True):
        st.session_state.running = False

    alert_ph = st.empty()
    beep_ph = st.empty()
    col_v, col_m = st.columns([1.2, 1.0])
    with col_v:
        video_ph = st.empty()
    with col_m:
        metrics_ph = st.empty()
        trend_ph = st.empty()

    if st.session_state.running:
        if selected_source is None:
            st.error("Select a valid camera, stream, or video in the sidebar.")
            st.session_state.running = False
        else:
            drv = DriverMonitor(ear_threshold=ear_thr, closure_alert_sec=1.5, nod_pitch_deg=nod_thr)
            beep_b64 = make_alert_beep_wav_base64()
            last_ui_ts: Optional[float] = None
            last_beep_ts: Optional[float] = None
            bpm_hist: List[Tuple[float, float]] = []
            loop_times: Deque[float] = deque(maxlen=60)
            use_threaded = parse_source(selected_source)[1] in ("camera", "stream")
            try:
                with VideoSource(selected_source, threaded=use_threaded) as src, RPPGPipeline(
                    pulse_refresh_sec=1.0,
                    motion_high_threshold=motion_high_thr,
                    motion_low_threshold=motion_low_thr,
                    max_jump_bpm_per_sec=max_jump_bpm_per_sec,
                    landmark_detect_width=480,
                ) as pipe:
                    for pkt in src.frames():
                        if not st.session_state.running:
                            break
                        loop_times.append(time.perf_counter())
                        real_fps = (
                            estimate_fps_from_timestamps(list(loop_times))
                            if (use_threaded and len(loop_times) >= 5)
                            else src.effective_fps
                        )
                        out = pipe.process_frame(pkt.frame, pkt.timestamp)
                        status = drv.update(out)

                        vis = draw_overlay_fn(pkt.frame, out, fps=real_fps)
                        video_ph.image(vis, channels="RGB", use_container_width=True)

                        if status.alert_active:
                            alert_ph.error(f"WAKE UP / DROWSINESS ALERT: {status.alert_reason}")
                            if last_beep_ts is None or (pkt.timestamp - last_beep_ts) >= 1.5:
                                last_beep_ts = pkt.timestamp
                                beep_ph.markdown(
                                    f'<audio autoplay="true" src="data:audio/wav;base64,{beep_b64}"></audio>',
                                    unsafe_allow_html=True,
                                )
                        else:
                            alert_ph.success("Driver status: Eyes open & head upright (monitoring active).")
                            beep_ph.empty()

                        if should_refresh_fn(pkt.timestamp, last_ui_ts, 1.0):
                            last_ui_ts = pkt.timestamp
                            ear_s = f"{status.ear:.3f}" if status.ear is not None else "N/A"
                            pitch_s = f"{status.head_pitch_deg:+.1f}°" if status.head_pitch_deg is not None else "N/A"
                            bpm_s = f"{out.estimate.bpm:.1f} BPM" if out.estimate.bpm is not None else "Collecting..."
                            if out.estimate.bpm is not None:
                                bpm_hist.append((pkt.timestamp, float(out.estimate.bpm)))
                                st.session_state.driver_bpm_history = bpm_hist[-120:]

                            metrics_ph.markdown(
                                f"- **Eye Aspect Ratio (EAR):** `{ear_s}` ({'CLOSED' if status.eyes_closed else 'open'})\n"
                                f"- **Continuous Eye Closure:** `{status.eyes_closed_sec:.1f} s` (alert > 1.5 s)\n"
                                f"- **Blink Rate:** `{status.blink_rate_per_min:.0f} blinks/min`\n"
                                f"- **Head Pitch:** `{pitch_s}` (alert > ±{nod_thr:.0f}°)\n"
                                f"- **Supporting Live HR:** `{bpm_s}`"
                            )
                            fig, ax = plt.subplots(figsize=(5.2, 2.4), dpi=100)
                            if len(bpm_hist) >= 2:
                                ax.plot([p[0] for p in bpm_hist], [p[1] for p in bpm_hist], color="#0284C7", linewidth=1.6)
                                ax.set_title("Supporting Heart-Rate Trend", fontsize=9.5)
                                ax.set_xlabel("Time (s)", fontsize=8)
                                ax.set_ylabel("BPM", fontsize=8)
                                ax.grid(True, linestyle="--", alpha=0.35)
                            else:
                                ax.text(0.5, 0.5, "Collecting HR trend...", ha="center", va="center", transform=ax.transAxes)
                            fig.tight_layout()
                            trend_ph.pyplot(fig, use_container_width=True)
                            plt.close(fig)

                        if src.source_kind == "file":
                            time.sleep(min(0.04, 0.5 / (src.effective_fps or 25.0)))
            except Exception as exc:
                st.error(f"Stream error: {exc}")
            finally:
                st.session_state.running = False
                if temp_upload_path is not None and temp_upload_path.exists():
                    temp_upload_path.unlink(missing_ok=True)
    else:
        video_ph.info("Click **Start Driver Monitoring** to begin EAR + head-nod + HR monitoring.")


def render_elderly_monitoring_page(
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
    """Elderly/home continuous monitoring: logs BPM every minute, day chart, 3-in-a-row alert."""
    _init_mode_state()
    st.subheader("Elderly / Home Monitoring Mode — Continuous Daily Trend")
    st.caption(
        "Solves the real-world problem of passive ambient heart-rate check-ins for older adults living independently "
        "without needing to remember wristwatches or chest straps."
    )
    log_path = repo_root / "sessions" / "elderly_day_log.csv"

    b1, b2, b3 = st.columns(3)
    if b1.button("Start Home Monitoring", type="primary", use_container_width=True):
        st.session_state.elderly_alert = None
        st.session_state.running = True
    if b2.button("Stop Home Monitoring", use_container_width=True):
        st.session_state.running = False
    if b3.button("Clear Day Log", use_container_width=True):
        st.session_state.elderly_entries = []
        st.session_state.elderly_alert = None
        if log_path.exists():
            log_path.unlink()
        st.rerun()

    alert_ph = st.empty()
    col_v, col_c = st.columns([1.1, 1.1])
    with col_v:
        video_ph = st.empty()
        status_ph = st.empty()
    with col_c:
        chart_ph = st.empty()
        table_ph = st.empty()

    if st.session_state.running:
        if selected_source is None:
            st.error("Select a valid camera, stream, or video in the sidebar.")
            st.session_state.running = False
        else:
            monitor = ElderlyMonitor(log_interval_sec=60.0, high_bpm=110.0, low_bpm=45.0, consecutive_needed=3)
            monitor.entries = list(st.session_state.elderly_entries)
            last_ui_ts: Optional[float] = None
            loop_times: Deque[float] = deque(maxlen=60)
            use_threaded = parse_source(selected_source)[1] in ("camera", "stream")
            try:
                with VideoSource(selected_source, threaded=use_threaded) as src, RPPGPipeline(
                    pulse_refresh_sec=1.0,
                    motion_high_threshold=motion_high_thr,
                    motion_low_threshold=motion_low_thr,
                    max_jump_bpm_per_sec=max_jump_bpm_per_sec,
                    landmark_detect_width=480,
                ) as pipe:
                    for pkt in src.frames():
                        if not st.session_state.running:
                            break
                        loop_times.append(time.perf_counter())
                        real_fps = (
                            estimate_fps_from_timestamps(list(loop_times))
                            if (use_threaded and len(loop_times) >= 5)
                            else src.effective_fps
                        )
                        out = pipe.process_frame(pkt.frame, pkt.timestamp)
                        vis = draw_overlay_fn(pkt.frame, out, fps=real_fps)
                        video_ph.image(vis, channels="RGB", use_container_width=True)

                        active_bpm = out.estimate.bpm if out.guidance.show_bpm else None
                        if monitor.maybe_log(pkt.timestamp, active_bpm, out.guidance.confidence, csv_path=log_path):
                            st.session_state.elderly_entries = list(monitor.entries)
                            st.session_state.elderly_alert = monitor.check_alert()

                        if should_refresh_fn(pkt.timestamp, last_ui_ts, 1.0):
                            last_ui_ts = pkt.timestamp
                            if st.session_state.elderly_alert:
                                alert_ph.error(st.session_state.elderly_alert)
                            else:
                                next_in = (
                                    max(0.0, 60.0 - (pkt.timestamp - monitor.last_log_ts))
                                    if monitor.last_log_ts is not None
                                    else 0.0
                                )
                                alert_ph.info(f"Monitoring active — {len(monitor.entries)} minute logs saved (next log in {next_in:.0f} s).")

                            bpm_txt = f"{out.estimate.bpm:.1f} BPM" if out.estimate.bpm is not None else "Collecting..."
                            status_ph.caption(f"Current live BPM: **{bpm_txt}** | Alert rule: 3 consecutive >110 or <45 BPM")

                            fig, ax = plt.subplots(figsize=(5.4, 2.8), dpi=100)
                            if monitor.entries:
                                xs = list(range(len(monitor.entries)))
                                ys = [float(e["bpm"]) for e in monitor.entries]
                                ax.plot(xs, ys, marker="o", color="#1565C0", linewidth=1.8)
                                ax.axhline(110.0, color="#DC2626", linestyle="--", linewidth=1.0, label="110 BPM limit")
                                ax.axhline(45.0, color="#2563EB", linestyle="--", linewidth=1.0, label="45 BPM limit")
                                ax.set_xticks(xs)
                                ax.set_xticklabels([e["time"] for e in monitor.entries], rotation=35, fontsize=7)
                                ax.legend(fontsize=8)
                            else:
                                ax.text(0.5, 0.5, "Waiting for first 1-minute reading...", ha="center", va="center", transform=ax.transAxes)
                            ax.set_title("Home Monitoring Day Trend (1-min intervals)", fontsize=10)
                            ax.set_ylabel("BPM", fontsize=8)
                            ax.grid(True, linestyle="--", alpha=0.35)
                            fig.tight_layout()
                            chart_ph.pyplot(fig, use_container_width=True)
                            plt.close(fig)
                            if monitor.entries:
                                table_ph.dataframe(monitor.entries, use_container_width=True)

                        if src.source_kind == "file":
                            time.sleep(min(0.04, 0.5 / (src.effective_fps or 25.0)))
            except Exception as exc:
                st.error(f"Stream error: {exc}")
            finally:
                st.session_state.running = False
                if temp_upload_path is not None and temp_upload_path.exists():
                    temp_upload_path.unlink(missing_ok=True)
    else:
        video_ph.info("Click **Start Home Monitoring** to log a BPM reading every minute.")
        if st.session_state.elderly_alert:
            alert_ph.error(st.session_state.elderly_alert)
        if st.session_state.elderly_entries:
            table_ph.dataframe(st.session_state.elderly_entries, use_container_width=True)


def render_fitness_page(
    *,
    selected_source: Optional[object],
    temp_upload_path: Optional[Path],
    motion_high_thr: float,
    motion_low_thr: float,
    min_seg_snr_db: float,
    max_jump_bpm_per_sec: float,
    draw_overlay_fn: Callable,
    render_bpm_fn: Callable,
    render_guidance_fn: Callable,
    should_refresh_fn: Callable,
) -> None:
    """Fitness / Wellness mode: Before vs After exercise comparison and recovery curve."""
    _init_mode_state()
    st.subheader("Fitness / Wellness Mode — Exercise Recovery Tracking")
    st.caption(
        "Solves the real-world problem of measuring how quickly your heart rate recovers back toward resting baseline "
        "after physical exercise without wearing a chest strap."
    )

    stage = st.radio(
        "Exercise Stage",
        ("1. Measure Before Exercise (Baseline)", "2. Record After Exercise (Recovery Curve)"),
        horizontal=True,
    )

    c1, c2, c3 = st.columns(3)
    if c1.button("Start Stage Measurement", type="primary", use_container_width=True):
        if stage.startswith("2."):
            st.session_state.fitness_recovery_points = []
        st.session_state.running = True
    if c2.button("Stop", use_container_width=True):
        st.session_state.running = False
    if c3.button("Reset Comparison", use_container_width=True):
        st.session_state.fitness_before_bpm = None
        st.session_state.fitness_recovery_points = []
        st.session_state.running = False
        st.rerun()

    col_v, col_m = st.columns([1.2, 1.0])
    with col_v:
        video_ph = st.empty()
        guidance_ph = st.empty()
        prog_ph = st.empty()
    with col_m:
        bpm_ph = st.empty()
        summary_ph = st.empty()
        curve_ph = st.empty()

    if st.session_state.running:
        if selected_source is None:
            st.error("Select a valid camera, stream, or video in the sidebar.")
            st.session_state.running = False
        else:
            is_baseline = stage.startswith("1.")
            meas = MeasurementSession(target_clean_sec=30.0, max_total_sec=60.0, min_segment_snr_db=min_seg_snr_db)
            if is_baseline:
                meas.start()
            last_ui_ts: Optional[float] = None
            rec_pts: List[Tuple[float, float]] = list(st.session_state.fitness_recovery_points)
            rec_start_ts: Optional[float] = None
            loop_times: Deque[float] = deque(maxlen=60)
            use_threaded = parse_source(selected_source)[1] in ("camera", "stream")
            try:
                with VideoSource(selected_source, threaded=use_threaded) as src, RPPGPipeline(
                    pulse_refresh_sec=1.0,
                    motion_high_threshold=motion_high_thr,
                    motion_low_threshold=motion_low_thr,
                    max_jump_bpm_per_sec=max_jump_bpm_per_sec,
                    landmark_detect_width=480,
                ) as pipe:
                    for pkt in src.frames():
                        if not st.session_state.running:
                            break
                        loop_times.append(time.perf_counter())
                        real_fps = (
                            estimate_fps_from_timestamps(list(loop_times))
                            if (use_threaded and len(loop_times) >= 5)
                            else src.effective_fps
                        )
                        out = pipe.process_frame(pkt.frame, pkt.timestamp)
                        vis = draw_overlay_fn(pkt.frame, out, fps=real_fps)
                        video_ph.image(vis, channels="RGB", use_container_width=True)

                        if is_baseline:
                            m_state = meas.update(out)
                            if m_state in ("completed", "failed"):
                                if meas.result and meas.result.final_bpm is not None:
                                    st.session_state.fitness_before_bpm = float(meas.result.final_bpm)
                                st.session_state.running = False
                                st.rerun()

                        if should_refresh_fn(pkt.timestamp, last_ui_ts, 1.0):
                            last_ui_ts = pkt.timestamp
                            render_bpm_fn(bpm_ph, out)
                            render_guidance_fn(guidance_ph, out.guidance, out.quality)

                            if is_baseline:
                                pct = float(np.clip(meas.clean_seconds / meas.target_clean_sec, 0.0, 1.0))
                                prog_ph.progress(pct, text=f"Baseline before exercise: {meas.clean_seconds:.1f}s / 30.0s clean")
                            else:
                                if out.estimate.bpm is not None:
                                    if rec_start_ts is None:
                                        rec_start_ts = pkt.timestamp
                                    rec_pts.append((round(pkt.timestamp - rec_start_ts, 1), float(out.estimate.bpm)))
                                    st.session_state.fitness_recovery_points = rec_pts
                                fig = build_fitness_recovery_figure(st.session_state.fitness_before_bpm, rec_pts)
                                curve_ph.pyplot(fig, use_container_width=True)
                                plt.close(fig)

                        if src.source_kind == "file":
                            time.sleep(min(0.04, 0.5 / (src.effective_fps or 25.0)))
            except Exception as exc:
                st.error(f"Stream error: {exc}")
            finally:
                st.session_state.running = False
                if temp_upload_path is not None and temp_upload_path.exists():
                    temp_upload_path.unlink(missing_ok=True)
    else:
        video_ph.info("Capture Step 1 (Before Exercise), perform brief exercise, then record Step 2 (Recovery Curve).")
        fig = build_fitness_recovery_figure(st.session_state.fitness_before_bpm, st.session_state.fitness_recovery_points)
        curve_ph.pyplot(fig, use_container_width=True)
        plt.close(fig)

    before = st.session_state.fitness_before_bpm
    summary = summarize_fitness_recovery(before, st.session_state.fitness_recovery_points)
    if summary is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Before Exercise", f"{summary.before_bpm:.1f} BPM")
        m2.metric("Peak After Exercise", f"{summary.peak_after_bpm:.1f} BPM")
        m3.metric("Exercise Delta", f"{summary.exercise_delta_bpm:+.1f} BPM")
        m4.metric("Recovery Drop", f"{summary.recovery_drop_bpm:.1f} BPM")
    elif before is not None:
        summary_ph.success(f"Resting Baseline (Before Exercise): **{before:.1f} BPM**. Switch to Stage 2 after exercising!")


def render_session_history_page(repo_root: Path) -> None:
    """Session history page listing all saved 30s measurements across modes."""
    st.subheader("Session History — Saved Measurements")
    st.caption(
        "All completed measurements (Heart Rate, Breathing Rate, experimental HRV RMSSD, SNR, "
        "and Telemedicine Appointment/Session links) saved locally in `sessions/session_history.csv`."
    )

    history_path = repo_root / "sessions" / "session_history.csv"
    rows = load_session_history(history_path)

    modes_present = sorted({str(r.get("mode", "")).strip() for r in rows if r.get("mode")})
    mode_filter_options = ["All Modes"] + modes_present
    selected_mode = st.selectbox("Filter by Measurement Mode", mode_filter_options, key="hist_mode_filter")
    filtered_rows = (
        rows
        if selected_mode == "All Modes"
        else [r for r in rows if str(r.get("mode", "")).strip() == selected_mode]
    )

    completed_bpms = [float(r["final_bpm"]) for r in filtered_rows if r.get("final_bpm")]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Saved Sessions", len(filtered_rows))
    m2.metric("Mean Final BPM", f"{np.mean(completed_bpms):.1f}" if completed_bpms else "--")
    m3.metric("Latest Final BPM", f"{completed_bpms[-1]:.1f}" if completed_bpms else "--")
    telemed_cnt = sum(1 for r in filtered_rows if str(r.get("mode", "")).strip() == "Telemedicine")
    m4.metric("Telemedicine Records", telemed_cnt)

    if completed_bpms:
        fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=100)
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#0B1220")
        xs = list(range(1, len(completed_bpms) + 1))
        ax.plot(xs, completed_bpms, marker="o", color="#F43F5E", linewidth=1.8)
        ax.set_title(f"Saved Session BPM History ({selected_mode})", fontsize=10, color="#F1F5F9")
        ax.set_xlabel("Completed Session #", fontsize=8.5, color="#94A3B8")
        ax.set_ylabel("Final BPM", fontsize=8.5, color="#94A3B8")
        ax.tick_params(colors="#94A3B8", labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748B")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    if filtered_rows:
        st.dataframe(list(reversed(filtered_rows)), use_container_width=True)
        c1, c2 = st.columns([1.2, 0.8])
        c1.download_button(
            "Download Filtered Session History CSV",
            data=session_history_to_csv_text(filtered_rows),
            file_name="rppg_session_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if c2.button("Clear Session History", use_container_width=True):
            history_path.unlink(missing_ok=True)
            st.rerun()
    else:
        st.info("No matching measurement sessions saved yet. Complete a 30-second check in Live Estimator, Telemedicine, or Validation.")
