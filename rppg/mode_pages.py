"""Dedicated Streamlit UI renderers for Home, Telemedicine, Elderly, and Fitness modes."""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from rppg.camera import VideoSource, estimate_fps_from_timestamps, parse_source
from rppg.estimator import MeasurementResult, MeasurementSession, RPPGPipeline, snr_db_to_confidence
from rppg.fitness import (
    CUSTOM_ACTIVITY_CATEGORY,
    EXERCISE_CATEGORIES,
    PERCEIVED_INTENSITIES,
    RecoverySample,
    append_fitness_session,
    append_resting_baseline,
    build_breathing_pacer_html,
    build_exercise_config,
    build_exercise_recovery_figure,
    build_fitness_history_trends_figure,
    build_fitness_summary_csv_text,
    build_fitness_summary_pdf_bytes,
    build_recovery_interpretation,
    build_seven_day_resting_figure,
    compare_resting_baseline,
    compare_same_activity_sessions,
    compute_actual_exercise_duration_sec,
    compute_exercise_recovery_metrics,
    compute_seven_day_resting_trend,
    create_fitness_session_record,
    create_resting_baseline_record,
    default_exercise_config,
    default_fitness_history_path,
    default_resting_baselines_path,
    filter_fitness_sessions,
    fitness_history_to_csv_text,
    format_duration_human,
    format_fitness_history_entry_line,
    format_opt_bpm,
    get_exercise_context_explanation,
    is_valid_recovery_reading,
    load_fitness_sessions,
    load_resting_baselines,
    metrics_and_samples_from_history_record,
    summarize_fitness_signal_quality,
)
from rppg.modes import (
    ElderlyMonitor,
    append_session_history,
    build_telemedicine_csv_text,
    build_telemedicine_pdf_bytes,
    compute_hrv_rmssd_ms,
    estimate_breathing_rate_bpm,
    load_session_history,
    low_bandwidth_params,
    session_history_to_csv_text,
    simulate_low_bandwidth_frame,
    snr_db_to_bar_ratio,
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
        "elderly_entries": [],
        "elderly_alert": None,
        "fitness_before_bpm": None,
        "fitness_before_confidence": None,
        "fitness_before_confidence_level": "",
        "fitness_before_timestamp": "",
        "fitness_exercise_active": False,
        "fitness_exercise_started_epoch": None,
        "fitness_exercise_completed_epoch": None,
        "fitness_recovery_points": [],
        "fitness_recovery_samples": [],
        "fitness_excl_low_conf": 0,
        "fitness_excl_motion": 0,
        "fitness_excl_other": 0,
        "fitness_baseline_fail_msg": "",
        "fitness_saved_session_id": "",
        "fitness_saved_sample_count": -1,
        "fitness_running_owner": "recovery",
        "breathing_pacer_state": "idle",
        "breathing_started_epoch": None,
        "breathing_accumulated_sec": 0.0,
        "resting_latest_record": None,
        "resting_fail_msg": "",
        "fitness_exercise_config": default_exercise_config(),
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

    if st.session_state.running and st.session_state.get("fitness_running_owner", "recovery") == "recovery":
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
                if (
                    not is_baseline
                    and len(rec_samples) >= 3
                    and st.session_state.get("fitness_saved_sample_count", -1) != len(rec_samples)
                ):
                    fin_metrics = compute_exercise_recovery_metrics(
                        baseline_bpm=st.session_state.fitness_before_bpm,
                        baseline_confidence=st.session_state.fitness_before_confidence,
                        baseline_confidence_level=st.session_state.fitness_before_confidence_level,
                        baseline_timestamp=st.session_state.fitness_before_timestamp,
                        samples=rec_samples,
                        excluded_low_confidence=st.session_state.fitness_excl_low_conf,
                        excluded_motion=st.session_state.fitness_excl_motion,
                        excluded_other=st.session_state.fitness_excl_other,
                    )
                    fin_dur = compute_actual_exercise_duration_sec(
                        st.session_state.get("fitness_exercise_started_epoch"),
                        st.session_state.get("fitness_exercise_completed_epoch"),
                    )
                    saved_fin = _persist_completed_fitness_session(
                        repo_root=eff_root,
                        metrics=fin_metrics,
                        samples=rec_samples,
                        cfg=cfg,
                        actual_duration_sec=fin_dur,
                    )
                    st.session_state.fitness_saved_session_id = str(saved_fin["session_id"])
                    st.session_state.fitness_saved_sample_count = len(rec_samples)
                if temp_upload_path is not None and temp_upload_path.exists():
                    temp_upload_path.unlink(missing_ok=True)
    else:
        video_ph.info("Click **Start Home Monitoring** to log a BPM reading every minute.")
        if st.session_state.elderly_alert:
            alert_ph.error(st.session_state.elderly_alert)
        if st.session_state.elderly_entries:
            table_ph.dataframe(st.session_state.elderly_entries, use_container_width=True)


def _render_fitness_exercise_config() -> Dict[str, object]:
    """Render compact Exercise Configuration controls above Exercise Stage and persist to session_state."""
    saved = dict(st.session_state.get("fitness_exercise_config") or default_exercise_config())
    cat_options = list(EXERCISE_CATEGORIES.keys())
    saved_cat = str(saved.get("category") or "MODERATE CARDIO")
    cat_idx = cat_options.index(saved_cat) if saved_cat in cat_options else 0

    st.markdown("**Exercise Configuration**")
    col_cat, col_act, col_dur, col_int = st.columns([1.25, 1.25, 0.85, 0.95])

    category = col_cat.selectbox(
        "Exercise Category",
        options=cat_options,
        index=cat_idx,
        key="fitness_cfg_category",
    )

    custom_val = str(saved.get("custom_activity") or "")
    specific_val = str(saved.get("exercise") or "")
    if category == CUSTOM_ACTIVITY_CATEGORY:
        custom_val = col_act.text_input(
            "Custom Activity",
            value=custom_val,
            placeholder="e.g. Swimming, Rowing",
            key="fitness_cfg_custom_activity",
        )
    else:
        act_options = list(EXERCISE_CATEGORIES[category])
        act_idx = act_options.index(specific_val) if specific_val in act_options else 0
        specific_val = col_act.selectbox(
            "Specific Exercise",
            options=act_options,
            index=act_idx,
            key="fitness_cfg_specific_exercise",
        )

    saved_dur = int(saved.get("duration_min") or 20)
    duration_min = int(
        col_dur.number_input(
            "Duration (min)",
            min_value=1,
            max_value=60,
            value=max(1, min(60, saved_dur)),
            step=1,
            key="fitness_cfg_duration_min",
        )
    )

    saved_int = str(saved.get("intensity") or "Moderate")
    int_idx = PERCEIVED_INTENSITIES.index(saved_int) if saved_int in PERCEIVED_INTENSITIES else 1
    intensity = col_int.selectbox(
        "Perceived Intensity",
        options=PERCEIVED_INTENSITIES,
        index=int_idx,
        key="fitness_cfg_intensity",
    )

    cfg = build_exercise_config(
        category=category,
        selected_exercise=specific_val,
        custom_activity=custom_val,
        duration_min=duration_min,
        intensity=intensity,
    )
    st.session_state.fitness_exercise_config = cfg
    st.caption(
        f"Configured: **{cfg['exercise']}** ({cfg['category']}) • {cfg['duration_min']} min • {cfg['intensity']}"
    )
    return cfg


def _persist_completed_fitness_session(
    *,
    repo_root: Path,
    metrics,
    samples: List[RecoverySample],
    cfg: Dict[str, object],
    actual_duration_sec: Optional[float],
) -> Dict[str, object]:
    """Append Fitness session to fitness_sessions.json and a summary row to session_history.csv."""
    rec = create_fitness_session_record(
        metrics=metrics,
        samples=samples,
        config=cfg,
        actual_duration_sec=actual_duration_sec,
    )
    saved = append_fitness_session(default_fitness_history_path(repo_root), rec)

    # Reuse existing session_history.csv summary table without overwriting prior sessions
    summary_bpm = metrics.baseline_bpm if metrics.baseline_bpm is not None else metrics.peak_after_bpm
    if summary_bpm is not None:
        qual_label, _ = summarize_fitness_signal_quality(metrics)
        res = MeasurementResult(
            status="completed" if metrics.sufficient_data else "partial",
            final_bpm=float(summary_bpm),
            bpm_min=metrics.baseline_bpm if metrics.baseline_bpm is not None else summary_bpm,
            bpm_max=metrics.peak_after_bpm if metrics.peak_after_bpm is not None else summary_bpm,
            confidence_level=qual_label,
            clean_seconds=float(metrics.valid_points_count),
            elapsed_seconds=float(actual_duration_sec or 0.0),
            segments=(),
        )
        append_session_history(
            repo_root / "sessions" / "session_history.csv",
            mode="Fitness / Wellness",
            result=res,
            method_used=f"{cfg.get('exercise', '')} ({cfg.get('intensity', '')})",
            session_id=str(saved["session_id"]),
        )
    return saved


def _render_exercise_recovery_tab(
    *,
    eff_root: Path,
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
    """Tab 1: Exercise-aware Before vs After recovery tracking & session dashboard."""
    cfg = _render_fitness_exercise_config()

    stage = st.radio(
        "Exercise Stage",
        ("1. Measure Before Exercise (Baseline)", "2. Record After Exercise (Recovery Curve)"),
        horizontal=True,
    )

    # Compact activity transition controls (start exercise after baseline -> mark completion for Stage 2 timing)
    w1, w2, w3 = st.columns([1.15, 1.15, 1.3])
    if w1.button("Start Exercise", use_container_width=True, key="fitness_start_ex_btn"):
        st.session_state.fitness_exercise_started_epoch = time.time()
        st.session_state.fitness_exercise_completed_epoch = None
        st.session_state.fitness_exercise_active = True
        st.session_state.running = False
        st.rerun()
    if w2.button("Finish Exercise (Start Recovery Clock)", use_container_width=True, key="fitness_finish_ex_btn"):
        st.session_state.fitness_exercise_completed_epoch = time.time()
        st.session_state.fitness_exercise_active = False
        st.rerun()
    with w3:
        if st.session_state.fitness_exercise_active and st.session_state.fitness_exercise_started_epoch:
            active_s = max(0.0, time.time() - float(st.session_state.fitness_exercise_started_epoch))
            st.info(f"Activity timer active ({active_s:.0f}s elapsed). Click **Finish Exercise** when done.")
        elif st.session_state.fitness_exercise_completed_epoch is not None:
            since_done = max(0.0, time.time() - float(st.session_state.fitness_exercise_completed_epoch))
            st.success(f"Exercise completed {since_done:.0f}s ago — ready for Stage 2 recovery.")
        elif st.session_state.fitness_before_bpm is not None:
            st.caption("Baseline captured. Perform your activity, or click **Start Exercise** to time it.")
        else:
            st.caption("Measure Stage 1 baseline first, then perform your selected activity.")

    c1, c2, c3 = st.columns(3)
    if c1.button("Start Stage Measurement", type="primary", use_container_width=True):
        if stage.startswith("1."):
            st.session_state.fitness_baseline_fail_msg = ""
        else:
            st.session_state.fitness_recovery_points = []
            st.session_state.fitness_recovery_samples = []
            st.session_state.fitness_excl_low_conf = 0
            st.session_state.fitness_excl_motion = 0
            st.session_state.fitness_excl_other = 0
            st.session_state.fitness_saved_session_id = ""
            st.session_state.fitness_saved_sample_count = -1
            if st.session_state.fitness_exercise_completed_epoch is None:
                st.session_state.fitness_exercise_completed_epoch = time.time()
            st.session_state.fitness_exercise_active = False
        st.session_state.fitness_running_owner = "recovery"
        st.session_state.running = True
    if c2.button("Stop", use_container_width=True, key="fitness_rec_stop_btn"):
        st.session_state.running = False
    if c3.button("Reset Comparison", use_container_width=True, key="fitness_rec_reset_btn"):
        st.session_state.fitness_before_bpm = None
        st.session_state.fitness_before_confidence = None
        st.session_state.fitness_before_confidence_level = ""
        st.session_state.fitness_before_timestamp = ""
        st.session_state.fitness_exercise_active = False
        st.session_state.fitness_exercise_started_epoch = None
        st.session_state.fitness_exercise_completed_epoch = None
        st.session_state.fitness_recovery_points = []
        st.session_state.fitness_recovery_samples = []
        st.session_state.fitness_excl_low_conf = 0
        st.session_state.fitness_excl_motion = 0
        st.session_state.fitness_excl_other = 0
        st.session_state.fitness_baseline_fail_msg = ""
        st.session_state.fitness_saved_session_id = ""
        st.session_state.fitness_saved_sample_count = -1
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

    if st.session_state.running and st.session_state.get("fitness_running_owner", "recovery") == "recovery":
        if selected_source is None:
            st.error("Select a valid camera, stream, or video in the sidebar.")
            st.session_state.running = False
        else:
            is_baseline = stage.startswith("1.")
            meas = MeasurementSession(target_clean_sec=30.0, max_total_sec=60.0, min_segment_snr_db=min_seg_snr_db)
            if is_baseline:
                meas.start()
            elif st.session_state.fitness_exercise_completed_epoch is None:
                st.session_state.fitness_exercise_completed_epoch = time.time()

            last_ui_ts: Optional[float] = None
            first_pkt_ts: Optional[float] = None
            capture_start_wall = time.time()
            completed_epoch = float(st.session_state.fitness_exercise_completed_epoch or capture_start_wall)
            rec_pts: List[Tuple[float, float]] = list(st.session_state.fitness_recovery_points)
            rec_samples: List[RecoverySample] = list(st.session_state.fitness_recovery_samples)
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
                        if first_pkt_ts is None:
                            first_pkt_ts = float(pkt.timestamp)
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
                                res = meas.result
                                if res and res.status == "completed" and res.final_bpm is not None:
                                    kept_confs = [snr_db_to_confidence(s.snr_db) for s in res.segments if s.kept]
                                    base_conf = float(np.mean(kept_confs)) if kept_confs else float(out.estimate.confidence)
                                    st.session_state.fitness_before_bpm = float(res.final_bpm)
                                    st.session_state.fitness_before_confidence = base_conf
                                    st.session_state.fitness_before_confidence_level = res.confidence_level
                                    st.session_state.fitness_before_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                    st.session_state.fitness_baseline_fail_msg = ""
                                else:
                                    reason_txt = res.failure_reason if res and res.failure_reason else "insufficient clean readings"
                                    st.session_state.fitness_baseline_fail_msg = (
                                        f"Baseline measurement failed ({reason_txt}). Hold still under steady light and retry Stage 1."
                                    )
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
                                elapsed_after_ex = max(0.0, capture_start_wall - completed_epoch) + max(
                                    0.0, float(pkt.timestamp) - float(first_pkt_ts)
                                )
                                is_valid, rej_reason = is_valid_recovery_reading(out)
                                if is_valid and out.estimate.bpm is not None:
                                    t_stamp = round(elapsed_after_ex, 1)
                                    val_bpm = float(out.estimate.bpm)
                                    rec_samples.append(
                                        RecoverySample(
                                            elapsed_sec=t_stamp,
                                            bpm=val_bpm,
                                            confidence=float(out.estimate.confidence),
                                            timestamp_epoch=time.time(),
                                        )
                                    )
                                    rec_pts.append((t_stamp, val_bpm))
                                    st.session_state.fitness_recovery_samples = rec_samples
                                    st.session_state.fitness_recovery_points = rec_pts
                                else:
                                    if rej_reason == "low_confidence":
                                        st.session_state.fitness_excl_low_conf += 1
                                    elif rej_reason == "motion_corrupted":
                                        st.session_state.fitness_excl_motion += 1
                                    else:
                                        st.session_state.fitness_excl_other += 1

                                live_metrics = compute_exercise_recovery_metrics(
                                    baseline_bpm=st.session_state.fitness_before_bpm,
                                    baseline_confidence=st.session_state.fitness_before_confidence,
                                    baseline_confidence_level=st.session_state.fitness_before_confidence_level,
                                    baseline_timestamp=st.session_state.fitness_before_timestamp,
                                    samples=rec_samples,
                                    excluded_low_confidence=st.session_state.fitness_excl_low_conf,
                                    excluded_motion=st.session_state.fitness_excl_motion,
                                    excluded_other=st.session_state.fitness_excl_other,
                                )
                                fig = build_exercise_recovery_figure(live_metrics, rec_samples)
                                curve_ph.pyplot(fig, use_container_width=True)
                                plt.close(fig)
                                prog_ph.info(
                                    f"Recovery clock: **{elapsed_after_ex:.0f}s** since exercise completion | "
                                    f"Valid points: **{len(rec_samples)}** | Excluded (motion/low-conf): **{live_metrics.excluded_points_count}**"
                                    + (f" (latest excluded: `{rej_reason}`)" if not is_valid else "")
                                )

                        if src.source_kind == "file":
                            time.sleep(min(0.04, 0.5 / (src.effective_fps or 25.0)))
            except Exception as exc:
                st.error(f"Stream error: {exc}")
            finally:
                st.session_state.running = False
                if (
                    not is_baseline
                    and len(rec_samples) >= 3
                    and st.session_state.get("fitness_saved_sample_count", -1) != len(rec_samples)
                ):
                    fin_metrics = compute_exercise_recovery_metrics(
                        baseline_bpm=st.session_state.fitness_before_bpm,
                        baseline_confidence=st.session_state.fitness_before_confidence,
                        baseline_confidence_level=st.session_state.fitness_before_confidence_level,
                        baseline_timestamp=st.session_state.fitness_before_timestamp,
                        samples=rec_samples,
                        excluded_low_confidence=st.session_state.fitness_excl_low_conf,
                        excluded_motion=st.session_state.fitness_excl_motion,
                        excluded_other=st.session_state.fitness_excl_other,
                    )
                    fin_dur = compute_actual_exercise_duration_sec(
                        st.session_state.get("fitness_exercise_started_epoch"),
                        st.session_state.get("fitness_exercise_completed_epoch"),
                    )
                    saved_fin = _persist_completed_fitness_session(
                        repo_root=eff_root,
                        metrics=fin_metrics,
                        samples=rec_samples,
                        cfg=cfg,
                        actual_duration_sec=fin_dur,
                    )
                    st.session_state.fitness_saved_session_id = str(saved_fin["session_id"])
                    st.session_state.fitness_saved_sample_count = len(rec_samples)
                if temp_upload_path is not None and temp_upload_path.exists():
                    temp_upload_path.unlink(missing_ok=True)
    else:
        video_ph.info("Capture Stage 1 (Before Exercise), complete your activity, then record Stage 2 past 60s for 1-minute HRR.")
        idle_metrics = compute_exercise_recovery_metrics(
            baseline_bpm=st.session_state.fitness_before_bpm,
            baseline_confidence=st.session_state.fitness_before_confidence,
            baseline_confidence_level=st.session_state.fitness_before_confidence_level,
            baseline_timestamp=st.session_state.fitness_before_timestamp,
            samples=st.session_state.fitness_recovery_samples,
            excluded_low_confidence=st.session_state.fitness_excl_low_conf,
            excluded_motion=st.session_state.fitness_excl_motion,
            excluded_other=st.session_state.fitness_excl_other,
        )
        fig = build_exercise_recovery_figure(idle_metrics, st.session_state.fitness_recovery_samples)
        curve_ph.pyplot(fig, use_container_width=True)
        plt.close(fig)

    if st.session_state.get("fitness_baseline_fail_msg"):
        st.error(st.session_state.fitness_baseline_fail_msg)

    metrics = compute_exercise_recovery_metrics(
        baseline_bpm=st.session_state.fitness_before_bpm,
        baseline_confidence=st.session_state.fitness_before_confidence,
        baseline_confidence_level=st.session_state.fitness_before_confidence_level,
        baseline_timestamp=st.session_state.fitness_before_timestamp,
        samples=st.session_state.fitness_recovery_samples,
        excluded_low_confidence=st.session_state.fitness_excl_low_conf,
        excluded_motion=st.session_state.fitness_excl_motion,
        excluded_other=st.session_state.fitness_excl_other,
    )

    actual_duration_sec = compute_actual_exercise_duration_sec(
        st.session_state.get("fitness_exercise_started_epoch"),
        st.session_state.get("fitness_exercise_completed_epoch"),
    )
    qual_label, qual_detail = summarize_fitness_signal_quality(metrics)

    st.divider()
    st.markdown("#### Exercise Recovery Dashboard")

    # Row 1: Core cardiovascular recovery metrics
    m1, m2, m3, m4 = st.columns(4)
    if metrics.baseline_bpm is not None:
        conf_txt = (
            f"{metrics.baseline_confidence_level} ({metrics.baseline_confidence * 100:.0f}%)"
            if metrics.baseline_confidence is not None
            else metrics.baseline_confidence_level or "Recorded"
        )
        m1.metric("Baseline BPM", f"{metrics.baseline_bpm:.1f} BPM", delta=conf_txt, delta_color="off")
    else:
        m1.metric("Baseline BPM", "--")

    if metrics.peak_after_bpm is not None and metrics.peak_time_sec is not None:
        delta_vs_base = (
            f"{metrics.exercise_delta_bpm:+.1f} BPM vs baseline"
            if metrics.exercise_delta_bpm is not None
            else f"@ {metrics.peak_time_sec:.0f}s post-exercise"
        )
        m2.metric("Observed Peak BPM", f"{metrics.peak_after_bpm:.1f} BPM", delta=delta_vs_base, delta_color="off")
    else:
        m2.metric("Observed Peak BPM", "--")

    if metrics.bpm_at_60s is not None and metrics.bpm_at_60s_time_sec is not None:
        m3.metric("BPM at ~1 Minute", f"{metrics.bpm_at_60s:.1f} BPM", delta=f"@ {metrics.bpm_at_60s_time_sec:.0f}s", delta_color="off")
    else:
        m3.metric("BPM at ~1 Minute", "--")

    if metrics.hrr_1min_bpm is not None:
        m4.metric("1-Min HRR", f"{metrics.hrr_1min_bpm:.1f} BPM", delta="Peak minus ~60s BPM", delta_color="off")
    else:
        m4.metric("1-Min HRR", "--")

    # Row 2: Activity & quality context metrics (7-item summary completed)
    s1, s2, s3 = st.columns(3)
    s1.metric(
        "Actual Exercise Duration",
        format_duration_human(actual_duration_sec),
        delta=f"Planned: {cfg['duration_min']} min",
        delta_color="off",
    )
    s2.metric(
        "Activity & Intensity",
        str(cfg["exercise"]),
        delta=f"{cfg['category']} • {cfg['intensity']}",
        delta_color="off",
    )
    s3.metric(
        "Signal Quality",
        qual_label,
        delta=qual_detail[:52] + ("..." if len(qual_detail) > 52 else ""),
        delta_color="off",
    )

    if metrics.baseline_timestamp:
        st.caption(f"Baseline captured at `{metrics.baseline_timestamp}` • Full signal quality detail: {qual_detail}")

    # Recovery Interpretation Section (cautious, non-diagnostic)
    interp_title, interp_bullets = build_recovery_interpretation(
        metrics,
        cfg,
        actual_duration_sec=actual_duration_sec,
    )
    st.markdown(f"**Recovery Interpretation — {interp_title}**")
    interp_md = "\n".join(f"- {b}" for b in interp_bullets)
    if st.session_state.fitness_recovery_samples and not metrics.sufficient_data:
        st.warning(interp_md)
    else:
        st.info(interp_md)

    if metrics.baseline_bpm is not None and not st.session_state.fitness_recovery_samples:
        summary_ph.success(f"Resting Baseline (Before Exercise): **{metrics.baseline_bpm:.1f} BPM**. Complete your activity, then record Stage 2!")

    st.caption(get_exercise_context_explanation(cfg))

    # Downloadable Session Summary (PDF with Recovery Graph + CSV) & Session History Save
    if metrics.baseline_bpm is not None or st.session_state.fitness_recovery_samples:
        now_stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pdf_bytes = build_fitness_summary_pdf_bytes(
            metrics=metrics,
            samples=st.session_state.fitness_recovery_samples,
            config=cfg,
            actual_duration_sec=actual_duration_sec,
            date_str=now_stamp,
        )
        csv_text = build_fitness_summary_csv_text(
            metrics=metrics,
            samples=st.session_state.fitness_recovery_samples,
            config=cfg,
            actual_duration_sec=actual_duration_sec,
            date_str=now_stamp,
        )
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "Download Session Summary (PDF + Graph)",
            data=pdf_bytes,
            file_name=f"fitness_recovery_summary_{file_stamp}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        d2.download_button(
            "Download Recovery Data (CSV)",
            data=csv_text,
            file_name=f"fitness_recovery_data_{file_stamp}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        already_saved = bool(
            st.session_state.get("fitness_saved_session_id")
            and st.session_state.get("fitness_saved_sample_count") == len(st.session_state.fitness_recovery_samples)
        )
        if already_saved:
            d3.success(f"Saved: `{st.session_state.fitness_saved_session_id}`")
        else:
            if d3.button("Save Session to History", type="primary", use_container_width=True, key="fitness_save_history_btn"):
                saved_btn = _persist_completed_fitness_session(
                    repo_root=eff_root,
                    metrics=metrics,
                    samples=st.session_state.fitness_recovery_samples,
                    cfg=cfg,
                    actual_duration_sec=actual_duration_sec,
                )
                st.session_state.fitness_saved_session_id = str(saved_btn["session_id"])
                st.session_state.fitness_saved_sample_count = len(st.session_state.fitness_recovery_samples)
                st.rerun()


def _render_guided_breathing_tab() -> None:
    """Tab 2: Animated dark-theme guided breathing pacer (Start / Pause / Stop)."""
    st.markdown("#### Guided Breathing Pacer")
    st.caption(
        "Visual breath-pacing aid (default 5.5 s inhalation / 5.5 s exhalation) to support calm, steady breathing."
    )

    c_in, c_ex = st.columns(2)
    inhale_sec = float(
        c_in.slider("Inhalation duration (s)", min_value=3.0, max_value=8.0, value=5.5, step=0.5, key="breath_inhale_slider")
    )
    exhale_sec = float(
        c_ex.slider("Exhalation duration (s)", min_value=3.0, max_value=8.0, value=5.5, step=0.5, key="breath_exhale_slider")
    )

    b_start, b_pause, b_stop = st.columns(3)
    cur_state = str(st.session_state.get("breathing_pacer_state", "idle"))
    if b_start.button("Start" if cur_state != "paused" else "Resume", type="primary", use_container_width=True, key="breath_start_btn"):
        if cur_state != "running":
            st.session_state.breathing_started_epoch = time.time()
            st.session_state.breathing_pacer_state = "running"
            st.rerun()
    if b_pause.button("Pause", use_container_width=True, key="breath_pause_btn"):
        if cur_state == "running" and st.session_state.get("breathing_started_epoch") is not None:
            dt = max(0.0, time.time() - float(st.session_state.breathing_started_epoch))
            st.session_state.breathing_accumulated_sec = float(st.session_state.get("breathing_accumulated_sec", 0.0)) + dt
        st.session_state.breathing_started_epoch = None
        st.session_state.breathing_pacer_state = "paused"
        st.rerun()
    if b_stop.button("Stop", use_container_width=True, key="breath_stop_btn"):
        st.session_state.breathing_started_epoch = None
        st.session_state.breathing_accumulated_sec = 0.0
        st.session_state.breathing_pacer_state = "idle"
        st.rerun()

    acc_sec = float(st.session_state.get("breathing_accumulated_sec", 0.0))
    if st.session_state.get("breathing_pacer_state") == "running" and st.session_state.get("breathing_started_epoch") is not None:
        acc_sec += max(0.0, time.time() - float(st.session_state.breathing_started_epoch))

    pacer_html = build_breathing_pacer_html(
        inhale_sec=inhale_sec,
        exhale_sec=exhale_sec,
        state=str(st.session_state.get("breathing_pacer_state", "idle")),
        accumulated_sec=acc_sec,
    )
    components.html(pacer_html, height=415)

    st.info(
        "**Observational & Evidence Note:** Guided breathing pacing helps you maintain an even breath cadence "
        f"({inhale_sec:.1f}s in / {exhale_sec:.1f}s out). Any change in camera-estimated BPM before or after breathing "
        "does **not** prove stress reduction, and beat-to-beat HRV is not displayed here unless reliably supported by clean systolic beat intervals."
    )


def _render_resting_baseline_tab(
    *,
    eff_root: Path,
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
    """Tab 3: Resting Baseline heart-rate measurement, comparison vs usual, and 7-day valid trend."""
    st.markdown("#### Resting Baseline Assessment")
    st.caption(
        "Record a calm, seated 30-second clean resting heart-rate session and compare it descriptively against your previous valid baselines."
    )

    rb1, rb2 = st.columns(2)
    if rb1.button("Start Resting Baseline Measurement (30s Clean)", type="primary", use_container_width=True, key="rest_start_btn"):
        st.session_state.resting_fail_msg = ""
        st.session_state.fitness_running_owner = "baseline"
        st.session_state.running = True
    if rb2.button("Stop Measurement", use_container_width=True, key="rest_stop_btn"):
        st.session_state.running = False

    col_v, col_m = st.columns([1.2, 1.0])
    with col_v:
        video_ph = st.empty()
        guidance_ph = st.empty()
        prog_ph = st.empty()
    with col_m:
        bpm_ph = st.empty()
        status_ph = st.empty()

    rest_path = default_resting_baselines_path(eff_root)

    if st.session_state.running and st.session_state.get("fitness_running_owner") == "baseline":
        if selected_source is None:
            st.error("Select a valid camera, stream, or video in the sidebar.")
            st.session_state.running = False
        else:
            meas = MeasurementSession(target_clean_sec=30.0, max_total_sec=60.0, min_segment_snr_db=min_seg_snr_db)
            meas.start()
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
                        if not st.session_state.running or st.session_state.get("fitness_running_owner") != "baseline":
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

                        m_state = meas.update(out)
                        if m_state in ("completed", "failed"):
                            res = meas.result
                            if res and res.status == "completed" and res.final_bpm is not None:
                                kept_snrs = [s.snr_db for s in res.segments if s.kept]
                                kept_confs = [snr_db_to_confidence(snr) for snr in kept_snrs]
                                mean_snr = float(np.mean(kept_snrs)) if kept_snrs else out.estimate.snr_db
                                mean_conf = float(np.mean(kept_confs)) if kept_confs else float(out.estimate.confidence)
                                existing_r = load_resting_baselines(rest_path)
                                rec = create_resting_baseline_record(
                                    resting_bpm=res.final_bpm,
                                    bpm_min=res.bpm_min,
                                    bpm_max=res.bpm_max,
                                    confidence=mean_conf,
                                    confidence_level=res.confidence_level,
                                    mean_snr_db=mean_snr,
                                    clean_seconds=res.clean_seconds,
                                    method_used=dominant_method_from_result(res),
                                    existing_ids=[str(x.get("session_id", "")) for x in existing_r],
                                )
                                saved_rec = append_resting_baseline(rest_path, rec)
                                st.session_state.resting_latest_record = saved_rec
                                st.session_state.resting_fail_msg = ""
                                append_session_history(
                                    eff_root / "sessions" / "session_history.csv",
                                    mode="Fitness - Resting Baseline",
                                    result=res,
                                    mean_snr_db=mean_snr,
                                    method_used=dominant_method_from_result(res),
                                    session_id=str(saved_rec["session_id"]),
                                )
                            else:
                                reason = res.failure_reason if res and res.failure_reason else "insufficient clean readings"
                                st.session_state.resting_fail_msg = (
                                    f"Could not capture a reliable resting baseline ({reason}). Sit still under even lighting and retry."
                                )
                            st.session_state.running = False
                            st.rerun()

                        if should_refresh_fn(pkt.timestamp, last_ui_ts, 1.0):
                            last_ui_ts = pkt.timestamp
                            render_bpm_fn(bpm_ph, out)
                            render_guidance_fn(guidance_ph, out.guidance, out.quality)
                            pct = float(np.clip(meas.clean_seconds / meas.target_clean_sec, 0.0, 1.0))
                            prog_ph.progress(pct, text=f"Measuring resting baseline: {meas.clean_seconds:.1f}s / 30.0s clean")

                        if src.source_kind == "file":
                            time.sleep(min(0.04, 0.5 / (src.effective_fps or 25.0)))
            except Exception as exc:
                st.error(f"Stream error: {exc}")
            finally:
                st.session_state.running = False
                if temp_upload_path is not None and temp_upload_path.exists():
                    temp_upload_path.unlink(missing_ok=True)
    else:
        video_ph.info("Sit still in even lighting and click **Start Resting Baseline Measurement (30s Clean)**.")

    if st.session_state.get("resting_fail_msg"):
        st.error(st.session_state.resting_fail_msg)

    all_resting = load_resting_baselines(rest_path)
    today_iso = datetime.now().strftime("%Y-%m-%d")
    today_candidates = [
        r for r in all_resting
        if bool(r.get("is_valid", False)) and str(r.get("date") or str(r.get("date_time", ""))[:10]) == today_iso
    ]
    latest_today = st.session_state.get("resting_latest_record")
    if latest_today is None and today_candidates:
        latest_today = today_candidates[-1]

    cmp = compare_resting_baseline(latest_today, all_resting)
    trend = compute_seven_day_resting_trend(all_resting)

    st.divider()
    r_m1, r_m2, r_m3, r_m4 = st.columns(4)
    r_m1.metric("Today's Resting BPM", f"{cmp['today_bpm']:.1f} BPM" if cmp["today_bpm"] is not None else "--")
    r_m2.metric("Descriptive Status", cmp["status_label"])
    r_m3.metric(
        "Usual Valid Average",
        f"{cmp['usual_mean_bpm']:.1f} BPM" if cmp["usual_mean_bpm"] is not None else "--",
        delta=(f"{cmp['delta_bpm']:+.1f} BPM today" if cmp["delta_bpm"] is not None else None),
        delta_color="off",
    )
    r_m4.metric("Valid Days (Last 7d)", f"{trend['valid_day_count']} / 7")

    status_ph.info(f"**Comparison & Quality Qualification:** {cmp['quality_qualification']}")
    st.caption("Observational comparison only — does not compute a medical readiness score or diagnose fatigue.")

    if trend["show_trend"]:
        fig_7d = build_seven_day_resting_figure(trend)
        st.pyplot(fig_7d, use_container_width=True)
        plt.close(fig_7d)
    else:
        st.info(trend["message"])

    if all_resting:
        with st.expander(f"Saved Resting Baseline History ({len(all_resting)} records)", expanded=False):
            st.dataframe(list(reversed(all_resting)), use_container_width=True)


def render_fitness_page(
    *,
    repo_root: Optional[Path] = None,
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
    """Fitness / Wellness mode with Exercise Recovery, Guided Breathing, and Resting Baseline tabs."""
    _init_mode_state()
    eff_root = repo_root or Path(__file__).resolve().parent.parent
    st.subheader("Fitness / Wellness Mode")
    st.caption(
        "Contactless heart-rate recovery tracking, paced breathing visual guidance, and observational resting baseline comparisons."
    )

    tab_recovery, tab_breathing, tab_baseline = st.tabs(
        [
            "1. EXERCISE RECOVERY",
            "2. GUIDED BREATHING",
            "3. RESTING BASELINE",
        ]
    )

    with tab_recovery:
        _render_exercise_recovery_tab(
            eff_root=eff_root,
            selected_source=selected_source,
            temp_upload_path=temp_upload_path,
            motion_high_thr=motion_high_thr,
            motion_low_thr=motion_low_thr,
            min_seg_snr_db=min_seg_snr_db,
            max_jump_bpm_per_sec=max_jump_bpm_per_sec,
            draw_overlay_fn=draw_overlay_fn,
            render_bpm_fn=render_bpm_fn,
            render_guidance_fn=render_guidance_fn,
            should_refresh_fn=should_refresh_fn,
        )

    with tab_breathing:
        _render_guided_breathing_tab()

    with tab_baseline:
        _render_resting_baseline_tab(
            eff_root=eff_root,
            selected_source=selected_source,
            temp_upload_path=temp_upload_path,
            motion_high_thr=motion_high_thr,
            motion_low_thr=motion_low_thr,
            min_seg_snr_db=min_seg_snr_db,
            max_jump_bpm_per_sec=max_jump_bpm_per_sec,
            draw_overlay_fn=draw_overlay_fn,
            render_bpm_fn=render_bpm_fn,
            render_guidance_fn=render_guidance_fn,
            should_refresh_fn=should_refresh_fn,
        )


def _render_exercise_recovery_history_tab(repo_root: Path) -> None:
    """Render Exercise Recovery session history with filters, same-activity comparison, trends, and details."""
    fit_path = default_fitness_history_path(repo_root)
    all_sessions = load_fitness_sessions(fit_path)

    st.caption(
        "Exercise recovery records are saved append-only in `sessions/fitness_sessions.json` "
        "(with summary rows in `sessions/session_history.csv`) — previous records are never overwritten."
    )

    if not all_sessions:
        st.info("No Exercise Recovery sessions saved yet. Complete a session in **Fitness / Wellness** and click **Save Session to History** (or finish a Stage 2 recording).")
        return

    # Filters: exercise category, exercise name, and date
    f1, f2, f3 = st.columns(3)
    cats_present = sorted({str(s.get("exercise_category", "")).strip() for s in all_sessions if s.get("exercise_category")})
    sel_cat = f1.selectbox("Filter by Exercise Category", ["All"] + cats_present, key="fit_hist_cat_filter")

    pool_for_names = (
        all_sessions
        if sel_cat == "All"
        else [s for s in all_sessions if str(s.get("exercise_category", "")) == sel_cat]
    )
    names_present = sorted({str(s.get("exercise_name", "")).strip() for s in pool_for_names if s.get("exercise_name")})
    sel_name = f2.selectbox("Filter by Exercise Name", ["All"] + names_present, key="fit_hist_name_filter")

    dates_present = sorted(
        {str(s.get("date") or str(s.get("date_time", ""))[:10]).strip() for s in all_sessions if (s.get("date") or s.get("date_time"))},
        reverse=True,
    )
    sel_date = f3.selectbox("Filter by Date", ["All"] + dates_present, key="fit_hist_date_filter")

    filtered = filter_fitness_sessions(
        all_sessions,
        category=sel_cat,
        exercise_name=sel_name,
        date_str=sel_date,
    )

    if not filtered:
        st.warning("No Exercise Recovery sessions match the selected filters.")
        return

    def _valid_nums(key: str) -> List[float]:
        vals: List[float] = []
        for s in filtered:
            v = s.get(key)
            if v is not None and v != "":
                try:
                    fv = float(v)
                    if np.isfinite(fv):
                        vals.append(fv)
                except (TypeError, ValueError):
                    pass
        return vals

    base_vals = _valid_nums("baseline_bpm")
    peak_vals = _valid_nums("peak_bpm")
    hrr_vals = _valid_nums("one_minute_hrr")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matching Sessions", len(filtered))
    k2.metric("Mean Baseline BPM", f"{np.mean(base_vals):.1f} BPM" if base_vals else "--")
    k3.metric("Mean Observed Peak", f"{np.mean(peak_vals):.1f} BPM" if peak_vals else "--")
    k4.metric("Mean 1-Min HRR", f"{np.mean(hrr_vals):.1f} BPM" if hrr_vals else "--")

    # Baseline BPM & Recovery Trends Chart
    st.markdown("##### Baseline & Recovery Trends")
    trend_fig = build_fitness_history_trends_figure(filtered)
    st.pyplot(trend_fig, use_container_width=True)
    plt.close(trend_fig)

    # Compact entries table & CSV download
    table_rows = [
        {
            "Session ID": str(s.get("session_id", "")),
            "Date & Time": str(s.get("date_time", "")),
            "Category": str(s.get("exercise_category", "")),
            "Activity": str(s.get("exercise_name", "")),
            "Planned (min)": s.get("planned_duration_min", ""),
            "Actual Duration": str(s.get("actual_duration_display") or "Not timed"),
            "Intensity": str(s.get("perceived_intensity", "")),
            "Baseline BPM": format_opt_bpm(s.get("baseline_bpm")),
            "Peak BPM": format_opt_bpm(s.get("peak_bpm")),
            "~1-Min BPM": format_opt_bpm(s.get("one_minute_bpm")),
            "1-Min HRR": format_opt_bpm(s.get("one_minute_hrr")),
            "Confidence": f"{float(s['signal_confidence']) * 100:.0f}%" if s.get("signal_confidence") is not None else "N/A",
            "Quality": str(s.get("measurement_quality", "")),
        }
        for s in reversed(filtered)
    ]
    st.dataframe(table_rows, use_container_width=True)
    st.download_button(
        "Download Filtered Exercise History CSV",
        data=fitness_history_to_csv_text(filtered),
        file_name="fitness_exercise_history.csv",
        mime="text/csv",
    )

    # Compare Sessions of the Same Activity
    st.divider()
    st.markdown("##### Compare Sessions of the Same Activity")
    all_names = sorted({str(s.get("exercise_name", "")).strip() for s in all_sessions if s.get("exercise_name")})
    default_cmp_idx = all_names.index(sel_name) if sel_name in all_names else 0
    cmp_activity = st.selectbox("Select Activity to Compare Across Sessions", all_names, index=default_cmp_idx, key="fit_cmp_activity")
    cmp = compare_same_activity_sessions(all_sessions, cmp_activity)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{cmp_activity} Sessions", cmp["session_count"])
    c2.metric("Avg Baseline", format_opt_bpm(cmp["mean_baseline_bpm"]) if cmp["mean_baseline_bpm"] is not None else "--")
    c3.metric("Avg Peak", format_opt_bpm(cmp["mean_peak_bpm"]) if cmp["mean_peak_bpm"] is not None else "--")
    c4.metric("Avg 1-Min HRR", format_opt_bpm(cmp["mean_hrr_1min"]) if cmp["mean_hrr_1min"] is not None else "--")
    if cmp["session_count"] >= 2:
        st.dataframe(cmp["rows"], use_container_width=True)
    else:
        st.caption(f"Record at least 2 sessions of **{cmp_activity}** to inspect session-over-session baseline and HRR deltas.")

    # Session Details View
    st.divider()
    st.markdown("##### Session Details View")
    ordered_rev = list(reversed(filtered))
    option_labels = {
        str(s.get("session_id", f"idx_{idx}")): f"{s.get('date_time', '')} — {format_fitness_history_entry_line(s)} [{s.get('session_id', '')}]"
        for idx, s in enumerate(ordered_rev)
    }
    chosen_id = st.selectbox(
        "Select Session to Inspect",
        options=list(option_labels.keys()),
        format_func=lambda k: option_labels[k],
        key="fit_detail_select",
    )
    selected_rec = next((s for s in ordered_rev if str(s.get("session_id", "")) == chosen_id), ordered_rev[0])
    det_metrics, det_samples, det_cfg = metrics_and_samples_from_history_record(selected_rec)
    det_actual_dur = selected_rec.get("actual_duration_sec")

    d_left, d_right = st.columns([1.0, 1.2])
    with d_left:
        conf_val = selected_rec.get("signal_confidence")
        conf_str = f"{float(conf_val) * 100:.0f}% ({selected_rec.get('signal_confidence_level') or 'Measured'})" if conf_val is not None else "N/A"
        st.markdown(
            f"""
- **Session ID:** `{selected_rec.get('session_id', '')}`
- **Date & Time:** `{selected_rec.get('date_time', '')}`
- **Exercise Category:** {selected_rec.get('exercise_category', '')}
- **Exercise Name:** {selected_rec.get('exercise_name', '')}
- **Planned Duration:** {selected_rec.get('planned_duration_min', '')} min
- **Actual Duration:** {selected_rec.get('actual_duration_display', 'Not timed')}
- **Perceived Intensity:** {selected_rec.get('perceived_intensity', '')}
- **Baseline BPM:** {format_opt_bpm(selected_rec.get('baseline_bpm'))}
- **Observed Peak BPM:** {format_opt_bpm(selected_rec.get('peak_bpm'))}
- **One-Minute BPM:** {format_opt_bpm(selected_rec.get('one_minute_bpm'))}
- **One-Minute HRR:** {format_opt_bpm(selected_rec.get('one_minute_hrr'))}
- **Signal Confidence:** {conf_str}
- **Measurement Quality:** {selected_rec.get('measurement_quality', '')} ({selected_rec.get('measurement_quality_detail', '')})
            """
        )
    with d_right:
        det_fig = build_exercise_recovery_figure(det_metrics, det_samples)
        st.pyplot(det_fig, use_container_width=True)
        plt.close(det_fig)
        d_title, d_bullets = build_recovery_interpretation(det_metrics, det_cfg, actual_duration_sec=det_actual_dur)
        st.caption(f"**{d_title}** — " + " ".join(b.replace("**", "") for b in d_bullets[:2]))

        p1, p2 = st.columns(2)
        p1.download_button(
            "Download Details PDF + Graph",
            data=build_fitness_summary_pdf_bytes(
                metrics=det_metrics,
                samples=det_samples,
                config=det_cfg,
                actual_duration_sec=det_actual_dur,
                date_str=str(selected_rec.get("date_time", "")),
            ),
            file_name=f"{selected_rec.get('session_id', 'fitness')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        p2.download_button(
            "Download Details CSV",
            data=build_fitness_summary_csv_text(
                metrics=det_metrics,
                samples=det_samples,
                config=det_cfg,
                actual_duration_sec=det_actual_dur,
                date_str=str(selected_rec.get("date_time", "")),
            ),
            file_name=f"{selected_rec.get('session_id', 'fitness')}.csv",
            mime="text/csv",
            use_container_width=True,
        )


def render_session_history_page(repo_root: Path) -> None:
    """Session history page listing all saved 30s measurements and Exercise Recovery sessions."""
    st.subheader("Session History — Saved Measurements")
    st.caption(
        "All completed measurements (Live Estimator, Telemedicine, Fitness / Wellness, Validation) "
        "stored locally in `sessions/`."
    )

    tab_all, tab_fitness = st.tabs(["All Mode Sessions (CSV)", "Exercise Recovery History"])

    with tab_all:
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
            st.info("No matching measurement sessions saved yet. Complete a 30-second check in Live Estimator, Telemedicine, Fitness, or Validation.")

    with tab_fitness:
        _render_exercise_recovery_history_tab(repo_root)
