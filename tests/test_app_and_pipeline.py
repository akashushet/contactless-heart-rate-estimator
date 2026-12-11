"""Tests for RPPGPipeline, Streamlit UI helpers, CSV session recorder, and AppTest."""

from __future__ import annotations

import csv
import io
import py_compile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rppg.app import (
    DISCLAIMER_TEXT,
    SESSION_CSV_COLUMNS,
    SessionRecorder,
    _render_bpm_card,
    _render_debug_panel,
    _render_final_result,
    _render_guidance_box,
    build_measurement_csv,
    build_pulse_figure,
    draw_roi_overlay,
    format_live_bpm_display,
    guidance_box_style,
    should_refresh_ui,
    video_bpm_overlay_label,
)
from rppg.estimator import BPMEstimate, MeasurementSession, PipelineFrameOutput, RPPGPipeline
from rppg.guidance import MESSAGES, GuidanceOutput
from rppg.quality import QualityMetrics
from rppg.roi import FrameROIResult, ROIMeasurement


def _sample_output(t: float, *, state: str = "good", show_bpm: bool = True, bpm: float = 73.5) -> PipelineFrameOutput:
    poly = np.array([[50, 50], [90, 50], [70, 80]], dtype=np.int32)
    rois = {
        n: ROIMeasurement(n, (160.0, 125.0, 100.0), 300, 300, 130.0, poly)
        for n in ("forehead", "left_cheek", "right_cheek")
    }
    roi_res = FrameROIResult(True, rois, 120.0, 0.002, True, None, None)
    quality = QualityMetrics(
        face_detected=True,
        face_brightness=130.0,
        face_contrast=24.0,
        noise_level=1.8,
        unevenness=0.08,
        roi_brightness={"forehead": 130.0},
        flicker_detected=False,
        flicker_freq_hz=None,
        flicker_strength=0.0,
        dim_light=False,
        lighting_state="good",
        is_usable=True,
        guidance="Lighting looks good.",
        unstable_pct=2.0,
    )
    est = BPMEstimate(
        bpm=bpm if show_bpm else None,
        raw_bpm=bpm if show_bpm else None,
        confidence=0.91 if show_bpm else 0.15,
        method="POS" if show_bpm else None,
        roi="forehead" if show_bpm else None,
        snr_db=7.5 if show_bpm else None,
        status="ready" if show_bpm else "collecting",
        buffer_duration_s=12.0 if show_bpm else t,
        unstable_pct=2.0,
    )
    guide = GuidanceOutput(
        state=state,
        priority=10 if state == "good" else 1,
        message=MESSAGES.get(state, "Check"),
        show_bpm=show_bpm,
        bpm=est.bpm,
        confidence=est.confidence,
        warmup_progress=1.0,
        window_progress=1.0,
        countdown_sec=0.0,
        progress_text="Window: 12.0s / 12s (100%)",
    )
    return PipelineFrameOutput(
        timestamp_s=t,
        roi_result=roi_res,
        quality=quality,
        estimate=est,
        guidance=guide,
        pulse_timestamps=np.linspace(max(0.0, t - 8.0), t, 240),
        pulse_wave=np.sin(2.0 * np.pi * 1.2 * np.linspace(0.0, 8.0, 240)),
        pulse_method="POS",
        pulse_roi="forehead",
    )


def test_guidance_box_colors() -> None:
    g_good = _sample_output(10.0, state="good", show_bpm=True).guidance
    g_warn = _sample_output(10.0, state="low_signal_quality", show_bpm=False).guidance
    g_bad = _sample_output(10.0, state="too_dark", show_bpm=False).guidance

    assert guidance_box_style(g_good)[0] == "green"
    assert guidance_box_style(g_warn)[0] == "yellow"
    assert guidance_box_style(g_bad)[0] == "red"


def test_draw_roi_overlay_and_pulse_figure() -> None:
    frame_bgr = np.full((240, 320, 3), 100, dtype=np.uint8)
    out = _sample_output(10.0)
    vis_rgb = draw_roi_overlay(frame_bgr, out, fps=29.5)
    assert vis_rgb.shape == frame_bgr.shape
    assert vis_rgb.dtype == np.uint8

    fig_valid = build_pulse_figure(out.pulse_timestamps, out.pulse_wave, out.pulse_method, out.pulse_roi)
    assert fig_valid is not None
    plt.close(fig_valid)

    fig_empty = build_pulse_figure(None, None, None, None)
    assert fig_empty is not None
    plt.close(fig_empty)


def test_session_recorder_30s_csv_export(tmp_path: Path) -> None:
    rec = SessionRecorder(duration_sec=30.0, sample_interval_sec=1.0)
    rec.start()

    finished = False
    for sec in range(32):
        out = _sample_output(float(sec), show_bpm=(sec >= 8), bpm=72.0 + (sec % 3))
        if rec.record(out):
            finished = True
            break

    assert finished
    assert rec.completed
    assert not rec.active
    assert len(rec.rows) == 31  # 0s .. 30s inclusive

    csv_path = rec.save_csv(tmp_path)
    assert csv_path.exists()
    text = csv_path.read_text(encoding="utf-8")
    reader = list(csv.DictReader(io.StringIO(text)))
    assert len(reader) == 31
    assert tuple(reader[0].keys()) == SESSION_CSV_COLUMNS
    assert reader[0]["bpm"] == ""
    assert float(reader[10]["bpm"]) >= 72.0
    assert reader[10]["chosen_method"] == "POS"
    assert reader[10]["lighting_state"] == "good"


def test_rppg_pipeline_blank_frame() -> None:
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    with RPPGPipeline() as pipeline:
        out = pipeline.process_frame(blank, timestamp_s=0.0)
        assert not out.roi_result.face_detected
        assert not out.guidance.show_bpm
        assert out.guidance.state == "no_face"
        assert out.guidance.message == MESSAGES["no_face"]


def test_app_compiles_and_renders_cards_and_disclaimer() -> None:
    app_path = Path(__file__).resolve().parent.parent / "rppg" / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    assert DISCLAIMER_TEXT == "Screening tool, not a medical device."

    class _FakePlaceholder:
        def __init__(self) -> None:
            self.html = ""

        def markdown(self, text: str, unsafe_allow_html: bool = False) -> None:
            self.html = text

    p_bpm = _FakePlaceholder()
    p_guide = _FakePlaceholder()
    out = _sample_output(10.0, state="good", show_bpm=True, bpm=76.0)
    _render_bpm_card(p_bpm, out)
    _render_guidance_box(p_guide, out.guidance, out.quality)

    assert "76" in p_bpm.html
    assert "POS" in p_bpm.html
    assert "forehead" in p_bpm.html
    assert MESSAGES["good"] in p_guide.html
    assert "#E8F5E9" in p_guide.html  # green box

    from rppg.quality import QualityMonitor

    p_dbg = _FakePlaceholder()
    qm = QualityMonitor()
    stats = qm.get_debug_stats()
    _render_debug_panel(p_dbg, out, fps=18.2, debug_stats=stats)
    assert "DEBUG PANEL" in p_dbg.html
    assert "18.2" in p_dbg.html
    assert "0.025" in p_dbg.html


def test_measurement_session_pauses_computes_segments_and_freezes() -> None:
    """30s clean session pauses on motion, averages 10s 50%-overlap segments, and freezes."""
    sess = MeasurementSession(target_clean_sec=30.0, max_total_sec=60.0)
    sess.start()
    assert sess.state == "settling"

    poly = np.array([[50, 50], [90, 50], [70, 80]], dtype=np.int32)
    true_bpm = 74.0

    def _frame_out(t: float, unstable: bool) -> PipelineFrameOutput:
        if unstable:
            rgb = (250.0, 5.0, 250.0)
        else:
            p = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
            vals = np.array([170.0, 130.0, 110.0]) * (1.0 + p * np.array([-0.25, -1.0, -0.5]) * 0.012)
            rgb = (float(vals[0]), float(vals[1]), float(vals[2]))
        rois = {n: ROIMeasurement(n, rgb, 300, 300, 130.0, poly) for n in ("forehead", "left_cheek", "right_cheek")}
        roi_res = FrameROIResult(True, rois, 120.0, 0.08 if unstable else 0.002, True, None, None)
        qual = QualityMetrics(
            face_detected=True,
            face_brightness=130.0,
            face_contrast=20.0,
            noise_level=1.5,
            unevenness=0.05,
            roi_brightness={"forehead": 130.0},
            flicker_detected=False,
            flicker_freq_hz=None,
            flicker_strength=0.0,
            dim_light=False,
            lighting_state="good",
            is_usable=not unstable,
            guidance="",
            frame_unstable=unstable,
            frame_instability_reason="movement" if unstable else "ok",
            motion_usable=not unstable,
            lighting_usable=True,
        )
        est = BPMEstimate(true_bpm, 0.9, "POS", "forehead", "ready")
        guide = GuidanceOutput("good", 10, MESSAGES["good"], True, true_bpm, 0.9, 1.0, 1.0, 0.0, "")
        return PipelineFrameOutput(t, roi_res, qual, est, guide)

    # Settle + 12s clean, then 4s motion pause, then 19s more clean (>30s total clean)
    paused_clean_val = None
    for i in range(int(36.0 * 30)):
        t = i / 30.0
        unstable = (12.0 <= t < 16.0)
        st_name = sess.update(_frame_out(t, unstable))
        if 12.2 <= t < 15.8:
            assert sess.paused
            if paused_clean_val is None:
                paused_clean_val = sess.clean_seconds
            assert sess.clean_seconds == pytest.approx(paused_clean_val, abs=0.05)
        if st_name == "completed":
            break

    assert sess.state == "completed"
    res = sess.result
    assert res is not None and res.final_bpm is not None
    assert res.final_bpm == pytest.approx(true_bpm, abs=2.0)
    assert len(res.segments) >= 4
    assert res.confidence_level in ("High", "Medium")

    # Frozen: subsequent updates (even unstable/blank) must NOT alter final result
    frozen_copy = res
    sess.update(_frame_out(40.0, True))
    assert sess.state == "completed"
    assert sess.result == frozen_copy

    class _FakePlaceholder:
        def __init__(self) -> None:
            self.html = ""

        def markdown(self, text: str, unsafe_allow_html: bool = False) -> None:
            self.html = text

    p_final = _FakePlaceholder()
    _render_final_result(p_final, res)
    assert "Final Measurement Result" in p_final.html
    csv_text = build_measurement_csv(res, [])
    assert "final_bpm" in csv_text


def test_measurement_session_60s_timeout_reports_cause() -> None:
    sess = MeasurementSession(target_clean_sec=30.0, max_total_sec=60.0)
    sess.start()
    out_dark = _sample_output(0.0, state="too_dark", show_bpm=False)
    # Force dark quality & usable=False
    dark_q = QualityMetrics(
        face_detected=True,
        face_brightness=10.0,
        face_contrast=2.0,
        noise_level=1.0,
        unevenness=0.0,
        roi_brightness={"forehead": 10.0},
        flicker_detected=False,
        flicker_freq_hz=None,
        flicker_strength=0.0,
        dim_light=False,
        lighting_state="too_dark",
        is_usable=False,
        guidance="Too dark",
        lighting_usable=False,
        motion_usable=True,
    )
    # First 1 clean frame to transition settling -> measuring, then 61s of too_dark
    sess.update(_sample_output(0.0, state="good", show_bpm=True))
    for sec in range(1, 63):
        bad_out = PipelineFrameOutput(
            float(sec),
            out_dark.roi_result,
            dark_q,
            out_dark.estimate,
            out_dark.guidance,
        )
        if sess.update(bad_out) == "failed":
            break

    assert sess.state == "failed"
    assert sess.result is not None
    assert "Could not get a reliable reading" in sess.result.summary_text
    assert "too dark" in sess.result.failure_reason


def test_live_bpm_card_shows_greyed_last_stable_reading_and_stays_separate_from_final() -> None:
    class _FakePlaceholder:
        def __init__(self) -> None:
            self.html = ""

        def markdown(self, text: str, unsafe_allow_html: bool = False) -> None:
            self.html = text

    # 1. No prior reading -> "--"
    out_init = _sample_output(2.0, state="low_signal_quality", show_bpm=False)
    disp_init = format_live_bpm_display(out_init)
    assert disp_init["mode"] == "empty"
    assert disp_init["bpm_text"] == "--"

    # 2. Temporarily bad after a good 74 BPM reading 6 seconds ago -> greyed out, NOT "--"
    out_stale = PipelineFrameOutput(
        timestamp_s=18.0,
        roi_result=out_init.roi_result,
        quality=out_init.quality,
        estimate=BPMEstimate(
            bpm=None,
            confidence=0.0,
            method=None,
            roi=None,
            status="unstable",
            last_good_bpm=74.2,
            last_good_age_s=6.0,
        ),
        guidance=GuidanceOutput(
            state="too_much_movement",
            priority=7,
            message="Please hold still and keep your head steady.",
            show_bpm=False,
            bpm=None,
            confidence=0.0,
            warmup_progress=1.0,
            window_progress=1.0,
            countdown_sec=0.0,
            progress_text="Window: 12.0s / 12s (100%)",
            stale_bpm=74.2,
            stale_age_s=6.0,
        ),
    )
    disp_stale = format_live_bpm_display(out_stale)
    assert disp_stale["mode"] == "stale"
    assert disp_stale["is_stale"] is True
    assert disp_stale["bpm_text"] == "74"
    assert disp_stale["sub_text"] == "last stable reading, 6 seconds ago"

    p_live = _FakePlaceholder()
    _render_bpm_card(p_live, out_stale)
    assert "Live Heart Rate" in p_live.html
    assert "last stable reading, 6 seconds ago" in p_live.html
    assert "#94A3B8" in p_live.html
    assert "--" not in p_live.html


def test_ui_and_plot_refresh_throttled_to_1hz_and_real_fps_shown() -> None:
    assert should_refresh_ui(0.0, None, 1.0)
    assert not should_refresh_ui(0.5, 0.0, 1.0)
    assert not should_refresh_ui(0.99, 0.0, 1.0)
    assert should_refresh_ui(1.0, 0.0, 1.0)

    frame = np.full((120, 160, 3), 120, dtype=np.uint8)
    out = _sample_output(10.0, state="good", show_bpm=True, bpm=72.0)
    vis = draw_roi_overlay(frame, out, fps=29.4)
    assert vis.shape == (120, 160, 3)


def test_part2_video_overlay_bpm_colors_measuring_stale_and_waveform() -> None:
    out_hi = _sample_output(10.0, state="good", show_bpm=True, bpm=74.5)
    txt_hi, tier_hi, color_hi = video_bpm_overlay_label(out_hi)
    assert txt_hi == "74.5 bpm"
    assert tier_hi == "high"
    assert color_hi[1] > color_hi[2] and color_hi[1] > color_hi[0]  # green dominant in BGR

    # Medium confidence (0.55) -> yellow
    out_med = PipelineFrameOutput(
        10.0,
        out_hi.roi_result,
        out_hi.quality,
        out_hi.estimate,
        GuidanceOutput("good", 10, MESSAGES["good"], True, 74.5, 0.55, 1.0, 1.0, 0.0, ""),
    )
    txt_med, tier_med, color_med = video_bpm_overlay_label(out_med)
    assert txt_med == "74.5 bpm"
    assert tier_med == "medium"
    assert color_med[1] > 150 and color_med[2] > 150  # yellow in BGR

    # Stale reading when signal is weak -> grey with "(last reading)"
    out_stale = PipelineFrameOutput(
        14.0,
        out_hi.roi_result,
        out_hi.quality,
        BPMEstimate(None, 0.0, None, None, "unstable", last_good_bpm=74.5, last_good_age_s=4.0),
        GuidanceOutput("too_much_movement", 7, MESSAGES["too_much_movement"], False, None, 0.0, 1.0, 1.0, 0.0, "", stale_bpm=74.5, stale_age_s=4.0),
    )
    txt_st, tier_st, color_st = video_bpm_overlay_label(out_stale)
    assert txt_st == "74.5 bpm (last reading)"
    assert tier_st == "stale"
    assert color_st[0] == color_st[1] == color_st[2]  # grey

    # First seconds measuring progress -> "Measuring... 40%"
    out_meas = PipelineFrameOutput(
        4.0,
        out_hi.roi_result,
        out_hi.quality,
        BPMEstimate(None, 0.0, None, None, "collecting"),
        GuidanceOutput("low_signal_quality", 9, MESSAGES["low_signal_quality"], False, None, 0.0, 0.40, 0.30, 6.0, ""),
    )
    txt_m, tier_m, _ = video_bpm_overlay_label(out_meas)
    assert txt_m == "Measuring... 40%"
    assert tier_m == "medium"

    # Full 480x640 video frame overlay renders bbox + right-side waveform cleanly
    lms = np.full((468, 2), 320.0, dtype=np.float32)
    lms[10] = (320.0, 120.0)
    lms[152] = (320.0, 360.0)
    lms[234] = (220.0, 240.0)
    lms[454] = (420.0, 240.0)
    roi_full = FrameROIResult(True, out_hi.roi_result.rois, 120.0, 0.002, True, None, lms)
    out_full = PipelineFrameOutput(
        10.0,
        roi_full,
        out_hi.quality,
        out_hi.estimate,
        out_hi.guidance,
        out_hi.pulse_timestamps,
        out_hi.pulse_wave,
        "POS",
        "forehead",
    )
    frame_hd = np.full((480, 640, 3), 120, dtype=np.uint8)
    vis = draw_roi_overlay(frame_hd, out_full, fps=29.8)
    assert vis.shape == (480, 640, 3)
    # Right-side waveform panel is darkened/drawn relative to flat background 120
    right_panel = vis[160:320, 500:625]
    assert np.min(right_panel) < 80
    # Unmodified left skin/background region keeps original intensity
    assert np.all(vis[240:260, 20:40] == 120)
