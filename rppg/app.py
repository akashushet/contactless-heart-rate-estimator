"""Streamlit web UI for contactless rPPG heart-rate estimation."""

from __future__ import annotations

import csv
import io
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# Support running via `streamlit run rppg/app.py` from repo root or elsewhere.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rppg.camera import (
    BROWSER_WEBCAM_SOURCE,
    CameraProbeResult,
    VideoSource,
    estimate_fps_from_timestamps,
    list_available_cameras,
    open_video_source,
    parse_source,
)
from rppg.webrtc_camera import is_browser_camera_ready, render_browser_camera_panel
from rppg.estimator import (
    MeasurementResult,
    MeasurementSession,
    PipelineFrameOutput,
    RPPGPipeline,
)
from rppg.guidance import GuidanceOutput
from rppg.mode_pages import (
    render_elderly_monitoring_page,
    render_fitness_page,
    render_home_page,
    render_session_history_page,
    render_telemedicine_page,
)
from rppg.modes import (
    append_session_history,
    compute_hrv_rmssd_ms,
    estimate_breathing_rate_bpm,
    snr_db_to_bar_ratio,
)
from rppg.quality import QualityMetrics
from rppg.validation import (
    LIGHT_CONDITIONS,
    SKIN_TONE_CATEGORIES,
    append_validation_row,
    apply_personal_calibration,
    build_validation_scatter_figure,
    compute_validation_stats,
    dominant_method_from_result,
    load_validation_rows,
    validation_rows_to_csv_text,
)

DISCLAIMER_TEXT = "Screening tool, not a medical device."
_VALIDATION_CSV_PATH = _REPO_ROOT / "sessions" / "validation_log.csv"

SESSION_CSV_COLUMNS: Tuple[str, ...] = (
    "timestamp_s",
    "elapsed_recording_s",
    "bpm",
    "raw_bpm",
    "confidence",
    "snr_db",
    "chosen_method",
    "chosen_roi",
    "guidance_state",
    "guidance_message",
    "lighting_state",
    "face_brightness",
    "face_contrast",
    "noise_level",
    "unevenness",
    "flicker_detected",
    "flicker_freq_hz",
    "motion_state",
    "unstable_pct",
)


def guidance_box_style(
    guidance: GuidanceOutput,
    quality: Optional[QualityMetrics] = None,
) -> Tuple[str, str, str, str]:
    """Return (level, bg_color, border_color, text_color) for red/yellow/green box."""
    if guidance.state == "good":
        if quality is not None and quality.dim_light:
            return ("yellow", "#FFF8E1", "#F59E0B", "#78350F")
        return ("green", "#E8F5E9", "#2E7D32", "#1B5E20")

    if guidance.state in ("flickering_light", "low_signal_quality", "multiple_faces"):
        return ("yellow", "#FFF8E1", "#F59E0B", "#78350F")

    return ("red", "#FDECEC", "#C62828", "#7F1D1D")


def video_bpm_overlay_label(
    out: PipelineFrameOutput,
) -> Tuple[str, str, Tuple[int, int, int]]:
    """Return (overlay_text, tier, bgr_color) for drawing BPM directly on video.

    Color code:
    - green: high confidence active BPM (>= 0.70)
    - yellow: medium confidence active BPM (0.40..0.69) or measuring progress
    - red: low confidence (< 0.40) or no face
    - grey: last stable reading kept while signal is weak
    """
    g = out.guidance
    est = out.estimate

    if g.show_bpm and g.bpm is not None:
        conf = float(g.confidence)
        if conf >= 0.70:
            return (f"{g.bpm:.1f} bpm", "high", (70, 210, 80))
        if conf >= 0.40:
            return (f"{g.bpm:.1f} bpm", "medium", (0, 210, 245))
        return (f"{g.bpm:.1f} bpm", "low", (60, 75, 235))

    stale_bpm = g.stale_bpm if g.stale_bpm is not None else est.last_good_bpm
    if stale_bpm is not None:
        return (f"{stale_bpm:.1f} bpm (last reading)", "stale", (175, 175, 175))

    pct = int(round(float(np.clip(g.warmup_progress, 0.0, 1.0)) * 100))
    if not out.roi_result.face_detected:
        return (f"Measuring... {pct}%", "low", (60, 75, 235))
    return (f"Measuring... {pct}%", "medium", (0, 210, 245))


def _face_bbox_from_roi(
    out: PipelineFrameOutput,
    frame_shape: Tuple[int, int],
) -> Optional[Tuple[int, int, int, int]]:
    """Compute padded face bounding box (x1, y1, x2, y2) clamped to frame size."""
    h, w = frame_shape[:2]
    pts_list: List[np.ndarray] = []
    if out.roi_result.landmarks_px is not None and out.roi_result.landmarks_px.size > 0:
        pts_list.append(out.roi_result.landmarks_px[:, :2])
    elif out.roi_result.rois:
        for roi in out.roi_result.rois.values():
            if roi.polygon is not None and roi.polygon.size > 0:
                pts_list.append(roi.polygon.reshape(-1, 2).astype(np.float32))
    if not pts_list:
        return None

    pts = np.vstack(pts_list)
    x1 = int(max(4, np.floor(float(np.min(pts[:, 0]))) - 10))
    y1 = int(max(4, np.floor(float(np.min(pts[:, 1]))) - 12))
    x2 = int(min(w - 5, np.ceil(float(np.max(pts[:, 0]))) + 10))
    y2 = int(min(h - 5, np.ceil(float(np.max(pts[:, 1]))) + 10))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _draw_pulse_graph_panel(
    vis: np.ndarray,
    wave: Optional[np.ndarray],
    color_bgr: Tuple[int, int, int],
) -> None:
    """Draw a compact translucent live pulse waveform graph on the right of the frame."""
    h, w = vis.shape[:2]
    if w < 120 or h < 90:
        return

    panel_w = max(84, min(210, int(w * 0.28)))
    panel_h = max(64, min(170, int(h * 0.48)))
    px2 = w - 10
    px1 = max(6, px2 - panel_w)
    py1 = max(10, (h - panel_h) // 2)
    py2 = min(h - 10, py1 + panel_h)

    # Darken only the small waveform box via alpha blend (frame skin pixels stay untouched).
    roi_patch = vis[py1:py2, px1:px2]
    dark = np.full_like(roi_patch, (18, 22, 30))
    vis[py1:py2, px1:px2] = cv2.addWeighted(roi_patch, 0.35, dark, 0.65, 0.0)
    cv2.rectangle(vis, (px1, py1), (px2, py2), color_bgr, 1, cv2.LINE_AA)

    cv2.putText(
        vis,
        "PULSE",
        (px1 + 7, py1 + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (225, 232, 240),
        1,
        cv2.LINE_AA,
    )

    gx1, gx2 = px1 + 8, px2 - 8
    gy1, gy2 = py1 + 24, py2 - 10
    mid_y = (gy1 + gy2) // 2
    cv2.line(vis, (gx1, mid_y), (gx2, mid_y), (75, 85, 99), 1, cv2.LINE_AA)

    if wave is None or wave.size < 4 or (gx2 - gx1) < 10 or (gy2 - gy1) < 10:
        return

    recent = np.asarray(wave[-min(150, wave.size) :], dtype=np.float64)
    span = float(np.max(recent) - np.min(recent))
    if span <= 1e-9:
        norm = np.zeros_like(recent)
    else:
        centered = recent - float(np.mean(recent))
        half_span = max(abs(float(np.min(centered))), abs(float(np.max(centered))), 1e-9)
        norm = np.clip(centered / half_span, -1.0, 1.0)

    xs = np.linspace(gx1, gx2, num=recent.size)
    ys = mid_y - norm * ((gy2 - gy1) * 0.42)
    pts = np.column_stack([xs, ys]).round().astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [pts], isClosed=False, color=color_bgr, thickness=2, lineType=cv2.LINE_AA)


def draw_roi_overlay(
    frame_bgr: np.ndarray,
    out: PipelineFrameOutput,
    fps: Optional[float] = None,
) -> np.ndarray:
    """Draw face box, color-coded BPM above box, FPS below, ROIs, and right waveform (RGB)."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    roi_colors_bgr = {
        "forehead": (80, 220, 80),
        "left_cheek": (240, 190, 40),
        "right_cheek": (40, 190, 255),
    }

    if out.roi_result.face_detected:
        for name, roi in out.roi_result.rois.items():
            color = roi_colors_bgr.get(name, (200, 200, 200))
            cv2.polylines(vis, [roi.polygon], isClosed=True, color=color, thickness=1)

    bpm_label, _, status_bgr = video_bpm_overlay_label(out)
    fps_txt = f"{fps:.1f} FPS" if fps is not None and fps > 0 else "FPS: ..."
    bbox = _face_bbox_from_roi(out, (h, w)) if out.roi_result.face_detected else None

    font = cv2.FONT_HERSHEY_SIMPLEX
    bpm_scale = max(0.55, min(1.05, w / 680.0))
    if "(last reading)" in bpm_label or "Measuring" in bpm_label:
        bpm_scale = max(0.50, min(0.80, w / 760.0))
    bpm_thick = 2 if w >= 360 else 1
    (tw, th), baseline = cv2.getTextSize(bpm_label, font, bpm_scale, bpm_thick)

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), status_bgr, 2, cv2.LINE_AA)

        # Large color-coded BPM text badge directly above face bounding box
        bx1 = max(4, min(x1, w - tw - 18))
        by2 = max(th + baseline + 10, y1 - 6)
        by1 = max(2, by2 - th - baseline - 10)
        cv2.rectangle(vis, (bx1, by1), (min(w - 2, bx1 + tw + 14), by2), (18, 22, 30), -1)
        cv2.rectangle(vis, (bx1, by1), (min(w - 2, bx1 + tw + 14), by2), status_bgr, 1)
        cv2.putText(
            vis,
            bpm_label,
            (bx1 + 7, by2 - baseline - 4),
            font,
            bpm_scale,
            status_bgr,
            bpm_thick,
            cv2.LINE_AA,
        )

        # Real FPS badge directly below the face bounding box
        (fw, fh), fbase = cv2.getTextSize(fps_txt, font, 0.52, 1)
        fx1 = max(4, min(x1, w - fw - 14))
        fy1 = min(h - fh - fbase - 10, y2 + 6)
        fy2 = min(h - 2, fy1 + fh + fbase + 8)
        cv2.rectangle(vis, (fx1, fy1), (fx1 + fw + 12, fy2), (18, 22, 30), -1)
        cv2.putText(
            vis,
            fps_txt,
            (fx1 + 6, fy2 - fbase - 3),
            font,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.rectangle(vis, (8, 8), (min(w - 6, 18 + tw), 18 + th + baseline), (18, 22, 30), -1)
        cv2.putText(
            vis,
            bpm_label,
            (13, 12 + th),
            font,
            bpm_scale,
            status_bgr,
            bpm_thick,
            cv2.LINE_AA,
        )
        (fw, fh), fbase = cv2.getTextSize(fps_txt, font, 0.52, 1)
        cv2.rectangle(vis, (8, h - fh - fbase - 14), (20 + fw, h - 4), (18, 22, 30), -1)
        cv2.putText(
            vis,
            fps_txt,
            (14, h - fbase - 8),
            font,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    # Live pulse waveform graph drawn on the right side of the video
    _draw_pulse_graph_panel(vis, out.pulse_wave, status_bgr)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


@dataclass
class SessionRecorder:
    """Collects 30-second BPM timeline, chosen method, and quality log for CSV export."""

    duration_sec: float = 30.0
    sample_interval_sec: float = 1.0
    active: bool = False
    completed: bool = False
    start_ts: Optional[float] = None
    last_logged_ts: Optional[float] = None
    rows: List[Dict[str, object]] = field(default_factory=list)

    def start(self) -> None:
        """Start a fresh recording session."""
        self.active = True
        self.completed = False
        self.start_ts = None
        self.last_logged_ts = None
        self.rows.clear()

    def stop(self) -> None:
        """Stop recording early while keeping collected rows."""
        self.active = False

    def elapsed(self, current_ts: Optional[float] = None) -> float:
        """Return elapsed recording seconds."""
        if self.start_ts is None:
            return 0.0
        if current_ts is not None:
            return max(0.0, current_ts - self.start_ts)
        if self.rows:
            return float(self.rows[-1]["elapsed_recording_s"])
        return 0.0

    def record(self, out: PipelineFrameOutput) -> bool:
        """Record a row if active and interval has elapsed. Returns True if session completed."""
        if not self.active:
            return False

        ts = out.timestamp_s
        if self.start_ts is None:
            self.start_ts = ts

        elapsed_s = ts - self.start_ts
        should_log = (
            self.last_logged_ts is None
            or (ts - self.last_logged_ts) >= self.sample_interval_sec
            or elapsed_s >= self.duration_sec
        )
        if should_log:
            self.last_logged_ts = ts
            q = out.quality
            est = out.estimate
            g = out.guidance
            self.rows.append(
                {
                    "timestamp_s": round(ts, 3),
                    "elapsed_recording_s": round(elapsed_s, 3),
                    "bpm": round(g.bpm, 2) if (g.show_bpm and g.bpm is not None) else "",
                    "raw_bpm": round(est.raw_bpm, 2) if est.raw_bpm is not None else "",
                    "confidence": round(g.confidence, 4),
                    "snr_db": round(est.snr_db, 3) if est.snr_db is not None else "",
                    "chosen_method": est.method or "",
                    "chosen_roi": est.roi or "",
                    "guidance_state": g.state,
                    "guidance_message": g.message,
                    "lighting_state": q.lighting_state,
                    "face_brightness": round(q.face_brightness, 2),
                    "face_contrast": round(q.face_contrast, 2),
                    "noise_level": round(q.noise_level, 3),
                    "unevenness": round(q.unevenness, 4),
                    "flicker_detected": q.flicker_detected,
                    "flicker_freq_hz": round(q.flicker_freq_hz, 2)
                    if q.flicker_freq_hz is not None
                    else "",
                    "motion_state": q.motion_state,
                    "unstable_pct": round(q.unstable_pct, 2),
                }
            )

        if elapsed_s >= self.duration_sec:
            self.active = False
            self.completed = True
            return True
        return False

    def to_csv_string(self) -> str:
        """Serialize recorded rows to CSV text."""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=SESSION_CSV_COLUMNS)
        writer.writeheader()
        for row in self.rows:
            writer.writerow(row)
        return buf.getvalue()

    def save_csv(self, output_dir: Path) -> Path:
        """Write recorded session rows to a timestamped CSV file."""
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = output_dir / f"rppg_session_{stamp}.csv"
        path.write_text(self.to_csv_string(), encoding="utf-8")
        return path


def build_pulse_figure(
    timestamps: Optional[np.ndarray],
    wave: Optional[np.ndarray],
    method: Optional[str],
    roi: Optional[str],
) -> plt.Figure:
    """Create a Matplotlib figure of the filtered pulse signal."""
    fig, ax = plt.subplots(figsize=(6.0, 2.4), dpi=100)
    if timestamps is not None and wave is not None and timestamps.size >= 4:
        # Show last 10 seconds relative to latest sample
        t_rel = timestamps - timestamps[-1]
        mask = t_rel >= -10.0
        ax.plot(t_rel[mask], wave[mask], color="#1565C0", linewidth=1.6)
        title = f"Filtered Pulse ({method or 'POS'} / {roi or 'skin'})"
    else:
        ax.text(
            0.5,
            0.5,
            "Collecting skin trace for pulse waveform...",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#666666",
        )
        title = "Filtered Pulse Signal (0.75 - 3.5 Hz)"

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Time relative to now (s)", fontsize=8)
    ax.set_ylabel("Normalized Amp", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def _render_guidance_box(placeholder, guidance: GuidanceOutput, quality: Optional[QualityMetrics]) -> None:
    _, bg, border, fg = guidance_box_style(guidance, quality)
    placeholder.markdown(
        f"""
        <div style="
            background-color: {bg};
            border-left: 6px solid {border};
            color: {fg};
            padding: 14px 16px;
            border-radius: 6px;
            font-size: 1.05rem;
            font-weight: 600;
            margin-bottom: 10px;
        ">
            {guidance.message}
        </div>
        """,
        unsafe_allow_html=True,
    )


def should_refresh_ui(
    current_ts: float,
    last_refresh_ts: Optional[float],
    interval_sec: float = 1.0,
) -> bool:
    """Return True if at least interval_sec has elapsed since last UI/plot refresh."""
    if last_refresh_ts is None or current_ts < last_refresh_ts:
        return True
    return (current_ts - last_refresh_ts) >= interval_sec


def format_live_bpm_display(out: PipelineFrameOutput) -> Dict[str, object]:
    """Compute display state for the separate Live Heart Rate card."""
    g = out.guidance
    est = out.estimate
    if g.show_bpm and g.bpm is not None:
        return {
            "mode": "active",
            "bpm_text": f"{g.bpm:.0f}",
            "sub_text": (
                f"Method: <b>{est.method}</b> &nbsp;|&nbsp; ROI: <b>{est.roi}</b>"
                if (est.method and est.roi)
                else "Live smoothed BPM"
            ),
            "is_stale": False,
        }

    stale_bpm = g.stale_bpm if g.stale_bpm is not None else est.last_good_bpm
    stale_age = g.stale_age_s if g.stale_age_s is not None else est.last_good_age_s
    if stale_bpm is not None:
        age_sec = max(0, int(round(stale_age if stale_age is not None else 0.0)))
        return {
            "mode": "stale",
            "bpm_text": f"{stale_bpm:.0f}",
            "sub_text": f"last stable reading, {age_sec} seconds ago",
            "is_stale": True,
        }

    return {
        "mode": "empty",
        "bpm_text": "--",
        "sub_text": f"Status: {g.state.replace('_', ' ')}",
        "is_stale": False,
    }


def _render_bpm_card_state(placeholder, state: Dict[str, object]) -> None:
    is_stale = bool(state.get("is_stale", False))
    bg = "#F1F5F9" if is_stale else "#F8FAFC"
    border = "1px dashed #CBD5E1" if is_stale else "1px solid #CBD5E1"
    bpm_color = "#94A3B8" if is_stale else "#0F172A"
    unit_color = "#94A3B8" if is_stale else "#475569"
    sub_color = "#64748B" if is_stale else "#334155"
    placeholder.markdown(
        f"""
        <div style="
            background-color: {bg};
            border: {border};
            border-radius: 10px;
            padding: 16px;
            text-align: center;
            margin-bottom: 10px;
        ">
            <div style="font-size: 0.9rem; color: #475569; text-transform: uppercase; letter-spacing: 0.05em;">
                Live Heart Rate
            </div>
            <div style="font-size: 3.4rem; font-weight: 800; color: {bpm_color}; line-height: 1.15;">
                {state['bpm_text']} <span style="font-size: 1.3rem; font-weight: 600; color: {unit_color};">BPM</span>
            </div>
            <div style="font-size: 0.88rem; color: {sub_color}; margin-top: 6px;">
                {state['sub_text']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_bpm_card(placeholder, out: PipelineFrameOutput) -> Dict[str, object]:
    state = format_live_bpm_display(out)
    _render_bpm_card_state(placeholder, state)
    return state


def _render_debug_panel(
    placeholder,
    out: PipelineFrameOutput,
    fps: Optional[float],
    debug_stats: Dict[str, object],
) -> None:
    """Render live diagnostic metrics (FPS, faces, motion, pose, pixels, SNR, unstable %)."""
    q = out.quality
    est = out.estimate
    roi_res = out.roi_result
    pose = roi_res.head_pose

    faces_detected = (
        roi_res.num_faces_detected
        if roi_res.num_faces_detected > 0 or not roi_res.face_detected
        else 1
    )
    valid_px_total = sum(r.valid_pixels for r in roi_res.rois.values()) if roi_res.rois else 0
    roi_px_str = (
        ", ".join(
            f"{k[0].upper()}:{v.valid_pixels}px({getattr(v, 'quality_status', 'ok')})"
            for k, v in roi_res.rois.items()
        )
        if roi_res.rois
        else "none"
    )
    pose_str = (
        f"yaw={pose.yaw:+.1f}°, pitch={pose.pitch:+.1f}°, roll={pose.roll:+.1f}°"
        if pose is not None
        else "N/A"
    )
    dt_s = float(debug_stats.get("last_dt_s", 0.0) or 0.0)
    move_rate = (roi_res.normalized_movement / dt_s) if dt_s > 1e-4 else 0.0
    sm_move = float(debug_stats.get("smoothed_motion", 0.0) or 0.0)
    med_move = float(debug_stats.get("median_motion_1s", 0.0) or 0.0)
    high_thr = float(debug_stats.get("motion_high_threshold", 0.045) or 0.045)
    low_thr = float(debug_stats.get("motion_low_threshold", 0.025) or 0.025)
    hyst_on = bool(debug_stats.get("motion_hysteresis_unstable", False))
    rot_step = float(debug_stats.get("last_rotation_step_deg", 0.0) or 0.0)
    snr_str = f"{est.snr_db:.2f} dB" if est.snr_db is not None else "N/A"
    fps_str = f"{fps:.1f}" if fps is not None and fps > 0 else "N/A"
    peak_hz_v = getattr(est, "peak_freq_hz", None)
    hz_str = f"{peak_hz_v:.3f} Hz" if peak_hz_v is not None else "N/A"
    pcts = debug_stats.get("reason_pcts", {})
    breakdown = ", ".join(f"{k}={v:.0f}%" for k, v in pcts.items()) if isinstance(pcts, dict) else ""

    placeholder.markdown(
        f"""
        <div style="
            background-color: #0F172A;
            color: #E2E8F0;
            border-radius: 8px;
            padding: 12px 14px;
            font-family: monospace;
            font-size: 0.84rem;
            line-height: 1.5;
            margin-top: 8px;
        ">
            <b>DEBUG PANEL</b> (live)<br/>
            FPS: <b>{fps_str}</b> | Faces detected: <b>{faces_detected}</b> ({getattr(roi_res, 'detection_backend', 'mediapipe')}) | Valid pixels: <b>{valid_px_total}</b> ({roi_px_str})<br/>
            Motion raw: <b>{roi_res.normalized_movement:.4f}</b> ({move_rate:.3f}/s, {getattr(q, 'motion_level', q.motion_state)}) |
            0.5s avg: <b>{sm_move:.4f}</b> | 1s med: <b>{med_move:.4f}</b> |
            Hysteresis: <b>{'UNSTABLE' if hyst_on else 'stable'}</b> (low={low_thr:.3f}, high={high_thr:.3f})<br/>
            Head pose: <b>{pose_str}</b> (limits ±{debug_stats.get('max_abs_yaw_deg'):.0f}/±{debug_stats.get('max_abs_pitch_deg'):.0f}/±{debug_stats.get('max_abs_roll_deg'):.0f}°) |
            Rot step: <b>{rot_step:.2f}°</b> (thr={debug_stats.get('max_rotation_step_deg'):.1f}°)<br/>
            SNR: <b>{snr_str}</b> | Peak: <b>{hz_str}</b> | Algo: <b>{est.method or '--'}/{est.roi or '--'}</b> |
            Unstable frames: <b>{q.unstable_pct:.1f}%</b> (gate={debug_stats.get('max_unstable_pct'):.0f}%) | Trigger: <b>{q.frame_instability_reason}</b><br/>
            Window breakdown ({debug_stats.get('window_frames', 0)} frames): {breakdown}
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_measurement_csv(
    result: MeasurementResult,
    timeline_rows: Optional[List[Dict[str, object]]] = None,
) -> str:
    """Serialize frozen MeasurementResult (and optional timeline) to CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "key_or_index", "value_1", "value_2", "value_3", "value_4"])
    writer.writerow(["summary", "status", result.status, "", "", ""])
    writer.writerow([
        "summary",
        "final_bpm",
        f"{result.final_bpm:.2f}" if result.final_bpm is not None else "",
        f"{result.bpm_min:.2f}" if result.bpm_min is not None else "",
        f"{result.bpm_max:.2f}" if result.bpm_max is not None else "",
        result.confidence_level,
    ])
    writer.writerow([
        "summary",
        "durations_s",
        f"{result.clean_seconds:.2f}",
        f"{result.elapsed_seconds:.2f}",
        result.failure_reason,
        result.summary_text,
    ])
    writer.writerow(["segment", "index", "clean_range_s", "bpm", "method_roi", "snr_db_kept"])
    for seg in result.segments:
        writer.writerow([
            "segment",
            seg.segment_index,
            f"{seg.clean_start_s:.1f}-{seg.clean_end_s:.1f}",
            f"{seg.bpm:.2f}",
            f"{seg.method}/{seg.roi}",
            f"{seg.snr_db:.2f} (kept={seg.kept})",
        ])
    if timeline_rows:
        writer.writerow(["timeline"] + list(SESSION_CSV_COLUMNS))
        for row in timeline_rows:
            writer.writerow(["timeline"] + [row.get(col, "") for col in SESSION_CSV_COLUMNS])
    return buf.getvalue()


def _render_final_result(
    placeholder,
    result: MeasurementResult,
    calibration_offset_bpm: Optional[float] = None,
    calibration_enabled: bool = False,
) -> None:
    """Render the frozen final measurement card (completed or failed)."""
    if result.status == "completed" and result.final_bpm is not None:
        conf_colors = {
            "High": ("#E8F5E9", "#2E7D32", "#1B5E20"),
            "Medium": ("#FFF8E1", "#F59E0B", "#78350F"),
            "Low": ("#FDECEC", "#C62828", "#7F1D1D"),
        }
        bg, border, fg = conf_colors.get(result.confidence_level, ("#F8FAFC", "#475569", "#0F172A"))
        kept = sum(1 for s in result.segments if s.kept)
        cal_line = ""
        if calibration_enabled and calibration_offset_bpm is not None:
            cal_bpm = apply_personal_calibration(result.final_bpm, calibration_offset_bpm, True)
            cal_line = (
                f"<div style='font-size: 0.92rem; color: #0F172A; margin-top: 4px;'>"
                f"With optional personal calibration ({calibration_offset_bpm:+.1f} BPM): "
                f"<b>{cal_bpm:.1f} BPM</b></div>"
            )
        placeholder.markdown(
            f"""
            <div style="
                background-color: {bg};
                border: 2px solid {border};
                border-radius: 12px;
                padding: 18px;
                text-align: center;
                margin-bottom: 12px;
            ">
                <div style="font-size: 0.85rem; font-weight: 700; color: {fg}; letter-spacing: 0.06em; text-transform: uppercase;">
                    Final Measurement Result (Raw Measured)
                </div>
                <div style="font-size: 3.1rem; font-weight: 800; color: #0F172A; line-height: 1.15; margin: 6px 0;">
                    {result.final_bpm:.0f} BPM
                </div>
                <div style="font-size: 1.05rem; font-weight: 600; color: #1E293B;">
                    Range: {result.bpm_min:.0f}–{result.bpm_max:.0f} BPM &nbsp;|&nbsp; Confidence: <b>{result.confidence_level}</b>
                </div>
                {cal_line}
                <div style="font-size: 0.84rem; color: #475569; margin-top: 6px;">
                    {result.clean_seconds:.1f}s clean data in {result.elapsed_seconds:.1f}s &nbsp;|&nbsp; Segments kept: {kept}/{len(result.segments)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        placeholder.markdown(
            f"""
            <div style="
                background-color: #FDECEC;
                border: 2px solid #C62828;
                border-radius: 12px;
                padding: 18px;
                text-align: center;
                margin-bottom: 12px;
                color: #7F1D1D;
            ">
                <div style="font-size: 1.15rem; font-weight: 800;">
                    Could not get a reliable reading
                </div>
                <div style="font-size: 0.95rem; margin-top: 6px;">
                    Reason: <b>{result.failure_reason or 'insufficient clean data'}</b>
                    ({result.clean_seconds:.1f}s clean in {result.elapsed_seconds:.1f}s)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _init_session_state() -> None:
    if "probed_cameras" not in st.session_state:
        st.session_state.probed_cameras = []
    if "running" not in st.session_state:
        st.session_state.running = False
    if "measurement_requested" not in st.session_state:
        st.session_state.measurement_requested = False
    if "record_requested" not in st.session_state:
        st.session_state.record_requested = False
    if "frozen_measurement" not in st.session_state:
        st.session_state.frozen_measurement = None
    if "frozen_csv_text" not in st.session_state:
        st.session_state.frozen_csv_text = None
    if "last_csv_text" not in st.session_state:
        st.session_state.last_csv_text = None
    if "last_csv_path" not in st.session_state:
        st.session_state.last_csv_path = None
    if "last_session_rows" not in st.session_state:
        st.session_state.last_session_rows = []
    if "last_live_display" not in st.session_state:
        st.session_state.last_live_display = None
    if "personal_calibration_enabled" not in st.session_state:
        st.session_state.personal_calibration_enabled = False
    if "personal_calibration_offset" not in st.session_state:
        st.session_state.personal_calibration_offset = 0.0
    if "validation_last_msg" not in st.session_state:
        st.session_state.validation_last_msg = None
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home"


def _build_source_selector() -> Tuple[Optional[object], Optional[Path]]:
    """Render sidebar video source selector and return (selected_source, temp_upload_path)."""
    st.header("Video Source")
    source_mode = st.radio(
        "Select input type",
        (
            "Browser Camera (WebRTC)",
            "Local Webcam (OpenCV Index)",
            "IP Stream URL",
            "Upload Video File",
        ),
    )
    selected_source: Optional[object] = None
    temp_upload_path: Optional[Path] = None

    if source_mode == "Browser Camera (WebRTC)":
        st.caption("Uses your laptop or phone browser camera over WebRTC (works on Streamlit Community Cloud & local browsers).")
        selected_source = BROWSER_WEBCAM_SOURCE
    elif source_mode == "Local Webcam (OpenCV Index)":
        if st.button("Scan Cameras (0, 1, 2)"):
            st.session_state.probed_cameras = list_available_cameras((0, 1, 2))
        probed: List[CameraProbeResult] = st.session_state.probed_cameras
        if probed:
            labels = {
                c.index: f"Camera {c.index} ({c.width}x{c.height} @ {c.reported_fps:.0f} fps)"
                for c in probed
            }
            idx = st.selectbox(
                "Detected cameras",
                options=list(labels.keys()),
                format_func=lambda k: labels[k],
            )
            selected_source = int(idx)
        else:
            selected_source = int(
                st.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)
            )
    elif source_mode == "IP Stream URL":
        url = st.text_input(
            "Stream URL",
            placeholder="http://192.168.1.10:8080/video",
        )
        selected_source = url.strip() or None
    else:
        uploaded = st.file_uploader(
            "Upload a face video",
            type=["mp4", "avi", "mov", "mkv", "webm"],
        )
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                temp_upload_path = Path(tmp.name)
            selected_source = str(temp_upload_path)
    return selected_source, temp_upload_path


def _run_capture_and_session(
    *,
    selected_source: object,
    temp_upload_path: Optional[Path],
    motion_high_thr: float,
    motion_low_thr: float,
    min_seg_snr_db: float,
    max_jump_bpm_per_sec: float,
    show_debug: bool,
    video_placeholder,
    guidance_placeholder,
    rec_progress_placeholder,
    debug_placeholder,
    bpm_placeholder,
    fps_placeholder,
    conf_label,
    conf_bar,
    snr_label,
    snr_bar,
    extras_placeholder,
    win_label,
    win_bar,
    plot_placeholder,
    history_mode_label: str = "Live Estimator",
    on_measurement_done=None,
) -> None:
    """Shared real-time capture, processing, Part 2 HUD overlay, and 30s session loop."""
    recorder = SessionRecorder(duration_sec=60.0, sample_interval_sec=1.0)
    if st.session_state.record_requested:
        recorder.start()
    meas_session = MeasurementSession(
        target_clean_sec=30.0,
        max_total_sec=60.0,
        min_segment_snr_db=min_seg_snr_db,
    )
    if st.session_state.measurement_requested:
        meas_session.start()

    last_ui_ts: Optional[float] = None
    loop_perf_times: Deque[float] = deque(maxlen=60)
    src_kind = parse_source(selected_source)[1]
    use_threaded = src_kind in ("camera", "stream")
    live_stream_timing = src_kind in ("camera", "stream", "browser")
    if src_kind == "browser":
        ok_br, msg_br = is_browser_camera_ready(st.session_state)
        if not ok_br:
            st.warning(msg_br)
            st.session_state.running = False
            st.session_state.measurement_requested = False
            st.session_state.record_requested = False
            return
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
        ) as pipeline:
            for pkt in src.frames():
                if not st.session_state.running:
                    break

                loop_perf_times.append(time.perf_counter())
                real_fps = (
                    estimate_fps_from_timestamps(list(loop_perf_times))
                    if (live_stream_timing and len(loop_perf_times) >= 5)
                    else src.effective_fps
                )
                if real_fps is None:
                    real_fps = src.effective_fps

                out = pipeline.process_frame(pkt.frame, pkt.timestamp)
                rgb_vis = draw_roi_overlay(pkt.frame, out, fps=real_fps)
                video_placeholder.image(rgb_vis, channels="RGB", use_container_width=True)

                if recorder.active:
                    recorder.record(out)

                m_state = meas_session.state
                if m_state in ("settling", "measuring"):
                    m_state = meas_session.update(out)
                    if m_state in ("completed", "failed"):
                        recorder.stop()
                        res = meas_session.result
                        assert res is not None
                        csv_str = build_measurement_csv(res, recorder.rows)
                        st.session_state.frozen_measurement = res
                        st.session_state.frozen_csv_text = csv_str
                        st.session_state.last_csv_text = csv_str
                        st.session_state.last_session_rows = list(recorder.rows)
                        out_path = _REPO_ROOT / "sessions" / f"measurement_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        out_path.write_text(csv_str, encoding="utf-8")
                        st.session_state.last_csv_path = str(out_path)
                        ts_c, rgb_c = pipeline.estimator.buffer.get_clean_frame_arrays("forehead")
                        if ts_c.size < 32:
                            ts_c, rgb_c = pipeline.estimator.buffer.get_clean_frame_arrays("left_cheek")
                        br_final = estimate_breathing_rate_bpm(ts_c, rgb_c)
                        hrv_final = compute_hrv_rmssd_ms(out.pulse_wave, fps=30.0)
                        kept_snrs = [s.snr_db for s in res.segments if s.kept]
                        mean_snr = float(np.mean(kept_snrs)) if kept_snrs else out.estimate.snr_db
                        append_session_history(
                            _REPO_ROOT / "sessions" / "session_history.csv",
                            mode=history_mode_label,
                            result=res,
                            breathing_bpm=br_final,
                            hrv_rmssd_ms=hrv_final,
                            mean_snr_db=mean_snr,
                            method_used=dominant_method_from_result(res),
                        )
                        if on_measurement_done is not None:
                            on_measurement_done(res)
                        st.session_state.running = False
                        st.session_state.measurement_requested = False
                        st.session_state.record_requested = False
                        st.rerun()

                if should_refresh_ui(pkt.timestamp, last_ui_ts, interval_sec=1.0):
                    last_ui_ts = pkt.timestamp
                    st.session_state.last_live_display = _render_bpm_card(bpm_placeholder, out)
                    if real_fps is not None and real_fps > 0:
                        cap_fps = src.capture_fps if live_stream_timing else None
                        fps_note = (
                            f"Real FPS: **{real_fps:.1f} fps** (camera capture: {cap_fps:.1f} fps)"
                            if (cap_fps is not None and cap_fps > 0)
                            else f"Real FPS: **{real_fps:.1f} fps**"
                        )
                        fps_placeholder.caption(fps_note)
                    else:
                        fps_placeholder.caption("Real FPS: measuring...")

                    _render_guidance_box(guidance_placeholder, out.guidance, out.quality)

                    conf_pct = int(round(out.guidance.confidence * 100))
                    conf_label.caption(f"Signal Confidence: {conf_pct}%")
                    conf_bar.progress(float(np.clip(out.guidance.confidence, 0.0, 1.0)))

                    snr_ratio, snr_text = snr_db_to_bar_ratio(out.estimate.snr_db)
                    snr_label.caption(f"Signal Quality (SNR): {snr_text}")
                    snr_bar.progress(snr_ratio)

                    ts_c, rgb_c = pipeline.estimator.buffer.get_clean_frame_arrays("forehead")
                    if ts_c.size < 32:
                        ts_c, rgb_c = pipeline.estimator.buffer.get_clean_frame_arrays("left_cheek")
                    br_live = estimate_breathing_rate_bpm(ts_c, rgb_c)
                    hrv_live = compute_hrv_rmssd_ms(out.pulse_wave, fps=30.0)
                    br_disp = f"{br_live:.1f} breaths/min" if br_live is not None else "Collecting >= 12s..."
                    hrv_disp = f"{hrv_live:.1f} ms (experimental)" if hrv_live is not None else "Collecting >= 6s..."
                    extras_placeholder.markdown(
                        f"**Breathing Rate (0.1–0.5 Hz):** {br_disp} &nbsp;|&nbsp; "
                        f"**HRV RMSSD (experimental):** {hrv_disp}"
                    )

                    win_label.caption(out.guidance.progress_text)
                    win_bar.progress(float(np.clip(out.guidance.window_progress, 0.0, 1.0)))

                    if m_state == "settling":
                        rec_progress_placeholder.info(
                            f"Settling before 30s measurement... ({meas_session.pause_message or out.guidance.message})"
                        )
                    elif m_state == "measuring":
                        pct = float(np.clip(meas_session.clean_seconds / meas_session.target_clean_sec, 0.0, 1.0))
                        if meas_session.paused:
                            rec_progress_placeholder.progress(
                                pct,
                                text=f"Paused at {meas_session.clean_seconds:.1f}s / 30.0s clean — {meas_session.pause_message or 'Hold still'}",
                            )
                        else:
                            rec_progress_placeholder.progress(
                                pct,
                                text=f"Measuring clean signal: {meas_session.clean_seconds:.1f}s / 30.0s (elapsed {meas_session.elapsed_seconds:.0f}s / 60s)",
                            )

                    if show_debug:
                        _render_debug_panel(
                            debug_placeholder,
                            out,
                            fps=real_fps,
                            debug_stats=pipeline.estimator.quality_monitor.get_debug_stats(),
                        )
                    else:
                        debug_placeholder.empty()

                    fig = build_pulse_figure(
                        out.pulse_timestamps,
                        out.pulse_wave,
                        out.pulse_method,
                        out.pulse_roi,
                    )
                    plot_placeholder.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                if src.source_kind == "file":
                    eff = src.effective_fps or 25.0
                    time.sleep(min(0.04, 0.5 / eff))

            if meas_session.state in ("settling", "measuring"):
                recorder.stop()
                if meas_session.clean_seconds >= meas_session.segment_sec:
                    res = meas_session._finalize()
                else:
                    reason = meas_session._dominant_failure_reason()
                    res = MeasurementResult(
                        status="failed",
                        final_bpm=None,
                        bpm_min=None,
                        bpm_max=None,
                        confidence_level="None",
                        clean_seconds=meas_session.clean_seconds,
                        elapsed_seconds=meas_session.elapsed_seconds,
                        segments=(),
                        failure_reason=reason,
                        summary_text=f"Could not get a reliable reading ({reason}).",
                    )
                csv_str = build_measurement_csv(res, recorder.rows)
                st.session_state.frozen_measurement = res
                st.session_state.frozen_csv_text = csv_str
                st.session_state.last_csv_text = csv_str
                st.session_state.last_session_rows = list(recorder.rows)
                if on_measurement_done is not None:
                    on_measurement_done(res)
                st.session_state.measurement_requested = False
                st.session_state.record_requested = False
    except Exception as exc:
        st.error(f"Stream error: {exc}")
    finally:
        st.session_state.running = False
        if temp_upload_path is not None and temp_upload_path.exists():
            temp_upload_path.unlink(missing_ok=True)


def _render_validation_page(
    *,
    selected_source: Optional[object],
    temp_upload_path: Optional[Path],
    motion_high_thr: float,
    motion_low_thr: float,
    min_seg_snr_db: float,
    max_jump_bpm_per_sec: float,
    show_debug: bool,
) -> None:
    """Validation page: record pulse-oximeter vs 30s app pairs, show scatter & MAE, opt-in calibration."""
    st.subheader("Pulse Oximeter Validation & Optional Personal Calibration")
    st.caption(
        "Compare 30-second rPPG measurements side-by-side against a finger pulse oximeter. "
        "All saved rows store raw measured values; personal calibration is never applied automatically."
    )

    if st.session_state.validation_last_msg:
        st.success(st.session_state.validation_last_msg)

    in_col1, in_col2, in_col3 = st.columns(3)
    oximeter_bpm = float(
        in_col1.number_input("Pulse Oximeter Reading (BPM)", min_value=35.0, max_value=220.0, value=72.0, step=1.0)
    )
    skin_tone = in_col2.selectbox("Skin Tone Category", SKIN_TONE_CATEGORIES)
    light_cond = in_col3.selectbox("Light Condition", LIGHT_CONDITIONS, index=1)

    btn_c1, btn_c2 = st.columns([1.2, 0.8])
    if btn_c1.button("Start 30s Validation Measurement", type="primary", use_container_width=True):
        st.session_state.frozen_measurement = None
        st.session_state.frozen_csv_text = None
        st.session_state.last_live_display = None
        st.session_state.validation_last_msg = None
        st.session_state.running = True
        st.session_state.measurement_requested = True
        st.session_state.record_requested = True
    if btn_c2.button("Stop Validation", use_container_width=True):
        st.session_state.running = False
        st.session_state.measurement_requested = False
        st.session_state.record_requested = False

    col_video, col_metrics = st.columns([1.2, 1.0])
    with col_video:
        video_placeholder = st.empty()
        guidance_placeholder = st.empty()
        rec_progress_placeholder = st.empty()
        debug_placeholder = st.empty()
    with col_metrics:
        final_result_placeholder = st.empty()
        bpm_placeholder = st.empty()
        fps_placeholder = st.empty()
        conf_label = st.empty()
        conf_bar = st.empty()
        snr_label = st.empty()
        snr_bar = st.empty()
        extras_placeholder = st.empty()
        win_label = st.empty()
        win_bar = st.empty()
        plot_placeholder = st.empty()

    def _on_validation_complete(res: MeasurementResult) -> None:
        if res.status == "completed" and res.final_bpm is not None:
            method = dominant_method_from_result(res)
            row = append_validation_row(
                _VALIDATION_CSV_PATH,
                oximeter_bpm=oximeter_bpm,
                app_bpm=res.final_bpm,
                skin_tone_category=skin_tone,
                light_condition=light_cond,
                method_used=method,
                confidence_level=res.confidence_level,
            )
            st.session_state.validation_last_msg = (
                f"Saved validation reading: Oximeter = {row['oximeter_bpm']} BPM, "
                f"App = {row['app_bpm']} BPM ({method}), Error = {row['error_bpm']:+.1f} BPM."
            )
        else:
            st.session_state.validation_last_msg = (
                f"Validation run did not finish ({res.failure_reason or 'insufficient clean data'}); not logged."
            )

    if st.session_state.running:
        if selected_source is None:
            st.error("Please select a valid camera index, IP stream URL, or video file in the sidebar.")
            st.session_state.running = False
        else:
            _run_capture_and_session(
                selected_source=selected_source,
                temp_upload_path=temp_upload_path,
                motion_high_thr=motion_high_thr,
                motion_low_thr=motion_low_thr,
                min_seg_snr_db=min_seg_snr_db,
                max_jump_bpm_per_sec=max_jump_bpm_per_sec,
                show_debug=show_debug,
                video_placeholder=video_placeholder,
                guidance_placeholder=guidance_placeholder,
                rec_progress_placeholder=rec_progress_placeholder,
                debug_placeholder=debug_placeholder,
                bpm_placeholder=bpm_placeholder,
                fps_placeholder=fps_placeholder,
                conf_label=conf_label,
                conf_bar=conf_bar,
                snr_label=snr_label,
                snr_bar=snr_bar,
                extras_placeholder=extras_placeholder,
                win_label=win_label,
                win_bar=win_bar,
                plot_placeholder=plot_placeholder,
                history_mode_label="Validation",
                on_measurement_done=_on_validation_complete,
            )
    else:
        if st.session_state.frozen_measurement is not None:
            _render_final_result(
                final_result_placeholder,
                st.session_state.frozen_measurement,
                calibration_offset_bpm=st.session_state.personal_calibration_offset,
                calibration_enabled=st.session_state.personal_calibration_enabled,
            )
        video_placeholder.info("Enter your pulse oximeter BPM above and click **Start 30s Validation Measurement**.")
        fig = build_pulse_figure(None, None, None, None)
        plot_placeholder.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()
    rows = load_validation_rows(_VALIDATION_CSV_PATH)
    stats = compute_validation_stats(rows)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Readings Logged", stats.count)
    m2.metric("MAE (BPM)", f"{stats.mae_bpm:.2f}" if stats.mae_bpm is not None else "--")
    m3.metric("Within ±5 BPM", f"{stats.within_5_pct:.0f}%" if stats.within_5_pct is not None else "--")
    m4.metric("Mean Offset (Oxi − App)", f"{stats.mean_offset_bpm:+.2f}" if stats.mean_offset_bpm is not None else "--")

    st.subheader("Personal Calibration (Optional — Never Applied Automatically)")
    if stats.count < 10:
        st.info(f"Collect at least 10 readings to check for a consistent personal offset ({stats.count}/10 logged).")
    elif stats.consistent_offset_available and stats.mean_offset_bpm is not None:
        st.warning(
            f"Consistent offset detected across {stats.count} readings: "
            f"**{stats.mean_offset_bpm:+.2f} BPM** (SD = {stats.offset_std_bpm:.2f} BPM). "
            "You may choose to apply this offset or ignore it."
        )
        cal_c1, cal_c2 = st.columns(2)
        if cal_c1.button("Apply Personal Calibration", use_container_width=True):
            st.session_state.personal_calibration_enabled = True
            st.session_state.personal_calibration_offset = float(stats.mean_offset_bpm)
            st.rerun()
        if cal_c2.button("Ignore (Use Raw Measured BPM)", use_container_width=True):
            st.session_state.personal_calibration_enabled = False
            st.session_state.personal_calibration_offset = 0.0
            st.rerun()
    else:
        st.info(
            f"No consistent personal offset detected across {stats.count} readings "
            f"(mean offset = {stats.mean_offset_bpm:+.2f} BPM). Using raw measured BPM."
        )

    if st.session_state.personal_calibration_enabled:
        st.caption(
            f"Active optional personal calibration offset: **{st.session_state.personal_calibration_offset:+.2f} BPM** "
            "(raw measured BPM is always shown alongside it)."
        )

    chart_col, table_col = st.columns([1.0, 1.2])
    with chart_col:
        sfig = build_validation_scatter_figure(rows)
        st.pyplot(sfig, use_container_width=True)
        plt.close(sfig)
    with table_col:
        st.markdown("**Saved Validation Log**")
        if rows:
            st.dataframe(rows, use_container_width=True)
            st.download_button(
                label="Download Validation CSV",
                data=validation_rows_to_csv_text(rows),
                file_name="rppg_validation_log.csv",
                mime="text/csv",
            )
        else:
            st.caption("No validation rows saved yet.")


def main() -> None:
    st.set_page_config(page_title="Contactless rPPG Heart-Rate Estimator", layout="wide")
    _init_session_state()

    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 10px 14px;
        }
        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Contactless Heart-Rate Estimator (rPPG)")
    disclaimer_ph = st.empty()

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Mode / Page",
            (
                "Home",
                "Live Estimator",
                "Telemedicine",
                "Elderly / Home Monitoring",
                "Fitness / Wellness",
                "Validation",
                "Session History",
            ),
        )
        if page != st.session_state.active_page:
            st.session_state.active_page = page
            st.session_state.running = False
            st.session_state.measurement_requested = False
            st.session_state.record_requested = False

        if page != "Telemedicine":
            disclaimer_ph.warning(f"**Disclaimer:** {DISCLAIMER_TEXT}")

        st.divider()
        selected_source, temp_upload_path = _build_source_selector()

        if page == "Live Estimator":
            st.divider()
            if st.button("Start Measurement (30s Clean)", type="primary", use_container_width=True):
                st.session_state.frozen_measurement = None
                st.session_state.frozen_csv_text = None
                st.session_state.last_live_display = None
                st.session_state.running = True
                st.session_state.measurement_requested = True
                st.session_state.record_requested = True

            col_a, col_b = st.columns(2)
            if col_a.button("Live Preview", use_container_width=True):
                st.session_state.running = True
                st.session_state.measurement_requested = False
            if col_b.button("Stop", use_container_width=True):
                st.session_state.running = False
                st.session_state.measurement_requested = False
                st.session_state.record_requested = False

        st.divider()
        st.subheader("Motion & Signal Settings")
        motion_high_thr = st.slider(
            "Unstable threshold (high)",
            min_value=0.015,
            max_value=0.120,
            value=0.045,
            step=0.005,
            format="%.3f",
        )
        motion_low_thr = st.slider(
            "Stable return threshold (low)",
            min_value=0.005,
            max_value=0.080,
            value=0.025,
            step=0.005,
            format="%.3f",
        )
        if motion_low_thr >= motion_high_thr:
            motion_low_thr = max(0.005, motion_high_thr - 0.005)

        min_seg_snr_db = st.slider(
            "Min segment SNR (dB)",
            min_value=-3.0,
            max_value=6.0,
            value=0.0,
            step=0.5,
            format="%.1f",
        )
        max_jump_bpm_per_sec = st.slider(
            "Max live BPM jump (BPM/s)",
            min_value=2.0,
            max_value=20.0,
            value=8.0,
            step=1.0,
            format="%.0f",
        )

        st.divider()
        show_debug = st.checkbox("Show Debug Panel", value=True)

    if page == "Home":
        render_home_page()
        return

    # Mount the single persistent browser WebRTC camera widget on interactive camera pages
    if (
        selected_source is not None
        and parse_source(selected_source)[1] == "browser"
        and page in ("Live Estimator", "Telemedicine", "Fitness / Wellness", "Validation")
    ):
        render_browser_camera_panel(key="pulse_browser_webrtc", expanded=True)

    if page == "Telemedicine":
        render_telemedicine_page(
            repo_root=_REPO_ROOT,
            selected_source=selected_source,
            temp_upload_path=temp_upload_path,
            motion_high_thr=motion_high_thr,
            motion_low_thr=motion_low_thr,
            min_seg_snr_db=min_seg_snr_db,
            max_jump_bpm_per_sec=max_jump_bpm_per_sec,
            draw_overlay_fn=draw_roi_overlay,
            render_bpm_fn=_render_bpm_card,
            render_guidance_fn=_render_guidance_box,
            build_pulse_fn=build_pulse_figure,
            should_refresh_fn=should_refresh_ui,
        )
        return

    if page == "Elderly / Home Monitoring":
        render_elderly_monitoring_page(
            repo_root=_REPO_ROOT,
            selected_source=selected_source,
            temp_upload_path=temp_upload_path,
            motion_high_thr=motion_high_thr,
            motion_low_thr=motion_low_thr,
            max_jump_bpm_per_sec=max_jump_bpm_per_sec,
            draw_overlay_fn=draw_roi_overlay,
            should_refresh_fn=should_refresh_ui,
        )
        return

    if page == "Fitness / Wellness":
        render_fitness_page(
            repo_root=_REPO_ROOT,
            selected_source=selected_source,
            temp_upload_path=temp_upload_path,
            motion_high_thr=motion_high_thr,
            motion_low_thr=motion_low_thr,
            min_seg_snr_db=min_seg_snr_db,
            max_jump_bpm_per_sec=max_jump_bpm_per_sec,
            draw_overlay_fn=draw_roi_overlay,
            render_bpm_fn=_render_bpm_card,
            render_guidance_fn=_render_guidance_box,
            should_refresh_fn=should_refresh_ui,
        )
        return

    if page == "Validation":
        _render_validation_page(
            selected_source=selected_source,
            temp_upload_path=temp_upload_path,
            motion_high_thr=motion_high_thr,
            motion_low_thr=motion_low_thr,
            min_seg_snr_db=min_seg_snr_db,
            max_jump_bpm_per_sec=max_jump_bpm_per_sec,
            show_debug=show_debug,
        )
        return

    if page == "Session History":
        render_session_history_page(repo_root=_REPO_ROOT)
        return

    col_video, col_metrics = st.columns([1.25, 1.0])

    with col_video:
        video_placeholder = st.empty()
        guidance_placeholder = st.empty()
        rec_progress_placeholder = st.empty()
        debug_placeholder = st.empty()

    with col_metrics:
        final_result_placeholder = st.empty()
        bpm_placeholder = st.empty()
        fps_placeholder = st.empty()
        conf_label = st.empty()
        conf_bar = st.empty()
        snr_label = st.empty()
        snr_bar = st.empty()
        extras_placeholder = st.empty()
        win_label = st.empty()
        win_bar = st.empty()
        plot_placeholder = st.empty()

    if st.session_state.frozen_measurement is not None:
        _render_final_result(
            final_result_placeholder,
            st.session_state.frozen_measurement,
            calibration_offset_bpm=st.session_state.personal_calibration_offset,
            calibration_enabled=st.session_state.personal_calibration_enabled,
        )
        act_col1, act_col2 = col_metrics.columns(2)
        if act_col1.button("Measure again", type="primary", use_container_width=True):
            st.session_state.frozen_measurement = None
            st.session_state.frozen_csv_text = None
            st.session_state.last_live_display = None
            st.session_state.running = True
            st.session_state.measurement_requested = True
            st.session_state.record_requested = True
            st.rerun()
        if st.session_state.frozen_csv_text:
            act_col2.download_button(
                label="Download result (CSV)",
                data=st.session_state.frozen_csv_text,
                file_name="rppg_measurement_result.csv",
                mime="text/csv",
                use_container_width=True,
            )

    if st.session_state.running:
        if selected_source is None:
            st.error("Please select a valid camera index, IP stream URL, or upload a video file.")
            st.session_state.running = False
        else:
            _run_capture_and_session(
                selected_source=selected_source,
                temp_upload_path=temp_upload_path,
                motion_high_thr=motion_high_thr,
                motion_low_thr=motion_low_thr,
                min_seg_snr_db=min_seg_snr_db,
                max_jump_bpm_per_sec=max_jump_bpm_per_sec,
                show_debug=show_debug,
                video_placeholder=video_placeholder,
                guidance_placeholder=guidance_placeholder,
                rec_progress_placeholder=rec_progress_placeholder,
                debug_placeholder=debug_placeholder,
                bpm_placeholder=bpm_placeholder,
                fps_placeholder=fps_placeholder,
                conf_label=conf_label,
                conf_bar=conf_bar,
                snr_label=snr_label,
                snr_bar=snr_bar,
                extras_placeholder=extras_placeholder,
                win_label=win_label,
                win_bar=win_bar,
                plot_placeholder=plot_placeholder,
                history_mode_label="Live Estimator",
            )
    else:
        if st.session_state.last_live_display is not None:
            _render_bpm_card_state(bpm_placeholder, st.session_state.last_live_display)
        video_placeholder.info("Choose a video source in the sidebar and click **Start Measurement (30s Clean)** or **Live Preview**.")
        fig = build_pulse_figure(None, None, None, None)
        plot_placeholder.pyplot(fig, use_container_width=True)
        plt.close(fig)

    if st.session_state.last_csv_text:
        st.divider()
        st.subheader("Last Recorded Session")
        if st.session_state.last_csv_path:
            st.caption(f"Saved locally to: `{st.session_state.last_csv_path}`")
        st.download_button(
            label="Download Session CSV",
            data=st.session_state.last_csv_text,
            file_name=Path(st.session_state.last_csv_path or "rppg_session.csv").name,
            mime="text/csv",
        )
        if st.session_state.last_session_rows:
            st.dataframe(st.session_state.last_session_rows, use_container_width=True)


if __name__ == "__main__":
    main()
