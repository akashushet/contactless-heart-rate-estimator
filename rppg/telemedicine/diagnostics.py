"""Live runtime rPPG diagnostics, ROI debug overlay, and Step 8 failure-reason classification."""

from __future__ import annotations

import html
import math
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from rppg.camera import VideoSource, parse_source
from rppg.estimator import PipelineFrameOutput, RPPGPipeline
from rppg.methods import compute_rppg
from rppg.roi import ROI_NAMES

REASON_CAMERA_NOT_CAPTURING = "Camera is not capturing frames."
REASON_FACE_NOT_DETECTED = "Face not detected."
REASON_FOREHEAD_UNAVAILABLE = "Forehead ROI unavailable."
REASON_CHEEK_UNAVAILABLE = "Cheek ROI unavailable."
REASON_INSUFFICIENT_FRAMES = "Insufficient valid frames."
REASON_EXCESSIVE_MOTION = "Excessive motion detected."
REASON_INSUFFICIENT_LIGHT = "Lighting is insufficient."
REASON_LOW_VARIATION = "Signal variation too low."
REASON_BANDPASS_INVALID = "Bandpass filter returned invalid data."
REASON_BPM_FAILED = "BPM calculation failed."
REASON_BACKEND_MISSING = "Patient signal not received by backend."


def _roi_bbox_and_size(poly: Optional[np.ndarray]) -> Tuple[str, str]:
    if poly is None or poly.size == 0:
        return "None", "0x0"
    x1 = int(np.min(poly[:, 0]))
    y1 = int(np.min(poly[:, 1]))
    x2 = int(np.max(poly[:, 0]))
    y2 = int(np.max(poly[:, 1]))
    return f"({x1}, {y1})–({x2}, {y2})", f"{max(0, x2 - x1)}x{max(0, y2 - y1)} px"


def _face_bbox_str(out: PipelineFrameOutput, frame_shape: Tuple[int, int]) -> str:
    roi_res = out.roi_result
    if not roi_res.face_detected:
        return "None"
    pts_list = []
    if roi_res.landmarks_px is not None and roi_res.landmarks_px.size > 0:
        pts_list.append(roi_res.landmarks_px[:, :2])
    elif roi_res.rois:
        for r in roi_res.rois.values():
            if r.polygon.size > 0:
                pts_list.append(r.polygon.astype(np.float32))
    if not pts_list:
        return "None"
    pts = np.vstack(pts_list)
    h, w = frame_shape
    x1 = int(max(0, np.floor(np.min(pts[:, 0]))))
    y1 = int(max(0, np.floor(np.min(pts[:, 1]))))
    x2 = int(min(w - 1, np.ceil(np.max(pts[:, 0]))))
    y2 = int(min(h - 1, np.ceil(np.max(pts[:, 1]))))
    return f"({x1}, {y1})–({x2}, {y2}) [{max(0, x2 - x1)}x{max(0, y2 - y1)}]"


def classify_rppg_failure_reason(
    *,
    camera_open: bool,
    captured_frames: int,
    out: Optional[PipelineFrameOutput],
    valid_roi_pixels: int,
    green_std: Optional[float],
    filtered_len: int,
    filtered_std: Optional[float],
    filtered_finite: bool,
    clean_sec: float,
    min_window_sec: float = 10.0,
) -> str:
    """Return concrete, truthful Step 8 diagnostic status / failure reason."""
    if not camera_open or captured_frames <= 0:
        return REASON_CAMERA_NOT_CAPTURING
    if out is None:
        return REASON_CAMERA_NOT_CAPTURING

    roi_res = out.roi_result
    if not roi_res.face_detected:
        return REASON_FACE_NOT_DETECTED

    fh_roi = roi_res.rois.get("forehead")
    lc_roi = roi_res.rois.get("left_cheek")
    rc_roi = roi_res.rois.get("right_cheek")
    if fh_roi is None or fh_roi.valid_pixels < 10:
        return REASON_FOREHEAD_UNAVAILABLE
    if (lc_roi is None or lc_roi.valid_pixels < 10) and (rc_roi is None or rc_roi.valid_pixels < 10):
        return REASON_CHEEK_UNAVAILABLE
    if valid_roi_pixels <= 0:
        return REASON_FOREHEAD_UNAVAILABLE

    if not out.quality.lighting_usable:
        return f"{REASON_INSUFFICIENT_LIGHT} ({out.quality.lighting_state})"
    if out.quality.frame_unstable:
        return f"{REASON_EXCESSIVE_MOTION} (unstable={out.quality.unstable_pct:.0f}%)"

    if not filtered_finite:
        return REASON_BANDPASS_INVALID

    if green_std is not None and green_std <= 1e-6 and captured_frames >= 20:
        return REASON_LOW_VARIATION

    if clean_sec < min_window_sec:
        return f"{REASON_INSUFFICIENT_FRAMES} ({clean_sec:.1f}s / {min_window_sec:.0f}s clean needed for first BPM)"

    if out.estimate.bpm is None:
        if filtered_len >= 16 and filtered_std is not None and filtered_std <= 1e-8:
            return REASON_LOW_VARIATION
        return f"{REASON_BPM_FAILED} ({out.estimate.status})"

    return f"Active ({out.estimate.method or 'rPPG'} @ {out.estimate.bpm:.1f} BPM)"


def collect_rppg_diagnostics(
    *,
    src: Optional[VideoSource],
    selected_source: Optional[object],
    pipeline: Optional[RPPGPipeline],
    out: Optional[PipelineFrameOutput],
    frame_shape: Tuple[int, int],
    real_fps: Optional[float],
    captured_frames: int,
    avg_bpm: Optional[float],
    sq_pct: float,
    sq_status: str,
) -> Dict[str, Any]:
    """Collect real runtime diagnostic telemetry across Camera, MediaPipe, ROIs, Signal Processing, and BPM."""
    src_arg, src_kind = parse_source(selected_source) if selected_source is not None else ("None", "none")
    if src_kind == "browser":
        src_arg = "Browser Camera (WebRTC)"
    cam_open = bool(src is not None and src.is_open)
    frame_h, frame_w = frame_shape if frame_shape[0] > 0 else (0, 0)
    if (frame_w == 0 or frame_h == 0) and src is not None:
        frame_w, frame_h = src.frame_size

    face_det = bool(out is not None and out.roi_result.face_detected)
    lm_count = (
        int(out.roi_result.landmarks_px.shape[0])
        if (out is not None and out.roi_result.landmarks_px is not None)
        else 0
    )

    roi_info: Dict[str, Dict[str, Any]] = {}
    total_valid_px = 0
    for name in ROI_NAMES:
        roi = out.roi_result.rois.get(name) if out is not None else None
        if roi is not None:
            coords, dims = _roi_bbox_and_size(roi.polygon)
            total_valid_px += int(roi.valid_pixels)
            roi_info[name] = {
                "coords": coords,
                "size": dims,
                "valid_pixels": int(roi.valid_pixels),
            }
        else:
            roi_info[name] = {"coords": "None", "size": "0x0", "valid_pixels": 0}

    valid_frames = 0
    rejected_frames = 0
    clean_sec = 0.0
    green_mean: Optional[float] = None
    green_std: Optional[float] = None
    chrom_ok = False
    pos_ok = False
    filt_len = 0
    filt_std: Optional[float] = None
    filt_finite = True

    if pipeline is not None:
        buf = pipeline.estimator.buffer
        flags = list(buf._frame_clean_flags)
        valid_frames = sum(1 for _, ok in flags if ok)
        rejected_frames = sum(1 for _, ok in flags if not ok)
        clean_sec = float(buf.clean_duration_sec)

        # Compute actual Green channel statistics & CHROM/POS signal checks from buffered ROI trace
        active_roi = out.estimate.roi if (out and out.estimate.roi in ROI_NAMES) else "forehead"
        ts_arr, rgb_arr = buf.get_clean_frame_arrays(active_roi)
        if ts_arr.size < 2:
            for alt in ROI_NAMES:
                ts_arr, rgb_arr = buf.get_clean_frame_arrays(alt)
                if ts_arr.size >= 2:
                    break
        if rgb_arr.shape[0] >= 2:
            green_mean = float(np.mean(rgb_arr[:, 1]))
            green_std = float(np.std(rgb_arr[:, 1]))

        traces = buf.get_resampled_traces(min_duration_sec=2.0)
        if traces:
            tr = traces.get(active_roi) or next(iter(traces.values()))
            if tr.rgb.shape[0] >= 16:
                try:
                    w_chrom = compute_rppg(tr.rgb, tr.fps, method="CHROM")
                    chrom_ok = bool(w_chrom.size >= 16 and np.all(np.isfinite(w_chrom)) and np.std(w_chrom) > 1e-8)
                except Exception:
                    chrom_ok = False
                try:
                    w_pos = compute_rppg(tr.rgb, tr.fps, method="POS")
                    pos_ok = bool(w_pos.size >= 16 and np.all(np.isfinite(w_pos)) and np.std(w_pos) > 1e-8)
                except Exception:
                    pos_ok = False

    if out is not None and out.pulse_wave is not None:
        filt_len = int(out.pulse_wave.size)
        filt_finite = bool(np.all(np.isfinite(out.pulse_wave)))
        if filt_len > 0 and filt_finite:
            filt_std = float(np.std(out.pulse_wave))

    reason = classify_rppg_failure_reason(
        camera_open=cam_open,
        captured_frames=captured_frames,
        out=out,
        valid_roi_pixels=total_valid_px,
        green_std=green_std,
        filtered_len=filt_len,
        filtered_std=filt_std,
        filtered_finite=filt_finite,
        clean_sec=clean_sec,
        min_window_sec=pipeline.estimator.min_window_sec if pipeline else 10.0,
    )

    return {
        "camera": {
            "open": cam_open,
            "source_kind": src_kind,
            "source": str(src_arg),
            "width": int(frame_w),
            "height": int(frame_h),
            "actual_fps": round(float(real_fps), 1) if (real_fps is not None and math.isfinite(real_fps)) else None,
            "capture_status": "Capturing" if (cam_open and captured_frames > 0) else ("Opened (0 frames)" if cam_open else "Closed / Not Running"),
        },
        "mediapipe": {
            "face_detected": face_det,
            "face_bbox": _face_bbox_str(out, (frame_h, frame_w)) if out is not None else "None",
            "landmarks_detected": lm_count > 0,
            "landmark_count": lm_count,
        },
        "roi": {
            "forehead": roi_info["forehead"],
            "left_cheek": roi_info["left_cheek"],
            "right_cheek": roi_info["right_cheek"],
            "total_valid_pixels": total_valid_px,
        },
        "signal": {
            "captured_frames": int(captured_frames),
            "valid_frames": int(valid_frames),
            "rejected_frames": int(rejected_frames),
            "clean_sec": round(clean_sec, 1),
            "green_mean": round(green_mean, 2) if green_mean is not None else None,
            "green_std": round(green_std, 4) if green_std is not None else None,
            "chrom_available": chrom_ok,
            "pos_available": pos_ok,
            "filtered_len": filt_len,
            "filtered_std": round(filt_std, 5) if filt_std is not None else None,
            "snr_db": round(float(out.estimate.snr_db), 2) if (out and out.estimate.snr_db is not None) else None,
        },
        "heart_rate": {
            "current_bpm": round(float(out.estimate.bpm), 1) if (out and out.estimate.bpm is not None) else None,
            "average_bpm": round(float(avg_bpm), 1) if avg_bpm is not None else None,
            "signal_quality": f"{sq_status} ({sq_pct:.0f}%)",
            "calc_status": out.estimate.status if out else "idle",
            "reason": reason,
        },
    }


def render_diagnostics_html(diag: Dict[str, Any]) -> str:
    """Format live Advanced rPPG Diagnostics table cleanly for Streamlit dark UI."""
    cam = diag["camera"]
    mp_d = diag["mediapipe"]
    roi = diag["roi"]
    sig = diag["signal"]
    hr = diag["heart_rate"]

    return f"""
    <div class="telemed-card" style="font-family:ui-monospace,Consolas,monospace;font-size:0.79rem;line-height:1.55;">
      <div style="color:#93C5FD;font-weight:700;margin-bottom:4px;">CAMERA</div>
      Open: <b>{cam['open']}</b> | Source: <b>{html.escape(cam['source_kind'])} ({html.escape(cam['source'])})</b> |
      Size: <b>{cam['width']}x{cam['height']}</b> | Actual FPS: <b>{cam['actual_fps'] if cam['actual_fps'] is not None else 'N/A'}</b> |
      Status: <b>{html.escape(cam['capture_status'])}</b><br/><br/>

      <div style="color:#93C5FD;font-weight:700;margin-bottom:4px;">MEDIAPIPE</div>
      Face Detected: <b>{mp_d['face_detected']}</b> | Face BBox: <b>{html.escape(mp_d['face_bbox'])}</b> |
      Landmarks: <b>{mp_d['landmarks_detected']} ({mp_d['landmark_count']} pts)</b><br/><br/>

      <div style="color:#93C5FD;font-weight:700;margin-bottom:4px;">ROI EXTRACTION</div>
      Forehead: <b>{html.escape(roi['forehead']['coords'])}</b> ({html.escape(roi['forehead']['size'])}, {roi['forehead']['valid_pixels']} px)<br/>
      Left Cheek: <b>{html.escape(roi['left_cheek']['coords'])}</b> ({html.escape(roi['left_cheek']['size'])}, {roi['left_cheek']['valid_pixels']} px)<br/>
      Right Cheek: <b>{html.escape(roi['right_cheek']['coords'])}</b> ({html.escape(roi['right_cheek']['size'])}, {roi['right_cheek']['valid_pixels']} px)<br/>
      Total Valid ROI Pixels: <b>{roi['total_valid_pixels']}</b><br/><br/>

      <div style="color:#93C5FD;font-weight:700;margin-bottom:4px;">SIGNAL PROCESSING</div>
      Frames — Captured: <b>{sig['captured_frames']}</b> | Valid: <b>{sig['valid_frames']}</b> | Rejected: <b>{sig['rejected_frames']}</b> | Clean Span: <b>{sig['clean_sec']}s</b><br/>
      Green Mean: <b>{sig['green_mean'] if sig['green_mean'] is not None else 'N/A'}</b> |
      Green Std: <b>{sig['green_std'] if sig['green_std'] is not None else 'N/A'}</b> |
      CHROM Ready: <b>{sig['chrom_available']}</b> | POS Ready: <b>{sig['pos_available']}</b><br/>
      Filtered Len: <b>{sig['filtered_len']}</b> | Filtered Std: <b>{sig['filtered_std'] if sig['filtered_std'] is not None else 'N/A'}</b> |
      SNR: <b>{f"{sig['snr_db']:+.2f} dB" if sig['snr_db'] is not None else 'N/A'}</b><br/><br/>

      <div style="color:#93C5FD;font-weight:700;margin-bottom:4px;">HEART RATE</div>
      Current BPM: <b>{hr['current_bpm'] if hr['current_bpm'] is not None else '--'}</b> |
      Average BPM: <b>{hr['average_bpm'] if hr['average_bpm'] is not None else '--'}</b> |
      Quality: <b>{html.escape(hr['signal_quality'])}</b> | Status: <b>{html.escape(hr['calc_status'])}</b><br/>
      Reason / Status Detail: <b style="color:#FDE047;">{html.escape(hr['reason'])}</b>
    </div>
    """


def draw_debug_roi_rectangles(frame_rgb: np.ndarray, out: PipelineFrameOutput) -> np.ndarray:
    """Draw clearly labeled Forehead and Cheek ROI bounding rectangles over an RGB display frame."""
    if not out.roi_result.face_detected or not out.roi_result.rois:
        return frame_rgb
    vis = frame_rgb.copy()
    colors_rgb = {
        "forehead": (80, 235, 110),
        "left_cheek": (60, 195, 255),
        "right_cheek": (255, 190, 60),
    }
    labels = {"forehead": "FOREHEAD", "left_cheek": "L CHEEK", "right_cheek": "R CHEEK"}
    for name in ROI_NAMES:
        roi = out.roi_result.rois.get(name)
        if roi is None or roi.polygon.size == 0:
            continue
        x1 = int(np.min(roi.polygon[:, 0]))
        y1 = int(np.min(roi.polygon[:, 1]))
        x2 = int(np.max(roi.polygon[:, 0]))
        y2 = int(np.max(roi.polygon[:, 1]))
        col = colors_rgb.get(name, (220, 220, 220))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        tag = f"{labels.get(name, name)} ({roi.valid_pixels}px)"
        cv2.putText(vis, tag, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
    return vis
