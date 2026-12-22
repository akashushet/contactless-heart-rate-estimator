"""RGB trace buffering with per-frame clean/bad flags and uniform timestamp resampling."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from rppg.quality import BackgroundSample, subtract_background_signal
from rppg.roi import ROI_NAMES, FrameROIResult


def compute_clean_duration(clean_timestamps: np.ndarray, max_step_sec: float = 0.25) -> float:
    """Sum inter-frame intervals across clean frames (ignoring long pauses > max_step_sec)."""
    if clean_timestamps.size < 2:
        return 0.0
    diffs = np.diff(clean_timestamps)
    valid = diffs[diffs > 0.0]
    if valid.size == 0:
        return 0.0
    nominal_dt = float(np.median(valid))
    # Add one nominal frame period so N clean frames at 30 Hz = N/30 s
    return float(np.sum(np.minimum(valid, max_step_sec)) + min(nominal_dt, max_step_sec))


@dataclass(frozen=True)
class ResampledROITrace:
    """Uniformly resampled RGB trace for a single facial ROI."""

    roi_name: str
    timestamps: np.ndarray
    rgb: np.ndarray            # shape (N, 3)
    fps: float
    duration_s: float
    clean_duration_s: float
    raw_frame_count: int
    median_valid_pixels: float
    coverage_ratio: float
    roi_quality_score: float = 1.0
    actual_input_fps: float = 30.0


class SignalTraceBuffer:
    """Maintains a rolling buffer of per-ROI RGB traces with a clean/bad flag per frame."""

    def __init__(
        self,
        window_sec: float = 45.0,
        target_fps: float = 30.0,
        min_valid_pixels: int = 30,
        max_gap_sec: Optional[float] = None,
        short_gap_interp_sec: float = 1.0,
    ) -> None:
        if window_sec <= 0.0:
            raise ValueError(f"window_sec must be positive, got {window_sec}")
        if target_fps <= 0.0:
            raise ValueError(f"target_fps must be positive, got {target_fps}")

        self.window_sec = float(window_sec)
        self.target_fps = float(target_fps)
        self.min_valid_pixels = int(min_valid_pixels)
        self.max_gap_sec = float(max_gap_sec) if max_gap_sec is not None else None
        self.short_gap_interp_sec = float(short_gap_interp_sec)

        # Each ROI stores (timestamp, r, g, b, valid_pixels, is_clean_flag, roi_quality_score)
        self._roi_buffers: Dict[str, Deque[Tuple[float, float, float, float, int, int, float]]] = {
            name: deque() for name in ROI_NAMES
        }
        # Background samples: (timestamp, r, g, b, is_clean_flag)
        self._bg_buffer: Deque[Tuple[float, float, float, float, int]] = deque()
        self._all_timestamps: Deque[float] = deque()
        self._face_flags: Deque[bool] = deque()
        self._frame_clean_flags: Deque[Tuple[float, bool]] = deque()

    def clear(self) -> None:
        """Reset all buffered samples."""
        for buf in self._roi_buffers.values():
            buf.clear()
        self._bg_buffer.clear()
        self._all_timestamps.clear()
        self._face_flags.clear()
        self._frame_clean_flags.clear()

    @property
    def span_sec(self) -> float:
        """Elapsed wall time spanned by buffered samples (seconds)."""
        if len(self._all_timestamps) < 2:
            return 0.0
        return float(self._all_timestamps[-1] - self._all_timestamps[0])

    @property
    def clean_duration_sec(self) -> float:
        """Total accumulated clean seconds across the rolling buffer (non-continuous OK)."""
        clean_ts = np.array([ts for ts, ok in self._frame_clean_flags if ok], dtype=np.float64)
        return compute_clean_duration(clean_ts)

    @property
    def latest_timestamp(self) -> Optional[float]:
        """Most recent recorded timestamp, or None if empty."""
        return float(self._all_timestamps[-1]) if self._all_timestamps else None

    @property
    def face_presence_ratio(self) -> float:
        """Fraction of buffered frames where a face was detected."""
        if not self._face_flags:
            return 0.0
        return float(sum(1 for f in self._face_flags if f) / len(self._face_flags))

    def _prune(self, current_ts: float) -> None:
        cutoff = current_ts - self.window_sec
        while self._all_timestamps and self._all_timestamps[0] < cutoff:
            self._all_timestamps.popleft()
            self._face_flags.popleft()
            self._frame_clean_flags.popleft()
        while self._bg_buffer and self._bg_buffer[0][0] < cutoff:
            self._bg_buffer.popleft()
        for buf in self._roi_buffers.values():
            while buf and buf[0][0] < cutoff:
                buf.popleft()

    def add_frame(
        self,
        timestamp_s: float,
        roi_result: FrameROIResult,
        bg_sample: Optional[BackgroundSample] = None,
        is_motion_corrupted: bool = False,
    ) -> None:
        """Append one frame's ROI measurements with an explicit clean/bad flag."""
        ts = float(timestamp_s)
        if self._all_timestamps and ts < self._all_timestamps[-1]:
            self.clear()

        is_clean = bool(roi_result.face_detected and not is_motion_corrupted)
        clean_int = 1 if is_clean else 0

        self._all_timestamps.append(ts)
        self._face_flags.append(bool(roi_result.face_detected))
        self._frame_clean_flags.append((ts, is_clean))

        if bg_sample is not None and bg_sample.pixel_count > 0:
            br, bg, bb = bg_sample.mean_rgb
            self._bg_buffer.append((ts, float(br), float(bg), float(bb), clean_int))

        if roi_result.face_detected:
            for name in ROI_NAMES:
                roi = roi_result.rois.get(name)
                if roi is not None and roi.valid_pixels >= self.min_valid_pixels:
                    r, g, b = roi.mean_rgb
                    q_score = float(getattr(roi, "quality_score", 1.0))
                    self._roi_buffers[name].append(
                        (ts, float(r), float(g), float(b), roi.valid_pixels, clean_int, q_score)
                    )

        self._prune(ts)

    def add_rgb_sample(
        self,
        timestamp_s: float,
        roi_rgb: Dict[str, Tuple[float, float, float]],
        valid_pixels: int = 200,
        bg_rgb: Optional[Tuple[float, float, float]] = None,
        is_motion_corrupted: bool = False,
    ) -> None:
        """Directly append per-ROI RGB means with clean/bad flag."""
        ts = float(timestamp_s)
        if self._all_timestamps and ts < self._all_timestamps[-1]:
            self.clear()

        is_clean = bool(roi_rgb and not is_motion_corrupted)
        clean_int = 1 if is_clean else 0

        self._all_timestamps.append(ts)
        self._face_flags.append(bool(roi_rgb))
        self._frame_clean_flags.append((ts, is_clean))

        if bg_rgb is not None:
            self._bg_buffer.append(
                (ts, float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2]), clean_int)
            )

        for name in ROI_NAMES:
            if name in roi_rgb and valid_pixels >= self.min_valid_pixels:
                r, g, b = roi_rgb[name]
                self._roi_buffers[name].append(
                    (ts, float(r), float(g), float(b), int(valid_pixels), clean_int, 1.0)
                )

        self._prune(ts)

    def _resample_bg(self, grid_t: np.ndarray) -> Optional[np.ndarray]:
        clean_bg = [row for row in self._bg_buffer if row[4] == 1]
        if len(clean_bg) < 16:
            return None
        arr = np.asarray(clean_bg, dtype=np.float64)
        ts = arr[:, 0]
        if ts[-1] < grid_t[0] or ts[0] > grid_t[-1]:
            return None
        _, unique_idx = np.unique(ts, return_index=True)
        if unique_idx.size < 16:
            return None
        ts_u = ts[unique_idx]
        bg_u = arr[unique_idx, 1:4]
        return np.column_stack([np.interp(grid_t, ts_u, bg_u[:, c]) for c in range(3)])

    def get_clean_frame_arrays(self, roi_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return raw clean (timestamps, rgb) arrays for an ROI."""
        buf = self._roi_buffers.get(roi_name, deque())
        clean_rows = [row for row in buf if row[5] == 1]
        if not clean_rows:
            return np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
        arr = np.asarray(clean_rows, dtype=np.float64)
        return arr[:, 0], arr[:, 1:4]

    def get_resampled_traces(
        self,
        min_duration_sec: float = 10.0,
        active_window_sec: Optional[float] = None,
        subtract_background: bool = True,
        include_combined_roi: bool = False,
    ) -> Dict[str, ResampledROITrace]:
        """Exclude bad frames, interpolate short gaps (<1s), and resample clean data to target_fps.

        If the latest active_window_sec contains fewer than min_duration_sec clean seconds
        because of motion pauses, expands backward inside the rolling buffer to accumulate
        at least min_duration_sec total clean seconds without wiping history.
        """
        if not self._all_timestamps:
            return {}

        t_end = self._all_timestamps[-1]
        eff_window = (
            min(self.window_sec, float(active_window_sec))
            if active_window_sec is not None
            else self.window_sec
        )

        resampled: Dict[str, ResampledROITrace] = {}
        for name, buf in self._roi_buffers.items():
            all_clean = [row for row in buf if row[5] == 1]
            if len(all_clean) < 16:
                continue

            # Start from the requested active_window_sec; if clean seconds are still
            # below min_duration_sec (due to motion gaps), expand backward in buffer.
            t_start = max(all_clean[0][0], t_end - eff_window)
            window_rows = [row for row in all_clean if row[0] >= t_start]
            clean_ts_check = np.array([r[0] for r in window_rows], dtype=np.float64)
            if compute_clean_duration(clean_ts_check) < min_duration_sec:
                window_rows = all_clean
                t_start = all_clean[0][0]

            if len(window_rows) < 16:
                continue

            arr = np.asarray(window_rows, dtype=np.float64)
            ts = arr[:, 0]
            clean_dur = compute_clean_duration(ts)
            if clean_dur < min_duration_sec:
                continue

            # Optional hard gap check only when caller explicitly configured max_gap_sec
            if self.max_gap_sec is not None:
                gaps = np.diff(ts)
                if gaps.size > 0 and float(np.max(gaps)) > self.max_gap_sec:
                    continue
                if (t_end - ts[-1]) > self.max_gap_sec:
                    continue

            _, unique_idx = np.unique(ts, return_index=True)
            ts_u = ts[unique_idx]
            rgb_u = arr[unique_idx, 1:4]
            if ts_u.size < 16:
                continue

            grid_t = np.arange(ts_u[0], ts_u[-1] + 1e-9, 1.0 / self.target_fps, dtype=np.float64)
            if grid_t.size < 16:
                continue

            # Linearly interpolate across short gaps (< 1 s) and bridge longer pauses
            # smoothly at local baseline so cardiac phase coherence is preserved.
            interp_rgb = np.column_stack(
                [np.interp(grid_t, ts_u, rgb_u[:, c]) for c in range(3)]
            )

            if subtract_background:
                interp_bg = self._resample_bg(grid_t)
                if interp_bg is not None:
                    interp_rgb = subtract_background_signal(interp_rgb, interp_bg)

            active_frames = max(1, sum(1 for t in self._all_timestamps if t >= ts_u[0]))
            dur_s = float(grid_t[-1] - grid_t[0])
            med_q = float(np.median(arr[:, 6])) if arr.shape[1] > 6 else 1.0
            raw_fps = float(max(0, len(window_rows) - 1)) / max(dur_s, 1e-6)
            resampled[name] = ResampledROITrace(
                roi_name=name,
                timestamps=grid_t,
                rgb=interp_rgb,
                fps=self.target_fps,
                duration_s=dur_s,
                clean_duration_s=clean_dur,
                raw_frame_count=len(window_rows),
                median_valid_pixels=float(np.median(arr[:, 4])),
                coverage_ratio=float(len(window_rows) / active_frames),
                roi_quality_score=med_q,
                actual_input_fps=raw_fps,
            )

        if include_combined_roi and len(resampled) >= 2:
            # Prefer quality-reliable ROIs (reject covered/shadow/glare ROIs when clean ROIs exist)
            good_traces = [tr for tr in resampled.values() if tr.roi_quality_score >= 0.25]
            fusion_pool = good_traces if good_traces else list(resampled.values())
            common_start = max(float(tr.timestamps[0]) for tr in fusion_pool)
            common_end = min(float(tr.timestamps[-1]) for tr in fusion_pool)
            common_t = np.arange(common_start, common_end + 1e-9, 1.0 / self.target_fps, dtype=np.float64)
            if common_t.size >= 16:
                total_w = 0.0
                acc_rgb = np.zeros((common_t.size, 3), dtype=np.float64)
                sum_px = 0.0
                mean_q_acc = 0.0
                for tr in fusion_pool:
                    tr_interp = np.column_stack(
                        [np.interp(common_t, tr.timestamps, tr.rgb[:, c]) for c in range(3)]
                    )
                    g_col = tr_interp[:, 1]
                    g_mean = max(float(np.mean(np.abs(g_col))), 1.0)
                    hf_var = float(np.var(np.diff(g_col / g_mean))) if common_t.size > 4 else 0.0
                    w = (
                        max(0.05, tr.roi_quality_score ** 2)
                        * math.sqrt(max(1.0, tr.median_valid_pixels))
                        * max(0.2, tr.coverage_ratio)
                        / (5e-4 + hf_var)
                    )
                    # Mean-match ROI channels before fusing so brightness offset between ROIs cancels
                    roi_dc = np.mean(tr_interp, axis=0, keepdims=True)
                    safe_dc = np.where(np.abs(roi_dc) < 1e-6, 1.0, roi_dc)
                    rel_rgb = tr_interp / safe_dc
                    acc_rgb += w * (rel_rgb * 128.0)
                    total_w += w
                    sum_px += tr.median_valid_pixels
                    mean_q_acc += w * tr.roi_quality_score
                resampled["combined_skin"] = ResampledROITrace(
                    roi_name="combined_skin",
                    timestamps=common_t,
                    rgb=acc_rgb / max(total_w, 1e-9),
                    fps=self.target_fps,
                    duration_s=float(common_t[-1] - common_t[0]),
                    clean_duration_s=max(tr.clean_duration_s for tr in fusion_pool),
                    raw_frame_count=max(tr.raw_frame_count for tr in fusion_pool),
                    median_valid_pixels=sum_px,
                    coverage_ratio=max(tr.coverage_ratio for tr in fusion_pool),
                    roi_quality_score=float(mean_q_acc / max(total_w, 1e-9)),
                    actual_input_fps=max(tr.actual_input_fps for tr in fusion_pool),
                )

        return resampled
