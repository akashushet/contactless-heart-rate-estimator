"""Verification script for Step 7 (live prioritized user guidance state machine).

Run simulated transition walkthrough:
  python scripts/verify_guidance.py --synthetic

Or run on a live webcam / video file:
  python scripts/verify_guidance.py --source 0 --seconds 25
  python scripts/verify_guidance.py --source path/to/video.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rppg.camera import VideoSource
from rppg.estimator import BPMEstimate, HeartRateEstimator
from rppg.guidance import GuidanceStateMachine
from rppg.quality import QualityMetrics, QualityMonitor
from rppg.roi import FaceROIExtractor, FrameROIResult, HeadPose, ROIMeasurement
from tests.test_guidance import _centered_landmarks, _make_quality, _make_roi


def _run_synthetic() -> int:
    gm = GuidanceStateMachine(min_window_sec=8.0, normal_window_sec=12.0)
    shape = (480, 640)

    timeline = [
        (0.5, _make_roi(face_detected=False), _make_quality(face_detected=False), BPMEstimate(None, 0.0, None, None, "no_face", buffer_duration_s=0.5)),
        (1.5, _make_roi(lms=_centered_landmarks(scale=0.25), face_size_px=25.0), _make_quality(), BPMEstimate(None, 0.0, None, None, "collecting", buffer_duration_s=1.5)),
        (2.5, _make_roi(lms=_centered_landmarks(shift=(210.0, 0.0))), _make_quality(), BPMEstimate(None, 0.0, None, None, "collecting", buffer_duration_s=2.5)),
        (3.5, _make_roi(), _make_quality(lighting_state="too_dark"), BPMEstimate(None, 0.0, None, None, "too_dark", buffer_duration_s=3.5)),
        (4.5, _make_roi(), _make_quality(lighting_state="uneven"), BPMEstimate(None, 0.0, None, None, "uneven", buffer_duration_s=4.5)),
        (5.5, _make_roi(), _make_quality(flicker_detected=True), BPMEstimate(None, 0.0, None, None, "collecting", buffer_duration_s=5.5)),
        (6.5, _make_roi(), _make_quality(frame_unstable=True, frame_instability_reason="movement", motion_state="unstable"), BPMEstimate(None, 0.0, None, None, "unstable", buffer_duration_s=6.5)),
        (8.5, _make_roi(yaw=30.0), _make_quality(motion_state="excessive_rotation"), BPMEstimate(None, 0.0, None, None, "excessive_rotation", buffer_duration_s=7.5)),
        (9.5, _make_roi(), _make_quality(), BPMEstimate(None, 0.2, None, None, "collecting", buffer_duration_s=6.0)),
        (12.0, _make_roi(), _make_quality(), BPMEstimate(73.2, 0.91, "POS", "forehead", "ready", buffer_duration_s=12.0)),
    ]

    print("Synthetic Step 7 live guidance transition walkthrough:")
    for ts, roi_res, qual, est in timeline:
        g = gm.evaluate(
            timestamp_s=ts,
            frame_shape=shape,
            roi_result=roi_res,
            quality=qual,
            estimate=est,
        )
        bpm_str = f"{g.bpm:5.1f} BPM (conf={g.confidence:.2f})" if g.show_bpm and g.bpm is not None else "hidden"
        print(
            f"  t={ts:4.1f}s | P{g.priority:<2d} [{g.state:17s}] | "
            f"{g.progress_text:34s} | {bpm_str:24s} | {g.message}"
        )
    return 0


def _run_source(source: str, seconds: float) -> int:
    monitor = QualityMonitor()
    est = HeartRateEstimator(window_sec=12.0, dim_window_sec=20.0, min_window_sec=8.0)
    gm = GuidanceStateMachine(min_window_sec=8.0, normal_window_sec=12.0, dim_window_sec=20.0)
    start_wall = time.perf_counter()
    last_print = -1.0
    dim_active = False

    with VideoSource(source) as src, FaceROIExtractor() as extractor:
        for pkt in src.frames():
            roi_res = extractor.process_frame(
                pkt.frame, timestamp_s=pkt.timestamp, expand_for_dim_light=dim_active
            )
            quality, bg = monitor.update(pkt.timestamp, pkt.frame, roi_res)
            dim_active = quality.dim_light
            bpm_est = est.update(pkt.timestamp, roi_res, quality=quality, bg_sample=bg)
            g = gm.evaluate(
                timestamp_s=pkt.timestamp,
                frame_shape=pkt.frame.shape[:2],
                roi_result=roi_res,
                quality=quality,
                estimate=bpm_est,
                bg_sample=bg,
            )

            if pkt.timestamp - last_print >= 0.5:
                last_print = pkt.timestamp
                bpm_str = f"{g.bpm:5.1f} BPM ({g.confidence:.2f})" if g.show_bpm and g.bpm else "---"
                print(
                    f"  t={pkt.timestamp:5.2f}s | P{g.priority:<2d} {g.state:17s} | "
                    f"{g.progress_text:34s} | {bpm_str:18s} | {g.message}"
                )

            if src.source_kind in ("camera", "stream") and (time.perf_counter() - start_wall) >= seconds:
                break
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Step 7 live guidance state machine.")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic walkthrough.")
    parser.add_argument("--source", type=str, default=None, help="Optional camera/video source.")
    parser.add_argument("--seconds", type=float, default=25.0, help="Live capture duration.")
    args = parser.parse_args()

    if args.synthetic or args.source is None:
        _run_synthetic()
    if args.source is not None:
        return _run_source(args.source, args.seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
