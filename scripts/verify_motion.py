"""Verification script for Step 6 (motion, head-rotation, and face-lost stability).

Run synthetic check:
  python scripts/verify_motion.py --synthetic

Or run on a real webcam / video:
  python scripts/verify_motion.py --source 0 --seconds 20
  python scripts/verify_motion.py --source path/to/video.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rppg.camera import VideoSource
from rppg.estimator import HeartRateEstimator
from rppg.roi import FaceROIExtractor, FrameROIResult, HeadPose, ROIMeasurement


def _run_synthetic() -> int:
    est = HeartRateEstimator(window_sec=10.0, min_window_sec=8.0, update_interval_sec=1.0)
    true_bpm = 74.0
    poly = np.zeros((3, 2), dtype=np.int32)

    print("Synthetic Step 6 motion & stability verification (true HR = 74.0 BPM):")
    for i in range(420):  # 14 s @ 30 Hz
        t = i / 30.0
        if i < 300:
            # 10% isolated motion spikes (discarded cleanly, < 20% gate)
            spike = (i % 10 == 5)
            move = 0.07 if spike else 0.002
            p = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
            vals = (250.0, 5.0, 250.0) if spike else tuple(
                float(v) for v in (np.array([170.0, 130.0, 110.0]) * (1.0 + p * np.array([-0.25, -1.0, -0.5]) * 0.012))
            )
            pose = HeadPose(0.0, 0.0, 0.0)
        else:
            # Sustained head shake from 10s..14s (> 20% unstable)
            move = 0.06
            vals = (170.0, 130.0, 110.0)
            pose = HeadPose(30.0 * np.sin(i), 0.0, 0.0)

        rois = {n: ROIMeasurement(n, vals, 300, 300, 130.0, poly) for n in ("forehead", "left_cheek", "right_cheek")}
        out = est.update(t, FrameROIResult(True, rois, 150.0, move, True, pose))

        if i % 30 == 29:
            bpm_str = f"{out.bpm:5.1f}" if out.bpm is not None else "  ---"
            print(
                f"  t={t:5.2f}s | unstable={out.unstable_pct:4.1f}% | "
                f"status={out.status:18s} | bpm={bpm_str} | {out.guidance}"
            )
    return 0


def _run_source(source: str, seconds: float) -> int:
    est = HeartRateEstimator(window_sec=12.0, dim_window_sec=20.0, min_window_sec=8.0)
    start_wall = time.perf_counter()
    last_print = -1.0

    with VideoSource(source) as src, FaceROIExtractor() as extractor:
        for pkt in src.frames():
            roi_res = extractor.process_frame(pkt.frame, timestamp_s=pkt.timestamp)
            out = est.update(pkt.timestamp, roi_res, frame_bgr=pkt.frame)
            if pkt.timestamp - last_print >= 1.0:
                last_print = pkt.timestamp
                bpm_str = f"{out.bpm:5.1f}" if out.bpm is not None else "  ---"
                print(
                    f"  t={pkt.timestamp:5.2f}s | unstable={out.unstable_pct:4.1f}% | "
                    f"status={out.status:18s} | bpm={bpm_str} | {out.guidance}"
                )
            if src.source_kind in ("camera", "stream") and (time.perf_counter() - start_wall) >= seconds:
                break
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Step 6 motion & stability checks.")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic motion check.")
    parser.add_argument("--source", type=str, default=None, help="Optional camera/video source.")
    parser.add_argument("--seconds", type=float, default=20.0, help="Live capture duration.")
    args = parser.parse_args()

    if args.synthetic or args.source is None:
        _run_synthetic()
    if args.source is not None:
        return _run_source(args.source, args.seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
