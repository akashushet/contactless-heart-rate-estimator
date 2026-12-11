"""Verification script for Step 4 (sliding-window Welch SNR BPM estimation).

Run synthetic variable-FPS check:
  python scripts/verify_estimator.py --synthetic

Or run on a real video file / webcam:
  python scripts/verify_estimator.py --source path/to/face_video.mp4
  python scripts/verify_estimator.py --source 0 --seconds 20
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
from rppg.roi import FaceROIExtractor


def _run_synthetic() -> int:
    est = HeartRateEstimator(window_sec=12.0, min_window_sec=8.0, update_interval_sec=1.0)
    rng = np.random.default_rng(99)
    true_bpm = 74.0

    t = 0.0
    last_printed_t = -1.0
    print(f"Synthetic variable-FPS test (true HR = {true_bpm:.1f} BPM):")
    while t <= 16.0:
        t += float(rng.uniform(0.030, 0.052))  # variable ~24 Hz
        p = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
        rel = np.array([-0.25, -1.0, -0.5]) * 0.012
        flicker = 1.0 + 0.04 * np.sin(2.0 * np.pi * 2.35 * t)

        fh = tuple(float(v) for v in (180.0 + rng.normal(0.0, 5.0, size=3)))
        lc = tuple(float(v) for v in (np.array([170.0, 130.0, 110.0]) * (1.0 + p * rel) * flicker))
        rc = tuple(float(v) for v in (np.array([60.0, 42.0, 34.0]) * (1.0 + p * rel)))

        out = est.update_rgb(t, {"forehead": fh, "left_cheek": lc, "right_cheek": rc})
        if t - last_printed_t >= 1.0:
            last_printed_t = t
            bpm_str = f"{out.bpm:5.1f}" if out.bpm is not None else "  ---"
            print(
                f"  t={t:5.2f}s | status={out.status:14s} | bpm={bpm_str} | "
                f"conf={out.confidence:.2f} | best={out.method}/{out.roi}"
            )
    return 0


def _run_source(source: str, seconds: float) -> int:
    est = HeartRateEstimator(window_sec=12.0, min_window_sec=8.0, update_interval_sec=1.0)
    start_wall = time.perf_counter()
    last_printed_t = -1.0

    with VideoSource(source) as src, FaceROIExtractor() as extractor:
        for pkt in src.frames():
            roi_res = extractor.process_frame(pkt.frame, timestamp_s=pkt.timestamp)
            out = est.update(pkt.timestamp, roi_res)

            if pkt.timestamp - last_printed_t >= 1.0:
                last_printed_t = pkt.timestamp
                bpm_str = f"{out.bpm:5.1f}" if out.bpm is not None else "  ---"
                print(
                    f"  t={pkt.timestamp:5.2f}s | status={out.status:14s} | bpm={bpm_str} | "
                    f"conf={out.confidence:.2f} | best={out.method}/{out.roi}"
                )

            if src.source_kind in ("camera", "stream") and (time.perf_counter() - start_wall) >= seconds:
                break
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Step 4 BPM estimator.")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic variable-FPS demo.")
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
