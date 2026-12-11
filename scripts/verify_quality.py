"""Verification script for Step 5 (lighting quality, flicker detection, background subtraction).

Run synthetic checks:
  python scripts/verify_quality.py --synthetic

Or run on a real video file / webcam:
  python scripts/verify_quality.py --source path/to/face_video.mp4
  python scripts/verify_quality.py --source 0 --seconds 20
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rppg.camera import VideoSource
from rppg.estimator import HeartRateEstimator, compute_welch_snr
from rppg.methods import green_rppg
from rppg.quality import QualityMonitor, detect_background_flicker, subtract_background_signal
from rppg.roi import FaceROIExtractor


def _run_synthetic() -> int:
    fps = 30.0
    t = np.arange(int(12.0 * fps), dtype=np.float64) / fps
    true_bpm = 72.0
    flicker_hz = 2.2  # 132 BPM ambient flicker

    pulse = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
    rel = np.array([-0.25, -1.0, -0.5]) * 0.008
    global_mod = 1.0 + 0.05 * np.sin(2.0 * np.pi * flicker_hz * t)

    roi_rgb = np.array([170.0, 130.0, 110.0]) * (1.0 + pulse[:, None] * rel) * global_mod[:, None]
    bg_rgb = np.array([200.0, 200.0, 200.0]) * global_mod[:, None]
    bg_luma = 0.299 * bg_rgb[:, 0] + 0.587 * bg_rgb[:, 1] + 0.114 * bg_rgb[:, 2]

    flicker_ok, freq, strength = detect_background_flicker(t, bg_luma, target_fps=fps)
    raw_green_bpm, *_ = compute_welch_snr(green_rppg(roi_rgb, fps), fps)
    corr_rgb = subtract_background_signal(roi_rgb, bg_rgb)
    corr_green_bpm, *_ = compute_welch_snr(green_rppg(corr_rgb, fps), fps)

    print("Synthetic Step 5 lighting & flicker verification:")
    print(f"  Background flicker detected : {flicker_ok} (freq={freq:.2f} Hz, ac_rms={strength:.4f})")
    print(f"  GREEN without bg subtraction: {raw_green_bpm:.1f} BPM (fooled by {flicker_hz*60:.0f} BPM light)")
    print(f"  GREEN with bg subtraction   : {corr_green_bpm:.1f} BPM (true={true_bpm:.1f} BPM)")
    return 0


def _run_source(source: str, seconds: float) -> int:
    monitor = QualityMonitor()
    est = HeartRateEstimator(window_sec=12.0, dim_window_sec=20.0, min_window_sec=8.0)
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
            out = est.update(pkt.timestamp, roi_res, quality=quality, bg_sample=bg)

            if pkt.timestamp - last_print >= 1.0:
                last_print = pkt.timestamp
                bpm_str = f"{out.bpm:5.1f}" if out.bpm is not None else "  ---"
                print(
                    f"  t={pkt.timestamp:5.2f}s | light={quality.lighting_state:11s} "
                    f"(luma={quality.face_brightness:5.1f}, noise={quality.noise_level:4.1f}, "
                    f"uneven={quality.unevenness:.2f}, flicker={quality.flicker_detected}) | "
                    f"bpm={bpm_str} | {quality.guidance}"
                )

            if src.source_kind in ("camera", "stream") and (time.perf_counter() - start_wall) >= seconds:
                break
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Step 5 lighting quality and flicker checks.")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic flicker/subtraction test.")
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
