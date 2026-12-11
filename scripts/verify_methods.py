"""Verification script for Step 3 (GREEN, CHROM, POS rPPG methods).

Run synthetic checks (light vs dark skin + flicker interference):
  python scripts/verify_methods.py --synthetic

Or run on a real video file / camera (requires a visible face):
  python scripts/verify_methods.py --source path/to/face_video.mp4
  python scripts/verify_methods.py --source 0 --seconds 15
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rppg.camera import VideoSource
from rppg.methods import METHODS
from rppg.roi import FaceROIExtractor


def _peak_bpm(sig: np.ndarray, fps: float) -> float:
    n = sig.size
    windowed = (sig - np.mean(sig)) * np.hanning(n)
    nfft = max(4096, 1 << int(np.ceil(np.log2(n * 8))))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fps)
    mag = np.abs(np.fft.rfft(windowed, n=nfft))
    mask = (freqs >= 0.7) & (freqs <= 4.0)
    return float(freqs[mask][np.argmax(mag[mask])] * 60.0)


def _run_synthetic_demo() -> int:
    fps = 30.0
    t = np.arange(int(12.0 * fps), dtype=np.float64) / fps
    true_bpm = 75.0
    pulse = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
    rel = np.array([-0.25, -1.0, -0.5]) * 0.01

    scenarios = {
        "Light skin (clean)": np.array([225.0, 190.0, 175.0]) * (1.0 + pulse[:, None] * rel),
        "Dark skin (clean)": np.array([55.0, 40.0, 32.0]) * (1.0 + pulse[:, None] * rel),
        "Medium skin + 2.4Hz flicker": (
            np.array([160.0, 125.0, 100.0])
            * (1.0 + pulse[:, None] * rel)
            * (1.0 + 0.04 * np.sin(2.0 * np.pi * 2.4 * t)[:, None])
        ),
    }

    print(f"Synthetic verification (true HR = {true_bpm:.1f} BPM @ {fps:.1f} Hz):")
    for label, rgb in scenarios.items():
        bpms = {name: _peak_bpm(fn(rgb, fps), fps) for name, fn in METHODS.items()}
        print(
            f"  {label:30s} -> "
            + ", ".join(f"{k}: {v:5.1f} BPM" for k, v in bpms.items())
        )
    return 0


def _run_on_source(source: str, seconds: float) -> int:
    timestamps = []
    rgb_samples = []
    start_wall = time.perf_counter()

    with VideoSource(source) as src, FaceROIExtractor() as extractor:
        for pkt in src.frames():
            res = extractor.process_frame(pkt.frame, timestamp_s=pkt.timestamp)
            if res.face_detected:
                valid = [r for r in res.rois.values() if r.valid_pixels > 0]
                if valid:
                    weights = np.array([r.valid_pixels for r in valid], dtype=np.float64)
                    rgbs = np.array([r.mean_rgb for r in valid], dtype=np.float64)
                    mean_rgb = np.average(rgbs, axis=0, weights=weights)
                    timestamps.append(pkt.timestamp)
                    rgb_samples.append(mean_rgb)

            if src.source_kind in ("camera", "stream") and (time.perf_counter() - start_wall) >= seconds:
                break

    if len(timestamps) < 30:
        print(f"Not enough face frames collected ({len(timestamps)}). Need at least 30.")
        return 1

    ts = np.asarray(timestamps, dtype=np.float64)
    rgb = np.asarray(rgb_samples, dtype=np.float64)

    # Resample to uniform 30 Hz before running rPPG methods
    target_fps = 30.0
    uniform_t = np.arange(ts[0], ts[-1], 1.0 / target_fps)
    uniform_rgb = np.column_stack([np.interp(uniform_t, ts, rgb[:, c]) for c in range(3)])

    print(
        f"Collected {len(timestamps)} face frames over {ts[-1] - ts[0]:.2f} s "
        f"(resampled to {len(uniform_t)} samples @ {target_fps:.1f} Hz):"
    )
    for name, fn in METHODS.items():
        sig = fn(uniform_rgb, target_fps)
        bpm = _peak_bpm(sig, target_fps)
        print(f"  {name:5s}: {bpm:5.1f} BPM")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Step 3 rPPG methods (GREEN, CHROM, POS).")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic skin/flicker checks.")
    parser.add_argument("--source", type=str, default=None, help="Optional camera/video source.")
    parser.add_argument("--seconds", type=float, default=15.0, help="Live capture duration.")
    args = parser.parse_args()

    if args.synthetic or args.source is None:
        _run_synthetic_demo()
    if args.source is not None:
        return _run_on_source(args.source, args.seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
