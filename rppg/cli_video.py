"""CLI tool to run contactless rPPG heart-rate estimation on a video file or camera."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rppg.camera import VideoSource
from rppg.estimator import RPPGPipeline


def run_video_cli(
    source: str,
    *,
    seconds: Optional[float] = None,
    disable_quality_gate: bool = False,
    verbose: bool = False,
) -> int:
    """Process a video file (or camera/stream) and print the estimated BPM."""
    bpms: List[float] = []
    confs: List[float] = []
    methods_seen: dict[str, int] = {}
    rois_seen: dict[str, int] = {}
    last_print_ts = -1.0
    last_guidance_msg = ""
    frames_read = 0
    start_wall = time.perf_counter()

    with VideoSource(source) as src, RPPGPipeline() as pipeline:
        if disable_quality_gate:
            pipeline.estimator.enable_quality_gating = False

        for pkt in src.frames():
            frames_read += 1
            out = pipeline.process_frame(pkt.frame, pkt.timestamp)
            last_guidance_msg = out.guidance.message

            if out.guidance.show_bpm and out.guidance.bpm is not None:
                bpms.append(float(out.guidance.bpm))
                confs.append(float(out.guidance.confidence))
                if out.estimate.method:
                    methods_seen[out.estimate.method] = methods_seen.get(out.estimate.method, 0) + 1
                if out.estimate.roi:
                    rois_seen[out.estimate.roi] = rois_seen.get(out.estimate.roi, 0) + 1

            if verbose and (last_print_ts < 0.0 or (pkt.timestamp - last_print_ts) >= 1.0):
                last_print_ts = pkt.timestamp
                bpm_s = f"{out.guidance.bpm:5.1f}" if (out.guidance.show_bpm and out.guidance.bpm is not None) else "  ---"
                print(
                    f"[t={pkt.timestamp:6.2f}s] bpm={bpm_s} | conf={out.guidance.confidence:.2f} | "
                    f"state={out.guidance.state:18s} | {out.guidance.message}"
                )

            if (
                seconds is not None
                and src.source_kind in ("camera", "stream")
                and (time.perf_counter() - start_wall) >= seconds
            ):
                break

    print("Disclaimer: Screening tool, not a medical device.")
    print(f"Source      : {source} ({frames_read} frames)")
    if bpms:
        median_bpm = float(np.median(bpms))
        mean_conf = float(np.mean(confs))
        best_method = max(methods_seen, key=methods_seen.get) if methods_seen else "N/A"
        best_roi = max(rois_seen, key=rois_seen.get) if rois_seen else "N/A"
        print(f"Estimated HR: {median_bpm:.1f} BPM (median across {len(bpms)} valid updates)")
        print(f"Confidence  : {mean_conf:.2f}")
        print(f"Best Method : {best_method} / {best_roi}")
        return 0

    print("Estimated HR: unavailable (no usable BPM window produced)")
    if last_guidance_msg:
        print(f"Guidance    : {last_guidance_msg}")
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run contactless rPPG heart-rate estimation on a video file or camera."
    )
    parser.add_argument(
        "source",
        type=str,
        help="Path to a video file, camera index (e.g. 0), or IP stream URL.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=25.0,
        help="Max duration (s) when reading from a live camera/stream (default: 25.0).",
    )
    parser.add_argument(
        "--disable-quality-gate",
        action="store_true",
        help="Bypass lighting/motion gating and output raw best-SNR BPM if available.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-second BPM and guidance timeline.",
    )
    args = parser.parse_args(argv)
    return run_video_cli(
        args.source,
        seconds=args.seconds,
        disable_quality_gate=args.disable_quality_gate,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    raise SystemExit(main())
