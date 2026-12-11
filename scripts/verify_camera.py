"""Verification script for Step 1 (camera / IP stream / video file input).

Run from the project root:
  python scripts/verify_camera.py --list-cameras
  python scripts/verify_camera.py --source 0 --seconds 5
  python scripts/verify_camera.py --source http://192.168.1.10:8080/video --seconds 5
  python scripts/verify_camera.py --source path/to/video.mp4
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

# Allow running directly as `python scripts/verify_camera.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rppg.camera import VideoSource, list_available_cameras


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify rPPG Step 1 camera/video input.")
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe camera indices 0, 1, 2 and print which ones open.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Camera index (e.g. 0), IP stream URL, or video file path.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=5.0,
        help="Duration in seconds to read from live camera/stream (default: 5.0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on frames to read.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.list_cameras or args.source is None:
        print("Probing camera indices 0, 1, 2...")
        cams = list_available_cameras((0, 1, 2))
        if not cams:
            print("No local cameras opened on indices 0, 1, 2.")
        else:
            for cam in cams:
                print(
                    f"  Camera {cam.index}: opened={cam.opened}, readable={cam.readable}, "
                    f"size={cam.width}x{cam.height}, reported_fps={cam.reported_fps:.2f}"
                )
        if args.source is None:
            return 0

    print(f"\nOpening source: {args.source!r}")
    timestamps = []
    start_wall = time.perf_counter()

    with VideoSource(args.source) as src:
        print(f"Source kind   : {src.source_kind}")
        print(f"Frame size    : {src.frame_size[0]}x{src.frame_size[1]}")
        print(f"Reported FPS  : {src.reported_fps:.3f}")
        if src.control_attempts:
            print("Camera control attempts:")
            for attempt in src.control_attempts:
                print(
                    f"  {attempt.name} -> {attempt.target_value}: "
                    f"succeeded={attempt.succeeded}, before={attempt.before_value}, "
                    f"after={attempt.after_value}, err={attempt.error}"
                )

        for pkt in src.frames(max_frames=args.max_frames):
            timestamps.append(pkt.timestamp)
            if src.source_kind in ("camera", "stream") and (time.perf_counter() - start_wall) >= args.seconds:
                break

        print(f"\nFrames read   : {len(timestamps)}")
        print(f"Estimated FPS : {src.estimated_fps if src.estimated_fps is not None else 'N/A'}")
        print(f"Effective FPS : {src.effective_fps if src.effective_fps is not None else 'N/A'}")

    if len(timestamps) >= 2:
        dts = np.diff(timestamps) * 1000.0
        print(
            f"Frame dt (ms) : mean={dts.mean():.2f}, median={np.median(dts):.2f}, "
            f"min={dts.min():.2f}, max={dts.max():.2f}, std={dts.std():.2f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
