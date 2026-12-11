"""Verification script for Step 2 (Face Mesh ROIs, adaptive skin masking, motion, pose).

Run from the project root:
  python scripts/verify_roi.py --source 0 --seconds 10 --show
  python scripts/verify_roi.py --source path/to/video.mp4 --show
  python scripts/verify_roi.py --source path/to/video.mp4 --max-frames 120
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rppg.camera import VideoSource
from rppg.roi import FaceROIExtractor


def _draw_overlay(frame, res):
    vis = frame.copy()
    if not res.face_detected:
        cv2.putText(
            vis,
            "NO FACE DETECTED",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
        return vis

    colors = {
        "forehead": (0, 255, 0),
        "left_cheek": (255, 200, 0),
        "right_cheek": (0, 200, 255),
    }
    y_text = 28
    for name, roi in res.rois.items():
        cv2.polylines(vis, [roi.polygon], isClosed=True, color=colors[name], thickness=2)
        r, g, b = roi.mean_rgb
        cv2.putText(
            vis,
            f"{name}: RGB=({r:.1f},{g:.1f},{b:.1f}) px={roi.valid_pixels}/{roi.total_pixels}",
            (12, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            colors[name],
            1,
        )
        y_text += 22

    pose = res.head_pose
    pose_txt = (
        f"pose(Y/P/R)=({pose.yaw:+.1f},{pose.pitch:+.1f},{pose.roll:+.1f}) deg"
        if pose is not None
        else "pose=N/A"
    )
    cv2.putText(
        vis,
        f"move={res.normalized_movement:.4f} face_px={res.face_size_px:.1f} {pose_txt}",
        (12, y_text + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
    )
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Step 2 face ROIs, motion, and pose.")
    parser.add_argument("--source", type=str, default="0", help="Camera index, IP URL, or video path.")
    parser.add_argument("--seconds", type=float, default=10.0, help="Live capture duration (default: 10s).")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap.")
    parser.add_argument("--show", action="store_true", help="Display annotated OpenCV preview window.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    detected_count = 0
    total_count = 0
    start_wall = time.perf_counter()

    with VideoSource(args.source) as src, FaceROIExtractor() as extractor:
        for pkt in src.frames(max_frames=args.max_frames):
            total_count += 1
            res = extractor.process_frame(pkt.frame, timestamp_s=pkt.timestamp)
            if res.face_detected:
                detected_count += 1

            if total_count % 15 == 0 or total_count == 1:
                if res.face_detected:
                    roi_summary = " | ".join(
                        f"{k}:RGB=({v.mean_rgb[0]:.1f},{v.mean_rgb[1]:.1f},{v.mean_rgb[2]:.1f}) px={v.valid_pixels}"
                        for k, v in res.rois.items()
                    )
                    pose = res.head_pose
                    pose_str = (
                        f"Y={pose.yaw:+.1f} P={pose.pitch:+.1f} R={pose.roll:+.1f}"
                        if pose
                        else "N/A"
                    )
                    print(
                        f"[{pkt.frame_index:04d} t={pkt.timestamp:.2f}s] "
                        f"{roi_summary} | move={res.normalized_movement:.4f} | {pose_str}"
                    )
                else:
                    print(f"[{pkt.frame_index:04d} t={pkt.timestamp:.2f}s] NO FACE DETECTED")

            if args.show:
                vis = _draw_overlay(pkt.frame, res)
                cv2.imshow("rPPG Step 2 ROI Verification (press q to quit)", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            if src.source_kind in ("camera", "stream") and (time.perf_counter() - start_wall) >= args.seconds:
                break

    if args.show:
        cv2.destroyAllWindows()

    print(f"\nProcessed {total_count} frames; face detected in {detected_count}/{total_count} frames.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
