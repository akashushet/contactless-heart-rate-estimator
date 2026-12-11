"""Unit tests for Step 3 & Step 6 (smoothed motion, 1s median, hysteresis, rotation, pixel independence)."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.estimator import HeartRateEstimator
from rppg.quality import QualityMonitor
from rppg.roi import FrameROIResult, HeadPose, ROIMeasurement


def _make_roi_result(
    t: float,
    hr_bpm: float = 74.0,
    *,
    face_detected: bool = True,
    normalized_movement: float = 0.002,
    movement_valid: bool = True,
    head_pose: HeadPose | None = None,
    corrupt_rgb: tuple[float, float, float] | None = None,
) -> FrameROIResult:
    if not face_detected:
        return FrameROIResult(
            face_detected=False,
            rois={},
            face_size_px=0.0,
            normalized_movement=0.0,
            movement_valid=False,
            head_pose=None,
        )

    if corrupt_rgb is not None:
        rgb = corrupt_rgb
    else:
        p = np.sin(2.0 * np.pi * (hr_bpm / 60.0) * t)
        rel = np.array([-0.25, -1.0, -0.5]) * 0.012
        vals = np.array([170.0, 130.0, 110.0]) * (1.0 + p * rel)
        rgb = (float(vals[0]), float(vals[1]), float(vals[2]))

    poly = np.zeros((3, 2), dtype=np.int32)
    luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    rois = {
        name: ROIMeasurement(name, rgb, 300, 300, luma, poly)
        for name in ("forehead", "left_cheek", "right_cheek")
    }
    return FrameROIResult(
        face_detected=True,
        rois=rois,
        face_size_px=150.0,
        normalized_movement=normalized_movement,
        movement_valid=movement_valid,
        head_pose=head_pose or HeadPose(yaw=0.0, pitch=0.0, roll=0.0),
        face_width_px=220.0,
    )


def test_single_jitter_does_not_trigger_and_hysteresis_works() -> None:
    """1s median ignores single-frame jitter; hysteresis latches above high and clears below low."""
    qm = QualityMonitor(
        motion_high_threshold=0.045,
        motion_low_threshold=0.025,
        history_sec=10.0,
    )

    # Settle for 1 second at 20 Hz with tiny motion, plus ONE large jitter spike
    for i in range(20):
        t = i * 0.05
        move = 0.12 if i == 10 else 0.004
        res = qm.update_motion(t, _make_roi_result(t, normalized_movement=move))
        assert not res.frame_unstable

    # Sustained motion (~0.07) for 1 second crosses high threshold (0.045)
    last_res = None
    for i in range(20, 42):
        t = i * 0.05
        last_res = qm.update_motion(t, _make_roi_result(t, normalized_movement=0.07))
    assert last_res is not None
    assert last_res.frame_unstable
    assert last_res.reason == "movement"

    # Drop to 0.032 (between low=0.025 and high=0.045): hysteresis keeps it UNSTABLE
    for i in range(42, 65):
        t = i * 0.05
        last_res = qm.update_motion(t, _make_roi_result(t, normalized_movement=0.032))
    assert last_res.frame_unstable

    # Drop to 0.005 (below low=0.025): returns to STABLE
    for i in range(65, 90):
        t = i * 0.05
        last_res = qm.update_motion(t, _make_roi_result(t, normalized_movement=0.005))
    assert not last_res.frame_unstable
    assert last_res.reason == "ok"


def test_allows_downward_pitch_up_to_20_deg_and_ignores_pixel_changes() -> None:
    """Looking slightly down (~20 deg) and changing pixel values alone stay stable."""
    qm = QualityMonitor()
    frame_bright = np.full((240, 320, 3), 200, dtype=np.uint8)
    frame_dim = np.full((240, 320, 3), 85, dtype=np.uint8)

    for i in range(20):
        t = i * 0.05
        # Pitch at -20 deg (looking slightly down) + large alternating pixel brightness
        frame = frame_bright if i % 2 == 0 else frame_dim
        roi_res = _make_roi_result(
            t,
            normalized_movement=0.005,
            head_pose=HeadPose(yaw=3.0 * np.sin(i * 0.3), pitch=-20.0, roll=2.0),
            corrupt_rgb=(210.0, 180.0, 160.0) if i % 2 == 0 else (85.0, 70.0, 60.0),
        )
        qual, _ = qm.update(t, frame, roi_res)
        assert not qual.frame_unstable

    # Extreme yaw (> 30 deg) still marks pose_angle
    for i in range(20, 35):
        t = i * 0.05
        res = qm.update_motion(t, _make_roi_result(t, head_pose=HeadPose(yaw=36.0, pitch=0.0, roll=0.0)))
    assert res.frame_unstable
    assert res.reason == "pose_angle"


def test_discard_corrupted_frames_below_20_pct_and_gate_above_20_pct() -> None:
    """Brief sustained burst (<20%) is discarded cleanly; >20% suppresses BPM with guidance."""
    est = HeartRateEstimator(window_sec=10.0, min_window_sec=8.0, update_interval_sec=1.0)
    true_bpm = 74.0

    # 10 s @ 30 Hz = 300 frames. Frames 150..169 (~0.67 s sustained burst) are unstable,
    # Wait ~1.5 s total unstable (< 20% of 10 s), while clean frames carry 74 BPM.
    out = None
    for i in range(300):
        t = i / 30.0
        is_burst = 140 <= i < 175
        roi_res = _make_roi_result(
            t,
            hr_bpm=true_bpm,
            normalized_movement=0.09 if is_burst else 0.002,
            corrupt_rgb=(250.0, 10.0, 250.0) if (163 <= i < 175) else None,
        )
        out = est.update(t, roi_res)

    assert out is not None
    assert 0.0 < out.unstable_pct < 20.0
    assert out.status == "ready"
    assert out.bpm is not None
    assert out.bpm == pytest.approx(true_bpm, abs=1.5)

    # Sustained head turning/movement for 4 seconds (> 20% of window unstable)
    for i in range(300, 420):
        t = i / 30.0
        roi_res = _make_roi_result(
            t,
            hr_bpm=true_bpm,
            normalized_movement=0.09,
            head_pose=HeadPose(yaw=36.0, pitch=0.0, roll=0.0),
        )
        out = est.update(t, roi_res)

    assert out.unstable_pct > 20.0
    assert out.bpm is None
    assert out.status in ("unstable", "excessive_rotation")
    assert len(out.guidance) > 10


def test_face_lost_suppresses_bpm_and_gives_guidance() -> None:
    est = HeartRateEstimator(window_sec=10.0, min_window_sec=8.0, update_interval_sec=1.0)
    for i in range(270):
        t = i / 30.0
        out = est.update(t, _make_roi_result(t, hr_bpm=72.0))
    assert out.bpm == pytest.approx(72.0, abs=1.5)

    lost_out = est.update(9.033, _make_roi_result(9.033, face_detected=False))
    assert lost_out.bpm is None
    assert lost_out.status == "no_face"
    assert "face" in lost_out.guidance.lower()
