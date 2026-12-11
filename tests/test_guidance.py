"""Unit tests for Step 7 (priority-ordered live user guidance state machine)."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.estimator import BPMEstimate
from rppg.guidance import MESSAGES, GuidanceStateMachine, check_face_framing
from rppg.quality import BackgroundSample, QualityMetrics
from rppg.roi import FrameROIResult, HeadPose, ROIMeasurement


def _centered_landmarks(
    width: int = 640,
    height: int = 480,
    scale: float = 1.0,
    shift: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    lms = np.zeros((468, 2), dtype=np.float32)
    cx = width * 0.5 + shift[0]
    cy = height * 0.5 + shift[1]
    bw = 180.0 * scale
    bh = 240.0 * scale
    lms[:, 0] = cx
    lms[:, 1] = cy
    lms[10] = (cx, cy - bh * 0.5)
    lms[152] = (cx, cy + bh * 0.5)
    lms[234] = (cx - bw * 0.5, cy)
    lms[454] = (cx + bw * 0.5, cy)
    return lms


def _make_quality(
    *,
    face_detected: bool = True,
    face_brightness: float = 130.0,
    lighting_state: str = "good",
    flicker_detected: bool = False,
    frame_unstable: bool = False,
    frame_instability_reason: str = "ok",
    motion_state: str = "stable",
    dim_light: bool = False,
) -> QualityMetrics:
    return QualityMetrics(
        face_detected=face_detected,
        face_brightness=face_brightness,
        face_contrast=25.0,
        noise_level=2.0,
        unevenness=0.1,
        roi_brightness={"forehead": face_brightness, "left_cheek": face_brightness, "right_cheek": face_brightness},
        flicker_detected=flicker_detected,
        flicker_freq_hz=2.0 if flicker_detected else None,
        flicker_strength=0.03 if flicker_detected else 0.0,
        dim_light=dim_light,
        lighting_state=lighting_state,
        is_usable=True,
        guidance="",
        frame_unstable=frame_unstable,
        frame_instability_reason=frame_instability_reason,
        motion_state=motion_state,
        motion_usable=(motion_state == "stable" and face_detected),
        lighting_usable=(lighting_state in ("good", "dim")),
    )


def _make_roi(
    *,
    face_detected: bool = True,
    lms: np.ndarray | None = None,
    face_size_px: float = 120.0,
    yaw: float = 0.0,
    pitch: float = 0.0,
) -> FrameROIResult:
    if not face_detected:
        return FrameROIResult(False, {}, 0.0, 0.0, False, None, None)
    poly = np.zeros((3, 2), dtype=np.int32)
    rois = {n: ROIMeasurement(n, (150.0, 120.0, 100.0), 300, 300, 125.0, poly) for n in ("forehead", "left_cheek", "right_cheek")}
    return FrameROIResult(
        face_detected=True,
        rois=rois,
        face_size_px=face_size_px,
        normalized_movement=0.002,
        movement_valid=True,
        head_pose=HeadPose(yaw=yaw, pitch=pitch, roll=0.0),
        landmarks_px=lms if lms is not None else _centered_landmarks(),
    )


def test_all_10_priority_levels_and_exact_messages() -> None:
    gm = GuidanceStateMachine(min_window_sec=8.0, normal_window_sec=12.0, min_message_dwell_sec=0.0)
    shape = (480, 640)
    good_est = BPMEstimate(bpm=74.0, confidence=0.90, method="POS", roi="forehead", status="ready", buffer_duration_s=10.0)
    low_est = BPMEstimate(bpm=None, confidence=0.10, method=None, roi=None, status="collecting", buffer_duration_s=4.0)

    # 1. No face
    out1 = gm.evaluate(timestamp_s=1.0, frame_shape=shape, roi_result=_make_roi(face_detected=False), quality=_make_quality(face_detected=False, lighting_state="too_dark"), estimate=good_est)
    assert (out1.priority, out1.message, out1.show_bpm) == (1, MESSAGES["no_face"], False)

    # 2. Face too small (beats too_dark)
    small_roi = _make_roi(lms=_centered_landmarks(scale=0.25), face_size_px=25.0)
    out2 = gm.evaluate(timestamp_s=2.0, frame_shape=shape, roi_result=small_roi, quality=_make_quality(lighting_state="too_dark"), estimate=good_est)
    assert (out2.priority, out2.message, out2.show_bpm) == (2, MESSAGES["face_too_small"], False)

    # 3. Off center / cut off (beats too_dark)
    off_roi = _make_roi(lms=_centered_landmarks(shift=(220.0, 0.0)))
    out3 = gm.evaluate(timestamp_s=3.0, frame_shape=shape, roi_result=off_roi, quality=_make_quality(lighting_state="too_dark"), estimate=good_est)
    assert (out3.priority, out3.message, out3.show_bpm) == (3, MESSAGES["face_off_center"], False)

    # 4. Too dark (beats flicker)
    out4 = gm.evaluate(timestamp_s=4.0, frame_shape=shape, roi_result=_make_roi(), quality=_make_quality(lighting_state="too_dark", flicker_detected=True), estimate=good_est)
    assert (out4.priority, out4.message, out4.show_bpm) == (4, MESSAGES["too_dark"], False)

    # 5. Uneven / backlight (beats flicker)
    out5_uneven = gm.evaluate(timestamp_s=5.0, frame_shape=shape, roi_result=_make_roi(), quality=_make_quality(lighting_state="uneven", flicker_detected=True), estimate=good_est)
    assert (out5_uneven.priority, out5_uneven.message, out5_uneven.show_bpm) == (5, MESSAGES["uneven_light"], False)

    out5_backlight = gm.evaluate(
        timestamp_s=5.1,
        frame_shape=shape,
        roi_result=_make_roi(),
        quality=_make_quality(face_brightness=55.0, lighting_state="dim"),
        estimate=good_est,
        bg_sample=BackgroundSample((210.0, 210.0, 210.0), 210.0, 5000),
    )
    assert (out5_backlight.priority, out5_backlight.message, out5_backlight.show_bpm) == (5, MESSAGES["uneven_light"], False)

    # 6. Flickering light (beats movement)
    out6 = gm.evaluate(timestamp_s=6.0, frame_shape=shape, roi_result=_make_roi(), quality=_make_quality(flicker_detected=True, motion_state="unstable"), estimate=good_est)
    assert (out6.priority, out6.message, out6.show_bpm) == (6, MESSAGES["flickering_light"], False)

    # 7. Too much movement (beats head turned)
    out7 = gm.evaluate(timestamp_s=7.0, frame_shape=shape, roi_result=_make_roi(yaw=30.0), quality=_make_quality(frame_unstable=True, frame_instability_reason="movement", motion_state="unstable"), estimate=good_est)
    assert (out7.priority, out7.message, out7.show_bpm) == (7, MESSAGES["too_much_movement"], False)

    # 8. Head turned (fresh state machine without recent movement)
    gm.reset()
    out8 = gm.evaluate(timestamp_s=8.0, frame_shape=shape, roi_result=_make_roi(yaw=30.0), quality=_make_quality(motion_state="excessive_rotation"), estimate=good_est)
    assert (out8.priority, out8.message, out8.show_bpm) == (8, MESSAGES["head_turned"], False)

    # 9. Low signal quality / warmup
    out9 = gm.evaluate(timestamp_s=9.0, frame_shape=shape, roi_result=_make_roi(), quality=_make_quality(), estimate=low_est)
    assert (out9.priority, out9.message, out9.show_bpm) == (9, MESSAGES["low_signal_quality"], False)
    assert out9.warmup_progress == pytest.approx(0.5)
    assert out9.countdown_sec == pytest.approx(4.0)

    # 10. Good
    out10 = gm.evaluate(timestamp_s=10.0, frame_shape=shape, roi_result=_make_roi(), quality=_make_quality(), estimate=good_est)
    assert (out10.priority, out10.message, out10.show_bpm) == (10, MESSAGES["good"], True)
    assert out10.bpm == pytest.approx(74.0)
    assert out10.confidence == pytest.approx(0.90)
    assert out10.countdown_sec == 0.0


def test_messages_change_live_when_user_stops_moving() -> None:
    """Guidance transitions from movement -> low_signal -> good as user holds still."""
    gm = GuidanceStateMachine(min_window_sec=8.0, normal_window_sec=12.0, recent_motion_sec=1.5)
    shape = (480, 640)
    roi_ok = _make_roi()

    # User moves at t=1.0
    out_move = gm.evaluate(
        timestamp_s=1.0,
        frame_shape=shape,
        roi_result=roi_ok,
        quality=_make_quality(frame_unstable=True, frame_instability_reason="movement", motion_state="unstable"),
        estimate=BPMEstimate(None, 0.0, None, None, "unstable", buffer_duration_s=5.0),
    )
    assert out_move.state == "too_much_movement"

    # User holds still for 2.0 s (t=3.0) while 12s window is still recovering -> live transition!
    out_recover = gm.evaluate(
        timestamp_s=3.0,
        frame_shape=shape,
        roi_result=roi_ok,
        quality=_make_quality(frame_unstable=False, frame_instability_reason="ok", motion_state="unstable"),
        estimate=BPMEstimate(None, 0.0, None, None, "unstable", buffer_duration_s=7.0),
    )
    assert out_recover.state == "low_signal_quality"

    # Window clears and BPM locks at t=10.0
    out_good = gm.evaluate(
        timestamp_s=10.0,
        frame_shape=shape,
        roi_result=roi_ok,
        quality=_make_quality(),
        estimate=BPMEstimate(72.5, 0.88, "POS", "forehead", "ready", buffer_duration_s=10.0),
    )
    assert out_good.state == "good"
    assert out_good.show_bpm
    assert out_good.bpm == pytest.approx(72.5)


def test_check_face_framing_cut_off_edge() -> None:
    lms_edge = _centered_landmarks(shift=(-235.0, 0.0))  # touches left border
    roi = _make_roi(lms=lms_edge)
    too_small, off_center = check_face_framing(roi, (480, 640))
    assert not too_small
    assert off_center


def test_second_face_shows_single_person_warning() -> None:
    gm = GuidanceStateMachine()
    roi_two = FrameROIResult(
        face_detected=True,
        rois=_make_roi().rois,
        face_size_px=120.0,
        normalized_movement=0.002,
        movement_valid=True,
        head_pose=HeadPose(0.0, 0.0, 0.0),
        landmarks_px=_centered_landmarks(),
        num_faces_detected=2,
    )
    est = BPMEstimate(74.0, 0.9, "POS", "forehead", "ready", buffer_duration_s=10.0)
    out = gm.evaluate(
        timestamp_s=10.0,
        frame_shape=(480, 640),
        roi_result=roi_two,
        quality=_make_quality(),
        estimate=est,
    )
    assert out.state == "multiple_faces"
    assert out.message == "Only one person in the frame"
    assert out.show_bpm
    assert out.bpm == pytest.approx(74.0)


def test_guidance_preserves_stale_bpm_and_age_when_temporarily_bad() -> None:
    gm = GuidanceStateMachine()
    shape = (480, 640)
    roi_ok = _make_roi()

    # First obtain a good reading at t=10.0
    out_good = gm.evaluate(
        timestamp_s=10.0,
        frame_shape=shape,
        roi_result=roi_ok,
        quality=_make_quality(),
        estimate=BPMEstimate(75.0, 0.9, "POS", "forehead", "ready", buffer_duration_s=10.0, last_good_bpm=75.0, last_good_age_s=0.0),
    )
    assert out_good.show_bpm
    assert out_good.bpm == pytest.approx(75.0)

    # Temporary bad lighting at t=14.0 -> show_bpm=False, stale_bpm=75.0, stale_age_s=4.0
    out_bad = gm.evaluate(
        timestamp_s=14.0,
        frame_shape=shape,
        roi_result=roi_ok,
        quality=_make_quality(lighting_state="too_dark"),
        estimate=BPMEstimate(None, 0.0, None, None, "too_dark", last_good_bpm=75.0, last_good_age_s=4.0),
    )
    assert not out_bad.show_bpm
    assert out_bad.bpm is None
    assert out_bad.stale_bpm == pytest.approx(75.0)
    assert out_bad.stale_age_s == pytest.approx(4.0)


def test_message_stability_holds_for_2_seconds_and_looking_down_message() -> None:
    """Guidance holds each message >= 2s to avoid flicker and warns when looking down."""
    gm = GuidanceStateMachine()  # default min_message_dwell_sec == 2.0
    assert gm.min_message_dwell_sec == pytest.approx(2.0)
    shape = (480, 640)
    est = BPMEstimate(72.0, 0.9, "POS", "forehead", "ready", buffer_duration_s=10.0)

    # t=0.0: looking down at phone (pitch=-30 deg)
    out0 = gm.evaluate(
        timestamp_s=0.0,
        frame_shape=shape,
        roi_result=_make_roi(pitch=-30.0),
        quality=_make_quality(),
        estimate=est,
    )
    assert out0.state == "looking_down"
    assert out0.message == "Look straight at the camera, not down at a phone."

    # t=0.8s and t=1.9s: condition changes rapidly to good/too_dark, message stays stable >= 2s
    out_early1 = gm.evaluate(
        timestamp_s=0.8,
        frame_shape=shape,
        roi_result=_make_roi(),
        quality=_make_quality(lighting_state="too_dark"),
        estimate=est,
    )
    assert out_early1.message == "Look straight at the camera, not down at a phone."

    out_early2 = gm.evaluate(
        timestamp_s=1.9,
        frame_shape=shape,
        roi_result=_make_roi(),
        quality=_make_quality(),
        estimate=est,
    )
    assert out_early2.message == "Look straight at the camera, not down at a phone."

    # t=2.0s: 2s elapsed -> message transitions cleanly to good
    out_after = gm.evaluate(
        timestamp_s=2.0,
        frame_shape=shape,
        roi_result=_make_roi(),
        quality=_make_quality(),
        estimate=est,
    )
    assert out_after.state == "good"
    assert out_after.message == MESSAGES["good"]
