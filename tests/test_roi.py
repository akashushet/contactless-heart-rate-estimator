"""Unit tests for rppg.roi (skin ROIs, tone invariance, glare/dark rejection, motion, pose)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import pytest

from rppg.roi import (
    CANONICAL_3D_FACE_POINTS,
    EXCLUSION_POLYGONS,
    FOREHEAD_LANDMARKS,
    LEFT_CHEEK_LANDMARKS,
    LEFT_EYE_OUTER_IDX,
    MOTION_LANDMARK_INDICES,
    POSE_LANDMARK_INDICES,
    RIGHT_CHEEK_LANDMARKS,
    RIGHT_EYE_OUTER_IDX,
    ROI_NAMES,
    FaceROIExtractor,
    estimate_head_pose,
    extract_roi_measurements,
    select_primary_face,
)


def _make_synthetic_landmarks(scale: float = 1.0, offset: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Create geometrically plausible 468-point landmarks for deterministic ROI tests."""
    lms = np.zeros((468, 2), dtype=np.float32)

    # Forehead perimeter (104, 69, 108, 151, 337, 299, 333, 297, 338, 10, 109, 67)
    forehead_coords = {
        104: (250, 140),
        69: (280, 140),
        108: (305, 138),
        151: (320, 125),
        337: (335, 138),
        299: (360, 140),
        333: (390, 140),
        297: (385, 85),
        338: (355, 78),
        10: (320, 75),
        109: (285, 78),
        67: (255, 85),
    }
    # Right cheek (image-left): (117, 118, 101, 205, 187, 123)
    right_cheek_coords = {
        117: (230, 225),
        118: (255, 220),
        101: (282, 225),
        205: (280, 270),
        187: (248, 280),
        123: (224, 255),
    }
    # Left cheek (image-right): (346, 347, 330, 425, 411, 352)
    left_cheek_coords = {
        346: (410, 225),
        347: (385, 220),
        330: (358, 225),
        425: (360, 270),
        411: (392, 280),
        352: (416, 255),
    }

    # Place exclusion landmarks well inside eye/brow/mouth/nose regions
    for idx in EXCLUSION_POLYGONS[0]:  # right eye
        lms[idx] = (265, 190)
    for idx in EXCLUSION_POLYGONS[1]:  # left eye
        lms[idx] = (375, 190)
    for idx in EXCLUSION_POLYGONS[2]:  # right brow
        lms[idx] = (265, 160)
    for idx in EXCLUSION_POLYGONS[3]:  # left brow
        lms[idx] = (375, 160)
    for idx in EXCLUSION_POLYGONS[4]:  # lips
        lms[idx] = (320, 310)
    for idx in EXCLUSION_POLYGONS[5]:  # nose
        lms[idx] = (320, 240)

    for mapping in (forehead_coords, right_cheek_coords, left_cheek_coords):
        for idx, pt in mapping.items():
            lms[idx] = pt

    # Reference landmarks for scale, motion, and pose
    lms[RIGHT_EYE_OUTER_IDX] = (245, 190)
    lms[LEFT_EYE_OUTER_IDX] = (395, 190)
    lms[1] = (320, 240)
    lms[6] = (320, 200)
    lms[197] = (320, 220)
    lms[50] = (255, 245)
    lms[280] = (385, 245)
    lms[152] = (320, 365)
    lms[234] = (210, 240)
    lms[454] = (430, 240)
    lms[61] = (290, 310)
    lms[291] = (350, 310)

    ox, oy = offset
    lms = lms * scale + np.array([ox, oy], dtype=np.float32)
    return lms


@pytest.fixture(scope="module")
def extractor() -> FaceROIExtractor:
    """Share one MediaPipe FaceLandmarker instance across module tests."""
    with FaceROIExtractor() as ext:
        yield ext


def test_real_mediapipe_extractor_blank_frame(extractor: FaceROIExtractor) -> None:
    """Real MediaPipe FaceLandmarker initializes cleanly and reports no face on blank frame."""
    extractor.reset_tracking()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    res = extractor.process_frame(blank, timestamp_s=0.0)
    assert not res.face_detected
    assert res.rois == {}
    assert res.head_pose is None
    assert res.normalized_movement == 0.0
    assert not res.movement_valid


@pytest.mark.parametrize(
    "skin_rgb",
    [
        (232, 202, 185),  # very light skin
        (175, 135, 105),  # medium skin
        (95, 68, 52),     # dark skin
        (45, 32, 25),     # deep dark skin in dim lighting
    ],
)
def test_skin_tone_invariance_without_color_thresholds(skin_rgb: Tuple[int, int, int]) -> None:
    """All 3 ROIs retain pixels and recover accurate RGB across light to dark skin tones."""
    lms = _make_synthetic_landmarks()
    r, g, b = skin_rgb
    frame_bgr = np.full((480, 640, 3), (b, g, r), dtype=np.uint8)

    rois = extract_roi_measurements(frame_bgr, lms)
    assert set(rois.keys()) == set(ROI_NAMES)

    for name in ROI_NAMES:
        roi = rois[name]
        assert roi.total_pixels > 200
        assert roi.valid_pixels == roi.total_pixels
        assert roi.mean_rgb == pytest.approx((r, g, b), abs=0.5)


def test_brightness_adaptive_rejects_glare_and_dark_hair() -> None:
    """Saturated specular highlights and extremely dark hair/shadow pixels are filtered out."""
    lms = _make_synthetic_landmarks()
    skin_rgb = (150, 115, 95)
    frame_bgr = np.full((480, 640, 3), (skin_rgb[2], skin_rgb[1], skin_rgb[0]), dtype=np.uint8)

    # Inject a saturated glare spot and an extremely dark hair spot inside the forehead ROI
    cv2.rectangle(frame_bgr, (310, 100), (330, 115), (255, 255, 255), thickness=-1)
    cv2.rectangle(frame_bgr, (285, 100), (305, 115), (3, 3, 3), thickness=-1)

    rois = extract_roi_measurements(frame_bgr, lms)
    fh = rois["forehead"]
    assert fh.valid_pixels < fh.total_pixels
    assert fh.valid_pixels > 0
    # Mean RGB should stay close to true skin despite white/black contamination
    assert fh.mean_rgb == pytest.approx(skin_rgb, abs=2.0)


def test_exclusion_polygons_block_eyes_brows_mouth_nose() -> None:
    """Bright non-skin markers inside eye/brow/mouth/nose zones do not leak into ROIs."""
    lms = _make_synthetic_landmarks()
    skin_rgb = (160, 125, 100)
    frame_bgr = np.full((480, 640, 3), (skin_rgb[2], skin_rgb[1], skin_rgb[0]), dtype=np.uint8)

    # Paint bright blue on eye/brow/mouth/nose centers
    for center in [(265, 190), (375, 190), (265, 160), (375, 160), (320, 310), (320, 240)]:
        cv2.circle(frame_bgr, center, 4, (255, 0, 0), thickness=-1)

    rois = extract_roi_measurements(frame_bgr, lms)
    for name in ROI_NAMES:
        assert rois[name].mean_rgb == pytest.approx(skin_rgb, abs=0.5)


def test_normalized_movement_scale_invariance(extractor: FaceROIExtractor) -> None:
    """Movement normalized by face size stays identical when image/face scales by 2x."""
    frame_1x = np.full((480, 640, 3), 120, dtype=np.uint8)
    frame_2x = np.full((960, 1280, 3), 120, dtype=np.uint8)

    lms_1x_a = _make_synthetic_landmarks(scale=1.0, offset=(0.0, 0.0))
    lms_1x_b = _make_synthetic_landmarks(scale=1.0, offset=(7.5, 0.0))

    lms_2x_a = _make_synthetic_landmarks(scale=2.0, offset=(0.0, 0.0))
    lms_2x_b = _make_synthetic_landmarks(scale=2.0, offset=(15.0, 0.0))

    extractor.reset_tracking()
    r1a = extractor.process_landmarks(frame_1x, lms_1x_a)
    r1b = extractor.process_landmarks(frame_1x, lms_1x_b)

    extractor.reset_tracking()
    r2a = extractor.process_landmarks(frame_2x, lms_2x_a)
    r2b = extractor.process_landmarks(frame_2x, lms_2x_b)

    assert not r1a.movement_valid and r1a.normalized_movement == 0.0
    assert not r2a.movement_valid and r2a.normalized_movement == 0.0
    assert r1b.movement_valid
    assert r2b.movement_valid
    assert r1b.normalized_movement == pytest.approx(r2b.normalized_movement, rel=1e-4)
    # 7.5 px shift / 220 px face width (430 - 210)
    assert r1b.normalized_movement == pytest.approx(7.5 / 220.0, rel=1e-3)

    # Face lost resets previous landmarks so next re-acquisition does not jump
    extractor.reset_tracking()
    extractor.process_landmarks(frame_1x, lms_1x_a)
    lost = extractor.process_frame(np.zeros((480, 640, 3), dtype=np.uint8), timestamp_s=0.1)
    assert not lost.face_detected
    reacq = extractor.process_landmarks(frame_1x, lms_1x_b)
    assert not reacq.movement_valid
    assert reacq.normalized_movement == 0.0


def test_head_pose_frontal_and_rotations() -> None:
    """PnP head pose reports ~0 deg for frontal face and tracks yaw/pitch/roll."""
    width, height = 640, 480
    focal = float(max(width, height))
    K = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    tvec = np.array([[0.0], [0.0], [500.0]])

    def project(rvec_rad: Tuple[float, float, float]) -> np.ndarray:
        lms = np.zeros((468, 2), dtype=np.float32)
        pts2d, _ = cv2.projectPoints(
            CANONICAL_3D_FACE_POINTS,
            np.array(rvec_rad, dtype=np.float64).reshape(3, 1),
            tvec,
            K,
            None,
        )
        lms[list(POSE_LANDMARK_INDICES)] = pts2d.reshape(-1, 2)
        return lms

    frontal = estimate_head_pose(project((0.0, 0.0, 0.0)), (height, width))
    assert frontal is not None
    assert frontal.yaw == pytest.approx(0.0, abs=0.5)
    assert frontal.pitch == pytest.approx(0.0, abs=0.5)
    assert frontal.roll == pytest.approx(0.0, abs=0.5)

    yawed = estimate_head_pose(project((0.0, np.deg2rad(20.0), 0.0)), (height, width))
    assert yawed is not None
    assert yawed.yaw == pytest.approx(20.0, abs=1.0)

    pitched = estimate_head_pose(project((np.deg2rad(-15.0), 0.0, 0.0)), (height, width))
    assert pitched is not None
    assert pitched.pitch == pytest.approx(-15.0, abs=1.0)

    rolled = estimate_head_pose(project((0.0, 0.0, np.deg2rad(15.0))), (height, width))
    assert rolled is not None
    assert rolled.roll == pytest.approx(15.0, abs=1.0)


def test_select_primary_face_picks_largest_most_central() -> None:
    small_side = _make_synthetic_landmarks(scale=0.4, offset=(-120.0, -40.0))
    large_center = _make_synthetic_landmarks(scale=1.0, offset=(0.0, 0.0))
    chosen = select_primary_face([small_side, large_center], (480, 640))
    assert np.allclose(chosen, large_center)


def test_large_jump_triggers_tracking_reset_without_wiping_buffer(extractor: FaceROIExtractor) -> None:
    from rppg.estimator import HeartRateEstimator

    frame = np.full((480, 640, 3), 130, dtype=np.uint8)
    lms_a = _make_synthetic_landmarks(scale=1.0, offset=(0.0, 0.0))
    # Jump by > 0.5 face width (~220 px width -> jump 180 px)
    lms_jump = _make_synthetic_landmarks(scale=1.0, offset=(180.0, 0.0))

    extractor.reset_tracking()
    est = HeartRateEstimator(window_sec=12.0, min_window_sec=8.0)

    for i in range(10):
        r = extractor.process_landmarks(frame, lms_a)
        est.update(i * 0.033, r, frame_bgr=frame)
    span_before = est.buffer.span_sec
    assert span_before > 0.25

    r_jump = extractor.process_landmarks(frame, lms_jump)
    assert r_jump.tracking_reset
    assert not r_jump.movement_valid
    assert r_jump.normalized_movement == 0.0

    out = est.update(10 * 0.033, r_jump, frame_bgr=frame)
    assert not out.quality.frame_unstable
    assert est.buffer.span_sec > span_before


def test_downscaled_480px_landmark_detection_maps_rois_to_full_res(extractor: FaceROIExtractor) -> None:
    """Landmark detection runs at ~480px wide while ROI extraction stays full resolution."""
    assert extractor.landmark_detect_width == 480
    hd_frame = np.full((720, 1280, 3), 130, dtype=np.uint8)
    small_rgb = extractor._prepare_detect_rgb(hd_frame)
    assert small_rgb.shape == (270, 480, 3)

    # Full-resolution landmarks still extract ROIs directly in 1280x720 coordinates
    lms_hd = _make_synthetic_landmarks(scale=1.5, offset=(320.0, 120.0))
    extractor.reset_tracking()
    res = extractor.process_landmarks(hd_frame, lms_hd)
    assert res.face_detected
    assert res.rois["forehead"].valid_pixels > 500
    assert int(np.max(res.rois["forehead"].polygon[:, 0])) > 480
