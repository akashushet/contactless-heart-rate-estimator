"""Phase 4 Camera Quality Assessment & Digital Face Zoom Guardrails.

This module checks video suitability for contactless rPPG monitoring:
1. Face size in frame, face visibility/angle, and clipped-edge checks
2. Facial skin ROI coverage and valid pixel count
3. Image brightness, Laplacian sharpness (blur), FPS, and frame drops
4. Motion stability and heuristic 8x8 block-boundary compression artifacts
5. Descriptive confidence tiers (HIGH / MEDIUM / LOW) strictly tied to actual
   estimator signal quality (never trusting high camera resolution alone)
6. Digital face zoom (crop around face for processing & preview) with explicit
   guardrail warnings that digital cropping cannot add optical sensor detail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from rppg.estimator import PipelineFrameOutput

CONFIDENCE_HIGH = "HIGH"
CONFIDENCE_MEDIUM = "MEDIUM"
CONFIDENCE_LOW = "LOW"

MIN_USABLE_FACE_WIDTH_PX = 75.0
COMFORTABLE_FACE_WIDTH_PX = 115.0
MIN_ROI_PIXELS = 40
HIGH_ROI_PIXELS = 120
BLUR_LOW_THRESHOLD = 45.0
BLUR_HIGH_MIN = 65.0
MIN_ACCEPTABLE_FPS = 15.0
CRITICAL_LOW_FPS = 10.0
HIGH_SNR_DB = 1.5
MIN_ACCEPTABLE_SNR_DB = -1.0
COMPRESSION_MODERATE_RATIO = 1.30
COMPRESSION_HEAVY_RATIO = 1.65

DIGITAL_ZOOM_DISCLAIMER = (
    "Digital zoom crops around the detected face to aid ROI framing, "
    "but cannot recover missing skin detail or improve optical sensor resolution."
)
RESOLUTION_CONFIDENCE_DISCLAIMER = (
    "High camera resolution alone never guarantees a valid rPPG reading; "
    "confidence requires confirmed estimator SNR, usable skin pixels, lighting, and low motion."
)


@dataclass(frozen=True)
class DigitalZoomCropResult:
    """Output of face-centered digital cropping for processing or UI preview."""

    cropped_bgr: np.ndarray
    crop_rect: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image
    zoom_factor: float
    active: bool
    disclaimer: str = DIGITAL_ZOOM_DISCLAIMER


@dataclass(frozen=True)
class CameraQualityReport:
    """Comprehensive Phase 4 camera, distance, optical, and signal confidence report."""

    confidence_tier: str
    face_detected: bool
    face_width_px: float
    face_area_ratio: float
    face_size_label: str
    face_visibility_ok: bool
    face_visibility_label: str
    roi_count: int
    valid_roi_pixels: int
    roi_quality_label: str
    brightness_mean: float
    lighting_state: str
    blur_laplacian_var: float
    blur_label: str
    fps: float
    fps_label: str
    frame_drops: int
    frame_drop_label: str
    motion_state: str
    motion_usable: bool
    compression_score: float
    compression_label: str
    snr_db: Optional[float]
    signal_confirmed: bool
    frame_resolution: Tuple[int, int]
    resolution_disclaimer: str
    digital_zoom_active: bool
    reasons: Tuple[str, ...]
    guidance: str


def compute_laplacian_blur(gray_region: np.ndarray) -> float:
    """Measure image sharpness using the variance of the Laplacian operator.

    Higher values mean sharper edges; very low values indicate motion blur or out-of-focus optics.
    """
    if gray_region is None or gray_region.size < 16:
        return 0.0
    lap = cv2.Laplacian(gray_region, cv2.CV_64F)
    return float(lap.var())


def estimate_compression_artifact_ratio(gray_region: np.ndarray) -> float:
    """Estimate visible 8x8 blockiness where heavy JPEG/H.264 compression exists.

    Computes the ratio between pixel differences across 8-pixel block borders and
    ordinary interior differences. Clean images sit near ~1.0; blocky frames exceed 1.3-1.65.
    """
    if gray_region is None or gray_region.ndim != 2:
        return 1.0
    h, w = gray_region.shape
    if h < 24 or w < 24:
        return 1.0

    arr = gray_region.astype(np.float32)
    dx = np.abs(np.diff(arr, axis=1))
    dy = np.abs(np.diff(arr, axis=0))

    # Block boundaries occur between columns 7->8, 15->16, ... (index 7 mod 8 in diff)
    bx_mask = np.zeros(dx.shape[1], dtype=bool)
    bx_mask[7::8] = True
    by_mask = np.zeros(dy.shape[0], dtype=bool)
    by_mask[7::8] = True

    ix_mask = ~bx_mask
    iy_mask = ~by_mask
    if not np.any(bx_mask) or not np.any(ix_mask) or not np.any(by_mask) or not np.any(iy_mask):
        return 1.0

    boundary_diff = 0.5 * (float(np.mean(dx[:, bx_mask])) + float(np.mean(dy[by_mask, :])))
    interior_diff = 0.5 * (float(np.mean(dx[:, ix_mask])) + float(np.mean(dy[iy_mask, :])))
    if interior_diff < 0.75 and boundary_diff < 1.5:
        # Nearly flat uniform frame -> no meaningful compression edge structure
        return 1.0
    return float(boundary_diff / max(interior_diff, 0.5))


def _landmarks_bbox(landmarks_px: Optional[np.ndarray], frame_w: int, frame_h: int) -> Optional[Tuple[int, int, int, int]]:
    """Return clamped integer bounding box (x1, y1, x2, y2) for facial landmarks."""
    if landmarks_px is None or len(landmarks_px) < 5:
        return None
    xs = landmarks_px[:, 0]
    ys = landmarks_px[:, 1]
    x1 = max(0, int(np.floor(float(np.min(xs)))))
    y1 = max(0, int(np.floor(float(np.min(ys)))))
    x2 = min(frame_w, int(np.ceil(float(np.max(xs)))))
    y2 = min(frame_h, int(np.ceil(float(np.max(ys)))))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def compute_face_crop_rect(
    frame_shape: Tuple[int, ...],
    landmarks_px: Optional[np.ndarray] = None,
    *,
    prev_rect: Optional[Tuple[int, int, int, int]] = None,
    padding_scale: float = 2.4,
    min_crop_dim: int = 240,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute a padded native crop rectangle around the face with hysteresis stability.

    Keeps the previous crop rectangle locked as long as the face remains safely inside it,
    preventing small camera/head jitters from shifting the crop frame every tick.
    """
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h <= 0 or w <= 0:
        return None

    bbox = _landmarks_bbox(landmarks_px, w, h)
    if bbox is None:
        return prev_rect

    bx1, by1, bx2, by2 = bbox
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    cx = 0.5 * (bx1 + bx2)
    cy = 0.5 * (by1 + by2)

    # Check if previous crop rectangle still comfortably frames the face
    if prev_rect is not None:
        px1, py1, px2, py2 = prev_rect
        pw = px2 - px1
        ph = py2 - py1
        margin_x = max(12.0, 0.14 * bw)
        margin_y = max(12.0, 0.14 * bh)
        target_side = max(float(min_crop_dim), float(padding_scale) * max(bw, bh))
        inside = (
            bx1 >= px1 + margin_x
            and bx2 <= px2 - margin_x
            and by1 >= py1 + margin_y
            and by2 <= py2 - margin_y
        )
        scale_ok = (0.65 * target_side <= min(pw, ph)) and (max(pw, ph) <= 1.55 * target_side)
        if inside and scale_ok:
            return prev_rect

    side = int(round(max(float(min_crop_dim), float(padding_scale) * max(bw, bh))))
    crop_w = min(w, max(side, int(round(side * 1.15))))
    crop_h = min(h, side)
    if crop_w < bw + 16:
        crop_w = min(w, bw + 32)
    if crop_h < bh + 16:
        crop_h = min(h, bh + 32)

    x1 = int(round(cx - crop_w / 2.0))
    y1 = int(round(cy - crop_h / 2.0))
    x1 = max(0, min(w - crop_w, x1))
    y1 = max(0, min(h - crop_h, y1))
    return (x1, y1, x1 + crop_w, y1 + crop_h)


def apply_digital_face_zoom(
    frame_bgr: np.ndarray,
    landmarks_px: Optional[np.ndarray] = None,
    *,
    prev_rect: Optional[Tuple[int, int, int, int]] = None,
    padding_scale: float = 2.4,
    min_crop_dim: int = 240,
) -> DigitalZoomCropResult:
    """Slice a native 1:1 sub-frame around the face for processing without synthetic upscaling."""
    h, w = frame_bgr.shape[:2]
    rect = compute_face_crop_rect(
        frame_bgr.shape,
        landmarks_px,
        prev_rect=prev_rect,
        padding_scale=padding_scale,
        min_crop_dim=min_crop_dim,
    )
    if rect is None:
        return DigitalZoomCropResult(
            cropped_bgr=frame_bgr,
            crop_rect=(0, 0, w, h),
            zoom_factor=1.0,
            active=False,
        )
    x1, y1, x2, y2 = rect
    cw = max(1, x2 - x1)
    ch = max(1, y2 - y1)
    # Only activate crop when it meaningfully narrows the field of view
    if cw >= w * 0.94 and ch >= h * 0.94:
        return DigitalZoomCropResult(
            cropped_bgr=frame_bgr,
            crop_rect=(0, 0, w, h),
            zoom_factor=1.0,
            active=False,
        )
    cropped = frame_bgr[y1:y2, x1:x2]
    zoom = float(w) / float(cw)
    return DigitalZoomCropResult(
        cropped_bgr=cropped,
        crop_rect=rect,
        zoom_factor=zoom,
        active=True,
    )


def make_zoom_preview_frame(
    frame_bgr: np.ndarray,
    landmarks_px: Optional[np.ndarray] = None,
    *,
    padding_scale: float = 2.1,
    target_width: int = 420,
) -> DigitalZoomCropResult:
    """Produce a preview-only cropped view around the face with an explicit warning label."""
    res = apply_digital_face_zoom(
        frame_bgr,
        landmarks_px,
        padding_scale=padding_scale,
        min_crop_dim=180,
    )
    if not res.active:
        return res

    vis = res.cropped_bgr.copy()
    ch, cw = vis.shape[:2]
    if target_width > 0 and cw < target_width:
        scale = float(target_width) / float(cw)
        new_h = max(1, int(round(ch * scale)))
        vis = cv2.resize(vis, (target_width, new_h), interpolation=cv2.INTER_LINEAR)

    cv2.putText(
        vis,
        f"Digital Crop {res.zoom_factor:.1f}x (No Optical Gain)",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 220, 255),
        1,
        cv2.LINE_AA,
    )
    return DigitalZoomCropResult(
        cropped_bgr=vis,
        crop_rect=res.crop_rect,
        zoom_factor=res.zoom_factor,
        active=True,
    )


def assess_camera_quality(
    frame_bgr: Optional[np.ndarray],
    out: Optional[PipelineFrameOutput] = None,
    *,
    fps: float = 0.0,
    frame_drops: int = 0,
    digital_zoom_active: bool = False,
    min_face_width_px: float = MIN_USABLE_FACE_WIDTH_PX,
    comfortable_face_width_px: float = COMFORTABLE_FACE_WIDTH_PX,
    min_roi_pixels: int = MIN_ROI_PIXELS,
    high_roi_pixels: int = HIGH_ROI_PIXELS,
) -> CameraQualityReport:
    """Evaluate all Phase 4 optical, face-distance, ROI, and signal confidence guardrails."""
    if frame_bgr is None or frame_bgr.size == 0:
        return CameraQualityReport(
            confidence_tier=CONFIDENCE_LOW,
            face_detected=False,
            face_width_px=0.0,
            face_area_ratio=0.0,
            face_size_label="Not Detected",
            face_visibility_ok=False,
            face_visibility_label="Not Visible",
            roi_count=0,
            valid_roi_pixels=0,
            roi_quality_label="Insufficient",
            brightness_mean=0.0,
            lighting_state="no_frame",
            blur_laplacian_var=0.0,
            blur_label="Blurry",
            fps=float(fps),
            fps_label="Unknown" if fps <= 0 else ("Critical FPS" if fps < CRITICAL_LOW_FPS else "Good"),
            frame_drops=int(frame_drops),
            frame_drop_label="Frequent Drops" if frame_drops >= 5 else "Stable",
            motion_state="UNKNOWN",
            motion_usable=False,
            compression_score=1.0,
            compression_label="Not Evaluated",
            snr_db=None,
            signal_confirmed=False,
            frame_resolution=(0, 0),
            resolution_disclaimer=RESOLUTION_CONFIDENCE_DISCLAIMER,
            digital_zoom_active=digital_zoom_active,
            reasons=("No decoded video frame available.",),
            guidance="Connect a camera source to inspect optical quality and distance.",
        )

    h, w = frame_bgr.shape[:2]
    gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    frame_area = float(max(1, h * w))

    face_detected = bool(out is not None and out.roi_result.face_detected)
    fw = float(out.roi_result.face_width_px) if (out is not None and face_detected) else 0.0

    eval_gray = gray_full
    face_area_ratio = 0.0
    visibility_ok = False
    visibility_lbl = "Not Visible"
    if face_detected and out is not None:
        bbox = _landmarks_bbox(out.roi_result.landmarks_px, w, h)
        if bbox is not None:
            bx1, by1, bx2, by2 = bbox
            face_area_ratio = float((bx2 - bx1) * (by2 - by1)) / frame_area
            sub = gray_full[by1:by2, bx1:bx2]
            if sub.size >= 64:
                eval_gray = sub
            edge_clipped = (bx1 <= 2 or by1 <= 2 or bx2 >= w - 2 or by2 >= h - 2)
            pose = out.roi_result.head_pose
            extreme_pose = bool(pose is not None and (abs(pose.yaw) > 35.0 or abs(pose.roll) > 35.0 or pose.pitch < -30.0 or pose.pitch > 30.0))
            visibility_ok = not (edge_clipped or extreme_pose)
            visibility_lbl = "Clear & Frontal" if visibility_ok else ("Edge Clipped" if edge_clipped else "Extreme Head Angle")
        else:
            visibility_ok = True
            visibility_lbl = "Clear & Frontal"

    roi_count = len(out.roi_result.rois) if (out is not None and face_detected and out.roi_result.rois) else 0
    valid_px = sum(r.valid_pixels for r in out.roi_result.rois.values()) if roi_count > 0 else 0

    if not face_detected:
        face_size_lbl = "Not Detected"
    elif fw > 0.0 and fw < min_face_width_px:
        face_size_lbl = "Too Far"
    elif fw > 0.0 and fw < comfortable_face_width_px:
        face_size_lbl = "Small / Distant"
    else:
        face_size_lbl = "Optimal"

    if valid_px >= high_roi_pixels and roi_count >= 2:
        roi_lbl = "Sufficient"
    elif valid_px >= min_roi_pixels:
        roi_lbl = "Marginal"
    else:
        roi_lbl = "Insufficient"

    if out is not None and face_detected:
        brightness_mean = float(out.quality.face_brightness)
        lighting_state = str(out.quality.lighting_state)
        lighting_usable = bool(out.quality.lighting_usable)
        motion_state = str(out.quality.motion_state)
        motion_usable = bool(out.quality.motion_usable and not out.quality.frame_unstable)
    else:
        brightness_mean = float(np.mean(eval_gray))
        lighting_usable = 45.0 <= brightness_mean <= 235.0
        lighting_state = "good" if lighting_usable else ("too_dark" if brightness_mean < 45.0 else "overexposed")
        motion_state = "UNKNOWN"
        motion_usable = False

    blur_var = compute_laplacian_blur(eval_gray)
    if blur_var < BLUR_LOW_THRESHOLD:
        blur_lbl = "Blurry"
    elif blur_var < BLUR_HIGH_MIN:
        blur_lbl = "Slightly Soft"
    else:
        blur_lbl = "Sharp"

    comp_ratio = estimate_compression_artifact_ratio(eval_gray)
    if comp_ratio >= COMPRESSION_HEAVY_RATIO:
        comp_lbl = "Heavy Artifacts"
    elif comp_ratio >= COMPRESSION_MODERATE_RATIO:
        comp_lbl = "Moderate"
    else:
        comp_lbl = "Low"

    if fps <= 0.0:
        fps_lbl = "Unknown"
    elif fps < CRITICAL_LOW_FPS:
        fps_lbl = "Critical FPS"
    elif fps < MIN_ACCEPTABLE_FPS:
        fps_lbl = "Low FPS"
    else:
        fps_lbl = "Good"

    if frame_drops >= 10:
        drop_lbl = "Frequent Drops"
    elif frame_drops >= 3:
        drop_lbl = "Minor Drops"
    else:
        drop_lbl = "Stable"

    snr_db = out.estimate.snr_db if (out is not None and out.estimate.snr_db is not None) else None
    has_bpm = bool(out is not None and out.estimate.bpm is not None)
    signal_evaluated = bool(snr_db is not None or (out is not None and out.estimate.status == "low_signal"))
    signal_acceptable = bool(has_bpm and snr_db is not None and snr_db >= MIN_ACCEPTABLE_SNR_DB)
    signal_strong = bool(has_bpm and snr_db is not None and snr_db >= HIGH_SNR_DB)

    low_reasons: List[str] = []
    med_reasons: List[str] = []

    if not face_detected:
        low_reasons.append("No face visible in frame")
    else:
        if fw > 0.0 and fw < min_face_width_px:
            low_reasons.append(f"Face too far ({fw:.0f} px < {min_face_width_px:.0f} px)")
        elif fw > 0.0 and fw < comfortable_face_width_px:
            med_reasons.append(f"Face relatively small/distant ({fw:.0f} px; signal confirmed only if SNR passes)")
        if not visibility_ok:
            low_reasons.append(f"Face visibility compromised ({visibility_lbl})")
        if valid_px < min_roi_pixels:
            low_reasons.append(f"Insufficient skin ROI pixels ({valid_px} < {min_roi_pixels})")
        elif valid_px < high_roi_pixels or roi_count < 2:
            med_reasons.append(f"Limited ROI pixel area ({valid_px} px across {roi_count} ROIs)")

    if not lighting_usable:
        low_reasons.append(f"Unsuitable lighting ({lighting_state})")
    elif lighting_state in ("dim", "uneven"):
        med_reasons.append(f"Suboptimal lighting ({lighting_state})")

    if face_detected and not motion_usable:
        low_reasons.append(f"Excessive motion ({motion_state})")

    if blur_var < BLUR_LOW_THRESHOLD:
        low_reasons.append(f"Image blurry (sharpness {blur_var:.1f} < {BLUR_LOW_THRESHOLD:.0f})")
    elif blur_var < BLUR_HIGH_MIN:
        med_reasons.append(f"Slightly soft focus (sharpness {blur_var:.1f})")

    if 0.0 < fps < CRITICAL_LOW_FPS:
        low_reasons.append(f"Critically low frame rate ({fps:.1f} FPS)")
    elif 0.0 < fps < MIN_ACCEPTABLE_FPS:
        med_reasons.append(f"Low frame rate ({fps:.1f} FPS < {MIN_ACCEPTABLE_FPS:.0f} FPS)")

    if comp_lbl == "Heavy Artifacts":
        med_reasons.append(f"Visible block compression artifacts (score {comp_ratio:.2f})")
    if drop_lbl == "Frequent Drops":
        med_reasons.append(f"Frequent camera frame drops ({frame_drops})")

    if signal_evaluated and not signal_acceptable:
        low_reasons.append(f"Poor estimator signal quality (SNR {snr_db:.1f} dB)" if snr_db is not None else "Poor estimator signal quality")
    elif not signal_evaluated:
        med_reasons.append("Estimator warming up — awaiting signal SNR confirmation")
    elif signal_evaluated and not signal_strong:
        med_reasons.append(f"Moderate estimator SNR ({snr_db:.1f} dB)")

    # Resolution NEVER forces HIGH confidence: only passed physical gates + strong estimator SNR achieve HIGH
    if low_reasons:
        tier = CONFIDENCE_LOW
        reasons = tuple(low_reasons + med_reasons)
        guidance = low_reasons[0]
    elif med_reasons or not signal_strong:
        tier = CONFIDENCE_MEDIUM
        reasons = tuple(med_reasons) if med_reasons else ("Signal acceptable — monitoring quality",)
        guidance = reasons[0]
    else:
        tier = CONFIDENCE_HIGH
        reasons = ("Face clear, lighting suitable, low motion, and estimator SNR confirmed",)
        guidance = "Optimal camera quality and confirmed rPPG signal."

    return CameraQualityReport(
        confidence_tier=tier,
        face_detected=face_detected,
        face_width_px=fw,
        face_area_ratio=face_area_ratio,
        face_size_label=face_size_lbl,
        face_visibility_ok=visibility_ok,
        face_visibility_label=visibility_lbl,
        roi_count=roi_count,
        valid_roi_pixels=valid_px,
        roi_quality_label=roi_lbl,
        brightness_mean=brightness_mean,
        lighting_state=lighting_state,
        blur_laplacian_var=blur_var,
        blur_label=blur_lbl,
        fps=float(fps),
        fps_label=fps_lbl,
        frame_drops=int(frame_drops),
        frame_drop_label=drop_lbl,
        motion_state=motion_state,
        motion_usable=motion_usable,
        compression_score=comp_ratio,
        compression_label=comp_lbl,
        snr_db=snr_db,
        signal_confirmed=signal_acceptable,
        frame_resolution=(w, h),
        resolution_disclaimer=RESOLUTION_CONFIDENCE_DISCLAIMER,
        digital_zoom_active=digital_zoom_active,
        reasons=reasons,
        guidance=guidance,
    )
