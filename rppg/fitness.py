"""Exercise catalog, reliability gating, recovery analytics & Session History persistence (Steps 1–4)."""

from __future__ import annotations

import csv
import io
import json
import math
import uuid
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

CUSTOM_ACTIVITY_CATEGORY = "CUSTOM ACTIVITY"

DEFAULT_MIN_RECOVERY_CONFIDENCE = 0.40
MIN_VALID_RECOVERY_POINTS = 3
HRR_60S_TARGET_SEC = 60.0
HRR_60S_MIN_SEC = 50.0
HRR_60S_MAX_SEC = 75.0

EXERCISE_CATEGORIES: "OrderedDict[str, Tuple[str, ...]]" = OrderedDict(
    [
        (
            "HIGH-INTENSITY CARDIO",
            ("Running / Sprinting", "HIIT / Burpees", "Fast Cycling", "Jump Rope"),
        ),
        (
            "MODERATE CARDIO",
            ("Brisk Walking", "Jogging", "Steady Cycling", "Stair Climbing"),
        ),
        (
            "STRENGTH & RESISTANCE",
            ("Weightlifting", "Push-ups", "Squats / Lunges", "Bodyweight Training"),
        ),
        (
            "SPORTS & GAMES",
            (
                "Cricket",
                "Football",
                "Badminton",
                "Basketball",
                "Volleyball",
                "Tennis",
                "Other Sports",
            ),
        ),
        (
            "LOW-INTENSITY & MOBILITY",
            ("Yoga", "Stretching", "Light Warm-up", "Meditation / Relaxation"),
        ),
        (CUSTOM_ACTIVITY_CATEGORY, ()),
    ]
)

PERCEIVED_INTENSITIES: Tuple[str, ...] = ("Light", "Moderate", "Vigorous")

_CATEGORY_CONTEXT_NOTES: Dict[str, str] = {
    "HIGH-INTENSITY CARDIO": (
        "High-intensity cardio typically creates steep post-exercise heart-rate demand followed by rapid initial autonomic drop once seated. "
        "Because heavy breathing and head sway are common right after sprinting or HIIT, hold still for clean camera locks."
    ),
    "MODERATE CARDIO": (
        "Steady moderate cardio raises heart rate gradually and often settles smoothly when resting upright after finishing. "
        "Record continuously through at least 60 seconds post-exercise so the 1-minute recovery point can be observed."
    ),
    "STRENGTH & RESISTANCE": (
        "Strength and bodyweight sets involve intermittent muscular tension and breath-holding rather than continuous pacing, "
        "so post-set heart-rate elevation and recovery timing depend on rest intervals and fatigue."
    ),
    "SPORTS & GAMES": (
        "Court and field sports combine bursts of sprints with brief pauses, meaning the observed post-game heart rate reflects how recently intense rallies occurred before sitting down."
    ),
    "LOW-INTENSITY & MOBILITY": (
        "Mobility, yoga, and relaxation sessions produce smaller excursions from resting baseline and primarily reflect parasympathetic settling rather than sharp post-peak drops."
    ),
    CUSTOM_ACTIVITY_CATEGORY: (
        "Custom activity selected: recovery trends reflect your own baseline relative to post-activity readings measured under calm, still camera conditions."
    ),
}


@dataclass(frozen=True)
class RecoverySample:
    """Single validated BPM observation anchored relative to exercise completion time."""

    elapsed_sec: float
    bpm: float
    confidence: float
    timestamp_epoch: float = 0.0
    series: str = "recovery"  # "baseline" (<0s before exercise) or "recovery" (>=0s after exercise)
    signal_quality_label: str = ""
    face_stability: Optional[float] = None
    motion_score: Optional[float] = None
    window_duration_s: float = 10.0
    session_id: str = ""


@dataclass(frozen=True)
class ExerciseRecoveryMetrics:
    """Computed baseline, observed peak, ~60s BPM, 1-min HRR, and reliability summary."""

    baseline_bpm: Optional[float]
    baseline_confidence: Optional[float]
    baseline_confidence_level: str
    baseline_timestamp: str
    valid_points_count: int
    excluded_points_count: int
    excluded_low_confidence: int
    excluded_motion: int
    peak_after_bpm: Optional[float]
    peak_time_sec: Optional[float]
    bpm_at_60s: Optional[float]
    bpm_at_60s_time_sec: Optional[float]
    hrr_1min_bpm: Optional[float]
    exercise_delta_bpm: Optional[float]
    latest_after_bpm: Optional[float]
    latest_time_sec: Optional[float]
    latest_recovery_drop_bpm: Optional[float]
    sufficient_data: bool
    hrr_available: bool
    reliability_note: str
    mean_recovery_confidence: Optional[float] = None
    baseline_points_count: int = 0


def default_exercise_config() -> Dict[str, object]:
    """Return initial Exercise Configuration values persisted in session_state."""
    return {
        "category": "MODERATE CARDIO",
        "exercise": "Brisk Walking",
        "custom_activity": "",
        "duration_min": 20,
        "intensity": "Moderate",
    }


def build_exercise_config(
    *,
    category: str,
    selected_exercise: str = "",
    custom_activity: str = "",
    duration_min: int = 20,
    intensity: str = "Moderate",
) -> Dict[str, object]:
    """Normalize and validate an exercise configuration selection."""
    eff_category = category if category in EXERCISE_CATEGORIES else "MODERATE CARDIO"
    cleaned_custom = str(custom_activity or "").strip()

    if eff_category == CUSTOM_ACTIVITY_CATEGORY:
        eff_exercise = cleaned_custom or "Custom Activity"
    else:
        options = EXERCISE_CATEGORIES[eff_category]
        eff_exercise = selected_exercise if selected_exercise in options else options[0]

    clamped_duration = max(1, min(60, int(duration_min)))
    eff_intensity = intensity if intensity in PERCEIVED_INTENSITIES else "Moderate"

    return {
        "category": eff_category,
        "exercise": eff_exercise,
        "custom_activity": cleaned_custom,
        "duration_min": clamped_duration,
        "intensity": eff_intensity,
    }


def get_exercise_context_explanation(config: Optional[Dict[str, object]]) -> str:
    """Return neutral contextual guidance based on selected activity & intensity (no expected peak guesses)."""
    cfg = dict(config or default_exercise_config())
    cat = str(cfg.get("category") or "MODERATE CARDIO")
    ex = str(cfg.get("exercise") or "Activity")
    dur = int(cfg.get("duration_min") or 20)
    intensity = str(cfg.get("intensity") or "Moderate")
    note = _CATEGORY_CONTEXT_NOTES.get(cat, _CATEGORY_CONTEXT_NOTES[CUSTOM_ACTIVITY_CATEGORY])
    return (
        f"Session context: **{ex}** ({cat}, {dur} min, perceived **{intensity}**). {note} "
        "All values shown are strictly measured observations; no expected peak BPM or clinical classification is assumed."
    )


def check_sample_reliability(
    *,
    bpm: Optional[float],
    confidence: float,
    face_detected: bool,
    frame_unstable: bool,
    motion_usable: bool,
    lighting_usable: bool,
    show_bpm: bool,
    min_confidence: float = DEFAULT_MIN_RECOVERY_CONFIDENCE,
) -> Tuple[bool, str]:
    """Gate recovery readings against motion corruption, missing face, lighting, and low confidence."""
    if not face_detected:
        return False, "face_not_detected"
    if frame_unstable or not motion_usable:
        return False, "motion_corrupted"
    if not lighting_usable:
        return False, "lighting_unusable"
    if bpm is None or not math.isfinite(bpm):
        return False, "no_bpm"
    if not show_bpm or float(confidence) < float(min_confidence):
        return False, "low_confidence"
    return True, "valid"


def is_valid_recovery_reading(
    out,
    *,
    min_confidence: float = DEFAULT_MIN_RECOVERY_CONFIDENCE,
) -> Tuple[bool, str]:
    """Evaluate reliability of one PipelineFrameOutput frame for baseline/recovery tracking."""
    ready_ok = bool(
        getattr(out.estimate, "status", "") == "ready"
        and out.estimate.bpm is not None
        and getattr(out.roi_result, "num_faces_detected", 1) <= 1
    )
    effective_show = bool(out.guidance.show_bpm or ready_ok)
    return check_sample_reliability(
        bpm=out.estimate.bpm,
        confidence=float(out.estimate.confidence),
        face_detected=bool(out.roi_result.face_detected),
        frame_unstable=bool(out.quality.frame_unstable),
        motion_usable=bool(out.quality.motion_usable),
        lighting_usable=bool(out.quality.lighting_usable),
        show_bpm=effective_show,
        min_confidence=min_confidence,
    )


def compute_bpm_at_60s(
    samples: Sequence[RecoverySample],
    *,
    target_sec: float = HRR_60S_TARGET_SEC,
    min_sec: float = HRR_60S_MIN_SEC,
    max_sec: float = HRR_60S_MAX_SEC,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute BPM near 60s post-exercise from valid readings only.

    Uses linear interpolation if valid samples bracket `target_sec` within <= 15s,
    otherwise selects the nearest valid reading inside `[min_sec, max_sec]` (50–75s).
    Returns (None, None) when no valid reading reached the ~60s window.
    """
    ordered = sorted((s for s in samples if math.isfinite(s.bpm)), key=lambda s: s.elapsed_sec)
    if not ordered:
        return None, None

    # Exact or bracketing readings spanning 60.0s cleanly inside the window
    before = [s for s in ordered if s.elapsed_sec <= target_sec]
    after = [s for s in ordered if s.elapsed_sec >= target_sec]
    if before and after:
        s_left = before[-1]
        s_right = after[0]
        if s_left.elapsed_sec == target_sec:
            return float(s_left.bpm), float(s_left.elapsed_sec)
        if s_right.elapsed_sec == target_sec:
            return float(s_right.bpm), float(s_right.elapsed_sec)
        if (s_right.elapsed_sec - s_left.elapsed_sec) <= 15.0 and min_sec <= s_left.elapsed_sec and s_right.elapsed_sec <= max_sec:
            w = (target_sec - s_left.elapsed_sec) / (s_right.elapsed_sec - s_left.elapsed_sec)
            interp_bpm = float(s_left.bpm + w * (s_right.bpm - s_left.bpm))
            return interp_bpm, float(target_sec)

    # Otherwise choose nearest single valid reading inside [50s, 75s]
    in_window = [s for s in ordered if min_sec <= s.elapsed_sec <= max_sec]
    if not in_window:
        return None, None
    nearest = min(in_window, key=lambda s: abs(s.elapsed_sec - target_sec))
    return float(nearest.bpm), float(nearest.elapsed_sec)


def compute_exercise_recovery_metrics(
    *,
    baseline_bpm: Optional[float],
    baseline_confidence: Optional[float] = None,
    baseline_confidence_level: str = "",
    baseline_timestamp: str = "",
    samples: Sequence[RecoverySample],
    baseline_samples: Sequence[RecoverySample] = (),
    excluded_low_confidence: int = 0,
    excluded_motion: int = 0,
    excluded_other: int = 0,
    min_valid_points: int = MIN_VALID_RECOVERY_POINTS,
) -> ExerciseRecoveryMetrics:
    """Compute observed peak BPM, ~60s BPM, and 1-min HRR = peak - bpm_at_60s."""
    valid_base = [s for s in baseline_samples if math.isfinite(s.bpm)]
    valid = sorted(
        (s for s in samples if math.isfinite(s.bpm) and s.elapsed_sec >= 0.0 and getattr(s, "series", "recovery") != "baseline"),
        key=lambda s: s.elapsed_sec,
    )
    total_excluded = int(excluded_low_confidence) + int(excluded_motion) + int(excluded_other)
    valid_count = len(valid)

    if valid_count < min_valid_points:
        latest = valid[-1] if valid else None
        return ExerciseRecoveryMetrics(
            baseline_bpm=float(baseline_bpm) if baseline_bpm is not None else None,
            baseline_confidence=baseline_confidence,
            baseline_confidence_level=baseline_confidence_level,
            baseline_timestamp=baseline_timestamp,
            valid_points_count=valid_count,
            excluded_points_count=total_excluded,
            excluded_low_confidence=int(excluded_low_confidence),
            excluded_motion=int(excluded_motion),
            peak_after_bpm=None,
            peak_time_sec=None,
            bpm_at_60s=None,
            bpm_at_60s_time_sec=None,
            hrr_1min_bpm=None,
            exercise_delta_bpm=None,
            latest_after_bpm=latest.bpm if latest else None,
            latest_time_sec=latest.elapsed_sec if latest else None,
            latest_recovery_drop_bpm=None,
            sufficient_data=False,
            hrr_available=False,
            reliability_note=(
                f"Insufficient valid readings ({valid_count}/{min_valid_points} minimum clean samples; "
                f"{total_excluded} noisy/low-confidence readings excluded). Stay still in good lighting."
            ),
            baseline_points_count=len(valid_base),
        )

    peak_sample = max(valid, key=lambda s: s.bpm)
    latest_sample = valid[-1]
    bpm_60, bpm_60_t = compute_bpm_at_60s(valid)

    hrr_1min: Optional[float] = (float(peak_sample.bpm) - float(bpm_60)) if bpm_60 is not None else None
    ex_delta: Optional[float] = (
        (float(peak_sample.bpm) - float(baseline_bpm)) if baseline_bpm is not None else None
    )
    latest_drop = float(peak_sample.bpm) - float(latest_sample.bpm)

    if hrr_1min is not None:
        note = (
            f"Valid readings: {valid_count} kept ({total_excluded} low-confidence/motion excluded). "
            f"1-min HRR computed using observed peak at {peak_sample.elapsed_sec:.0f}s and 60s window at {bpm_60_t:.0f}s."
        )
    else:
        note = (
            f"Valid readings: {valid_count} kept ({total_excluded} low-confidence/motion excluded). "
            f"Record continuously past 50–60 seconds after exercise to observe 60s BPM & 1-min HRR "
            f"(latest valid reading at {latest_sample.elapsed_sec:.0f}s)."
        )

    return ExerciseRecoveryMetrics(
        baseline_bpm=float(baseline_bpm) if baseline_bpm is not None else None,
        baseline_confidence=baseline_confidence,
        baseline_confidence_level=baseline_confidence_level,
        baseline_timestamp=baseline_timestamp,
        valid_points_count=valid_count,
        excluded_points_count=total_excluded,
        excluded_low_confidence=int(excluded_low_confidence),
        excluded_motion=int(excluded_motion),
        peak_after_bpm=float(peak_sample.bpm),
        peak_time_sec=float(peak_sample.elapsed_sec),
        bpm_at_60s=bpm_60,
        bpm_at_60s_time_sec=bpm_60_t,
        hrr_1min_bpm=hrr_1min,
        exercise_delta_bpm=ex_delta,
        latest_after_bpm=float(latest_sample.bpm),
        latest_time_sec=float(latest_sample.elapsed_sec),
        latest_recovery_drop_bpm=latest_drop,
        sufficient_data=True,
        hrr_available=hrr_1min is not None,
        reliability_note=note,
        mean_recovery_confidence=float(np.mean([s.confidence for s in valid])),
        baseline_points_count=len(valid_base),
    )


def compute_actual_exercise_duration_sec(
    started_epoch: Optional[float],
    completed_epoch: Optional[float],
) -> Optional[float]:
    """Return actual timed workout duration in seconds when both start and finish exist."""
    if started_epoch is None or completed_epoch is None:
        return None
    start_f = float(started_epoch)
    done_f = float(completed_epoch)
    if done_f < start_f:
        return None
    return float(done_f - start_f)


def format_duration_human(seconds: Optional[float]) -> str:
    """Format duration in seconds into concise readable form or 'Not timed'."""
    if seconds is None or not math.isfinite(seconds):
        return "Not timed"
    total_s = max(0, int(round(seconds)))
    if total_s < 60:
        return f"{total_s}s"
    mins, rem_s = divmod(total_s, 60)
    return f"{mins}m {rem_s:02d}s"


def summarize_fitness_signal_quality(metrics: ExerciseRecoveryMetrics) -> Tuple[str, str]:
    """Return overall signal quality label ('Good'/'Fair'/'Insufficient'/'Not measured') and details."""
    total_obs = metrics.valid_points_count + metrics.excluded_points_count
    base_txt = (
        f"; baseline conf {metrics.baseline_confidence * 100:.0f}%"
        if metrics.baseline_confidence is not None
        else ""
    )
    if total_obs == 0:
        if metrics.baseline_bpm is not None:
            return "Baseline only", f"Stage 1 baseline recorded{base_txt.lstrip('; ') or ''}; waiting for Stage 2 recovery."
        return "Not measured", "No clean recovery samples recorded yet."

    clean_pct = (100.0 * metrics.valid_points_count / total_obs) if total_obs > 0 else 0.0
    if not metrics.sufficient_data or clean_pct < 40.0:
        return (
            "Insufficient",
            f"{metrics.valid_points_count} valid / {metrics.excluded_points_count} excluded ({clean_pct:.0f}% clean{base_txt})",
        )

    rec_conf = metrics.mean_recovery_confidence
    if clean_pct >= 70.0 and (rec_conf is None or rec_conf >= 0.70):
        return (
            "Good",
            f"{metrics.valid_points_count} valid / {metrics.excluded_points_count} excluded ({clean_pct:.0f}% clean{base_txt})",
        )
    return (
        "Fair",
        f"{metrics.valid_points_count} valid / {metrics.excluded_points_count} excluded ({clean_pct:.0f}% clean{base_txt})",
    )


def build_recovery_interpretation(
    metrics: ExerciseRecoveryMetrics,
    config: Optional[Dict[str, object]],
    *,
    actual_duration_sec: Optional[float] = None,
) -> Tuple[str, List[str]]:
    """Build cautious, non-diagnostic interpretation of observed recovery metrics & quality."""
    cfg = dict(config or default_exercise_config())
    activity = str(cfg.get("exercise") or "Activity")
    intensity = str(cfg.get("intensity") or "Moderate")
    qual_label, qual_detail = summarize_fitness_signal_quality(metrics)
    dur_phrase = (
        f" over {format_duration_human(actual_duration_sec)}"
        if actual_duration_sec is not None
        else ""
    )

    if not metrics.sufficient_data or metrics.peak_after_bpm is None:
        bullets = [
            f"Recovery signal quality is currently **{qual_label}** ({qual_detail}).",
            "Not enough motion-free, high-confidence post-exercise BPM readings were collected to describe a recovery trend reliably.",
            "For better accuracy after activity, stay seated steadily facing even lighting so camera ROIs lock cleanly.",
            "Observational fitness summary only — not a medical assessment or clinical screening decision.",
        ]
        return "Insufficient data quality to interpret post-exercise recovery", bullets

    bullets: List[str] = []
    if metrics.baseline_bpm is not None and metrics.exercise_delta_bpm is not None:
        bullets.append(
            f"Following {activity} ({intensity} effort{dur_phrase}), observed post-exercise heart rate reached a peak of "
            f"**{metrics.peak_after_bpm:.1f} BPM** at **{metrics.peak_time_sec:.0f} s**, which is "
            f"**{metrics.exercise_delta_bpm:+.1f} BPM** compared with your pre-exercise baseline (**{metrics.baseline_bpm:.1f} BPM**)."
        )
    else:
        bullets.append(
            f"Following {activity} ({intensity} effort{dur_phrase}), observed post-exercise heart rate reached "
            f"**{metrics.peak_after_bpm:.1f} BPM** at **{metrics.peak_time_sec:.0f} s** (no Stage 1 resting baseline was recorded for delta comparison)."
        )

    if metrics.hrr_available and metrics.bpm_at_60s is not None and metrics.hrr_1min_bpm is not None:
        direction_word = "decreased" if metrics.hrr_1min_bpm >= 0.0 else "changed"
        bullets.append(
            f"At approximately one minute (**{metrics.bpm_at_60s_time_sec:.0f} s**), measured heart rate was "
            f"**{metrics.bpm_at_60s:.1f} BPM**, representing an observed 1-minute heart-rate recovery (HRR) of "
            f"**{metrics.hrr_1min_bpm:.1f} BPM** ({direction_word} from peak)."
        )
    else:
        latest_t = metrics.latest_time_sec or 0.0
        bullets.append(
            f"Measured readings extend to **{latest_t:.0f} s** post-exercise; continuous clean readings past "
            "~60 seconds are needed before 1-minute HRR can be calculated without guessing."
        )

    bullets.append(
        f"Data reliability: **{qual_label}** ({qual_detail}). Recovery patterns vary with recent effort, hydration, "
        "temperature, breathing, and baseline conditioning — these values are for personal wellness reflection only and do "
        "not classify cardiac recovery as medically normal or abnormal."
    )
    return f"Observed recovery summary ({qual_label} signal quality)", bullets


def _plot_recovery_series_on_axis(
    ax: plt.Axes,
    metrics: ExerciseRecoveryMetrics,
    samples: Sequence[RecoverySample],
    *,
    baseline_samples: Sequence[RecoverySample] = (),
    dark_theme: bool = True,
    max_connect_gap_sec: float = 5.0,
) -> None:
    """Plot BOTH Green Before-Exercise Baseline & Blue After-Exercise Recovery series cleanly."""
    fg = "#F1F5F9" if dark_theme else "#0F172A"
    muted = "#94A3B8" if dark_theme else "#475569"
    grid_c = "#64748B" if dark_theme else "#CBD5E1"
    rec_c = "#38BDF8" if dark_theme else "#0284C7"   # Blue line: After-exercise recovery
    base_c = "#22C55E" if dark_theme else "#15803D"  # Green line: Before-exercise baseline

    ordered_base = sorted((s for s in baseline_samples if math.isfinite(s.bpm)), key=lambda s: s.elapsed_sec)
    ordered = sorted((s for s in samples if math.isfinite(s.bpm) and s.elapsed_sec >= 0.0), key=lambda s: s.elapsed_sec)

    def _break_gaps(seq: Sequence[RecoverySample]) -> Tuple[List[float], List[float]]:
        ts_out: List[float] = []
        bpms_out: List[float] = []
        for idx_i, item in enumerate(seq):
            if idx_i > 0 and (float(item.elapsed_sec) - float(seq[idx_i - 1].elapsed_sec)) > max_connect_gap_sec:
                ts_out.append(float("nan"))
                bpms_out.append(float("nan"))
            ts_out.append(float(item.elapsed_sec))
            bpms_out.append(float(item.bpm))
        return ts_out, bpms_out

    if ordered_base:
        b_ts, b_bpms = _break_gaps(ordered_base)
        ax.plot(b_ts, b_bpms, color=base_c, linewidth=2.0, alpha=0.92, label="Before Exercise (Baseline)")
        ax.scatter(
            [float(s.elapsed_sec) for s in ordered_base],
            [float(s.bpm) for s in ordered_base],
            color=base_c,
            s=28,
            zorder=4,
        )

    if not ordered:
        if not ordered_base:
            ax.text(
                0.5,
                0.5,
                "Waiting for valid (low-motion, high-confidence)\nbaseline / post-exercise BPM readings...",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=muted,
                fontsize=9.5,
            )
        if metrics.baseline_bpm is not None:
            ax.axhline(
                metrics.baseline_bpm,
                color=base_c,
                linestyle="--",
                linewidth=1.5,
                label=f"Baseline Average ({metrics.baseline_bpm:.1f} BPM)",
            )
        if ordered_base or metrics.baseline_bpm is not None:
            ax.legend(fontsize=8, loc="best")
        ax.set_title("Post-Exercise Heart-Rate Recovery", fontsize=10, color=fg)
        ax.set_xlabel("Time after exercise completion (s)", fontsize=8.5, color=muted)
        ax.set_ylabel("Measured heart rate (BPM)", fontsize=8.5, color=muted)
        ax.tick_params(colors=muted, labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.25, color=grid_c)
        return

    plot_ts, plot_bpms = _break_gaps(ordered)
    ax.plot(plot_ts, plot_bpms, color=rec_c, linewidth=2.1, alpha=0.92, label="After Exercise (Recovery)")
    ax.scatter(
        [float(s.elapsed_sec) for s in ordered],
        [float(s.bpm) for s in ordered],
        color=rec_c,
        s=32,
        zorder=4,
    )

    if ordered_base:
        ax.axvline(0.0, color="#94A3B8", linestyle="-.", linewidth=1.1, alpha=0.7, label="Finish Exercise (0s)")

    if metrics.baseline_bpm is not None:
        ax.axhspan(metrics.baseline_bpm - 2.0, metrics.baseline_bpm + 2.0, color=base_c, alpha=0.10)
        ax.axhline(
            metrics.baseline_bpm,
            color=base_c,
            linestyle="--",
            linewidth=1.5,
            label=f"Baseline Avg ({metrics.baseline_bpm:.1f} BPM)",
        )

    if metrics.peak_after_bpm is not None and metrics.peak_time_sec is not None:
        ax.scatter(
            [metrics.peak_time_sec],
            [metrics.peak_after_bpm],
            color="#EF4444",
            s=80,
            zorder=5,
            label=f"Observed Peak ({metrics.peak_after_bpm:.1f} BPM @ {metrics.peak_time_sec:.0f}s)",
        )

    if metrics.bpm_at_60s is not None and metrics.bpm_at_60s_time_sec is not None:
        ax.scatter(
            [metrics.bpm_at_60s_time_sec],
            [metrics.bpm_at_60s],
            color="#F59E0B",
            s=75,
            zorder=5,
            label=f"~60s Point ({metrics.bpm_at_60s:.1f} BPM)",
        )
        ax.axvline(60.0, color="#F59E0B", linestyle=":", alpha=0.55, linewidth=1.2)

    ax.set_title("Baseline & Post-Exercise Heart-Rate Recovery", fontsize=10, color=fg)
    ax.set_xlabel("Time after exercise completion (s)", fontsize=8.5, color=muted)
    ax.set_ylabel("Measured heart rate (BPM)", fontsize=8.5, color=muted)
    ax.tick_params(colors=muted, labelsize=8)
    ax.grid(True, linestyle="--", alpha=0.25, color=grid_c)
    ax.legend(fontsize=7.6, loc="best")


def build_exercise_recovery_figure(
    metrics: ExerciseRecoveryMetrics,
    samples: Sequence[RecoverySample],
    baseline_samples: Sequence[RecoverySample] = (),
) -> plt.Figure:
    """Plot dark-theme combined Before Baseline (Green) & After Recovery (Blue) BPM curves."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=100)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1220")
    _plot_recovery_series_on_axis(ax, metrics, samples, baseline_samples=baseline_samples, dark_theme=True)
    fig.tight_layout()
    return fig


def build_interactive_recovery_chart_html(
    metrics: ExerciseRecoveryMetrics,
    samples: Sequence[RecoverySample],
    *,
    baseline_samples: Sequence[RecoverySample] = (),
    chart_title: str = "Combined Baseline & Post-Exercise Recovery Chart",
    component_id: str = "pulse_rec_chart",
) -> str:
    """Build a standalone interactive HTML5/SVG medical chart with a real-time draggable vertical cursor.

    Features (zero external CDN or page refresh):
    - Green line: Before-Exercise baseline readings (elapsed_sec < 0)
    - Blue line: After-Exercise recovery readings (elapsed_sec >= 0) with visible gap handling
    - Horizontal Baseline Avg reference line + Finish Exercise (0s) divider + Peak BPM marker
    - Mouse & touch draggable vertical inspection cursor (and click-to-jump)
    - Real-time inspection panel showing Selected Time, Selected BPM, Series, Confidence,
      Peak BPM, Peak Time, Baseline Avg, and Change from Peak
    - Series visibility toggles + Zoom In / Zoom Out / Reset Zoom controls
    """
    base_pts = [
        {
            "t": round(float(s.elapsed_sec if s.elapsed_sec < 0 else -abs(s.elapsed_sec) - 0.1), 2),
            "bpm": round(float(s.bpm), 1),
            "conf": round(float(s.confidence), 3),
            "series": "Baseline",
            "quality": str(getattr(s, "signal_quality_label", "") or ("High" if s.confidence >= 0.70 else "Medium")),
        }
        for s in sorted((x for x in baseline_samples if math.isfinite(x.bpm)), key=lambda x: x.elapsed_sec)
    ]
    rec_pts = [
        {
            "t": round(float(s.elapsed_sec), 2),
            "bpm": round(float(s.bpm), 1),
            "conf": round(float(s.confidence), 3),
            "series": "Recovery",
            "quality": str(getattr(s, "signal_quality_label", "") or ("High" if s.confidence >= 0.70 else "Medium")),
        }
        for s in sorted((x for x in samples if math.isfinite(x.bpm) and x.elapsed_sec >= 0.0), key=lambda x: x.elapsed_sec)
    ]

    # Always detect actual highest recovery point directly from measured dataset
    peak_pt = max(rec_pts, key=lambda p: p["bpm"]) if rec_pts else None
    payload = {
        "title": str(chart_title),
        "baseline": base_pts,
        "recovery": rec_pts,
        "baselineAvg": round(float(metrics.baseline_bpm), 1) if metrics.baseline_bpm is not None and math.isfinite(metrics.baseline_bpm) else None,
        "peakBpm": peak_pt["bpm"] if peak_pt else (round(float(metrics.peak_after_bpm), 1) if metrics.peak_after_bpm is not None else None),
        "peakTime": peak_pt["t"] if peak_pt else (round(float(metrics.peak_time_sec), 1) if metrics.peak_time_sec is not None else None),
        "bpm60s": round(float(metrics.bpm_at_60s), 1) if metrics.bpm_at_60s is not None and math.isfinite(metrics.bpm_at_60s) else None,
        "bpm60sTime": round(float(metrics.bpm_at_60s_time_sec), 1) if metrics.bpm_at_60s_time_sec is not None else None,
        "validCount": int(metrics.valid_points_count),
        "excludedCount": int(metrics.excluded_points_count),
    }
    data_json = json.dumps(payload, ensure_ascii=False)
    cid = "".join(ch for ch in str(component_id) if ch.isalnum() or ch == "_") or "pulse_rec_chart"

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1.0" />
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: transparent; color: #F1F5F9; }}
  .wrap {{
    background: linear-gradient(180deg, #0F172A 0%, #0B1220 100%);
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 12px 14px;
  }}
  .hdr {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    margin-bottom: 10px;
  }}
  .title {{ font-size: 14px; font-weight: 700; color: #F8FAFC; letter-spacing: 0.2px; }}
  .ctrls {{ display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }}
  .btn {{
    background: #1E293B; color: #CBD5E1; border: 1px solid #334155;
    border-radius: 6px; padding: 4px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
    user-select: none;
  }}
  .btn.on-green {{ background: rgba(34,197,94,0.18); border-color: #22C55E; color: #86EFAC; }}
  .btn.on-blue {{ background: rgba(56,189,248,0.18); border-color: #38BDF8; color: #7DD3FC; }}
  .btn.on-ref {{ background: rgba(16,185,129,0.15); border-color: #10B981; color: #A7F3D0; }}
  .btn.on-peak {{ background: rgba(239,68,68,0.18); border-color: #EF4444; color: #FCA5A5; }}
  .inspect {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 6px;
    background: #09101C; border: 1px solid #1E293B; border-radius: 8px; padding: 8px 10px;
    margin-bottom: 10px;
  }}
  .kv .k {{ font-size: 10px; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.4px; }}
  .kv .v {{ font-size: 13px; font-weight: 700; color: #F8FAFC; margin-top: 2px; }}
  .svg-box {{
    position: relative; width: 100%; background: #070D18; border: 1px solid #1E293B;
    border-radius: 8px; overflow: hidden; touch-action: none;
  }}
  svg {{ display: block; width: 100%; height: 295px; cursor: crosshair; }}
  .foot {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-top: 8px; font-size: 11px; color: #94A3B8;
  }}
  .badge {{ padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 600; background: #1E293B; color: #CBD5E1; }}
</style>
</head>
<body>
<div class="wrap" id="{cid}_root">
  <div class="hdr">
    <div class="title" id="{cid}_title"></div>
    <div class="ctrls">
      <button class="btn on-green" id="{cid}_tg_base" type="button">● Before (Green)</button>
      <button class="btn on-blue" id="{cid}_tg_rec" type="button">● After (Blue)</button>
      <button class="btn on-ref" id="{cid}_tg_ref" type="button">-- Baseline Avg</button>
      <button class="btn on-peak" id="{cid}_tg_peak" type="button">◆ Peak Marker</button>
      <button class="btn" id="{cid}_zin" type="button">Zoom +</button>
      <button class="btn" id="{cid}_zout" type="button">Zoom -</button>
      <button class="btn" id="{cid}_zrst" type="button">Reset Zoom</button>
    </div>
  </div>
  <div class="inspect">
    <div class="kv"><div class="k">Selected Time</div><div class="v" id="{cid}_i_time">--</div></div>
    <div class="kv"><div class="k">Selected BPM</div><div class="v" id="{cid}_i_bpm">--</div></div>
    <div class="kv"><div class="k">Series / Quality</div><div class="v" id="{cid}_i_series">--</div></div>
    <div class="kv"><div class="k">Confidence</div><div class="v" id="{cid}_i_conf">--</div></div>
    <div class="kv"><div class="k">Peak BPM</div><div class="v" id="{cid}_i_peak">--</div></div>
    <div class="kv"><div class="k">Baseline Avg</div><div class="v" id="{cid}_i_base">--</div></div>
    <div class="kv"><div class="k">Change From Peak</div><div class="v" id="{cid}_i_chg">--</div></div>
  </div>
  <div class="svg-box" id="{cid}_box">
    <svg id="{cid}_svg" viewBox="0 0 820 310" preserveAspectRatio="none"></svg>
  </div>
  <div class="foot">
    <div>Drag the amber vertical line or click anywhere on the chart to inspect real recorded measurements (no interpolation).</div>
    <div class="badge" id="{cid}_counts"></div>
  </div>
</div>
<script>
(function() {{
  const D = {data_json};
  const cid = {json.dumps(cid)};
  const svg = document.getElementById(cid + "_svg");
  const titleEl = document.getElementById(cid + "_title");
  titleEl.textContent = D.title;
  document.getElementById(cid + "_counts").textContent =
    "Baseline pts: " + D.baseline.length + " | Recovery pts: " + D.recovery.length + " | Excluded: " + D.excludedCount;

  const state = {{
    showBase: true,
    showRec: true,
    showRef: true,
    showPeak: true,
    cursorT: null,
    dragging: false,
    xMin: null,
    xMax: null
  }};

  const W = 820, H = 310;
  const PAD = {{ l: 56, r: 24, t: 22, b: 36 }};
  const PW = W - PAD.l - PAD.r;
  const PH = H - PAD.t - PAD.b;

  function visiblePts() {{
    let pts = [];
    if (state.showBase) pts = pts.concat(D.baseline);
    if (state.showRec) pts = pts.concat(D.recovery);
    pts.sort((a, b) => a.t - b.t);
    return pts;
  }}

  function fullXBounds() {{
    const all = D.baseline.concat(D.recovery);
    if (!all.length) return [-30, 120];
    let mn = Math.min(...all.map(p => p.t), D.baseline.length ? -5 : 0);
    let mx = Math.max(...all.map(p => p.t), 15);
    const span = Math.max(10, mx - mn);
    return [mn - 0.04 * span, mx + 0.04 * span];
  }}

  function resetZoom() {{
    const b = fullXBounds();
    state.xMin = b[0];
    state.xMax = b[1];
  }}
  resetZoom();

  // Default cursor sits at the observed peak or latest measurement
  const initPts = visiblePts();
  if (D.peakTime !== null && D.recovery.length) {{
    state.cursorT = D.peakTime;
  }} else if (initPts.length) {{
    state.cursorT = initPts[initPts.length - 1].t;
  }} else {{
    state.cursorT = 0;
  }}

  function yBounds(pts) {{
    let vals = pts.map(p => p.bpm);
    if (state.showRef && D.baselineAvg !== null) vals.push(D.baselineAvg);
    if (!vals.length) return [45, 155];
    let mn = Math.min(...vals), mx = Math.max(...vals);
    let pad = Math.max(8, (mx - mn) * 0.18);
    return [Math.max(30, Math.floor(mn - pad)), Math.min(220, Math.ceil(mx + pad))];
  }}

  function mapX(t) {{
    return PAD.l + ((t - state.xMin) / Math.max(1e-6, state.xMax - state.xMin)) * PW;
  }}
  function invX(px) {{
    return state.xMin + ((px - PAD.l) / PW) * (state.xMax - state.xMin);
  }}
  function mapY(bpm, yMin, yMax) {{
    return PAD.t + PH - ((bpm - yMin) / Math.max(1e-6, yMax - yMin)) * PH;
  }}

  function nearestPoint(tTarget) {{
    const pts = visiblePts();
    if (!pts.length) return null;
    let best = pts[0], bestD = Math.abs(pts[0].t - tTarget);
    for (let i = 1; i < pts.length; i++) {{
      const d = Math.abs(pts[i].t - tTarget);
      if (d < bestD) {{ best = pts[i]; bestD = d; }}
    }}
    return best;
  }}

  function el(tag, attrs, parent) {{
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs) node.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(node);
    return node;
  }}

  function formatRelTime(t) {{
    if (t < 0) return Math.abs(t).toFixed(1) + "s before exercise";
    if (t === 0) return "0.0s (exercise finish)";
    return t.toFixed(1) + "s after exercise";
  }}

  function render() {{
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const pts = visiblePts();
    const [yMin, yMax] = yBounds(pts);

    // Clip rect for chart plot area
    const defs = el("defs", {{}}, svg);
    const cp = el("clipPath", {{ id: cid + "_clip" }}, defs);
    el("rect", {{ x: PAD.l, y: PAD.t, width: PW, height: PH }}, cp);

    // Y Grid & ticks
    for (let i = 0; i <= 5; i++) {{
      const val = yMin + (i / 5) * (yMax - yMin);
      const y = mapY(val, yMin, yMax);
      el("line", {{ x1: PAD.l, y1: y, x2: PAD.l + PW, y2: y, stroke: "#1E293B", "stroke-dasharray": "3,3" }}, svg);
      const lbl = el("text", {{ x: PAD.l - 8, y: y + 4, "text-anchor": "end", fill: "#94A3B8", "font-size": "10.5" }}, svg);
      lbl.textContent = Math.round(val);
    }}
    // X Grid & ticks
    for (let i = 0; i <= 6; i++) {{
      const tv = state.xMin + (i / 6) * (state.xMax - state.xMin);
      const x = mapX(tv);
      el("line", {{ x1: x, y1: PAD.t, x2: x, y2: PAD.t + PH, stroke: "#1E293B", "stroke-dasharray": "3,3" }}, svg);
      const lbl = el("text", {{ x: x, y: H - 12, "text-anchor": "middle", fill: "#94A3B8", "font-size": "10.5" }}, svg);
      lbl.textContent = Math.round(tv) + "s";
    }}

    // Axis border & labels
    el("rect", {{ x: PAD.l, y: PAD.t, width: PW, height: PH, fill: "none", stroke: "#334155" }}, svg);
    const ylab = el("text", {{ x: 14, y: PAD.t + PH / 2, transform: "rotate(-90 14 " + (PAD.t + PH / 2) + ")", "text-anchor": "middle", fill: "#94A3B8", "font-size": "10.5" }}, svg);
    ylab.textContent = "Heart Rate (BPM)";

    const plotG = el("g", {{ "clip-path": "url(#" + cid + "_clip)" }}, svg);

    // t=0 Exercise completion vertical divider
    if (0 >= state.xMin && 0 <= state.xMax) {{
      const x0 = mapX(0);
      el("line", {{ x1: x0, y1: PAD.t, x2: x0, y2: PAD.t + PH, stroke: "#64748B", "stroke-width": "1.3", "stroke-dasharray": "6,4" }}, plotG);
      const t0lbl = el("text", {{ x: x0 + 4, y: PAD.t + 13, fill: "#CBD5E1", "font-size": "10" }}, plotG);
      t0lbl.textContent = "Finish Exercise (0s)";
    }}

    // Baseline average reference horizontal line
    if (state.showRef && D.baselineAvg !== null) {{
      const yb = mapY(D.baselineAvg, yMin, yMax);
      el("line", {{ x1: PAD.l, y1: yb, x2: PAD.l + PW, y2: yb, stroke: "#22C55E", "stroke-width": "1.5", "stroke-dasharray": "6,4", opacity: "0.85" }}, plotG);
    }}

    function drawSeries(arr, color, gapSec) {{
      if (!arr.length) return;
      for (let i = 1; i < arr.length; i++) {{
        const dt = arr[i].t - arr[i - 1].t;
        const x1 = mapX(arr[i - 1].t), y1 = mapY(arr[i - 1].bpm, yMin, yMax);
        const x2 = mapX(arr[i].t), y2 = mapY(arr[i].bpm, yMin, yMax);
        if (dt <= gapSec) {{
          el("line", {{ x1, y1, x2, y2, stroke: color, "stroke-width": "2.4", opacity: "0.95" }}, plotG);
        }} else {{
          el("line", {{ x1, y1, x2, y2, stroke: color, "stroke-width": "1.2", "stroke-dasharray": "2,5", opacity: "0.45" }}, plotG);
        }}
      }}
      for (const p of arr) {{
        el("circle", {{ cx: mapX(p.t), cy: mapY(p.bpm, yMin, yMax), r: "4", fill: color, stroke: "#070D18", "stroke-width": "1.2" }}, plotG);
      }}
    }}

    if (state.showBase) drawSeries(D.baseline, "#22C55E", 6.0);
    if (state.showRec) drawSeries(D.recovery, "#38BDF8", 6.0);

    // Peak BPM marker
    if (state.showPeak && D.peakBpm !== null && D.peakTime !== null) {{
      const xp = mapX(D.peakTime), yp = mapY(D.peakBpm, yMin, yMax);
      el("polygon", {{
        points: `${{xp}},${{yp - 8}} ${{xp + 7}},${{yp}} ${{xp}},${{yp + 8}} ${{xp - 7}},${{yp}}`,
        fill: "#EF4444", stroke: "#FEE2E2", "stroke-width": "1.4"
      }}, plotG);
    }}

    if (!pts.length) {{
      const emptyTxt = el("text", {{ x: PAD.l + PW / 2, y: PAD.t + PH / 2, "text-anchor": "middle", fill: "#94A3B8", "font-size": "13" }}, svg);
      emptyTxt.textContent = "Waiting for valid baseline / post-exercise readings...";
    }}

    // Draggable vertical cursor & nearest-point highlight
    const cT = Math.max(state.xMin, Math.min(state.xMax, state.cursorT ?? 0));
    const cx = mapX(cT);
    const snap = nearestPoint(cT);

    if (snap) {{
      const sx = mapX(snap.t), sy = mapY(snap.bpm, yMin, yMax);
      const col = snap.series === "Baseline" ? "#22C55E" : "#38BDF8";
      el("circle", {{ cx: sx, cy: sy, r: "9", fill: "none", stroke: "#F59E0B", "stroke-width": "2.2" }}, plotG);
      el("circle", {{ cx: sx, cy: sy, r: "4.5", fill: col, stroke: "#F8FAFC", "stroke-width": "1.5" }}, plotG);
    }}

    el("line", {{ x1: cx, y1: PAD.t, x2: cx, y2: PAD.t + PH, stroke: "#F59E0B", "stroke-width": "2.0" }}, svg);
    el("rect", {{ x: cx - 22, y: PAD.t - 1, width: 44, height: 15, rx: 4, fill: "#F59E0B" }}, svg);
    const pillTxt = el("text", {{ x: cx, y: PAD.t + 10, "text-anchor": "middle", fill: "#0F172A", "font-size": "9.5", "font-weight": "700" }}, svg);
    pillTxt.textContent = (snap ? snap.t.toFixed(0) : cT.toFixed(0)) + "s";

    // Update Inspection Readout Panel (Strictly actual nearest recorded reading!)
    document.getElementById(cid + "_i_peak").textContent =
      (D.peakBpm !== null && D.peakTime !== null) ? (D.peakBpm.toFixed(1) + " BPM @ " + D.peakTime.toFixed(0) + "s") : "--";
    document.getElementById(cid + "_i_base").textContent =
      (D.baselineAvg !== null) ? (D.baselineAvg.toFixed(1) + " BPM") : "--";

    if (snap) {{
      document.getElementById(cid + "_i_time").textContent = formatRelTime(snap.t);
      document.getElementById(cid + "_i_bpm").textContent = snap.bpm.toFixed(1) + " BPM";
      document.getElementById(cid + "_i_series").textContent = snap.series + " (" + snap.quality + ")";
      document.getElementById(cid + "_i_conf").textContent = Math.round(snap.conf * 100) + "%";
      document.getElementById(cid + "_i_chg").textContent =
        (D.peakBpm !== null) ? ((snap.bpm - D.peakBpm >= 0 ? "+" : "") + (snap.bpm - D.peakBpm).toFixed(1) + " BPM") : "--";
    }} else {{
      document.getElementById(cid + "_i_time").textContent = formatRelTime(cT);
      document.getElementById(cid + "_i_bpm").textContent = "--";
      document.getElementById(cid + "_i_series").textContent = "No point";
      document.getElementById(cid + "_i_conf").textContent = "--";
      document.getElementById(cid + "_i_chg").textContent = "--";
    }}
  }}

  function setCursorFromClientX(clientX) {{
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / Math.max(1, rect.width)) * W;
    const clampedPx = Math.max(PAD.l, Math.min(PAD.l + PW, px));
    state.cursorT = invX(clampedPx);
    render();
  }}

  svg.addEventListener("pointerdown", (e) => {{
    state.dragging = true;
    if (svg.setPointerCapture) {{ try {{ svg.setPointerCapture(e.pointerId); }} catch (_e) {{}} }}
    setCursorFromClientX(e.clientX);
  }});
  svg.addEventListener("pointermove", (e) => {{
    if (!state.dragging) return;
    setCursorFromClientX(e.clientX);
  }});
  window.addEventListener("pointerup", () => {{ state.dragging = false; }});

  function zoomBy(factor) {{
    const span = state.xMax - state.xMin;
    const center = state.cursorT !== null ? state.cursorT : 0.5 * (state.xMin + state.xMax);
    const newSpan = Math.max(8, Math.min(600, span * factor));
    const ratio = (center - state.xMin) / Math.max(1e-6, span);
    state.xMin = center - ratio * newSpan;
    state.xMax = state.xMin + newSpan;
    render();
  }}

  svg.addEventListener("wheel", (e) => {{
    e.preventDefault();
    zoomBy(e.deltaY > 0 ? 1.2 : 0.82);
  }}, {{ passive: false }});

  function bindToggle(btnId, key, cls) {{
    const b = document.getElementById(cid + btnId);
    b.addEventListener("click", () => {{
      state[key] = !state[key];
      b.className = state[key] ? ("btn " + cls) : "btn";
      render();
    }});
  }}
  bindToggle("_tg_base", "showBase", "on-green");
  bindToggle("_tg_rec", "showRec", "on-blue");
  bindToggle("_tg_ref", "showRef", "on-ref");
  bindToggle("_tg_peak", "showPeak", "on-peak");

  document.getElementById(cid + "_zin").addEventListener("click", () => zoomBy(0.75));
  document.getElementById(cid + "_zout").addEventListener("click", () => zoomBy(1.33));
  document.getElementById(cid + "_zrst").addEventListener("click", () => {{ resetZoom(); render(); }});

  render();
}})();
</script>
</body>
</html>"""


def build_fitness_summary_csv_text(
    *,
    metrics: ExerciseRecoveryMetrics,
    samples: Sequence[RecoverySample],
    config: Optional[Dict[str, object]],
    actual_duration_sec: Optional[float] = None,
    date_str: Optional[str] = None,
    baseline_samples: Sequence[RecoverySample] = (),
) -> str:
    """Serialize Fitness / Wellness session summary and valid baseline/recovery samples to CSV."""
    cfg = dict(config or default_exercise_config())
    stamp = date_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    qual_label, qual_detail = summarize_fitness_signal_quality(metrics)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["field", "value"])
    writer.writerow(["date_time", stamp])
    writer.writerow(["disclaimer", "Observational wellness screening summary only; not a medical diagnosis."])
    writer.writerow(["exercise_category", str(cfg.get("category", ""))])
    writer.writerow(["exercise_type", str(cfg.get("exercise", ""))])
    writer.writerow(["planned_duration_min", str(cfg.get("duration_min", ""))])
    writer.writerow(["actual_duration", format_duration_human(actual_duration_sec)])
    writer.writerow(["perceived_intensity", str(cfg.get("intensity", ""))])
    writer.writerow(["baseline_bpm", f"{metrics.baseline_bpm:.1f}" if metrics.baseline_bpm is not None else "N/A"])
    writer.writerow(
        [
            "baseline_confidence",
            f"{metrics.baseline_confidence * 100:.0f}%" if metrics.baseline_confidence is not None else "N/A",
        ]
    )
    writer.writerow(["peak_bpm", f"{metrics.peak_after_bpm:.1f}" if metrics.peak_after_bpm is not None else "N/A"])
    writer.writerow(["peak_time_after_exercise_sec", f"{metrics.peak_time_sec:.1f}" if metrics.peak_time_sec is not None else "N/A"])
    writer.writerow(["bpm_at_60s", f"{metrics.bpm_at_60s:.1f}" if metrics.bpm_at_60s is not None else "N/A"])
    writer.writerow(["one_min_hrr_bpm", f"{metrics.hrr_1min_bpm:.1f}" if metrics.hrr_1min_bpm is not None else "N/A"])
    writer.writerow(["signal_quality", f"{qual_label} ({qual_detail})"])
    writer.writerow(["valid_recovery_samples", str(metrics.valid_points_count)])
    writer.writerow(["excluded_recovery_samples", str(metrics.excluded_points_count)])
    writer.writerow([])
    writer.writerow(["series", "time_after_exercise_sec", "measured_bpm", "confidence"])
    for s in sorted((x for x in baseline_samples if math.isfinite(x.bpm)), key=lambda x: x.elapsed_sec):
        writer.writerow(["baseline", f"{s.elapsed_sec:.1f}", f"{s.bpm:.1f}", f"{s.confidence:.2f}"])
    for s in sorted((x for x in samples if math.isfinite(x.bpm)), key=lambda x: x.elapsed_sec):
        writer.writerow(["recovery", f"{s.elapsed_sec:.1f}", f"{s.bpm:.1f}", f"{s.confidence:.2f}"])
    return buf.getvalue()


def build_fitness_summary_pdf_bytes(
    *,
    metrics: ExerciseRecoveryMetrics,
    samples: Sequence[RecoverySample],
    config: Optional[Dict[str, object]],
    actual_duration_sec: Optional[float] = None,
    date_str: Optional[str] = None,
    baseline_samples: Sequence[RecoverySample] = (),
) -> bytes:
    """Render downloadable one-page vector PDF session summary with embedded recovery graph."""
    cfg = dict(config or default_exercise_config())
    stamp = date_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    qual_label, qual_detail = summarize_fitness_signal_quality(metrics)
    interp_title, interp_bullets = build_recovery_interpretation(
        metrics, cfg, actual_duration_sec=actual_duration_sec
    )

    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
    ax.axis("off")

    ax.text(0.0, 0.97, "PULSE — Fitness & Exercise Recovery Session Summary", fontsize=15.5, fontweight="bold", color="#0F172A")
    ax.text(
        0.0,
        0.942,
        "Observational wellness report only. Not a medical diagnosis or clinical stress test.",
        fontsize=9.5,
        fontweight="bold",
        color="#B45309",
    )
    ax.axhline(y=0.925, xmin=0.0, xmax=1.0, color="#CBD5E1", linewidth=1.2)

    base_txt = f"{metrics.baseline_bpm:.1f} BPM" if metrics.baseline_bpm is not None else "Not recorded"
    peak_txt = (
        f"{metrics.peak_after_bpm:.1f} BPM (@ {metrics.peak_time_sec:.0f}s)"
        if metrics.peak_after_bpm is not None and metrics.peak_time_sec is not None
        else "Insufficient valid data"
    )
    bpm60_txt = (
        f"{metrics.bpm_at_60s:.1f} BPM (@ {metrics.bpm_at_60s_time_sec:.0f}s)"
        if metrics.bpm_at_60s is not None and metrics.bpm_at_60s_time_sec is not None
        else "Unavailable (<50–60s window)"
    )
    hrr_txt = f"{metrics.hrr_1min_bpm:.1f} BPM drop" if metrics.hrr_1min_bpm is not None else "Unavailable"

    rows = [
        ("Date & Time:", stamp),
        ("Exercise Type:", f"{cfg.get('exercise', '')} ({cfg.get('category', '')})"),
        ("Planned / Actual Duration:", f"{cfg.get('duration_min', '')} min planned  |  Actual: {format_duration_human(actual_duration_sec)}"),
        ("Perceived Intensity:", str(cfg.get("intensity", ""))),
        ("Baseline BPM:", base_txt),
        ("Observed Peak BPM:", peak_txt),
        ("BPM at ~1 Minute:", bpm60_txt),
        ("1-Minute HRR (Peak - 60s):", hrr_txt),
        ("Signal Quality:", f"{qual_label} — {qual_detail}"),
    ]
    y = 0.885
    for k, v in rows:
        ax.text(0.01, y, k, fontsize=10.5, fontweight="bold", color="#334155")
        ax.text(0.36, y, v, fontsize=10.5, color="#0F172A")
        y -= 0.036

    # Embedded Recovery Graph
    sub_ax = fig.add_axes([0.11, 0.25, 0.80, 0.28])
    _plot_recovery_series_on_axis(sub_ax, metrics, samples, baseline_samples=baseline_samples, dark_theme=False)

    # Cautious interpretation section
    ax.text(0.0, 0.19, f"Recovery Interpretation — {interp_title}", fontsize=10.5, fontweight="bold", color="#0F172A")
    iy = 0.165
    for bullet in interp_bullets[:3]:
        clean_b = bullet.replace("**", "")
        if len(clean_b) > 110:
            split_at = clean_b.rfind(" ", 0, 108)
            split_at = split_at if split_at > 40 else 108
            ax.text(0.01, iy, f"- {clean_b[:split_at]}", fontsize=8.4, color="#334155")
            iy -= 0.021
            ax.text(0.03, iy, clean_b[split_at:].strip(), fontsize=8.4, color="#334155")
            iy -= 0.024
        else:
            ax.text(0.01, iy, f"- {clean_b}", fontsize=8.4, color="#334155")
            iy -= 0.025

    ax.text(
        0.0,
        0.01,
        "Generated from unenhanced camera skin ROI photoplethysmography (GREEN/CHROM/POS). No fabricated BPM points.",
        fontsize=8.0,
        color="#64748B",
    )
    out = io.BytesIO()
    fig.savefig(out, format="pdf")
    plt.close(fig)
    return out.getvalue()


# ---------------------------------------------------------------------------
# Step 4: Exercise Recovery Session History storage, filtering, compare & trends
# ---------------------------------------------------------------------------


def default_fitness_history_path(repo_root: Path) -> Path:
    """Return local JSON path where completed Exercise Recovery sessions are stored."""
    return repo_root / "sessions" / "fitness_sessions.json"


def _clean_optional_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def generate_fitness_session_id(existing_ids: Sequence[str] = (), *, now_dt: Optional[datetime] = None) -> str:
    """Generate a unique FIT-YYYYMMDD-HHMMSS-XXXX session identifier."""
    stamp = (now_dt or datetime.now()).strftime("%Y%m%d-%H%M%S")
    existing = set(existing_ids)
    for _ in range(25):
        candidate = f"FIT-{stamp}-{uuid.uuid4().hex[:4].upper()}"
        if candidate not in existing:
            return candidate
    return f"FIT-{stamp}-{uuid.uuid4().hex[:8].upper()}"


def load_fitness_sessions(history_path: Path) -> List[Dict[str, Any]]:
    """Load saved Exercise Recovery session records safely without modifying prior entries."""
    if not history_path.exists():
        return []
    try:
        raw = history_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if not isinstance(data, list):
            return []
        return [dict(item) for item in data if isinstance(item, dict)]
    except (OSError, json.JSONDecodeError):
        return []


def _serialize_sample_list(samples: Sequence[RecoverySample], *, default_series: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for s in sorted((x for x in samples if math.isfinite(x.bpm)), key=lambda x: x.elapsed_sec):
        rows.append(
            {
                "elapsed_sec": round(float(s.elapsed_sec), 1),
                "bpm": round(float(s.bpm), 2),
                "confidence": round(float(s.confidence), 3),
                "timestamp_epoch": round(float(getattr(s, "timestamp_epoch", 0.0)), 3),
                "series": str(getattr(s, "series", default_series) or default_series),
                "signal_quality": str(getattr(s, "signal_quality_label", "") or ""),
                "face_stability": getattr(s, "face_stability", None),
                "motion_score": getattr(s, "motion_score", None),
                "window_duration_s": round(float(getattr(s, "window_duration_s", 10.0)), 1),
            }
        )
    return rows


def create_fitness_session_record(
    *,
    metrics: ExerciseRecoveryMetrics,
    samples: Sequence[RecoverySample],
    config: Optional[Dict[str, object]],
    actual_duration_sec: Optional[float] = None,
    date_dt: Optional[datetime] = None,
    session_id: Optional[str] = None,
    existing_ids: Sequence[str] = (),
    baseline_samples: Sequence[RecoverySample] = (),
    camera_source_type: str = "",
    exercise_completed_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a structured Exercise Recovery history record strictly from actual measured data."""
    cfg = dict(config or default_exercise_config())
    dt = date_dt or datetime.now()
    date_time_str = dt.strftime("%Y-%m-%d %H:%M:%S")
    date_only_str = dt.strftime("%Y-%m-%d")

    qual_label, qual_detail = summarize_fitness_signal_quality(metrics)
    conf_vals = [float(s.confidence) for s in samples if math.isfinite(s.confidence)]
    mean_conf: Optional[float]
    if conf_vals:
        mean_conf = float(np.mean(conf_vals))
    elif metrics.baseline_confidence is not None:
        mean_conf = float(metrics.baseline_confidence)
    else:
        mean_conf = None

    clean_samples = _serialize_sample_list(samples, default_series="recovery")
    clean_base_samples = _serialize_sample_list(baseline_samples, default_series="baseline")

    sid = session_id or generate_fitness_session_id(existing_ids, now_dt=dt)
    clean_actual_dur = (
        round(float(actual_duration_sec), 1)
        if actual_duration_sec is not None and math.isfinite(actual_duration_sec) and actual_duration_sec >= 0.0
        else None
    )

    return {
        "session_id": sid,
        "date_time": date_time_str,
        "date": date_only_str,
        "camera_source_type": str(camera_source_type or ""),
        "exercise_category": str(cfg.get("category") or ""),
        "exercise_name": str(cfg.get("exercise") or ""),
        "planned_duration_min": int(cfg.get("duration_min") or 20),
        "actual_duration_sec": clean_actual_dur,
        "actual_duration_display": format_duration_human(clean_actual_dur),
        "exercise_completed_epoch": round(float(exercise_completed_epoch), 3) if exercise_completed_epoch is not None else None,
        "perceived_intensity": str(cfg.get("intensity") or "Moderate"),
        "baseline_bpm": round(float(metrics.baseline_bpm), 1) if metrics.baseline_bpm is not None and math.isfinite(metrics.baseline_bpm) else None,
        "baseline_samples": clean_base_samples,
        "peak_bpm": round(float(metrics.peak_after_bpm), 1) if metrics.peak_after_bpm is not None and math.isfinite(metrics.peak_after_bpm) else None,
        "peak_time_sec": round(float(metrics.peak_time_sec), 1) if metrics.peak_time_sec is not None else None,
        "latest_bpm": round(float(metrics.latest_after_bpm), 1) if metrics.latest_after_bpm is not None and math.isfinite(metrics.latest_after_bpm) else None,
        "one_minute_bpm": round(float(metrics.bpm_at_60s), 1) if metrics.bpm_at_60s is not None and math.isfinite(metrics.bpm_at_60s) else None,
        "bpm_at_60s_time_sec": round(float(metrics.bpm_at_60s_time_sec), 1) if metrics.bpm_at_60s_time_sec is not None else None,
        "one_minute_hrr": round(float(metrics.hrr_1min_bpm), 1) if metrics.hrr_1min_bpm is not None and math.isfinite(metrics.hrr_1min_bpm) else None,
        "signal_confidence": round(mean_conf, 3) if mean_conf is not None and math.isfinite(mean_conf) else None,
        "signal_confidence_level": metrics.baseline_confidence_level or ("High" if (mean_conf or 0.0) >= 0.70 else ("Medium" if (mean_conf or 0.0) >= 0.45 else "")),
        "measurement_quality": qual_label,
        "measurement_quality_detail": qual_detail,
        "valid_points_count": int(metrics.valid_points_count),
        "excluded_points_count": int(metrics.excluded_points_count),
        "excluded_low_confidence": int(metrics.excluded_low_confidence),
        "excluded_motion": int(metrics.excluded_motion),
        "recovery_samples": clean_samples,
    }


def append_fitness_session(history_path: Path, record: Dict[str, Any]) -> Dict[str, Any]:
    """Append a completed Exercise Recovery session safely without overwriting prior records."""
    existing = load_fitness_sessions(history_path)
    existing_ids = {str(r.get("session_id", "")) for r in existing}
    to_save = dict(record)
    if not to_save.get("session_id") or str(to_save["session_id"]) in existing_ids:
        to_save["session_id"] = generate_fitness_session_id(list(existing_ids))

    existing.append(to_save)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = history_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(history_path)
    return to_save


def filter_fitness_sessions(
    sessions: Sequence[Dict[str, Any]],
    *,
    category: str = "All",
    exercise_name: str = "All",
    date_str: str = "All",
) -> List[Dict[str, Any]]:
    """Filter Exercise Recovery records by exercise category, exercise name, and date."""
    out: List[Dict[str, Any]] = []
    for s in sessions:
        if category not in ("All", "All Categories", "") and str(s.get("exercise_category", "")) != category:
            continue
        if exercise_name not in ("All", "All Exercises", "") and str(s.get("exercise_name", "")) != exercise_name:
            continue
        rec_date = str(s.get("date") or str(s.get("date_time", ""))[:10])
        if date_str not in ("All", "All Dates", "") and rec_date != date_str:
            continue
        out.append(dict(s))
    return out


def format_opt_bpm(val: Any) -> str:
    """Safely format an optional BPM or HRR float without turning missing values into 0."""
    num = _clean_optional_float(val)
    return f"{num:.1f} BPM" if num is not None else "N/A"


def format_fitness_history_entry_line(record: Dict[str, Any]) -> str:
    """Format compact single-line summary strictly from actual recorded data."""
    ex_name = str(record.get("exercise_name") or "Activity")
    planned = int(record.get("planned_duration_min") or 0)
    dur_str = f"{planned} minutes" if planned > 0 else "N/A"
    act_disp = str(record.get("actual_duration_display") or "")
    if act_disp and act_disp != "Not timed":
        dur_str = f"{dur_str} (actual: {act_disp})"
    base_str = format_opt_bpm(record.get("baseline_bpm"))
    peak_str = format_opt_bpm(record.get("peak_bpm"))
    hrr_str = format_opt_bpm(record.get("one_minute_hrr"))
    return f"{ex_name} | {dur_str} | Baseline: {base_str} | Peak: {peak_str} | 1-minute HRR: {hrr_str}"


def compare_same_activity_sessions(
    sessions: Sequence[Dict[str, Any]],
    exercise_name: str,
) -> Dict[str, Any]:
    """Compare chronological sessions for the same exercise activity safely."""
    matching = [
        dict(s)
        for s in sessions
        if str(s.get("exercise_name", "")).strip() == exercise_name.strip()
    ]
    matching.sort(key=lambda r: str(r.get("date_time", "")))

    baselines = [_clean_optional_float(r.get("baseline_bpm")) for r in matching]
    valid_base = [b for b in baselines if b is not None]
    peaks = [_clean_optional_float(r.get("peak_bpm")) for r in matching]
    valid_peaks = [p for p in peaks if p is not None]
    hrrs = [_clean_optional_float(r.get("one_minute_hrr")) for r in matching]
    valid_hrrs = [h for h in hrrs if h is not None]

    base_change = (valid_base[-1] - valid_base[0]) if len(valid_base) >= 2 else None
    hrr_change = (valid_hrrs[-1] - valid_hrrs[0]) if len(valid_hrrs) >= 2 else None

    rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(matching):
        b = _clean_optional_float(r.get("baseline_bpm"))
        h = _clean_optional_float(r.get("one_minute_hrr"))
        prev_b = _clean_optional_float(matching[idx - 1].get("baseline_bpm")) if idx > 0 else None
        prev_h = _clean_optional_float(matching[idx - 1].get("one_minute_hrr")) if idx > 0 else None
        rows.append(
            {
                "Session ID": str(r.get("session_id", "")),
                "Date & Time": str(r.get("date_time", "")),
                "Planned (min)": r.get("planned_duration_min", ""),
                "Actual Duration": str(r.get("actual_duration_display") or "Not timed"),
                "Intensity": str(r.get("perceived_intensity", "")),
                "Baseline BPM": format_opt_bpm(b),
                "Peak BPM": format_opt_bpm(r.get("peak_bpm")),
                "~1-Min BPM": format_opt_bpm(r.get("one_minute_bpm")),
                "1-Min HRR": format_opt_bpm(h),
                "Baseline vs Prev": f"{b - prev_b:+.1f} BPM" if (b is not None and prev_b is not None) else "--",
                "HRR vs Prev": f"{h - prev_h:+.1f} BPM" if (h is not None and prev_h is not None) else "--",
                "Quality": str(r.get("measurement_quality", "")),
            }
        )

    return {
        "exercise_name": exercise_name,
        "session_count": len(matching),
        "rows": rows,
        "mean_baseline_bpm": float(np.mean(valid_base)) if valid_base else None,
        "mean_peak_bpm": float(np.mean(valid_peaks)) if valid_peaks else None,
        "mean_hrr_1min": float(np.mean(valid_hrrs)) if valid_hrrs else None,
        "baseline_change_first_to_latest": base_change,
        "hrr_change_first_to_latest": hrr_change,
    }


def build_fitness_history_trends_figure(sessions: Sequence[Dict[str, Any]]) -> plt.Figure:
    """Plot Baseline BPM, Observed Peak BPM, and 1-Min HRR trends across stored sessions."""
    ordered = sorted((dict(s) for s in sessions), key=lambda r: str(r.get("date_time", "")))
    fig, (ax_bpm, ax_hrr) = plt.subplots(1, 2, figsize=(9.2, 3.2), dpi=100)
    fig.patch.set_facecolor("#0F172A")
    for ax in (ax_bpm, ax_hrr):
        ax.set_facecolor("#0B1220")
        ax.tick_params(colors="#94A3B8", labelsize=7.5)
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748B")

    if not ordered:
        for ax, title in (
            (ax_bpm, "Baseline & Peak BPM Trend"),
            (ax_hrr, "1-Minute HRR Trend"),
        ):
            ax.text(0.5, 0.5, "No completed sessions matching filter.", ha="center", va="center", transform=ax.transAxes, color="#94A3B8", fontsize=9)
            ax.set_title(title, fontsize=9.5, color="#F1F5F9")
        fig.tight_layout()
        return fig

    labels = [f"#{i + 1}\n{str(s.get('date', str(s.get('date_time', ''))[:10]))[5:]}" for i, s in enumerate(ordered)]
    xs = list(range(len(ordered)))

    base_pts = [(i, _clean_optional_float(s.get("baseline_bpm"))) for i, s in enumerate(ordered)]
    peak_pts = [(i, _clean_optional_float(s.get("peak_bpm"))) for i, s in enumerate(ordered)]
    hrr_pts = [(i, _clean_optional_float(s.get("one_minute_hrr"))) for i, s in enumerate(ordered)]

    vb = [(i, v) for i, v in base_pts if v is not None]
    vp = [(i, v) for i, v in peak_pts if v is not None]
    vh = [(i, v) for i, v in hrr_pts if v is not None]

    if vb:
        ax_bpm.plot([i for i, _ in vb], [v for _, v in vb], marker="o", color="#22C55E", linewidth=1.8, label="Baseline BPM")
    if vp:
        ax_bpm.plot([i for i, _ in vp], [v for _, v in vp], marker="s", color="#F59E0B", linewidth=1.8, label="Observed Peak BPM")
    if not vb and not vp:
        ax_bpm.text(0.5, 0.5, "No valid Baseline/Peak BPM readings.", ha="center", va="center", transform=ax_bpm.transAxes, color="#94A3B8", fontsize=8.5)
    else:
        ax_bpm.legend(fontsize=7.5, loc="best")
    ax_bpm.set_title("Baseline & Peak BPM Trend", fontsize=9.5, color="#F1F5F9")
    ax_bpm.set_ylabel("BPM", fontsize=8, color="#94A3B8")
    ax_bpm.set_xticks(xs)
    ax_bpm.set_xticklabels(labels, fontsize=7)

    if vh:
        ax_hrr.plot([i for i, _ in vh], [v for _, v in vh], marker="D", color="#38BDF8", linewidth=1.8, label="1-Min HRR (BPM)")
        ax_hrr.legend(fontsize=7.5, loc="best")
    else:
        ax_hrr.text(0.5, 0.5, "No valid 1-Min HRR readings yet\n(need valid ~60s post-exercise data).", ha="center", va="center", transform=ax_hrr.transAxes, color="#94A3B8", fontsize=8.5)
    ax_hrr.set_title("1-Minute Heart-Rate Recovery Trend", fontsize=9.5, color="#F1F5F9")
    ax_hrr.set_ylabel("HRR Drop (BPM)", fontsize=8, color="#94A3B8")
    ax_hrr.set_xticks(xs)
    ax_hrr.set_xticklabels(labels, fontsize=7)

    fig.tight_layout()
    return fig


def _deserialize_sample_list(raw_list: Any, *, default_series: str) -> List[RecoverySample]:
    samples: List[RecoverySample] = []
    for item in raw_list or []:
        if not isinstance(item, dict):
            continue
        t = _clean_optional_float(item.get("elapsed_sec"))
        b = _clean_optional_float(item.get("bpm"))
        c = _clean_optional_float(item.get("confidence"))
        if t is not None and b is not None:
            samples.append(
                RecoverySample(
                    elapsed_sec=t,
                    bpm=b,
                    confidence=c if c is not None else 0.0,
                    timestamp_epoch=_clean_optional_float(item.get("timestamp_epoch")) or 0.0,
                    series=str(item.get("series") or default_series),
                    signal_quality_label=str(item.get("signal_quality") or ""),
                    face_stability=_clean_optional_float(item.get("face_stability")),
                    motion_score=_clean_optional_float(item.get("motion_score")),
                    window_duration_s=_clean_optional_float(item.get("window_duration_s")) or 10.0,
                )
            )
    return samples


def baseline_samples_from_history_record(record: Dict[str, Any]) -> List[RecoverySample]:
    """Rehydrate stored Stage 1 Before-Exercise baseline samples from a saved session record."""
    return _deserialize_sample_list(record.get("baseline_samples"), default_series="baseline")


def metrics_and_samples_from_history_record(record: Dict[str, Any]) -> Tuple[ExerciseRecoveryMetrics, List[RecoverySample], Dict[str, object]]:
    """Rehydrate ExerciseRecoveryMetrics, RecoverySample list, and config from stored session record."""
    samples = _deserialize_sample_list(record.get("recovery_samples"), default_series="recovery")
    base_samples = baseline_samples_from_history_record(record)

    metrics = compute_exercise_recovery_metrics(
        baseline_bpm=_clean_optional_float(record.get("baseline_bpm")),
        baseline_confidence=_clean_optional_float(record.get("signal_confidence")),
        baseline_confidence_level=str(record.get("signal_confidence_level") or ""),
        baseline_timestamp=str(record.get("date_time") or ""),
        samples=samples,
        baseline_samples=base_samples,
        excluded_low_confidence=int(record.get("excluded_low_confidence") or 0),
        excluded_motion=int(record.get("excluded_motion") or 0),
    )
    cfg = build_exercise_config(
        category=str(record.get("exercise_category") or "MODERATE CARDIO"),
        selected_exercise=str(record.get("exercise_name") or ""),
        custom_activity=str(record.get("exercise_name") or ""),
        duration_min=int(record.get("planned_duration_min") or 20),
        intensity=str(record.get("perceived_intensity") or "Moderate"),
    )
    return metrics, samples, cfg


def fitness_history_to_csv_text(sessions: Sequence[Dict[str, Any]]) -> str:
    """Export filtered Fitness / Wellness session records to downloadable CSV."""
    cols = (
        "session_id",
        "date_time",
        "exercise_category",
        "exercise_name",
        "planned_duration_min",
        "actual_duration_display",
        "perceived_intensity",
        "baseline_bpm",
        "peak_bpm",
        "one_minute_bpm",
        "one_minute_hrr",
        "signal_confidence",
        "measurement_quality",
        "valid_points_count",
        "excluded_points_count",
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for s in sessions:
        writer.writerow({k: ("" if s.get(k) is None else s.get(k)) for k in cols})
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Step 5: Guided Breathing Pacer & Resting Baseline Sub-Modes
# ---------------------------------------------------------------------------

MIN_RESTING_BASELINE_CONFIDENCE = 0.45
MIN_RESTING_CLEAN_SECONDS = 10.0
MIN_SEVEN_DAY_TREND_DAYS = 3
USUAL_RESTING_BAND_MIN_BPM = 4.0
USUAL_RESTING_BAND_MAX_BPM = 8.0


def build_breathing_pacer_html(
    *,
    inhale_sec: float = 5.5,
    exhale_sec: float = 5.5,
    state: str = "idle",         # "idle" | "running" | "paused"
    accumulated_sec: float = 0.0,
) -> str:
    """Build responsive dark-theme HTML/CSS/JS animated breathing pacer (default 5.5s in / 5.5s out)."""
    in_s = max(2.0, min(12.0, float(inhale_sec)))
    ex_s = max(2.0, min(12.0, float(exhale_sec)))
    acc_s = max(0.0, float(accumulated_sec))
    safe_state = json.dumps(state if state in ("idle", "running", "paused") else "idle")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: transparent;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      color: #F8FAFC;
    }}
    .pacer-card {{
      background: radial-gradient(circle at 50% 42%, rgba(30, 58, 138, 0.35) 0%, #0F172A 72%);
      border: 1px solid rgba(148, 163, 184, 0.22);
      border-radius: 18px;
      padding: 22px 16px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      min-height: 390px;
    }}
    .stage-wrap {{
      position: relative;
      width: min(250px, 66vw);
      height: min(250px, 66vw);
      display: flex;
      align-items: center;
      justify-content: center;
      margin: 8px 0 14px 0;
    }}
    .outer-guide {{
      position: absolute;
      inset: 0;
      border-radius: 50%;
      border: 2px dashed rgba(56, 189, 248, 0.32);
    }}
    .breath-orb {{
      width: 100%;
      height: 100%;
      border-radius: 50%;
      background: radial-gradient(circle at 35% 30%, rgba(56, 189, 248, 0.85), rgba(14, 116, 144, 0.55) 60%, rgba(15, 23, 42, 0.9) 100%);
      box-shadow: 0 0 38px rgba(56, 189, 248, 0.32), inset 0 0 24px rgba(255, 255, 255, 0.22);
      transform: scale(0.50);
      will-change: transform, filter;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .phase-overlay {{
      position: relative;
      z-index: 2;
      text-align: center;
      pointer-events: none;
    }}
    .phase-label {{
      font-size: clamp(1.25rem, 3vw, 1.6rem);
      font-weight: 800;
      letter-spacing: 0.04em;
      color: #F8FAFC;
      text-shadow: 0 2px 10px rgba(0, 0, 0, 0.55);
    }}
    .phase-countdown {{
      font-size: clamp(1.5rem, 3.6vw, 2.0rem);
      font-weight: 900;
      color: #E0F2FE;
      margin-top: 2px;
      text-shadow: 0 2px 10px rgba(0, 0, 0, 0.55);
    }}
    .stats-row {{
      display: flex;
      gap: 20px;
      flex-wrap: wrap;
      justify-content: center;
      font-size: 0.92rem;
      color: #CBD5E1;
      margin-top: 4px;
    }}
    .stats-row b {{
      color: #38BDF8;
    }}
  </style>
</head>
<body>
  <div class="pacer-card">
    <div class="stage-wrap">
      <div class="outer-guide"></div>
      <div id="orb" class="breath-orb"></div>
      <div class="phase-overlay">
        <div id="phaseLabel" class="phase-label">READY</div>
        <div id="phaseCountdown" class="phase-countdown">{in_s:.1f}s</div>
      </div>
    </div>
    <div class="stats-row">
      <span>Inhale: <b>{in_s:.1f}s</b></span>
      <span>Exhale: <b>{ex_s:.1f}s</b></span>
      <span>Cycles completed: <b id="cycleCount">0</b></span>
      <span>Elapsed: <b id="elapsedText">0.0s</b></span>
    </div>
  </div>

  <script>
    (function () {{
      var inhaleSec = {in_s:.3f};
      var exhaleSec = {ex_s:.3f};
      var state = {safe_state};
      var accSec = {acc_s:.3f};
      var startPerf = performance.now();

      var orb = document.getElementById("orb");
      var phaseLabel = document.getElementById("phaseLabel");
      var phaseCountdown = document.getElementById("phaseCountdown");
      var cycleCount = document.getElementById("cycleCount");
      var elapsedText = document.getElementById("elapsedText");

      function renderAt(totalSec) {{
        var cycleDur = inhaleSec + exhaleSec;
        var cycles = Math.floor(totalSec / cycleDur);
        var inCycle = totalSec % cycleDur;

        var scale = 0.50;
        if (state === "idle" && totalSec <= 0.001) {{
          phaseLabel.textContent = "READY";
          phaseCountdown.textContent = inhaleSec.toFixed(1) + "s";
          orb.style.transform = "scale(0.50)";
          orb.style.filter = "hue-rotate(0deg)";
        }} else if (inCycle < inhaleSec) {{
          var pIn = inCycle / inhaleSec;
          var smoothIn = 0.5 * (1.0 - Math.cos(Math.PI * pIn));
          scale = 0.50 + 0.50 * smoothIn;
          phaseLabel.textContent = state === "paused" ? "PAUSED (INHALE)" : "INHALE";
          phaseCountdown.textContent = Math.max(0, inhaleSec - inCycle).toFixed(1) + "s";
          orb.style.transform = "scale(" + scale.toFixed(4) + ")";
          orb.style.filter = "hue-rotate(0deg)";
        }} else {{
          var exElapsed = inCycle - inhaleSec;
          var pEx = exElapsed / exhaleSec;
          var smoothEx = 0.5 * (1.0 - Math.cos(Math.PI * pEx));
          scale = 1.0 - 0.50 * smoothEx;
          phaseLabel.textContent = state === "paused" ? "PAUSED (EXHALE)" : "EXHALE";
          phaseCountdown.textContent = Math.max(0, exhaleSec - exElapsed).toFixed(1) + "s";
          orb.style.transform = "scale(" + scale.toFixed(4) + ")";
          orb.style.filter = "hue-rotate(-25deg)";
        }}

        cycleCount.textContent = String(cycles);
        elapsedText.textContent = totalSec.toFixed(1) + "s";
      }}

      function tick() {{
        if (state === "running") {{
          var dt = (performance.now() - startPerf) / 1000.0;
          renderAt(accSec + dt);
          requestAnimationFrame(tick);
        }} else {{
          renderAt(accSec);
        }}
      }}

      tick();
    }})();
  </script>
</body>
</html>"""


def default_resting_baselines_path(repo_root: Path) -> Path:
    """Return local JSON path for saved Resting Baseline sessions."""
    return repo_root / "sessions" / "resting_baselines.json"


def load_resting_baselines(history_path: Path) -> List[Dict[str, Any]]:
    """Load saved Resting Baseline history records safely without overwriting."""
    if not history_path.exists():
        return []
    try:
        raw = history_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if not isinstance(data, list):
            return []
        return [dict(item) for item in data if isinstance(item, dict)]
    except (OSError, json.JSONDecodeError):
        return []


def create_resting_baseline_record(
    *,
    resting_bpm: Optional[float],
    bpm_min: Optional[float] = None,
    bpm_max: Optional[float] = None,
    confidence: Optional[float] = None,
    confidence_level: str = "",
    mean_snr_db: Optional[float] = None,
    clean_seconds: float = 0.0,
    method_used: str = "",
    date_dt: Optional[datetime] = None,
    existing_ids: Sequence[str] = (),
) -> Dict[str, Any]:
    """Create a structured Resting Baseline measurement record from real pipeline outputs."""
    dt = date_dt or datetime.now()
    clean_bpm = _clean_optional_float(resting_bpm)
    clean_conf = _clean_optional_float(confidence)
    clean_sec = max(0.0, float(clean_seconds))
    is_valid = bool(
        clean_bpm is not None
        and clean_sec >= MIN_RESTING_CLEAN_SECONDS
        and (clean_conf is None or clean_conf >= MIN_RESTING_BASELINE_CONFIDENCE)
    )

    stamp = dt.strftime("%Y%m%d-%H%M%S")
    existing = set(existing_ids)
    sid = f"REST-{stamp}-{uuid.uuid4().hex[:4].upper()}"
    while sid in existing:
        sid = f"REST-{stamp}-{uuid.uuid4().hex[:4].upper()}"

    return {
        "session_id": sid,
        "date_time": dt.strftime("%Y-%m-%d %H:%M:%S"),
        "date": dt.strftime("%Y-%m-%d"),
        "resting_bpm": round(clean_bpm, 1) if clean_bpm is not None else None,
        "bpm_min": round(float(bpm_min), 1) if _clean_optional_float(bpm_min) is not None else None,
        "bpm_max": round(float(bpm_max), 1) if _clean_optional_float(bpm_max) is not None else None,
        "signal_confidence": round(clean_conf, 3) if clean_conf is not None else None,
        "confidence_level": str(confidence_level or ""),
        "mean_snr_db": round(float(mean_snr_db), 2) if _clean_optional_float(mean_snr_db) is not None else None,
        "clean_seconds": round(clean_sec, 1),
        "method_used": str(method_used or ""),
        "is_valid": is_valid,
    }


def append_resting_baseline(history_path: Path, record: Dict[str, Any]) -> Dict[str, Any]:
    """Append one Resting Baseline record safely without modifying previous sessions."""
    existing = load_resting_baselines(history_path)
    existing_ids = {str(r.get("session_id", "")) for r in existing}
    to_save = dict(record)
    if not to_save.get("session_id") or str(to_save["session_id"]) in existing_ids:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        to_save["session_id"] = f"REST-{stamp}-{uuid.uuid4().hex[:6].upper()}"

    existing.append(to_save)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = history_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(history_path)
    return to_save


def compare_resting_baseline(
    latest_record: Optional[Dict[str, Any]],
    historical_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare today's valid resting BPM against prior valid readings using descriptive labels only."""
    if not latest_record:
        return {
            "status_label": "No resting session recorded yet",
            "today_bpm": None,
            "usual_mean_bpm": None,
            "delta_bpm": None,
            "previous_valid_count": 0,
            "threshold_bpm": USUAL_RESTING_BAND_MIN_BPM,
            "quality_qualification": "Record a 30s resting measurement while seated and still to capture today's baseline.",
        }

    today_bpm = _clean_optional_float(latest_record.get("resting_bpm"))
    today_conf = _clean_optional_float(latest_record.get("signal_confidence"))
    today_clean = float(latest_record.get("clean_seconds") or 0.0)
    today_valid = bool(latest_record.get("is_valid", False)) and today_bpm is not None

    if not today_valid or today_bpm is None:
        return {
            "status_label": "Insufficient data quality",
            "today_bpm": today_bpm,
            "usual_mean_bpm": None,
            "delta_bpm": None,
            "previous_valid_count": 0,
            "threshold_bpm": USUAL_RESTING_BAND_MIN_BPM,
            "quality_qualification": (
                f"Latest recording has insufficient clean duration ({today_clean:.1f}s) or low signal confidence; "
                "re-measure seated under steady light before comparing."
            ),
        }

    latest_id = str(latest_record.get("session_id", ""))
    prior_valid = [
        _clean_optional_float(r.get("resting_bpm"))
        for r in historical_records
        if str(r.get("session_id", "")) != latest_id
        and bool(r.get("is_valid", True))
        and _clean_optional_float(r.get("resting_bpm")) is not None
    ]
    prior_bpms = [v for v in prior_valid if v is not None]

    conf_str = f"{today_conf * 100:.0f}%" if today_conf is not None else (str(latest_record.get("confidence_level") or "measured"))
    if not prior_bpms:
        return {
            "status_label": "Baseline recorded (no prior valid sessions to compare yet)",
            "today_bpm": today_bpm,
            "usual_mean_bpm": None,
            "delta_bpm": None,
            "previous_valid_count": 0,
            "threshold_bpm": USUAL_RESTING_BAND_MIN_BPM,
            "quality_qualification": (
                f"Today's valid resting reading: {today_bpm:.1f} BPM (confidence {conf_str}, {today_clean:.1f}s clean). "
                "Record additional resting sessions on upcoming days to compare against your usual baseline."
            ),
        }

    usual_mean = float(np.mean(prior_bpms))
    usual_std = float(np.std(prior_bpms)) if len(prior_bpms) >= 3 else 0.0
    band = max(USUAL_RESTING_BAND_MIN_BPM, min(USUAL_RESTING_BAND_MAX_BPM, usual_std if usual_std > 0 else USUAL_RESTING_BAND_MIN_BPM))
    delta = today_bpm - usual_mean

    if delta > band:
        label = "Higher than usual"
    elif delta < -band:
        label = "Lower than usual"
    else:
        label = "Similar to usual"

    qual_notes = [
        f"Compared against {len(prior_bpms)} prior valid reading(s) (usual mean: {usual_mean:.1f} BPM, tolerance ±{band:.1f} BPM).",
        f"Today's signal confidence: {conf_str} ({today_clean:.1f}s clean).",
    ]
    if len(prior_bpms) < 3:
        qual_notes.append("Limited history (< 3 prior sessions) — usual reference range becomes steadier over more days.")
    if today_conf is not None and today_conf < 0.70:
        qual_notes.append("Medium signal confidence on today's measurement — interpret small shifts cautiously.")

    return {
        "status_label": label,
        "today_bpm": today_bpm,
        "usual_mean_bpm": usual_mean,
        "delta_bpm": delta,
        "previous_valid_count": len(prior_bpms),
        "threshold_bpm": band,
        "quality_qualification": " ".join(qual_notes),
    }


def compute_seven_day_resting_trend(
    records: Sequence[Dict[str, Any]],
    *,
    reference_date: Optional[date] = None,
    min_valid_days: int = MIN_SEVEN_DAY_TREND_DAYS,
) -> Dict[str, Any]:
    """Aggregate trailing 7-day valid resting baselines; enable trend ONLY when >= min_valid_days exist."""
    ref_d = reference_date or date.today()
    start_d = ref_d - timedelta(days=6)

    by_day: Dict[str, List[float]] = defaultdict(list)
    for r in records:
        if not bool(r.get("is_valid", False)):
            continue
        bpm = _clean_optional_float(r.get("resting_bpm"))
        if bpm is None:
            continue
        raw_date = str(r.get("date") or str(r.get("date_time", ""))[:10]).strip()
        try:
            rec_d = date.fromisoformat(raw_date)
        except ValueError:
            continue
        if start_d <= rec_d <= ref_d:
            by_day[raw_date].append(bpm)

    daily_points = [
        {
            "date": d_str,
            "mean_bpm": round(float(np.mean(bpms)), 1),
            "sample_count": len(bpms),
        }
        for d_str, bpms in sorted(by_day.items())
    ]
    valid_days = len(daily_points)
    show_trend = valid_days >= int(min_valid_days)

    return {
        "show_trend": show_trend,
        "valid_day_count": valid_days,
        "min_valid_days": int(min_valid_days),
        "start_date": start_d.isoformat(),
        "end_date": ref_d.isoformat(),
        "daily_points": daily_points,
        "message": (
            f"Showing 7-day resting baseline trend across {valid_days} valid measurement day(s)."
            if show_trend
            else f"Not enough valid historical data for a 7-day trend yet ({valid_days}/{min_valid_days} distinct valid days recorded between {start_d.isoformat()} and {ref_d.isoformat()})."
        ),
    }


def build_seven_day_resting_figure(trend_data: Dict[str, Any]) -> plt.Figure:
    """Plot dark-theme 7-day resting baseline trend strictly from measured valid days."""
    fig, ax = plt.subplots(figsize=(6.0, 2.9), dpi=100)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1220")
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(True, linestyle="--", alpha=0.25, color="#64748B")

    pts = list(trend_data.get("daily_points") or [])
    if not trend_data.get("show_trend") or not pts:
        ax.text(
            0.5,
            0.5,
            trend_data.get("message", "Insufficient valid 7-day history."),
            ha="center",
            va="center",
            wrap=True,
            transform=ax.transAxes,
            color="#94A3B8",
            fontsize=8.8,
        )
        ax.set_title("7-Day Resting Heart-Rate Trend", fontsize=10, color="#F1F5F9")
        fig.tight_layout()
        return fig

    dates_short = [p["date"][5:] for p in pts]
    means = [float(p["mean_bpm"]) for p in pts]
    xs = list(range(len(pts)))
    ax.plot(xs, means, marker="o", markersize=5.0, color="#38BDF8", linewidth=2.0, label="Daily Valid Mean BPM")
    overall = float(np.mean(means))
    ax.axhline(overall, color="#22C55E", linestyle="--", linewidth=1.2, label=f"7-Day Mean ({overall:.1f} BPM)")
    ax.set_xticks(xs)
    ax.set_xticklabels(dates_short, fontsize=8)
    ax.set_ylabel("Resting BPM", fontsize=8.5, color="#94A3B8")
    ax.set_title("7-Day Valid Resting Heart-Rate Trend", fontsize=10, color="#F1F5F9")
    ax.legend(fontsize=7.8, loc="best")
    fig.tight_layout()
    return fig
