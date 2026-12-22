"""Phase 6 Heart Rate and Wellness Trend Intelligence.

Uses ONLY actual valid resting measurements recorded by the existing rPPG pipeline:
- Personal Baseline & Drift calculation (requiring minimum historical + recent counts)
- Configurable Resting Heart Rate Screening Alerts (high confidence, multiple valid
  readings, persistence duration, no motion-corrupted data, cooldown & deduplication)
- Transparent experimental/limitation notices for Respiratory Rate, SpO2, and HRV.

Never diagnoses disease, never treats camera trends as clinical deterioration, and
never fabricates SpO2 or validated clinical HRV frailty scores from RGB video.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

# Exact cautious Phase 6 baseline trend labels
TREND_SIMILAR = "Similar to personal baseline"
TREND_HIGHER = "Higher than personal baseline"
TREND_LOWER = "Lower than personal baseline"
TREND_INSUFFICIENT = "Insufficient historical data"

SCREENING_THRESHOLD_NOTICE = (
    "User-selected screening thresholds only, not universal medical emergency limits. "
    "Cannot diagnose cardiac conditions."
)
BASELINE_DISCLAIMER = (
    "Personal baseline comparisons summarize historical valid resting rPPG estimates only. "
    "They do not diagnose disease or prove medical deterioration."
)
RESPIRATORY_EXPERIMENTAL_LABEL = "Experimental camera-based estimate"
RESPIRATORY_DISCLAIMER = (
    "Experimental camera-based estimate derived during stationary periods only; "
    "not clinical respiratory monitoring and does not trigger critical respiratory alerts."
)
SPO2_RESTRICTION_NOTE = (
    "SpO2 Not Available: Clinical blood oxygen (SpO2) cannot be measured reliably from ordinary "
    "RGB webcam or CCTV video. Connect a validated medical pulse oximeter if SpO2 monitoring is needed."
)
HRV_RESTRICTION_NOTE = (
    "HRV / Frailty Restricted: Camera-derived pulse intervals are not ECG-validated for fall-risk "
    "or frailty scoring; no unvalidated camera HRV frailty score is generated."
)


@dataclass(frozen=True)
class BaselineConfig:
    """Configurable personal baseline calculation and comparison parameters."""

    baseline_period_days: int = 14
    recent_window_hours: float = 24.0
    min_baseline_readings: int = 5
    min_recent_readings: int = 2
    min_confidence: float = 0.45
    drift_tolerance_bpm: float = 6.0


@dataclass(frozen=True)
class BaselineDriftReport:
    """Result of comparing recent valid resting readings against established personal baseline."""

    status_label: str                 # One of TREND_* constants
    baseline_bpm: Optional[float]     # Median of qualifying baseline resting measurements
    recent_bpm: Optional[float]       # Median of recent qualifying resting measurements
    delta_bpm: Optional[float]        # recent_bpm - baseline_bpm
    baseline_count: int
    recent_count: int
    total_valid_resting: int
    explanation: str
    disclaimer: str = BASELINE_DISCLAIMER


@dataclass(frozen=True)
class RestingHRAlertConfig:
    """Configurable caregiver screening limits requiring sustained high-confidence rest."""

    low_bpm_threshold: float = 50.0     # Initial demonstration threshold
    high_bpm_threshold: float = 110.0   # Initial demonstration threshold
    min_confidence: float = 0.65        # Require high-confidence readings
    min_consecutive_readings: int = 3   # Multiple valid readings required
    min_persistence_sec: float = 120.0  # Minimum time span across confirming streak
    cooldown_min: float = 30.0          # Alert deduplication / cooldown duration


@dataclass(frozen=True)
class RestingHRAlertDecision:
    """Outcome of evaluating resting HR screening limits without motion corruption."""

    should_alert: bool
    direction: str                    # "None" | "High" | "Low"
    alert_message: str
    trigger_bpm: Optional[float]
    confirming_count: int
    persistence_sec: float
    in_cooldown: bool
    reason: str
    threshold_notice: str = SCREENING_THRESHOLD_NOTICE


def is_qualifying_resting_row(
    row: Dict[str, Any],
    *,
    min_confidence: float = 0.45,
) -> bool:
    """Return True strictly for valid, resting, non-motion-corrupted BPM rows."""
    if not row:
        return False
    if int(row.get("is_valid") or 0) != 1:
        return False
    bpm = row.get("bpm")
    if bpm is None or not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
        return False
    conf = row.get("signal_confidence")
    if conf is None or not math.isfinite(float(conf)) or float(conf) < float(min_confidence):
        return False
    motion = str(row.get("motion_state") or "").upper()
    if any(bad in motion for bad in ("ACTIVE", "MOVING", "FALL", "UNSTABLE", "UNKNOWN")):
        # Note: legacy/Phase 1 rows may say "stable" -> "STABLE" is allowed; "UNSTABLE" blocked
        if "STABLE" == motion or "RESTING" in motion:
            return True
        return False
    return True


def evaluate_personal_baseline_and_drift(
    rows: Sequence[Dict[str, Any]],
    *,
    now_epoch: float,
    config: Optional[BaselineConfig] = None,
) -> BaselineDriftReport:
    """Compare recent resting measurements against the individual's historical baseline."""
    cfg = config or BaselineConfig()
    period_sec = max(1.0, float(cfg.baseline_period_days) * 86400.0)
    recent_sec = max(60.0, float(cfg.recent_window_hours) * 3600.0)
    period_start = float(now_epoch) - period_sec
    recent_start = float(now_epoch) - recent_sec

    valid_resting = [
        r for r in rows
        if float(r.get("epoch") or 0.0) >= period_start
        and is_qualifying_resting_row(r, min_confidence=cfg.min_confidence)
    ]
    valid_resting.sort(key=lambda r: float(r.get("epoch") or 0.0))

    recent_rows = [r for r in valid_resting if float(r.get("epoch") or 0.0) >= recent_start]
    # Historical baseline uses earlier period readings if >= min_baseline_readings exist;
    # otherwise uses all qualifying period readings prior to establishing separation, but still requires both counts.
    hist_prior = [r for r in valid_resting if float(r.get("epoch") or 0.0) < recent_start]
    baseline_pool = hist_prior if len(hist_prior) >= cfg.min_baseline_readings else valid_resting

    b_cnt = len(baseline_pool)
    r_cnt = len(recent_rows)
    if b_cnt < cfg.min_baseline_readings or r_cnt < cfg.min_recent_readings:
        return BaselineDriftReport(
            status_label=TREND_INSUFFICIENT,
            baseline_bpm=None,
            recent_bpm=round(float(np.median([float(x["bpm"]) for x in recent_rows])), 1) if recent_rows else None,
            delta_bpm=None,
            baseline_count=b_cnt,
            recent_count=r_cnt,
            total_valid_resting=len(valid_resting),
            explanation=(
                f"Need at least {cfg.min_baseline_readings} historical resting measurements and "
                f"{cfg.min_recent_readings} recent measurements (currently {b_cnt} baseline, {r_cnt} recent)."
            ),
        )

    base_med = float(np.median([float(x["bpm"]) for x in baseline_pool]))
    rec_med = float(np.median([float(x["bpm"]) for x in recent_rows]))
    delta = rec_med - base_med

    if delta >= cfg.drift_tolerance_bpm:
        label = TREND_HIGHER
        expl = f"Recent resting median ({rec_med:.1f} BPM, n={r_cnt}) is +{delta:.1f} BPM above personal baseline ({base_med:.1f} BPM, n={b_cnt})."
    elif delta <= -cfg.drift_tolerance_bpm:
        label = TREND_LOWER
        expl = f"Recent resting median ({rec_med:.1f} BPM, n={r_cnt}) is {delta:.1f} BPM below personal baseline ({base_med:.1f} BPM, n={b_cnt})."
    else:
        label = TREND_SIMILAR
        expl = f"Recent resting median ({rec_med:.1f} BPM, n={r_cnt}) stays within ±{cfg.drift_tolerance_bpm:.0f} BPM of personal baseline ({base_med:.1f} BPM, n={b_cnt})."

    return BaselineDriftReport(
        status_label=label,
        baseline_bpm=round(base_med, 1),
        recent_bpm=round(rec_med, 1),
        delta_bpm=round(delta, 1),
        baseline_count=b_cnt,
        recent_count=r_cnt,
        total_valid_resting=len(valid_resting),
        explanation=expl,
    )


def evaluate_resting_hr_alert(
    rows: Sequence[Dict[str, Any]],
    *,
    now_epoch: float,
    config: Optional[RestingHRAlertConfig] = None,
    last_alert_epoch: Optional[float] = None,
    has_open_hr_incident: bool = False,
) -> RestingHRAlertDecision:
    """Evaluate sustained high-confidence resting HR alerts with deduplication and cooldown."""
    cfg = config or RestingHRAlertConfig()
    cooldown_sec = max(60.0, float(cfg.cooldown_min) * 60.0)

    if has_open_hr_incident:
        return RestingHRAlertDecision(
            should_alert=False,
            direction="None",
            alert_message="",
            trigger_bpm=None,
            confirming_count=0,
            persistence_sec=0.0,
            in_cooldown=True,
            reason="An unresolved resting HR incident is already active (deduplicated).",
        )

    if last_alert_epoch is not None and (float(now_epoch) - float(last_alert_epoch)) < cooldown_sec:
        rem = cooldown_sec - (float(now_epoch) - float(last_alert_epoch))
        return RestingHRAlertDecision(
            should_alert=False,
            direction="None",
            alert_message="",
            trigger_bpm=None,
            confirming_count=0,
            persistence_sec=0.0,
            in_cooldown=True,
            reason=f"Cooldown active ({rem / 60.0:.1f} min remaining).",
        )

    # Filter strictly to high-confidence non-motion-corrupted valid resting readings
    qualifying = [
        r for r in sorted(rows, key=lambda x: float(x.get("epoch") or 0.0))
        if is_qualifying_resting_row(r, min_confidence=cfg.min_confidence)
    ]
    if len(qualifying) < cfg.min_consecutive_readings:
        return RestingHRAlertDecision(
            should_alert=False,
            direction="None",
            alert_message="",
            trigger_bpm=None,
            confirming_count=len(qualifying),
            persistence_sec=0.0,
            in_cooldown=False,
            reason=f"Waiting for at least {cfg.min_consecutive_readings} high-confidence resting readings.",
        )

    # Walk backward from newest qualifying reading to check uninterrupted high/low streak
    latest_bpm = float(qualifying[-1]["bpm"])
    if latest_bpm > cfg.high_bpm_threshold:
        direction = "High"
        cond_fn = lambda b: b > cfg.high_bpm_threshold
    elif latest_bpm < cfg.low_bpm_threshold:
        direction = "Low"
        cond_fn = lambda b: b < cfg.low_bpm_threshold
    else:
        return RestingHRAlertDecision(
            should_alert=False,
            direction="None",
            alert_message="",
            trigger_bpm=latest_bpm,
            confirming_count=0,
            persistence_sec=0.0,
            in_cooldown=False,
            reason="Latest high-confidence resting BPM is within configured screening thresholds.",
        )

    streak: List[Dict[str, Any]] = []
    for r in reversed(qualifying):
        if cond_fn(float(r["bpm"])):
            streak.append(r)
        else:
            break
    streak.reverse()

    pers_sec = float(streak[-1]["epoch"]) - float(streak[0]["epoch"]) if len(streak) >= 2 else 0.0
    if len(streak) >= cfg.min_consecutive_readings and pers_sec >= cfg.min_persistence_sec:
        med_bpm = round(float(np.median([float(x["bpm"]) for x in streak])), 1)
        limit_txt = (
            f"above {cfg.high_bpm_threshold:.0f} BPM"
            if direction == "High"
            else f"below {cfg.low_bpm_threshold:.0f} BPM"
        )
        msg = (
            f"Resting Heart Rate Alert ({direction}): Median {med_bpm:.1f} BPM {limit_txt} "
            f"across {len(streak)} high-confidence readings ({pers_sec / 60.0:.1f} min). "
            "User-selected screening limit — please check in calmly."
        )
        return RestingHRAlertDecision(
            should_alert=True,
            direction=direction,
            alert_message=msg,
            trigger_bpm=med_bpm,
            confirming_count=len(streak),
            persistence_sec=pers_sec,
            in_cooldown=False,
            reason=msg,
        )

    return RestingHRAlertDecision(
        should_alert=False,
        direction=direction,
        alert_message="",
        trigger_bpm=latest_bpm,
        confirming_count=len(streak),
        persistence_sec=pers_sec,
        in_cooldown=False,
        reason=(
            f"{direction} reading streak ({len(streak)}/{cfg.min_consecutive_readings}, "
            f"{pers_sec:.0f}/{cfg.min_persistence_sec:.0f}s) pending persistence."
        ),
    )


def build_baseline_trend_figure(
    rows: Sequence[Dict[str, Any]],
    *,
    baseline_report: BaselineDriftReport,
    alert_cfg: RestingHRAlertConfig,
) -> plt.Figure:
    """Plot dark-theme historical resting BPM trend with personal baseline & screening bands."""
    fig, ax = plt.subplots(figsize=(6.6, 2.9), dpi=100)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1220")
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(True, linestyle="--", alpha=0.25, color="#64748B")

    valid = [
        r for r in sorted(rows, key=lambda x: float(x.get("epoch") or 0.0))
        if int(r.get("is_valid") or 0) == 1 and r.get("bpm") is not None
    ]
    if not valid:
        ax.text(
            0.5,
            0.5,
            "No valid resting heart-rate measurements stored in window yet.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#94A3B8",
            fontsize=9.5,
        )
        ax.set_title("Personal Resting Heart-Rate Trend & Baseline", fontsize=10, color="#F1F5F9")
        fig.tight_layout()
        return fig

    xs = list(range(len(valid)))
    ys = [float(r["bpm"]) for r in valid]
    labels = [str(r.get("timestamp") or "")[5:16] for r in valid]
    ax.plot(xs, ys, marker="o", markersize=4.5, color="#38BDF8", linewidth=1.9, label="Valid Resting BPM")

    if baseline_report.baseline_bpm is not None:
        ax.axhline(
            baseline_report.baseline_bpm,
            color="#22C55E",
            linestyle="-",
            linewidth=1.5,
            alpha=0.85,
            label=f"Personal Baseline ({baseline_report.baseline_bpm:.1f} BPM, n={baseline_report.baseline_count})",
        )
    ax.axhline(
        alert_cfg.high_bpm_threshold,
        color="#EF4444",
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        label=f"Screening High ({alert_cfg.high_bpm_threshold:.0f})",
    )
    ax.axhline(
        alert_cfg.low_bpm_threshold,
        color="#F59E0B",
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        label=f"Screening Low ({alert_cfg.low_bpm_threshold:.0f})",
    )
    step = max(1, len(xs) // 8)
    ax.set_xticks(xs[::step])
    ax.set_xticklabels(labels[::step], rotation=25, fontsize=7.5)
    ax.set_title("Historical Resting BPM vs. Personal Baseline (Non-Diagnostic)", fontsize=10, color="#F1F5F9")
    ax.set_ylabel("BPM", fontsize=8.5, color="#94A3B8")
    ax.legend(fontsize=7.2, loc="best")
    fig.tight_layout()
    return fig
