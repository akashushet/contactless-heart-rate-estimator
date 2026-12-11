"""Pulse-oximeter validation log, accuracy statistics, and optional personal calibration."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from rppg.estimator import MeasurementResult

SKIN_TONE_CATEGORIES = (
    "Very Fair (Type I-II)",
    "Medium (Type III-IV)",
    "Olive / Tan (Type IV-V)",
    "Dark (Type V-VI)",
)

LIGHT_CONDITIONS = (
    "Bright Daylight",
    "Indoor Even",
    "Dim Light",
    "Backlit / Uneven",
)

VALIDATION_CSV_COLUMNS = (
    "timestamp",
    "oximeter_bpm",
    "app_bpm",
    "skin_tone_category",
    "light_condition",
    "method_used",
    "error_bpm",
    "abs_error_bpm",
    "confidence_level",
)


@dataclass(frozen=True)
class ValidationStats:
    """Summary accuracy and optional personal-calibration offset across logged runs."""

    count: int
    mae_bpm: Optional[float]
    within_5_pct: Optional[float]
    mean_offset_bpm: Optional[float]   # mean(oximeter_bpm - app_bpm)
    offset_std_bpm: Optional[float]
    consistent_offset_available: bool


def dominant_method_from_result(result: MeasurementResult) -> str:
    """Extract primary rPPG method name from completed MeasurementResult segments."""
    kept = [s.method for s in result.segments if s.kept and s.method]
    if kept:
        return Counter(kept).most_common(1)[0][0]
    all_methods = [s.method for s in result.segments if s.method]
    if all_methods:
        return Counter(all_methods).most_common(1)[0][0]
    return "POS"


def load_validation_rows(csv_path: Path) -> List[Dict[str, object]]:
    """Load saved validation trials from CSV into normalized dictionaries."""
    if not csv_path.exists():
        return []
    rows: List[Dict[str, object]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            try:
                oxi = float(raw["oximeter_bpm"])
                app = float(raw["app_bpm"])
            except (KeyError, TypeError, ValueError):
                continue
            err = app - oxi
            rows.append(
                {
                    "timestamp": str(raw.get("timestamp", "")),
                    "oximeter_bpm": round(oxi, 2),
                    "app_bpm": round(app, 2),
                    "skin_tone_category": str(raw.get("skin_tone_category", "")),
                    "light_condition": str(raw.get("light_condition", "")),
                    "method_used": str(raw.get("method_used", "")),
                    "error_bpm": round(err, 2),
                    "abs_error_bpm": round(abs(err), 2),
                    "confidence_level": str(raw.get("confidence_level", "")),
                }
            )
    return rows


def append_validation_row(
    csv_path: Path,
    *,
    oximeter_bpm: float,
    app_bpm: float,
    skin_tone_category: str,
    light_condition: str,
    method_used: str,
    confidence_level: str = "",
    timestamp: Optional[str] = None,
) -> Dict[str, object]:
    """Append one completed validation reading (oximeter vs app BPM) to CSV."""
    oxi = float(oximeter_bpm)
    app = float(app_bpm)
    err = app - oxi
    row: Dict[str, object] = {
        "timestamp": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "oximeter_bpm": round(oxi, 2),
        "app_bpm": round(app, 2),
        "skin_tone_category": str(skin_tone_category),
        "light_condition": str(light_condition),
        "method_used": str(method_used),
        "error_bpm": round(err, 2),
        "abs_error_bpm": round(abs(err), 2),
        "confidence_level": str(confidence_level),
    }

    existing = load_validation_rows(csv_path)
    existing.append(row)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=VALIDATION_CSV_COLUMNS)
        writer.writeheader()
        for r in existing:
            writer.writerow({k: r.get(k, "") for k in VALIDATION_CSV_COLUMNS})
    return row


def validation_rows_to_csv_text(rows: Sequence[Dict[str, object]]) -> str:
    """Serialize validation rows to a downloadable CSV string."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=VALIDATION_CSV_COLUMNS)
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in VALIDATION_CSV_COLUMNS})
    return buf.getvalue()


def compute_validation_stats(rows: Sequence[Dict[str, object]]) -> ValidationStats:
    """Compute MAE, % within 5 BPM, and whether a consistent >=10-run offset exists."""
    if not rows:
        return ValidationStats(0, None, None, None, None, False)

    oxi = np.array([float(r["oximeter_bpm"]) for r in rows], dtype=np.float64)
    app = np.array([float(r["app_bpm"]) for r in rows], dtype=np.float64)
    abs_err = np.abs(app - oxi)
    offsets = oxi - app  # additive correction that would shift app toward oximeter

    n = int(oxi.size)
    mae = float(np.mean(abs_err))
    within_5 = float(100.0 * np.mean(abs_err <= 5.0))
    mean_off = float(np.mean(offsets))
    std_off = float(np.std(offsets, ddof=1)) if n >= 2 else 0.0

    # Consistent systematic offset criteria:
    # 1) At least 10 logged readings
    # 2) Magnitude >= 1.5 BPM (not random jitter)
    # 3) Exceeds 2 standard errors of the mean (consistent direction across runs)
    se = (std_off / math.sqrt(n)) if n > 0 else float("inf")
    consistent = bool(n >= 10 and abs(mean_off) >= 1.5 and abs(mean_off) > 2.0 * se)

    return ValidationStats(
        count=n,
        mae_bpm=mae,
        within_5_pct=within_5,
        mean_offset_bpm=mean_off,
        offset_std_bpm=std_off,
        consistent_offset_available=consistent,
    )


def apply_personal_calibration(
    raw_app_bpm: float,
    offset_bpm: Optional[float],
    enabled: bool,
) -> float:
    """Apply user-approved additive calibration offset ONLY when explicitly enabled."""
    if not enabled or offset_bpm is None or not math.isfinite(offset_bpm):
        return float(raw_app_bpm)
    return float(raw_app_bpm + offset_bpm)


def build_validation_scatter_figure(rows: Sequence[Dict[str, object]]) -> plt.Figure:
    """Create scatter plot of App BPM vs. Pulse Oximeter BPM with y=x and +/-5 BPM bands."""
    fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=100)
    if not rows:
        ax.text(
            0.5,
            0.5,
            "No validation readings logged yet.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#64748B",
        )
        ax.set_title("App BPM vs. Pulse Oximeter BPM", fontsize=11)
        ax.set_xlabel("Pulse Oximeter (BPM)", fontsize=9)
        ax.set_ylabel("App Estimated (BPM)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        return fig

    oxi = np.array([float(r["oximeter_bpm"]) for r in rows], dtype=np.float64)
    app = np.array([float(r["app_bpm"]) for r in rows], dtype=np.float64)
    within = np.abs(app - oxi) <= 5.0

    lo = float(min(np.min(oxi), np.min(app)) - 6.0)
    hi = float(max(np.max(oxi), np.max(app)) + 6.0)
    xs = np.linspace(lo, hi, 50)
    ax.plot(xs, xs, color="#1E293B", linewidth=1.4, label="Exact match (y = x)")
    ax.plot(xs, xs + 5.0, color="#94A3B8", linestyle="--", linewidth=1.0, label="±5 BPM band")
    ax.plot(xs, xs - 5.0, color="#94A3B8", linestyle="--", linewidth=1.0)

    if np.any(within):
        ax.scatter(oxi[within], app[within], color="#2E7D32", s=55, zorder=4, label="Within ±5 BPM")
    if np.any(~within):
        ax.scatter(oxi[~within], app[~within], color="#C62828", s=55, marker="x", zorder=4, label="> 5 BPM error")

    stats = compute_validation_stats(rows)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_title(
        f"Validation (n={stats.count}, MAE={stats.mae_bpm:.2f} BPM, Within ±5: {stats.within_5_pct:.0f}%)",
        fontsize=10,
    )
    ax.set_xlabel("Pulse Oximeter BPM", fontsize=9)
    ax.set_ylabel("App Measured BPM", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig
