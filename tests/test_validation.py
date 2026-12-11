"""Unit tests for Part 3 pulse-oximeter validation log, MAE/%within-5, scatter plot, and opt-in calibration."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from rppg.estimator import MeasurementResult, SegmentEstimate
from rppg.validation import (
    LIGHT_CONDITIONS,
    SKIN_TONE_CATEGORIES,
    VALIDATION_CSV_COLUMNS,
    append_validation_row,
    apply_personal_calibration,
    build_validation_scatter_figure,
    compute_validation_stats,
    dominant_method_from_result,
    load_validation_rows,
    validation_rows_to_csv_text,
)


def test_validation_csv_persistence_metrics_and_scatter(tmp_path: Path) -> None:
    csv_path = tmp_path / "validation_log.csv"
    trials = [
        (70.0, 72.0, SKIN_TONE_CATEGORIES[1], LIGHT_CONDITIONS[1], "POS"),   # |err|=2 <=5
        (80.0, 84.0, SKIN_TONE_CATEGORIES[2], LIGHT_CONDITIONS[0], "CHROM"), # |err|=4 <=5
        (90.0, 82.0, SKIN_TONE_CATEGORIES[3], LIGHT_CONDITIONS[2], "POS"),   # |err|=8 >5
        (64.0, 64.0, SKIN_TONE_CATEGORIES[0], LIGHT_CONDITIONS[1], "GREEN"), # |err|=0 <=5
    ]
    for oxi, app, tone, light, meth in trials:
        append_validation_row(
            csv_path,
            oximeter_bpm=oxi,
            app_bpm=app,
            skin_tone_category=tone,
            light_condition=light,
            method_used=meth,
            confidence_level="High",
        )

    rows = load_validation_rows(csv_path)
    assert len(rows) == 4
    for col in VALIDATION_CSV_COLUMNS:
        assert col in rows[0]

    stats = compute_validation_stats(rows)
    assert stats.count == 4
    # MAE = (2 + 4 + 8 + 0) / 4 = 3.5 BPM
    assert stats.mae_bpm == pytest.approx(3.5)
    # 3 out of 4 within +/- 5 BPM = 75%
    assert stats.within_5_pct == pytest.approx(75.0)
    # Only 4 readings -> cannot trigger 10+ consistent offset
    assert not stats.consistent_offset_available

    fig = build_validation_scatter_figure(rows)
    assert fig is not None
    plt.close(fig)

    csv_text = validation_rows_to_csv_text(rows)
    assert "oximeter_bpm" in csv_text
    assert "skin_tone_category" in csv_text
    assert "method_used" in csv_text


def test_personal_calibration_detects_consistent_10_plus_offset_without_auto_applying(tmp_path: Path) -> None:
    csv_path = tmp_path / "cal_log.csv"
    # Log 10 readings where app consistently reads ~4 BPM lower than oximeter (offset = +4.0)
    offsets = [-3.5, -4.2, -3.8, -4.5, -4.0, -3.6, -4.4, -4.1, -3.9, -4.0]
    for idx, err in enumerate(offsets):
        oxi = 70.0 + idx
        append_validation_row(
            csv_path,
            oximeter_bpm=oxi,
            app_bpm=oxi + err,
            skin_tone_category=SKIN_TONE_CATEGORIES[2],
            light_condition=LIGHT_CONDITIONS[1],
            method_used="POS",
        )

    rows = load_validation_rows(csv_path)
    stats = compute_validation_stats(rows)
    assert stats.count == 10
    assert stats.consistent_offset_available
    assert stats.mean_offset_bpm == pytest.approx(4.0, abs=0.1)

    # Raw BPM stays unchanged unless user explicitly enables personal calibration
    raw = 71.0
    assert apply_personal_calibration(raw, stats.mean_offset_bpm, enabled=False) == pytest.approx(71.0)
    assert apply_personal_calibration(raw, stats.mean_offset_bpm, enabled=True) == pytest.approx(75.0, abs=0.1)

    # Zero-mean random jitter across 10 readings must NOT flag a consistent offset
    csv_noise = tmp_path / "noise_log.csv"
    for idx, err in enumerate([-3.0, 3.2, -2.5, 2.8, -1.5, 1.8, -2.0, 2.1, -0.5, 0.4]):
        append_validation_row(
            csv_noise,
            oximeter_bpm=72.0 + idx,
            app_bpm=72.0 + idx + err,
            skin_tone_category=SKIN_TONE_CATEGORIES[1],
            light_condition=LIGHT_CONDITIONS[1],
            method_used="CHROM",
        )
    noise_stats = compute_validation_stats(load_validation_rows(csv_noise))
    assert noise_stats.count == 10
    assert not noise_stats.consistent_offset_available


def test_dominant_method_from_result() -> None:
    res = MeasurementResult(
        status="completed",
        final_bpm=74.0,
        bpm_min=72.0,
        bpm_max=76.0,
        confidence_level="High",
        clean_seconds=30.0,
        elapsed_seconds=31.0,
        segments=(
            SegmentEstimate(0, 0.0, 10.0, 74.0, "POS", "forehead", 6.0, True),
            SegmentEstimate(1, 5.0, 15.0, 73.0, "CHROM", "left_cheek", 5.0, True),
            SegmentEstimate(2, 10.0, 20.0, 75.0, "POS", "forehead", 7.0, True),
        ),
    )
    assert dominant_method_from_result(res) == "POS"
