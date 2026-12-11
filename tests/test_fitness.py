"""Unit tests for Fitness / Wellness Mode Steps 1 & 2: Exercise Config, Recovery & HRR."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rppg.fitness import (
    CUSTOM_ACTIVITY_CATEGORY,
    EXERCISE_CATEGORIES,
    PERCEIVED_INTENSITIES,
    RecoverySample,
    append_fitness_session,
    append_resting_baseline,
    build_breathing_pacer_html,
    build_exercise_config,
    build_exercise_recovery_figure,
    build_fitness_history_trends_figure,
    build_fitness_summary_csv_text,
    build_fitness_summary_pdf_bytes,
    build_recovery_interpretation,
    build_seven_day_resting_figure,
    check_sample_reliability,
    compare_resting_baseline,
    compare_same_activity_sessions,
    compute_actual_exercise_duration_sec,
    compute_bpm_at_60s,
    compute_exercise_recovery_metrics,
    compute_seven_day_resting_trend,
    create_fitness_session_record,
    create_resting_baseline_record,
    default_exercise_config,
    filter_fitness_sessions,
    fitness_history_to_csv_text,
    format_duration_human,
    format_fitness_history_entry_line,
    get_exercise_context_explanation,
    load_fitness_sessions,
    load_resting_baselines,
    metrics_and_samples_from_history_record,
    summarize_fitness_signal_quality,
)


def test_exercise_categories_and_activities_match_spec() -> None:
    assert list(EXERCISE_CATEGORIES.keys()) == [
        "HIGH-INTENSITY CARDIO",
        "MODERATE CARDIO",
        "STRENGTH & RESISTANCE",
        "SPORTS & GAMES",
        "LOW-INTENSITY & MOBILITY",
        "CUSTOM ACTIVITY",
    ]
    assert EXERCISE_CATEGORIES["HIGH-INTENSITY CARDIO"] == (
        "Running / Sprinting",
        "HIIT / Burpees",
        "Fast Cycling",
        "Jump Rope",
    )
    assert EXERCISE_CATEGORIES["MODERATE CARDIO"] == (
        "Brisk Walking",
        "Jogging",
        "Steady Cycling",
        "Stair Climbing",
    )
    assert EXERCISE_CATEGORIES["STRENGTH & RESISTANCE"] == (
        "Weightlifting",
        "Push-ups",
        "Squats / Lunges",
        "Bodyweight Training",
    )
    assert EXERCISE_CATEGORIES["SPORTS & GAMES"] == (
        "Cricket",
        "Football",
        "Badminton",
        "Basketball",
        "Volleyball",
        "Tennis",
        "Other Sports",
    )
    assert EXERCISE_CATEGORIES["LOW-INTENSITY & MOBILITY"] == (
        "Yoga",
        "Stretching",
        "Light Warm-up",
        "Meditation / Relaxation",
    )
    assert EXERCISE_CATEGORIES["CUSTOM ACTIVITY"] == ()
    assert PERCEIVED_INTENSITIES == ("Light", "Moderate", "Vigorous")


def test_build_exercise_config_standard_and_custom_activity() -> None:
    defaults = default_exercise_config()
    assert defaults["category"] == "MODERATE CARDIO"
    assert defaults["exercise"] == "Brisk Walking"
    assert defaults["duration_min"] == 20
    assert defaults["intensity"] == "Moderate"

    cfg_sport = build_exercise_config(
        category="SPORTS & GAMES",
        selected_exercise="Badminton",
        duration_min=45,
        intensity="Vigorous",
    )
    assert cfg_sport["category"] == "SPORTS & GAMES"
    assert cfg_sport["exercise"] == "Badminton"
    assert cfg_sport["duration_min"] == 45
    assert cfg_sport["intensity"] == "Vigorous"

    cfg_custom = build_exercise_config(
        category=CUSTOM_ACTIVITY_CATEGORY,
        custom_activity="  Indoor Rowing  ",
        duration_min=90,
        intensity="Light",
    )
    assert cfg_custom["category"] == "CUSTOM ACTIVITY"
    assert cfg_custom["exercise"] == "Indoor Rowing"
    assert cfg_custom["custom_activity"] == "Indoor Rowing"
    assert cfg_custom["duration_min"] == 60
    assert cfg_custom["intensity"] == "Light"

    cfg_custom_empty = build_exercise_config(
        category=CUSTOM_ACTIVITY_CATEGORY,
        custom_activity="",
        duration_min=0,
        intensity="Light",
    )
    assert cfg_custom_empty["exercise"] == "Custom Activity"
    assert cfg_custom_empty["duration_min"] == 1


def test_exercise_config_placed_above_exercise_stage_in_mode_pages() -> None:
    src = (Path(__file__).resolve().parent.parent / "rppg" / "mode_pages.py").read_text(encoding="utf-8")
    idx_tab1 = src.index("def _render_exercise_recovery_tab(")
    sub_tab1 = src[idx_tab1:]
    assert sub_tab1.index("_render_fitness_exercise_config()") < sub_tab1.index("stage = st.radio(")

    idx_page = src.index("def render_fitness_page(")
    sub_page = src[idx_page:]
    for tab_label in ("1. EXERCISE RECOVERY", "2. GUIDED BREATHING", "3. RESTING BASELINE"):
        assert tab_label in sub_page


def test_reliability_gating_excludes_low_confidence_motion_and_bad_light() -> None:
    assert check_sample_reliability(
        bpm=128.0, confidence=0.85, face_detected=True, frame_unstable=False, motion_usable=True, lighting_usable=True, show_bpm=True
    ) == (True, "valid")

    assert check_sample_reliability(
        bpm=128.0, confidence=0.85, face_detected=True, frame_unstable=True, motion_usable=True, lighting_usable=True, show_bpm=True
    ) == (False, "motion_corrupted")

    assert check_sample_reliability(
        bpm=128.0, confidence=0.35, face_detected=True, frame_unstable=False, motion_usable=True, lighting_usable=True, show_bpm=True
    ) == (False, "low_confidence")

    assert check_sample_reliability(
        bpm=128.0, confidence=0.85, face_detected=False, frame_unstable=False, motion_usable=True, lighting_usable=True, show_bpm=True
    ) == (False, "face_not_detected")

    assert check_sample_reliability(
        bpm=128.0, confidence=0.85, face_detected=True, frame_unstable=False, motion_usable=True, lighting_usable=False, show_bpm=True
    ) == (False, "lighting_unusable")

    assert check_sample_reliability(
        bpm=None, confidence=0.85, face_detected=True, frame_unstable=False, motion_usable=True, lighting_usable=True, show_bpm=True
    ) == (False, "no_bpm")


def test_recovery_calculations_peak_60s_hrr_and_interpolation() -> None:
    # Exact 60s reading
    samples_exact = [
        RecoverySample(5.0, 142.0, 0.85),
        RecoverySample(20.0, 132.0, 0.88),
        RecoverySample(40.0, 120.0, 0.90),
        RecoverySample(60.0, 109.0, 0.91),
        RecoverySample(75.0, 102.0, 0.90),
    ]
    m_exact = compute_exercise_recovery_metrics(
        baseline_bpm=68.0,
        baseline_confidence=0.89,
        baseline_confidence_level="High",
        baseline_timestamp="2026-12-11 21:55:00",
        samples=samples_exact,
        excluded_low_confidence=2,
        excluded_motion=1,
    )
    assert m_exact.sufficient_data is True
    assert m_exact.hrr_available is True
    assert m_exact.baseline_bpm == pytest.approx(68.0)
    assert m_exact.peak_after_bpm == pytest.approx(142.0)
    assert m_exact.peak_time_sec == pytest.approx(5.0)
    assert m_exact.bpm_at_60s == pytest.approx(109.0)
    assert m_exact.bpm_at_60s_time_sec == pytest.approx(60.0)
    assert m_exact.hrr_1min_bpm == pytest.approx(33.0)  # 142 - 109
    assert m_exact.exercise_delta_bpm == pytest.approx(74.0)  # 142 - 68
    assert m_exact.excluded_points_count == 3

    # Bracketing interpolation across 60s (56s=112, 64s=104 -> 108 @ 60s)
    bpm60, t60 = compute_bpm_at_60s(
        [
            RecoverySample(10.0, 136.0, 0.86),
            RecoverySample(56.0, 112.0, 0.88),
            RecoverySample(64.0, 104.0, 0.87),
        ]
    )
    assert t60 == pytest.approx(60.0)
    assert bpm60 == pytest.approx(108.0)


def test_insufficient_valid_readings_and_short_duration_handling() -> None:
    # Too few valid readings (< 3)
    m_few = compute_exercise_recovery_metrics(
        baseline_bpm=70.0,
        samples=[RecoverySample(4.0, 122.0, 0.8), RecoverySample(8.0, 120.0, 0.8)],
        excluded_low_confidence=4,
        excluded_motion=3,
    )
    assert m_few.sufficient_data is False
    assert m_few.hrr_available is False
    assert m_few.peak_after_bpm is None
    assert m_few.bpm_at_60s is None
    assert m_few.hrr_1min_bpm is None
    assert "Insufficient valid readings" in m_few.reliability_note
    assert "7 noisy/low-confidence" in m_few.reliability_note

    # Valid readings stopping before 50s -> peak computed, 60s BPM & HRR stay None (not invented)
    m_short = compute_exercise_recovery_metrics(
        baseline_bpm=70.0,
        samples=[
            RecoverySample(5.0, 128.0, 0.85),
            RecoverySample(15.0, 122.0, 0.86),
            RecoverySample(35.0, 114.0, 0.88),
        ],
    )
    assert m_short.sufficient_data is True
    assert m_short.peak_after_bpm == pytest.approx(128.0)
    assert m_short.bpm_at_60s is None
    assert m_short.hrr_1min_bpm is None
    assert m_short.hrr_available is False


def test_exercise_context_explanation_neutral_no_expected_peak_or_abnormal_label() -> None:
    for cat in EXERCISE_CATEGORIES:
        cfg = build_exercise_config(
            category=cat,
            custom_activity="Rowing" if cat == CUSTOM_ACTIVITY_CATEGORY else "",
            duration_min=30,
            intensity="Vigorous",
        )
        txt = get_exercise_context_explanation(cfg)
        assert cfg["exercise"] in txt
        assert "no expected peak BPM or clinical classification is assumed" in txt
        assert "abnormal" not in txt.lower()


def test_build_exercise_recovery_figure_empty_and_populated() -> None:
    m_empty = compute_exercise_recovery_metrics(baseline_bpm=65.0, samples=[])
    fig1 = build_exercise_recovery_figure(m_empty, [])
    assert fig1 is not None
    plt.close(fig1)

    pts = [
        RecoverySample(5.0, 134.0, 0.9),
        RecoverySample(30.0, 118.0, 0.9),
        RecoverySample(60.0, 101.0, 0.9),
    ]
    m_pop = compute_exercise_recovery_metrics(baseline_bpm=65.0, samples=pts)
    fig2 = build_exercise_recovery_figure(m_pop, pts)
    assert fig2 is not None
    plt.close(fig2)


def test_actual_duration_and_signal_quality_summary() -> None:
    assert compute_actual_exercise_duration_sec(None, 100.0) is None
    assert compute_actual_exercise_duration_sec(100.0, 200.0) == pytest.approx(100.0)
    assert format_duration_human(None) == "Not timed"
    assert format_duration_human(45.0) == "45s"
    assert format_duration_human(252.0) == "4m 12s"

    pts_good = [RecoverySample(float(t), 120.0 - 0.3 * t, 0.85) for t in range(0, 62, 5)]
    m_good = compute_exercise_recovery_metrics(baseline_bpm=68.0, baseline_confidence=0.88, samples=pts_good)
    q_lbl, q_det = summarize_fitness_signal_quality(m_good)
    assert q_lbl == "Good"
    assert "100% clean" in q_det

    m_insuff = compute_exercise_recovery_metrics(
        baseline_bpm=68.0,
        samples=[RecoverySample(5.0, 125.0, 0.8)],
        excluded_low_confidence=6,
        excluded_motion=4,
    )
    q_bad_lbl, _ = summarize_fitness_signal_quality(m_insuff)
    assert q_bad_lbl == "Insufficient"


def test_recovery_graph_preserves_missing_gaps_without_artificial_points() -> None:
    # Gap from t=6s to t=26s (> 5s) must break plotted line via NaN instead of drawing bridged points
    pts = [
        RecoverySample(4.0, 138.0, 0.88),
        RecoverySample(6.0, 134.0, 0.89),
        RecoverySample(26.0, 118.0, 0.87),
        RecoverySample(60.0, 102.0, 0.90),
    ]
    m = compute_exercise_recovery_metrics(baseline_bpm=70.0, samples=pts)
    fig = build_exercise_recovery_figure(m, pts)
    ax = fig.axes[0]
    line_ys = ax.lines[0].get_ydata()
    # Two >5s gaps produce two NaN separators (at 6->26 and 26->60)
    assert int(np.isnan(line_ys).sum()) == 2
    assert ax.get_xlabel() == "Time after exercise completion (s)"
    assert ax.get_ylabel() == "Measured heart rate (BPM)"
    plt.close(fig)


def test_recovery_interpretation_cautious_and_insufficient_quality() -> None:
    cfg = build_exercise_config(category="SPORTS & GAMES", selected_exercise="Badminton", duration_min=30, intensity="Vigorous")

    m_ok = compute_exercise_recovery_metrics(
        baseline_bpm=66.0,
        baseline_confidence=0.90,
        samples=[
            RecoverySample(5.0, 144.0, 0.86),
            RecoverySample(30.0, 124.0, 0.88),
            RecoverySample(60.0, 110.0, 0.90),
        ],
    )
    title_ok, bullets_ok = build_recovery_interpretation(m_ok, cfg, actual_duration_sec=1815.0)
    joined_ok = " ".join(bullets_ok).lower()
    assert "Badminton" in " ".join(bullets_ok)
    assert "30m 15s" in " ".join(bullets_ok)
    assert "144.0 bpm" in joined_ok
    assert "34.0 bpm" in joined_ok  # HRR 144 - 110
    assert "not classify cardiac recovery as medically normal or abnormal" in joined_ok

    m_bad = compute_exercise_recovery_metrics(baseline_bpm=66.0, samples=[], excluded_motion=5)
    title_bad, bullets_bad = build_recovery_interpretation(m_bad, cfg)
    assert "Insufficient data quality" in title_bad
    assert "Not enough motion-free" in " ".join(bullets_bad)


def test_downloadable_session_summary_csv_and_pdf() -> None:
    cfg = build_exercise_config(category="MODERATE CARDIO", selected_exercise="Jogging", duration_min=25, intensity="Moderate")
    pts = [
        RecoverySample(5.0, 138.0, 0.85),
        RecoverySample(30.0, 121.0, 0.88),
        RecoverySample(60.0, 108.0, 0.90),
    ]
    m = compute_exercise_recovery_metrics(
        baseline_bpm=68.0,
        baseline_confidence=0.91,
        baseline_confidence_level="High",
        samples=pts,
    )
    csv_txt = build_fitness_summary_csv_text(
        metrics=m, samples=pts, config=cfg, actual_duration_sec=1500.0, date_str="2026-12-11 22:10:00"
    )
    for token in ("2026-12-11 22:10:00", "MODERATE CARDIO", "Jogging", "25", "25m 00s", "Moderate", "68.0", "138.0", "30.0", "Good"):
        assert token in csv_txt

    pdf_bytes = build_fitness_summary_pdf_bytes(
        metrics=m, samples=pts, config=cfg, actual_duration_sec=1500.0, date_str="2026-12-11 22:10:00"
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_fitness_session_history_append_preserves_records_and_all_fields(tmp_path: Path) -> None:
    hist_path = tmp_path / "fitness_sessions.json"
    cfg1 = build_exercise_config(category="SPORTS & GAMES", selected_exercise="Cricket", duration_min=30, intensity="Vigorous")
    s1 = [RecoverySample(5.0, 146.0, 0.88), RecoverySample(30.0, 128.0, 0.90), RecoverySample(60.0, 114.0, 0.91)]
    m1 = compute_exercise_recovery_metrics(baseline_bpm=68.0, baseline_confidence=0.90, baseline_confidence_level="High", samples=s1)
    r1 = create_fitness_session_record(
        metrics=m1,
        samples=s1,
        config=cfg1,
        actual_duration_sec=1820.0,
        date_dt=datetime(2026, 12, 10, 18, 0, 0),
    )
    saved1 = append_fitness_session(hist_path, r1)

    # Append a second record; must preserve saved1 untouched and keep unique ID
    cfg2 = build_exercise_config(category="MODERATE CARDIO", selected_exercise="Brisk Walking", duration_min=20, intensity="Moderate")
    s2 = [RecoverySample(5.0, 112.0, 0.85), RecoverySample(30.0, 98.0, 0.86), RecoverySample(60.0, 88.0, 0.87)]
    m2 = compute_exercise_recovery_metrics(baseline_bpm=66.0, baseline_confidence=0.87, baseline_confidence_level="High", samples=s2)
    r2 = create_fitness_session_record(
        metrics=m2,
        samples=s2,
        config=cfg2,
        actual_duration_sec=None,
        date_dt=datetime(2026, 12, 11, 8, 30, 0),
    )
    saved2 = append_fitness_session(hist_path, r2)

    loaded = load_fitness_sessions(hist_path)
    assert len(loaded) == 2
    assert loaded[0]["session_id"] == saved1["session_id"]
    assert loaded[1]["session_id"] == saved2["session_id"]
    assert saved1["session_id"] != saved2["session_id"]

    for key in (
        "session_id",
        "date_time",
        "exercise_category",
        "exercise_name",
        "planned_duration_min",
        "actual_duration_sec",
        "perceived_intensity",
        "baseline_bpm",
        "peak_bpm",
        "one_minute_bpm",
        "one_minute_hrr",
        "signal_confidence",
        "measurement_quality",
    ):
        assert key in loaded[0]
        assert key in loaded[1]

    entry_line = format_fitness_history_entry_line(loaded[0])
    assert "Cricket" in entry_line and "30 minutes" in entry_line and "68.0 BPM" in entry_line and "146.0 BPM" in entry_line and "32.0 BPM" in entry_line


def test_fitness_history_filters_compare_trends_and_missing_values() -> None:
    cfg_cr = build_exercise_config(category="SPORTS & GAMES", selected_exercise="Cricket", duration_min=30, intensity="Vigorous")
    r_a = create_fitness_session_record(
        metrics=compute_exercise_recovery_metrics(
            baseline_bpm=70.0,
            baseline_confidence=0.88,
            samples=[RecoverySample(5.0, 148.0, 0.86), RecoverySample(30.0, 130.0, 0.88), RecoverySample(60.0, 118.0, 0.90)],
        ),
        samples=[RecoverySample(5.0, 148.0, 0.86), RecoverySample(30.0, 130.0, 0.88), RecoverySample(60.0, 118.0, 0.90)],
        config=cfg_cr,
        date_dt=datetime(2026, 12, 9, 17, 0, 0),
        session_id="FIT-A",
    )
    r_b = create_fitness_session_record(
        metrics=compute_exercise_recovery_metrics(
            baseline_bpm=67.0,
            baseline_confidence=0.90,
            samples=[RecoverySample(5.0, 145.0, 0.88), RecoverySample(30.0, 124.0, 0.90), RecoverySample(60.0, 108.0, 0.91)],
        ),
        samples=[RecoverySample(5.0, 145.0, 0.88), RecoverySample(30.0, 124.0, 0.90), RecoverySample(60.0, 108.0, 0.91)],
        config=cfg_cr,
        date_dt=datetime(2026, 12, 11, 17, 0, 0),
        session_id="FIT-B",
    )
    # Record with missing baseline and missing 60s HRR (insufficient data)
    r_missing = create_fitness_session_record(
        metrics=compute_exercise_recovery_metrics(baseline_bpm=None, samples=[], excluded_motion=5),
        samples=[],
        config=build_exercise_config(category="MODERATE CARDIO", selected_exercise="Jogging", duration_min=15, intensity="Light"),
        date_dt=datetime(2026, 12, 11, 19, 0, 0),
        session_id="FIT-C",
    )
    all_recs = [r_a, r_b, r_missing]

    assert len(filter_fitness_sessions(all_recs, category="SPORTS & GAMES")) == 2
    assert len(filter_fitness_sessions(all_recs, exercise_name="Jogging")) == 1
    assert len(filter_fitness_sessions(all_recs, date_str="2026-12-11")) == 2

    cmp = compare_same_activity_sessions(all_recs, "Cricket")
    assert cmp["session_count"] == 2
    assert cmp["baseline_change_first_to_latest"] == pytest.approx(-3.0)  # 67 - 70
    assert cmp["hrr_change_first_to_latest"] == pytest.approx(7.0)  # 37 - 30

    assert "Baseline: N/A" in format_fitness_history_entry_line(r_missing)
    assert "1-minute HRR: N/A" in format_fitness_history_entry_line(r_missing)

    trend_fig = build_fitness_history_trends_figure(all_recs)
    assert trend_fig is not None
    plt.close(trend_fig)

    m_re, s_re, cfg_re = metrics_and_samples_from_history_record(r_b)
    assert m_re.hrr_1min_bpm == pytest.approx(37.0)
    assert len(s_re) == 3
    assert cfg_re["exercise"] == "Cricket"

    csv_all = fitness_history_to_csv_text(all_recs)
    assert "FIT-A" in csv_all and "FIT-B" in csv_all and "FIT-C" in csv_all


def test_guided_breathing_pacer_html_and_states() -> None:
    for st_name in ("idle", "running", "paused"):
        html_str = build_breathing_pacer_html(inhale_sec=5.5, exhale_sec=5.5, state=st_name, accumulated_sec=11.0)
        assert "5.5s" in html_str
        assert f'"{st_name}"' in html_str
        assert "requestAnimationFrame" in html_str
        assert "INHALE" in html_str and "EXHALE" in html_str


def test_resting_baseline_storage_descriptive_labels_and_7day_trend(tmp_path: Path) -> None:
    rest_path = tmp_path / "resting_baselines.json"
    ref_day = date(2026, 12, 11)

    # Prior 2 distinct valid days: 64.0 and 66.0 -> usual mean 65.0 BPM (tolerance +-4.0 -> [61, 69])
    r_d1 = create_resting_baseline_record(
        resting_bpm=64.0, confidence=0.90, confidence_level="High", clean_seconds=30.0, date_dt=datetime(2026, 12, 8, 7, 30)
    )
    r_d2 = create_resting_baseline_record(
        resting_bpm=66.0, confidence=0.88, confidence_level="High", clean_seconds=30.0, date_dt=datetime(2026, 12, 9, 7, 30)
    )
    # Invalid low-confidence / short reading must NOT enter 7-day trend or comparison
    r_bad = create_resting_baseline_record(
        resting_bpm=92.0, confidence=0.25, confidence_level="Low", clean_seconds=5.0, date_dt=datetime(2026, 12, 10, 7, 30)
    )
    assert r_bad["is_valid"] is False

    append_resting_baseline(rest_path, r_d1)
    append_resting_baseline(rest_path, r_d2)
    append_resting_baseline(rest_path, r_bad)

    # With only 2 valid days (< 3), 7-day trend must stay disabled
    loaded = load_resting_baselines(rest_path)
    assert len(loaded) == 3
    trend_short = compute_seven_day_resting_trend(loaded, reference_date=ref_day, min_valid_days=3)
    assert trend_short["show_trend"] is False
    assert trend_short["valid_day_count"] == 2

    # Today's valid session: 66.0 -> Similar to usual (delta +1.0 within +-4.0), and reaches 3 valid days -> 7-day trend shown!
    r_sim = create_resting_baseline_record(
        resting_bpm=66.0, confidence=0.86, confidence_level="High", clean_seconds=30.0, date_dt=datetime(2026, 12, 11, 7, 30)
    )
    append_resting_baseline(rest_path, r_sim)
    all_recs = load_resting_baselines(rest_path)

    cmp_sim = compare_resting_baseline(r_sim, all_recs)
    assert cmp_sim["status_label"] == "Similar to usual"
    assert cmp_sim["previous_valid_count"] == 2

    # Higher than usual (> 65 + 4 = 69)
    r_hi = create_resting_baseline_record(
        resting_bpm=73.0, confidence=0.89, confidence_level="High", clean_seconds=30.0, date_dt=datetime(2026, 12, 11, 8, 0)
    )
    cmp_hi = compare_resting_baseline(r_hi, [r_d1, r_d2])
    assert cmp_hi["status_label"] == "Higher than usual"

    # Lower than usual (< 65 - 4 = 61)
    r_lo = create_resting_baseline_record(
        resting_bpm=58.0, confidence=0.89, confidence_level="High", clean_seconds=30.0, date_dt=datetime(2026, 12, 11, 8, 0)
    )
    cmp_lo = compare_resting_baseline(r_lo, [r_d1, r_d2])
    assert cmp_lo["status_label"] == "Lower than usual"

    # Insufficient quality today -> Insufficient data quality label
    cmp_bad = compare_resting_baseline(r_bad, all_recs)
    assert cmp_bad["status_label"] == "Insufficient data quality"

    trend_ok = compute_seven_day_resting_trend(all_recs, reference_date=ref_day, min_valid_days=3)
    assert trend_ok["show_trend"] is True
    assert trend_ok["valid_day_count"] == 3
    fig_7d = build_seven_day_resting_figure(trend_ok)
    assert fig_7d is not None
    plt.close(fig_7d)
