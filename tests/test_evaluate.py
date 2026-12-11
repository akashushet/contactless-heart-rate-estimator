"""Unit tests for rppg.evaluate (metrics, UBFC-rPPG, CSV loading, grouped MAE, plots)."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from rppg.evaluate import (
    GroundTruthEntry,
    VideoPrediction,
    compute_grouped_metrics,
    compute_method_comparison,
    compute_metrics,
    create_ground_truth_template,
    evaluate_single_video,
    format_report,
    load_folder_ground_truth,
    load_ubfc_dataset,
    parse_ubfc_ground_truth,
    save_evaluation_reports,
)


def test_compute_metrics_values() -> None:
    true_vals = [60.0, 70.0, 80.0, 90.0, 100.0]
    pred_vals = [62.0, 68.0, 81.0, 96.0, None]  # errors: +2, -2, +1, +6 (3 of 4 <= 5 BPM)

    m = compute_metrics(true_vals, pred_vals, label="Test")
    assert m.n_valid == 4
    assert m.n_total == 5
    assert m.mae == pytest.approx((2 + 2 + 1 + 6) / 4.0)
    assert m.rmse == pytest.approx(np.sqrt((4 + 4 + 1 + 36) / 4.0))
    assert m.within_5_pct == pytest.approx(75.0)
    assert m.pearson_r > 0.98
    assert m.bias == pytest.approx((2 - 2 + 1 + 6) / 4.0)


def test_folder_ground_truth_and_template(tmp_path: Path) -> None:
    (tmp_path / "clip1.mp4").write_bytes(b"0")
    (tmp_path / "clip2.avi").write_bytes(b"0")

    tpl = create_ground_truth_template(tmp_path)
    assert tpl.exists()

    with tpl.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["video", "true_bpm", "skin_tone", "lighting"])
        w.writeheader()
        w.writerow({"video": "clip1.mp4", "true_bpm": "72.5", "skin_tone": "Light", "lighting": "bright"})
        w.writerow({"video": "clip2.avi", "true_bpm": "84.0", "skin_tone": "Dark", "lighting": "dim"})

    entries = load_folder_ground_truth(tmp_path)
    assert len(entries) == 2
    assert entries[0].true_bpm == pytest.approx(72.5)
    assert entries[0].skin_tone == "Light"
    assert entries[0].lighting == "bright"
    assert entries[1].skin_tone == "Dark"
    assert entries[1].lighting == "dim"


def test_ubfc_dataset_parsing_dataset1_and_dataset2(tmp_path: Path) -> None:
    # DATASET_2 subject
    s1 = tmp_path / "subject1"
    s1.mkdir()
    (s1 / "vid.avi").write_bytes(b"0")
    (s1 / "ground_truth.txt").write_text(
        "0.1 0.2 0.3\n70.0 72.0 74.0\n0.0 0.033 0.066\n",
        encoding="utf-8",
    )
    assert parse_ubfc_ground_truth(s1 / "ground_truth.txt") == pytest.approx(72.0)

    # DATASET_1 subject
    s2 = tmp_path / "subject2"
    s2.mkdir()
    (s2 / "vid.avi").write_bytes(b"0")
    (s2 / "gtdump.xmp").write_text(
        "0,80.0,98,0.1\n33,82.0,98,0.2\n66,84.0,98,0.3\n",
        encoding="utf-8",
    )
    assert parse_ubfc_ground_truth(s2 / "gtdump.xmp") == pytest.approx(82.0)

    # Optional metadata.csv
    (tmp_path / "metadata.csv").write_text(
        "subject,skin_tone,lighting\nsubject1,III,normal\nsubject2,V,dim\n",
        encoding="utf-8",
    )

    entries = load_ubfc_dataset(tmp_path)
    assert len(entries) == 2
    by_id = {e.video_id: e for e in entries}
    assert by_id["subject1"].true_bpm == pytest.approx(72.0)
    assert by_id["subject1"].skin_tone == "III"
    assert by_id["subject2"].true_bpm == pytest.approx(82.0)
    assert by_id["subject2"].lighting == "dim"


def test_grouped_reports_method_comparison_and_plots(tmp_path: Path) -> None:
    preds = [
        VideoPrediction("v1.mp4", 70.0, 71.0, 78.0, 72.0, 71.0, 1.0, 1.0, "POS", "forehead", 0.9, 10, 10, "Light", "bright", "ok"),
        VideoPrediction("v2.mp4", 82.0, 80.5, 95.0, 83.0, 80.5, -1.5, 1.5, "POS", "left_cheek", 0.85, 10, 10, "Medium", "normal", "ok"),
        VideoPrediction("v3.mp4", 65.0, 67.0, 80.0, 68.0, 67.0, 2.0, 2.0, "CHROM", "right_cheek", 0.78, 10, 10, "Dark", "dim", "ok"),
        VideoPrediction("v4.mp4", 90.0, 88.0, 91.0, 89.0, 88.0, -2.0, 2.0, "Adaptive", "forehead", 0.88, 10, 10, "Dark", "normal", "ok"),
    ]

    comp = compute_method_comparison(preds)
    assert [c.label for c in comp] == ["GREEN", "CHROM", "POS", "Adaptive"]
    assert comp[-1].mae < comp[0].mae  # Adaptive beats GREEN

    tones, lights = compute_grouped_metrics(preds)
    assert {t.label for t in tones} == {"Light", "Medium", "Dark"}
    assert {l.label for l in lights} == {"bright", "normal", "dim"}

    report = format_report(preds)
    assert "Method Comparison" in report
    assert "MAE by Skin Tone" in report
    assert "MAE by Lighting Condition" in report

    out_dir = tmp_path / "eval_out"
    artifacts = save_evaluation_reports(preds, out_dir)
    for key, path in artifacts.items():
        assert path.exists(), f"Missing artifact {key}: {path}"
        assert path.stat().st_size > 0


def test_evaluate_single_video_handles_no_face_video(tmp_path: Path) -> None:
    vid = tmp_path / "blank.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (160, 120))
    for _ in range(20):
        w.write(np.zeros((120, 160, 3), dtype=np.uint8))
    w.release()

    entry = GroundTruthEntry("blank.avi", vid, true_bpm=75.0, skin_tone="Medium", lighting="normal")
    pred = evaluate_single_video(entry)
    assert pred.pred_adaptive is None
    assert pred.usable_windows == 0
