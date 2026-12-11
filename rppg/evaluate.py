"""Offline evaluation script for folder+CSV datasets and UBFC-rPPG."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rppg.camera import VideoSource
from rppg.estimator import RPPGPipeline

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass(frozen=True)
class GroundTruthEntry:
    """Single evaluation video entry with optional skin-tone and lighting metadata."""

    video_id: str
    video_path: Path
    true_bpm: float
    skin_tone: str = "Unknown"
    lighting: str = "Unknown"


@dataclass(frozen=True)
class VideoPrediction:
    """Per-video evaluation result across Adaptive, GREEN, CHROM, and POS."""

    video: str
    true_bpm: float
    pred_adaptive: Optional[float]
    pred_green: Optional[float]
    pred_chrom: Optional[float]
    pred_pos: Optional[float]
    error_adaptive: Optional[float]
    abs_error_adaptive: Optional[float]
    chosen_method: str
    chosen_roi: str
    mean_confidence: float
    usable_windows: int
    total_windows: int
    skin_tone: str
    lighting: str
    status: str


@dataclass(frozen=True)
class AggregateMetrics:
    """Summary accuracy metrics for a set of (true, pred) pairs."""

    label: str
    n_valid: int
    n_total: int
    mae: float
    rmse: float
    pearson_r: float
    within_5_pct: float
    bias: float
    loa_std: float


def compute_metrics(
    true_vals: Sequence[float],
    pred_vals: Sequence[Optional[float]],
    label: str = "All",
) -> AggregateMetrics:
    """Compute MAE, RMSE, Pearson correlation, % within 5 BPM, and Bland-Altman stats."""
    n_total = len(true_vals)
    pairs = [
        (float(t), float(p))
        for t, p in zip(true_vals, pred_vals)
        if p is not None and math.isfinite(p) and math.isfinite(t)
    ]
    n_valid = len(pairs)
    if n_valid == 0:
        return AggregateMetrics(
            label=label,
            n_valid=0,
            n_total=n_total,
            mae=float("nan"),
            rmse=float("nan"),
            pearson_r=float("nan"),
            within_5_pct=float("nan"),
            bias=float("nan"),
            loa_std=float("nan"),
        )

    y_true = np.array([t for t, _ in pairs], dtype=np.float64)
    y_pred = np.array([p for _, p in pairs], dtype=np.float64)
    diff = y_pred - y_true
    abs_err = np.abs(diff)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    within_5 = float(100.0 * np.mean(abs_err <= 5.0))
    bias = float(np.mean(diff))
    loa_std = float(np.std(diff, ddof=1)) if n_valid >= 2 else 0.0

    if n_valid >= 2 and np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12:
        pearson_r = float(stats.pearsonr(y_true, y_pred).statistic)
    else:
        pearson_r = float("nan")

    return AggregateMetrics(
        label=label,
        n_valid=n_valid,
        n_total=n_total,
        mae=mae,
        rmse=rmse,
        pearson_r=pearson_r,
        within_5_pct=within_5,
        bias=bias,
        loa_std=loa_std,
    )


def create_ground_truth_template(dataset_dir: Path, csv_path: Optional[Path] = None) -> Path:
    """Scan dataset_dir for videos and write a starter ground_truth.csv template."""
    out_csv = csv_path or (dataset_dir / "ground_truth.csv")
    videos = sorted(
        p.name for p in dataset_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["video", "true_bpm", "skin_tone", "lighting"])
        writer.writeheader()
        for name in videos:
            writer.writerow(
                {
                    "video": name,
                    "true_bpm": "",
                    "skin_tone": "Medium",
                    "lighting": "normal",
                }
            )
    return out_csv


def load_folder_ground_truth(
    dataset_dir: Path,
    csv_path: Optional[Path] = None,
) -> List[GroundTruthEntry]:
    """Load ground_truth.csv (video, true_bpm, optional skin_tone, lighting)."""
    gt_file = csv_path or (dataset_dir / "ground_truth.csv")
    if not gt_file.exists():
        raise FileNotFoundError(f"ground_truth.csv not found at: {gt_file}")

    entries: List[GroundTruthEntry] = []
    with gt_file.open("r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {gt_file}")
        fields_norm = {f.strip().lower(): f for f in reader.fieldnames}
        if "video" not in fields_norm or "true_bpm" not in fields_norm:
            raise ValueError(
                f"CSV {gt_file} must contain 'video' and 'true_bpm' columns; got {reader.fieldnames}"
            )

        vid_col = fields_norm["video"]
        bpm_col = fields_norm["true_bpm"]
        tone_col = fields_norm.get("skin_tone") or fields_norm.get("fitzpatrick")
        light_col = fields_norm.get("lighting") or fields_norm.get("lighting_condition")

        for row in reader:
            vid_rel = (row.get(vid_col) or "").strip()
            bpm_raw = (row.get(bpm_col) or "").strip()
            if not vid_rel or not bpm_raw:
                continue
            vid_path = Path(vid_rel)
            if not vid_path.is_absolute():
                vid_path = dataset_dir / vid_path
            skin_tone = (row.get(tone_col) or "").strip() if tone_col else ""
            lighting = (row.get(light_col) or "").strip() if light_col else ""
            entries.append(
                GroundTruthEntry(
                    video_id=vid_rel,
                    video_path=vid_path,
                    true_bpm=float(bpm_raw),
                    skin_tone=skin_tone or "Unknown",
                    lighting=lighting or "Unknown",
                )
            )
    return entries


def parse_ubfc_ground_truth(gt_path: Path) -> float:
    """Parse UBFC-rPPG ground_truth.txt (DATASET_2) or gtdump.xmp (DATASET_1) -> mean BPM."""
    name = gt_path.name.lower()
    if name == "ground_truth.txt":
        # DATASET_2 format: 3 rows (row 0 = PPG, row 1 = HR in BPM, row 2 = timestamps s)
        rows: List[np.ndarray] = []
        with gt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    rows.append(np.fromstring(stripped, sep=" ", dtype=np.float64))
        if len(rows) < 2 or rows[1].size == 0:
            raise ValueError(f"Invalid UBFC ground_truth.txt format in {gt_path}")
        hr_vals = rows[1][np.isfinite(rows[1]) & (rows[1] > 20.0)]
        if hr_vals.size == 0:
            raise ValueError(f"No valid HR values in {gt_path}")
        return float(np.mean(hr_vals))

    if name == "gtdump.xmp":
        # DATASET_1 format: comma-separated columns (time_ms, hr_bpm, spo2, ppg)
        hrs: List[float] = []
        with gt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) >= 2:
                    try:
                        val = float(parts[1])
                    except ValueError:
                        continue
                    if math.isfinite(val) and val > 20.0:
                        hrs.append(val)
        if not hrs:
            raise ValueError(f"No valid HR values in {gt_path}")
        return float(np.mean(hrs))

    raise ValueError(f"Unsupported UBFC ground-truth file: {gt_path}")


def load_ubfc_dataset(
    ubfc_dir: Path,
    metadata_csv: Optional[Path] = None,
) -> List[GroundTruthEntry]:
    """Discover UBFC-rPPG subject folders (DATASET_1 and DATASET_2) and optional metadata."""
    if not ubfc_dir.exists():
        raise FileNotFoundError(f"UBFC dataset directory not found: {ubfc_dir}")

    meta_map: Dict[str, Tuple[str, str]] = {}
    meta_file = metadata_csv or (ubfc_dir / "metadata.csv")
    if meta_file.exists():
        with meta_file.open("r", newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                key = (row.get("subject") or row.get("video") or "").strip()
                if key:
                    tone = (row.get("skin_tone") or row.get("fitzpatrick") or "").strip() or "Unknown"
                    light = (row.get("lighting") or row.get("lighting_condition") or "").strip() or "Unknown"
                    meta_map[key] = (tone, light)

    entries: List[GroundTruthEntry] = []
    # Check both direct subject folders and nested DATASET_1 / DATASET_2 structures.
    candidates = sorted(p for p in ubfc_dir.rglob("*") if p.is_dir())
    if ubfc_dir not in candidates:
        candidates.insert(0, ubfc_dir)

    for folder in candidates:
        gt_txt = folder / "ground_truth.txt"
        gt_xmp = folder / "gtdump.xmp"
        gt_file = gt_txt if gt_txt.exists() else (gt_xmp if gt_xmp.exists() else None)
        if gt_file is None:
            continue

        video_file = None
        for ext in (".avi", ".mp4", ".mov", ".mkv"):
            cand = folder / f"vid{ext}"
            if cand.exists():
                video_file = cand
                break
        if video_file is None:
            vids = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
            if vids:
                video_file = vids[0]
        if video_file is None:
            continue

        true_bpm = parse_ubfc_ground_truth(gt_file)
        rel_id = str(folder.relative_to(ubfc_dir)) if folder != ubfc_dir else video_file.name
        tone, light = meta_map.get(folder.name, meta_map.get(rel_id, ("Unknown", "Unknown")))
        entries.append(
            GroundTruthEntry(
                video_id=rel_id,
                video_path=video_file,
                true_bpm=true_bpm,
                skin_tone=tone,
                lighting=light,
            )
        )

    if not entries:
        raise FileNotFoundError(
            f"No UBFC-rPPG subjects (vid.avi + ground_truth.txt/gtdump.xmp) found under {ubfc_dir}"
        )
    return entries


def evaluate_single_video(
    entry: GroundTruthEntry,
    *,
    disable_quality_gate: bool = False,
    window_sec: float = 12.0,
    dim_window_sec: float = 20.0,
    min_window_sec: float = 8.0,
) -> VideoPrediction:
    """Run full rPPG pipeline on one video and summarize Adaptive, GREEN, CHROM, POS."""
    if not entry.video_path.exists():
        return VideoPrediction(
            video=entry.video_id,
            true_bpm=entry.true_bpm,
            pred_adaptive=None,
            pred_green=None,
            pred_chrom=None,
            pred_pos=None,
            error_adaptive=None,
            abs_error_adaptive=None,
            chosen_method="",
            chosen_roi="",
            mean_confidence=0.0,
            usable_windows=0,
            total_windows=0,
            skin_tone=entry.skin_tone,
            lighting=entry.lighting,
            status="file_missing",
        )

    adaptive_bpms: List[float] = []
    confidences: List[float] = []
    methods_used: Dict[str, int] = {}
    rois_used: Dict[str, int] = {}
    per_method_bpms: Dict[str, List[float]] = {"GREEN": [], "CHROM": [], "POS": []}

    total_windows = 0
    usable_windows = 0
    last_eval_ts = -1.0
    last_status = "no_windows"

    with VideoSource(entry.video_path) as src, RPPGPipeline(
        window_sec=window_sec,
        dim_window_sec=dim_window_sec,
        min_window_sec=min_window_sec,
    ) as pipeline:
        if disable_quality_gate:
            pipeline.estimator.enable_quality_gating = False

        for pkt in src.frames():
            out = pipeline.process_frame(pkt.frame, pkt.timestamp)
            est = out.estimate

            if pkt.timestamp >= min_window_sec and (
                last_eval_ts < 0.0 or (pkt.timestamp - last_eval_ts) >= 1.0
            ):
                last_eval_ts = pkt.timestamp
                total_windows += 1
                last_status = est.status

                if est.bpm is not None and est.candidates:
                    usable_windows += 1
                    adaptive_bpms.append(float(est.bpm))
                    confidences.append(float(est.confidence))
                    if est.method:
                        methods_used[est.method] = methods_used.get(est.method, 0) + 1
                    if est.roi:
                        rois_used[est.roi] = rois_used.get(est.roi, 0) + 1

                    # Best-SNR ROI candidate per method on the exact same window
                    for m in ("GREEN", "CHROM", "POS"):
                        m_cands = [c for c in est.candidates if c.method == m]
                        if m_cands:
                            best_m = max(m_cands, key=lambda c: c.snr_db)
                            per_method_bpms[m].append(float(best_m.bpm))

    def _agg(vals: List[float]) -> Optional[float]:
        return float(np.median(vals)) if vals else None

    pred_adapt = _agg(adaptive_bpms)
    pred_green = _agg(per_method_bpms["GREEN"])
    pred_chrom = _agg(per_method_bpms["CHROM"])
    pred_pos = _agg(per_method_bpms["POS"])

    err = (pred_adapt - entry.true_bpm) if pred_adapt is not None else None
    abs_err = abs(err) if err is not None else None
    top_method = max(methods_used, key=methods_used.get) if methods_used else ""
    top_roi = max(rois_used, key=rois_used.get) if rois_used else ""
    mean_conf = float(np.mean(confidences)) if confidences else 0.0

    return VideoPrediction(
        video=entry.video_id,
        true_bpm=entry.true_bpm,
        pred_adaptive=pred_adapt,
        pred_green=pred_green,
        pred_chrom=pred_chrom,
        pred_pos=pred_pos,
        error_adaptive=err,
        abs_error_adaptive=abs_err,
        chosen_method=top_method,
        chosen_roi=top_roi,
        mean_confidence=mean_conf,
        usable_windows=usable_windows,
        total_windows=total_windows,
        skin_tone=entry.skin_tone,
        lighting=entry.lighting,
        status="ok" if pred_adapt is not None else last_status,
    )


def compute_grouped_metrics(
    predictions: Sequence[VideoPrediction],
) -> Tuple[List[AggregateMetrics], List[AggregateMetrics]]:
    """Compute Adaptive metrics grouped by skin_tone and by lighting."""
    def _group_by(attr: str) -> List[AggregateMetrics]:
        groups: Dict[str, List[VideoPrediction]] = {}
        for p in predictions:
            key = getattr(p, attr) or "Unknown"
            groups.setdefault(key, []).append(p)
        out: List[AggregateMetrics] = []
        for key in sorted(groups):
            rows = groups[key]
            out.append(
                compute_metrics(
                    [r.true_bpm for r in rows],
                    [r.pred_adaptive for r in rows],
                    label=key,
                )
            )
        return out

    return _group_by("skin_tone"), _group_by("lighting")


def compute_method_comparison(predictions: Sequence[VideoPrediction]) -> List[AggregateMetrics]:
    """Compare GREEN, CHROM, POS, and Adaptive across all evaluated videos."""
    trues = [p.true_bpm for p in predictions]
    return [
        compute_metrics(trues, [p.pred_green for p in predictions], label="GREEN"),
        compute_metrics(trues, [p.pred_chrom for p in predictions], label="CHROM"),
        compute_metrics(trues, [p.pred_pos for p in predictions], label="POS"),
        compute_metrics(trues, [p.pred_adaptive for p in predictions], label="Adaptive"),
    ]


def plot_scatter_pred_vs_true(
    predictions: Sequence[VideoPrediction],
    metrics: AggregateMetrics,
    output_path: Path,
) -> Path:
    """Save predicted-vs-true HR scatter plot with y=x and +/-5 BPM band."""
    valid = [p for p in predictions if p.pred_adaptive is not None]
    fig, ax = plt.subplots(figsize=(6.0, 5.5), dpi=130)

    if valid:
        tones = sorted({p.skin_tone for p in valid})
        cmap = plt.get_cmap("tab10")
        for idx, tone in enumerate(tones):
            sub = [p for p in valid if p.skin_tone == tone]
            xs = [p.true_bpm for p in sub]
            ys = [p.pred_adaptive for p in sub]
            ax.scatter(xs, ys, label=f"{tone} (n={len(sub)})", color=cmap(idx % 10), s=55, alpha=0.85)

        all_vals = [p.true_bpm for p in valid] + [p.pred_adaptive for p in valid if p.pred_adaptive is not None]
        lo = max(35.0, min(all_vals) - 8.0)
        hi = min(220.0, max(all_vals) + 8.0)
        grid = np.linspace(lo, hi, 100)
        ax.plot(grid, grid, "k--", linewidth=1.2, label="Identity (y = x)")
        ax.fill_between(grid, grid - 5.0, grid + 5.0, color="#90CAF9", alpha=0.25, label="±5 BPM band")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.legend(loc="upper left", fontsize=8)
        stats_txt = (
            f"N = {metrics.n_valid}\n"
            f"MAE = {metrics.mae:.2f} BPM\n"
            f"RMSE = {metrics.rmse:.2f} BPM\n"
            f"r = {metrics.pearson_r:.3f}\n"
            f"≤5 BPM = {metrics.within_5_pct:.1f}%"
        )
        ax.text(
            0.97,
            0.05,
            stats_txt,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )
    else:
        ax.text(0.5, 0.5, "No valid predictions to plot.", ha="center", va="center", transform=ax.transAxes)

    ax.set_title("Predicted vs. True Heart Rate (Adaptive rPPG)")
    ax.set_xlabel("True Heart Rate (BPM)")
    ax.set_ylabel("Predicted Heart Rate (BPM)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_bland_altman(
    predictions: Sequence[VideoPrediction],
    metrics: AggregateMetrics,
    output_path: Path,
) -> Path:
    """Save Bland-Altman agreement plot (mean vs. predicted - true)."""
    valid = [p for p in predictions if p.pred_adaptive is not None]
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=130)

    if valid:
        means = np.array([0.5 * (p.true_bpm + p.pred_adaptive) for p in valid], dtype=np.float64)
        diffs = np.array([p.pred_adaptive - p.true_bpm for p in valid], dtype=np.float64)
        bias = metrics.bias
        loa = 1.96 * metrics.loa_std

        ax.scatter(means, diffs, color="#1976D2", s=55, alpha=0.85)
        ax.axhline(bias, color="#D32F2F", linestyle="-", linewidth=1.4, label=f"Bias: {bias:+.2f} BPM")
        ax.axhline(
            bias + loa,
            color="#455A64",
            linestyle="--",
            linewidth=1.2,
            label=f"+1.96 SD: {bias + loa:+.2f} BPM",
        )
        ax.axhline(
            bias - loa,
            color="#455A64",
            linestyle="--",
            linewidth=1.2,
            label=f"-1.96 SD: {bias - loa:+.2f} BPM",
        )
        ax.axhline(0.0, color="#9E9E9E", linestyle=":", linewidth=1.0)
        ax.legend(loc="best", fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "No valid predictions to plot.", ha="center", va="center", transform=ax.transAxes)

    ax.set_title("Bland-Altman Plot (Predicted - True HR)")
    ax.set_xlabel("Mean of True and Predicted HR (BPM)")
    ax.set_ylabel("Difference: Predicted - True (BPM)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def save_evaluation_reports(
    predictions: Sequence[VideoPrediction],
    output_dir: Path,
) -> Dict[str, Path]:
    """Save per-video CSV, method comparison CSV, grouped MAE CSV, and both plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    per_video_path = output_dir / "per_video_results.csv"
    with per_video_path.open("w", newline="", encoding="utf-8") as fh:
        cols = [
            "video",
            "true_bpm",
            "pred_adaptive",
            "error_adaptive",
            "abs_error_adaptive",
            "pred_green",
            "pred_chrom",
            "pred_pos",
            "chosen_method",
            "chosen_roi",
            "mean_confidence",
            "usable_windows",
            "total_windows",
            "skin_tone",
            "lighting",
            "status",
        ]
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for p in predictions:
            writer.writerow(
                {
                    "video": p.video,
                    "true_bpm": round(p.true_bpm, 2),
                    "pred_adaptive": round(p.pred_adaptive, 2) if p.pred_adaptive is not None else "",
                    "error_adaptive": round(p.error_adaptive, 2) if p.error_adaptive is not None else "",
                    "abs_error_adaptive": round(p.abs_error_adaptive, 2) if p.abs_error_adaptive is not None else "",
                    "pred_green": round(p.pred_green, 2) if p.pred_green is not None else "",
                    "pred_chrom": round(p.pred_chrom, 2) if p.pred_chrom is not None else "",
                    "pred_pos": round(p.pred_pos, 2) if p.pred_pos is not None else "",
                    "chosen_method": p.chosen_method,
                    "chosen_roi": p.chosen_roi,
                    "mean_confidence": round(p.mean_confidence, 4),
                    "usable_windows": p.usable_windows,
                    "total_windows": p.total_windows,
                    "skin_tone": p.skin_tone,
                    "lighting": p.lighting,
                    "status": p.status,
                }
            )

    method_rows = compute_method_comparison(predictions)
    method_csv = output_dir / "method_comparison.csv"
    _write_metrics_csv(method_csv, "method", method_rows)

    tone_rows, light_rows = compute_grouped_metrics(predictions)
    grouped_csv = output_dir / "grouped_metrics.csv"
    with grouped_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["group_by", "group_value", "n_valid", "n_total", "mae", "rmse", "pearson_r", "within_5_pct"],
        )
        writer.writeheader()
        for gname, rows in (("skin_tone", tone_rows), ("lighting", light_rows)):
            for m in rows:
                writer.writerow(
                    {
                        "group_by": gname,
                        "group_value": m.label,
                        "n_valid": m.n_valid,
                        "n_total": m.n_total,
                        "mae": _fmt_num(m.mae),
                        "rmse": _fmt_num(m.rmse),
                        "pearson_r": _fmt_num(m.pearson_r),
                        "within_5_pct": _fmt_num(m.within_5_pct),
                    }
                )

    overall_adaptive = method_rows[-1]
    scatter_path = plot_scatter_pred_vs_true(predictions, overall_adaptive, output_dir / "scatter_pred_vs_true.png")
    ba_path = plot_bland_altman(predictions, overall_adaptive, output_dir / "bland_altman.png")

    return {
        "per_video_csv": per_video_path,
        "method_comparison_csv": method_csv,
        "grouped_metrics_csv": grouped_csv,
        "scatter_plot": scatter_path,
        "bland_altman_plot": ba_path,
    }


def _fmt_num(val: float) -> str:
    return f"{val:.3f}" if math.isfinite(val) else ""


def _write_metrics_csv(path: Path, key_col: str, rows: Sequence[AggregateMetrics]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[key_col, "n_valid", "n_total", "mae", "rmse", "pearson_r", "within_5_pct"],
        )
        writer.writeheader()
        for m in rows:
            writer.writerow(
                {
                    key_col: m.label,
                    "n_valid": m.n_valid,
                    "n_total": m.n_total,
                    "mae": _fmt_num(m.mae),
                    "rmse": _fmt_num(m.rmse),
                    "pearson_r": _fmt_num(m.pearson_r),
                    "within_5_pct": _fmt_num(m.within_5_pct),
                }
            )


def format_report(predictions: Sequence[VideoPrediction]) -> str:
    """Format per-video table, method comparison, and skin-tone/lighting MAE breakdown."""
    lines: List[str] = []
    lines.append("=== Per-Video Results (Adaptive) ===")
    lines.append(
        f"{'Video':28s} | {'True':>6s} | {'Pred':>6s} | {'Err':>7s} | {'Method/ROI':18s} | {'Tone':8s} | {'Light':7s} | {'Status'}"
    )
    lines.append("-" * 108)
    for p in predictions:
        pred_s = f"{p.pred_adaptive:6.1f}" if p.pred_adaptive is not None else "   ---"
        err_s = f"{p.error_adaptive:+7.2f}" if p.error_adaptive is not None else "    ---"
        mr = f"{p.chosen_method}/{p.chosen_roi}" if p.chosen_method else "---"
        lines.append(
            f"{p.video[:28]:28s} | {p.true_bpm:6.1f} | {pred_s} | {err_s} | {mr[:18]:18s} | "
            f"{p.skin_tone[:8]:8s} | {p.lighting[:7]:7s} | {p.status}"
        )

    lines.append("\n=== Method Comparison (GREEN vs CHROM vs POS vs Adaptive) ===")
    lines.append(f"{'Method':10s} | {'N':>5s} | {'MAE':>7s} | {'RMSE':>7s} | {'Pearson r':>9s} | {'<=5 BPM %':>9s}")
    lines.append("-" * 62)
    for m in compute_method_comparison(predictions):
        r_s = f"{m.pearson_r:9.3f}" if math.isfinite(m.pearson_r) else "      nan"
        mae_s = f"{m.mae:7.2f}" if math.isfinite(m.mae) else "    nan"
        rmse_s = f"{m.rmse:7.2f}" if math.isfinite(m.rmse) else "    nan"
        w5_s = f"{m.within_5_pct:8.1f}%" if math.isfinite(m.within_5_pct) else "      nan"
        lines.append(f"{m.label:10s} | {m.n_valid:2d}/{m.n_total:<2d} | {mae_s} | {rmse_s} | {r_s} | {w5_s}")

    tone_rows, light_rows = compute_grouped_metrics(predictions)
    for title, rows in (("MAE by Skin Tone", tone_rows), ("MAE by Lighting Condition", light_rows)):
        lines.append(f"\n=== {title} ===")
        lines.append(f"{'Group':14s} | {'N':>5s} | {'MAE':>7s} | {'RMSE':>7s} | {'<=5 BPM %':>9s}")
        lines.append("-" * 52)
        for m in rows:
            mae_s = f"{m.mae:7.2f}" if math.isfinite(m.mae) else "    nan"
            rmse_s = f"{m.rmse:7.2f}" if math.isfinite(m.rmse) else "    nan"
            w5_s = f"{m.within_5_pct:8.1f}%" if math.isfinite(m.within_5_pct) else "      nan"
            lines.append(f"{m.label[:14]:14s} | {m.n_valid:2d}/{m.n_total:<2d} | {mae_s} | {rmse_s} | {w5_s}")

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate rPPG heart-rate accuracy on datasets.")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Folder of videos + ground_truth.csv.")
    parser.add_argument("--csv", type=Path, default=None, help="Explicit path to ground_truth.csv.")
    parser.add_argument("--ubfc-dir", type=Path, default=None, help="Root folder of UBFC-rPPG dataset.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="Optional metadata CSV for UBFC.")
    parser.add_argument("--init-csv", action="store_true", help="Create a starter ground_truth.csv template in --dataset-dir.")
    parser.add_argument("--output-dir", type=Path, default=Path("eval_results"), help="Output directory for CSVs and plots.")
    parser.add_argument("--disable-quality-gate", action="store_true", help="Report BPM even on unstable/dim clips.")
    args = parser.parse_args(argv)

    if args.init_csv:
        if args.dataset_dir is None:
            parser.error("--init-csv requires --dataset-dir")
        out = create_ground_truth_template(args.dataset_dir, args.csv)
        print(f"Created template CSV at: {out}")
        return 0

    if args.ubfc_dir is not None:
        entries = load_ubfc_dataset(args.ubfc_dir, metadata_csv=args.metadata_csv)
    elif args.dataset_dir is not None:
        entries = load_folder_ground_truth(args.dataset_dir, csv_path=args.csv)
    else:
        parser.error("Provide either --dataset-dir or --ubfc-dir (or --init-csv).")

    predictions = [
        evaluate_single_video(entry, disable_quality_gate=args.disable_quality_gate)
        for entry in entries
    ]
    print(format_report(predictions))
    outputs = save_evaluation_reports(predictions, args.output_dir)
    print("\nSaved evaluation artifacts:")
    for key, path in outputs.items():
        print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
