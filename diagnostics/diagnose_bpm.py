"""Diagnostic script for testing BPM estimation bias across 60..130 BPM with 18 FPS jitter."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Allow running directly as `python diagnostics/diagnose_bpm.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rppg.estimator import HeartRateEstimator


def generate_jittered_pulse_frames(
    true_bpm: float,
    *,
    duration_sec: float = 22.0,
    mean_fps: float = 18.0,
    fps_jitter_std_s: float = 0.012,
    noise_std: float = 0.45,
    drift_strength: float = 0.14,
    edge_drift_amp: float = 0.015,
    match_background_to_drift: bool = False,
    seed: int = 42,
) -> Tuple[List[float], List[Dict[str, Tuple[float, float, float]]], List[Tuple[float, float, float]]]:
    """Generate irregular (~18 FPS jittered) synthetic skin + background RGB traces.

    Includes:
    - Slow non-linear lighting drift (quadratic ramp + 0.25 Hz & 0.62 Hz drift)
    - Optional residual low-frequency facial brightness sway near 0.72 Hz / 0.78 Hz
    - Physiological PPG pulse (fundamental f0 + realistic 2*f0 dicrotic harmonic)
    - Additive RGB sensor noise
    """
    rng = np.random.default_rng(seed)

    timestamps: List[float] = [0.0]
    base_dt = 1.0 / mean_fps
    while timestamps[-1] < duration_sec:
        dt = float(np.clip(base_dt + rng.normal(0.0, fps_jitter_std_s), 0.015, 0.15))
        timestamps.append(timestamps[-1] + dt)

    f0 = true_bpm / 60.0
    base_skin = np.array([172.0, 132.0, 108.0], dtype=np.float64)
    # Realistic green-dominant absorption weights in RGB order (~0.4% modulation)
    pulse_weights = np.array([-0.25, -1.0, -0.45], dtype=np.float64) * 0.004

    bg_base = np.array([140.0, 142.0, 145.0], dtype=np.float64)

    roi_frames: List[Dict[str, Tuple[float, float, float]]] = []
    bg_frames: List[Tuple[float, float, float]] = []

    for t in timestamps:
        # Nonlinear low-frequency ambient drift + edge drift near 0.72 Hz / 0.77 Hz
        drift_wave = (
            1.0
            + drift_strength * (0.05 * (t / duration_sec) ** 2 + 0.6 * np.sin(2.0 * np.pi * 0.28 * t))
            + edge_drift_amp * np.sin(2.0 * np.pi * 0.76 * t + 0.3)
        )
        # Cardiac pulse with fundamental f0 and second harmonic 2*f0
        pulse = 0.80 * np.sin(2.0 * np.pi * f0 * t) + 0.28 * np.sin(2.0 * np.pi * 2.0 * f0 * t + 0.4)

        if match_background_to_drift:
            bg_vec = bg_base * drift_wave + rng.normal(0.0, 0.15, size=3)
        else:
            bg_vec = bg_base * (1.0 + 0.5 * edge_drift_amp * np.sin(2.0 * np.pi * 0.76 * t)) + rng.normal(0.0, 0.2, size=3)
        bg_vec = np.clip(bg_vec, 5.0, 250.0)
        bg_frames.append((float(bg_vec[0]), float(bg_vec[1]), float(bg_vec[2])))

        roi_dict: Dict[str, Tuple[float, float, float]] = {}
        for roi_name in ("forehead", "left_cheek", "right_cheek"):
            skin_vec = base_skin * drift_wave * (1.0 + pulse * pulse_weights) + rng.normal(0.0, noise_std, size=3)
            skin_vec = np.clip(skin_vec, 5.0, 250.0)
            roi_dict[roi_name] = (float(skin_vec[0]), float(skin_vec[1]), float(skin_vec[2]))
        roi_frames.append(roi_dict)

    return timestamps, roi_frames, bg_frames


def run_diagnostic(
    rates: Sequence[float] = (60.0, 72.0, 90.0, 110.0, 130.0),
) -> List[Tuple[float, Optional[float], Optional[float], str]]:
    """Run synthetic 18-FPS jittered pulses through HeartRateEstimator and print a table."""
    results: List[Tuple[float, Optional[float], Optional[float], str]] = []
    print(f"{'True BPM':>10} | {'Est BPM':>10} | {'Error':>10} | {'Conf':>6} | {'Method/ROI':<20}")
    print("-" * 70)

    for idx, true_bpm in enumerate(rates):
        timestamps, roi_frames, bg_frames = generate_jittered_pulse_frames(
            true_bpm,
            seed=100 + idx,
        )
        est = HeartRateEstimator(enable_quality_gating=False)
        last_out = None
        for t, roi_dict, bg_rgb in zip(timestamps, roi_frames, bg_frames):
            last_out = est.update_rgb(t, roi_dict, bg_rgb=bg_rgb)

        est_bpm = last_out.bpm if last_out is not None else None
        conf = last_out.confidence if last_out is not None else 0.0
        err = (est_bpm - true_bpm) if est_bpm is not None else None
        tag = (
            f"{last_out.method}/{last_out.roi}"
            if (last_out is not None and last_out.method and last_out.roi)
            else (last_out.status if last_out is not None else "none")
        )
        est_s = f"{est_bpm:.2f}" if est_bpm is not None else "None"
        err_s = f"{err:+.2f}" if err is not None else "N/A"
        print(f"{true_bpm:10.1f} | {est_s:>10} | {err_s:>10} | {conf:6.2f} | {tag:<20}")
        results.append((true_bpm, est_bpm, err, tag))

    valid_errs = [e for _, _, e, _ in results if e is not None]
    if valid_errs:
        mean_bias = float(np.mean(valid_errs))
        max_abs_err = float(np.max(np.abs(valid_errs)))
        low_biased = sum(1 for _, est_b, _, _ in results if est_b is not None and est_b < 65.0)
        print("-" * 70)
        print(
            f"Mean signed bias: {mean_bias:+.2f} BPM | Max |error|: {max_abs_err:.2f} BPM | "
            f"Low-end bias (<65 BPM count): {low_biased}/{len(rates)}"
        )
    return results


if __name__ == "__main__":
    run_diagnostic()
