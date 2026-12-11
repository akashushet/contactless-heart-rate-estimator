"""Thread- and multi-session-safe shared live vital storage (SQLite WAL) per Appointment ID."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

MEASUREMENT_STATUSES = (
    "Waiting for Patient",
    "Camera Initializing",
    "Calibrating",
    "Recording",
    "Completed",
    "Stopped",
    "Signal Unstable",
)


def default_live_db_path(repo_root: Path) -> Path:
    """Return path to shared SQLite WAL database for live Telemedicine telemetry."""
    return repo_root / "sessions" / "telemedicine_live.db"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS live_vitals (
            appointment_id TEXT PRIMARY KEY,
            room_id TEXT NOT NULL,
            patient_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            consent_granted INTEGER NOT NULL DEFAULT 0,
            camera_status TEXT NOT NULL DEFAULT 'Off',
            face_detected INTEGER NOT NULL DEFAULT 0,
            lighting_status TEXT NOT NULL DEFAULT 'Unknown',
            current_bpm REAL,
            average_bpm REAL,
            minimum_bpm REAL,
            maximum_bpm REAL,
            signal_quality_pct REAL NOT NULL DEFAULT 0.0,
            signal_quality_status TEXT NOT NULL DEFAULT 'Poor',
            snr_db REAL,
            measurement_status TEXT NOT NULL DEFAULT 'Waiting for Patient',
            progress_ratio REAL NOT NULL DEFAULT 0.0,
            clean_seconds REAL NOT NULL DEFAULT 0.0,
            elapsed_seconds REAL NOT NULL DEFAULT 0.0,
            remaining_seconds REAL NOT NULL DEFAULT 30.0,
            fps REAL,
            method_used TEXT NOT NULL DEFAULT '',
            roi_used TEXT NOT NULL DEFAULT '',
            breathing_bpm REAL,
            hrv_rmssd_ms REAL,
            waveform_timestamps_json TEXT NOT NULL DEFAULT '[]',
            waveform_values_json TEXT NOT NULL DEFAULT '[]',
            guidance_message TEXT NOT NULL DEFAULT '',
            updated_epoch REAL NOT NULL DEFAULT 0.0,
            updated_at TEXT NOT NULL DEFAULT ''
        );
        """
    )
    return conn


def _downsample_waveform(
    timestamps: Optional[np.ndarray],
    values: Optional[np.ndarray],
    max_points: int = 220,
) -> tuple[list[float], list[float]]:
    if timestamps is None or values is None:
        return [], []
    t_arr = np.asarray(timestamps, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    if t_arr.ndim != 1 or v_arr.ndim != 1 or t_arr.size < 4 or t_arr.size != v_arr.size:
        return [], []
    if t_arr.size > max_points:
        step = max(1, t_arr.size // max_points)
        t_arr = t_arr[-max_points * step :: step]
        v_arr = v_arr[-max_points * step :: step]
    return [round(float(x), 3) for x in t_arr], [round(float(y), 5) for y in v_arr]


def publish_patient_vitals(
    db_path: Path,
    *,
    appointment_id: str,
    room_id: str,
    patient_id: str,
    session_id: str = "",
    consent_granted: bool = True,
    camera_status: str = "Active",
    face_detected: bool = False,
    lighting_status: str = "Unknown",
    current_bpm: Optional[float] = None,
    average_bpm: Optional[float] = None,
    minimum_bpm: Optional[float] = None,
    maximum_bpm: Optional[float] = None,
    signal_quality_pct: float = 0.0,
    signal_quality_status: str = "Poor",
    snr_db: Optional[float] = None,
    measurement_status: str = "Calibrating",
    progress_ratio: float = 0.0,
    clean_seconds: float = 0.0,
    elapsed_seconds: float = 0.0,
    remaining_seconds: float = 30.0,
    fps: Optional[float] = None,
    method_used: str = "",
    roi_used: str = "",
    breathing_bpm: Optional[float] = None,
    hrv_rmssd_ms: Optional[float] = None,
    waveform_timestamps: Optional[np.ndarray] = None,
    waveform_values: Optional[np.ndarray] = None,
    guidance_message: str = "",
    updated_epoch: Optional[float] = None,
    updated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Upsert appointment-scoped patient live vitals so doctor sessions can poll them in real time."""
    if not appointment_id:
        raise ValueError("appointment_id is required")

    ts_list, val_list = _downsample_waveform(waveform_timestamps, waveform_values)
    now_dt = datetime.now()
    now_epoch = float(updated_epoch) if updated_epoch is not None else now_dt.timestamp()
    now_str = updated_at or now_dt.strftime("%Y-%m-%d %H:%M:%S")
    status_clean = measurement_status if measurement_status in MEASUREMENT_STATUSES else "Waiting for Patient"

    row_tuple = (
        str(appointment_id),
        str(room_id),
        str(patient_id),
        str(session_id),
        1 if consent_granted else 0,
        str(camera_status),
        1 if face_detected else 0,
        str(lighting_status),
        round(float(current_bpm), 2) if current_bpm is not None else None,
        round(float(average_bpm), 2) if average_bpm is not None else None,
        round(float(minimum_bpm), 2) if minimum_bpm is not None else None,
        round(float(maximum_bpm), 2) if maximum_bpm is not None else None,
        round(float(signal_quality_pct), 1),
        str(signal_quality_status),
        round(float(snr_db), 2) if snr_db is not None else None,
        status_clean,
        float(np.clip(progress_ratio, 0.0, 1.0)),
        round(float(clean_seconds), 2),
        round(float(elapsed_seconds), 2),
        round(float(max(0.0, remaining_seconds)), 2),
        round(float(fps), 1) if fps is not None else None,
        str(method_used or ""),
        str(roi_used or ""),
        round(float(breathing_bpm), 1) if breathing_bpm is not None else None,
        round(float(hrv_rmssd_ms), 1) if hrv_rmssd_ms is not None else None,
        json.dumps(ts_list),
        json.dumps(val_list),
        str(guidance_message or ""),
        now_epoch,
        now_str,
    )

    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO live_vitals (
                appointment_id, room_id, patient_id, session_id, consent_granted,
                camera_status, face_detected, lighting_status,
                current_bpm, average_bpm, minimum_bpm, maximum_bpm,
                signal_quality_pct, signal_quality_status, snr_db,
                measurement_status, progress_ratio, clean_seconds, elapsed_seconds, remaining_seconds,
                fps, method_used, roi_used, breathing_bpm, hrv_rmssd_ms,
                waveform_timestamps_json, waveform_values_json, guidance_message,
                updated_epoch, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(appointment_id) DO UPDATE SET
                room_id=excluded.room_id,
                patient_id=excluded.patient_id,
                session_id=excluded.session_id,
                consent_granted=excluded.consent_granted,
                camera_status=excluded.camera_status,
                face_detected=excluded.face_detected,
                lighting_status=excluded.lighting_status,
                current_bpm=excluded.current_bpm,
                average_bpm=excluded.average_bpm,
                minimum_bpm=excluded.minimum_bpm,
                maximum_bpm=excluded.maximum_bpm,
                signal_quality_pct=excluded.signal_quality_pct,
                signal_quality_status=excluded.signal_quality_status,
                snr_db=excluded.snr_db,
                measurement_status=excluded.measurement_status,
                progress_ratio=excluded.progress_ratio,
                clean_seconds=excluded.clean_seconds,
                elapsed_seconds=excluded.elapsed_seconds,
                remaining_seconds=excluded.remaining_seconds,
                fps=excluded.fps,
                method_used=excluded.method_used,
                roi_used=excluded.roi_used,
                breathing_bpm=excluded.breathing_bpm,
                hrv_rmssd_ms=excluded.hrv_rmssd_ms,
                waveform_timestamps_json=excluded.waveform_timestamps_json,
                waveform_values_json=excluded.waveform_values_json,
                guidance_message=excluded.guidance_message,
                updated_epoch=excluded.updated_epoch,
                updated_at=excluded.updated_at;
            """,
            row_tuple,
        )
    finally:
        conn.close()

    return {
        "appointment_id": appointment_id,
        "room_id": room_id,
        "patient_id": patient_id,
        "measurement_status": status_clean,
        "updated_at": now_str,
    }


def update_patient_consent(
    db_path: Path,
    *,
    appointment_id: str,
    room_id: str,
    patient_id: str,
    consent_granted: bool,
) -> None:
    """Sync patient consent flag immediately without overwriting ongoing/completed vitals."""
    if not appointment_id:
        return
    now_dt = datetime.now()
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO live_vitals (
                appointment_id, room_id, patient_id, session_id, consent_granted,
                camera_status, measurement_status, updated_epoch, updated_at
            ) VALUES (?, ?, ?, '', ?, 'Off', 'Waiting for Patient', ?, ?)
            ON CONFLICT(appointment_id) DO UPDATE SET
                consent_granted=excluded.consent_granted,
                updated_epoch=excluded.updated_epoch,
                updated_at=excluded.updated_at;
            """,
            (
                str(appointment_id),
                str(room_id),
                str(patient_id),
                1 if consent_granted else 0,
                now_dt.timestamp(),
                now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
    finally:
        conn.close()


def read_appointment_vitals(db_path: Path, appointment_id: str) -> Optional[Dict[str, Any]]:
    """Read the latest shared vital telemetry strictly for the given appointment_id."""
    if not appointment_id or not db_path.exists():
        return None
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "SELECT * FROM live_vitals WHERE appointment_id = ? LIMIT 1;",
            (str(appointment_id),),
        )
        row = cur.fetchone()
        if row is None:
            return None
        d = dict(row)
        try:
            ts_raw = json.loads(d.pop("waveform_timestamps_json", "[]") or "[]")
            val_raw = json.loads(d.pop("waveform_values_json", "[]") or "[]")
        except json.JSONDecodeError:
            ts_raw, val_raw = [], []
        d["waveform_timestamps"] = np.asarray(ts_raw, dtype=np.float64)
        d["waveform_values"] = np.asarray(val_raw, dtype=np.float64)
        d["consent_granted"] = bool(d.get("consent_granted"))
        d["face_detected"] = bool(d.get("face_detected"))
        return d
    except sqlite3.Error:
        return None
    finally:
        conn.close()
