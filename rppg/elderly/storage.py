"""Thread-safe local SQLite WAL storage for Passive Elderly Wellness & Safety Monitoring.

Stores only real measured readings, timestamps, validity status, consent flag, and
future posture/incident records without ever inventing placeholder BPM values or
exposing camera credentials.
"""

from __future__ import annotations

import math
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def default_elderly_db_path(repo_root: Path) -> Path:
    """Return local SQLite WAL database path for Elderly / Home Monitoring."""
    return repo_root / "sessions" / "elderly_monitoring.db"


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open SQLite connection configured with WAL concurrency and required tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")

    # Table 1: Valid and rejected/missed heart-rate measurement timeline
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS elderly_measurements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            date TEXT NOT NULL,
            epoch REAL NOT NULL,
            bpm REAL,
            signal_confidence REAL,
            confidence_label TEXT NOT NULL DEFAULT '',
            duration_sec REAL NOT NULL DEFAULT 0.0,
            motion_state TEXT NOT NULL DEFAULT 'UNKNOWN',
            camera_source TEXT NOT NULL DEFAULT '',
            is_valid INTEGER NOT NULL DEFAULT 0,
            rejection_reason TEXT NOT NULL DEFAULT '',
            respiratory_bpm REAL
        );
        """
    )

    # Table 2: Key-value consent and persistent runtime metadata (never stores passwords)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS elderly_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL DEFAULT '',
            updated_epoch REAL NOT NULL DEFAULT 0.0
        );
        """
    )

    # Table 3: Caregiver incidents (heart rate, inactivity, fall, camera disconnection)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS elderly_incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            incident_id TEXT UNIQUE,
            incident_type TEXT NOT NULL,
            detected_at TEXT NOT NULL,
            detected_epoch REAL NOT NULL,
            measurement_value TEXT NOT NULL DEFAULT '',
            signal_quality TEXT NOT NULL DEFAULT '',
            notification_status TEXT NOT NULL DEFAULT 'New',
            status TEXT NOT NULL DEFAULT 'New',
            acknowledged_at TEXT NOT NULL DEFAULT '',
            resolved_at TEXT NOT NULL DEFAULT ''
        );
        """
    )

    # Table 4: Movement / posture duration log rows
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS elderly_activity_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            epoch REAL NOT NULL,
            activity_state TEXT NOT NULL,
            duration_sec REAL NOT NULL DEFAULT 0.0,
            is_reliable INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    return conn


def get_consent_state(db_path: Path) -> bool:
    """Return True if informed monitoring consent has been granted locally."""
    if not db_path.exists():
        return False
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT value FROM elderly_meta WHERE key = 'consent_granted'"
        ).fetchone()
        return bool(row and row["value"] == "1")
    finally:
        conn.close()


def set_consent_state(db_path: Path, granted: bool) -> None:
    """Persist informed camera monitoring consent locally."""
    conn = _connect(db_path)
    try:
        now = time.time()
        conn.execute(
            """
            INSERT INTO elderly_meta (key, value, updated_epoch)
            VALUES ('consent_granted', ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_epoch = excluded.updated_epoch
            """,
            ("1" if granted else "0", now),
        )
    finally:
        conn.close()


def append_elderly_measurement(
    db_path: Path,
    *,
    bpm: Optional[float],
    signal_confidence: Optional[float],
    confidence_label: str = "",
    duration_sec: float = 0.0,
    motion_state: str = "UNKNOWN",
    camera_source: str = "",
    is_valid: bool = True,
    rejection_reason: str = "",
    respiratory_bpm: Optional[float] = None,
    epoch_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Store one real valid or rejected/missed check-in row into SQLite."""
    now_ep = float(epoch_s if epoch_s is not None else time.time())
    dt = datetime.fromtimestamp(now_ep)
    ts_str = dt.strftime("%Y-%m-%d %H:%M:%S")
    date_str = dt.strftime("%Y-%m-%d")

    clean_bpm: Optional[float] = None
    if is_valid and bpm is not None and math.isfinite(bpm):
        clean_bpm = round(float(bpm), 1)
    elif not is_valid:
        # Never store an invalid/missed reading as zero BPM
        clean_bpm = None

    clean_conf = (
        round(float(signal_confidence), 3)
        if signal_confidence is not None and math.isfinite(signal_confidence)
        else None
    )
    clean_resp = (
        round(float(respiratory_bpm), 1)
        if respiratory_bpm is not None and math.isfinite(respiratory_bpm)
        else None
    )

    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO elderly_measurements (
                timestamp, date, epoch, bpm, signal_confidence, confidence_label,
                duration_sec, motion_state, camera_source, is_valid, rejection_reason, respiratory_bpm
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_str,
                date_str,
                now_ep,
                clean_bpm,
                clean_conf,
                str(confidence_label or ""),
                round(max(0.0, float(duration_sec)), 1),
                str(motion_state or "UNKNOWN"),
                str(camera_source or ""),
                1 if (is_valid and clean_bpm is not None) else 0,
                str(rejection_reason or ""),
                clean_resp,
            ),
        )
    finally:
        conn.close()

    return {
        "timestamp": ts_str,
        "date": date_str,
        "epoch": now_ep,
        "bpm": clean_bpm,
        "signal_confidence": clean_conf,
        "confidence_label": confidence_label,
        "is_valid": bool(is_valid and clean_bpm is not None),
        "rejection_reason": rejection_reason,
    }


def load_today_measurements(db_path: Path, *, today_date: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load all today's measurement rows (valid and missed) ordered chronologically."""
    day_str = today_date or datetime.now().strftime("%Y-%m-%d")
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM elderly_measurements WHERE date = ? ORDER BY epoch ASC, id ASC",
            (day_str,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def load_overview_metrics(db_path: Path, *, today_date: Optional[str] = None) -> Dict[str, Any]:
    """Compute Phase 1 Overview and Wellness Timeline stats strictly from stored data."""
    day_str = today_date or datetime.now().strftime("%Y-%m-%d")
    conn = _connect(db_path)
    try:
        latest_valid = conn.execute(
            """
            SELECT timestamp, bpm, signal_confidence, confidence_label
            FROM elderly_measurements
            WHERE is_valid = 1 AND bpm IS NOT NULL
            ORDER BY epoch DESC, id DESC
            LIMIT 1
            """
        ).fetchone()

        today_rows = conn.execute(
            """
            SELECT timestamp, epoch, bpm, signal_confidence, confidence_label, is_valid, rejection_reason
            FROM elderly_measurements
            WHERE date = ?
            ORDER BY epoch ASC, id ASC
            """,
            (day_str,),
        ).fetchall()

        act_row = conn.execute(
            """
            SELECT COALESCE(SUM(duration_sec), 0.0) AS total_sec
            FROM elderly_activity_log
            WHERE date = ? AND activity_state = 'ACTIVE' AND is_reliable = 1
            """,
            (day_str,),
        ).fetchone()

        notif_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM elderly_incidents
            WHERE notification_status IN ('Notification Sent', 'Notification Simulated')
            """
        ).fetchone()
    finally:
        conn.close()

    valid_today = [dict(r) for r in today_rows if r["is_valid"] == 1 and r["bpm"] is not None]
    missed_today = [dict(r) for r in today_rows if r["is_valid"] == 0]

    latest_bpm: Optional[float] = float(latest_valid["bpm"]) if latest_valid else None
    latest_ts: Optional[str] = str(latest_valid["timestamp"]) if latest_valid else None
    latest_conf: Optional[float] = (
        float(latest_valid["signal_confidence"])
        if latest_valid and latest_valid["signal_confidence"] is not None
        else None
    )
    latest_conf_label: str = str(latest_valid["confidence_label"]) if latest_valid else ""

    daily_mean_bpm: Optional[float] = None
    if valid_today:
        daily_mean_bpm = round(sum(float(r["bpm"]) for r in valid_today) / len(valid_today), 1)

    return {
        "date": day_str,
        "latest_valid_bpm": latest_bpm,
        "last_measurement_timestamp": latest_ts,
        "last_signal_confidence": latest_conf,
        "last_signal_quality_label": latest_conf_label,
        "daily_mean_bpm": daily_mean_bpm,
        "successful_today_count": len(valid_today),
        "missed_today_count": len(missed_today),
        "total_active_movement_sec": float(act_row["total_sec"]) if act_row else 0.0,
        "caregiver_notifications_count": int(notif_row["cnt"]) if notif_row else 0,
        "today_valid_points": valid_today,
        "today_all_rows": [dict(r) for r in today_rows],
    }


def append_activity_duration(
    db_path: Path,
    *,
    activity_state: str,
    duration_sec: float,
    is_reliable: bool,
    epoch_s: Optional[float] = None,
) -> None:
    """Persist verified movement / activity duration into elderly_activity_log."""
    dur = float(duration_sec)
    if not math.isfinite(dur) or dur <= 0.0:
        return
    ep = float(epoch_s if epoch_s is not None else time.time())
    dt = datetime.fromtimestamp(ep)
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO elderly_activity_log (date, timestamp, epoch, activity_state, duration_sec, is_reliable)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                dt.strftime("%Y-%m-%d"),
                dt.strftime("%Y-%m-%d %H:%M:%S"),
                ep,
                str(activity_state),
                round(dur, 2),
                1 if is_reliable else 0,
            ),
        )
    finally:
        conn.close()


def record_elderly_incident(
    db_path: Path,
    *,
    incident_type: str,
    measurement_value: str = "",
    signal_quality: str = "",
    notification_status: str = "New",
    epoch_s: Optional[float] = None,
) -> str:
    """Insert a new caregiver incident row cleanly without duplicate IDs."""
    ep = float(epoch_s if epoch_s is not None else time.time())
    dt = datetime.fromtimestamp(ep)
    inc_id = f"INC-{int(ep * 1000)}"
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO elderly_incidents (
                incident_id, incident_type, detected_at, detected_epoch,
                measurement_value, signal_quality, notification_status, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'New')
            """,
            (
                inc_id,
                str(incident_type),
                dt.strftime("%Y-%m-%d %H:%M:%S"),
                ep,
                str(measurement_value),
                str(signal_quality),
                str(notification_status),
            ),
        )
    finally:
        conn.close()
    return inc_id


def list_active_incidents(db_path: Path) -> List[Dict[str, Any]]:
    """Return unresolved incidents (excluding Resolved and Invalidated), newest first."""
    if not db_path.exists():
        return []
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT * FROM elderly_incidents
            WHERE status NOT IN ('Resolved', 'Invalidated')
            ORDER BY detected_epoch DESC, id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def list_all_incidents(db_path: Path, *, limit: int = 50) -> List[Dict[str, Any]]:
    """Return latest caregiver incidents regardless of resolution state."""
    if not db_path.exists():
        return []
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM elderly_incidents ORDER BY detected_epoch DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def update_incident_status(
    db_path: Path,
    incident_id: str,
    new_status: str,
    *,
    epoch_s: Optional[float] = None,
) -> None:
    """Update incident status (New, Notification Simulated/Sent, Acknowledged, Resolved, Invalidated)."""
    ep = float(epoch_s if epoch_s is not None else time.time())
    ts_str = datetime.fromtimestamp(ep).strftime("%Y-%m-%d %H:%M:%S")
    conn = _connect(db_path)
    try:
        if new_status == "Acknowledged":
            conn.execute(
                "UPDATE elderly_incidents SET status = 'Acknowledged', acknowledged_at = ? WHERE incident_id = ?",
                (ts_str, str(incident_id)),
            )
        elif new_status in ("Resolved", "Invalidated"):
            conn.execute(
                "UPDATE elderly_incidents SET status = ?, resolved_at = ? WHERE incident_id = ?",
                (str(new_status), ts_str, str(incident_id)),
            )
        else:
            conn.execute(
                "UPDATE elderly_incidents SET status = ? WHERE incident_id = ?",
                (str(new_status), str(incident_id)),
            )
    finally:
        conn.close()


def load_measurements_window(
    db_path: Path,
    *,
    days_back: int = 30,
    now_epoch: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Load stored measurement rows within the last N days ordered chronologically."""
    if not db_path.exists():
        return []
    now = float(now_epoch if now_epoch is not None else time.time())
    cutoff = now - max(1.0, float(days_back)) * 86400.0
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT * FROM elderly_measurements
            WHERE epoch >= ?
            ORDER BY epoch ASC, id ASC
            """,
            (cutoff,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_latest_incident_epoch(db_path: Path, incident_type: str) -> Optional[float]:
    """Return epoch timestamp of most recent incident matching incident_type (for cooldowns)."""
    if not db_path.exists():
        return None
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT detected_epoch FROM elderly_incidents
            WHERE incident_type = ?
            ORDER BY detected_epoch DESC, id DESC
            LIMIT 1
            """,
            (str(incident_type),),
        ).fetchone()
        return float(row["detected_epoch"]) if row and row["detected_epoch"] is not None else None
    finally:
        conn.close()
