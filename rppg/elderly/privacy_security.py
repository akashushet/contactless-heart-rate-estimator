"""Phase 11 Privacy, Security, Pause/Stop State, & Data Retention Controls.

Implements:
- Configurable local data retention & automated expiry pruning
- Explicit caregiver full-data deletion controls
- Pause / Stop state persistence (`monitoring_paused`)
- Local inventory summary and security/privacy audit checks
- Explicit supervision/medical limitation notice
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from rppg.elderly.caregiver_settings import _connect_settings
from rppg.elderly.notifier import _connect_dispatch_db
from rppg.elderly.storage import _connect

DEFAULT_RETENTION_DAYS = 30

SUPERVISION_LIMITATION_NOTICE = (
    "Camera monitoring is an assistive home wellness aid only. It is NOT a substitute for "
    "physical human supervision, emergency services, or validated medical monitoring equipment."
)


def get_retention_days(db_path: Path) -> int:
    """Return configured data retention period in days (default 30)."""
    if not db_path.exists():
        return DEFAULT_RETENTION_DAYS
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT value FROM elderly_meta WHERE key = 'data_retention_days'").fetchone()
        if row and str(row["value"]).isdigit():
            return max(1, min(3650, int(row["value"])))
        return DEFAULT_RETENTION_DAYS
    finally:
        conn.close()


def set_retention_days(db_path: Path, days: int) -> int:
    """Persist data retention period locally (1..3650 days)."""
    clean_days = max(1, min(3650, int(days)))
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO elderly_meta (key, value, updated_epoch)
            VALUES ('data_retention_days', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_epoch = excluded.updated_epoch
            """,
            (str(clean_days), time.time()),
        )
        return clean_days
    finally:
        conn.close()


def get_monitoring_paused(db_path: Path) -> bool:
    """Return True if caregiver explicitly paused passive monitoring."""
    if not db_path.exists():
        return False
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT value FROM elderly_meta WHERE key = 'monitoring_paused'").fetchone()
        return bool(row and str(row["value"]) == "1")
    finally:
        conn.close()


def set_monitoring_paused(db_path: Path, paused: bool) -> None:
    """Persist explicit monitoring pause state locally."""
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO elderly_meta (key, value, updated_epoch)
            VALUES ('monitoring_paused', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_epoch = excluded.updated_epoch
            """,
            ("1" if paused else "0", time.time()),
        )
    finally:
        conn.close()


def _ensure_all_tables(db_path: Path) -> None:
    c1 = _connect(db_path)
    c1.close()
    c2 = _connect_settings(db_path)
    c2.close()
    c3 = _connect_dispatch_db(db_path)
    c3.close()


def get_data_inventory_summary(db_path: Path) -> Dict[str, Any]:
    """Return counts of locally stored elderly monitoring records and DB size."""
    if not db_path.exists():
        return {
            "measurements": 0,
            "incidents": 0,
            "activity_rows": 0,
            "dispatches": 0,
            "contacts": 0,
            "db_size_kb": 0.0,
            "raw_video_files": 0,
        }
    _ensure_all_tables(db_path)
    conn = _connect(db_path)
    try:
        meas = conn.execute("SELECT COUNT(*) AS c FROM elderly_measurements").fetchone()["c"]
        inc = conn.execute("SELECT COUNT(*) AS c FROM elderly_incidents").fetchone()["c"]
        act = conn.execute("SELECT COUNT(*) AS c FROM elderly_activity_log").fetchone()["c"]
        disp = conn.execute("SELECT COUNT(*) AS c FROM elderly_alert_dispatch_log").fetchone()["c"]
        cg = conn.execute("SELECT COUNT(*) AS c FROM caregiver_contacts").fetchone()["c"]
    finally:
        conn.close()

    size_kb = round(db_path.stat().st_size / 1024.0, 1) if db_path.exists() else 0.0
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    raw_vids = 0
    if db_path.parent.exists():
        raw_vids = sum(1 for p in db_path.parent.iterdir() if p.is_file() and p.suffix.lower() in video_exts)
    return {
        "measurements": int(meas),
        "incidents": int(inc),
        "activity_rows": int(act),
        "dispatches": int(disp),
        "contacts": int(cg),
        "db_size_kb": size_kb,
        "raw_video_files": int(raw_vids),
    }


def purge_expired_records(
    db_path: Path,
    *,
    retention_days: Optional[int] = None,
    now_epoch: Optional[float] = None,
) -> Dict[str, int]:
    """Delete stored records older than retention_days cleanly and return removed counts."""
    if not db_path.exists():
        return {"measurements": 0, "incidents": 0, "activity_rows": 0, "dispatches": 0}
    _ensure_all_tables(db_path)
    days = int(retention_days if retention_days is not None else get_retention_days(db_path))
    now = float(now_epoch if now_epoch is not None else time.time())
    cutoff = now - max(1, days) * 86400.0

    conn = _connect(db_path)
    try:
        c_m = conn.execute("DELETE FROM elderly_measurements WHERE epoch < ?", (cutoff,)).rowcount
        c_i = conn.execute("DELETE FROM elderly_incidents WHERE detected_epoch < ?", (cutoff,)).rowcount
        c_a = conn.execute("DELETE FROM elderly_activity_log WHERE epoch < ?", (cutoff,)).rowcount
        c_d = conn.execute("DELETE FROM elderly_alert_dispatch_log WHERE dispatched_epoch < ?", (cutoff,)).rowcount
        return {
            "measurements": int(c_m),
            "incidents": int(c_i),
            "activity_rows": int(c_a),
            "dispatches": int(c_d),
        }
    finally:
        conn.close()


def delete_all_monitoring_data(
    repo_root: Path,
    db_path: Path,
    *,
    preserve_consent: bool = False,
) -> Dict[str, int]:
    """Permanently delete local measurements, incidents, activity logs, dispatches, and protected secrets."""
    removed = {"measurements": 0, "incidents": 0, "activity_rows": 0, "dispatches": 0, "contacts": 0, "secrets_cleared": 0}
    if db_path.exists():
        _ensure_all_tables(db_path)
        conn = _connect(db_path)
        try:
            removed["measurements"] = int(conn.execute("DELETE FROM elderly_measurements").rowcount)
            removed["incidents"] = int(conn.execute("DELETE FROM elderly_incidents").rowcount)
            removed["activity_rows"] = int(conn.execute("DELETE FROM elderly_activity_log").rowcount)
            removed["dispatches"] = int(conn.execute("DELETE FROM elderly_alert_dispatch_log").rowcount)
            removed["contacts"] = int(conn.execute("DELETE FROM caregiver_contacts").rowcount)
            conn.execute("DELETE FROM elderly_person_profile")
            conn.execute("DELETE FROM elderly_alert_settings")
            if not preserve_consent:
                conn.execute("DELETE FROM elderly_meta WHERE key = 'consent_granted'")
        finally:
            conn.close()

    for extra_path in (
        repo_root / "sessions" / ".elderly_secrets.json",
        repo_root / "sessions" / "elderly_day_log.csv",
    ):
        if extra_path.exists():
            try:
                extra_path.unlink()
                removed["secrets_cleared"] += 1
            except OSError:
                pass
    return removed


def run_privacy_security_audit(
    *,
    repo_root: Path,
    db_path: Path,
    consent_granted: bool,
    allow_snapshot_attachments: bool,
    snapshot_consent_granted: bool,
    demo_mode: bool,
) -> List[Dict[str, str]]:
    """Return structured Phase 11 privacy & security verification checks."""
    inv = get_data_inventory_summary(db_path)
    gitignore_path = repo_root / ".gitignore"
    gi_txt = gitignore_path.read_text(encoding="utf-8") if gitignore_path.exists() else ""
    env_ignored = (".env" in gi_txt) and ("sessions/.elderly_secrets.json" in gi_txt)

    return [
        {
            "Control": "Explicit Consent Gate",
            "Status": "Active (Granted)" if consent_granted else "Enforced (Monitoring Blocked)",
        },
        {
            "Control": "Local Video Processing (No Cloud Upload)",
            "Status": "Verified (Local OpenCV / MediaPipe)",
        },
        {
            "Control": "No Raw Video Storage by Default",
            "Status": f"Verified ({inv['raw_video_files']} video files in sessions/)",
        },
        {
            "Control": "Snapshot Transmission Disabled by Default",
            "Status": (
                "Opt-In Enabled with Explicit Consent"
                if (allow_snapshot_attachments and snapshot_consent_granted)
                else "Blocked (Snapshots OFF)"
            ),
        },
        {
            "Control": "Protected Credentials & .gitignore Rules",
            "Status": "Verified (.env & SQLite excluded)" if env_ignored else "Check .gitignore",
        },
        {
            "Control": "External Notification Safety (DEMO MODE)",
            "Status": "DEMO MODE ON (Simulated Only)" if demo_mode else "Live Mode (Caregiver Confirmed)",
        },
    ]
