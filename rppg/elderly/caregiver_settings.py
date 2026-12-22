"""Phase 7 Caregiver Settings, Elderly Person Profile & Contact Management.

Stores the elderly person profile, multiple authorized caregiver contacts, and per-category
alert settings inside protected local SQLite WAL tables (`sessions/elderly_monitoring.db`),
avoiding publicly accessible plaintext JSON files.

Includes PII masking utilities for safe summary displays and helpers to synchronize
settings directly with `PassiveMonitoringScheduler`.
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

RELATIONSHIPS: Tuple[str, ...] = ("Son", "Daughter", "Nurse", "Caregiver", "Other")


@dataclass(frozen=True)
class ElderlyPersonProfile:
    """Profile metadata for the monitored elderly resident."""

    person_name: str = ""
    age: int = 72
    medical_notes: str = ""
    schedule_interval_min: float = 30.0
    authorized_camera: str = ""


@dataclass(frozen=True)
class CaregiverContact:
    """Authorized caregiver contact entry."""

    contact_id: str
    name: str
    relationship: str
    phone: str = ""
    telegram_chat_id: str = ""
    email: str = ""
    enabled: bool = True


@dataclass(frozen=True)
class AlertConfiguration:
    """Caregiver-controlled thresholds, schedule, and alert category enable/disable switches."""

    hr_alerts_enabled: bool = True
    high_bpm_threshold: float = 110.0
    low_bpm_threshold: float = 50.0
    persistence_min: float = 2.0
    schedule_interval_min: float = 30.0
    inactivity_alerts_enabled: bool = True
    inactivity_threshold_min: float = 120.0
    fall_alerts_enabled: bool = True
    disconnect_alerts_enabled: bool = True
    alert_cooldown_min: float = 30.0
    active_start_hour: int = 7
    active_end_hour: int = 22


def mask_phone(phone: str) -> str:
    """Mask phone number keeping only last 4 digits visible."""
    raw = str(phone or "").strip()
    if len(raw) <= 4:
        return "****" if raw else ""
    return "*" * (len(raw) - 4) + raw[-4:]


def mask_email(email: str) -> str:
    """Mask email local part for UI summary views."""
    raw = str(email or "").strip()
    if "@" not in raw:
        return raw[:2] + "***" if raw else ""
    local, domain = raw.split("@", 1)
    prefix = local[:2] if len(local) >= 2 else local[:1]
    return f"{prefix}***@{domain}"


def mask_chat_id(chat_id: str) -> str:
    """Mask Telegram chat ID keeping only last 3 characters visible."""
    raw = str(chat_id or "").strip()
    if len(raw) <= 3:
        return "***" if raw else ""
    return "*" * (len(raw) - 3) + raw[-3:]


def _connect_settings(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS elderly_person_profile (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            person_name TEXT NOT NULL DEFAULT '',
            age INTEGER NOT NULL DEFAULT 72,
            medical_notes TEXT NOT NULL DEFAULT '',
            schedule_interval_min REAL NOT NULL DEFAULT 30.0,
            authorized_camera TEXT NOT NULL DEFAULT '',
            updated_epoch REAL NOT NULL DEFAULT 0.0
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS caregiver_contacts (
            contact_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            relationship TEXT NOT NULL,
            phone TEXT NOT NULL DEFAULT '',
            telegram_chat_id TEXT NOT NULL DEFAULT '',
            email TEXT NOT NULL DEFAULT '',
            enabled INTEGER NOT NULL DEFAULT 1,
            created_epoch REAL NOT NULL DEFAULT 0.0
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS elderly_alert_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            hr_alerts_enabled INTEGER NOT NULL DEFAULT 1,
            high_bpm_threshold REAL NOT NULL DEFAULT 110.0,
            low_bpm_threshold REAL NOT NULL DEFAULT 50.0,
            persistence_min REAL NOT NULL DEFAULT 2.0,
            schedule_interval_min REAL NOT NULL DEFAULT 30.0,
            inactivity_alerts_enabled INTEGER NOT NULL DEFAULT 1,
            inactivity_threshold_min REAL NOT NULL DEFAULT 120.0,
            fall_alerts_enabled INTEGER NOT NULL DEFAULT 1,
            disconnect_alerts_enabled INTEGER NOT NULL DEFAULT 1,
            alert_cooldown_min REAL NOT NULL DEFAULT 30.0,
            active_start_hour INTEGER NOT NULL DEFAULT 7,
            active_end_hour INTEGER NOT NULL DEFAULT 22,
            updated_epoch REAL NOT NULL DEFAULT 0.0
        );
        """
    )
    return conn


def load_person_profile(db_path: Path) -> ElderlyPersonProfile:
    """Load saved elderly resident profile from local SQLite storage."""
    if not db_path.exists():
        return ElderlyPersonProfile()
    conn = _connect_settings(db_path)
    try:
        row = conn.execute("SELECT * FROM elderly_person_profile WHERE id = 1").fetchone()
        if not row:
            return ElderlyPersonProfile()
        return ElderlyPersonProfile(
            person_name=str(row["person_name"] or ""),
            age=int(row["age"] if row["age"] is not None else 72),
            medical_notes=str(row["medical_notes"] or ""),
            schedule_interval_min=float(row["schedule_interval_min"] if row["schedule_interval_min"] is not None else 30.0),
            authorized_camera=str(row["authorized_camera"] or ""),
        )
    finally:
        conn.close()


def save_person_profile(db_path: Path, profile: ElderlyPersonProfile) -> ElderlyPersonProfile:
    """Persist elderly resident profile locally into SQLite (no plaintext JSON export)."""
    conn = _connect_settings(db_path)
    try:
        now = time.time()
        clean_age = max(1, min(125, int(profile.age)))
        clean_sched = max(1.0, min(1440.0, float(profile.schedule_interval_min)))
        conn.execute(
            """
            INSERT INTO elderly_person_profile (
                id, person_name, age, medical_notes, schedule_interval_min, authorized_camera, updated_epoch
            ) VALUES (1, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                person_name = excluded.person_name,
                age = excluded.age,
                medical_notes = excluded.medical_notes,
                schedule_interval_min = excluded.schedule_interval_min,
                authorized_camera = excluded.authorized_camera,
                updated_epoch = excluded.updated_epoch
            """,
            (
                str(profile.person_name or "").strip(),
                clean_age,
                str(profile.medical_notes or "").strip(),
                clean_sched,
                str(profile.authorized_camera or "").strip(),
                now,
            ),
        )
        return ElderlyPersonProfile(
            person_name=str(profile.person_name or "").strip(),
            age=clean_age,
            medical_notes=str(profile.medical_notes or "").strip(),
            schedule_interval_min=clean_sched,
            authorized_camera=str(profile.authorized_camera or "").strip(),
        )
    finally:
        conn.close()


def list_caregiver_contacts(db_path: Path) -> List[CaregiverContact]:
    """Return all configured authorized caregiver contacts ordered by creation."""
    if not db_path.exists():
        return []
    conn = _connect_settings(db_path)
    try:
        rows = conn.execute("SELECT * FROM caregiver_contacts ORDER BY created_epoch ASC, name ASC").fetchall()
        return [
            CaregiverContact(
                contact_id=str(r["contact_id"]),
                name=str(r["name"]),
                relationship=str(r["relationship"]),
                phone=str(r["phone"] or ""),
                telegram_chat_id=str(r["telegram_chat_id"] or ""),
                email=str(r["email"] or ""),
                enabled=bool(int(r["enabled"] or 0) == 1),
            )
            for r in rows
        ]
    finally:
        conn.close()


def upsert_caregiver_contact(
    db_path: Path,
    *,
    name: str,
    relationship: str,
    phone: str = "",
    telegram_chat_id: str = "",
    email: str = "",
    enabled: bool = True,
    contact_id: Optional[str] = None,
) -> CaregiverContact:
    """Add or update an authorized caregiver contact in local SQLite."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Caregiver name cannot be empty.")
    rel = str(relationship or "Caregiver").strip()
    if rel not in RELATIONSHIPS:
        rel = "Other"
    cid = str(contact_id or f"CG-{uuid.uuid4().hex[:10]}")

    conn = _connect_settings(db_path)
    try:
        now = time.time()
        conn.execute(
            """
            INSERT INTO caregiver_contacts (
                contact_id, name, relationship, phone, telegram_chat_id, email, enabled, created_epoch
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(contact_id) DO UPDATE SET
                name = excluded.name,
                relationship = excluded.relationship,
                phone = excluded.phone,
                telegram_chat_id = excluded.telegram_chat_id,
                email = excluded.email,
                enabled = excluded.enabled
            """,
            (
                cid,
                clean_name,
                rel,
                str(phone or "").strip(),
                str(telegram_chat_id or "").strip(),
                str(email or "").strip(),
                1 if enabled else 0,
                now,
            ),
        )
        return CaregiverContact(
            contact_id=cid,
            name=clean_name,
            relationship=rel,
            phone=str(phone or "").strip(),
            telegram_chat_id=str(telegram_chat_id or "").strip(),
            email=str(email or "").strip(),
            enabled=bool(enabled),
        )
    finally:
        conn.close()


def delete_caregiver_contact(db_path: Path, contact_id: str) -> None:
    """Remove a caregiver contact by ID."""
    if not db_path.exists():
        return
    conn = _connect_settings(db_path)
    try:
        conn.execute("DELETE FROM caregiver_contacts WHERE contact_id = ?", (str(contact_id),))
    finally:
        conn.close()


def load_alert_configuration(db_path: Path) -> AlertConfiguration:
    """Load persisted alert thresholds and per-category enable/disable switches."""
    if not db_path.exists():
        return AlertConfiguration()
    conn = _connect_settings(db_path)
    try:
        row = conn.execute("SELECT * FROM elderly_alert_settings WHERE id = 1").fetchone()
        if not row:
            return AlertConfiguration()
        return AlertConfiguration(
            hr_alerts_enabled=bool(int(row["hr_alerts_enabled"]) == 1),
            high_bpm_threshold=float(row["high_bpm_threshold"]),
            low_bpm_threshold=float(row["low_bpm_threshold"]),
            persistence_min=float(row["persistence_min"]),
            schedule_interval_min=float(row["schedule_interval_min"]),
            inactivity_alerts_enabled=bool(int(row["inactivity_alerts_enabled"]) == 1),
            inactivity_threshold_min=float(row["inactivity_threshold_min"]),
            fall_alerts_enabled=bool(int(row["fall_alerts_enabled"]) == 1),
            disconnect_alerts_enabled=bool(int(row["disconnect_alerts_enabled"]) == 1),
            alert_cooldown_min=float(row["alert_cooldown_min"]),
            active_start_hour=int(row["active_start_hour"]),
            active_end_hour=int(row["active_end_hour"]),
        )
    finally:
        conn.close()


def save_alert_configuration(db_path: Path, cfg: AlertConfiguration) -> AlertConfiguration:
    """Persist alert thresholds and category enable/disable switches locally in SQLite."""
    conn = _connect_settings(db_path)
    try:
        now = time.time()
        conn.execute(
            """
            INSERT INTO elderly_alert_settings (
                id, hr_alerts_enabled, high_bpm_threshold, low_bpm_threshold, persistence_min,
                schedule_interval_min, inactivity_alerts_enabled, inactivity_threshold_min,
                fall_alerts_enabled, disconnect_alerts_enabled, alert_cooldown_min,
                active_start_hour, active_end_hour, updated_epoch
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                hr_alerts_enabled = excluded.hr_alerts_enabled,
                high_bpm_threshold = excluded.high_bpm_threshold,
                low_bpm_threshold = excluded.low_bpm_threshold,
                persistence_min = excluded.persistence_min,
                schedule_interval_min = excluded.schedule_interval_min,
                inactivity_alerts_enabled = excluded.inactivity_alerts_enabled,
                inactivity_threshold_min = excluded.inactivity_threshold_min,
                fall_alerts_enabled = excluded.fall_alerts_enabled,
                disconnect_alerts_enabled = excluded.disconnect_alerts_enabled,
                alert_cooldown_min = excluded.alert_cooldown_min,
                active_start_hour = excluded.active_start_hour,
                active_end_hour = excluded.active_end_hour,
                updated_epoch = excluded.updated_epoch
            """,
            (
                1 if cfg.hr_alerts_enabled else 0,
                float(cfg.high_bpm_threshold),
                float(cfg.low_bpm_threshold),
                float(cfg.persistence_min),
                float(cfg.schedule_interval_min),
                1 if cfg.inactivity_alerts_enabled else 0,
                float(cfg.inactivity_threshold_min),
                1 if cfg.fall_alerts_enabled else 0,
                1 if cfg.disconnect_alerts_enabled else 0,
                float(cfg.alert_cooldown_min),
                int(cfg.active_start_hour) % 24,
                int(cfg.active_end_hour) % 24,
                now,
            ),
        )
        return cfg
    finally:
        conn.close()


def apply_alert_config_to_scheduler(sched, cfg: AlertConfiguration) -> None:
    """Apply saved AlertConfiguration thresholds and category switches to scheduler."""
    sched.update_config(
        schedule_interval_min=float(cfg.schedule_interval_min),
        hr_alerts_enabled=bool(cfg.hr_alerts_enabled),
        hr_high_threshold=float(cfg.high_bpm_threshold),
        hr_low_threshold=float(cfg.low_bpm_threshold),
        hr_min_persistence_sec=max(30.0, float(cfg.persistence_min) * 60.0),
        hr_cooldown_min=float(cfg.alert_cooldown_min),
        inactivity_alerts_enabled=bool(cfg.inactivity_alerts_enabled),
        inactivity_threshold_min=float(cfg.inactivity_threshold_min),
        inactivity_cooldown_min=float(cfg.alert_cooldown_min),
        fall_alerts_enabled=bool(cfg.fall_alerts_enabled),
        disconnect_alerts_enabled=bool(cfg.disconnect_alerts_enabled),
        active_start_hour=int(cfg.active_start_hour) % 24,
        active_end_hour=int(cfg.active_end_hour) % 24,
    )
