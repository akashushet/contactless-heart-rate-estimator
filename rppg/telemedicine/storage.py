"""Persistent JSON storage and validation for Telemedicine appointments & clinical records."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rppg.telemedicine.doctors import get_doctor_by_id

CONSULTATION_TYPES: Tuple[str, ...] = (
    "Video Consultation + rPPG Screening",
    "Follow-up Consultation",
)

PATIENT_INTAKE_STATES: Tuple[str, ...] = (
    "Resting",
    "Post-Walk",
    "Feeling Unwell",
)

SYMPTOM_OPTIONS: Tuple[str, ...] = (
    "Headache",
    "Fatigue",
    "Dizziness",
    "Shortness of Breath",
    "Chest Discomfort",
    "Fever",
    "Other",
)

APPOINTMENT_STATUSES: Tuple[str, ...] = (
    "Confirmed",
    "Waiting Room Open",
    "In Progress",
    "Completed",
    "Cancelled",
)

UPCOMING_STATUSES = {"Confirmed", "Waiting Room Open", "In Progress"}


def default_appointments_path(repo_root: Path) -> Path:
    """Return canonical path for local JSON appointment persistence."""
    return repo_root / "sessions" / "telemedicine_appointments.json"


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _generate_appointment_id(existing_ids: set[str]) -> str:
    day = datetime.now().strftime("%Y%m%d")
    for _ in range(32):
        candidate = f"APT-{day}-{uuid.uuid4().hex[:5].upper()}"
        if candidate not in existing_ids:
            return candidate
    return f"APT-{day}-{uuid.uuid4().hex[:8].upper()}"


def _generate_room_id(existing_rooms: set[str]) -> str:
    for _ in range(32):
        candidate = f"pulse-telemed-{uuid.uuid4().hex[:10]}"
        if candidate not in existing_rooms:
            return candidate
    return f"pulse-telemed-{uuid.uuid4().hex}"


def load_appointments(storage_path: Path) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Load persisted appointments from JSON, returning (records, warning_message)."""
    if not storage_path.exists():
        return [], None
    try:
        raw_text = storage_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return [], None
        payload = json.loads(raw_text)
        if not isinstance(payload, list):
            return [], "Appointment storage file had unexpected format and was safely reset in memory."
        clean_rows = [dict(item) for item in payload if isinstance(item, dict) and item.get("appointment_id")]
        return clean_rows, None
    except (OSError, json.JSONDecodeError) as exc:
        return [], f"Could not read corrupted appointment storage ({exc}). Using clean empty list."


def save_appointments(storage_path: Path, records: Sequence[Dict[str, Any]]) -> None:
    """Atomically write appointment records to JSON."""
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = storage_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(list(records), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(storage_path)


def validate_appointment_date(appt_date: date, *, allow_today: bool = True) -> Optional[str]:
    """Validate that appointment date is not in the past."""
    if not isinstance(appt_date, date):
        return "Invalid appointment date."
    today = date.today()
    if allow_today and appt_date < today:
        return f"Appointment date ({appt_date.isoformat()}) cannot be in the past."
    if not allow_today and appt_date <= today:
        return "Appointment date must be in the future."
    return None


def has_slot_conflict(
    records: Sequence[Dict[str, Any]],
    *,
    doctor_id: str,
    appointment_date: str,
    time_slot: str,
    exclude_appointment_id: Optional[str] = None,
) -> bool:
    """Return True if a non-cancelled appointment already holds this doctor + date + slot."""
    for rec in records:
        if exclude_appointment_id and rec.get("appointment_id") == exclude_appointment_id:
            continue
        if rec.get("status") == "Cancelled":
            continue
        if (
            rec.get("doctor_id") == doctor_id
            and rec.get("appointment_date") == appointment_date
            and rec.get("time_slot") == time_slot
        ):
            return True
    return False


def create_appointment(
    storage_path: Path,
    *,
    patient_name: str,
    patient_id: str,
    doctor_id: str,
    appointment_date: date,
    time_slot: str,
    consultation_type: str,
    patient_intake: str,
    symptoms: Sequence[str],
    patient_notes: str = "",
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate, check conflicts, create, and persist a new Telemedicine appointment."""
    clean_name = patient_name.strip()
    clean_pid = patient_id.strip()
    if not clean_name:
        return None, "Patient Name is required."
    if not clean_pid:
        return None, "Patient ID is required."

    doctor = get_doctor_by_id(doctor_id)
    if doctor is None:
        return None, "Selected doctor was not found."

    date_err = validate_appointment_date(appointment_date)
    if date_err:
        return None, date_err

    if not time_slot or not time_slot.strip():
        return None, "Please select an available time slot."

    records, _warn = load_appointments(storage_path)
    date_iso = appointment_date.isoformat()
    if has_slot_conflict(
        records,
        doctor_id=doctor.doctor_id,
        appointment_date=date_iso,
        time_slot=time_slot.strip(),
    ):
        return None, (
            f"Booking conflict: {doctor.name} already has a confirmed slot on "
            f"{date_iso} at {time_slot}. Please pick another slot or doctor."
        )

    existing_ids = {str(r.get("appointment_id", "")) for r in records}
    existing_rooms = {str(r.get("room_id", "")) for r in records}
    appt_id = _generate_appointment_id(existing_ids)
    room_id = _generate_room_id(existing_rooms)
    now_str = _now_iso()

    record: Dict[str, Any] = {
        "appointment_id": appt_id,
        "room_id": room_id,
        "patient_name": clean_name,
        "patient_id": clean_pid,
        "doctor_id": doctor.doctor_id,
        "doctor_name": doctor.name,
        "specialty": doctor.specialty,
        "clinic": doctor.clinic,
        "appointment_date": date_iso,
        "time_slot": time_slot.strip(),
        "consultation_type": consultation_type,
        "patient_intake": patient_intake,
        "symptoms": list(symptoms),
        "patient_notes": patient_notes.strip(),
        "status": "Confirmed",
        "created_at": now_str,
        "updated_at": now_str,
        "snapshots": [],
        "chat_messages": [],
        "demo_messages": [],
        "doctor_observations": "",
        "recommendations": "",
        "screening_summary": None,
    }
    records.append(record)
    save_appointments(storage_path, records)
    return record, None


def _mutate_appointment(
    storage_path: Path,
    appointment_id: str,
    mutator_fn,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    records, warn = load_appointments(storage_path)
    if warn and not records:
        return None, warn
    for rec in records:
        if rec.get("appointment_id") == appointment_id:
            err = mutator_fn(rec, records)
            if err:
                return None, err
            rec["updated_at"] = _now_iso()
            save_appointments(storage_path, records)
            return rec, None
    return None, f"Appointment '{appointment_id}' not found."


def update_appointment_status(
    storage_path: Path,
    appointment_id: str,
    new_status: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Transition appointment status safely."""
    if new_status not in APPOINTMENT_STATUSES:
        return None, f"Invalid appointment status: {new_status}"

    def _apply(rec: Dict[str, Any], _all: List[Dict[str, Any]]) -> Optional[str]:
        rec["status"] = new_status
        return None

    return _mutate_appointment(storage_path, appointment_id, _apply)


def reschedule_appointment(
    storage_path: Path,
    appointment_id: str,
    new_date: date,
    new_slot: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Reschedule an appointment after checking date validity and doctor slot conflicts."""
    date_err = validate_appointment_date(new_date)
    if date_err:
        return None, date_err
    new_date_iso = new_date.isoformat()

    def _apply(rec: Dict[str, Any], all_recs: List[Dict[str, Any]]) -> Optional[str]:
        if rec.get("status") in ("Completed", "Cancelled"):
            return f"Cannot reschedule a {rec.get('status')} appointment."
        if has_slot_conflict(
            all_recs,
            doctor_id=str(rec.get("doctor_id", "")),
            appointment_date=new_date_iso,
            time_slot=new_slot.strip(),
            exclude_appointment_id=appointment_id,
        ):
            return (
                f"Slot conflict: {rec.get('doctor_name')} is already booked on "
                f"{new_date_iso} at {new_slot}."
            )
        rec["appointment_date"] = new_date_iso
        rec["time_slot"] = new_slot.strip()
        rec["status"] = "Confirmed"
        return None

    return _mutate_appointment(storage_path, appointment_id, _apply)


def cancel_appointment(
    storage_path: Path,
    appointment_id: str,
    reason: str = "",
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Mark appointment Cancelled without deleting historical records."""

    def _apply(rec: Dict[str, Any], _all: List[Dict[str, Any]]) -> Optional[str]:
        rec["status"] = "Cancelled"
        if reason.strip():
            rec["cancellation_reason"] = reason.strip()
        return None

    return _mutate_appointment(storage_path, appointment_id, _apply)


def add_vital_snapshot(
    storage_path: Path,
    appointment_id: str,
    *,
    bpm: Optional[float],
    signal_quality_pct: float,
    signal_quality_status: str,
    snr_db: Optional[float],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Append a vital snapshot entry to the stored appointment timeline."""
    snap = {
        "appointment_id": appointment_id,
        "timestamp": _now_iso(),
        "bpm": round(float(bpm), 1) if bpm is not None else None,
        "signal_quality_pct": round(float(signal_quality_pct), 1),
        "signal_quality_status": str(signal_quality_status),
        "snr_db": round(float(snr_db), 2) if snr_db is not None else None,
    }

    def _apply(rec: Dict[str, Any], _all: List[Dict[str, Any]]) -> Optional[str]:
        snaps = list(rec.get("snapshots") or [])
        snaps.append(snap)
        rec["snapshots"] = snaps
        return None

    return _mutate_appointment(storage_path, appointment_id, _apply)


def add_chat_message(
    storage_path: Path,
    appointment_id: str,
    *,
    sender_role: str,
    text: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Persist an in-call demonstration chat message to the appointment."""
    clean = text.strip()
    if not clean:
        return None, "Message cannot be empty."
    entry = {
        "sender_role": sender_role,
        "text": clean,
        "timestamp": _now_iso(),
        "demo_local_only": True,
    }

    def _apply(rec: Dict[str, Any], _all: List[Dict[str, Any]]) -> Optional[str]:
        msgs = list(rec.get("chat_messages") or [])
        msgs.append(entry)
        rec["chat_messages"] = msgs
        return None

    return _mutate_appointment(storage_path, appointment_id, _apply)


def add_doctor_message(
    storage_path: Path,
    doctor_id: str,
    *,
    sender_name: str,
    subject: str,
    message_text: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Record a local demonstration pre-visit note to a doctor (never pretends remote delivery)."""
    if not sender_name.strip() or not message_text.strip():
        return None, "Sender name and message text are required."
    msg_log_path = storage_path.parent / "telemedicine_demo_messages.json"
    try:
        existing = json.loads(msg_log_path.read_text(encoding="utf-8")) if msg_log_path.exists() else []
        if not isinstance(existing, list):
            existing = []
    except (OSError, json.JSONDecodeError):
        existing = []

    entry = {
        "message_id": f"MSG-{uuid.uuid4().hex[:8].upper()}",
        "doctor_id": doctor_id,
        "sender_name": sender_name.strip(),
        "subject": subject.strip() or "Consultation Inquiry",
        "message": message_text.strip(),
        "timestamp": _now_iso(),
        "delivery_mode": "local_demonstration_draft_not_externally_sent",
    }
    existing.append(entry)
    msg_log_path.parent.mkdir(parents=True, exist_ok=True)
    msg_log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return entry, None


def save_clinical_notes(
    storage_path: Path,
    appointment_id: str,
    *,
    doctor_observations: str,
    recommendations: str,
    patient_notes: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Save doctor observations, patient notes, and clinical recommendations."""

    def _apply(rec: Dict[str, Any], _all: List[Dict[str, Any]]) -> Optional[str]:
        rec["doctor_observations"] = doctor_observations.strip()
        rec["recommendations"] = recommendations.strip()
        if patient_notes is not None:
            rec["patient_notes"] = patient_notes.strip()
        return None

    return _mutate_appointment(storage_path, appointment_id, _apply)


def save_screening_to_appointment(
    storage_path: Path,
    appointment_id: str,
    summary: Dict[str, Any],
    *,
    mark_completed: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Attach a completed rPPG screening summary to an appointment record."""

    def _apply(rec: Dict[str, Any], _all: List[Dict[str, Any]]) -> Optional[str]:
        rec["screening_summary"] = dict(summary)
        if mark_completed:
            rec["status"] = "Completed"
        return None

    return _mutate_appointment(storage_path, appointment_id, _apply)


def split_appointments_by_group(records: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group appointments into Upcoming, Completed, and Cancelled lists (newest first)."""
    upcoming: List[Dict[str, Any]] = []
    completed: List[Dict[str, Any]] = []
    cancelled: List[Dict[str, Any]] = []
    for rec in reversed(list(records)):
        status = rec.get("status", "Confirmed")
        if status == "Completed":
            completed.append(rec)
        elif status == "Cancelled":
            cancelled.append(rec)
        else:
            upcoming.append(rec)
    return {
        "upcoming": upcoming,
        "completed": completed,
        "cancelled": cancelled,
    }
