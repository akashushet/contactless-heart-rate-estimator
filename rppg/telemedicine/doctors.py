"""Configurable demonstration doctor directory and truthful contact helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

DOCTOR_SPECIALTIES: Tuple[str, ...] = (
    "All",
    "General Physician",
    "Cardiologist",
    "Pulmonologist",
)

AVAILABILITY_BADGES: Tuple[str, ...] = (
    "Available Now",
    "Currently In Call",
    "Next Available Slot",
)

DEMO_CLINIC_PHONE = "+1 (555) 014-8920 (Demo Line)"
DEMO_SUPPORT_EMAIL = "support.demo@pulse-telehealth.example"


@dataclass(frozen=True)
class DemoDoctor:
    """Demonstration clinician profile (clearly marked non-clinical demo data)."""

    doctor_id: str
    name: str
    avatar_initials: str
    avatar_accent: str
    qualification: str
    specialty: str
    clinic: str
    experience_years: int
    languages: Tuple[str, ...]
    consultation_fee: str
    availability_status: str
    next_available_slot: str
    available_slots: Tuple[str, ...]
    clinic_phone: str
    support_email: str
    is_demo: bool = True


_DEFAULT_DEMO_DOCTORS: Tuple[DemoDoctor, ...] = (
    DemoDoctor(
        doctor_id="DR-DEMO-01",
        name="Dr. Aarav Menon (Demo)",
        avatar_initials="AM",
        avatar_accent="#EF4444",
        qualification="MBBS, MD (Internal Medicine)",
        specialty="General Physician",
        clinic="Pulse Virtual Primary Care Clinic (Demo)",
        experience_years=11,
        languages=("English", "Hindi", "Malayalam"),
        consultation_fee="$35 (Demo)",
        availability_status="Available Now",
        next_available_slot="Immediate Queue",
        available_slots=("09:00 AM", "10:30 AM", "01:00 PM", "03:30 PM", "06:00 PM"),
        clinic_phone="+1-555-014-8921",
        support_email="primarycare.demo@pulse-telehealth.example",
    ),
    DemoDoctor(
        doctor_id="DR-DEMO-02",
        name="Dr. Elena Vance (Demo)",
        avatar_initials="EV",
        avatar_accent="#3B82F6",
        qualification="MD, DM (Non-Invasive Cardiology)",
        specialty="Cardiologist",
        clinic="Apex Remote Heart & Rhythm Center (Demo)",
        experience_years=14,
        languages=("English", "Spanish"),
        consultation_fee="$60 (Demo)",
        availability_status="Available Now",
        next_available_slot="Immediate Queue",
        available_slots=("09:30 AM", "11:00 AM", "02:00 PM", "04:30 PM"),
        clinic_phone="+1-555-014-8922",
        support_email="cardio.demo@pulse-telehealth.example",
    ),
    DemoDoctor(
        doctor_id="DR-DEMO-03",
        name="Dr. Kabir Sethi (Demo)",
        avatar_initials="KS",
        avatar_accent="#10B981",
        qualification="MD, FCCP (Pulmonary Medicine)",
        specialty="Pulmonologist",
        clinic="RespiraCare Telehealth Institute (Demo)",
        experience_years=9,
        languages=("English", "Hindi", "Punjabi"),
        consultation_fee="$50 (Demo)",
        availability_status="Next Available Slot",
        next_available_slot="Today, 02:30 PM",
        available_slots=("10:00 AM", "02:30 PM", "04:00 PM", "05:30 PM"),
        clinic_phone="+1-555-014-8923",
        support_email="pulmo.demo@pulse-telehealth.example",
    ),
    DemoDoctor(
        doctor_id="DR-DEMO-04",
        name="Dr. Maya Lin (Demo)",
        avatar_initials="ML",
        avatar_accent="#8B5CF6",
        qualification="MBBS, DNB (Family Medicine)",
        specialty="General Physician",
        clinic="Metro Connect Outpatient Teleclinic (Demo)",
        experience_years=7,
        languages=("English", "Mandarin"),
        consultation_fee="$30 (Demo)",
        availability_status="Currently In Call",
        next_available_slot="Today, 03:00 PM",
        available_slots=("11:30 AM", "03:00 PM", "05:00 PM", "07:00 PM"),
        clinic_phone="+1-555-014-8924",
        support_email="familymed.demo@pulse-telehealth.example",
    ),
    DemoDoctor(
        doctor_id="DR-DEMO-05",
        name="Dr. David Okafor (Demo)",
        avatar_initials="DO",
        avatar_accent="#F59E0B",
        qualification="MD, FACC (Preventive Cardiology)",
        specialty="Cardiologist",
        clinic="Northbridge Cardiovascular Telehealth (Demo)",
        experience_years=16,
        languages=("English", "French"),
        consultation_fee="$65 (Demo)",
        availability_status="Next Available Slot",
        next_available_slot="Tomorrow, 09:00 AM",
        available_slots=("09:00 AM", "11:00 AM", "01:30 PM", "04:00 PM"),
        clinic_phone="+1-555-014-8925",
        support_email="preventive.demo@pulse-telehealth.example",
    ),
)


def get_demo_doctors() -> List[DemoDoctor]:
    """Return configured demonstration doctor profiles."""
    return list(_DEFAULT_DEMO_DOCTORS)


def filter_doctors(specialty: str = "All") -> List[DemoDoctor]:
    """Filter demonstration doctors by specialty."""
    docs = get_demo_doctors()
    if not specialty or specialty == "All":
        return docs
    return [d for d in docs if d.specialty.lower() == specialty.strip().lower()]


def get_doctor_by_id(doctor_id: str) -> Optional[DemoDoctor]:
    """Lookup a demonstration doctor by ID."""
    for d in _DEFAULT_DEMO_DOCTORS:
        if d.doctor_id == doctor_id:
            return d
    return None


def doctor_index_map() -> Dict[str, DemoDoctor]:
    """Map doctor_id -> DemoDoctor."""
    return {d.doctor_id: d for d in _DEFAULT_DEMO_DOCTORS}
