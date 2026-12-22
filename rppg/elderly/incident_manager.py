"""Phase 9 Alert & Incident Management Module.

Provides standardized incident categories, lifecycle statuses, filtering,
formatted caregiver views, CSV export, and acknowledgement / resolution /
invalidation transitions.

Safety Rule:
Never claims emergency services have been contacted and never automatically calls 112 or 911.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rppg.elderly.storage import list_all_incidents, update_incident_status

CATEGORY_HIGH_HR = "Repeated high resting BPM"
CATEGORY_LOW_HR = "Repeated low resting BPM"
CATEGORY_FALL = "Possible fall"
CATEGORY_INACTIVITY = "Prolonged inactivity"
CATEGORY_CAMERA_DISCONNECTED = "Camera disconnected"
CATEGORY_MONITORING_UNAVAILABLE = "Monitoring unavailable"

INCIDENT_CATEGORIES: Tuple[str, ...] = (
    CATEGORY_HIGH_HR,
    CATEGORY_LOW_HR,
    CATEGORY_FALL,
    CATEGORY_INACTIVITY,
    CATEGORY_CAMERA_DISCONNECTED,
    CATEGORY_MONITORING_UNAVAILABLE,
)

INCIDENT_STATUSES: Tuple[str, ...] = (
    "New",
    "Notification Simulated",
    "Notification Sent",
    "Acknowledged",
    "Resolved",
    "Invalidated",
)

OPEN_INCIDENT_STATUSES: Tuple[str, ...] = (
    "New",
    "Notification Simulated",
    "Notification Sent",
    "Acknowledged",
)

EMERGENCY_CALL_RESTRICTION_NOTE = (
    "Caregiver Safety Note: This screening aid does not contact emergency services and never "
    "automatically places calls to 112 or 911."
)


def normalize_incident_category(raw: str) -> str:
    """Normalize stored or legacy incident labels onto the 6 Phase 9 categories."""
    s = str(raw or "").strip()
    low = s.lower()
    if s in INCIDENT_CATEGORIES:
        return s
    if "fall" in low:
        return CATEGORY_FALL
    if "inactivity" in low:
        return CATEGORY_INACTIVITY
    if "disconnect" in low:
        return CATEGORY_CAMERA_DISCONNECTED
    if "unavailable" in low:
        return CATEGORY_MONITORING_UNAVAILABLE
    if "low" in low and ("hr" in low or "bpm" in low or "heart" in low):
        return CATEGORY_LOW_HR
    if "high" in low or "heart rate" in low or "bpm" in low:
        return CATEGORY_HIGH_HR
    return s or CATEGORY_MONITORING_UNAVAILABLE


def filter_incidents(
    rows: Sequence[Dict[str, Any]],
    *,
    category: str = "All",
    status: str = "All",
) -> List[Dict[str, Any]]:
    """Filter incident rows by Phase 9 category and lifecycle status."""
    out: List[Dict[str, Any]] = []
    for r in rows:
        cat = normalize_incident_category(str(r.get("incident_type") or ""))
        st = str(r.get("status") or "New")
        if category != "All" and cat != category:
            continue
        if status != "All" and st != status:
            continue
        out.append(dict(r))
    return out


def compute_incident_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Summarize counts across open and terminal incident statuses."""
    counts = {
        "total": len(rows),
        "open_count": 0,
        "new_count": 0,
        "simulated_count": 0,
        "sent_count": 0,
        "acknowledged_count": 0,
        "resolved_count": 0,
        "invalidated_count": 0,
    }
    for r in rows:
        st = str(r.get("status") or "New")
        if st in OPEN_INCIDENT_STATUSES:
            counts["open_count"] += 1
        if st == "New":
            counts["new_count"] += 1
        elif st == "Notification Simulated":
            counts["simulated_count"] += 1
        elif st == "Notification Sent":
            counts["sent_count"] += 1
        elif st == "Acknowledged":
            counts["acknowledged_count"] += 1
        elif st == "Resolved":
            counts["resolved_count"] += 1
        elif st == "Invalidated":
            counts["invalidated_count"] += 1
    return counts


def format_incidents_for_display(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Build table rows containing all 7 required Phase 9 Incident Management fields."""
    formatted: List[Dict[str, str]] = []
    for r in rows:
        ack_at = str(r.get("acknowledged_at") or "").strip()
        ack_display = f"Acknowledged ({ack_at})" if ack_at else "Pending"
        res_at = str(r.get("resolved_at") or "").strip() or "--"
        formatted.append(
            {
                "Incident ID": str(r.get("incident_id") or ""),
                "Incident Type": normalize_incident_category(str(r.get("incident_type") or "")),
                "Detection Timestamp": str(r.get("detected_at") or ""),
                "Latest Relevant Measurement": str(r.get("measurement_value") or "--"),
                "Signal Quality": str(r.get("signal_quality") or "--"),
                "Notification Status": str(r.get("notification_status") or "New"),
                "Status": str(r.get("status") or "New"),
                "Caregiver Acknowledgement": ack_display,
                "Resolution Timestamp": res_at,
            }
        )
    return formatted


def export_incidents_csv(rows: Sequence[Dict[str, Any]]) -> str:
    """Serialize formatted incidents to CSV cleanly."""
    table = format_incidents_for_display(rows)
    cols = [
        "Incident ID",
        "Incident Type",
        "Detection Timestamp",
        "Latest Relevant Measurement",
        "Signal Quality",
        "Notification Status",
        "Status",
        "Caregiver Acknowledgement",
        "Resolution Timestamp",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for item in table:
        writer.writerow(item)
    return buf.getvalue()


def transition_incident_status(
    db_path: Path,
    incident_id: str,
    new_status: str,
    *,
    epoch_s: Optional[float] = None,
) -> None:
    """Transition an incident to any supported Phase 9 status."""
    if new_status not in INCIDENT_STATUSES:
        raise ValueError(f"Unsupported incident status: {new_status}")
    update_incident_status(db_path, incident_id, new_status, epoch_s=epoch_s)


def load_formatted_incidents(db_path: Path, *, limit: int = 100) -> List[Dict[str, Any]]:
    """Convenience loader returning raw rows from SQLite."""
    return list_all_incidents(db_path, limit=limit)
