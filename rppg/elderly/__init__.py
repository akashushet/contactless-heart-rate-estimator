"""Passive Elderly / Home Wellness & Safety Monitoring package."""

from __future__ import annotations

from rppg.elderly.service import (
    MONITORING_HOST_REQUIREMENT_NOTE,
    ElderlyMonitoringService,
    is_external_service_active,
    read_runtime_heartbeat,
)
from rppg.elderly.storage import (
    append_elderly_measurement,
    default_elderly_db_path,
    get_consent_state,
    load_overview_metrics,
    load_today_measurements,
    set_consent_state,
)

__all__ = [
    "ElderlyMonitoringService",
    "MONITORING_HOST_REQUIREMENT_NOTE",
    "append_elderly_measurement",
    "default_elderly_db_path",
    "get_consent_state",
    "is_external_service_active",
    "load_overview_metrics",
    "load_today_measurements",
    "read_runtime_heartbeat",
    "set_consent_state",
]
