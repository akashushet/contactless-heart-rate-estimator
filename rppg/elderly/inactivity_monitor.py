"""Phase 5 Configurable Prolonged Inactivity Monitor.

Tracks stationary duration ONLY during configured daytime active hours AND ONLY while
the camera is connected and the elderly person is visibly present in the frame.

Excludes camera disconnection periods and person-not-visible periods so leaving the room
or losing Wi-Fi/RTSP never triggers false inactivity alerts. Never claims fainting.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

INACTIVITY_ALERT_MESSAGE = "Prolonged Inactivity – Please Check In"


@dataclass(frozen=True)
class InactivityConfig:
    """Caregiver-configurable daytime inactivity threshold and cooldown settings."""

    inactivity_threshold_min: float = 120.0   # Example demonstration setting: 2 hours
    active_start_hour: int = 7                # Daytime monitoring start (07:00)
    active_end_hour: int = 22                 # Daytime monitoring end (22:00)
    cooldown_min: float = 30.0                # Cooldown between repeated notifications


@dataclass(frozen=True)
class InactivityStatus:
    """Live telemetry snapshot of prolonged-inactivity tracking."""

    alert_active: bool
    alert_message: str
    acknowledged: bool
    accumulated_still_sec: float
    threshold_sec: float
    last_movement_epoch: Optional[float]
    in_active_hours: bool
    tracking_paused_reason: str               # "" | "Camera Disconnected" | "Person Not Visible" | "Outside Daytime Hours"


def is_within_active_hours(epoch_s: float, start_hour: int, end_hour: int) -> bool:
    """Return True when local clock hour is within [start_hour, end_hour)."""
    hr = datetime.fromtimestamp(float(epoch_s)).hour
    s = int(start_hour) % 24
    e = int(end_hour) % 24
    if s == e:
        return True
    if s < e:
        return s <= hr < e
    # Handles overnight ranges if ever configured
    return hr >= s or hr < e


class InactivityMonitor:
    """Tracks prolonged daytime stillness excluding disconnected and absent intervals."""

    def __init__(self, config: Optional[InactivityConfig] = None) -> None:
        self.cfg = config or InactivityConfig()
        self._last_tick_epoch: Optional[float] = None
        self._last_movement_epoch: Optional[float] = None
        self._accumulated_still_sec: float = 0.0
        self._alert_active: bool = False
        self._acknowledged: bool = False
        self._last_alert_epoch: Optional[float] = None

    def update_config(self, cfg: InactivityConfig) -> None:
        self.cfg = cfg

    def acknowledge(self, now_epoch: Optional[float] = None) -> None:
        """Caregiver acknowledges prolonged inactivity; resets still accumulation and enforces cooldown."""
        self._acknowledged = True
        self._alert_active = False
        self._accumulated_still_sec = 0.0
        if now_epoch is not None:
            self._last_alert_epoch = float(now_epoch)

    def update(
        self,
        *,
        now_epoch: float,
        camera_connected: bool,
        person_visible: bool,
        is_moving: bool,
    ) -> InactivityStatus:
        """Advance stillness timer strictly when connected, visible, and inside active daytime hours."""
        now = float(now_epoch)
        dt = max(0.0, now - self._last_tick_epoch) if self._last_tick_epoch is not None else 0.0
        # Prevent massive elapsed jumps after system sleep/disconnect from inflating still duration
        dt = min(dt, 5.0)
        self._last_tick_epoch = now

        in_hours = is_within_active_hours(now, self.cfg.active_start_hour, self.cfg.active_end_hour)
        threshold_sec = max(5.0, float(self.cfg.inactivity_threshold_min) * 60.0)
        cooldown_sec = max(10.0, float(self.cfg.cooldown_min) * 60.0)

        pause_reason = ""
        if not camera_connected:
            pause_reason = "Camera Disconnected"
        elif not person_visible:
            pause_reason = "Person Not Visible"
        elif not in_hours:
            pause_reason = "Outside Daytime Hours"

        if pause_reason:
            return InactivityStatus(
                alert_active=self._alert_active,
                alert_message=INACTIVITY_ALERT_MESSAGE if self._alert_active else "",
                acknowledged=self._acknowledged,
                accumulated_still_sec=self._accumulated_still_sec,
                threshold_sec=threshold_sec,
                last_movement_epoch=self._last_movement_epoch,
                in_active_hours=in_hours,
                tracking_paused_reason=pause_reason,
            )

        if is_moving:
            self._last_movement_epoch = now
            self._accumulated_still_sec = 0.0
            self._alert_active = False
            self._acknowledged = False
        else:
            if self._last_movement_epoch is None:
                self._last_movement_epoch = now
            self._accumulated_still_sec += dt

            in_cooldown = (
                self._last_alert_epoch is not None and (now - self._last_alert_epoch) < cooldown_sec
            )
            if self._accumulated_still_sec >= threshold_sec and not self._alert_active and not in_cooldown:
                self._alert_active = True
                self._acknowledged = False
                self._last_alert_epoch = now

        return InactivityStatus(
            alert_active=self._alert_active,
            alert_message=INACTIVITY_ALERT_MESSAGE if self._alert_active else "",
            acknowledged=self._acknowledged,
            accumulated_still_sec=self._accumulated_still_sec,
            threshold_sec=threshold_sec,
            last_movement_epoch=self._last_movement_epoch,
            in_active_hours=in_hours,
            tracking_paused_reason="",
        )
