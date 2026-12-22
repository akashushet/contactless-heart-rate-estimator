"""Phase 8 Automated Caregiver Alert & Notification System (`notifier.py`).

Supports four optional channels using environment variables or a protected `.env` file:
1. Telegram Bot API
2. Optional Twilio SMS (never initiates real emergency voice calls)
3. Optional Twilio WhatsApp
4. Optional SMTP Email (concise text summary only — never sends raw camera recordings)

Safety & Privacy Guarantees:
- DEMO MODE is ON by default: makes zero external API calls, logs the exact formatted
  message, and clearly marks it as a simulated notification.
- Never exposes API tokens, chat IDs, phone numbers, or passwords in logs or UI.
- Never attaches camera snapshots by default (requires explicit opt-in consent).
- Persistent SQLite cooldown + incident deduplication prevents Streamlit reruns or
  repeated frames from dispatching duplicate alerts.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import smtplib
import sqlite3
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rppg.elderly.caregiver_settings import CaregiverContact

logger = logging.getLogger(__name__)

SNAPSHOT_PRIVACY_WARNING = (
    "Privacy Warning: Enabling snapshot attachments transmits still frames over external "
    "messaging services. Keep snapshots OFF unless explicit resident/caregiver consent has been granted."
)


@dataclass(frozen=True)
class NotificationPayload:
    """Structured event details used to build standardized caregiver alert messages."""

    event_category: str          # "POSSIBLE FALL" | "HEART RATE TREND" | "INACTIVITY" | "CAMERA DISCONNECTED" | "TEST NOTIFICATION"
    person_name: str
    timestamp_str: str
    latest_valid_bpm: Optional[float] = None
    signal_confidence: Optional[float] = None
    monitoring_status: str = "Monitoring Active"
    dashboard_ref: str = "http://localhost:8501"
    incident_id: str = ""
    snapshot_jpeg: Optional[bytes] = None


@dataclass(frozen=True)
class NotificationAttempt:
    """Result for one channel attempt or simulated notification."""

    channel: str                 # "Simulated" | "Telegram" | "Twilio SMS" | "Twilio WhatsApp" | "SMTP Email"
    recipient_label: str         # Masked or role name only (never raw token)
    status: str                  # "Notification Simulated" | "Notification Sent" | "Skipped" | "Failed"
    message_text: str
    detail: str = ""


@dataclass(frozen=True)
class DispatchResult:
    """Aggregate dispatch summary returned to scheduler or UI."""

    dispatched: bool
    simulated: bool
    dedup_skipped: bool
    notification_status: str     # "Notification Simulated" | "Notification Sent" | "Cooldown / Deduplicated" | "No Eligible Recipients"
    formatted_message: str
    attempts: Tuple[NotificationAttempt, ...]


def load_env_credentials(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Read credentials safely from process env plus optional `.env` without modifying logs."""
    creds: Dict[str, str] = {}
    if env_path is not None and env_path.exists() and env_path.is_file():
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k:
                    creds[k] = v
        except Exception:
            logger.warning("Unable to parse local .env file cleanly.")

    keys = (
        "TELEGRAM_BOT_TOKEN",
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_FROM_NUMBER",
        "TWILIO_WHATSAPP_FROM",
        "SMTP_HOST",
        "SMTP_PORT",
        "SMTP_USER",
        "SMTP_PASSWORD",
        "SMTP_FROM_EMAIL",
        "SMTP_USE_TLS",
    )
    for k in keys:
        env_val = os.environ.get(k, "")
        if env_val:
            creds[k] = env_val.strip()
    return creds


def build_caregiver_alert_message(payload: NotificationPayload) -> str:
    """Format standardized, cautious notification text containing every required Phase 8 field."""
    name = (payload.person_name or "").strip() or "Elderly Resident"
    ts = payload.timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cat = payload.event_category.upper().strip()

    if cat == "POSSIBLE FALL":
        lead = (
            f"Possible fall event detected for {name}. Please check on them immediately. "
            f"Time: {ts}. Monitoring application alert – not a medical diagnosis."
        )
    elif cat == "HEART RATE TREND":
        bpm_txt = f"{payload.latest_valid_bpm:.1f} BPM" if payload.latest_valid_bpm is not None else "Unavailable"
        lead = (
            f"Repeated resting heart-rate readings outside the configured personal screening thresholds "
            f"were recorded for {name}. Latest valid reading: {bpm_txt}. Please check on this person."
        )
    elif cat == "INACTIVITY":
        lead = (
            f"No meaningful movement has been detected during the configured monitoring period. "
            f"Please check on {name}."
        )
    elif cat == "CAMERA DISCONNECTED":
        lead = (
            f"Caregiver camera connection interrupted while monitoring {name} at {ts}. "
            f"Please check power/network/camera placement."
        )
    else:
        lead = (
            f"Caregiver test notification for {name} ({cat}) at {ts}. "
            f"Monitoring application alert – not a medical diagnosis."
        )

    lines = [
        lead,
        "",
        f"Person: {name}",
        f"Category: {cat}",
        f"Timestamp: {ts}",
        f"Monitoring Status: {payload.monitoring_status}",
    ]
    if payload.latest_valid_bpm is not None:
        lines.append(f"Latest Valid BPM: {payload.latest_valid_bpm:.1f} BPM")
    if payload.signal_confidence is not None:
        lines.append(f"Signal Confidence: {payload.signal_confidence:.0%}")
    if payload.incident_id:
        lines.append(f"Incident ID: {payload.incident_id}")
    if payload.dashboard_ref:
        lines.append(f"Dashboard: {payload.dashboard_ref}")
    return "\n".join(lines)


def _connect_dispatch_db(db_path: Path) -> sqlite3.Connection:
    from rppg.elderly.storage import _connect as _storage_connect

    conn = _storage_connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS elderly_alert_dispatch_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dedup_key TEXT NOT NULL,
            event_category TEXT NOT NULL,
            incident_id TEXT NOT NULL DEFAULT '',
            dispatched_epoch REAL NOT NULL,
            dispatched_at TEXT NOT NULL,
            notification_status TEXT NOT NULL,
            simulated INTEGER NOT NULL DEFAULT 1,
            channels_summary TEXT NOT NULL DEFAULT '',
            message_preview TEXT NOT NULL DEFAULT ''
        );
        """
    )
    return conn


def get_notifier_demo_mode(db_path: Path) -> bool:
    """Return True (DEMO MODE ON by default) unless explicitly disabled by caregiver."""
    if not db_path.exists():
        return True
    conn = _connect_dispatch_db(db_path)
    try:
        row = conn.execute("SELECT value FROM elderly_meta WHERE key = 'notifier_demo_mode'").fetchone()
        if row is None:
            return True
        return str(row["value"]) != "0"
    finally:
        conn.close()


def set_notifier_demo_mode(db_path: Path, demo_mode: bool) -> None:
    """Persist DEMO MODE setting safely (True = simulated notifications only)."""
    conn = _connect_dispatch_db(db_path)
    try:
        conn.execute(
            """
            INSERT INTO elderly_meta (key, value, updated_epoch)
            VALUES ('notifier_demo_mode', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_epoch = excluded.updated_epoch
            """,
            ("1" if demo_mode else "0", time.time()),
        )
    finally:
        conn.close()


def list_recent_dispatches(db_path: Path, *, limit: int = 25) -> List[Dict[str, Any]]:
    """Return recent simulated and live notification dispatch entries."""
    if not db_path.exists():
        return []
    conn = _connect_dispatch_db(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM elderly_alert_dispatch_log ORDER BY dispatched_epoch DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _default_telegram_send(bot_token: str, chat_id: str, text: str, photo_bytes: Optional[bytes] = None) -> Tuple[bool, str]:
    """Send Telegram message (or photo ONLY when explicitly consented) without logging token."""
    base_url = f"https://api.telegram.org/bot{bot_token}"
    if photo_bytes:
        # Multipart upload only when explicit snapshot permission was granted
        boundary = f"----PulseBoundary{int(time.time() * 1000)}"
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{chat_id}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{text[:1000]}\r\n".encode("utf-8"),
            (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"consent_snapshot.jpg\"\r\n"
                "Content-Type: image/jpeg\r\n\r\n"
            ).encode("utf-8")
            + photo_bytes
            + b"\r\n",
            f"--{boundary}--\r\n".encode("utf-8"),
        ]
        body = b"".join(parts)
        req = urllib.request.Request(
            f"{base_url}/sendPhoto",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
    else:
        payload = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode("utf-8")
        req = urllib.request.Request(f"{base_url}/sendMessage", data=payload, method="POST")

    with urllib.request.urlopen(req, timeout=8.0) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        ok = bool(raw.get("ok"))
        return ok, ("Delivered via Telegram" if ok else "Telegram API rejected request")


def _default_twilio_send(sid: str, token: str, from_num: str, to_num: str, text: str) -> Tuple[bool, str]:
    """Send Twilio SMS or WhatsApp message via Messages API (never initiates voice calls)."""
    url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
    data = urllib.parse.urlencode({"From": from_num, "To": to_num, "Body": text}).encode("utf-8")
    auth = base64.b64encode(f"{sid}:{token}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Authorization": f"Basic {auth}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        return 200 <= resp.status < 300, f"Twilio HTTP {resp.status}"


def _default_smtp_send(
    *,
    host: str,
    port: int,
    user: str,
    password: str,
    from_email: str,
    to_email: str,
    subject: str,
    body: str,
    use_tls: bool = True,
) -> Tuple[bool, str]:
    """Send concise text summary via SMTP (never attaches raw camera video)."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_email
    msg["To"] = to_email
    msg.set_content(body)
    with smtplib.SMTP(host, int(port), timeout=8.0) as srv:
        if use_tls:
            srv.starttls()
        if user and password:
            srv.login(user, password)
        srv.send_message(msg)
    return True, "Delivered via SMTP"


class CaregiverNotifier:
    """Cooldown-enforced, deduplicated caregiver notification dispatcher."""

    def __init__(
        self,
        *,
        db_path: Path,
        env_path: Optional[Path] = None,
        telegram_sender: Optional[Callable[[str, str, str, Optional[bytes]], Tuple[bool, str]]] = None,
        twilio_sender: Optional[Callable[[str, str, str, str, str], Tuple[bool, str]]] = None,
        smtp_sender: Optional[Callable[..., Tuple[bool, str]]] = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.db_path = Path(db_path)
        self.env_path = env_path
        self._telegram_sender = telegram_sender or _default_telegram_send
        self._twilio_sender = twilio_sender or _default_twilio_send
        self._smtp_sender = smtp_sender or _default_smtp_send
        self._clock_fn = clock_fn

    def _is_dedup_or_cooldown_blocked(
        self,
        *,
        dedup_key: str,
        incident_id: str,
        cooldown_sec: float,
        now_epoch: float,
        is_test: bool,
    ) -> bool:
        if is_test:
            return False
        conn = _connect_dispatch_db(self.db_path)
        try:
            if incident_id:
                row_inc = conn.execute(
                    "SELECT id FROM elderly_alert_dispatch_log WHERE incident_id = ? LIMIT 1",
                    (str(incident_id),),
                ).fetchone()
                if row_inc is not None:
                    return True
            if cooldown_sec > 0.0:
                row_cd = conn.execute(
                    """
                    SELECT dispatched_epoch FROM elderly_alert_dispatch_log
                    WHERE dedup_key = ?
                    ORDER BY dispatched_epoch DESC, id DESC
                    LIMIT 1
                    """,
                    (str(dedup_key),),
                ).fetchone()
                if row_cd is not None and (now_epoch - float(row_cd["dispatched_epoch"])) < cooldown_sec:
                    return True
            return False
        finally:
            conn.close()

    def _record_dispatch(
        self,
        *,
        dedup_key: str,
        payload: NotificationPayload,
        now_epoch: float,
        notification_status: str,
        simulated: bool,
        channels_summary: str,
        message_text: str,
    ) -> None:
        conn = _connect_dispatch_db(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO elderly_alert_dispatch_log (
                    dedup_key, event_category, incident_id, dispatched_epoch, dispatched_at,
                    notification_status, simulated, channels_summary, message_preview
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(dedup_key),
                    str(payload.event_category),
                    str(payload.incident_id or ""),
                    float(now_epoch),
                    datetime.fromtimestamp(now_epoch).strftime("%Y-%m-%d %H:%M:%S"),
                    str(notification_status),
                    1 if simulated else 0,
                    str(channels_summary),
                    str(message_text),
                ),
            )
            if payload.incident_id:
                conn.execute(
                    """
                    UPDATE elderly_incidents
                    SET notification_status = ?,
                        status = CASE WHEN status = 'New' THEN ? ELSE status END
                    WHERE incident_id = ?
                    """,
                    (str(notification_status), str(notification_status), str(payload.incident_id)),
                )
        finally:
            conn.close()

    def dispatch(
        self,
        payload: NotificationPayload,
        *,
        contacts: Sequence[CaregiverContact],
        demo_mode: Optional[bool] = None,
        cooldown_min: float = 10.0,
        dedup_key: Optional[str] = None,
        allow_snapshot_attachments: bool = False,
        snapshot_consent_granted: bool = False,
        is_test: bool = False,
    ) -> DispatchResult:
        """Dispatch (or simulate in DEMO MODE) caregiver notifications with deduplication."""
        now_ep = self._clock_fn()
        is_demo = get_notifier_demo_mode(self.db_path) if demo_mode is None else bool(demo_mode)
        d_key = dedup_key or f"{payload.event_category}:{payload.incident_id or 'global'}"
        cd_sec = max(0.0, float(cooldown_min) * 60.0)

        message_text = build_caregiver_alert_message(payload)
        if self._is_dedup_or_cooldown_blocked(
            dedup_key=d_key,
            incident_id=payload.incident_id,
            cooldown_sec=cd_sec,
            now_epoch=now_ep,
            is_test=is_test,
        ):
            return DispatchResult(
                dispatched=False,
                simulated=is_demo,
                dedup_skipped=True,
                notification_status="Cooldown / Deduplicated",
                formatted_message=message_text,
                attempts=(),
            )

        enabled_contacts = [c for c in contacts if c.enabled]
        if is_demo:
            # DEMO MODE: zero external API calls; show exact formatted message labeled simulated
            recipients_txt = ", ".join(f"{c.name} ({c.relationship})" for c in enabled_contacts) or "Configured Caregivers (Preview)"
            sim_attempt = NotificationAttempt(
                channel="Simulated",
                recipient_label=recipients_txt,
                status="Notification Simulated",
                message_text=message_text,
                detail="Simulated Notification (DEMO MODE ON — no external message or email sent).",
            )
            self._record_dispatch(
                dedup_key=d_key,
                payload=payload,
                now_epoch=now_ep,
                notification_status="Notification Simulated",
                simulated=True,
                channels_summary=f"DEMO MODE -> {recipients_txt}",
                message_text=message_text,
            )
            return DispatchResult(
                dispatched=True,
                simulated=True,
                dedup_skipped=False,
                notification_status="Notification Simulated",
                formatted_message=message_text,
                attempts=(sim_attempt,),
            )

        # Live mode: require enabled contacts and send ONLY over configured credentials
        if not enabled_contacts:
            return DispatchResult(
                dispatched=False,
                simulated=False,
                dedup_skipped=False,
                notification_status="No Eligible Recipients",
                formatted_message=message_text,
                attempts=(),
            )

        creds = load_env_credentials(self.env_path)
        attempts: List[NotificationAttempt] = []
        attach_photo = (
            payload.snapshot_jpeg
            if (allow_snapshot_attachments and snapshot_consent_granted and payload.snapshot_jpeg)
            else None
        )

        tg_token = creds.get("TELEGRAM_BOT_TOKEN", "")
        tw_sid = creds.get("TWILIO_ACCOUNT_SID", "")
        tw_tok = creds.get("TWILIO_AUTH_TOKEN", "")
        tw_sms_from = creds.get("TWILIO_FROM_NUMBER", "")
        tw_wa_from = creds.get("TWILIO_WHATSAPP_FROM", "")
        smtp_host = creds.get("SMTP_HOST", "")
        smtp_port = int(creds.get("SMTP_PORT", "587") or "587")
        smtp_user = creds.get("SMTP_USER", "")
        smtp_pass = creds.get("SMTP_PASSWORD", "")
        smtp_from = creds.get("SMTP_FROM_EMAIL", "") or smtp_user
        smtp_tls = str(creds.get("SMTP_USE_TLS", "1")) != "0"

        for cg in enabled_contacts:
            if cg.telegram_chat_id and tg_token:
                try:
                    ok, detail = self._telegram_sender(tg_token, cg.telegram_chat_id, message_text, attach_photo)
                    attempts.append(
                        NotificationAttempt(
                            channel="Telegram",
                            recipient_label=f"{cg.name} ({cg.relationship})",
                            status="Notification Sent" if ok else "Failed",
                            message_text=message_text,
                            detail=detail,
                        )
                    )
                except Exception:
                    logger.warning("Telegram notification failed for caregiver %s.", cg.name)
                    attempts.append(
                        NotificationAttempt(
                            channel="Telegram",
                            recipient_label=f"{cg.name} ({cg.relationship})",
                            status="Failed",
                            message_text=message_text,
                            detail="Telegram transport error (credentials redacted).",
                        )
                    )

            if cg.phone and tw_sid and tw_tok and tw_sms_from:
                try:
                    ok, detail = self._twilio_sender(tw_sid, tw_tok, tw_sms_from, cg.phone, message_text)
                    attempts.append(
                        NotificationAttempt(
                            channel="Twilio SMS",
                            recipient_label=f"{cg.name} ({cg.relationship})",
                            status="Notification Sent" if ok else "Failed",
                            message_text=message_text,
                            detail=detail,
                        )
                    )
                except Exception:
                    logger.warning("Twilio SMS failed for caregiver %s.", cg.name)
                    attempts.append(
                        NotificationAttempt(
                            channel="Twilio SMS",
                            recipient_label=f"{cg.name} ({cg.relationship})",
                            status="Failed",
                            message_text=message_text,
                            detail="Twilio SMS error (credentials redacted).",
                        )
                    )

            if cg.phone and tw_sid and tw_tok and tw_wa_from:
                to_wa = cg.phone if cg.phone.startswith("whatsapp:") else f"whatsapp:{cg.phone}"
                from_wa = tw_wa_from if tw_wa_from.startswith("whatsapp:") else f"whatsapp:{tw_wa_from}"
                try:
                    ok, detail = self._twilio_sender(tw_sid, tw_tok, from_wa, to_wa, message_text)
                    attempts.append(
                        NotificationAttempt(
                            channel="Twilio WhatsApp",
                            recipient_label=f"{cg.name} ({cg.relationship})",
                            status="Notification Sent" if ok else "Failed",
                            message_text=message_text,
                            detail=detail,
                        )
                    )
                except Exception:
                    logger.warning("Twilio WhatsApp failed for caregiver %s.", cg.name)
                    attempts.append(
                        NotificationAttempt(
                            channel="Twilio WhatsApp",
                            recipient_label=f"{cg.name} ({cg.relationship})",
                            status="Failed",
                            message_text=message_text,
                            detail="Twilio WhatsApp error (credentials redacted).",
                        )
                    )

            if cg.email and smtp_host and smtp_from:
                try:
                    ok, detail = self._smtp_sender(
                        host=smtp_host,
                        port=smtp_port,
                        user=smtp_user,
                        password=smtp_pass,
                        from_email=smtp_from,
                        to_email=cg.email,
                        subject=f"PULSE Elderly Monitoring Alert: {payload.event_category}",
                        body=message_text,
                        use_tls=smtp_tls,
                    )
                    attempts.append(
                        NotificationAttempt(
                            channel="SMTP Email",
                            recipient_label=f"{cg.name} ({cg.relationship})",
                            status="Notification Sent" if ok else "Failed",
                            message_text=message_text,
                            detail=detail,
                        )
                    )
                except Exception:
                    logger.warning("SMTP email failed for caregiver %s.", cg.name)
                    attempts.append(
                        NotificationAttempt(
                            channel="SMTP Email",
                            recipient_label=f"{cg.name} ({cg.relationship})",
                            status="Failed",
                            message_text=message_text,
                            detail="SMTP transport error (credentials redacted).",
                        )
                    )

        any_sent = any(a.status == "Notification Sent" for a in attempts)
        final_status = "Notification Sent" if any_sent else "No Eligible Recipients"
        if attempts:
            ch_sum = ", ".join(f"{a.channel}:{a.status}" for a in attempts)
            self._record_dispatch(
                dedup_key=d_key,
                payload=payload,
                now_epoch=now_ep,
                notification_status=final_status,
                simulated=False,
                channels_summary=ch_sum,
                message_text=message_text,
            )

        return DispatchResult(
            dispatched=any_sent,
            simulated=False,
            dedup_skipped=False,
            notification_status=final_status,
            formatted_message=message_text,
            attempts=tuple(attempts),
        )
