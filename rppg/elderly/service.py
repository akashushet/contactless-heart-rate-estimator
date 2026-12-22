"""Phase 10 Independent Background Service, SQLite Lease, & Clean Shutdown Architecture.

Ensures passive elderly monitoring keeps running continuously even when:
- The caregiver switches Streamlit pages
- Streamlit reruns scripts
- The browser refreshes or closes completely

Architecture Flow:
Camera -> BackgroundCameraManager (single stream owner) -> Frame Processing
-> Face Detection + Pose Detection -> Stability & Quality Assessment
-> Existing rPPG Engine -> Measurement Validation -> Local SQLite DB (WAL)
-> Baseline & Alert Engine -> Notifier -> Incident Manager & Caregiver Dashboard

Supports TWO cleanly isolated single-owner runtime modes:
1. Embedded Background Runtime (process-wide worker + scheduler inside Streamlit server)
2. Standalone Background Service (`python -m rppg.elderly.service`) sharing SQLite WAL
   state/heartbeats and preventing duplicate camera ownership across OS processes.

Important Host Requirement:
The monitoring computer must remain powered on and connected to the camera/network.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rppg.elderly.camera_manager import (
    CAMERA_TYPE_RTSP,
    CAMERA_TYPE_WEBCAM,
    BackgroundCameraManager,
    build_rtsp_source_and_label,
    load_protected_camera_config,
    stop_all_camera_managers,
)
from rppg.elderly.caregiver_settings import (
    apply_alert_config_to_scheduler,
    load_alert_configuration,
)
from rppg.elderly.storage import _connect, default_elderly_db_path, get_consent_state

logger = logging.getLogger(__name__)

MONITORING_HOST_REQUIREMENT_NOTE = (
    "Host Requirement: Continuous passive monitoring requires the monitoring computer "
    "to remain powered on and connected to the camera and local network."
)

_ATEXIT_REGISTERED = False


def _ensure_service_tables(db_path: Path):
    conn = _connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS elderly_runtime_heartbeat (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            owner_mode TEXT NOT NULL DEFAULT 'embedded',
            pid INTEGER NOT NULL DEFAULT 0,
            camera_label TEXT NOT NULL DEFAULT 'None',
            camera_connected INTEGER NOT NULL DEFAULT 0,
            phase_state TEXT NOT NULL DEFAULT 'STOPPED',
            suspension_reason TEXT NOT NULL DEFAULT '',
            next_check_in_text TEXT NOT NULL DEFAULT '',
            last_bpm REAL,
            error_count INTEGER NOT NULL DEFAULT 0,
            last_error TEXT NOT NULL DEFAULT '',
            heartbeat_epoch REAL NOT NULL DEFAULT 0.0
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS elderly_service_commands (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            command TEXT NOT NULL,
            created_epoch REAL NOT NULL,
            consumed INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    return conn


def write_runtime_heartbeat(
    db_path: Path,
    *,
    owner_mode: str,
    pid: int,
    camera_label: str,
    camera_connected: bool,
    phase_state: str,
    suspension_reason: str = "",
    next_check_in_text: str = "",
    last_bpm: Optional[float] = None,
    error_count: int = 0,
    last_error: str = "",
    now_epoch: Optional[float] = None,
) -> None:
    """Persist live scheduler & camera state into SQLite WAL so dashboard/UI survives reruns."""
    conn = _ensure_service_tables(db_path)
    try:
        ep = float(now_epoch if now_epoch is not None else time.time())
        conn.execute(
            """
            INSERT INTO elderly_runtime_heartbeat (
                id, owner_mode, pid, camera_label, camera_connected, phase_state,
                suspension_reason, next_check_in_text, last_bpm, error_count, last_error, heartbeat_epoch
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                owner_mode = excluded.owner_mode,
                pid = excluded.pid,
                camera_label = excluded.camera_label,
                camera_connected = excluded.camera_connected,
                phase_state = excluded.phase_state,
                suspension_reason = excluded.suspension_reason,
                next_check_in_text = excluded.next_check_in_text,
                last_bpm = excluded.last_bpm,
                error_count = excluded.error_count,
                last_error = excluded.last_error,
                heartbeat_epoch = excluded.heartbeat_epoch
            """,
            (
                str(owner_mode),
                int(pid),
                str(camera_label),
                1 if camera_connected else 0,
                str(phase_state),
                str(suspension_reason or ""),
                str(next_check_in_text or ""),
                float(last_bpm) if last_bpm is not None else None,
                int(error_count),
                str(last_error or ""),
                ep,
            ),
        )
    finally:
        conn.close()


def read_runtime_heartbeat(db_path: Path) -> Optional[Dict[str, Any]]:
    """Read latest runtime heartbeat row cleanly."""
    if not db_path.exists():
        return None
    conn = _ensure_service_tables(db_path)
    try:
        row = conn.execute("SELECT * FROM elderly_runtime_heartbeat WHERE id = 1").fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def clear_runtime_heartbeat(db_path: Path, *, expected_pid: Optional[int] = None) -> None:
    """Clear heartbeat lease cleanly on shutdown."""
    if not db_path.exists():
        return
    conn = _ensure_service_tables(db_path)
    try:
        if expected_pid is not None:
            conn.execute(
                "DELETE FROM elderly_runtime_heartbeat WHERE id = 1 AND pid = ?",
                (int(expected_pid),),
            )
        else:
            conn.execute("DELETE FROM elderly_runtime_heartbeat WHERE id = 1")
    finally:
        conn.close()


def is_external_service_active(
    db_path: Path,
    *,
    current_pid: Optional[int] = None,
    stale_sec: float = 6.0,
    now_epoch: Optional[float] = None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Return (True, row) when another OS process actively owns monitoring."""
    hb = read_runtime_heartbeat(db_path)
    if not hb:
        return False, None
    my_pid = int(current_pid if current_pid is not None else os.getpid())
    hb_pid = int(hb.get("pid") or 0)
    now = float(now_epoch if now_epoch is not None else time.time())
    fresh = (now - float(hb.get("heartbeat_epoch") or 0.0)) <= float(stale_sec)
    alive_other = fresh and hb_pid != 0 and hb_pid != my_pid and str(hb.get("phase_state") or "") != "STOPPED"
    return alive_other, hb


def enqueue_service_command(db_path: Path, command: str) -> None:
    """Queue a control command for an active standalone background service."""
    conn = _ensure_service_tables(db_path)
    try:
        conn.execute(
            "INSERT INTO elderly_service_commands (command, created_epoch, consumed) VALUES (?, ?, 0)",
            (str(command), time.time()),
        )
    finally:
        conn.close()


def pop_pending_commands(db_path: Path) -> List[str]:
    """Read and consume any queued control commands cleanly."""
    if not db_path.exists():
        return []
    conn = _ensure_service_tables(db_path)
    try:
        rows = conn.execute(
            "SELECT id, command FROM elderly_service_commands WHERE consumed = 0 ORDER BY id ASC"
        ).fetchall()
        if not rows:
            return []
        ids = [(int(r["id"]),) for r in rows]
        conn.executemany("UPDATE elderly_service_commands SET consumed = 1 WHERE id = ?", ids)
        return [str(r["command"]) for r in rows]
    finally:
        conn.close()


def shutdown_all_background_monitoring() -> None:
    """Cleanly stop every scheduler first and camera manager second (avoiding dangling handles)."""
    from rppg.elderly.monitoring_scheduler import stop_all_monitoring_schedulers

    try:
        stop_all_monitoring_schedulers()
    except Exception:
        logger.exception("Error stopping monitoring schedulers during shutdown.")
    try:
        stop_all_camera_managers()
    except Exception:
        logger.exception("Error stopping camera managers during shutdown.")


def register_shutdown_hooks() -> None:
    """Register atexit cleanup once per process."""
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(shutdown_all_background_monitoring)
        _ATEXIT_REGISTERED = True


class ElderlyMonitoringService:
    """Standalone background OS service runner with single-owner lease and clean shutdown."""

    def __init__(
        self,
        *,
        repo_root: Path,
        db_path: Optional[Path] = None,
        owner_mode: str = "standalone",
    ) -> None:
        self.repo_root = Path(repo_root)
        self.db_path = Path(db_path or default_elderly_db_path(self.repo_root))
        self.owner_mode = str(owner_mode)
        self.mgr: Optional[BackgroundCameraManager] = None
        self.sched = None
        self._stop_requested = False

    def start(self, *, source: Optional[object] = None, camera_name: str = "Service Camera") -> Tuple[bool, str]:
        """Start camera manager + scheduler after verifying consent and single-owner lease."""
        from rppg.elderly.monitoring_scheduler import get_monitoring_scheduler

        register_shutdown_hooks()
        ext_alive, hb = is_external_service_active(self.db_path)
        if ext_alive and hb is not None:
            return False, f"Monitoring already owned by external process PID {hb.get('pid')}."
        if not get_consent_state(self.db_path):
            return False, "Informed consent has not been granted in local database yet."

        cfg = load_protected_camera_config(self.repo_root)
        chosen_src = source
        cam_type = str(cfg.get("camera_type") or CAMERA_TYPE_WEBCAM)
        cam_lbl = str(cfg.get("camera_name") or camera_name)
        if chosen_src is None:
            if cam_type == CAMERA_TYPE_RTSP:
                built_url, _, _ = build_rtsp_source_and_label(
                    ip_address=str(cfg.get("ip_address") or ""),
                    rtsp_url=str(cfg.get("rtsp_url") or ""),
                    username=str(cfg.get("username") or ""),
                    password=str(cfg.get("password") or ""),
                )
                chosen_src = built_url
            else:
                chosen_src = int(cfg.get("webcam_index") or 0)
        if chosen_src is None:
            return False, "No valid camera source configured."

        self.mgr = BackgroundCameraManager()
        self.sched = get_monitoring_scheduler(self.db_path, self.mgr)
        self.sched.update_config(owner_mode=self.owner_mode)
        apply_alert_config_to_scheduler(self.sched, load_alert_configuration(self.db_path))

        self.mgr.connect(chosen_src, camera_name=cam_lbl, camera_type=cam_type)
        self.sched.start()
        return True, f"Started {self.owner_mode} monitoring service (PID {os.getpid()})."

    def poll_once(self) -> bool:
        """Process queued UI commands cleanly; return False if stop requested."""
        for cmd in pop_pending_commands(self.db_path):
            if cmd == "trigger_check_in" and self.sched is not None:
                self.sched.trigger_check_in_now()
            elif cmd == "stop_service":
                self._stop_requested = True
        return not self._stop_requested

    def stop(self) -> None:
        """Stop scheduler, disconnect camera, and clear heartbeat lease cleanly."""
        self._stop_requested = True
        if self.sched is not None:
            self.sched.stop()
        if self.mgr is not None:
            self.mgr.disconnect()
        clear_runtime_heartbeat(self.db_path, expected_pid=os.getpid())


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for launching passive monitoring independent of Streamlit UI."""
    parser = argparse.ArgumentParser(description="PULSE Passive Elderly Monitoring Background Service")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--camera", type=str, default=None, help="Optional camera index or RTSP URL override")
    args = parser.parse_args(argv)

    src: Optional[object] = None
    if args.camera is not None:
        src = int(args.camera) if args.camera.isdigit() else args.camera

    svc = ElderlyMonitoringService(repo_root=args.repo_root, owner_mode="standalone")
    ok, msg = svc.start(source=src)
    print(msg)
    if not ok:
        return 1

    def _sig_handler(_signum, _frame):
        svc.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    try:
        while svc.poll_once():
            time.sleep(0.5)
    finally:
        svc.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
