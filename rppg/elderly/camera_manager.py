"""Thread-safe background camera & RTSP connection manager for Elderly Monitoring (Phase 2).

Supports:
- Built-in & external USB webcams (by index, using existing `list_available_cameras` & `parse_source`)
- IP CCTV & RTSP network cameras (`rtsp://user:pass@ip:port/stream`)

Design guarantees:
- Single background `threading.Thread` owner per active source (Streamlit reruns NEVER spawn
  duplicate readers or interrupt monitoring state).
- Bounded latest-frame slot (no unbounded queues; stale frames are discarded in favor of recent frames).
- Automatic reconnection with controlled retry backoff on RTSP drops or camera errors.
- Credentials (`username` / `password`) are NEVER logged, printed in error messages, or stored
  in `session_history.csv` / ordinary measurement tables.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import logging
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple, Union
from urllib.parse import quote, urlparse, urlunparse

import cv2
import numpy as np

from rppg.camera import (
    CameraProbeResult,
    disable_auto_exposure_and_wb,
    estimate_fps_from_timestamps,
    is_fps_plausible,
    list_available_cameras,
    parse_source,
)

logger = logging.getLogger(__name__)

CAMERA_TYPE_WEBCAM = "Webcam (Built-in / USB)"
CAMERA_TYPE_RTSP = "IP / RTSP Camera"

_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+@)")


def mask_rtsp_credentials(text_or_url: str) -> str:
    """Redact any embedded `user:pass@` credentials from URLs or error strings."""
    return _CREDENTIALS_RE.sub(r"\1***@", str(text_or_url or ""))


def is_private_or_local_host(host: str) -> bool:
    """Return True if host is localhost, `.local` mDNS, or an RFC1918/loopback LAN IP."""
    cleaned = str(host or "").strip().lower().strip("[]")
    if not cleaned:
        return False
    if cleaned in ("localhost", "127.0.0.1", "::1") or cleaned.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(cleaned)
        return bool(ip.is_private or ip.is_loopback or ip.is_link_local)
    except ValueError:
        # Hostname without IP -> treat non-.local public domain cautiously as external
        return False


def build_rtsp_source_and_label(
    *,
    camera_name: str = "Living Room Camera",
    ip_address: str = "",
    rtsp_url: str = "",
    username: str = "",
    password: str = "",
) -> Tuple[Optional[str], str, Optional[str]]:
    """Build (effective_url, masked_display_url, validation_warning_or_error).

    Credentials are embedded only in `effective_url` kept in memory/protected credential store
    and never returned inside `masked_display_url`.
    """
    raw_url = str(rtsp_url or "").strip()
    raw_ip = str(ip_address or "").strip()
    user = str(username or "").strip()
    pwd = str(password or "")

    if not raw_url and not raw_ip:
        return None, "No IP/RTSP URL configured", "Enter either a Camera IP address or an RTSP/HTTP stream URL."

    if raw_url:
        candidate = raw_url if "://" in raw_url else f"rtsp://{raw_url}"
    else:
        candidate = f"rtsp://{raw_ip}:554/stream1"

    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ("rtsp", "rtsps", "http", "https"):
        return None, mask_rtsp_credentials(candidate), "Unsupported stream protocol (use rtsp:// or http://)."

    hostname = parsed.hostname or raw_ip
    if not hostname:
        return None, mask_rtsp_credentials(candidate), "Missing IP address or hostname in stream URL."

    netloc_host = hostname
    if parsed.port:
        netloc_host = f"{hostname}:{parsed.port}"

    # Inject typed username/password only if URL doesn't already carry userinfo
    if user and not parsed.username:
        auth = f"{quote(user, safe='')}:{quote(pwd, safe='')}" if pwd else quote(user, safe="")
        eff_netloc = f"{auth}@{netloc_host}"
    else:
        eff_netloc = parsed.netloc or netloc_host

    eff_url = urlunparse((parsed.scheme, eff_netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))
    masked_netloc = f"***@{netloc_host}" if ("@" in eff_netloc) else netloc_host
    masked_url = urlunparse((parsed.scheme, masked_netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))

    warn: Optional[str] = None
    if not is_private_or_local_host(hostname):
        warn = (
            f"Warning: Host `{hostname}` appears outside local private LAN ranges — "
            "do not expose RTSP cameras directly to the public internet."
        )

    return eff_url, masked_url, warn


def save_protected_camera_config(
    repo_root: Path,
    *,
    camera_type: str,
    camera_name: str,
    webcam_index: int,
    ip_address: str,
    rtsp_url: str,
    username: str,
    password: str,
) -> None:
    """Persist camera config & obfuscated credentials in a `.gitignore`-protected local file only.

    Never stores plain passwords in SQLite tables, `session_history.csv`, or telemetry logs.
    """
    secret_path = repo_root / "sessions" / ".elderly_secrets.json"
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    # Machine-local obfuscation key derived from resolved path (paired with .gitignore exclusion)
    key_bytes = hashlib.sha256(str(secret_path.resolve()).encode("utf-8")).digest()
    pwd_bytes = password.encode("utf-8")
    xored = bytes(b ^ key_bytes[i % len(key_bytes)] for i, b in enumerate(pwd_bytes))
    payload = {
        "camera_type": str(camera_type),
        "camera_name": str(camera_name),
        "webcam_index": int(webcam_index),
        "ip_address": str(ip_address),
        "rtsp_url": mask_rtsp_credentials(rtsp_url) if ("@" in rtsp_url and password) else str(rtsp_url),
        "username": str(username),
        "password_enc": base64.b64encode(xored).decode("ascii"),
    }
    tmp = secret_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(secret_path)


def load_protected_camera_config(repo_root: Path) -> Dict[str, Any]:
    """Load camera config and decode locally stored credentials safely."""
    defaults: Dict[str, Any] = {
        "camera_type": CAMERA_TYPE_WEBCAM,
        "camera_name": "Living Room Camera",
        "webcam_index": 0,
        "ip_address": "",
        "rtsp_url": "",
        "username": "",
        "password": "",
    }
    secret_path = repo_root / "sessions" / ".elderly_secrets.json"
    if not secret_path.exists():
        return defaults
    try:
        raw = json.loads(secret_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return defaults
        defaults["camera_type"] = str(raw.get("camera_type") or CAMERA_TYPE_WEBCAM)
        defaults["camera_name"] = str(raw.get("camera_name") or "Living Room Camera")
        defaults["webcam_index"] = int(raw.get("webcam_index") or 0)
        defaults["ip_address"] = str(raw.get("ip_address") or "")
        defaults["rtsp_url"] = str(raw.get("rtsp_url") or "")
        defaults["username"] = str(raw.get("username") or "")

        enc = str(raw.get("password_enc") or "")
        if enc:
            key_bytes = hashlib.sha256(str(secret_path.resolve()).encode("utf-8")).digest()
            xored = base64.b64decode(enc.encode("ascii"))
            pwd_bytes = bytes(b ^ key_bytes[i % len(key_bytes)] for i, b in enumerate(xored))
            defaults["password"] = pwd_bytes.decode("utf-8", errors="ignore")
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return defaults


def clear_protected_camera_config(repo_root: Path) -> None:
    """Delete saved camera credentials/configuration from local storage."""
    secret_path = repo_root / "sessions" / ".elderly_secrets.json"
    secret_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class CameraFrameSnapshot:
    """Thread-safe container holding the most recent decoded BGR frame and metadata."""

    frame_bgr: np.ndarray
    timestamp_s: float
    frame_index: int
    capture_epoch: float
    fps: Optional[float]


@dataclass(frozen=True)
class CameraStatusSnapshot:
    """Thread-safe camera connection status for Dashboard & Monitoring overview."""

    state: str                 # "Disconnected" | "Connecting" | "Connected" | "Reconnecting" | "Error"
    connected: bool
    camera_name: str
    camera_type: str
    masked_source: str
    fps: Optional[float]
    frames_captured: int
    frame_drops: int
    reconnect_attempts: int
    last_frame_age_sec: Optional[float]
    last_error: str
    worker_alive: bool


class BackgroundCameraManager:
    """Single-owner background camera worker with thread-safe latest-frame buffer and auto-reconnect."""

    def __init__(
        self,
        *,
        reconnect_interval_sec: float = 5.0,
        max_consecutive_failures: int = 5,
        open_timeout_ms: int = 5000,
        read_timeout_ms: int = 4000,
        capture_factory: Callable[[Union[int, str]], cv2.VideoCapture] = cv2.VideoCapture,
    ) -> None:
        self.reconnect_interval_sec = max(0.5, float(reconnect_interval_sec))
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.open_timeout_ms = int(open_timeout_ms)
        self.read_timeout_ms = int(read_timeout_ms)
        self._capture_factory = capture_factory

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._source: Optional[Union[int, str]] = None
        self._source_kind: str = "unknown"
        self._camera_name: str = "Primary Camera"
        self._camera_type: str = CAMERA_TYPE_WEBCAM
        self._masked_source: str = "None"

        self._state: str = "Disconnected"
        self._latest_frame: Optional[CameraFrameSnapshot] = None
        self._frames_captured: int = 0
        self._frame_drops: int = 0
        self._reconnect_attempts: int = 0
        self._last_error: str = ""
        self._reported_fps: float = 0.0
        self._capture_timestamps: Deque[float] = deque(maxlen=60)

    def owns_webcam_index(self, index: int) -> bool:
        """Return True if this manager currently owns webcam `index` so scanners skip it."""
        with self._lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and self._source_kind == "camera"
                and self._source == int(index)
            )

    def is_same_active_source(self, source: Union[int, str], camera_name: str = "") -> bool:
        """Return True if a worker is already running/connecting for this exact source."""
        norm_arg, _ = parse_source(source)
        with self._lock:
            return bool(
                self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
                and self._source == norm_arg
                and (not camera_name or self._camera_name == camera_name)
            )

    def connect(
        self,
        source: Union[int, str],
        *,
        camera_name: str = "Primary Camera",
        camera_type: str = CAMERA_TYPE_WEBCAM,
    ) -> None:
        """Start background worker for `source`, avoiding duplicate workers on Streamlit reruns."""
        norm_arg, kind = parse_source(source)
        if self.is_same_active_source(norm_arg, camera_name=camera_name):
            return

        # Cleanly stop any prior stream owner before switching camera source
        self.disconnect()

        with self._lock:
            self._stop_event.clear()
            self._source = norm_arg
            self._source_kind = kind
            self._camera_name = str(camera_name or "Primary Camera")
            self._camera_type = str(camera_type or CAMERA_TYPE_WEBCAM)
            self._masked_source = (
                f"Webcam {norm_arg}"
                if kind == "camera"
                else mask_rtsp_credentials(str(norm_arg))
            )
            self._state = "Connecting"
            self._latest_frame = None
            self._frames_captured = 0
            self._frame_drops = 0
            self._reconnect_attempts = 0
            self._last_error = ""
            self._reported_fps = 0.0
            self._capture_timestamps.clear()

            t = threading.Thread(
                target=self._worker_loop,
                args=(norm_arg, kind),
                name=f"ElderlyCameraWorker-{kind}",
                daemon=True,
            )
            self._thread = t
            t.start()

    def disconnect(self) -> None:
        """Stop background capture thread cleanly and release camera state."""
        self._stop_event.set()
        with self._lock:
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        with self._lock:
            self._thread = None
            self._state = "Disconnected"
            self._latest_frame = None

    def reconnect(self) -> None:
        """Restart the current active/configured source connection cleanly."""
        with self._lock:
            src = self._source
            name = self._camera_name
            ctype = self._camera_type
        if src is None:
            return
        self.disconnect()
        self.connect(src, camera_name=name, camera_type=ctype)

    def get_latest_frame(self) -> Optional[CameraFrameSnapshot]:
        """Non-blocking fetch of the latest decoded frame (returns None if unavailable)."""
        with self._lock:
            return self._latest_frame

    def get_status(self) -> CameraStatusSnapshot:
        """Return thread-safe snapshot of connection health, FPS, drops, and errors."""
        with self._lock:
            fps = estimate_fps_from_timestamps(list(self._capture_timestamps))
            if fps is None and is_fps_plausible(self._reported_fps):
                fps = float(self._reported_fps)
            age: Optional[float] = None
            if self._latest_frame is not None:
                age = max(0.0, time.time() - self._latest_frame.capture_epoch)
            alive = bool(self._thread is not None and self._thread.is_alive())
            return CameraStatusSnapshot(
                state=self._state,
                connected=(self._state == "Connected"),
                camera_name=self._camera_name,
                camera_type=self._camera_type,
                masked_source=self._masked_source,
                fps=fps,
                frames_captured=self._frames_captured,
                frame_drops=self._frame_drops,
                reconnect_attempts=self._reconnect_attempts,
                last_frame_age_sec=age,
                last_error=mask_rtsp_credentials(self._last_error),
                worker_alive=alive,
            )

    def _open_capture(self, source_arg: Union[int, str], kind: str) -> Optional[cv2.VideoCapture]:
        if kind == "stream":
            # Prevent indefinite FFmpeg/RTSP socket stalls inside background thread
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
        cap = self._capture_factory(source_arg)
        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return None

        for prop_name, val in (
            ("CAP_PROP_BUFFERSIZE", 1.0),
            ("CAP_PROP_OPEN_TIMEOUT_MSEC", float(self.open_timeout_ms)),
            ("CAP_PROP_READ_TIMEOUT_MSEC", float(self.read_timeout_ms)),
        ):
            prop_id = getattr(cv2, prop_name, None)
            if prop_id is not None:
                try:
                    cap.set(prop_id, val)
                except Exception:
                    pass
        if kind == "camera":
            try:
                disable_auto_exposure_and_wb(cap)
            except Exception:
                pass
        return cap

    def _sleep_interruptible(self, total_sec: float) -> None:
        end_t = time.monotonic() + max(0.0, float(total_sec))
        while not self._stop_event.is_set():
            rem = end_t - time.monotonic()
            if rem <= 0.0:
                break
            self._stop_event.wait(timeout=min(0.2, rem))

    def _worker_loop(self, source_arg: Union[int, str], kind: str) -> None:
        start_perf = time.perf_counter()
        cap: Optional[cv2.VideoCapture] = None
        consecutive_failures = 0

        try:
            while not self._stop_event.is_set():
                if cap is None:
                    with self._lock:
                        self._state = "Reconnecting" if self._reconnect_attempts > 0 else "Connecting"
                    cap = self._open_capture(source_arg, kind)
                    if cap is None:
                        with self._lock:
                            self._reconnect_attempts += 1
                            self._state = "Reconnecting"
                            self._last_error = f"Unable to open {kind} source ({self._masked_source}); retrying..."
                        logger.warning("ElderlyCameraWorker open failed for %s; retry #%d", self._masked_source, self._reconnect_attempts)
                        self._sleep_interruptible(self.reconnect_interval_sec)
                        continue

                    consecutive_failures = 0
                    raw_fps = 0.0
                    try:
                        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    except Exception:
                        raw_fps = 0.0
                    with self._lock:
                        self._reported_fps = raw_fps
                        self._state = "Connected"
                        self._last_error = ""

                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    with self._lock:
                        self._frame_drops += 1
                    if kind == "file":
                        # Video file EOF: loop back cleanly if needed, or stop gracefully
                        try:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        except Exception:
                            pass
                        if consecutive_failures >= self.max_consecutive_failures:
                            cap.release()
                            cap = None
                            self._sleep_interruptible(0.5)
                        continue

                    if consecutive_failures >= self.max_consecutive_failures:
                        with self._lock:
                            self._reconnect_attempts += 1
                            self._state = "Reconnecting"
                            self._last_error = f"Stream interrupted after {consecutive_failures} failed reads; reconnecting..."
                        logger.warning("ElderlyCameraWorker lost stream %s; reconnecting", self._masked_source)
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                        self._sleep_interruptible(self.reconnect_interval_sec)
                    else:
                        self._sleep_interruptible(0.05)
                    continue

                consecutive_failures = 0
                now_perf = time.perf_counter()
                now_epoch = time.time()
                with self._lock:
                    self._state = "Connected"
                    self._last_error = ""
                    self._frames_captured += 1
                    idx = self._frames_captured
                    self._capture_timestamps.append(now_perf)
                    fps_est = estimate_fps_from_timestamps(list(self._capture_timestamps))
                    if fps_est is None and is_fps_plausible(self._reported_fps):
                        fps_est = float(self._reported_fps)
                    self._latest_frame = CameraFrameSnapshot(
                        frame_bgr=frame,
                        timestamp_s=now_perf - start_perf,
                        frame_index=idx,
                        capture_epoch=now_epoch,
                        fps=fps_est,
                    )

                if kind == "file":
                    self._sleep_interruptible(min(0.04, 1.0 / (self._reported_fps or 25.0)))
        except Exception as exc:
            with self._lock:
                self._state = "Error"
                self._last_error = mask_rtsp_credentials(str(exc))
            logger.exception("Unexpected error in ElderlyCameraWorker for %s", self._masked_source)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._lock:
                if self._stop_event.is_set():
                    self._state = "Disconnected"


_MANAGERS_LOCK = threading.Lock()
_MANAGERS: Dict[str, BackgroundCameraManager] = {}


def get_camera_manager(db_path: Path) -> BackgroundCameraManager:
    """Return process-wide singleton BackgroundCameraManager keyed by DB path (survives reruns)."""
    key = str(Path(db_path).resolve())
    with _MANAGERS_LOCK:
        mgr = _MANAGERS.get(key)
        if mgr is None:
            mgr = BackgroundCameraManager()
            _MANAGERS[key] = mgr
        return mgr


def stop_all_camera_managers() -> None:
    """Cleanly stop every active BackgroundCameraManager (for shutdown/tests)."""
    with _MANAGERS_LOCK:
        managers = list(_MANAGERS.values())
        _MANAGERS.clear()
    for m in managers:
        m.disconnect()


def detect_available_webcams_safe(
    manager: BackgroundCameraManager,
    indices: Tuple[int, ...] = (0, 1, 2, 3),
) -> List[CameraProbeResult]:
    """Probe free webcams cleanly without opening any index currently owned by `manager`."""
    probe_list: List[int] = []
    results: List[CameraProbeResult] = []
    for idx in indices:
        if manager.owns_webcam_index(idx):
            st = manager.get_status()
            results.append(
                CameraProbeResult(
                    index=idx,
                    width=0,
                    height=0,
                    reported_fps=float(st.fps or 0.0),
                )
            )
        else:
            probe_list.append(idx)
    if probe_list:
        results.extend(list_available_cameras(probe_list))
    results.sort(key=lambda r: r.index)
    return results


def validate_camera_source(
    source: Union[int, str],
    *,
    manager: Optional[BackgroundCameraManager] = None,
) -> Tuple[bool, str]:
    """Validate camera/RTSP stream availability safely (never leaking passwords)."""
    norm_arg, kind = parse_source(source)
    masked = f"Webcam {norm_arg}" if kind == "camera" else mask_rtsp_credentials(str(norm_arg))
    if manager is not None and manager.is_same_active_source(norm_arg):
        st = manager.get_status()
        if st.connected:
            return True, f"{masked} is already connected and streaming."

    if kind == "stream":
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;4000000")

    cap = cv2.VideoCapture(norm_arg)
    try:
        for prop_name, val in (("CAP_PROP_OPEN_TIMEOUT_MSEC", 4000.0), ("CAP_PROP_READ_TIMEOUT_MSEC", 3000.0)):
            prop_id = getattr(cv2, prop_name, None)
            if prop_id is not None:
                try:
                    cap.set(prop_id, val)
                except Exception:
                    pass
        if not cap.isOpened():
            return False, f"Connection failed: could not open {masked}."
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, f"Connected to {masked}, but no video frame arrived."
        h, w = frame.shape[:2]
        return True, f"Validated {masked} ({w}x{h} frame received)."
    except Exception as exc:
        return False, f"Validation error for {masked}: {mask_rtsp_credentials(str(exc))}"
    finally:
        cap.release()
