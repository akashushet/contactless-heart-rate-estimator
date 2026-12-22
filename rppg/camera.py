"""Camera, IP stream, and video file input with accurate timestamps and FPS estimation."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Reasonable bounds for validating container/driver-reported FPS.
MIN_VALID_FPS = 5.0
MAX_VALID_FPS = 240.0

_STREAM_PREFIXES = ("http://", "https://", "rtsp://", "rtsps://", "rtmp://", "udp://")
BROWSER_WEBCAM_SOURCE = "__browser_webrtc__"


SourceType = Union[int, str, Path]


@dataclass(frozen=True)
class FrameData:
    """Single video frame paired with its monotonic timestamp in seconds."""

    frame: np.ndarray
    timestamp: float
    frame_index: int
    source_pos_msec: Optional[float] = None


@dataclass(frozen=True)
class CameraProbeResult:
    """Metadata for a probed local camera index."""

    index: int
    opened: bool
    readable: bool
    width: int = 0
    height: int = 0
    reported_fps: float = 0.0


@dataclass
class ControlAttempt:
    """Outcome of attempting to configure an OpenCV capture property."""

    name: str
    target_value: float
    before_value: Optional[float]
    set_returned: bool
    after_value: Optional[float]
    succeeded: bool
    error: Optional[str] = None


def is_stream_url(source: SourceType) -> bool:
    """Return True if source looks like an IP/network stream URL."""
    if not isinstance(source, str):
        return False
    lowered = source.strip().lower()
    return lowered.startswith(_STREAM_PREFIXES)


def parse_source(source: SourceType) -> Tuple[Union[int, str], str]:
    """Normalize source into (opencv_arg, kind) where kind is 'camera', 'stream', or 'file'."""
    if isinstance(source, int) and not isinstance(source, bool):
        if source < 0:
            raise ValueError(f"Camera index must be non-negative, got {source}")
        return source, "camera"

    if isinstance(source, Path):
        return str(source), "file"

    if isinstance(source, str):
        stripped = source.strip()
        if not stripped:
            raise ValueError("Source string cannot be empty.")
        if stripped == BROWSER_WEBCAM_SOURCE:
            return BROWSER_WEBCAM_SOURCE, "browser"
        if stripped.isdigit():
            return int(stripped), "camera"
        if is_stream_url(stripped):
            return stripped, "stream"
        return stripped, "file"

    raise TypeError(f"Unsupported source type: {type(source).__name__}")


def is_fps_plausible(fps: Optional[float]) -> bool:
    """Check whether an FPS value is finite and within realistic camera/video bounds."""
    if fps is None:
        return False
    try:
        val = float(fps)
    except (TypeError, ValueError):
        return False
    return math.isfinite(val) and MIN_VALID_FPS <= val <= MAX_VALID_FPS


def estimate_fps_from_timestamps(timestamps: Sequence[float]) -> Optional[float]:
    """Estimate frame rate (Hz) from monotonic frame timestamps in seconds.

    Uses both total span and median inter-frame interval to remain resilient to
    occasional dropped frames while rejecting non-increasing timestamps.
    """
    if len(timestamps) < 2:
        return None

    ts = np.asarray(timestamps, dtype=np.float64)
    diffs = np.diff(ts)
    valid_diffs = diffs[np.isfinite(diffs) & (diffs > 1e-6)]
    if valid_diffs.size == 0:
        return None

    total_span = float(ts[-1] - ts[0])
    if total_span > 1e-6 and len(ts) >= 5:
        span_fps = (len(ts) - 1) / total_span
        if is_fps_plausible(span_fps):
            return float(span_fps)

    median_dt = float(np.median(valid_diffs))
    if median_dt <= 1e-6:
        return None
    median_fps = 1.0 / median_dt
    if not math.isfinite(median_fps) or median_fps <= 0:
        return None
    return float(median_fps)


def list_available_cameras(
    indices: Sequence[int] = (0, 1, 2),
    verify_read: bool = True,
) -> List[CameraProbeResult]:
    """Probe local camera indices (default 0, 1, 2) and return those that open."""
    results: List[CameraProbeResult] = []

    prev_log_level = None
    try:
        if hasattr(cv2, "getLogLevel") and hasattr(cv2, "setLogLevel"):
            prev_log_level = cv2.getLogLevel()
            cv2.setLogLevel(0)
    except Exception:
        prev_log_level = None

    try:
        for idx in indices:
            cap = None
            try:
                cap = cv2.VideoCapture(idx)
                opened = bool(cap is not None and cap.isOpened())
                if not opened:
                    continue

                readable = True
                if verify_read:
                    ok, frame = cap.read()
                    readable = bool(ok and frame is not None and frame.size > 0)

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

                result = CameraProbeResult(
                    index=idx,
                    opened=True,
                    readable=readable,
                    width=width,
                    height=height,
                    reported_fps=reported_fps,
                )
                results.append(result)
                logger.info(
                    "Detected camera index %d (readable=%s, %dx%d, reported_fps=%.2f)",
                    idx,
                    readable,
                    width,
                    height,
                    reported_fps,
                )
            except Exception as exc:
                logger.debug("Error probing camera index %d: %s", idx, exc)
            finally:
                if cap is not None:
                    cap.release()
    finally:
        if prev_log_level is not None:
            try:
                cv2.setLogLevel(prev_log_level)
            except Exception:
                pass

    return results


def _safe_cap_get(cap: cv2.VideoCapture, prop_id: int) -> Optional[float]:
    try:
        val = float(cap.get(prop_id))
        return val if math.isfinite(val) else None
    except Exception:
        return None


def disable_auto_exposure_and_wb(cap: cv2.VideoCapture) -> List[ControlAttempt]:
    """Best-effort attempt to disable auto exposure and auto white balance.

    Different OS camera backends (DirectShow, MSMF, V4L2, AVFoundation) interpret
    CAP_PROP_AUTO_EXPOSURE differently (commonly 0.25 or 0.0 for manual).
    Failures are ignored gracefully and every attempt is logged.
    """
    attempts: List[ControlAttempt] = []

    # 1. Auto Exposure
    ae_prop = getattr(cv2, "CAP_PROP_AUTO_EXPOSURE", None)
    if ae_prop is not None:
        # Try 0.25 (V4L2/OpenCV manual mode) then 0.0 (DSHOW/MSMF manual mode).
        ae_succeeded = False
        for target in (0.25, 0.0):
            before = _safe_cap_get(cap, ae_prop)
            err_msg: Optional[str] = None
            set_ok = False
            try:
                set_ok = bool(cap.set(ae_prop, target))
            except Exception as exc:
                err_msg = str(exc)
            after = _safe_cap_get(cap, ae_prop)
            worked = set_ok and err_msg is None
            attempt = ControlAttempt(
                name="CAP_PROP_AUTO_EXPOSURE",
                target_value=target,
                before_value=before,
                set_returned=set_ok,
                after_value=after,
                succeeded=worked,
                error=err_msg,
            )
            attempts.append(attempt)
            if worked:
                ae_succeeded = True
                logger.info(
                    "Camera control CAP_PROP_AUTO_EXPOSURE set to %.2f "
                    "(before=%s, after=%s)",
                    target,
                    before,
                    after,
                )
                break
        if not ae_succeeded:
            logger.info(
                "Could not disable auto exposure via CAP_PROP_AUTO_EXPOSURE; continuing with driver default."
            )
    else:
        logger.info("OpenCV build does not expose CAP_PROP_AUTO_EXPOSURE.")

    # 2. Auto White Balance
    awb_prop = getattr(cv2, "CAP_PROP_AUTO_WB", None)
    if awb_prop is not None:
        before = _safe_cap_get(cap, awb_prop)
        err_msg = None
        set_ok = False
        try:
            set_ok = bool(cap.set(awb_prop, 0.0))
        except Exception as exc:
            err_msg = str(exc)
        after = _safe_cap_get(cap, awb_prop)
        worked = set_ok and err_msg is None
        attempt = ControlAttempt(
            name="CAP_PROP_AUTO_WB",
            target_value=0.0,
            before_value=before,
            set_returned=set_ok,
            after_value=after,
            succeeded=worked,
            error=err_msg,
        )
        attempts.append(attempt)
        if worked:
            logger.info(
                "Camera control CAP_PROP_AUTO_WB set to 0.0 (before=%s, after=%s)",
                before,
                after,
            )
        else:
            logger.info(
                "Could not disable auto white balance via CAP_PROP_AUTO_WB; continuing with driver default."
            )
    else:
        logger.info("OpenCV build does not expose CAP_PROP_AUTO_WB.")

    return attempts


@dataclass
class VideoSource:
    """Unified reader for webcam indices, IP stream URLs, and video files.

    Records an accurate monotonic timestamp (in seconds) for every frame and
    determines the real frame rate without ever hardcoding 30 fps.
    """

    source: SourceType
    lock_camera_controls: bool = True
    fps_window_size: int = 60
    threaded: bool = False

    cap: Optional[cv2.VideoCapture] = field(default=None, init=False, repr=False)
    source_arg: Union[int, str] = field(init=False)
    source_kind: str = field(init=False)
    reported_fps: float = field(default=0.0, init=False)
    control_attempts: List[ControlAttempt] = field(default_factory=list, init=False)

    _frame_index: int = field(default=0, init=False, repr=False)
    _start_perf: Optional[float] = field(default=None, init=False, repr=False)
    _timestamps: Deque[float] = field(init=False, repr=False)
    _pos_msecs: List[float] = field(default_factory=list, init=False, repr=False)
    _last_timestamp: Optional[float] = field(default=None, init=False, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, init=False, repr=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _cond: threading.Condition = field(default_factory=threading.Condition, init=False, repr=False)
    _latest_packet: Optional[FrameData] = field(default=None, init=False, repr=False)
    _capture_eof: bool = field(default=False, init=False, repr=False)
    _capture_error: Optional[BaseException] = field(default=None, init=False, repr=False)
    _capture_timestamps: Deque[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.source_arg, self.source_kind = parse_source(self.source)
        win = max(10, self.fps_window_size)
        self._timestamps = deque(maxlen=win)
        self._capture_timestamps = deque(maxlen=win)

    def open(self) -> "VideoSource":
        """Open the capture device, stream, or video file."""
        if self.cap is not None and self.cap.isOpened():
            return self

        if self.source_kind == "file":
            path = Path(str(self.source_arg))
            if not path.exists():
                raise FileNotFoundError(f"Video file not found: {path}")

        cap = cv2.VideoCapture(self.source_arg)
        if not cap.isOpened():
            cap.release()
            hint = (
                " Server-local OpenCV webcams are not accessible in cloud deployments; "
                "select 'Browser Camera (WebRTC)' in the sidebar instead."
                if self.source_kind == "camera"
                else ""
            )
            raise RuntimeError(
                f"Failed to open {self.source_kind} source: {self.source_arg!r}.{hint}"
            )

        self.cap = cap
        self._frame_index = 0
        self._start_perf = None
        self._timestamps.clear()
        self._capture_timestamps.clear()
        self._pos_msecs.clear()
        self._last_timestamp = None
        self._latest_packet = None
        self._capture_eof = False
        self._capture_error = None
        self._stop_event.clear()

        if self.source_kind in ("camera", "stream"):
            buf_prop = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
            if buf_prop is not None:
                try:
                    cap.set(buf_prop, 1.0)
                except Exception:
                    pass

        raw_fps = _safe_cap_get(cap, cv2.CAP_PROP_FPS)
        self.reported_fps = raw_fps if raw_fps is not None else 0.0

        if is_fps_plausible(self.reported_fps):
            logger.info(
                "Opened %s %r (reported_fps=%.3f)",
                self.source_kind,
                self.source_arg,
                self.reported_fps,
            )
        else:
            logger.warning(
                "Opened %s %r with implausible/missing reported_fps=%.3f; "
                "will estimate FPS from frame timestamps.",
                self.source_kind,
                self.source_arg,
                self.reported_fps,
            )

        if self.source_kind == "camera" and self.lock_camera_controls:
            self.control_attempts = disable_auto_exposure_and_wb(cap)

        if self.threaded:
            self._thread = threading.Thread(
                target=self._capture_loop,
                name=f"VideoSourceCapture-{self.source_kind}",
                daemon=True,
            )
            self._thread.start()

        return self

    def __enter__(self) -> "VideoSource":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Stop capture thread (if any) and release the OpenCV VideoCapture resource."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @property
    def capture_fps(self) -> Optional[float]:
        """Hardware/thread capture FPS from raw capture timestamps."""
        return estimate_fps_from_timestamps(list(self._capture_timestamps))

    def _read_single_packet(self) -> Optional[FrameData]:
        assert self.cap is not None
        ok, frame = self.cap.read()
        if not ok or frame is None or frame.size == 0:
            return None

        pos_msec = (
            _safe_cap_get(self.cap, cv2.CAP_PROP_POS_MSEC)
            if self.source_kind == "file"
            else None
        )
        ts = self._compute_frame_timestamp(pos_msec)
        packet = FrameData(
            frame=frame,
            timestamp=ts,
            frame_index=self._frame_index,
            source_pos_msec=pos_msec,
        )
        self._last_timestamp = ts
        self._frame_index += 1
        return packet

    def _capture_loop(self) -> None:
        """Continuously capture frames, keeping only the latest unconsumed frame."""
        try:
            while not self._stop_event.is_set():
                cap = self.cap
                if cap is None or not cap.isOpened():
                    with self._cond:
                        self._capture_eof = True
                        self._cond.notify_all()
                    break
                packet = self._read_single_packet()
                if packet is None:
                    with self._cond:
                        self._capture_eof = True
                        self._cond.notify_all()
                    break
                with self._cond:
                    self._capture_timestamps.append(packet.timestamp)
                    self._latest_packet = packet
                    self._cond.notify_all()
        except BaseException as exc:  # pragma: no cover - defensive guard
            with self._cond:
                self._capture_error = exc
                self._capture_eof = True
                self._cond.notify_all()

    @property
    def is_open(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    @property
    def estimated_fps(self) -> Optional[float]:
        """FPS estimated from recorded frame timestamps, or None if < 2 frames."""
        return estimate_fps_from_timestamps(list(self._timestamps))

    @property
    def effective_fps(self) -> Optional[float]:
        """Best current estimate of the true frame rate (never hardcoded to 30).

        - For live cameras and IP streams: prefers timestamp-derived FPS once at
          least 10 frames have been observed (since real cameras often drop FPS
          in low light), falling back to plausible reported_fps before then.
        - For video files: prefers timestamp-derived FPS if container PTS
          (CAP_PROP_POS_MSEC) is reliable and enough frames were read, or
          plausible reported_fps.
        """
        est = self.estimated_fps
        if self.source_kind in ("camera", "stream"):
            if len(self._timestamps) >= 10 and is_fps_plausible(est):
                return est
            if is_fps_plausible(self.reported_fps):
                return self.reported_fps
            return est

        # Video file: reported_fps is authoritative when valid; timestamp estimate
        # is used when reported_fps is 0 or implausible (or to reflect VFR).
        if is_fps_plausible(self.reported_fps):
            if len(self._timestamps) >= 10 and is_fps_plausible(est):
                return est
            return self.reported_fps
        return est

    @property
    def frame_size(self) -> Tuple[int, int]:
        """Return (width, height) reported by VideoCapture, or (0, 0)."""
        if self.cap is None:
            return (0, 0)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return (w, h)

    @property
    def total_frames(self) -> Optional[int]:
        """Return container frame count for video files, or None if unavailable."""
        if self.cap is None or self.source_kind != "file":
            return None
        count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return count if count > 0 else None

    def _compute_frame_timestamp(self, pos_msec: Optional[float]) -> float:
        """Determine monotonic timestamp (seconds) for the current frame."""
        if self.source_kind in ("camera", "stream"):
            now = time.perf_counter()
            if self._start_perf is None:
                self._start_perf = now
            ts = now - self._start_perf
            if self._last_timestamp is not None and ts <= self._last_timestamp:
                ts = self._last_timestamp + 1e-6
            return ts

        # Video file: reading frames happens at CPU decode speed, not real time.
        # Prefer container presentation timestamps (CAP_PROP_POS_MSEC) when valid,
        # otherwise derive timestamps from valid reported_fps.
        if pos_msec is not None and math.isfinite(pos_msec) and pos_msec >= 0.0:
            if self._frame_index == 0:
                self._pos_msecs.append(pos_msec)
                return pos_msec / 1000.0

            ts_from_msec = pos_msec / 1000.0
            if self._last_timestamp is not None and ts_from_msec > self._last_timestamp + 1e-6:
                self._pos_msecs.append(pos_msec)
                return ts_from_msec

        # Fallback when container CAP_PROP_POS_MSEC is 0/frozen/missing
        if is_fps_plausible(self.reported_fps):
            return self._frame_index / self.reported_fps

        raise RuntimeError(
            f"Video file {self.source_arg!r} has neither valid CAP_PROP_FPS "
            f"(got {self.reported_fps}) nor advancing CAP_PROP_POS_MSEC timestamps."
        )

    def read_frame(self) -> Optional[FrameData]:
        """Read the next frame and its monotonic timestamp. Returns None at EOF/failure."""
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError("VideoSource is not open. Call open() or use a 'with' block.")

        if self.threaded:
            with self._cond:
                while (
                    self._latest_packet is None
                    and not self._capture_eof
                    and not self._stop_event.is_set()
                ):
                    self._cond.wait(timeout=0.5)
                if self._capture_error is not None:
                    raise RuntimeError(f"Capture thread failed: {self._capture_error}") from self._capture_error
                packet = self._latest_packet
                self._latest_packet = None
            if packet is None:
                return None
            self._timestamps.append(packet.timestamp)
            return packet

        packet = self._read_single_packet()
        if packet is None:
            return None
        self._timestamps.append(packet.timestamp)
        return packet

    def frames(self, max_frames: Optional[int] = None) -> Iterator[FrameData]:
        """Iterate over frames from the source until EOF or max_frames."""
        count = 0
        while max_frames is None or count < max_frames:
            packet = self.read_frame()
            if packet is None:
                break
            yield packet
            count += 1


def open_video_source(
    source: SourceType,
    *,
    threaded: bool = False,
    lock_camera_controls: bool = True,
    webrtc_processor: Optional[object] = None,
):
    """Open either `BrowserCameraSource` (for WebRTC) or `VideoSource` (local/stream/file)."""
    norm, kind = parse_source(source)
    if kind == "browser":
        from rppg.webrtc_camera import BrowserCameraSource

        return BrowserCameraSource(webrtc_processor)  # type: ignore[arg-type]
    return VideoSource(
        norm,
        lock_camera_controls=lock_camera_controls,
        threaded=threaded,
    )
