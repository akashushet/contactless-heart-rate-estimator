"""Thread-safe browser WebRTC camera capture adapter for Streamlit Cloud & mobile/desktop browsers.

Reuses `FrameData` and `estimate_fps_from_timestamps` from `rppg.camera` so incoming
WebRTC frames flow seamlessly into the existing MediaPipe ROI + rPPG pipeline without
rebuilding signal-processing or measurement logic.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from rppg.camera import BROWSER_WEBCAM_SOURCE, FrameData, estimate_fps_from_timestamps

logger = logging.getLogger(__name__)

try:
    from streamlit_webrtc import (
        RTCConfiguration,
        VideoHTMLAttributes,
        VideoProcessorBase,
        WebRtcMode,
        webrtc_streamer,
    )

    WEBRTC_AVAILABLE = True
    _WEBRTC_IMPORT_ERROR = ""
except Exception as _exc:  # pragma: no cover - defensive fallback if optional pkg absent
    WEBRTC_AVAILABLE = False
    _WEBRTC_IMPORT_ERROR = str(_exc)

    class VideoProcessorBase:  # type: ignore[no-redef]
        pass


DEFAULT_ICE_SERVERS: Tuple[Dict[str, Any], ...] = (
    {"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]},
)


@dataclass(frozen=True)
class BrowserCameraStatus:
    """Thread-safe snapshot of active browser WebRTC camera state."""

    playing: bool
    has_frames: bool
    ended: bool
    frames_received: int
    fps: Optional[float]
    resolution: Tuple[int, int]
    error_message: str


def get_browser_rtc_configuration() -> Dict[str, Any]:
    """Return STUN/TURN ICE server configuration, honoring optional Streamlit Secrets TURN overrides."""
    ice_servers = list(DEFAULT_ICE_SERVERS)
    try:
        import streamlit as st

        secrets_ice = st.secrets.get("WEBRTC_ICE_SERVERS")
        if isinstance(secrets_ice, (list, tuple)) and len(secrets_ice) > 0:
            ice_servers = list(secrets_ice)
    except Exception:
        pass
    return {"iceServers": ice_servers}


def get_browser_media_constraints() -> Dict[str, Any]:
    """Return responsive mobile & desktop browser camera constraints (front camera preferred)."""
    return {
        "video": {
            "width": {"ideal": 480, "max": 640},
            "height": {"ideal": 360, "max": 480},
            "frameRate": {"ideal": 20, "max": 24, "min": 12},
            "facingMode": "user",
        },
        "audio": False,
    }


class BrowserCameraProcessor(VideoProcessorBase):
    """Receives live browser WebRTC frames into a bounded thread-safe frame ring."""

    def __init__(self, *, max_buffer_frames: int = 4, max_ingest_width: int = 480) -> None:
        self._cond = threading.Condition()
        self._latest_packet: Optional[FrameData] = None
        self._frame_queue: Deque[FrameData] = deque(maxlen=max(1, int(max_buffer_frames)))
        self._max_ingest_width = int(max_ingest_width) if max_ingest_width > 0 else 0
        self._ended: bool = False
        self._error_message: str = ""
        self._frame_index: int = 0
        self._start_perf: Optional[float] = None
        self._first_pts_s: Optional[float] = None
        self._last_timestamp: Optional[float] = None
        self._frame_resolution: Tuple[int, int] = (0, 0)
        self._capture_timestamps: Deque[float] = deque(maxlen=60)

    def _compute_timestamp(
        self,
        *,
        pts_sec: Optional[float],
        wall_perf: Optional[float] = None,
    ) -> float:
        now_p = float(wall_perf if wall_perf is not None else time.perf_counter())
        if self._start_perf is None:
            self._start_perf = now_p
        wall_elapsed = max(0.0, now_p - self._start_perf)

        candidate = wall_elapsed
        if pts_sec is not None and math.isfinite(pts_sec):
            if self._first_pts_s is None:
                self._first_pts_s = float(pts_sec)
            pts_elapsed = float(pts_sec) - self._first_pts_s
            # Prefer smooth presentation timestamps when they track monotonic wall time
            if pts_elapsed >= 0.0 and abs(pts_elapsed - wall_elapsed) <= 1.5:
                candidate = pts_elapsed

        if self._last_timestamp is not None and candidate <= self._last_timestamp:
            candidate = self._last_timestamp + 1e-4
        return float(candidate)

    def ingest_frame_bgr(
        self,
        frame_bgr: np.ndarray,
        *,
        pts_sec: Optional[float] = None,
        wall_perf: Optional[float] = None,
    ) -> FrameData:
        """Store one incoming BGR frame monotonically into the single-slot buffer."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Received empty browser video frame.")

        h, w = frame_bgr.shape[:2]
        if self._max_ingest_width > 0 and w > self._max_ingest_width:
            new_h = max(1, int(round(h * (self._max_ingest_width / float(w)))))
            arr = np.ascontiguousarray(
                cv2.resize(frame_bgr, (self._max_ingest_width, new_h), interpolation=cv2.INTER_AREA)
            )
            h, w = arr.shape[:2]
        else:
            arr = np.ascontiguousarray(frame_bgr)
        pts_ms = float(pts_sec * 1000.0) if (pts_sec is not None and math.isfinite(pts_sec)) else None

        with self._cond:
            self._ended = False
            self._error_message = ""
            ts = self._compute_timestamp(pts_sec=pts_sec, wall_perf=wall_perf)
            idx = self._frame_index
            self._frame_index += 1
            self._last_timestamp = ts
            self._frame_resolution = (int(w), int(h))
            self._capture_timestamps.append(ts)
            pkt = FrameData(
                frame=arr,
                timestamp=ts,
                frame_index=idx,
                source_pos_msec=pts_ms,
            )
            self._latest_packet = pkt
            self._frame_queue.append(pkt)
            self._cond.notify_all()
            return pkt

    def recv(self, frame: Any) -> Any:
        """WebRTC video callback: convert `av.VideoFrame` to BGR, store latest, pass through."""
        try:
            pts_sec: Optional[float] = None
            if getattr(frame, "pts", None) is not None and getattr(frame, "time_base", None) is not None:
                pts_sec = float(frame.pts * frame.time_base)
            bgr = frame.to_ndarray(format="bgr24")
            self.ingest_frame_bgr(bgr, pts_sec=pts_sec)
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            logger.warning("BrowserCameraProcessor frame error: %s", exc)
            with self._cond:
                self._error_message = str(exc)
                self._cond.notify_all()
        return frame

    def on_ended(self) -> None:
        """Release buffered frames and wake any consumers when WebRTC stops or disconnects."""
        with self._cond:
            self._ended = True
            self._latest_packet = None
            self._frame_queue.clear()
            self._cond.notify_all()

    @property
    def capture_fps(self) -> Optional[float]:
        """Actual browser capture FPS estimated from incoming timestamps."""
        with self._cond:
            ts_list = list(self._capture_timestamps)
        return estimate_fps_from_timestamps(ts_list)

    def get_status(self, *, playing: bool = True) -> BrowserCameraStatus:
        """Return thread-safe snapshot of browser camera streaming metrics."""
        with self._cond:
            ts_list = list(self._capture_timestamps)
            has_frames = self._latest_packet is not None or self._frame_index > 0
            ended = self._ended
            count = self._frame_index
            res = self._frame_resolution
            err = self._error_message
        return BrowserCameraStatus(
            playing=bool(playing and not ended),
            has_frames=bool(has_frames),
            ended=bool(ended),
            frames_received=int(count),
            fps=estimate_fps_from_timestamps(ts_list),
            resolution=res,
            error_message=err,
        )

    def wait_next_frame(
        self,
        last_consumed_index: int,
        *,
        timeout_s: float = 0.25,
    ) -> Optional[FrameData]:
        """Block up to `timeout_s` for the earliest buffered frame with frame_index > last_consumed_index."""
        deadline = time.perf_counter() + max(0.01, float(timeout_s))
        with self._cond:
            while True:
                if self._ended:
                    return None
                for q_pkt in self._frame_queue:
                    if q_pkt.frame_index > last_consumed_index:
                        return q_pkt
                pkt = self._latest_packet
                if pkt is not None and pkt.frame_index > last_consumed_index:
                    return pkt
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return None
                self._cond.wait(timeout=rem)


class BrowserCameraSource:
    """VideoSource-compatible iterable yielding new frames from `BrowserCameraProcessor`."""

    source_kind: str = "browser"

    def __init__(
        self,
        processor: Optional[BrowserCameraProcessor],
        *,
        wait_timeout_s: float = 20.0,
    ) -> None:
        self.processor = processor
        self.wait_timeout_s = max(1.0, float(wait_timeout_s))
        self._opened: bool = False
        self._closed: bool = False
        self._consumed_timestamps: Deque[float] = deque(maxlen=60)
        self._last_consumed_index: int = -1

    def open(self) -> "BrowserCameraSource":
        """Validate that an active WebRTC processor is streaming before consuming frames."""
        if self.processor is None:
            raise RuntimeError(
                "Browser camera is not active. Click START in the Browser Camera panel and allow camera access."
            )
        st_snap = self.processor.get_status(playing=True)
        if st_snap.ended:
            raise RuntimeError(
                "Browser camera stream has stopped or disconnected. Click START to reconnect."
            )
        self._closed = False
        self._opened = True
        self._consumed_timestamps.clear()
        self._last_consumed_index = -1
        return self

    def __enter__(self) -> "BrowserCameraSource":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Close this reader instance cleanly without dropping the live browser track."""
        self._closed = True
        self._opened = False

    @property
    def is_open(self) -> bool:
        if not self._opened or self._closed or self.processor is None:
            return False
        return not self.processor.get_status(playing=True).ended

    @property
    def frame_size(self) -> Tuple[int, int]:
        if self.processor is None:
            return (0, 0)
        return self.processor.get_status(playing=True).resolution

    @property
    def capture_fps(self) -> Optional[float]:
        if self.processor is None:
            return None
        return self.processor.capture_fps

    @property
    def effective_fps(self) -> Optional[float]:
        fps = estimate_fps_from_timestamps(list(self._consumed_timestamps))
        if fps is not None:
            return fps
        return self.capture_fps

    def frames(self, max_frames: Optional[int] = None) -> Iterator[FrameData]:
        """Yield strictly unseen `FrameData` packets in arrival order; stop cleanly on disconnect."""
        if not self._opened or self.processor is None:
            raise RuntimeError("BrowserCameraSource is not open. Call open() or use a 'with' block.")

        yielded = 0
        last_activity = time.perf_counter()

        while not self._closed:
            if max_frames is not None and yielded >= max_frames:
                break

            st_snap = self.processor.get_status(playing=True)
            if st_snap.error_message:
                raise RuntimeError(f"Browser camera error: {st_snap.error_message}")
            if st_snap.ended:
                break

            pkt = self.processor.wait_next_frame(self._last_consumed_index, timeout_s=0.25)
            if pkt is None:
                if (time.perf_counter() - last_activity) >= self.wait_timeout_s:
                    raise RuntimeError(
                        "Timed out waiting for frames from browser camera. "
                        "Check that camera permission is allowed and your camera is not paused."
                    )
                continue

            self._last_consumed_index = pkt.frame_index
            self._consumed_timestamps.append(pkt.timestamp)
            last_activity = time.perf_counter()
            yielded += 1
            yield pkt


def is_browser_camera_ready(st_session: Any) -> Tuple[bool, str]:
    """Check whether the browser WebRTC camera is active and has started delivering frames."""
    proc = st_session.get("browser_webrtc_processor")
    playing = bool(st_session.get("browser_webrtc_playing", False))
    if not WEBRTC_AVAILABLE:
        return False, f"streamlit-webrtc is unavailable ({_WEBRTC_IMPORT_ERROR})."
    if not playing or proc is None:
        return (
            False,
            "Browser camera is not running yet. Click **START** in the **Browser Camera** panel above "
            "and allow browser camera permission (or switch source in the sidebar).",
        )
    st_snap = proc.get_status(playing=playing)
    if st_snap.ended:
        return False, "Browser camera disconnected. Click **START** above to reconnect."
    if st_snap.error_message:
        return False, f"Browser camera error: {st_snap.error_message}"
    return True, "ready"


def render_browser_camera_panel(
    *,
    key: str = "pulse_browser_webrtc",
    expanded: bool = True,
) -> Optional[BrowserCameraProcessor]:
    """Render persistent WebRTC Start/Stop camera widget and update shared `st.session_state`."""
    import streamlit as st

    if not WEBRTC_AVAILABLE:
        st.error(
            f"Browser WebRTC camera dependency unavailable (`{_WEBRTC_IMPORT_ERROR}`). "
            "Install `streamlit-webrtc`, `av`, and `opencv-python-headless`, or select another source in the sidebar."
        )
        st.session_state["browser_webrtc_processor"] = None
        st.session_state["browser_webrtc_playing"] = False
        return None

    with st.expander("Browser Camera (WebRTC — Laptop & Mobile Browsers)", expanded=expanded):
        col_cam, col_info = st.columns([1.05, 1.35])
        with col_cam:
            ctx = webrtc_streamer(
                key=key,
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTCConfiguration(get_browser_rtc_configuration()),
                media_stream_constraints=get_browser_media_constraints(),
                video_processor_factory=BrowserCameraProcessor,
                async_processing=True,
                sendback_video=True,
                video_html_attrs=VideoHTMLAttributes(
                    autoPlay=True,
                    controls=False,
                    muted=True,
                    playsInline=True,
                    style={"width": "100%", "maxHeight": "220px", "borderRadius": "10px"},
                ),
            )

        proc = ctx.video_processor if (ctx is not None and ctx.video_processor is not None) else None
        playing = bool(ctx is not None and ctx.state.playing)
        st.session_state["browser_webrtc_ctx"] = ctx
        st.session_state["browser_webrtc_processor"] = proc
        st.session_state["browser_webrtc_playing"] = playing

        with col_info:
            if playing and proc is not None:
                snap = proc.get_status(playing=True)
                fps_txt = f"{snap.fps:.1f} fps" if snap.fps else "measuring..."
                res_txt = f"{snap.resolution[0]}x{snap.resolution[1]}" if snap.resolution[0] > 0 else "initializing..."
                if snap.error_message:
                    st.error(f"Camera error: {snap.error_message}")
                elif snap.has_frames:
                    st.success(
                        f"**Connected & Streaming** (`{res_txt}` @ `{fps_txt}`, "
                        f"`{snap.frames_received}` frames received). "
                        "Use the measurement controls below to analyze BPM."
                    )
                else:
                    st.info("Permission granted — waiting for initial video frames from your browser...")
            elif playing:
                st.info("Connecting WebRTC media track...")
            else:
                st.warning(
                    "**Camera Stopped / Waiting for Permission.** Click **START** on the video box to allow "
                    "camera access on your laptop or mobile browser."
                )
            st.caption(
                "Tip: Browser camera access requires HTTPS (automatic on Streamlit Community Cloud) or `localhost`. "
                "If blocked, click the camera/lock icon in your browser address bar to allow access."
            )

    return proc


@dataclass(frozen=True)
class ProcessedFrameEvent:
    """One completed rPPG frame package produced asynchronously from live capture."""

    pkt: FrameData
    out: Any
    real_fps: Optional[float]
    proc_fps: Optional[float]


class AsyncRPPGRunner:
    """Runs RPPGPipeline processing in a dedicated worker thread decoupled from capture & UI."""

    def __init__(
        self,
        src: Any,
        pipeline: Any,
        *,
        max_process_fps: Optional[float] = 18.0,
        max_queue_events: int = 64,
    ) -> None:
        self._src = src
        self._pipeline = pipeline
        self._max_process_fps = float(max_process_fps) if (max_process_fps and max_process_fps > 0) else None
        self._cond = threading.Condition()
        self._events: Deque[ProcessedFrameEvent] = deque(maxlen=max(4, int(max_queue_events)))
        self._stop_event = threading.Event()
        self._done = False
        self._error: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "AsyncRPPGRunner":
        if self._thread is not None:
            return self
        self._stop_event.clear()
        self._done = False
        self._error = None
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="pulse-rppg-worker",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self, timeout_s: float = 1.5) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    def _worker_loop(self) -> None:
        live_stream_timing = getattr(self._src, "source_kind", "") in ("camera", "stream", "browser")
        loop_perf: Deque[float] = deque(maxlen=60)
        proc_perf: Deque[float] = deque(maxlen=60)
        last_proc_wall: Optional[float] = None
        min_dt = (1.0 / self._max_process_fps) if self._max_process_fps else 0.0

        try:
            for pkt in self._src.frames():
                if self._stop_event.is_set():
                    break

                now_wall = time.perf_counter()
                if min_dt > 0.0 and last_proc_wall is not None and (now_wall - last_proc_wall) < min_dt:
                    time.sleep(0.001)
                    continue

                loop_perf.append(now_wall)
                real_fps = (
                    estimate_fps_from_timestamps(list(loop_perf))
                    if (live_stream_timing and len(loop_perf) >= 5)
                    else self._src.effective_fps
                )
                if real_fps is None:
                    real_fps = self._src.effective_fps

                out = self._pipeline.process_frame(pkt.frame, pkt.timestamp)
                done_wall = time.perf_counter()
                last_proc_wall = done_wall
                proc_perf.append(done_wall)
                proc_fps = (
                    estimate_fps_from_timestamps(list(proc_perf))
                    if len(proc_perf) >= 5
                    else real_fps
                )

                ev = ProcessedFrameEvent(
                    pkt=pkt,
                    out=out,
                    real_fps=real_fps,
                    proc_fps=proc_fps,
                )
                with self._cond:
                    self._events.append(ev)
                    self._cond.notify_all()

                # Yield GIL briefly so WebRTC asyncio/aiortc track encoding never starves
                time.sleep(0.002)
        except BaseException as exc:
            if not self._stop_event.is_set():
                with self._cond:
                    self._error = exc
        finally:
            with self._cond:
                self._done = True
                self._cond.notify_all()

    def iter_events(self, is_running_fn: Callable[[], bool], *, poll_timeout_s: float = 0.12) -> Iterator[ProcessedFrameEvent]:
        """Yield buffered ProcessedFrameEvent batches smoothly on the calling UI thread."""
        self.start()
        try:
            while True:
                if not is_running_fn():
                    break
                batch: List[ProcessedFrameEvent] = []
                err: Optional[BaseException] = None
                done = False
                with self._cond:
                    if not self._events and not self._done:
                        self._cond.wait(timeout=poll_timeout_s)
                    while self._events:
                        batch.append(self._events.popleft())
                    err = self._error
                    done = self._done

                for ev in batch:
                    if not is_running_fn():
                        return
                    yield ev

                if err is not None:
                    raise err
                if done:
                    break
        finally:
            self.stop()


def iter_pipeline_outputs(
    src: Any,
    pipeline: Any,
    *,
    is_running_fn: Callable[[], bool],
    sleep_for_file: bool = True,
    max_browser_process_fps: float = 18.0,
) -> Iterator[ProcessedFrameEvent]:
    """Yield processed rPPG events using async worker isolation for browser WebRTC streams."""
    src_kind = str(getattr(src, "source_kind", ""))
    if src_kind == "browser":
        runner = AsyncRPPGRunner(src, pipeline, max_process_fps=max_browser_process_fps)
        yield from runner.iter_events(is_running_fn)
        return

    live_stream_timing = src_kind in ("camera", "stream")
    loop_perf: Deque[float] = deque(maxlen=60)
    proc_perf: Deque[float] = deque(maxlen=60)
    for pkt in src.frames():
        if not is_running_fn():
            break
        loop_perf.append(time.perf_counter())
        real_fps = (
            estimate_fps_from_timestamps(list(loop_perf))
            if (live_stream_timing and len(loop_perf) >= 5)
            else src.effective_fps
        )
        if real_fps is None:
            real_fps = src.effective_fps
        out = pipeline.process_frame(pkt.frame, pkt.timestamp)
        proc_perf.append(time.perf_counter())
        proc_fps = estimate_fps_from_timestamps(list(proc_perf)) if len(proc_perf) >= 5 else real_fps
        yield ProcessedFrameEvent(pkt=pkt, out=out, real_fps=real_fps, proc_fps=proc_fps)
        if sleep_for_file and src_kind == "file":
            eff = src.effective_fps or 25.0
            time.sleep(min(0.04, 0.5 / eff))


def render_live_overlay_frame(
    video_placeholder: Any,
    frame_bgr: np.ndarray,
    out: Any,
    *,
    fps: Optional[float],
    is_browser: bool,
    last_preview_ts: Optional[float],
    draw_overlay_fn: Callable[..., np.ndarray],
    extra_overlay_fn: Optional[Callable[[np.ndarray, Any], np.ndarray]] = None,
    max_preview_fps: float = 7.5,
    max_preview_width: int = 480,
) -> Optional[float]:
    """Render live annotated overlay while throttling & JPEG-compressing browser WebSocket updates."""
    ts = float(getattr(out, "timestamp_s", 0.0))
    if is_browser and last_preview_ts is not None:
        dt = ts - float(last_preview_ts)
        if 0.0 <= dt < (1.0 / max(1.0, float(max_preview_fps))):
            return last_preview_ts

    vis_rgb = draw_overlay_fn(frame_bgr, out, fps=fps)
    if extra_overlay_fn is not None:
        vis_rgb = extra_overlay_fn(vis_rgb, out)

    if not is_browser:
        video_placeholder.image(vis_rgb, channels="RGB", use_container_width=True)
        return ts

    h, w = vis_rgb.shape[:2]
    if max_preview_width > 0 and w > max_preview_width:
        nh = max(1, int(round(h * (max_preview_width / float(w)))))
        vis_rgb = cv2.resize(vis_rgb, (max_preview_width, nh), interpolation=cv2.INTER_AREA)

    vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if ok:
        video_placeholder.image(bytes(enc.tobytes()), use_container_width=True)
    else:  # pragma: no cover - defensive fallback
        video_placeholder.image(vis_rgb, channels="RGB", use_container_width=True)
    return ts
