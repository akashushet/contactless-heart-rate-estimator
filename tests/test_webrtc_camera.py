"""Unit & integration tests for Streamlit Cloud Browser WebRTC camera capture (rppg.webrtc_camera)."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time

import av
import numpy as np
import pytest

from rppg.camera import BROWSER_WEBCAM_SOURCE, VideoSource, open_video_source, parse_source
from rppg.estimator import MeasurementSession, RPPGPipeline
from rppg.fitness import RecoverySample, compute_exercise_recovery_metrics
from rppg.roi import FaceROIExtractor
from rppg.webrtc_camera import (
    WEBRTC_AVAILABLE,
    BrowserCameraProcessor,
    BrowserCameraSource,
    get_browser_media_constraints,
    get_browser_rtc_configuration,
    is_browser_camera_ready,
    iter_pipeline_outputs,
    render_live_overlay_frame,
)


def test_requirements_cloud_webrtc_and_single_opencv_headless() -> None:
    """Verify requirements.txt declares streamlit-webrtc, av, and opencv-python-headless (no conflict)."""
    req_path = Path(__file__).resolve().parent.parent / "requirements.txt"
    lines = [ln.strip().lower() for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]

    assert any(ln.startswith("streamlit-webrtc") for ln in lines)
    assert any(ln.startswith("av") for ln in lines)
    assert any(ln.startswith("opencv-python-headless") for ln in lines)
    # Never mix regular opencv-python alongside opencv-python-headless
    assert not any(ln == "opencv-python" or ln.startswith("opencv-python>=") or ln.startswith("opencv-python==") for ln in lines)
    assert WEBRTC_AVAILABLE is True

    pkg_path = Path(__file__).resolve().parent.parent / "packages.txt"
    assert pkg_path.exists(), "packages.txt is required for Streamlit Cloud MediaPipe system libs"
    pkg_lines = {ln.strip().lower() for ln in pkg_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    assert {"libegl1", "libgl1", "libgles2", "libglib2.0-0"}.issubset(pkg_lines)


def test_parse_and_open_video_source_routing(tmp_path: Path) -> None:
    """BROWSER_WEBCAM_SOURCE routes to BrowserCameraSource while preserving IP/file/webcam."""
    assert parse_source(BROWSER_WEBCAM_SOURCE) == (BROWSER_WEBCAM_SOURCE, "browser")
    assert parse_source(0) == (0, "camera")
    assert parse_source("rtsp://192.168.1.50/s1")[1] == "stream"

    proc = BrowserCameraProcessor()
    src_browser = open_video_source(BROWSER_WEBCAM_SOURCE, webrtc_processor=proc)
    assert isinstance(src_browser, BrowserCameraSource)

    dummy_file = tmp_path / "sample.mp4"
    dummy_file.write_bytes(b"")
    src_file = open_video_source(str(dummy_file))
    assert isinstance(src_file, VideoSource)


def test_webrtc_av_frame_recv_monotonic_fps_and_bounded_slot() -> None:
    """BrowserCameraProcessor converts av.VideoFrame to BGR, keeps monotonic timestamps, and bounds memory."""
    proc = BrowserCameraProcessor()

    # Simulate 25 Hz variable-interval WebRTC frames arriving via av.VideoFrame
    for i in range(40):
        arr_rgb = np.full((120, 160, 3), (i % 200, 128, 90), dtype=np.uint8)
        vf = av.VideoFrame.from_ndarray(arr_rgb, format="rgb24")
        vf.pts = i * 40  # ~25 FPS with time_base 1/1000
        vf.time_base = av.Fraction(1, 1000) if hasattr(av, "Fraction") else __import__("fractions").Fraction(1, 1000)
        out_vf = proc.recv(vf)
        assert out_vf is vf

    st_snap = proc.get_status(playing=True)
    assert st_snap.frames_received == 40
    assert st_snap.has_frames is True
    assert st_snap.resolution == (160, 120)
    assert st_snap.fps is not None and st_snap.fps > 10.0

    # Verify bounded single-frame slot (rapid bursts do not accumulate 100s of frames or deliver duplicates)
    with proc._cond:
        latest = proc._latest_packet
        assert latest is not None and latest.frame_index == 39

    # Never returns the same frame twice
    pkt1 = proc.wait_next_frame(38, timeout_s=0.1)
    assert pkt1 is not None and pkt1.frame_index == 39
    pkt_dup = proc.wait_next_frame(39, timeout_s=0.05)
    assert pkt_dup is None


def test_webrtc_source_permission_denial_disconnect_and_restart() -> None:
    """Handle unstarted/denied camera, mid-stream on_ended disconnect, and clean restart."""
    assert is_browser_camera_ready({})[0] is False
    ok_idle, msg_idle = is_browser_camera_ready({"browser_webrtc_playing": False, "browser_webrtc_processor": None})
    assert ok_idle is False and "START" in msg_idle

    # Opening BrowserCameraSource without an active processor raises clear instructions
    with pytest.raises(RuntimeError, match="Click START"):
        BrowserCameraSource(None).open()

    # Connect -> consume 3 unseen frames -> simulate WebRTC STOP / disconnect via on_ended()
    proc1 = BrowserCameraProcessor()
    proc1.ingest_frame_bgr(np.full((80, 100, 3), 120, dtype=np.uint8), pts_sec=0.0)

    consumed_indices = []
    def _producer():
        for k in range(1, 4):
            time.sleep(0.03)
            proc1.ingest_frame_bgr(np.full((80, 100, 3), 120, dtype=np.uint8), pts_sec=k * 0.04)
        time.sleep(0.04)
        proc1.on_ended()

    th = threading.Thread(target=_producer, daemon=True)
    th.start()
    with BrowserCameraSource(proc1, wait_timeout_s=2.0) as src:
        assert src.is_open is True
        assert src.frame_size == (100, 80)
        for pkt in src.frames():
            consumed_indices.append(pkt.frame_index)
    th.join(timeout=2.0)

    assert len(consumed_indices) >= 2
    assert consumed_indices == sorted(set(consumed_indices))  # strictly monotonic, zero duplicates
    assert proc1.get_status(playing=True).ended is True

    # Restart cleanly with a fresh processor session
    proc2 = BrowserCameraProcessor()
    proc2.ingest_frame_bgr(np.full((80, 100, 3), 125, dtype=np.uint8), pts_sec=0.0)
    with BrowserCameraSource(proc2) as src2:
        assert src2.is_open is True


def test_webrtc_browser_frames_drive_rppg_and_fitness_recovery_pipeline() -> None:
    """Incoming BrowserCameraSource frames flow cleanly through RPPGPipeline and Recovery tracking."""
    proc = BrowserCameraProcessor()

    # Drive 10 frames via BrowserCameraSource into real RPPGPipeline (blank frames safely report no_face, no crash)
    with RPPGPipeline(window_sec=10.0, min_window_sec=6.0, landmark_detect_width=480) as pipe:
        def _feed():
            for i in range(6):
                frame = np.zeros((120, 160, 3), dtype=np.uint8)
                proc.ingest_frame_bgr(frame, pts_sec=i * 0.05, wall_perf=100.0 + i * 0.05)
                time.sleep(0.01)
            proc.on_ended()

        th = threading.Thread(target=_feed, daemon=True)
        th.start()
        outputs = []
        with BrowserCameraSource(proc, wait_timeout_s=2.0) as src:
            for pkt in src.frames():
                outputs.append(pipe.process_frame(pkt.frame, pkt.timestamp))
        th.join(timeout=2.0)
        assert len(outputs) >= 1
        assert all(o.estimate.bpm is None for o in outputs)  # Never fabricates BPM on blank video

    # Verify Fitness Baseline & Recovery compute cleanly with real samples (no synthetic/fake fallbacks)
    base = [RecoverySample(-10.0, 68.0, 0.85, series="baseline")]
    rec = [
        RecoverySample(2.0, 128.0, 0.86, series="recovery"),
        RecoverySample(12.0, 134.0, 0.88, series="recovery"),
        RecoverySample(60.0, 102.0, 0.90, series="recovery"),
    ]
    m = compute_exercise_recovery_metrics(baseline_bpm=68.0, samples=rec, baseline_samples=base)
    assert m.peak_after_bpm == pytest.approx(134.0)
    assert m.hrr_1min_bpm == pytest.approx(32.0)

    # Verify mobile/desktop constraints & STUN ICE config
    constraints = get_browser_media_constraints()
    assert constraints["audio"] is False
    assert constraints["video"]["facingMode"] == "user"
    rtc_cfg = get_browser_rtc_configuration()
    assert "iceServers" in rtc_cfg and len(rtc_cfg["iceServers"]) >= 1

    # Verify Elderly background camera service remains cleanly isolated from WebRTC
    elderly_dir = Path(__file__).resolve().parent.parent / "rppg" / "elderly"
    for pyf in elderly_dir.glob("*.py"):
        assert "webrtc_streamer" not in pyf.read_text(encoding="utf-8")


def test_async_runner_decouples_capture_from_slow_rppg_and_throttles_preview() -> None:
    """Capture recv() stays non-blocking during slow rPPG work, survives brief drops, and throttles JPEG preview."""
    proc = BrowserCameraProcessor(max_buffer_frames=4, max_ingest_width=480)
    ingest_durations_ms = []

    class _SlowDummyPipeline:
        def __init__(self) -> None:
            self.processed_timestamps = []

        def process_frame(self, frame_bgr: np.ndarray, timestamp_s: float):
            time.sleep(0.05)  # Simulate heavy CPU work without blocking BrowserCameraProcessor.recv()
            self.processed_timestamps.append(timestamp_s)

            class _Out:
                pass

            out = _Out()
            out.timestamp_s = timestamp_s
            return out

    def _producer() -> None:
        for i in range(12):
            if i == 6:
                time.sleep(0.35)  # Simulate temporary mobile WebRTC frame drop
            arr_rgb = np.full((360, 640, 3), (40 + i * 5, 110, 90), dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(arr_rgb, format="rgb24")
            vf.pts = i * 50
            vf.time_base = av.Fraction(1, 1000) if hasattr(av, "Fraction") else __import__("fractions").Fraction(1, 1000)
            t0 = time.perf_counter()
            proc.recv(vf)
            ingest_durations_ms.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.02)
        time.sleep(0.15)
        proc.on_ended()

    th = threading.Thread(target=_producer, daemon=True)
    th.start()
    pipe = _SlowDummyPipeline()
    events = []
    with BrowserCameraSource(proc, wait_timeout_s=2.5) as src:
        for ev in iter_pipeline_outputs(
            src,
            pipe,
            is_running_fn=lambda: True,
            max_browser_process_fps=25.0,
        ):
            events.append(ev)
    th.join(timeout=3.0)

    assert len(events) >= 3
    assert events[0].pkt.frame.shape[:2] == (270, 480)  # Downscaled cleanly for mobile
    assert max(ingest_durations_ms) < 50.0  # Capture never waited on 50ms rPPG processing
    assert events == sorted(events, key=lambda e: e.pkt.frame_index)

    # Verify browser preview throttling + JPEG encoding
    class _FakePlaceholder:
        def __init__(self) -> None:
            self.calls = []

        def image(self, img, **kwargs) -> None:
            self.calls.append((img, kwargs))

    ph = _FakePlaceholder()
    frame = np.full((270, 480, 3), 120, dtype=np.uint8)
    ts1 = render_live_overlay_frame(
        ph,
        frame,
        events[0].out,
        fps=20.0,
        is_browser=True,
        last_preview_ts=None,
        draw_overlay_fn=lambda f, _o, fps=None: f[:, :, ::-1],
        max_preview_fps=7.5,
    )
    assert ts1 == pytest.approx(events[0].out.timestamp_s)
    assert len(ph.calls) == 1
    assert isinstance(ph.calls[0][0], bytes) and ph.calls[0][0][:2] == b"\xff\xd8"  # JPEG encoded

    # Too soon -> skipped without sending WebSocket image
    ts2 = render_live_overlay_frame(
        ph,
        frame,
        type("_O", (), {"timestamp_s": ts1 + 0.05})(),
        fps=20.0,
        is_browser=True,
        last_preview_ts=ts1,
        draw_overlay_fn=lambda f, _o, fps=None: f[:, :, ::-1],
        max_preview_fps=7.5,
    )
    assert ts2 == pytest.approx(ts1)
    assert len(ph.calls) == 1


def test_face_roi_extractor_tracks_between_mediapipe_detections() -> None:
    """Between periodic detections (detect_interval_s=0.25), LK optical flow tracks ROIs without dropping detection."""
    import cv2

    detect_calls = 0

    with FaceROIExtractor(landmark_detect_width=320, detect_interval_s=0.25) as ext:
        # Build synthetic 468-point facial landmark grid inside a textured 240x320 face patch
        base_lms = np.full((468, 2), [160.0, 120.0], dtype=np.float32)
        base_lms[234] = [95.0, 120.0]
        base_lms[454] = [225.0, 120.0]
        base_lms[33] = [125.0, 100.0]
        base_lms[263] = [195.0, 100.0]
        base_lms[1] = [160.0, 125.0]
        base_lms[6] = [160.0, 105.0]
        base_lms[197] = [160.0, 115.0]
        base_lms[151] = [160.0, 78.0]
        base_lms[108] = [142.0, 78.0]
        base_lms[337] = [178.0, 78.0]
        base_lms[50] = [125.0, 130.0]
        base_lms[280] = [195.0, 130.0]
        base_lms[152] = [160.0, 185.0]
        base_lms[61] = [140.0, 155.0]
        base_lms[291] = [180.0, 155.0]
        for idx, pt in zip(
            [104, 69, 108, 151, 337, 299, 333, 297, 338, 10, 109, 67],
            [(130, 82), (142, 82), (152, 82), (160, 82), (168, 82), (178, 82), (190, 82), (186, 65), (172, 62), (160, 60), (148, 62), (134, 65)],
        ):
            base_lms[idx] = pt
        for idx, pt in zip([117, 118, 101, 205, 187, 123], [(110, 122), (125, 122), (138, 124), (136, 138), (122, 140), (108, 135)]):
            base_lms[idx] = pt
        for idx, pt in zip([346, 347, 330, 425, 411, 352], [(210, 122), (195, 122), (182, 124), (184, 138), (198, 140), (212, 135)]):
            base_lms[idx] = pt

        # Textured skin frame so optical flow tracks rigid facial points accurately
        rng = np.random.default_rng(7)
        base_frame = np.full((240, 320, 3), (110, 135, 175), dtype=np.uint8)
        cv2.circle(base_frame, (125, 100), 6, (40, 40, 40), -1)
        cv2.circle(base_frame, (195, 100), 6, (40, 40, 40), -1)
        cv2.circle(base_frame, (160, 125), 5, (85, 105, 145), -1)
        noise = rng.integers(-6, 7, size=base_frame.shape, dtype=np.int16)
        base_frame = np.clip(base_frame.astype(np.int16) + noise, 20, 235).astype(np.uint8)

        def _fake_detect(frame_bgr, timestamp_s=None):
            nonlocal detect_calls
            detect_calls += 1
            return base_lms.copy(), 1, "mediapipe"

        ext._detect_landmarks = _fake_detect  # type: ignore[method-assign]

        r0 = ext.process_frame(base_frame, timestamp_s=0.00)
        r1 = ext.process_frame(base_frame, timestamp_s=0.05)
        r2 = ext.process_frame(base_frame, timestamp_s=0.10)
        r3 = ext.process_frame(base_frame, timestamp_s=0.26)

        assert r0.face_detected and r0.detection_backend == "mediapipe"
        assert r1.face_detected and r1.detection_backend == "mediapipe_lk"
        assert r2.face_detected and r2.detection_backend == "mediapipe_lk"
        assert r3.face_detected and r3.detection_backend == "mediapipe"
        assert detect_calls == 2  # Ran at t=0.00 and t=0.26; skipped redundant calls at 0.05 and 0.10
        assert r1.rois["forehead"].valid_pixels > 50
