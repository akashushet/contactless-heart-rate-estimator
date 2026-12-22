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
from rppg.webrtc_camera import (
    WEBRTC_AVAILABLE,
    BrowserCameraProcessor,
    BrowserCameraSource,
    get_browser_media_constraints,
    get_browser_rtc_configuration,
    is_browser_camera_ready,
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
