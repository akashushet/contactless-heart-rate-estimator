"""Unit and synthetic-video tests for rppg.camera."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pytest

from rppg.camera import (
    CameraProbeResult,
    VideoSource,
    disable_auto_exposure_and_wb,
    estimate_fps_from_timestamps,
    is_fps_plausible,
    list_available_cameras,
    parse_source,
)


class _FakeCapture:
    """Minimal fake cv2.VideoCapture for deterministic unit tests."""

    def __init__(
        self,
        *,
        opened: bool = True,
        props: Optional[Dict[int, float]] = None,
        frames: Optional[List[np.ndarray]] = None,
        pos_msecs: Optional[List[float]] = None,
        set_behavior: Optional[Dict[int, Any]] = None,
    ) -> None:
        self._opened = opened
        self.props: Dict[int, float] = dict(props or {})
        self._frames = list(frames) if frames is not None else []
        self._pos_msecs = list(pos_msecs) if pos_msecs is not None else []
        self._set_behavior = dict(set_behavior or {})
        self._idx = 0
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_POS_MSEC and self._pos_msecs:
            pos_idx = max(0, min(self._idx - 1, len(self._pos_msecs) - 1))
            return float(self._pos_msecs[pos_idx])
        return float(self.props.get(prop_id, 0.0))

    def set(self, prop_id: int, value: float) -> bool:
        behavior = self._set_behavior.get(prop_id, False)
        if isinstance(behavior, Exception):
            raise behavior
        if callable(behavior):
            ok = bool(behavior(value))
            if ok:
                self.props[prop_id] = value
            return ok
        if behavior:
            self.props[prop_id] = value
            return True
        return False

    def read(self):
        if not self._opened or self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self._opened = False
        self.released = True


def test_parse_source_variants() -> None:
    assert parse_source(0) == (0, "camera")
    assert parse_source("2") == (2, "camera")
    assert parse_source("http://192.168.1.42:8080/video") == (
        "http://192.168.1.42:8080/video",
        "stream",
    )
    assert parse_source("rtsp://user:pass@10.0.0.2/h264") == (
        "rtsp://user:pass@10.0.0.2/h264",
        "stream",
    )
    assert parse_source(Path("clip.mp4")) == ("clip.mp4", "file")
    assert parse_source("samples/face.avi") == ("samples/face.avi", "file")

    with pytest.raises(ValueError):
        parse_source(-1)
    with pytest.raises(ValueError):
        parse_source("   ")
    with pytest.raises(TypeError):
        parse_source(True)


def test_is_fps_plausible() -> None:
    assert not is_fps_plausible(None)
    assert not is_fps_plausible(0.0)
    assert not is_fps_plausible(-10.0)
    assert not is_fps_plausible(2.0)
    assert not is_fps_plausible(1000.0)
    assert not is_fps_plausible(math.nan)
    assert not is_fps_plausible(math.inf)
    assert is_fps_plausible(15.0)
    assert is_fps_plausible(24.0)
    assert is_fps_plausible(29.97)
    assert is_fps_plausible(60.0)


def test_estimate_fps_from_timestamps() -> None:
    assert estimate_fps_from_timestamps([]) is None
    assert estimate_fps_from_timestamps([0.0]) is None

    # Uniform 24 Hz timestamps
    ts_24 = [i / 24.0 for i in range(48)]
    est = estimate_fps_from_timestamps(ts_24)
    assert est is not None
    assert est == pytest.approx(24.0, rel=1e-3)

    # Variable frame rate around 20 Hz
    dts = [0.045, 0.055, 0.050, 0.048, 0.052] * 6
    ts_vfr = [0.0]
    for dt in dts:
        ts_vfr.append(ts_vfr[-1] + dt)
    est_vfr = estimate_fps_from_timestamps(ts_vfr)
    assert est_vfr is not None
    assert est_vfr == pytest.approx(20.0, rel=1e-2)


def test_real_synthetic_video_file_non_30_fps(tmp_path: Path) -> None:
    """Write an actual video file at 24 fps and verify timestamps and FPS."""
    video_path = tmp_path / "synthetic_24fps.avi"
    target_fps = 24.0
    width, height = 160, 120
    num_frames = 36

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, target_fps, (width, height))
    assert writer.isOpened(), "Failed to create synthetic test video with OpenCV"

    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), (i * 5) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    with VideoSource(video_path) as src:
        assert src.is_open
        assert src.frame_size == (width, height)
        assert src.reported_fps == pytest.approx(target_fps, abs=0.5)

        packets = list(src.frames())
        assert len(packets) == num_frames
        assert [p.frame_index for p in packets] == list(range(num_frames))

        timestamps = [p.timestamp for p in packets]
        assert all(t2 > t1 for t1, t2 in zip(timestamps, timestamps[1:]))
        assert src.effective_fps is not None
        assert src.effective_fps == pytest.approx(target_fps, abs=1.0)
        assert src.effective_fps != pytest.approx(30.0, abs=1.0)

    assert not src.is_open


def test_missing_video_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(FileNotFoundError):
        VideoSource(missing).open()


def test_live_camera_bad_reported_fps_uses_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    """When CAP_PROP_FPS is 0 or 1000, estimate real fps from frame timestamps (never 30)."""
    dummy_frame = np.zeros((64, 64, 3), dtype=np.uint8)
    fake_cap = _FakeCapture(
        opened=True,
        props={
            cv2.CAP_PROP_FPS: 0.0,
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 64,
        },
        frames=[dummy_frame] * 20,
    )

    monkeypatch.setattr(cv2, "VideoCapture", lambda arg: fake_cap)

    # Simulate a webcam running at 18 Hz (dt = 1/18 s)
    clock = {"t": 100.0}

    def fake_perf_counter() -> float:
        val = clock["t"]
        clock["t"] += 1.0 / 18.0
        return val

    monkeypatch.setattr("rppg.camera.time.perf_counter", fake_perf_counter)

    with VideoSource(0, lock_camera_controls=False) as src:
        packets = list(src.frames())
        assert len(packets) == 20
        assert src.reported_fps == 0.0
        assert src.effective_fps is not None
        assert src.effective_fps == pytest.approx(18.0, rel=1e-2)


def test_video_file_zero_fps_uses_pos_msec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dummy_video = tmp_path / "broken_header.mkv"
    dummy_video.write_bytes(b"placeholder")

    dummy_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    # 15 frames at 20 fps -> 50 ms apart
    pos_msecs = [i * 50.0 for i in range(15)]
    fake_cap = _FakeCapture(
        opened=True,
        props={cv2.CAP_PROP_FPS: 0.0},
        frames=[dummy_frame] * 15,
        pos_msecs=pos_msecs,
    )
    monkeypatch.setattr(cv2, "VideoCapture", lambda arg: fake_cap)

    with VideoSource(dummy_video) as src:
        packets = list(src.frames())
        assert len(packets) == 15
        assert src.effective_fps == pytest.approx(20.0, rel=1e-2)


def test_disable_auto_exposure_and_wb_handles_failures_and_success() -> None:
    # Case 1: failures and exceptions are ignored gracefully
    failing_cap = _FakeCapture(
        props={cv2.CAP_PROP_AUTO_EXPOSURE: 0.75, cv2.CAP_PROP_AUTO_WB: 1.0},
        set_behavior={
            cv2.CAP_PROP_AUTO_EXPOSURE: False,
            cv2.CAP_PROP_AUTO_WB: RuntimeError("unsupported"),
        },
    )
    attempts = disable_auto_exposure_and_wb(failing_cap)  # type: ignore[arg-type]
    assert len(attempts) >= 2
    assert all(not a.succeeded for a in attempts)

    # Case 2: 0.0 succeeds for AE (0.25 fails) and 0.0 succeeds for WB
    partial_cap = _FakeCapture(
        props={cv2.CAP_PROP_AUTO_EXPOSURE: 1.0, cv2.CAP_PROP_AUTO_WB: 1.0},
        set_behavior={
            cv2.CAP_PROP_AUTO_EXPOSURE: lambda val: val == 0.0,
            cv2.CAP_PROP_AUTO_WB: True,
        },
    )
    attempts_ok = disable_auto_exposure_and_wb(partial_cap)  # type: ignore[arg-type]
    succeeded_names = [a.name for a in attempts_ok if a.succeeded]
    assert "CAP_PROP_AUTO_EXPOSURE" in succeeded_names
    assert "CAP_PROP_AUTO_WB" in succeeded_names


def test_list_available_cameras(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.zeros((48, 64, 3), dtype=np.uint8)

    def fake_factory(idx: int):
        if idx == 0:
            return _FakeCapture(
                opened=True,
                props={
                    cv2.CAP_PROP_FRAME_WIDTH: 640,
                    cv2.CAP_PROP_FRAME_HEIGHT: 480,
                    cv2.CAP_PROP_FPS: 30.0,
                },
                frames=[frame],
            )
        if idx == 2:
            return _FakeCapture(
                opened=True,
                props={
                    cv2.CAP_PROP_FRAME_WIDTH: 1280,
                    cv2.CAP_PROP_FRAME_HEIGHT: 720,
                    cv2.CAP_PROP_FPS: 25.0,
                },
                frames=[frame],
            )
        return _FakeCapture(opened=False)

    monkeypatch.setattr(cv2, "VideoCapture", fake_factory)

    found = list_available_cameras((0, 1, 2))
    assert found == [
        CameraProbeResult(
            index=0,
            opened=True,
            readable=True,
            width=640,
            height=480,
            reported_fps=30.0,
        ),
        CameraProbeResult(
            index=2,
            opened=True,
            readable=True,
            width=1280,
            height=720,
            reported_fps=25.0,
        ),
    ]


def test_threaded_capture_keeps_only_latest_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """Threaded VideoSource drops intermediate frames when consumer lags behind capture."""
    import time as _time

    frames = [np.full((32, 32, 3), i, dtype=np.uint8) for i in range(15)]

    class _PacedFakeCapture(_FakeCapture):
        def read(self):
            _time.sleep(0.005)
            return super().read()

    fake_cap = _PacedFakeCapture(
        opened=True,
        props={cv2.CAP_PROP_FPS: 30.0},
        frames=frames,
    )
    monkeypatch.setattr(cv2, "VideoCapture", lambda arg: fake_cap)

    with VideoSource(0, lock_camera_controls=False, threaded=True) as src:
        first = src.read_frame()
        assert first is not None
        # Sleep longer than multiple capture intervals so older frames get overwritten
        _time.sleep(0.05)
        latest = src.read_frame()
        assert latest is not None
        assert latest.frame_index > first.frame_index + 1
