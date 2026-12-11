"""Comprehensive unit, storage, reporting, and Streamlit AppTest coverage for Telemedicine Portal."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rppg.estimator import BPMEstimate, MeasurementResult, PipelineFrameOutput, SegmentEstimate
from rppg.guidance import MESSAGES, GuidanceOutput
from rppg.modes import SESSION_HISTORY_COLUMNS, append_session_history, load_session_history
from rppg.quality import QualityMetrics
from rppg.roi import FrameROIResult, HeadPose
from rppg.telemedicine.doctors import DOCTOR_SPECIALTIES, filter_doctors, get_demo_doctors
from rppg.telemedicine.reports import (
    SIGNAL_UNAVAILABLE_MSG,
    TELEMED_CONSOLIDATED_DISCLAIMER,
    build_consultation_csv_text,
    build_consultation_pdf_bytes,
    build_dark_rppg_waveform_figure,
    compute_signal_quality_pct_and_status,
    evaluate_bpm_threshold_alert,
    evaluate_readiness,
)
from rppg.telemedicine.storage import (
    add_chat_message,
    add_doctor_message,
    add_vital_snapshot,
    cancel_appointment,
    create_appointment,
    load_appointments,
    reschedule_appointment,
    save_clinical_notes,
    save_screening_to_appointment,
    split_appointments_by_group,
)
from rppg.telemedicine.video_call import build_jitsi_embed_html, sanitize_domain, sanitize_room_id


def test_doctor_directory_filters_and_demo_flags() -> None:
    docs = get_demo_doctors()
    assert len(docs) >= 4
    assert all(d.is_demo for d in docs)
    for spec in DOCTOR_SPECIALTIES:
        filtered = filter_doctors(spec)
        if spec == "All":
            assert len(filtered) == len(docs)
        else:
            assert filtered
            assert all(d.specialty == spec for d in filtered)


def test_appointment_booking_persistence_conflict_reschedule_and_cancel(tmp_path: Path) -> None:
    store = tmp_path / "appointments.json"
    today = date.today()
    past = today - timedelta(days=1)

    # Past date rejected
    rec_bad, err_bad = create_appointment(
        store,
        patient_name="Test Patient",
        patient_id="PT-001",
        doctor_id="DR-DEMO-01",
        appointment_date=past,
        time_slot="09:00 AM",
        consultation_type="Video Consultation + rPPG Screening",
        patient_intake="Resting",
        symptoms=["Fatigue"],
        patient_notes="Mild tiredness",
    )
    assert rec_bad is None and err_bad is not None and "past" in err_bad.lower()

    # Valid booking
    rec, err = create_appointment(
        store,
        patient_name="Ananya Rao",
        patient_id="PT-102",
        doctor_id="DR-DEMO-01",
        appointment_date=today,
        time_slot="09:00 AM",
        consultation_type="Video Consultation + rPPG Screening",
        patient_intake="Resting",
        symptoms=["Headache", "Fatigue"],
        patient_notes="Morning check",
    )
    assert err is None and rec is not None
    aid = rec["appointment_id"]
    assert aid.startswith("APT-")
    assert rec["room_id"].startswith("pulse-telemed-")
    assert rec["status"] == "Confirmed"

    # Duplicate slot conflict for same doctor + date + slot prevented
    rec_dup, err_dup = create_appointment(
        store,
        patient_name="Second Patient",
        patient_id="PT-103",
        doctor_id="DR-DEMO-01",
        appointment_date=today,
        time_slot="09:00 AM",
        consultation_type="Follow-up Consultation",
        patient_intake="Resting",
        symptoms=[],
    )
    assert rec_dup is None and err_dup is not None and "conflict" in err_dup.lower()

    # Reschedule works cleanly and persists
    rec_resched, err_resched = reschedule_appointment(store, aid, today + timedelta(days=1), "10:30 AM")
    assert err_resched is None and rec_resched is not None
    assert rec_resched["time_slot"] == "10:30 AM"

    # Snapshots, notes, local demo doctor message, and quick chat persist
    _, snap_err = add_vital_snapshot(store, aid, bpm=74.2, signal_quality_pct=82.0, signal_quality_status="Good", snr_db=6.1)
    assert snap_err is None
    _, chat_err = add_chat_message(store, aid, sender_role="Patient (Demo)", text="Ready for check.")
    assert chat_err is None
    _, notes_err = save_clinical_notes(store, aid, doctor_observations="Calm baseline.", recommendations="Repeat tomorrow.")
    assert notes_err is None
    msg_entry, msg_err = add_doctor_message(store, "DR-DEMO-01", sender_name="Ananya", subject="Prep", message_text="Any fasting needed?")
    assert msg_err is None and msg_entry is not None

    # Cancel keeps record intact in history
    rec_cancel, err_cancel = cancel_appointment(store, aid, reason="Rescheduling later")
    assert err_cancel is None and rec_cancel is not None and rec_cancel["status"] == "Cancelled"
    loaded, warn = load_appointments(store)
    assert warn is None and len(loaded) == 1
    grouped = split_appointments_by_group(loaded)
    assert len(grouped["cancelled"]) == 1

    # Corrupted JSON handled safely without crashing
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{broken json", encoding="utf-8")
    recs_corrupt, warn_corrupt = load_appointments(corrupt)
    assert recs_corrupt == [] and warn_corrupt is not None


def test_jitsi_html_and_sanitization() -> None:
    assert sanitize_room_id("room 123/abc?!") == "room-123-abc"
    assert sanitize_domain("https://meet.jit.si/extra/path") == "meet.jit.si"
    markup = build_jitsi_embed_html(room_id="pulse-telemed-test1", display_name="Demo Patient")
    assert "JitsiMeetExternalAPI" in markup
    assert "pulse-telemed-test1" in markup
    assert "Unable to connect to video meeting provider" in markup


def test_readiness_quality_alerts_waveform_and_17_field_reports() -> None:
    q_pct_good, q_stat_good = compute_signal_quality_pct_and_status(6.5, unstable_pct=3.0)
    assert q_pct_good >= 65.0 and q_stat_good == "Good"
    q_pct_poor, q_stat_poor = compute_signal_quality_pct_and_status(None, unstable_pct=50.0)
    assert q_pct_poor == 0.0 and q_stat_poor == "Poor"

    # Suppress threshold alert when signal quality is Poor; allow on Good
    assert evaluate_bpm_threshold_alert(125.0, "Poor") is None
    alert = evaluate_bpm_threshold_alert(115.0, "Good")
    assert alert is not None and "screening observation" in alert[1].lower()

    # Live readiness indicators reflect actual PipelineFrameOutput metrics
    roi_ok = FrameROIResult(True, {}, 120.0, 0.002, True, HeadPose(1.0, 2.0, 0.0), None)
    qual_ok = QualityMetrics(True, 130.0, 22.0, 1.5, 0.05, {}, False, None, 0.0, False, "good", True, "ok")
    out_ok = PipelineFrameOutput(
        timestamp_s=10.0,
        roi_result=roi_ok,
        quality=qual_ok,
        estimate=BPMEstimate(72.0, 0.9, "POS", "forehead", "ready"),
        guidance=GuidanceOutput("good", 10, MESSAGES["good"], True, 72.0, 0.9, 1.0, 1.0, 0.0, ""),
    )
    readiness = evaluate_readiness(out_ok, 29.5)
    assert readiness["lighting"][1] == "good"
    assert readiness["alignment"][1] == "good"
    assert readiness["fps"][1] == "good"

    # Waveform plotting
    t = np.linspace(0.0, 8.0, 240)
    fig = build_dark_rppg_waveform_figure(t, np.sin(2.0 * np.pi * 1.2 * t), "POS", "forehead")
    assert fig is not None
    plt.close(fig)

    res = MeasurementResult(
        status="completed",
        final_bpm=74.5,
        bpm_min=71.0,
        bpm_max=78.0,
        confidence_level="High",
        clean_seconds=30.0,
        elapsed_seconds=31.2,
        segments=(SegmentEstimate(0, 0.0, 10.0, 74.5, "POS", "forehead", 6.2, True),),
        summary_text="74 BPM, range 71-78",
    )
    appt = {
        "appointment_id": "APT-TEST-1",
        "room_id": "pulse-telemed-test",
        "patient_name": "Test Patient",
        "patient_id": "PT-99",
        "doctor_name": "Dr. Elena Vance (Demo)",
        "specialty": "Cardiologist",
        "appointment_date": date.today().isoformat(),
        "time_slot": "11:00 AM",
        "patient_intake": "Resting",
        "symptoms": ["Fatigue"],
        "patient_notes": "Checking resting rate",
        "doctor_observations": "Steady trace",
        "recommendations": "Routine checkup",
        "snapshots": [{"timestamp": "2026-12-10 10:00:00", "bpm": 74.0, "signal_quality_pct": 80.0, "signal_quality_status": "Good"}],
    }
    pdf_bytes, pdf_err = build_consultation_pdf_bytes(
        appointment=appt,
        result=res,
        signal_quality_pct=81.0,
        signal_quality_status="Good",
        mean_snr_db=6.2,
        bandwidth_sim_pct=20,
        breathing_bpm=14.2,
        hrv_rmssd_ms=32.5,
        consultation_summary=res.summary_text,
    )
    assert pdf_err is None and pdf_bytes is not None and pdf_bytes.startswith(b"%PDF-")

    csv_text = build_consultation_csv_text(
        appointment=appt,
        result=res,
        signal_quality_pct=81.0,
        signal_quality_status="Good",
        mean_snr_db=6.2,
        bandwidth_sim_pct=20,
        breathing_bpm=14.2,
        hrv_rmssd_ms=32.5,
        consultation_summary=res.summary_text,
    )
    assert "APT-TEST-1" in csv_text
    assert SIGNAL_UNAVAILABLE_MSG in csv_text
    assert TELEMED_CONSOLIDATED_DISCLAIMER in csv_text


def test_session_history_telemedicine_and_legacy_preservation(tmp_path: Path) -> None:
    hist_csv = tmp_path / "session_history.csv"
    # Write a pre-existing legacy row (12-column format) without crashing loader
    hist_csv.write_text(
        "timestamp,mode,status,final_bpm,bpm_min,bpm_max,confidence_level,breathing_bpm,hrv_rmssd_ms_experimental,mean_snr_db,clean_seconds,method_used\n"
        "2026-12-09 23:09:51,Live Estimator,completed,71.2,69.0,73.0,High,14.0,35.0,5.20,30.0,POS\n",
        encoding="utf-8",
    )

    res = MeasurementResult(
        status="completed",
        final_bpm=75.0,
        bpm_min=72.0,
        bpm_max=78.0,
        confidence_level="High",
        clean_seconds=30.0,
        elapsed_seconds=32.0,
        segments=(SegmentEstimate(0, 0.0, 10.0, 75.0, "CHROM", "forehead", 5.8, True),),
    )
    append_session_history(
        hist_csv,
        mode="Telemedicine",
        result=res,
        breathing_bpm=15.0,
        hrv_rmssd_ms=31.0,
        mean_snr_db=5.8,
        method_used="CHROM",
        session_id="SES-ABCD1234",
        appointment_id="APT-20261210-99999",
        patient_id="PT-501",
        signal_quality_pct=77.5,
    )
    rows = load_session_history(hist_csv)
    assert len(rows) == 2
    for col in SESSION_HISTORY_COLUMNS:
        assert col in rows[0] and col in rows[1]
    assert rows[0]["mode"] == "Live Estimator" and rows[0]["final_bpm"] == "71.2"
    assert rows[1]["mode"] == "Telemedicine"
    assert rows[1]["appointment_id"] == "APT-20261210-99999"
    assert rows[1]["session_id"] == "SES-ABCD1234"
    assert rows[1]["patient_id"] == "PT-501"
    assert rows[1]["signal_quality_pct"] == "77.5"


def test_telemedicine_portal_compilation_helpers_and_navigation_preservation() -> None:
    import py_compile

    root = Path(__file__).resolve().parent.parent
    for rel in (
        "rppg/app.py",
        "rppg/modes.py",
        "rppg/mode_pages.py",
        "rppg/telemedicine/__init__.py",
        "rppg/telemedicine/doctors.py",
        "rppg/telemedicine/live_store.py",
        "rppg/telemedicine/storage.py",
        "rppg/telemedicine/video_call.py",
        "rppg/telemedicine/reports.py",
        "rppg/telemedicine/ui.py",
    ):
        py_compile.compile(str(root / rel), doraise=True)

    from rppg.telemedicine.ui import (
        _TAB_NAMES,
        _format_duration_clock,
        _render_live_vitals_card_html,
        _render_readiness_html,
    )

    assert _TAB_NAMES == ("Book & Contact Doctor", "Active Consultation", "My Appointments")
    assert _format_duration_clock(125) == "02:05"
    r_html = _render_readiness_html(
        {
            "lighting": ("Good (130 luma)", "good"),
            "alignment": ("Warning (Hold still)", "warning"),
            "fps": ("Good (29.8 FPS)", "good"),
        }
    )
    assert "Lighting Quality" in r_html and "Face Alignment" in r_html and "Camera FPS" in r_html
    card_html = _render_live_vitals_card_html(
        curr_bpm=72.4,
        avg_bpm=73.0,
        min_bpm=70.0,
        max_bpm=76.0,
        sq_pct=84.0,
        sq_status="Good",
        snr_db=6.4,
        active_method="POS",
    )
    assert "72.4" in card_html and "60–100 BPM" in card_html and "POS" in card_html

    # Confirm remaining 7 navigation modes remain registered in app.py (Driver Monitoring removed)
    app_src = (root / "rppg" / "app.py").read_text(encoding="utf-8")
    for mode_name in (
        '"Home"',
        '"Live Estimator"',
        '"Telemedicine"',
        '"Elderly / Home Monitoring"',
        '"Fitness / Wellness"',
        '"Validation"',
        '"Session History"',
    ):
        assert mode_name in app_src
    assert '"Driver Monitoring"' not in app_src


def test_patient_to_doctor_live_vital_sharing_workflow(tmp_path: Path) -> None:
    """Verify full cross-session Patient -> SQLite WAL -> Doctor workflow with real rPPG output."""
    from rppg.estimator import MeasurementSession
    from rppg.roi import ROIMeasurement
    from rppg.telemedicine.live_store import publish_patient_vitals, read_appointment_vitals, update_patient_consent
    from rppg.telemedicine.ui import classify_measurement_status

    appt_store = tmp_path / "telemedicine_appointments.json"
    live_db = tmp_path / "telemedicine_live.db"

    # 1. Patient books appointment #1 and appointment #2
    rec1, err1 = create_appointment(
        appt_store,
        patient_name="Rohan Kapoor",
        patient_id="PT-881",
        doctor_id="DR-DEMO-02",
        appointment_date=date.today(),
        time_slot="09:30 AM",
        consultation_type="Video Consultation + rPPG Screening",
        patient_intake="Resting",
        symptoms=["Fatigue"],
    )
    assert err1 is None and rec1 is not None
    aid1 = rec1["appointment_id"]
    rid1 = rec1["room_id"]

    rec2, err2 = create_appointment(
        appt_store,
        patient_name="Other Patient",
        patient_id="PT-999",
        doctor_id="DR-DEMO-01",
        appointment_date=date.today(),
        time_slot="10:30 AM",
        consultation_type="Follow-up Consultation",
        patient_intake="Resting",
        symptoms=[],
    )
    assert err2 is None and rec2 is not None
    aid2 = rec2["appointment_id"]

    # 2. Before patient starts camera, doctor receives None ("Waiting for Patient to Start Screening.")
    assert read_appointment_vitals(live_db, aid1) is None

    # 2b. Patient checks consent -> synced immediately before starting camera
    update_patient_consent(live_db, appointment_id=aid1, room_id=rid1, patient_id="PT-881", consent_granted=True)
    doc_cons = read_appointment_vitals(live_db, aid1)
    assert doc_cons is not None and doc_cons["consent_granted"] is True and doc_cons["measurement_status"] == "Waiting for Patient"

    # 3. Patient initializes camera
    publish_patient_vitals(
        live_db,
        appointment_id=aid1,
        room_id=rid1,
        patient_id="PT-881",
        consent_granted=True,
        camera_status="Initializing",
        measurement_status="Camera Initializing",
    )
    doc_init = read_appointment_vitals(live_db, aid1)
    assert doc_init is not None and doc_init["measurement_status"] == "Camera Initializing"

    # 4. Run genuine 72 BPM rPPG frames through MeasurementSession and stream snapshots to live_db
    sess = MeasurementSession(target_clean_sec=30.0, max_total_sec=60.0)
    sess.start()
    poly = np.array([[50, 50], [90, 50], [70, 80]], dtype=np.int32)
    true_bpm = 72.0
    running_bpms: list[float] = []
    seen_statuses: set[str] = set()
    t_axis = np.linspace(-8.0, 0.0, 240)
    wave_sig = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t_axis)

    for step in range(int(34.0 * 30)):
        t = step / 30.0
        p = np.sin(2.0 * np.pi * (true_bpm / 60.0) * t)
        vals = np.array([170.0, 130.0, 110.0]) * (1.0 + p * np.array([-0.25, -1.0, -0.5]) * 0.012)
        rgb = (float(vals[0]), float(vals[1]), float(vals[2]))
        rois = {n: ROIMeasurement(n, rgb, 300, 300, 130.0, poly) for n in ("forehead", "left_cheek", "right_cheek")}
        roi_res = FrameROIResult(True, rois, 120.0, 0.002, True, HeadPose(1.0, 2.0, 0.0), None)
        qual = QualityMetrics(True, 130.0, 22.0, 1.5, 0.05, {"forehead": 130.0}, False, None, 0.0, False, "good", True, "ok")
        est = BPMEstimate(true_bpm, 0.90, "POS", "forehead", "ready", snr_db=6.8)
        guide = GuidanceOutput("good", 10, MESSAGES["good"], True, true_bpm, 0.90, 1.0, 1.0, 0.0, "")
        out = PipelineFrameOutput(t, roi_res, qual, est, guide, pulse_timestamps=t_axis + t, pulse_wave=wave_sig, pulse_method="POS", pulse_roi="forehead")

        m_state = sess.update(out)
        if step % 30 == 0 and m_state not in ("completed", "failed"):
            running_bpms.append(true_bpm)
            sq_pct, sq_stat = compute_signal_quality_pct_and_status(est.snr_db, qual.unstable_pct)
            status_str = classify_measurement_status(out, m_state, sess.clean_seconds, False)
            seen_statuses.add(status_str)
            publish_patient_vitals(
                live_db,
                appointment_id=aid1,
                room_id=rid1,
                patient_id="PT-881",
                consent_granted=True,
                camera_status="Active",
                face_detected=True,
                lighting_status="Good (130 luma)",
                current_bpm=true_bpm,
                average_bpm=float(np.mean(running_bpms)),
                minimum_bpm=float(np.min(running_bpms)),
                maximum_bpm=float(np.max(running_bpms)),
                signal_quality_pct=sq_pct,
                signal_quality_status=sq_stat,
                snr_db=est.snr_db,
                measurement_status=status_str,
                progress_ratio=float(np.clip(sess.clean_seconds / 30.0, 0.0, 1.0)),
                clean_seconds=sess.clean_seconds,
                elapsed_seconds=sess.elapsed_seconds,
                remaining_seconds=max(0.0, 30.0 - sess.clean_seconds),
                fps=30.0,
                method_used="POS",
                roi_used="forehead",
                waveform_timestamps=out.pulse_timestamps,
                waveform_values=out.pulse_wave,
            )

        if m_state == "completed":
            res = sess.result
            assert res is not None and res.final_bpm is not None
            publish_patient_vitals(
                live_db,
                appointment_id=aid1,
                room_id=rid1,
                patient_id="PT-881",
                consent_granted=True,
                camera_status="Completed",
                face_detected=True,
                lighting_status="Good (130 luma)",
                current_bpm=res.final_bpm,
                average_bpm=res.final_bpm,
                minimum_bpm=res.bpm_min,
                maximum_bpm=res.bpm_max,
                signal_quality_pct=82.0,
                signal_quality_status="Good",
                snr_db=6.8,
                measurement_status="Completed",
                progress_ratio=1.0,
                clean_seconds=res.clean_seconds,
                elapsed_seconds=res.elapsed_seconds,
                remaining_seconds=0.0,
                fps=30.0,
                method_used="POS",
                roi_used="forehead",
                waveform_timestamps=out.pulse_timestamps,
                waveform_values=out.pulse_wave,
            )
            break

    assert "Calibrating" in seen_statuses and "Recording" in seen_statuses

    # 5. Doctor reads final shared telemetry strictly scoped to aid1
    doc_final = read_appointment_vitals(live_db, aid1)
    assert doc_final is not None
    assert doc_final["measurement_status"] == "Completed"
    assert doc_final["current_bpm"] == pytest.approx(72.0, abs=2.5)
    assert doc_final["average_bpm"] == pytest.approx(72.0, abs=2.5)
    assert doc_final["minimum_bpm"] is not None and doc_final["maximum_bpm"] is not None
    assert doc_final["signal_quality_status"] == "Good"
    assert doc_final["progress_ratio"] == pytest.approx(1.0)
    assert doc_final["waveform_values"].size > 32
    assert doc_final["updated_at"]

    # 6. Verify strict appointment isolation (aid2 must NOT see aid1 patient's vitals)
    assert read_appointment_vitals(live_db, aid2) is None


def test_advanced_rppg_diagnostics_reasons_and_roi_overlay() -> None:
    from rppg.estimator import RPPGPipeline
    from rppg.roi import ROIMeasurement
    from rppg.telemedicine.diagnostics import (
        REASON_CAMERA_NOT_CAPTURING,
        REASON_CHEEK_UNAVAILABLE,
        REASON_EXCESSIVE_MOTION,
        REASON_FACE_NOT_DETECTED,
        REASON_FOREHEAD_UNAVAILABLE,
        REASON_INSUFFICIENT_FRAMES,
        REASON_INSUFFICIENT_LIGHT,
        classify_rppg_failure_reason,
        collect_rppg_diagnostics,
        draw_debug_roi_rectangles,
        render_diagnostics_html,
    )

    assert classify_rppg_failure_reason(
        camera_open=False, captured_frames=0, out=None, valid_roi_pixels=0,
        green_std=None, filtered_len=0, filtered_std=None, filtered_finite=True, clean_sec=0.0,
    ) == REASON_CAMERA_NOT_CAPTURING

    poly = np.array([[100, 100], [160, 100], [160, 140], [100, 140]], dtype=np.int32)
    qual_ok = QualityMetrics(True, 130.0, 22.0, 1.5, 0.05, {"forehead": 130.0}, False, None, 0.0, False, "good", True, "ok")

    out_no_face = PipelineFrameOutput(
        0.5,
        FrameROIResult(False, {}, 0.0, 0.0, False, None, None),
        qual_ok,
        BPMEstimate(None, 0.0, None, None, "no_face"),
        GuidanceOutput("no_face", 1, MESSAGES["no_face"], False, None, 0.0, 0.0, 0.0, 0.0, ""),
    )
    assert classify_rppg_failure_reason(
        camera_open=True, captured_frames=10, out=out_no_face, valid_roi_pixels=0,
        green_std=None, filtered_len=0, filtered_std=None, filtered_finite=True, clean_sec=0.3,
    ) == REASON_FACE_NOT_DETECTED

    out_no_fh = PipelineFrameOutput(
        1.0,
        FrameROIResult(True, {"left_cheek": ROIMeasurement("left_cheek", (160, 130, 110), 120, 150, 130, poly)}, 120.0, 0.002, True, HeadPose(0, 0, 0), None),
        qual_ok,
        BPMEstimate(None, 0.0, None, None, "collecting"),
        GuidanceOutput("good", 10, MESSAGES["good"], False, None, 0.0, 0.1, 0.1, 9.0, ""),
    )
    assert classify_rppg_failure_reason(
        camera_open=True, captured_frames=30, out=out_no_fh, valid_roi_pixels=120,
        green_std=0.2, filtered_len=0, filtered_std=None, filtered_finite=True, clean_sec=1.0,
    ) == REASON_FOREHEAD_UNAVAILABLE

    out_no_cheeks = PipelineFrameOutput(
        1.0,
        FrameROIResult(True, {"forehead": ROIMeasurement("forehead", (160, 130, 110), 120, 150, 130, poly)}, 120.0, 0.002, True, HeadPose(0, 0, 0), None),
        qual_ok,
        BPMEstimate(None, 0.0, None, None, "collecting"),
        GuidanceOutput("good", 10, MESSAGES["good"], False, None, 0.0, 0.1, 0.1, 9.0, ""),
    )
    assert classify_rppg_failure_reason(
        camera_open=True, captured_frames=30, out=out_no_cheeks, valid_roi_pixels=120,
        green_std=0.2, filtered_len=0, filtered_std=None, filtered_finite=True, clean_sec=1.0,
    ) == REASON_CHEEK_UNAVAILABLE

    rois_all = {n: ROIMeasurement(n, (160, 130, 110), 250, 260, 130, poly) for n in ("forehead", "left_cheek", "right_cheek")}
    qual_motion = QualityMetrics(True, 130.0, 22.0, 1.5, 0.05, {"forehead": 130.0}, False, None, 0.0, False, "good", False, "", frame_unstable=True, unstable_pct=42.0)
    out_motion = PipelineFrameOutput(
        4.0,
        FrameROIResult(True, rois_all, 120.0, 0.08, True, HeadPose(0, 0, 0), None),
        qual_motion,
        BPMEstimate(None, 0.0, None, None, "excessive_motion"),
        GuidanceOutput("excessive_motion", 2, "Please hold still.", False, None, 0.0, 0.4, 0.4, 6.0, ""),
    )
    assert REASON_EXCESSIVE_MOTION in classify_rppg_failure_reason(
        camera_open=True, captured_frames=120, out=out_motion, valid_roi_pixels=750,
        green_std=0.3, filtered_len=0, filtered_std=None, filtered_finite=True, clean_sec=4.0,
    )

    qual_dark = QualityMetrics(True, 25.0, 5.0, 1.5, 0.05, {"forehead": 25.0}, False, None, 0.0, True, "too_dark", False, "", lighting_usable=False)
    out_dark = PipelineFrameOutput(
        4.0,
        FrameROIResult(True, rois_all, 120.0, 0.002, True, HeadPose(0, 0, 0), None),
        qual_dark,
        BPMEstimate(None, 0.0, None, None, "too_dark"),
        GuidanceOutput("too_dark", 3, MESSAGES["too_dark"], False, None, 0.0, 0.4, 0.4, 6.0, ""),
    )
    assert REASON_INSUFFICIENT_LIGHT in classify_rppg_failure_reason(
        camera_open=True, captured_frames=120, out=out_dark, valid_roi_pixels=750,
        green_std=0.3, filtered_len=0, filtered_std=None, filtered_finite=True, clean_sec=4.0,
    )

    # Active collecting state (<10s) + ROI debug drawing + HTML table
    class _FakeSrc:
        is_open = True
        frame_size = (640, 480)

    with RPPGPipeline(landmark_detect_width=480) as pipe:
        t_arr = np.linspace(-5.0, 0.0, 150)
        wave = np.sin(2.0 * np.pi * 1.2 * t_arr)
        out_ok = PipelineFrameOutput(
            5.0,
            FrameROIResult(True, rois_all, 120.0, 0.002, True, HeadPose(0, 0, 0), np.zeros((468, 2), dtype=np.float32)),
            qual_ok,
            BPMEstimate(None, 0.0, None, None, "collecting", snr_db=None),
            GuidanceOutput("good", 10, MESSAGES["good"], False, None, 0.0, 0.5, 0.5, 5.0, ""),
            pulse_timestamps=t_arr,
            pulse_wave=wave,
            pulse_method="POS",
            pulse_roi="forehead",
        )
        pipe.estimator.buffer.add_frame(4.0, out_ok.roi_result)
        diag = collect_rppg_diagnostics(
            src=_FakeSrc(),
            selected_source=0,
            pipeline=pipe,
            out=out_ok,
            frame_shape=(480, 640),
            real_fps=29.8,
            captured_frames=120,
            avg_bpm=None,
            sq_pct=0.0,
            sq_status="Poor",
        )
        assert diag["camera"]["open"] is True
        assert diag["mediapipe"]["landmark_count"] == 468
        assert diag["roi"]["forehead"]["valid_pixels"] == 250
        assert REASON_INSUFFICIENT_FRAMES in diag["heart_rate"]["reason"]
        html_out = render_diagnostics_html(diag)
        assert "Advanced rPPG Diagnostics" not in html_out and "FOREHEAD" not in html_out
        assert "Chrom Ready".upper() in html_out.upper()
        rgb_img = np.zeros((480, 640, 3), dtype=np.uint8)
        debug_vis = draw_debug_roi_rectangles(rgb_img, out_ok)
        assert int(np.sum(debug_vis)) > 0
