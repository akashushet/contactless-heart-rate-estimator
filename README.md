# PULSE — Contactless Heart-Rate Estimator (rPPG)

A CPU-only, non-deep-learning **remote photoplethysmography (rPPG)** cardiovascular wellness, telemedicine, and exercise-recovery platform in Python and Streamlit. **PULSE** estimates heart rate (BPM) contactlessly from a laptop/USB webcam, phone webcam (Camo Studio, DroidCam, Iriun, Phone Link), IP/RTSP CCTV stream, or uploaded video file using multi-ROI facial skin analysis and biophysical signal processing.

> **Important Disclaimer:** Screening and experimental wellness aid only — **not a medical device**. Do not use this software for medical diagnosis, clinical monitoring, emergency services, or as a substitute for physical supervision or validated medical instruments (pulse oximeters, ECG).

---

## Key Features & Application Modes

1. **Home (`3D` Landing Hero)**
   - Three.js interactive anatomical 3D heart visualization ([`rppg/frontend/`](rppg/frontend/)) with cardiac cycle pacing and smooth navigation into dashboard modes.
2. **Live Estimator**
   - Real-time contactless BPM overlay directly on video frames, face bounding box & multi-ROI visualization, live filtered pulse waveform, SNR/quality indicators, 30-second clean measurement session with frozen summary, and CSV timeline export.
   - Collapsible **Debug Panel** showing live FPS, faces detected, ROI valid pixels & quality status, normalized motion with hysteresis, head yaw/pitch/roll, Welch peak frequency (Hz), algorithm/ROI selection, and SNR.
3. **Fitness / Wellness & Exercise Recovery System**
   - **1. Exercise Recovery Tab:** Configurable exercise categories (High-Intensity Cardio, Moderate Cardio, Strength & Resistance, Sports & Games, Low-Intensity & Mobility, Custom Activity), timed **Before-Exercise Baseline (Stage 1)**, **Start/Finish Exercise** controls, and fast rolling 10-second overlapping **After-Exercise Recovery (Stage 2)** windows updating every 2 seconds.
   - **Interactive Combined Recovery Graph (`build_interactive_recovery_chart_html`):** Self-contained interactive chart plotting both the **Green Before-Exercise Baseline line (`t < 0`)** and **Blue After-Exercise Recovery line (`t >= 0`)**, horizontal baseline reference, automatic observed Peak BPM marker, visibility toggles, zoom controls, and a **real-time draggable vertical inspection cursor** (mouse/touch/click) with zero page reloads and no synthetic interpolation.
   - **19-Field Technical rPPG & ROI Debugging Panel**, downloadable PDF summary (with embedded chart) & CSV export, and per-session history tracking (`sessions/fitness_sessions.json`).
   - **2. Guided Breathing Pacer:** Interactive visual inhale/exhale pacing timer.
   - **3. Resting Baseline Tracker:** Multi-day resting comparison with descriptive, non-diagnostic labels.
4. **Telemedicine Mode**
   - Demonstration doctor directory with specialty filters, appointment booking & management, embedded Jitsi consultation frame, shared SQLite live patient-to-doctor vitals streaming (`live_store.py`), 30-second clinical rPPG screening, and PDF/CSV reports.
5. **Elderly / Home Passive Wellness & Safety Monitoring (`rppg/elderly/`)**
   - Supports built-in/USB webcams and local LAN IP/RTSP streams via a singleton background capture worker (`BackgroundCameraManager`) with credential masking and automatic reconnect.
   - Autonomous zero-touch check-in scheduler (`PassiveMonitoringScheduler`), multi-factor video/ROI quality & digital face-crop guardrails, MediaPipe Pose + motion posture tracking (`RESTING / STATIONARY`, `ACTIVE`, experimental `POSSIBLE FALL EVENT`, `UNKNOWN`), daytime inactivity tracking, personal resting HR baseline drift & high-confidence screening alerts, experimental respiratory estimates (explicitly excluding unvalidated camera SpO2 and camera HRV frailty scores), caregiver notification dispatcher (`DEMO MODE` ON by default, Telegram/Twilio SMS/WhatsApp/SMTP via `.env`), incident workflow, standalone background service (`python -m rppg.elderly.service`), and privacy/retention/full-deletion controls.
6. **Validation & Calibration**
   - Side-by-side comparison against a reference pulse oximeter, tracking MAE, `% within 5 BPM`, scatter plots, CSV persistence, and optional opt-in personal calibration offset.
7. **Session History**
   - Unified view of saved mode runs (`sessions/session_history.csv`) plus full **Exercise Recovery History** with filters, same-activity comparison, multi-session trend plots, interactive draggable-cursor chart replay, and PDF/CSV downloads.

---

## Project Structure

```text
rppg-heart-rate/
├── rppg/
│   ├── __init__.py
│   ├── app.py                   # Streamlit entry point, sidebar source/motion controls, Live Estimator
│   ├── camera.py                # Unified VideoSource (webcam/stream/video), timestamp FPS, camera scanner
│   ├── roi.py                   # MediaPipe Face Landmarker + OpenCV Haar fallback, 3 skin ROIs, quality scoring, pose
│   ├── signal_ext.py            # Rolling clean/bad trace buffer, background subtraction, 30 Hz resampling, ROI fusion
│   ├── methods.py               # GREEN, CHROM, POS + Tarvainen smoothness-priors detrending + 0.75-3.5 Hz bandpass
│   ├── quality.py               # Illumination, flicker, spatial noise, hysteresis motion gating, granular sub-scores
│   ├── guidance.py              # Priority live user guidance state machine & stale BPM preservation
│   ├── estimator.py             # Welch PSD (nfft=4096), subharmonic-safe peak selection, IBI check, RPPGPipeline, MeasurementSession
│   ├── modes.py                 # Respiratory low-frequency estimate, Telemedicine/Elderly/History helpers
│   ├── mode_pages.py            # Dedicated renderers for Home, Telemedicine, Elderly, Fitness, Session History
│   ├── fitness.py               # Exercise catalog, Stage 1/2 reliability gating, HRR metrics, interactive cursor chart, PDF/CSV
│   ├── validation.py            # Pulse oximeter validation metrics, scatter plot, personal calibration
│   ├── three_bridge.py          # 3D anatomical heart landing page component loader
│   ├── cli_video.py             # Command-line runner for recorded videos & cameras
│   ├── evaluate.py              # Dataset & UBFC-rPPG evaluation (MAE, RMSE, Bland-Altman)
│   ├── frontend/                # 3D anatomical heart WebGL/Three.js assets (heart.glb, hero.js, index.html)
│   ├── models/                  # MediaPipe face_landmarker.task & pose_landmarker_lite.task
│   ├── telemedicine/            # Demo doctor catalog, appointments, Jitsi bridge, live vitals store, diagnostics, UI
│   └── elderly/                 # Passive elderly camera manager, scheduler, posture/fall/inactivity, alerts, service, UI
├── diagnostics/
│   └── diagnose_bpm.py          # Synthetic 60–130 BPM sweep diagnostic under drift/noise/jitter
├── scripts/                     # Standalone verification helpers for camera, ROI, methods, quality, motion, guidance
├── tests/                       # 157 automated pytest unit & integration tests
├── .env.example                 # Template for optional caregiver notification channels
├── .gitignore                   # Excludes .env, local credentials, runtime SQLite DBs/CSVs, __pycache__
├── pytest.ini                   # Captures sys output cleanly on Windows for MediaPipe LiteRT
└── requirements.txt             # Python dependencies
```

---

## How the Signal Processing Pipeline Works

1. **Multi-Input Timing & Resampling (`camera.py`, `signal_ext.py`):** Reads monotonic frame timestamps from webcams, RTSP streams, or variable-FPS videos (never assumes fixed 30 FPS), drops motion-corrupted frames without wiping history, interpolates short `< 1s` gaps, and resamples onto a uniform `30 Hz` grid.
2. **Facial ROI & Quality Weighting (`roi.py`):** Extracts **forehead**, **left cheek**, and **right cheek** polygons while excluding eyes, eyebrows, lips, and nose. Applies brightness-adaptive skin filtering (skin-tone agnostic, rejecting dark hair/shadows and specular glare) and fuses reliable ROIs into a quality-weighted `combined_skin` trace.
3. **rPPG Algorithms (`methods.py`):** Applies 1.6 s temporal-mean normalization, smoothness-priors detrending, and zero-phase Butterworth bandpass filtering (`0.75–3.5 Hz` default = `45–210 BPM`):
   - **GREEN:** Detrended normalized green channel.
   - **CHROM:** Chrominance projection (`X = 3Rn - 2Gn`, `Y = 1.5Rn + Gn - 1.5Bn`, `S = Xf - alpha*Yf`) canceling common-mode brightness/motion flicker.
   - **POS:** Projection orthogonal to skin intensity `[1, 1, 1]` (`S1 = Gn - Bn`, `S2 = -2Rn + Gn + Bn`, `h = S1 + alpha*S2`).
4. **Spectral Estimation & Validation (`estimator.py`):** Computes Welch PSD (`nfft = 4096`) across all `(method, ROI)` candidates, rejects band-edge artifacts and `1/2` subharmonics at elevated heart rates (`> 105 BPM`), checks harmonic SNR (`snr_db_to_confidence`), cross-checks time-domain median inter-beat intervals (`compute_ibi_bpm`), and applies jump-limited EMA smoothing.

---

## Setup & Installation (Windows / Python 3.10–3.14)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Optional Notification Configuration (`.env`)
Copy `.env.example` to `.env` if you want to test live Telegram, Twilio SMS/WhatsApp, or SMTP caregiver alerts (note: **DEMO MODE** is enabled ON by default in Elderly Monitoring so no external messages are ever sent without explicit opt-out and credentials):

```powershell
Copy-Item .env.example .env
```

---

## Running the Application & Tests

### Launch the Streamlit Web App
```powershell
python -m streamlit run rppg/app.py --server.port 8501
```
Then open `http://localhost:8501` in your browser.

### Launch the Standalone Elderly Background Service (Optional)
```powershell
python -m rppg.elderly.service --db sessions/elderly_monitoring.db
```

### Run CLI Video Evaluation
```powershell
python rppg/cli_video.py path\to\face_video.mp4 --verbose
python diagnostics/diagnose_bpm.py
```

### Run the Automated Test Suite (`157` tests)
```powershell
python -m pytest -v tests/
```

---

## Privacy, Security & Limitations

- **Local-First & Consent-Gated:** Camera processing runs locally in Python/OpenCV/MediaPipe. Passive Elderly Monitoring requires informed consent and displays active monitoring banners; private video frames are never uploaded externally by default.
- **Credential Protection:** RTSP passwords and caregiver API keys are redacted (`***@`) in UI labels/logs and excluded from Git via `.gitignore` (`.env`, `sessions/.elderly_secrets.json`, `sessions/*.db*`, `sessions/*.csv`, `sessions/*.json`).
- **Screening Aid Only:** Contactless camera photoplethysmography (`GREEN`/`CHROM`/`POS`) is sensitive to severe motion, heavy video compression, pitch-dark lighting, and unstable auto-exposure cameras. SpO2 requires a hardware pulse oximeter, and unvalidated camera HRV frailty/emergency auto-dialing is intentionally restricted.
