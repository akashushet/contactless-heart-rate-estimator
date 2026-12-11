# Contactless Heart-Rate Estimator (rPPG)

A CPU-only, non-deep-learning **remote photoplethysmography (rPPG)** system in Python that estimates heart rate (BPM) from a laptop webcam, a smartphone used as a webcam, or a recorded video file.

> **Disclaimer:** Screening tool, not a medical device. Do not use this software for medical diagnosis, clinical monitoring, or emergency decisions.

---

## Project Structure

```text
rppg-heart-rate/
├── rppg/
│   ├── __init__.py
│   ├── camera.py       # Webcam, IP stream URL, and video file reader + real FPS/timestamps
│   ├── roi.py          # MediaPipe Face Mesh 3 skin ROIs, adaptive masking, motion & head pose
│   ├── signal_ext.py   # Rolling per-ROI RGB buffering, background subtraction, uniform resampling
│   ├── methods.py      # GREEN, CHROM, and POS algorithms + 0.7-4.0 Hz Butterworth bandpass
│   ├── quality.py      # Brightness, contrast, noise, flicker, backlight, motion stability checks
│   ├── guidance.py     # 10-level priority live user guidance state machine + progress countdown
│   ├── estimator.py    # Welch PSD (nfft=4096), harmonic SNR, adaptive selection, EMA, RPPGPipeline
│   ├── evaluate.py     # Folder CSV & UBFC-rPPG evaluation, MAE/RMSE/r, grouped MAE, Bland-Altman
│   ├── app.py          # Streamlit web UI with live ROI overlay, pulse plot, and 30s CSV recording
│   └── cli_video.py    # Command-line runner for video files and cameras
├── scripts/            # Step-by-step verification scripts (synthetic & live)
├── tests/              # Automated pytest unit & integration tests
├── requirements.txt
└── README.md
```

---

## Setup on Windows

### 1. Python Environment
Python **3.10–3.12** is recommended (the core stack also runs on Python 3.14 with `mediapipe>=1.3.0`).

Open PowerShell in the project folder (`rppg-heart-rate`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **MediaPipe FaceLandmarker model:** On `mediapipe >= 0.10.30` / `1.x`, `rppg/roi.py` automatically downloads `face_landmarker.task` (~3.8 MB) into `rppg/models/face_landmarker.task` if not already present (on `mediapipe 0.10.9–0.10.21`, `mp.solutions.face_mesh` is used directly).

---

## Using a Phone as a Webcam on Windows

Using your phone camera often gives cleaner skin detail and less sensor noise in dim rooms than a built-in laptop webcam.

### Option A: DroidCam (USB or Wi-Fi)
1. Install **DroidCam** on your Android/iOS phone and **DroidCam Client** on Windows.
2. **Over USB (recommended for lowest latency):** Enable USB Debugging (Android) and connect via USB, or connect both devices to the same Wi-Fi network.
3. Start DroidCam on the phone and Windows Client:
   - As a **virtual webcam**: click **Scan Cameras (0, 1, 2)** in `app.py` and select the DroidCam camera index (usually `1` or `2`).
   - Or as an **IP Stream URL**: choose **IP Stream URL** in `app.py` and enter `http://<phone-ip>:4747/video` (or `http://<phone-ip>:8080/video` if using IP Webcam).

### Option B: Iriun Webcam (USB or Wi-Fi)
1. Install **Iriun Webcam** on your phone and **Iriun Webcam for Windows**.
2. Connect phone and PC via USB (or same Wi-Fi) and open both apps.
3. In `app.py`, select **Webcam (Index)**, click **Scan Cameras (0, 1, 2)**, and choose the Iriun camera index.

### Option C: Windows Phone Link (Built-in on Windows 11 + Android)
1. Open **Phone Link** on Windows and pair your Android phone (**Link to Windows**).
2. In **Windows Settings -> Bluetooth & devices -> Mobile devices -> Manage devices**, enable **Use as a connected camera**.
3. Your phone appears as a standard Windows camera index (`0`, `1`, or `2`) selectable in `app.py` or `cli_video.py`.

---

## How to Run Each Script

### 1. Streamlit Web App (`app.py`)
```powershell
python -m streamlit run rppg/app.py
```
- Select **Webcam (Index)**, **IP Stream URL**, or **Upload Video File**.
- Click **Start** to see live ROI overlays, BPM, confidence bar, color-coded guidance (red/yellow/green), and filtered pulse plot.
- Click **Record 30s Session** to save a 30-second timeline (BPM, chosen method/ROI, lighting/motion quality) to `sessions/rppg_session_<timestamp>.csv` and download it from the browser.

### 2. CLI Video / Camera Runner (`cli_video.py`)
```powershell
# Run on a recorded video file
python rppg/cli_video.py path\to\face_video.mp4 --verbose

# Run on webcam index 0 for 25 seconds
python rppg/cli_video.py 0 --seconds 25 --verbose
```

### 3. Dataset Evaluation (`evaluate.py`)
**A. Folder of videos + `ground_truth.csv`:**
```powershell
# 1. Generate a starter ground_truth.csv in your video folder
python rppg/evaluate.py --dataset-dir path\to\videos --init-csv

# 2. Fill in true_bpm, skin_tone (I-VI or Light/Medium/Dark), and lighting (bright/normal/dim), then run:
python rppg/evaluate.py --dataset-dir path\to\videos --output-dir eval_results
```

**B. UBFC-rPPG dataset (DATASET_1 `gtdump.xmp` and DATASET_2 `ground_truth.txt`):**
```powershell
python rppg/evaluate.py --ubfc-dir path\to\UBFC_DATASET --output-dir eval_ubfc
```
Outputs `per_video_results.csv`, `method_comparison.csv` (GREEN vs CHROM vs POS vs Adaptive), `grouped_metrics.csv` (MAE by skin tone and lighting), `scatter_pred_vs_true.png`, and `bland_altman.png`.

### 4. Step Verification Scripts & Unit Tests
```powershell
# Run the full automated test suite
python -m pytest -v tests/

# Probe local camera indices 0, 1, 2
python scripts/verify_camera.py --list-cameras

# Visual ROI + head pose check on webcam
python scripts/verify_roi.py --source 0 --seconds 10 --show

# Synthetic checks for methods, quality/flicker, motion gating, and guidance
python scripts/verify_methods.py --synthetic
python scripts/verify_quality.py --synthetic
python scripts/verify_motion.py --synthetic
python scripts/verify_guidance.py --synthetic
```

---

## How the Signal Processing Works (Quick Viva Notes)

1. **Skin ROI Extraction (`roi.py`):** MediaPipe Face Mesh defines polygons on the **forehead**, **left cheek**, and **right cheek**, subtracting eyes, eyebrows, nostrils, and lips. Pixels are filtered using brightness-adaptive bounds (rejecting clipped glare and near-black hair/shadows relative to the ROI's own median luminance) with **no fixed skin-color thresholds**, so all skin tones work fairly.
2. **Resampling (`signal_ext.py`):** Webcam frame intervals vary; irregular `(timestamp, RGB)` samples are linearly interpolated to a uniform `30 Hz` grid after discarding motion-corrupted frames.
3. **rPPG Algorithms (`methods.py`):** Every `1.6 s` window is divided by its temporal mean (`C / mean(C)`), canceling skin-tone melanin baseline and overall brightness:
   - **GREEN:** normalized green channel, detrended.
   - **CHROM:** chrominance projection `X = 3Rn - 2Gn`, `Y = 1.5Rn + Gn - 1.5Bn`, `S = Xf - (std(Xf)/std(Yf)) * Yf` cancels common-mode `[k, k, k]` illumination/motion changes.
   - **POS:** projects onto the plane orthogonal to `[1, 1, 1]` (`S1 = Gn - Bn`, `S2 = -2Rn + Gn + Bn`, `h = S1 + (std(S1)/std(S2)) * S2`) with overlap-add.
   - All outputs are zero-phase Butterworth bandpass filtered (`0.7–4.0 Hz` = `42–240 BPM`) via `sosfiltfilt`.
4. **Adaptive Welch Selection (`estimator.py`):** Computes Welch PSD (`nfft = 4096`) and harmonic SNR (power around `f0` and `2*f0` vs remaining band power) across all 3 methods × 3 ROIs, picks the highest-SNR candidate + agreeing consensus, rejects unphysical jumps (`> 10 BPM/s` unless SNR is high), and smooths with EMA.
5. **Quality & Guidance (`quality.py`, `guidance.py`):** Subtracts correlated background brightness flicker, enlarges ROIs + extends window up to `20 s` in dim light (without histogram equalization), suppresses BPM when `> 20%` of the window is unstable or lighting is unusable, and surfaces one prioritized plain-word instruction.

---

## Limitations

- **Screening tool, not a medical device:** Cannot diagnose arrhythmias, atrial fibrillation, or clinical abnormalities.
- **Physiological range:** Bandpass filtering (`0.7–4.0 Hz`) restricts estimates to **42–240 BPM** and assumes a periodic cardiac rhythm over the 8–20 s window.
- **Motion sensitivity:** Continuous talking, chewing, head shaking, or handheld camera shake corrupts the subtle (~0.5–1%) pulsatile skin color modulation.
- **Severe lighting & heavy compression:** Pitch-dark rooms, harsh clipping/glare, strong colored disco/RGB lighting, or aggressive video compression (heavy H.264/MJPEG quantization) degrade SNR.
- **Camera hardware locks:** Some laptop webcams ignore OpenCV's `CAP_PROP_AUTO_EXPOSURE` / `CAP_PROP_AUTO_WB` requests; auto-exposure pumping during movement can mask the pulse.
- **Unverified real-video metrics:** Synthetic tests validate signal math and logic, while real-world MAE across skin tones and lighting conditions must be measured on real videos using `rppg/evaluate.py`.
