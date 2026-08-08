# AI-Powered Driver Drowsiness Detection System

A real-time computer vision prototype that monitors driver alertness using webcam video, MediaPipe Face Landmarker, Eye Aspect Ratio (EAR), and Mouth Aspect Ratio (MAR).

## Project flow

Webcam → MediaPipe Face Landmarks → EAR/MAR → Frame-based detection → Drowsiness warning

## Files

- `app.py` - Streamlit application
- `face_landmarker.task` - MediaPipe face landmark model
- `requirements.txt` - Python dependencies

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit and allow webcam access.

## Deploy

This project is suitable for a Streamlit-compatible hosting service. Upload:

1. `app.py`
2. `face_landmarker.task`
3. `requirements.txt`

Then start the application with:

```bash
streamlit run app.py
```

## Important note

The original notebook uses `cv2.VideoCapture(0)` and `winsound.Beep()` for local Windows execution. The browser version uses WebRTC for webcam access. The browser version uses the browser Web Audio API for the alarm. Click the alarm-arm button once to satisfy browser audio permission/autoplay rules before testing.

This is an educational prototype and should not be treated as a certified vehicle safety system.
