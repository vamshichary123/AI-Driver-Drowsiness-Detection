import math
import time
from pathlib import Path
import io
import wave
import struct

import cv2
import mediapipe as mp
import av
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode


# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="AI Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 AI-Powered Driver Drowsiness Detection")
st.write(
    "Real-time driver monitoring using MediaPipe facial landmarks, "
    "Eye Aspect Ratio (EAR), and Mouth Aspect Ratio (MAR)."
)

MODEL_PATH = Path(__file__).parent / "face_landmarker.task"


# -----------------------------
# Facial feature calculations
# Based on the uploaded notebook
# -----------------------------
def right_eye_aspect_ratio(landmarks):
    p1 = landmarks[33].x, landmarks[33].y
    p2 = landmarks[133].x, landmarks[133].y
    a = math.dist(p1, p2)

    q1 = landmarks[160].x, landmarks[160].y
    q2 = landmarks[144].x, landmarks[144].y
    b = math.dist(q1, q2)

    r1 = landmarks[158].x, landmarks[158].y
    r2 = landmarks[153].x, landmarks[153].y
    c = math.dist(r1, r2)

    return (b * c) / (2 * a) if a else 0.0


def left_eye_aspect_ratio(landmarks):
    p1 = landmarks[362].x, landmarks[362].y
    p2 = landmarks[263].x, landmarks[263].y
    a = math.dist(p1, p2)

    q1 = landmarks[385].x, landmarks[385].y
    q2 = landmarks[380].x, landmarks[380].y
    b = math.dist(q1, q2)

    r1 = landmarks[387].x, landmarks[387].y
    r2 = landmarks[373].x, landmarks[373].y
    c = math.dist(r1, r2)

    return (b * c) / (2 * a) if a else 0.0


def mouth_aspect_ratio(landmarks):
    p1 = landmarks[78].x, landmarks[78].y
    p2 = landmarks[308].x, landmarks[308].y
    a = math.dist(p1, p2)

    q1 = landmarks[82].x, landmarks[82].y
    q2 = landmarks[87].x, landmarks[87].y
    b = math.dist(q1, q2)

    r1 = landmarks[312].x, landmarks[312].y
    r2 = landmarks[317].x, landmarks[317].y
    c = math.dist(r1, r2)

    return (b * c) / (2 * a) if a else 0.0


# -----------------------------
# MediaPipe video processor
# -----------------------------
class DrowsinessProcessor(VideoProcessorBase):
    def __init__(self):
        self.detector = None
        self.ear_counter = 0
        self.mar_counter = 0
        self.drowsy = False

        # Thresholds from the uploaded notebook
        self.EAR_THRESHOLD = 0.000
        self.MAR_THRESHOLD = 0.0002
        self.EAR_FRAME = 30
        self.MAR_FRAME = 30

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "face_landmarker.task was not found next to app.py."
            )

        options = mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        )

        configure = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1
        )

        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(
            configure
        )

    def recv(self, frame):
        image_bgr = frame.to_ndarray(format="bgr24")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image_rgb
        )

        timestamp_ms = int(time.time() * 1000)

        results = self.detector.detect_for_video(
            image=mp_image,
            timestamp_ms=timestamp_ms
        )

        status = "ALERT / NORMAL"
        color = (0, 255, 0)

        if results.face_landmarks:
            landmarks = results.face_landmarks[0]

            lear = left_eye_aspect_ratio(landmarks)
            rear = right_eye_aspect_ratio(landmarks)
            avg_ear = (lear + rear) / 2

            mar = mouth_aspect_ratio(landmarks)

            if avg_ear < self.EAR_THRESHOLD:
                self.ear_counter += 1
            else:
                self.ear_counter = 0

            if mar > self.MAR_THRESHOLD:
                self.mar_counter += 1
            else:
                self.mar_counter = 0

            drowsy = (
                self.ear_counter > self.EAR_FRAME
                or self.mar_counter > self.MAR_FRAME
            )
            self.drowsy = drowsy

            if drowsy:
                status = "⚠ DROWSINESS DETECTED"
                color = (0, 0, 255)
            else:
                status = "✓ DRIVER ALERT"
                color = (0, 255, 0)

            cv2.putText(
                image_bgr,
                f"EAR: {avg_ear:.4f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                image_bgr,
                f"MAR: {mar:.4f}",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                image_bgr,
                status,
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        else:
            self.drowsy = False
            cv2.putText(
                image_bgr,
                "No face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2
            )

        return av.VideoFrame.from_ndarray(image_bgr, format="bgr24")


# -----------------------------
# Interface
# -----------------------------
with st.sidebar:
    st.header("Project Details")
    st.write("**Computer Vision:** OpenCV")
    st.write("**Face Landmarks:** MediaPipe")
    st.write("**Features:** EAR + MAR")
    st.write("**Input:** Webcam")
    st.write("**Detection:** Real time")

    st.info(
        "For a browser deployment, the webcam is accessed through "
        "WebRTC. Your original notebook uses cv2.VideoCapture(0), "
        "which is suitable for local execution."
    )

st.subheader("Live Driver Monitoring")

if not MODEL_PATH.exists():
    st.error(
        "Missing face_landmarker.task. Place the model file in the same "
        "folder as app.py."
    )
else:
    ctx = webrtc_streamer(
        key="driver-drowsiness",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=DrowsinessProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True,
    )

    st.caption("🔊 Click the button below once to allow the browser to play alarm audio.")
    alarm_enabled = st.checkbox("Enable browser alarm sound", value=False)

    # Browser-side alarm.
    #
    # The browser needs a real user gesture before Web Audio can start.
    # The button below creates/resumes an AudioContext and arms the alarm.
    # Streamlit reruns then communicate the current drowsiness state through
    # the rendered component.
    alarm_enabled = st.checkbox(
        "🔊 Enable browser alarm sound",
        value=False,
        help="Click this once before testing. Your browser may ask for permission."
    )

    is_drowsy = False
    if ctx.state.playing and ctx.video_processor:
        is_drowsy = bool(ctx.video_processor.drowsy)

    if is_drowsy:
        st.error("⚠ DROWSINESS DETECTED — ALARM ACTIVE")
    elif ctx.state.playing:
        st.success("✓ DRIVER ALERT")

    # A compact browser-side Web Audio alarm. It creates an oscillator only
    # while drowsiness is active and stops it immediately when alert.
    alarm_js = f"""
    <div style="font-family: Arial, sans-serif;">
      <button id="armAlarm"
        style="padding:10px 16px;border:0;border-radius:8px;
               background:#ff4b4b;color:white;font-weight:600;cursor:pointer;">
        🔊 Click here to arm browser alarm
      </button>
      <span id="alarmStatus" style="margin-left:10px;color:#555;">
        Alarm not armed
      </span>
    </div>

    <script>
      let audioCtx = null;
      let oscillator = null;
      let gainNode = null;
      let armed = false;
      const drowsy = {str(is_drowsy).lower()};
      const enabled = {str(alarm_enabled).lower()};

      const button = document.getElementById("armAlarm");
      const status = document.getElementById("alarmStatus");

      async function armAlarm() {{
        try {{
          audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
          if (audioCtx.state === "suspended") {{
            await audioCtx.resume();
          }}

          // Play a very short confirmation tone as a direct result of
          // the button click. This unlocks audio playback for this page.
          const testOsc = audioCtx.createOscillator();
          const testGain = audioCtx.createGain();
          testOsc.frequency.value = 880;
          testGain.gain.value = 0.12;
          testOsc.connect(testGain);
          testGain.connect(audioCtx.destination);
          testOsc.start();
          testOsc.stop(audioCtx.currentTime + 0.12);

          armed = true;
          status.textContent = "✓ Alarm armed";
          status.style.color = "#008000";
          button.style.background = "#008000";

          updateAlarm();
        }} catch (e) {{
          status.textContent = "Audio permission failed: " + e.message;
          status.style.color = "#cc0000";
        }}
      }}

      function startAlarm() {{
        if (!armed || !audioCtx || oscillator) return;

        oscillator = audioCtx.createOscillator();
        gainNode = audioCtx.createGain();

        oscillator.type = "square";
        oscillator.frequency.setValueAtTime(900, audioCtx.currentTime);
        gainNode.gain.setValueAtTime(0.08, audioCtx.currentTime);

        oscillator.connect(gainNode);
        gainNode.connect(audioCtx.destination);
        oscillator.start();

        status.textContent = "🔊 ALARM PLAYING";
        status.style.color = "#cc0000";
      }}

      function stopAlarm() {{
        if (oscillator) {{
          try {{
            oscillator.stop();
          }} catch (e) {{}}
          oscillator.disconnect();
          gainNode.disconnect();
          oscillator = null;
          gainNode = null;
        }}

        if (armed) {{
          status.textContent = "✓ Alarm armed";
          status.style.color = "#008000";
        }}
      }}

      function updateAlarm() {{
        if (enabled && drowsy) {{
          startAlarm();
        }} else {{
          stopAlarm();
        }}
      }}

      button.addEventListener("click", armAlarm);
      updateAlarm();
    </script>
    """

    components.html(alarm_js, height=80)

    st.caption(
        "For testing: click **Enable browser alarm sound** above, then click "
        "**Click here to arm browser alarm**. You should hear a short test tone. "
        "When drowsiness is detected, the browser alarm will start."
    )

st.divider()
st.caption(
    "Educational/project demonstration. Do not use this prototype as a "
    "sole safety system for real-world driving."
)
