
import streamlit as st
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.spatial import distance
import numpy as np
import pygame
import time
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# ══════════════════════════════════════════
#   CONFIGURATION
# ══════════════════════════════════════════
EAR_THRESHOLD  = 0.25
MAR_THRESHOLD  = 0.50
CLOSED_SECONDS = 2.0
YAWN_SECONDS   = 1.5
MODEL_PATH     = "face_landmarker.task"

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
MOUTH     = [61,  37,  267, 291, 314,  84]

# ══════════════════════════════════════════
#   RATIO CALCULATIONS
# ══════════════════════════════════════════
def calculate_EAR(landmarks, indexes, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indexes]
    v1  = distance.euclidean(pts[1], pts[5])
    v2  = distance.euclidean(pts[2], pts[4])
    h1  = distance.euclidean(pts[0], pts[3])
    return (v1 + v2) / (2.0 * h1)

def calculate_MAR(landmarks, indexes, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indexes]
    v1  = distance.euclidean(pts[1], pts[5])
    v2  = distance.euclidean(pts[2], pts[4])
    h1  = distance.euclidean(pts[0], pts[3])
    return (v1 + v2) / (2.0 * h1)

# ══════════════════════════════════════════
#   VIDEO PROCESSOR (runs per frame)
# ══════════════════════════════════════════
class DrowsinessDetector(VideoProcessorBase):

    def __init__(self):
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options      = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.7,
            min_face_presence_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.detector     = vision.FaceLandmarker.create_from_options(options)
        self.closed_since = None
        self.yawn_since   = None
        self.drowsy_count = 0
        self.yawn_count   = 0
        self.drowsy_counted = False
        self.yawn_counted   = False
        self.session_start  = time.time()

        # Shared state for sidebar display
        self.ear     = 0.30
        self.mar     = 0.20
        self.status  = "AWAKE"
        self.drowsy_alert = False
        self.yawn_alert   = False

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        fh, fw = img.shape[:2]

        rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res    = self.detector.detect(mp_img)

        ear, mar = 0.30, 0.20
        status   = "AWAKE"
        closed_dur = yawn_dur = 0

        if res.face_landmarks:
            lm        = res.face_landmarks[0]
            left_ear  = calculate_EAR(lm, LEFT_EYE,  fw, fh)
            right_ear = calculate_EAR(lm, RIGHT_EYE, fw, fh)
            ear       = (left_ear + right_ear) / 2.0
            mar       = calculate_MAR(lm, MOUTH, fw, fh)

            # Eye dots
            ec = (0,255,120) if ear >= EAR_THRESHOLD else (0,80,255)
            for idx in LEFT_EYE + RIGHT_EYE:
                x = int(lm[idx].x * fw); y = int(lm[idx].y * fh)
                cv2.circle(img, (x, y), 2, ec, -1)

            # Mouth dots
            mc = (0,200,180) if mar <= MAR_THRESHOLD else (0,140,255)
            for idx in MOUTH:
                x = int(lm[idx].x * fw); y = int(lm[idx].y * fh)
                cv2.circle(img, (x, y), 2, mc, -1)

            # Drowsiness logic
            if ear < EAR_THRESHOLD:
                if self.closed_since is None:
                    self.closed_since = time.time()
                closed_dur = time.time() - self.closed_since
                if closed_dur >= CLOSED_SECONDS:
                    self.drowsy_alert = True
                    status = "DROWSY"
                    if not self.drowsy_counted:
                        self.drowsy_count  += 1
                        self.drowsy_counted = True
                else:
                    status = "CLOSING"
            else:
                self.closed_since   = None
                self.drowsy_counted = False
                self.drowsy_alert   = False

            # Yawn logic
            if mar > MAR_THRESHOLD:
                if self.yawn_since is None:
                    self.yawn_since = time.time()
                yawn_dur = time.time() - self.yawn_since
                if yawn_dur >= YAWN_SECONDS:
                    self.yawn_alert = True
                    if status == "AWAKE":
                        status = "YAWN!"
                    if not self.yawn_counted:
                        self.yawn_count  += 1
                        self.yawn_counted = True
                else:
                    if status == "AWAKE":
                        status = "YAWNING"
            else:
                self.yawn_since   = None
                self.yawn_counted = False
                self.yawn_alert   = False

            if ear >= EAR_THRESHOLD and mar <= MAR_THRESHOLD:
                status = "AWAKE"

        # Save state for sidebar
        self.ear    = ear
        self.mar    = mar
        self.status = status

        # Draw overlay on frame
        img = self._draw_overlay(img, ear, mar, status,
                                 closed_dur, yawn_dur,
                                 self.drowsy_alert, self.yawn_alert)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _draw_overlay(self, img, ear, mar, status,
                      closed_dur, yawn_dur, drowsy_alert, yawn_alert):
        h, w = img.shape[:2]

        # Top bar
        ov = img.copy()
        cv2.rectangle(ov, (0,0), (w,60), (20,20,20), -1)
        cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)

        # EAR
        ec = (0,255,120) if ear >= EAR_THRESHOLD else (0,80,255)
        cv2.putText(img, f"EAR: {ear:.2f}", (10,25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, ec, 2)

        # MAR
        mc = (0,200,180) if mar <= MAR_THRESHOLD else (0,140,255)
        cv2.putText(img, f"MAR: {mar:.2f}", (10,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, mc, 2)

        # Status badge
        badge = {"AWAKE":(0,180,60),"CLOSING":(0,140,255),
                 "YAWNING":(0,140,255),"DROWSY":(0,0,220),"YAWN!":(180,80,0)}
        bc = badge.get(status, (100,100,100))
        cv2.rectangle(img, (w//2-65, 12), (w//2+65, 52), bc, -1)
        cv2.putText(img, status, (w//2-50, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)

        # Alert banners
        if drowsy_alert:
            ov2 = img.copy()
            cv2.rectangle(ov2, (0,60), (w,120), (0,0,200), -1)
            cv2.addWeighted(ov2, 0.75, img, 0.25, 0, img)
            cv2.putText(img, "DROWSINESS ALERT!", (w//2-145,102),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 3)

        if yawn_alert and not drowsy_alert:
            ov3 = img.copy()
            cv2.rectangle(ov3, (0,60), (w,115), (0,100,180), -1)
            cv2.addWeighted(ov3, 0.75, img, 0.25, 0, img)
            cv2.putText(img, "YAWN DETECTED!", (w//2-130,100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)

        # Progress bars at bottom
        if closed_dur > 0 and not drowsy_alert:
            prog = min(closed_dur / CLOSED_SECONDS, 1.0)
            cv2.rectangle(img, (0,h-8), (int(prog*w),h), (0,100,255), -1)

        if yawn_dur > 0 and not yawn_alert:
            prog = min(yawn_dur / YAWN_SECONDS, 1.0)
            cv2.rectangle(img, (0,h-16), (int(prog*w),h-8), (0,200,180), -1)

        return img

# ══════════════════════════════════════════
#   STREAMLIT PAGE
# ══════════════════════════════════════════
st.set_page_config(
    page_title="Driver Drowsiness Detector",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Driver Drowsiness & Yawn Detection System")
st.markdown("Real-time driver monitoring using **Eye Aspect Ratio (EAR)** and **Mouth Aspect Ratio (MAR)**")

# Sidebar
with st.sidebar:
    st.header("How It Works")
    st.markdown("""
    **Eye Aspect Ratio (EAR)**
    Measures how open your eyes are.
    - Normal: ~0.30
    - Drowsy: < 0.25

    **Mouth Aspect Ratio (MAR)**
    Measures how open your mouth is.
    - Normal: ~0.20
    - Yawning: > 0.50

    **Alerts trigger when:**
    - Eyes closed > 2 seconds
    - Mouth open > 1.5 seconds
    """)

    st.divider()
    st.header("Thresholds")
    ear_thresh = st.slider("EAR threshold", 0.15, 0.35, 0.25, 0.01)
    mar_thresh = st.slider("MAR threshold", 0.35, 0.70, 0.50, 0.01)
    st.caption("Lower EAR = more sensitive to eye closing")
    st.caption("Lower MAR = triggers yawn alert sooner")

# Main area - two columns
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Camera Feed")
    ctx = webrtc_streamer(
        key="drowsiness",
        video_processor_factory=DrowsinessDetector,
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        media_stream_constraints={"video": True, "audio": False},
    )

with col2:
    st.subheader("Live Stats")
    if ctx.video_processor:
        proc = ctx.video_processor
        status_colors = {
            "AWAKE":   "green",
            "CLOSING": "orange",
            "YAWNING": "orange",
            "DROWSY":  "red",
            "YAWN!":   "red",
        }
        color = status_colors.get(proc.status, "gray")
        st.markdown(f"**Status:** :{color}[{proc.status}]")
        st.metric("EAR", f"{proc.ear:.3f}",
                  delta="OK" if proc.ear >= EAR_THRESHOLD else "LOW")
        st.metric("MAR", f"{proc.mar:.3f}",
                  delta="OK" if proc.mar <= MAR_THRESHOLD else "HIGH")
        st.metric("Drowsy Alerts", proc.drowsy_count)
        st.metric("Yawns Detected", proc.yawn_count)

        elapsed   = int(time.time() - proc.session_start)
        mins, sec = divmod(elapsed, 60)
        st.metric("Session Time", f"{mins:02d}:{sec:02d}")
    else:
        st.info("Start the camera to see live stats")

st.divider()
st.markdown("""
**Built with:** Python, OpenCV, MediaPipe, Streamlit
**Detection method:** Facial landmark geometry (EAR + MAR algorithms)
**Model:** Google MediaPipe Face Landmarker (478 landmarks)
""")
