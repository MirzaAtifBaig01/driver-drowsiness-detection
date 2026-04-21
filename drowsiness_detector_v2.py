
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.spatial import distance
import numpy as np
import pygame
import time

# ══════════════════════════════════════════
#   CONFIGURATION
# ══════════════════════════════════════════
EAR_THRESHOLD   = 0.25   # below = eye closing
MAR_THRESHOLD   = 0.50   # above = yawning
CLOSED_SECONDS  = 2.0    # seconds before drowsy alert
YAWN_SECONDS    = 1.5    # seconds of yawn before alert
MODEL_PATH      = "face_landmarker.task"

# Eye landmark indexes
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# Mouth landmark indexes (outer lip)
MOUTH = [61, 37, 267, 291, 314, 84]
#        M1  M2   M3   M4   M5  M6

# ══════════════════════════════════════════
#   RATIO CALCULATIONS
# ══════════════════════════════════════════
def calculate_EAR(landmarks, eye_indexes, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indexes]
    v1  = distance.euclidean(pts[1], pts[5])
    v2  = distance.euclidean(pts[2], pts[4])
    h1  = distance.euclidean(pts[0], pts[3])
    return (v1 + v2) / (2.0 * h1)

def calculate_MAR(landmarks, mouth_indexes, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_indexes]
    v1  = distance.euclidean(pts[1], pts[5])
    v2  = distance.euclidean(pts[2], pts[4])
    h1  = distance.euclidean(pts[0], pts[3])
    return (v1 + v2) / (2.0 * h1)

# ══════════════════════════════════════════
#   ALARM SOUNDS (two different tones)
# ══════════════════════════════════════════
def make_sounds():
    pygame.mixer.init(frequency=44100)
    sr = 44100
    t  = np.linspace(0, 1.0, sr)

    # Drowsy alarm - high pitched beep (880 Hz)
    w1 = (np.sin(2 * np.pi * 880 * t) * 32767).astype(np.int16)
    drowsy_sound = pygame.sndarray.make_sound(np.column_stack([w1, w1]))

    # Yawn alarm - lower double beep (440 Hz)
    w2 = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    # Fade second half out so it feels like a double beep
    w2[sr//2:] = (w2[sr//2:] * np.linspace(1, 0, sr//2)).astype(np.int16)
    yawn_sound  = pygame.sndarray.make_sound(np.column_stack([w2, w2]))

    return drowsy_sound, yawn_sound

# ══════════════════════════════════════════
#   DRAW DASHBOARD
# ══════════════════════════════════════════
def draw_dashboard(frame, ear, mar, drowsy_alert, yawn_alert,
                   closed_dur, yawn_dur, drowsy_count,
                   yawn_count, session_start, status):
    h, w = frame.shape[:2]

    # Top bar background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 95), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Title
    cv2.putText(frame, "DRIVER DROWSINESS + YAWN DETECTOR",
                (w//2 - 240, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Session timer
    elapsed   = int(time.time() - session_start)
    mins, sec = divmod(elapsed, 60)
    cv2.putText(frame, f"Session: {mins:02d}:{sec:02d}",
                (w - 175, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    # Counters
    cv2.putText(frame, f"Drowsy: {drowsy_count}  Yawns: {yawn_count}",
                (w - 220, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    # EAR display + bar
    ear_color = (0, 255, 120) if ear >= EAR_THRESHOLD else (0, 80, 255)
    cv2.putText(frame, f"EAR: {ear:.2f}", (16, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, ear_color, 2)
    bx, by, bw, bh = 16, 56, 130, 10
    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (50, 50, 50), -1)
    cv2.rectangle(frame, (bx, by),
                  (bx + int(np.clip(ear/0.45,0,1)*bw), by+bh), ear_color, -1)
    tx = bx + int((EAR_THRESHOLD/0.45)*bw)
    cv2.line(frame, (tx, by-2), (tx, by+bh+2), (255,255,0), 2)

    # MAR display + bar
    mar_color = (0, 255, 120) if mar <= MAR_THRESHOLD else (0, 140, 255)
    cv2.putText(frame, f"MAR: {mar:.2f}", (16, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, mar_color, 2)
    bx2 = 16
    cv2.rectangle(frame, (bx2, 88), (bx2+130, 98), (50, 50, 50), -1)
    cv2.rectangle(frame, (bx2, 88),
                  (bx2 + int(np.clip(mar/0.8,0,1)*130), 98), mar_color, -1)
    mx = bx2 + int((MAR_THRESHOLD/0.8)*130)
    cv2.line(frame, (mx, 86), (mx, 100), (255,255,0), 2)

    # Status badge
    badge_map = {
        "AWAKE":   (0, 180, 60),
        "CLOSING": (0, 140, 255),
        "YAWNING": (0, 140, 255),
        "DROWSY":  (0, 0, 220),
        "YAWN!":   (180, 80, 0),
    }
    bc = badge_map.get(status, (100, 100, 100))
    cv2.rectangle(frame, (w//2 - 75, 40), (w//2 + 75, 72), bc, -1)
    cv2.rectangle(frame, (w//2 - 75, 40), (w//2 + 75, 72), (255,255,255), 1)
    cv2.putText(frame, status, (w//2 - 58, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    # Closing progress bar (bottom)
    if closed_dur > 0 and not drowsy_alert:
        prog = min(closed_dur / CLOSED_SECONDS, 1.0)
        cv2.rectangle(frame, (0, h-8), (int(prog*w), h), (0,100,255), -1)

    if yawn_dur > 0 and not yawn_alert:
        prog = min(yawn_dur / YAWN_SECONDS, 1.0)
        cv2.rectangle(frame, (0, h-16), (int(prog*w), h-8), (0,200,180), -1)

    # Drowsy alert banner
    if drowsy_alert:
        ov2 = frame.copy()
        cv2.rectangle(ov2, (0, 95), (w, 165), (0, 0, 200), -1)
        cv2.addWeighted(ov2, 0.75, frame, 0.25, 0, frame)
        cv2.putText(frame, "DROWSINESS ALERT - WAKE UP!",
                    (w//2 - 230, 142),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

    # Yawn alert banner
    if yawn_alert and not drowsy_alert:
        ov3 = frame.copy()
        cv2.rectangle(ov3, (0, 95), (w, 155), (0, 100, 180), -1)
        cv2.addWeighted(ov3, 0.75, frame, 0.25, 0, frame)
        cv2.putText(frame, "YAWN DETECTED - Stay Alert!",
                    (w//2 - 210, 136),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    return frame

# ══════════════════════════════════════════
#   MAIN
# ══════════════════════════════════════════
def main():
    pygame.init()
    drowsy_sound, yawn_sound = make_sounds()

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options      = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        min_face_detection_confidence=0.7,
        min_face_presence_confidence=0.7,
        min_tracking_confidence=0.7
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    cap           = cv2.VideoCapture(0)
    session_start = time.time()

    closed_since  = None
    yawn_since    = None
    drowsy_alert  = False
    yawn_alert    = False
    drowsy_count  = 0
    yawn_count    = 0
    drowsy_counted = False
    yawn_counted   = False

    print("Detector started  |  Press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res    = detector.detect(mp_img)

        ear    = 0.30
        mar    = 0.20
        status = "AWAKE"
        closed_dur = 0
        yawn_dur   = 0

        if res.face_landmarks:
            lm        = res.face_landmarks[0]
            left_ear  = calculate_EAR(lm, LEFT_EYE,  fw, fh)
            right_ear = calculate_EAR(lm, RIGHT_EYE, fw, fh)
            ear       = (left_ear + right_ear) / 2.0
            mar       = calculate_MAR(lm, MOUTH, fw, fh)

            # Draw eye dots
            eye_color = (0,255,120) if ear >= EAR_THRESHOLD else (0,80,255)
            for idx in LEFT_EYE + RIGHT_EYE:
                x = int(lm[idx].x * fw)
                y = int(lm[idx].y * fh)
                cv2.circle(frame, (x, y), 2, eye_color, -1)

            # Draw mouth dots
            mouth_color = (0,200,180) if mar <= MAR_THRESHOLD else (0,140,255)
            for idx in MOUTH:
                x = int(lm[idx].x * fw)
                y = int(lm[idx].y * fh)
                cv2.circle(frame, (x, y), 2, mouth_color, -1)

            # ── Drowsiness logic ──
            if ear < EAR_THRESHOLD:
                if closed_since is None:
                    closed_since = time.time()
                closed_dur = time.time() - closed_since
                if closed_dur >= CLOSED_SECONDS:
                    drowsy_alert = True
                    status = "DROWSY"
                    if not pygame.mixer.get_busy():
                        drowsy_sound.play(-1)
                    if not drowsy_counted:
                        drowsy_count  += 1
                        drowsy_counted = True
                else:
                    status = "CLOSING"
            else:
                closed_since   = None
                drowsy_counted = False
                if drowsy_alert:
                    drowsy_sound.stop()
                    drowsy_alert = False

            # ── Yawn logic ──
            if mar > MAR_THRESHOLD:
                if yawn_since is None:
                    yawn_since = time.time()
                yawn_dur = time.time() - yawn_since
                if yawn_dur >= YAWN_SECONDS:
                    yawn_alert = True
                    if status == "AWAKE":
                        status = "YAWN!"
                    if not pygame.mixer.get_busy():
                        yawn_sound.play()
                    if not yawn_counted:
                        yawn_count  += 1
                        yawn_counted = True
                else:
                    if status == "AWAKE":
                        status = "YAWNING"
            else:
                yawn_since   = None
                yawn_counted = False
                if yawn_alert:
                    yawn_alert = False

            if ear >= EAR_THRESHOLD and mar <= MAR_THRESHOLD:
                status = "AWAKE"

        frame = draw_dashboard(frame, ear, mar, drowsy_alert, yawn_alert,
                               closed_dur, yawn_dur, drowsy_count,
                               yawn_count, session_start, status)

        cv2.imshow("Driver Drowsiness + Yawn Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    drowsy_sound.stop()
    pygame.quit()
    cap.release()
    cv2.destroyAllWindows()

    elapsed   = int(time.time() - session_start)
    mins, sec = divmod(elapsed, 60)
    print(f"\n  Session Summary")
    print(f"   Duration      : {mins:02d}:{sec:02d}")
    print(f"   Drowsy alerts : {drowsy_count}")
    print(f"   Yawns detected: {yawn_count}")
    print("   Stay safe out there!")

if __name__ == "__main__":
    main()
