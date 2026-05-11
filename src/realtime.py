# demo_realtime.py

import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
import threading
import pythoncom
import win32com.client

# ── TTS setup ──────────────────────────────────────────────────────────────
_speaking = False
_speak_lock = threading.Lock()

def speak_async(text):
    """Speak using Windows SAPI in a background thread."""
    global _speaking

    def _run():
        global _speaking
        with _speak_lock:
            _speaking = True
            try:
                pythoncom.CoInitialize()
                speaker = win32com.client.Dispatch("SAPI.SpVoice")
                speaker.Speak(text)
            except Exception as e:
                print(f"[TTS Error] {e}")
            finally:
                pythoncom.CoUninitialize()
                _speaking = False

    t = threading.Thread(target=_run, daemon=True)
    t.start()

# ── Model setup ────────────────────────────────────────────────────────────
MODEL_PATH = "rf_isl_model.pkl"
LE_PATH    = "label_encoder.pkl"

print("[INFO] Loading model and label encoder...")
clf = joblib.load(MODEL_PATH)
le  = joblib.load(LE_PATH)
print(f"[INFO] Model loaded. Labels: {list(le.classes_)}")

# ── MediaPipe setup ────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ── Landmark normalization ─────────────────────────────────────────────────
def normalize_landmarks(X):
    Xn      = X.reshape(-1, 21, 3)
    wrist   = Xn[:, 0:1, :]
    Xc      = Xn - wrist
    max_abs = np.max(np.abs(Xc), axis=(1, 2)).reshape(-1, 1, 1)
    max_abs[max_abs == 0] = 1.0
    return (Xc / max_abs).reshape(1, 63)

# ── Camera setup ───────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("[ERROR] Cannot open webcam. Check your camera connection.")

print("[INFO] Webcam opened. Press 'Q' to quit.")

# ── Runtime variables ──────────────────────────────────────────────────────
COOLDOWN       = 2.0   # seconds before same label can be spoken again
CONFIRM_FRAMES = 8     # consecutive frames needed to confirm a gesture
last_spoken    = ""
last_time      = 0.0
frame_buffer   = []

# ── Main loop ──────────────────────────────────────────────────────────────
with mp_hands.Hands(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
        max_num_hands=1) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from webcam.")
            break

        # Flip for mirror view
        frame = cv2.flip(frame, 1)

        # ── BUG FIX 1: Reset these every frame so stale values never show ──
        predicted_label = "Detecting..."
        confidence_text = ""

        imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imgRGB.flags.writeable = False
        result = hands.process(imgRGB)
        imgRGB.flags.writeable = True

        if result.multi_hand_landmarks:
            handLms = result.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(
                frame, handLms, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
            )

            # Extract and normalize landmarks
            lm      = np.array([[lm.x, lm.y, lm.z]
                                 for lm in handLms.landmark]).flatten()
            lm_norm = normalize_landmarks(lm)

            # Predict
            pred_idx        = clf.predict(lm_norm)[0]
            predicted_label = le.inverse_transform([pred_idx])[0]

            # Confidence score
            if hasattr(clf, "predict_proba"):
                proba      = clf.predict_proba(lm_norm)[0]
                confidence = round(max(proba) * 100, 1)
                confidence_text = f"Confidence: {confidence}%"

        # ── BUG FIX 2: Clear buffer when hand leaves frame ─────────────────
        if predicted_label == "Detecting...":
            frame_buffer.clear()
        else:
            frame_buffer.append(predicted_label)
            if len(frame_buffer) > CONFIRM_FRAMES:
                frame_buffer.pop(0)

        # Stable only when last N frames all agree
        stable_label = (
            predicted_label
            if (len(frame_buffer) == CONFIRM_FRAMES
                and frame_buffer.count(predicted_label) == CONFIRM_FRAMES)
            else None
        )

        # ── Speak logic ────────────────────────────────────────────────────
        current_time = time.time() 
        if (stable_label
                and not _speaking
                and (stable_label != last_spoken
                     or current_time - last_time > COOLDOWN)):

            print(f"[SPEAK] {stable_label}")
            speak_async(stable_label)
            last_spoken = stable_label
            last_time   = current_time

        # ── UI Overlay ─────────────────────────────────────────────────────
        # Background bar
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (0, 0, 0), -1)

        # Predicted label
        display_label = "Speaking..." if _speaking else predicted_label
        cv2.putText(frame, f"Gesture: {display_label}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 0), 3)

        # Confidence (only shown when hand is present)
        if confidence_text:
            cv2.putText(frame, confidence_text,
                        (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (200, 200, 200), 2)

        # Stable/Wait indicator dot
        indicator_color = (0, 255, 0) if stable_label else (0, 0, 255)
        cv2.circle(frame, (frame.shape[1] - 30, 30), 15, indicator_color, -1)
        cv2.putText(frame, "STABLE" if stable_label else "WAIT",
                    (frame.shape[1] - 110, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2)

        # Quit hint
        cv2.putText(frame, "Press Q to quit",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (180, 180, 180), 1)

        cv2.imshow("ISL Realtime - Gesture to Speech", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Quitting...")
            break

# ── Cleanup ────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
print("[INFO] Done.")