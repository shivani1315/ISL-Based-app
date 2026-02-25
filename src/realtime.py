# demo_realtime.py

import cv2
import mediapipe as mp
import numpy as np
import joblib
import pyttsx3
import time

engine = pyttsx3.init()
def speak_async(text):
    engine.stop()           # clears previous speech queue
    engine.say(text)
    engine.runAndWait()
MODEL_PATH = "rf_isl_model.pkl"
LE_PATH = "label_encoder.pkl"

# Load model + label encoder
clf = joblib.load(MODEL_PATH)
le = joblib.load(LE_PATH)
label_names = le.classes_

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def normalize_landmarks(X):
    Xn = X.reshape(-1,21,3)
    wrist = Xn[:,0:1,:]
    Xc = Xn - wrist
    max_abs = np.max(np.abs(Xc), axis=(1,2)).reshape(-1,1,1)
    max_abs[max_abs==0] = 1.0
    Xs = Xc / max_abs
    return Xs.reshape(1,63)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

with mp_hands.Hands(min_detection_confidence=0.6,
                    min_tracking_confidence=0.5,
                    max_num_hands=1) as hands:
    last_spoken = ""     
    last_time = 0 
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(imgRGB)

        predicted_label = "Detecting..."

        if result.multi_hand_landmarks:
            handLms = result.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            # Flatten landmarks
            lm = np.array([[lm.x, lm.y, lm.z] for lm in handLms.landmark]).flatten()

            # Normalize like training
            lm_norm = normalize_landmarks(lm)

            # Predict class index
            pred_idx = clf.predict(lm_norm)[0]

            # Convert index → label (e.g., A, B, HELLO)
            predicted_label = le.inverse_transform([pred_idx])[0]
            
        # Show prediction on screen
        cv2.putText(frame, f"Predicted: {predicted_label}",
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 0),
                    3)
        # 🔊 TEXT TO SPEECH BLOCK (place here)
        current_time = time.time()
        if predicted_label != "Detecting...":
             if predicted_label != last_spoken or (current_time - last_time > 2):
                 print("Speaking:", predicted_label)   # debug
                 engine.say(predicted_label)
                 engine.runAndWait()
                 last_spoken = predicted_label
                 last_time = current_time

        cv2.imshow("ISL Realtime Prediction", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
