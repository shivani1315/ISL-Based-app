import cv2
import mediapipe as mp
import os
import csv
import time
import numpy as np

# ======================
# USER INPUT
# ======================
USER_ID = input("Enter User ID (e.g., U1): ")

print("Choose Gesture Set:")
print("1 - Alphabets (A-Z)")
print("2 - Digits (0-9)")
print("3 - Common Words")

choice = input("Enter choice (1/2/3): ")

ALPHABETS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGITS = [str(i) for i in range(10)]
WORDS = ["HELLO", "THANKYOU", "YES", "NO", "PLEASE", "SORRY", "LOVE"]

if choice == "1":
    LABELS = ALPHABETS
    SET_NAME = "alphabets"
elif choice == "2":
    LABELS = DIGITS
    SET_NAME = "digits"
elif choice == "3":
    LABELS = WORDS
    SET_NAME = "words"
else:
    print("Invalid choice.")
    exit()

# ======================
# DATA STORAGE PATH
# ======================
DATA_PATH = f"../data/raw/{USER_ID}"
os.makedirs(DATA_PATH, exist_ok=True)

CSV_FILE = os.path.join(DATA_PATH, f"{SET_NAME}.csv")

# Create CSV header if file does not exist
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ["label"] + [f"l{i}{axis}" for i in range(21) for axis in ("x","y","z")]
        writer.writerow(header)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam.")

with mp_hands.Hands(min_detection_confidence=0.6,
                    min_tracking_confidence=0.5) as hands:

    idx = 0
    collecting = False

    print("\nControls:")
    print("SPACE → Start/Stop Recording")
    print("n → Next Label")
    print("p → Previous Label")
    print("q → Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        label = LABELS[idx]

        cv2.putText(image,
                    f"User: {USER_ID} | Label: {label} | Recording: {collecting}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image,
                                          hand_landmarks,
                                          mp_hands.HAND_CONNECTIONS)

        cv2.imshow("ISL Data Collection", image)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            collecting = not collecting

        elif key == ord('n'):
            idx = (idx + 1) % len(LABELS)

        elif key == ord('p'):
            idx = (idx - 1) % len(LABELS)

        elif key == ord('q'):
            break

        if collecting and result.multi_hand_landmarks:
            landmarks = result.multi_hand_landmarks[0].landmark
            row = [label] + [coord for lm in landmarks for coord in (lm.x, lm.y, lm.z)]

            with open(CSV_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(row)

            time.sleep(0.15)

cap.release()
cv2.destroyAllWindows()