
import cv2, mediapipe as mp, csv, os, time
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

OUT_CSV = "landmarks_dataset.csv"

#LABELS = ["A","B","C","D","E","F","G","H","I","J"]
#LABELS = ["K","L","M","N","O","P","Q","R","S","T"]
#LABELS = ["U","V","W","X","Y","Z"]
LABELS = ["0","1","2","3","4","5","6","7","8","9"]

# create csv with header if not exists
if not os.path.exists(OUT_CSV):
    with open(OUT_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ["label"] + [f"l{i}{axis}" for i in range(21) for axis in ("x","y","z")]
        writer.writerow(header)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam. Make sure camera is free and accessible.")

with mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
    idx = 0
    collecting = False
    print("Controls: SPACE to toggle recording for current label, n -> next label, p -> previous label, q -> quit")
    print("Current label:", LABELS[idx])
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if res.multi_hand_landmarks:
            for handLm in res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, handLm, mp_hands.HAND_CONNECTIONS)

        label = LABELS[idx]
        cv2.putText(image, f"Label: {label}  Recording: {collecting}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("Collect ISL Data", image)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):  # toggle record
            collecting = not collecting
            print("Recording:", collecting, "for label:", label)
            if collecting:
                record_start = time.time()
        elif key == ord('n'):
            idx = (idx + 1) % len(LABELS)
            print("Switched to label:", LABELS[idx])
        elif key == ord('p'):
            idx = (idx - 1) % len(LABELS)
            print("Switched to label:", LABELS[idx])
        elif key == ord('q'):
            print("Quitting. CSV saved to", OUT_CSV)
            break

        if collecting and res.multi_hand_landmarks:
            # flatten landmarks and append a row
            lm = res.multi_hand_landmarks[0].landmark
            row = [label] + [coord for l in lm for coord in (l.x, l.y, l.z)]
            with open(OUT_CSV, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)
            # tiny pause to avoid extremely dense duplicate rows
            time.sleep(0.18)

cap.release()
cv2.destroyAllWindows()
