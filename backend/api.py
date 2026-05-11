# api.py

from flask import Flask, jsonify, request
from flask_cors import CORS
import mediapipe as mp
import numpy as np
import joblib
import base64
import cv2

app = Flask(__name__)
CORS(app)  # allows Flutter to call this server

# ── Load model ─────────────────────────────────────────────────────────────
print("[INFO] Loading model...")
clf = joblib.load("../models/rf_isl_model.pkl")
le  = joblib.load("../models/label_encoder.pkl")
print(f"[INFO] Model ready. Labels: {list(le.classes_)}")

# ── MediaPipe ──────────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
hands      = mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=0.6
             )

# ── Normalize (same as demo_realtime.py) ──────────────────────────────────
def normalize_landmarks(X):
    Xn      = X.reshape(-1, 21, 3)
    wrist   = Xn[:, 0:1, :]
    Xc      = Xn - wrist
    max_abs = np.max(np.abs(Xc), axis=(1, 2)).reshape(-1, 1, 1)
    max_abs[max_abs == 0] = 1.0
    return (Xc / max_abs).reshape(1, 63)

# ── Health check route ─────────────────────────────────────────────────────
@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok", "message": "ISL API is running!"})

# ── Prediction route ───────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Flutter sends image as base64 string
        data       = request.get_json()
        img_base64 = data["image"]

        # Decode base64 → image
        img_bytes  = base64.b64decode(img_base64)
        np_arr     = np.frombuffer(img_bytes, np.uint8)
        frame      = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        # Run MediaPipe on the image
        imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(imgRGB)

        if not result.multi_hand_landmarks:
            return jsonify({
                "prediction": "No hand detected",
                "confidence": 0.0
            })

        # Extract landmarks
        handLms = result.multi_hand_landmarks[0]
        lm      = np.array([[lm.x, lm.y, lm.z]
                             for lm in handLms.landmark]).flatten()
        lm_norm = normalize_landmarks(lm)

        # Predict
        pred_idx    = clf.predict(lm_norm)[0]
        label       = le.inverse_transform([pred_idx])[0]
        confidence  = 0.0

        if hasattr(clf, "predict_proba"):
            proba      = clf.predict_proba(lm_norm)[0]
            confidence = round(float(max(proba)) * 100, 1)

        return jsonify({
            "prediction": label,
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
# ── Data Collection route ──────────────────────────────────────────────────
@app.route("/collect", methods=["POST"])
def collect():
    try:
        data       = request.get_json()
        img_base64 = data["image"]
        label      = data["label"]
        user_id    = data.get("user_id", "phone_user")

        img_bytes  = base64.b64decode(img_base64)
        np_arr     = np.frombuffer(img_bytes, np.uint8)
        frame      = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(imgRGB)

        if not result.multi_hand_landmarks:
            return jsonify({"status": "no_hand"})

        landmarks = result.multi_hand_landmarks[0].landmark
        row = [label] + [coord for lm in landmarks for coord in (lm.x, lm.y, lm.z)]

        import os, csv
        data_path = f"../data/raw/{user_id}"
        os.makedirs(data_path, exist_ok=True)
        csv_file = os.path.join(data_path, "phone_data.csv")

        write_header = not os.path.exists(csv_file)
        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                header = ["label"] + [f"l{i}{axis}" for i in range(21) for axis in ("x","y","z")]
                writer.writerow(header)
            writer.writerow(row)

        return jsonify({"status": "saved", "label": label})

    except Exception as e:
        return jsonify({"error": str(e)}), 500
# ── Run server ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # host="0.0.0.0" means your phone can reach it over WiFi
    app.run(host="0.0.0.0", port=5000, debug=True)