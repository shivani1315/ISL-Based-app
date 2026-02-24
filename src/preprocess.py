import os
import pandas as pd
import numpy as np

RAW_DATA_PATH = "../data/raw"
PROCESSED_PATH = "../data/processed"
OUTPUT_FILE = os.path.join(PROCESSED_PATH, "final_dataset.csv")

os.makedirs(PROCESSED_PATH, exist_ok=True)


def normalize_landmarks(X):
    """
    Normalize landmarks:
    1. Center by wrist (landmark 0)
    2. Scale by max absolute value
    """
    Xn = X.reshape(-1, 21, 3)

    wrist = Xn[:, 0:1, :]
    Xc = Xn - wrist

    max_abs = np.max(np.abs(Xc), axis=(1, 2)).reshape(-1, 1, 1)
    max_abs[max_abs == 0] = 1.0

    Xs = Xc / max_abs

    return Xs.reshape(-1, 63)


def load_all_raw_data():
    all_data = []

    for root, dirs, files in os.walk(RAW_DATA_PATH):
        for file in files:
            if file.endswith(".csv"):
                file_path = os.path.join(root, file)
                print(f"Loading {file_path}")
                df = pd.read_csv(file_path)
                all_data.append(df)

    if not all_data:
        raise ValueError("No raw CSV files found.")

    return pd.concat(all_data, ignore_index=True)


def preprocess():
    print("Loading raw data...")
    df = load_all_raw_data()

    print("Cleaning data...")
    df = df.dropna()

    labels = df["label"]
    features = df.drop(columns=["label"]).values.astype(np.float32)

    print("Normalizing landmarks...")
    features_norm = normalize_landmarks(features)

    df_processed = pd.DataFrame(features_norm)
    df_processed.insert(0, "label", labels.values)

    print("Saving processed dataset...")
    df_processed.to_csv(OUTPUT_FILE, index=False)

    print("Preprocessing complete.")
    print(f"Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    preprocess()