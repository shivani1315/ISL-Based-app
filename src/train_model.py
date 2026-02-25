# train_model.py
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

CSV = "../data/processed/final_dataset.csv"
MODEL_OUT = "rf_isl_model.pkl"
LE_OUT = "label_encoder.pkl"
CM_OUT = "confusion_matrix.png"
RANDOM_STATE = 42

def load_data(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found. Run collect_data.py first.")
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise RuntimeError("CSV missing 'label' column.")
    return df

def normalize_landmarks(X):
    # X shape: (n_samples, 63) representing 21 landmarks * 3 coords
    Xn = X.copy().reshape(-1,21,3)
    # center by wrist landmark (landmark 0)
    wrist = Xn[:,0:1,:]  # shape (n,1,3)
    Xc = Xn - wrist
    # scale: divide by max absolute coordinate for each sample to normalize size
    max_abs = np.max(np.abs(Xc), axis=(1,2)).reshape(-1,1,1)
    # avoid division by zero
    max_abs[max_abs==0] = 1.0
    Xs = Xc / max_abs
    return Xs.reshape(-1,63)

def plot_confusion(y_true, y_pred, label_names, out_file=CM_OUT):
    """
    y_true, y_pred: encoded integer labels
    label_names: list of string class names in the same order as label encoder.classes_
    """
    # compute normalized confusion matrix (rows sum to 1)
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    # make a large figure so ticks are legible for many classes
    fig, ax = plt.subplots(figsize=(12,10))
    sns.heatmap(cm, ax=ax, cmap='Blues', vmin=0.0, vmax=1.0,
                xticklabels=label_names, yticklabels=label_names,
                annot=False)   # set True if you want numbers but it will be crowded
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (normalized by true class)")
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    print("Saved confusion matrix to", out_file)

def main():
    print("Loading data...")
    df = load_data(CSV)
    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].values.astype(str)

    print("Encoding labels...")
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    label_names = list(le.classes_)
    print("Classes:", label_names)

    print("Normalizing landmarks...")
    Xn = normalize_landmarks(X)

    print("Train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        Xn, y_enc, test_size=0.20, stratify=y_enc, random_state=RANDOM_STATE)

    print("Training RandomForest...")
    clf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
    clf.fit(X_train, y_train)

    print("Evaluating...")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_names, zero_division=0))

    # Save model and label encoder
    joblib.dump(clf, MODEL_OUT)
    joblib.dump(le, LE_OUT)
    print("Saved model to", MODEL_OUT)
    print("Saved label encoder to", LE_OUT)

    # Confusion matrix (use encoded ints but label_names for tick labels)
    plot_confusion(y_test, y_pred, label_names)

if __name__ == "__main__":
    main()
