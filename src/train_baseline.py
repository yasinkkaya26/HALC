from pathlib import Path
import numpy as np
import joblib


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from data_loader import load_dataset, DATA_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_VERSION = "v1.0"
RANDOM_STATE = 42


def train_baseline():
    X, y = load_dataset()

    splits = np.load(DATA_DIR / "splits.npz")

    labeled_idx = splits["labeled"]
    val_idx = splits["validation"]

    # Normalization
    X_train = X[labeled_idx] / 255.0
    X_val = X[val_idx] / 255.0

    y_train = y[labeled_idx]
    y_val = y[val_idx]

    # Model initialization
    model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=RANDOM_STATE
    )

    print("Training baseline model...")

    model.fit(X_train, y_train)

    # Validation
    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    macro_f1 = f1_score(
        y_val,
        y_pred,
        average="macro"
    )

    print("\nModel version:", MODEL_VERSION)
    print("Training samples:", len(X_train))
    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Validation Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"model_{MODEL_VERSION}.joblib"

    joblib.dump(model, model_path)

    print("\nModel saved:", model_path)


if __name__ == "__main__":
    train_baseline()