
from pathlib import Path

import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay
from data_loader import load_dataset, DATA_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

X, y = load_dataset()

splits = np.load(DATA_DIR / "splits.npz")
val_idx = splits["validation"]

model = joblib.load(
    PROJECT_ROOT / "models" / "model_v1.0.joblib"
)

X_val = X[val_idx] / 255.0
y_val = y[val_idx]

y_pred = model.predict(X_val)

fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay.from_predictions(
    y_val,
    y_pred,
    labels=np.arange(10),
    display_labels=CLASS_NAMES,
    cmap="Blues",
    xticks_rotation=45,
    ax=ax
)

plt.title("HALC - Baseline Model v1.0")
plt.tight_layout()
plt.show()
