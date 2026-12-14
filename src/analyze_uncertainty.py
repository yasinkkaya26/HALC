
from pathlib import Path

import numpy as np
import joblib
import matplotlib.pyplot as plt

from data_loader import load_dataset, DATA_DIR
from sampling import select_samples, entropy_sampling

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


def analyze_uncertainty():
    X, _ = load_dataset()

    with np.load(DATA_DIR / "splits.npz") as splits:
        pool_ids = splits["unlabeled"]

    model = joblib.load(
        PROJECT_ROOT / "models" / "model_v1.0.joblib"
    )

    X_pool = X[pool_ids] / 255.0

    selected_ids = select_samples(
        model=model,
        X_pool=X_pool,
        pool_ids=pool_ids,
        n_samples=10,
        strategy="entropy"
    )

    probs = model.predict_proba(
        X[selected_ids] / 255.0
    )

    entropies = entropy_sampling(probs)

    fig, axes = plt.subplots(2, 5, figsize=(15, 7))

    print("Top 10 uncertain samples")
    print("-" * 60)

    for i, ax in enumerate(axes.flat):
        sample_id = selected_ids[i]

        predicted_class = model.classes_[
            np.argmax(probs[i])
        ]

        confidence = np.max(probs[i])
        entropy = entropies[i]

        print(
            f"ID: {sample_id:5d} | "
            f"Prediction: {CLASS_NAMES[predicted_class]:12s} | "
            f"Confidence: {confidence:.2%} | "
            f"Entropy: {entropy:.4f}"
        )

        ax.imshow(
            X[sample_id].reshape(28, 28),
            cmap="gray"
        )

        ax.set_title(
            f"ID: {sample_id}\n"
            f"{CLASS_NAMES[predicted_class]}\n"
            f"Conf: {confidence:.1%}\n"
            f"H: {entropy:.3f}"
        )

        ax.axis("off")

    plt.suptitle("HALC - Entropy Sampling")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    analyze_uncertainty()
