
from pathlib import Path
from sklearn.datasets import fetch_openml
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def load_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset = fetch_openml(
        name="Fashion-MNIST",
        version=1,
        as_frame=False,
        data_home=str(DATA_DIR)
    )

    X = dataset.data.astype(np.float32)
    y = dataset.target.astype(np.int64)

    return X, y


if __name__ == "__main__":
    X, y = load_dataset()

    print("Dataset successfully loaded.")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Classes:", np.unique(y))
    print("Pixel range:", X.min(), "-", X.max())
