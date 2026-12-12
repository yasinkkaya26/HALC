
import numpy as np
from sklearn.model_selection import train_test_split
from data_loader import load_dataset, DATA_DIR

RANDOM_STATE = 42


def split_dataset():
    X, y = load_dataset()

    # Original Fashion-MNIST split
    train_idx = np.arange(60000)
    test_idx = np.arange(60000, 70000)

    # Separate validation set
    pool_idx, val_idx = train_test_split(
        train_idx,
        test_size=5000,
        stratify=y[train_idx],
        random_state=RANDOM_STATE
    )

    # Separate initial labeled set
    unlabeled_idx, labeled_idx = train_test_split(
        pool_idx,
        test_size=500,
        stratify=y[pool_idx],
        random_state=RANDOM_STATE
    )

    # Save sample IDs
    np.savez(
        DATA_DIR / "splits.npz",
        labeled=labeled_idx,
        unlabeled=unlabeled_idx,
        validation=val_idx,
        test=test_idx
    )

    print("Initial labeled:", len(labeled_idx))
    print("Unlabeled pool:", len(unlabeled_idx))
    print("Validation:", len(val_idx))
    print("Test:", len(test_idx))
    print("Class distribution:", np.bincount(y[labeled_idx]))


if __name__ == "__main__":
    split_dataset()
