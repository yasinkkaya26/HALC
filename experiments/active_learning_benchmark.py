
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.data_loader import load_dataset, DATA_DIR
from src.sampling import select_samples

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

RANDOM_STATE = 42
BATCH_SIZE = 100
N_ROUNDS = 20

STRATEGIES = [
    "random",
    "least_confidence",
    "margin",
    "entropy"
]


def run_benchmark():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset()

    # Normalize dataset
    X = X / 255.0

    with np.load(DATA_DIR / "splits.npz") as splits:
        initial_labeled = splits["labeled"]
        initial_pool = splits["unlabeled"]
        val_ids = splits["validation"]

    X_val = X[val_ids]
    y_val = y[val_ids]

    results = []

    for strategy in STRATEGIES:

        print("\n" + "=" * 60)
        print(f"Strategy: {strategy.upper()}")
        print("=" * 60)

        # Reset dataset for a fair comparison
        labeled_ids = initial_labeled.copy()
        pool_ids = initial_pool.copy()

        for round_id in range(N_ROUNDS + 1):

            # Train model
            model = LogisticRegression(
                max_iter=1000,
                C=1.0,
                random_state=RANDOM_STATE
            )

            model.fit(
                X[labeled_ids],
                y[labeled_ids]
            )

            # Evaluate model
            y_pred = model.predict(X_val)

            accuracy = accuracy_score(
                y_val, y_pred
            )

            macro_f1 = f1_score(
                y_val,
                y_pred,
                average="macro",
                zero_division=0
            )

            results.append({
                "strategy": strategy,
                "round": round_id,
                "labeled_samples": len(labeled_ids),
                "remaining_pool": len(pool_ids),
                "accuracy": accuracy,
                "macro_f1": macro_f1
            })

            print(
                f"Round: {round_id:02d} | "
                f"Labels: {len(labeled_ids):4d} | "
                f"Accuracy: {accuracy:.4f} | "
                f"F1: {macro_f1:.4f}"
            )

            # Save intermediate results
            pd.DataFrame(results).to_csv(
                RESULTS_DIR / "benchmark_results.csv",
                index=False
            )

            if round_id == N_ROUNDS:
                break

            # Select new samples
            selected_ids = select_samples(
                model=model,
                X_pool=X[pool_ids],
                pool_ids=pool_ids,
                n_samples=BATCH_SIZE,
                strategy=strategy,
                random_state=RANDOM_STATE + round_id
            )

            # Simulated Oracle:
            # Selected samples become labeled.
            # Their true labels are used in the
            # next model.fit() call.
            labeled_ids = np.concatenate([
                labeled_ids,
                selected_ids
            ])

            # Remove selected samples from pool
            pool_ids = pool_ids[
                ~np.isin(pool_ids, selected_ids)
            ]

    print("\nBenchmark completed successfully.")
    print("Results:", RESULTS_DIR)

    return pd.DataFrame(results)


if __name__ == "__main__":
    run_benchmark()
