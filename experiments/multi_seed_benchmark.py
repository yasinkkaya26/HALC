from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from src.data_loader import load_dataset, DATA_DIR
from src.sampling import select_samples

RESULTS_DIR = Path(__file__).resolve().parent / "results"

SEEDS = [42, 123, 456, 789, 101112]

STRATEGIES = [
    "random",
    "least_confidence",
    "margin",
    "entropy",
]

BATCH_SIZE = 100
N_ROUNDS = 20

def run_benchmark():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset()
    X /= 255.0

    with np.load(DATA_DIR / "splits.npz") as splits:
        original_labeled = splits["labeled"]
        original_pool = splits["unlabeled"]
        val_ids = splits["validation"]

    available_ids = np.sort(np.concatenate([
        original_labeled,
        original_pool
    ]))

    X_val = X[val_ids]
    y_val = y[val_ids]

    results = []

    for seed in SEEDS:

        if seed == 42:
            initial_labeled = original_labeled.copy()
            initial_pool = original_pool.copy()
        else:
            initial_pool, initial_labeled = train_test_split(
                available_ids,
                test_size=500,
                stratify=y[available_ids],
                random_state=seed
            )

        for strategy in STRATEGIES:

            labeled_ids = initial_labeled.copy()
            pool_ids = initial_pool.copy()

            print(f"\nSeed: {seed} | Strategy: {strategy}")

            for round_id in range(N_ROUNDS + 1):

                model = LogisticRegression(
                    max_iter=1000,
                    C=1.0,
                    random_state=seed
                )

                model.fit(
                    X[labeled_ids],
                    y[labeled_ids]
                )

                predictions = model.predict(X_val)

                accuracy = accuracy_score(
                    y_val, predictions
                )

                macro_f1 = f1_score(
                    y_val,
                    predictions,
                    average="macro",
                    zero_division=0
                )

                results.append({
                    "seed": seed,
                    "strategy": strategy,
                    "round": round_id,
                    "labeled_samples": len(labeled_ids),
                    "accuracy": accuracy,
                    "macro_f1": macro_f1
                })

                print(
                    f"Round: {round_id:02d} | "
                    f"Labels: {len(labeled_ids)} | "
                    f"Accuracy: {accuracy:.4f} | "
                    f"F1: {macro_f1:.4f}"
                )

                pd.DataFrame(results).to_csv(
                    RESULTS_DIR / "multi_seed_results.csv",
                    index=False
                )

                if round_id == N_ROUNDS:
                    break

                selected_ids = select_samples(
                    model=model,
                    X_pool=X[pool_ids],
                    pool_ids=pool_ids,
                    n_samples=BATCH_SIZE,
                    strategy=strategy,
                    random_state=seed + round_id
                )

                labeled_ids = np.concatenate([
                    labeled_ids,
                    selected_ids
                ])

                pool_ids = pool_ids[
                    ~np.isin(pool_ids, selected_ids)
                ]

    print("\nMulti-seed benchmark completed.")
    print("Total model evaluations:", len(results))


if __name__ == "__main__":
    run_benchmark()