
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from src.data_loader import load_dataset, DATA_DIR
from src.sampling import select_samples
from experiments.multi_seed_benchmark import (
    SEEDS, BATCH_SIZE, N_ROUNDS, RESULTS_DIR
)


def evaluate():
    X, y = load_dataset()
    X /= 255.0

    with np.load(DATA_DIR / "splits.npz") as splits:
        original_labeled = splits["labeled"]
        original_pool = splits["unlabeled"]
        test_ids = splits["test"]

    available_ids = np.sort(np.concatenate([
        original_labeled, original_pool
    ]))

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

        for strategy in ["random", "margin"]:

            labeled_ids = initial_labeled.copy()
            pool_ids = initial_pool.copy()

            for round_id in range(N_ROUNDS + 1):

                model = LogisticRegression(
                    max_iter=1000,
                    C=1.0,
                    random_state=seed
                )

                model.fit(X[labeled_ids], y[labeled_ids])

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
                    labeled_ids, selected_ids
                ])

                pool_ids = pool_ids[
                    ~np.isin(pool_ids, selected_ids)
                ]

            predictions = model.predict(X[test_ids])

            accuracy = accuracy_score(
                y[test_ids], predictions
            )

            macro_f1 = f1_score(
                y[test_ids], predictions,
                average="macro"
            )

            results.append({
                "seed": seed,
                "strategy": strategy,
                "labeled_samples": len(labeled_ids),
                "test_accuracy": accuracy,
                "test_macro_f1": macro_f1
            })

            print(
                f"Seed: {seed} | "
                f"Strategy: {strategy} | "
                f"Accuracy: {accuracy:.4f} | "
                f"F1: {macro_f1:.4f}"
            )

    df = pd.DataFrame(results)

    df.to_csv(
        RESULTS_DIR / "final_test_results.csv",
        index=False
    )

    print("\nFINAL TEST SUMMARY")

    print(df.groupby("strategy").agg(
        mean_accuracy=("test_accuracy", "mean"),
        mean_f1=("test_macro_f1", "mean"),
        std_f1=("test_macro_f1", "std")
    ))

    paired = df.pivot(
        index="seed",
        columns="strategy",
        values="test_macro_f1"
    )

    difference = paired["margin"] - paired["random"]

    print("\nMean F1 gain:", difference.mean())
    print("Margin wins:", (difference > 0).sum(), "/", len(SEEDS))


if __name__ == "__main__":
    evaluate()
