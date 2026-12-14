
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent / "results"

df = pd.read_csv(
    RESULTS_DIR / "benchmark_results.csv"
)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for strategy, group in df.groupby("strategy"):

    group = group.sort_values("labeled_samples")

    axes[0].plot(
        group["labeled_samples"],
        group["macro_f1"],
        marker="o",
        markersize=3,
        label=strategy
    )

    axes[1].plot(
        group["labeled_samples"],
        group["accuracy"],
        marker="o",
        markersize=3,
        label=strategy
    )

axes[0].set_title("Macro F1 Learning Curve")
axes[0].set_ylabel("Macro F1")

axes[1].set_title("Accuracy Learning Curve")
axes[1].set_ylabel("Accuracy")

for ax in axes:
    ax.set_xlabel("Number of Labeled Samples")
    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle("HALC - Active Learning Benchmark")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "learning_curves.png",
    dpi=300,
    bbox_inches="tight"
)

final_results = df[df["round"] == 20].sort_values(
    "macro_f1",
    ascending=False
)

print("\nFINAL BENCHMARK RESULTS")
print(
    final_results[
        ["strategy", "labeled_samples", "accuracy", "macro_f1"]
    ].to_string(index=False)
)

plt.show()
