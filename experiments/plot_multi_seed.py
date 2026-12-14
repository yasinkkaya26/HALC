
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent / "results"

df = pd.read_csv(
    RESULTS_DIR / "multi_seed_results.csv"
)

if len(df) != 420:
    raise ValueError("Benchmark is incomplete.")

summary = df.groupby(
    ["strategy", "labeled_samples"]
).agg(
    mean_f1=("macro_f1", "mean"),
    std_f1=("macro_f1", "std"),
    mean_accuracy=("accuracy", "mean"),
    std_accuracy=("accuracy", "std")
).reset_index()

summary.to_csv(
    RESULTS_DIR / "multi_seed_summary.csv",
    index=False
)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for strategy, group in summary.groupby("strategy"):

    group = group.sort_values("labeled_samples")

    x = group["labeled_samples"].to_numpy()

    for ax, metric in zip(axes, ["f1", "accuracy"]):

        mean = group[f"mean_{metric}"].to_numpy()
        std = group[f"std_{metric}"].to_numpy()

        line, = ax.plot(
            x, mean,
            marker="o",
            markersize=3,
            label=strategy
        )

        ax.fill_between(
            x,
            mean - std,
            mean + std,
            color=line.get_color(),
            alpha=0.15
        )

axes[0].set_title("Macro F1 - Mean ± Std")
axes[1].set_title("Accuracy - Mean ± Std")

for ax in axes:
    ax.set_xlabel("Number of Labeled Samples")
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_ylabel("Macro F1")
axes[1].set_ylabel("Accuracy")

fig.suptitle("HALC - Multi-Seed Active Learning Benchmark")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "multi_seed_curves.png",
    dpi=300,
    bbox_inches="tight"
)

final_results = summary[
    summary["labeled_samples"] == 2500
].sort_values("mean_f1", ascending=False)

print("\nFINAL MULTI-SEED RESULTS")
print(final_results.to_string(index=False))

# Paired comparison against random sampling
final_runs = df[df["labeled_samples"] == 2500]

paired = final_runs.pivot(
    index="seed",
    columns="strategy",
    values="macro_f1"
)

print("\nCOMPARISON AGAINST RANDOM")

for strategy in ["margin", "entropy", "least_confidence"]:
    difference = paired[strategy] - paired["random"]

    print(
        f"{strategy}: "
        f"Mean F1 gain = {difference.mean():+.4f} | "
        f"Wins = {(difference > 0).sum()}/5"
    )

plt.show()
