from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = ROOT / "results/figures"

NAMES = {
    "nearest_neighbor_score": "Nearest neighbor",
    "logistic_regression_score": "Logistic regression",
    "quadratic_logistic_score": "Quadratic logistic regression",
    "svm_rbf_score": "RBF SVM",
    "random_forest_score": "Random forest",
    "xgboost_score": "XGBoost",
    "xgboost_hard_negative_score": "XGBoost (hard negatives)"
}

TOP_K = [1, 3, 5, 10]


def load_results():
    output = joblib.load(MODELS / "association_models.joblib")
    val = pd.DataFrame(output["validation_metrics"]).T.rename(index=NAMES)
    test = pd.DataFrame(output["test_metrics"]).T.rename(index=NAMES)

    return val, test


def plot_top1(val, test):
    order = val.sort_values("top_1", ascending=True).index.tolist()
    y = np.arange(len(order))
    height = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    val_bars = ax.barh(y - height / 2, val.loc[order, "top_1"] * 100, height, label="Validation", color="#4C78A8")
    test_bars = ax.barh(y + height / 2, test.loc[order, "top_1"] * 100, height, label="Test", color="#F58518")

    ax.bar_label(val_bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.bar_label(test_bars, fmt="%.1f%%", padding=3, fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Top-1 association accuracy (%)")
    ax.set_title("Mother–Daughter Association: Model Comparison")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "top1_comparison.png", dpi=300, bbox_inches="tight")


def plot_topk(val, test):
    order = val.sort_values("top_1", ascending=False).index.tolist()
    colors = plt.get_cmap("tab10").colors

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, results, split in zip(axes, [val, test], ["Validation", "Test"]):
        for i, model in enumerate(order):
            values = [results.loc[model, f"top_{k}"] * 100 for k in TOP_K]
            ax.plot(TOP_K, values, marker="o", linewidth=2, color=colors[i], label=model)

        recall = results["candidate_recall"].iloc[0] * 100
        ax.axhline(recall, color="gray", linestyle="--", linewidth=1.2, label="Candidate recall ceiling")

        ax.set_title(split)
        ax.set_xticks(TOP_K)
        ax.set_ylim(0, 103)
        ax.set_xlabel("Top-k")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Association accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)

    fig.suptitle("Top-k Mother–Daughter Association Accuracy", fontsize=14)
    fig.tight_layout(rect=[0, 0.13, 1, 0.94])
    fig.savefig(OUT / "topk_comparison.png", dpi=300, bbox_inches="tight")


def plot_mrr(val, test):
    order = val.sort_values("mrr", ascending=True).index.tolist()
    y = np.arange(len(order))
    height = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    val_bars = ax.barh(y - height / 2, val.loc[order, "mrr"], height, label="Validation", color="#4C78A8")
    test_bars = ax.barh(y + height / 2, test.loc[order, "mrr"], height, label="Test", color="#F58518")

    ax.bar_label(val_bars, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(test_bars, fmt="%.3f", padding=3, fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean reciprocal rank")
    ax.set_title("Model Ranking Performance")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "mrr_comparison.png", dpi=300, bbox_inches="tight")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    val, test = load_results()

    plot_top1(val, test)
    plot_topk(val, test)
    plot_mrr(val, test)

    print(f"Saved figures to {OUT}")

if __name__ == "__main__":
    main()