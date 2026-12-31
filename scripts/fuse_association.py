
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path("/content/drive/MyDrive/cell-lineage-reconstruction")

if Path("/content").is_dir() and not DRIVE.is_dir():
    raise RuntimeError("Google Drive is not mounted or the project directory is missing.")

OUTPUT_ROOT = DRIVE if DRIVE.is_dir() else ROOT
INPUT = OUTPUT_ROOT / "results/temporal_cnn_gru"
OUTPUT = OUTPUT_ROOT / "results/association_fusion"

KEYS = ["colony", "mother_id"]
PAIR_KEYS = KEYS + ["daughter_1_id", "daughter_2_id"]
EXPECTED = {"val": 166, "test": 154}
SVM = "svm_rbf_score"
CNN = "cnn_gru_score"
ALPHAS = np.linspace(0, 1, 101)
METHODS = ["zscore", "minmax", "logit", "rank", "reciprocal_rank"]
EPS = 1e-8

OUTPUT.mkdir(parents=True, exist_ok=True)


def load_predictions(split):
    df = pd.read_csv(INPUT / f"{split}_predictions.csv")

    required = PAIR_KEYS + ["label", SVM, CNN]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.duplicated(PAIR_KEYS).any():
        raise ValueError(f"Duplicate candidate pairs in {split}")

    if not np.isfinite(df[[SVM, CNN]].to_numpy()).all():
        raise ValueError(f"Non-finite scores in {split}")

    if not df[CNN].between(0, 1).all():
        raise ValueError("Expected CNN sigmoid scores between 0 and 1")

    return df.reset_index(drop=True)


def zscore(values):
    mean = values.mean()
    std = values.std(ddof=0)
    return (values - mean) / max(std, EPS)


def minmax(values):
    return (values - values.min()) / max(values.max() - values.min(), EPS)


def normalized_rank(values):
    ranks = values.rank(method="average", ascending=False)
    return 1 - (ranks - 1) / max(len(values) - 1, 1)


def reciprocal_rank(values):
    ranks = values.rank(method="average", ascending=False)
    return 1 / ranks


def prepare_scores(df):
    df = df.copy()

    probabilities = df[CNN].clip(EPS, 1 - EPS)
    df["cnn_logit"] = np.log(probabilities / (1 - probabilities))

    grouped = df.groupby(KEYS, sort=False)

    for method in METHODS:
        if method == "zscore":
            df[f"{method}_svm"] = grouped[SVM].transform(zscore)
            df[f"{method}_cnn"] = grouped[CNN].transform(zscore)

        elif method == "minmax":
            df[f"{method}_svm"] = grouped[SVM].transform(minmax)
            df[f"{method}_cnn"] = grouped[CNN].transform(minmax)

        elif method == "logit":
            df[f"{method}_svm"] = grouped[SVM].transform(zscore)
            df[f"{method}_cnn"] = grouped["cnn_logit"].transform(zscore)

        elif method == "rank":
            df[f"{method}_svm"] = grouped[SVM].transform(normalized_rank)
            df[f"{method}_cnn"] = grouped[CNN].transform(normalized_rank)

        elif method == "reciprocal_rank":
            df[f"{method}_svm"] = grouped[SVM].transform(reciprocal_rank)
            df[f"{method}_cnn"] = grouped[CNN].transform(reciprocal_rank)

    return df


def ranking_metrics(df, score, expected):
    ranked = df.sort_values(
        KEYS + [score, "daughter_1_id", "daughter_2_id"],
        ascending=[True, True, False, True, True]
    ).copy()

    ranked["rank"] = ranked.groupby(KEYS).cumcount() + 1
    ranks = ranked.loc[ranked["label"] == 1].groupby(KEYS)["rank"].min().to_numpy()

    available = len(ranks)

    if available > expected:
        raise ValueError("More positive mother groups than expected divisions")

    metrics = {
        "divisions": expected,
        "candidate_recall": available / expected,
        "top1": np.sum(ranks <= 1) / expected,
        "top3": np.sum(ranks <= 3) / expected,
        "top5": np.sum(ranks <= 5) / expected,
        "top10": np.sum(ranks <= 10) / expected,
        "mrr": np.sum(1 / ranks) / expected,
        "conditional_top1": np.mean(ranks == 1) if available else 0.0
    }

    return metrics


def fuse_scores(df, method, alpha):
    return alpha * df[f"{method}_cnn"] + (1 - alpha) * df[f"{method}_svm"]


def sweep_validation(val):
    records = []

    for method in METHODS:
        print(f"Evaluating {method}...")

        for alpha in ALPHAS:
            val["fusion_score"] = fuse_scores(val, method, alpha)
            metrics = ranking_metrics(val, "fusion_score", EXPECTED["val"])
            records.append({"method": method, "alpha": alpha, **metrics})

    return pd.DataFrame(records)


def select_best(results):
    return results.sort_values(
        ["mrr", "top1", "method", "alpha"],
        ascending=[False, False, True, True]
    ).iloc[0]


def best_per_method(results):
    return results.sort_values(
        ["mrr", "top1", "alpha"],
        ascending=[False, False, True]
    ).groupby("method", sort=False).head(1).reset_index(drop=True)


def evaluate_baselines(df, split):
    records = []

    for name, score in [("svm", SVM), ("cnn_gru", CNN)]:
        metrics = ranking_metrics(df, score, EXPECTED[split])
        records.append({"split": split, "model": name, "alpha": np.nan, **metrics})

    return records


def evaluate_fusion(df, split, method, alpha):
    df = df.copy()
    df["fusion_score"] = fuse_scores(df, method, alpha)

    metrics = ranking_metrics(df, "fusion_score", EXPECTED[split])

    record = {"split": split, "model": method, "alpha": alpha, **metrics}

    return record, df


def analyze_error_overlap(df, split):
    ranks = []

    for name, score in [("svm", SVM), ("cnn", CNN), ("fusion", "fusion_score")]:
        ranked = df.sort_values(
            KEYS + [score, "daughter_1_id", "daughter_2_id"],
            ascending=[True, True, False, True, True]
        ).copy()

        ranked["rank"] = ranked.groupby(KEYS).cumcount() + 1

        positive_ranks = ranked.loc[ranked["label"] == 1].groupby(KEYS)["rank"].min()
        ranks.append(positive_ranks.rename(f"{name}_rank"))

    comparison = pd.concat(ranks, axis=1)

    svm_correct = comparison["svm_rank"] == 1
    cnn_correct = comparison["cnn_rank"] == 1
    fusion_correct = comparison["fusion_rank"] == 1

    cases = {
        "Both baselines correct": svm_correct & cnn_correct,
        "Only SVM correct": svm_correct & ~cnn_correct,
        "Only CNN correct": cnn_correct & ~svm_correct,
        "Neither baseline correct": ~svm_correct & ~cnn_correct
    }

    records = []

    for name, mask in cases.items():
        total = int(mask.sum())
        correct = int((mask & fusion_correct).sum())

        records.append({
            "split": split,
            "case": name,
            "divisions": total,
            "fusion_correct": correct,
            "fusion_accuracy": correct / total if total else np.nan
        })

    comparison.to_csv(OUTPUT / f"{split}_rank_comparison.csv")

    return pd.DataFrame(records)


def plot_weight_sweep(results):
    for metric in ["top1", "mrr"]:
        plt.figure(figsize=(10, 6))

        for method in METHODS:
            subset = results[results["method"] == method]
            plt.plot(subset["alpha"], subset[metric], label=method)

        plt.xlabel("CNN-GRU weight")
        plt.ylabel("Top-1 accuracy" if metric == "top1" else "MRR")
        plt.title(f"Validation fusion weight sweep: {metric.upper()}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT / f"weight_sweep_{metric}.png", dpi=200)
        plt.close()


def plot_comparison(results):
    for metric in ["top1", "mrr"]:
        pivot = results.pivot(index="model", columns="split", values=metric)
        pivot = pivot.reindex(["svm", "cnn_gru"] + [
            model for model in pivot.index if model not in ["svm", "cnn_gru"]
        ])

        ax = pivot.plot(kind="bar", figsize=(9, 5), rot=0)

        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=3)

        ax.set_ylabel("Top-1 accuracy" if metric == "top1" else "MRR")
        ax.set_title(f"Association model comparison: {metric.upper()}")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(OUTPUT / f"comparison_{metric}.png", dpi=200)
        plt.close()


def main():
    print("=" * 70)
    print("SVM + TEMPORAL CNN-GRU DECISION-LEVEL FUSION")
    print("=" * 70)
    print(f"Input: {INPUT}")
    print(f"Output: {OUTPUT}")

    val = prepare_scores(load_predictions("val"))
    test = prepare_scores(load_predictions("test"))

    print(f"\nValidation candidates: {len(val):,}")
    print(f"Test candidates: {len(test):,}")
    print(f"Fusion methods: {len(METHODS)}")
    print(f"Weights per method: {len(ALPHAS)}")
    print(f"Total configurations: {len(METHODS) * len(ALPHAS)}")

    results = sweep_validation(val)
    results.to_csv(OUTPUT / "validation_weight_sweep.csv", index=False)

    method_results = best_per_method(results)
    method_results.to_csv(OUTPUT / "best_per_method.csv", index=False)

    columns = ["method", "alpha", "top1", "top3", "top5", "top10", "mrr"]

    print("\nBEST VALIDATION CONFIGURATION PER METHOD")
    print(method_results[columns].round(4).to_string(index=False))

    best = select_best(results)
    method = str(best["method"])
    alpha = float(best["alpha"])

    print("\nSELECTED FUSION CONFIGURATION")
    print(f"Method: {method}")
    print(f"CNN weight: {alpha:.2f}")
    print(f"SVM weight: {1 - alpha:.2f}")
    print(f"Validation MRR: {best['mrr']:.4f}")

    pd.DataFrame([best]).to_csv(OUTPUT / "selected_configuration.csv", index=False)

    comparison = []
    overlap = []

    for split, df in [("val", val), ("test", test)]:
        comparison.extend(evaluate_baselines(df, split))

        record, predictions = evaluate_fusion(df, split, method, alpha)
        comparison.append(record)

        predictions.to_csv(OUTPUT / f"{split}_fusion_predictions.csv", index=False)
        overlap.append(analyze_error_overlap(predictions, split))

    comparison = pd.DataFrame(comparison)
    comparison.to_csv(OUTPUT / "ranking_comparison.csv", index=False)

    overlap = pd.concat(overlap, ignore_index=True)
    overlap.to_csv(OUTPUT / "error_overlap.csv", index=False)

    print("\nFINAL RANKING COMPARISON")
    print(comparison.round(4).to_string(index=False))

    print("\nFUSION ERROR ANALYSIS")
    print(overlap.round(4).to_string(index=False))

    plot_weight_sweep(results)
    plot_comparison(comparison)

    print(f"\nResults saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
