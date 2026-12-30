import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from train_association import FEATURES, KEYS, MODELS, SEED
from train_association import load_data, build_features, attach_labels, rank_candidates

PARAM_GRID = {"C": [0.1, 1, 10, 100], "gamma": [0.01, "scale", 0.1]}


def build_model(params):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced", cache_size=512, random_state=SEED, **params)
    )


def evaluate_configuration(model, candidates, total_divisions):
    scored = candidates[KEYS + ["label"]].copy()
    scored["score"] = model.decision_function(candidates[FEATURES])

    ranked = rank_candidates(scored, "score")
    true_ranks = ranked.loc[ranked["label"] == 1, "rank"]

    metrics = {
        "top_1": (true_ranks <= 1).sum() / total_divisions,
        "top_3": (true_ranks <= 3).sum() / total_divisions,
        "top_5": (true_ranks <= 5).sum() / total_divisions,
        "top_10": (true_ranks <= 10).sum() / total_divisions,
        "mrr": (1 / true_ranks).sum() / total_divisions
    }

    return metrics


def grid_search(train, candidates, total_divisions):
    configurations = list(ParameterGrid(PARAM_GRID))
    results = []
    best_model = None
    best_params = None
    best_metrics = None
    best_score = (-np.inf, -np.inf)

    x_train = train[FEATURES]
    y_train = train["label"]

    print(f"\nTesting {len(configurations)} configurations")
    print("=" * 65)

    for i, params in enumerate(configurations, start=1):
        model = build_model(params)
        model.fit(x_train, y_train)

        metrics = evaluate_configuration(model, candidates, total_divisions)
        results.append({**params, **metrics})

        score = (metrics["top_1"], metrics["mrr"])

        if score > best_score:
            best_score = score
            best_model = model
            best_params = params
            best_metrics = metrics
            improvement = " NEW BEST"
        else:
            improvement = ""

        print(f"\n[{i}/{len(configurations)}] {params}")
        print(f"Top-1: {metrics['top_1']:.2%} | Top-5: {metrics['top_5']:.2%} | Top-10: {metrics['top_10']:.2%} | MRR: {metrics['mrr']:.4f}{improvement}")

    results = pd.DataFrame(results).sort_values(["top_1", "mrr"], ascending=False)

    return best_model, best_params, best_metrics, results


def main():
    tracks, pairs, divisions, _ = load_data()

    data = build_features(tracks, pairs)
    data = attach_labels(data, divisions)

    train = data[(data["truth_split"] == "train") & data["usable_supervised"]].copy()
    candidates = data[data["truth_split"] == "val"].copy()
    total_divisions = int((divisions["split"] == "val").sum())

    print(f"Training pairs: {len(train):,}")
    print(f"Validation candidate pairs: {len(candidates):,}")
    print(f"Validation divisions: {total_divisions:,}")

    model, params, metrics, results = grid_search(train, candidates, total_divisions)

    print("\n" + "=" * 65)
    print("CONFIGURATION COMPARISON")
    print("=" * 65)
    print(results.round(4).to_string(index=False))

    print("\nBEST HYPERPARAMETERS:")

    for name, value in params.items():
        print(f"{name}: {value}")

    print("\nBEST VALIDATION PERFORMANCE:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    baseline = results[(results["C"] == 1) & (results["gamma"] == "scale")]

    if not baseline.empty:
        baseline_top1 = baseline.iloc[0]["top_1"]
        improvement = metrics["top_1"] - baseline_top1

        print(f"\nUntuned SVM top-1: {baseline_top1:.2%}")
        print(f"Tuned SVM top-1: {metrics['top_1']:.2%}")
        print(f"Improvement: {improvement * 100:+.2f} percentage points")

    MODELS.mkdir(parents=True, exist_ok=True)

    output = {"model": model, "features": FEATURES, "parameters": params, "validation_metrics": metrics}

    joblib.dump(output, MODELS / "svm_tuned.joblib")

    print("\nSaved svm_tuned.joblib")


if __name__ == "__main__":
    main()