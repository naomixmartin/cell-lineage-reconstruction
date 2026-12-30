from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
MODELS = ROOT / "models"
SEED = 42
TOP_K = [1, 3, 5, 10]

KEYS = ["colony", "mother_id", "daughter_1_id", "daughter_2_id"]
MOTHER_KEYS = ["colony", "mother_id"]

FEATURES = [
    "distance_min", "distance_max", "distance_sum", "distance_difference",
    "sister_distance", "midpoint_distance", "time_gap_min", "time_gap_max",
    "daughter_start_gap", "mother_volume", "combined_volume_ratio",
    "daughter_volume_symmetry", "daughter_volume_ratio_min", "daughter_volume_ratio_max",
    "formation_gap_min", "formation_gap_max", "formation_gap_difference",
    "formation_count", "nebd_to_mother_end"
]


def load_data():
    tracks = pd.read_csv(DATA / "tracks.csv")
    pairs = pd.read_csv(DATA / "daughter_pairs.csv", usecols=KEYS)
    divisions = pd.read_csv(DATA / "divisions.csv")
    mothers = pd.read_csv(DATA / "candidate_mothers.csv")

    pairs = pairs.drop_duplicates(KEYS).reset_index(drop=True)

    return tracks, pairs, divisions, mothers


def build_features(tracks, pairs):
    data = pairs.copy()

    columns = [
        "colony", "original_id", "curated_id", "split", "start_index_sequence", "end_index_sequence",
        "start_centroid_x", "start_centroid_y", "end_centroid_x", "end_centroid_y",
        "start_volume", "end_volume", "start_formation", "end_breakdown"
    ]

    tracks = tracks[columns].copy()

    for role, id_column in [("m", "mother_id"), ("d1", "daughter_1_id"), ("d2", "daughter_2_id")]:
        lookup = tracks.rename(columns={c: f"{role}_{c}" for c in columns if c != "colony"})
        lookup = lookup.rename(columns={f"{role}_original_id": id_column})
        data = data.merge(lookup, on=["colony", id_column], how="left", validate="many_to_one")

    dx1 = data["d1_start_centroid_x"] - data["m_end_centroid_x"]
    dy1 = data["d1_start_centroid_y"] - data["m_end_centroid_y"]
    dx2 = data["d2_start_centroid_x"] - data["m_end_centroid_x"]
    dy2 = data["d2_start_centroid_y"] - data["m_end_centroid_y"]

    dist1 = np.hypot(dx1, dy1)
    dist2 = np.hypot(dx2, dy2)

    data["distance_min"] = np.minimum(dist1, dist2)
    data["distance_max"] = np.maximum(dist1, dist2)
    data["distance_sum"] = dist1 + dist2
    data["distance_difference"] = abs(dist1 - dist2)
    data["sister_distance"] = np.hypot(dx1 - dx2, dy1 - dy2)
    data["midpoint_distance"] = np.hypot((dx1 + dx2) / 2, (dy1 + dy2) / 2)

    gap1 = data["d1_start_index_sequence"] - data["m_end_index_sequence"]
    gap2 = data["d2_start_index_sequence"] - data["m_end_index_sequence"]

    data["time_gap_min"] = np.minimum(gap1, gap2)
    data["time_gap_max"] = np.maximum(gap1, gap2)
    data["daughter_start_gap"] = abs(gap1 - gap2)

    vm = data["m_end_volume"].replace(0, np.nan)
    v1 = data["d1_start_volume"]
    v2 = data["d2_start_volume"]

    data["mother_volume"] = vm
    data["combined_volume_ratio"] = (v1 + v2) / vm
    data["daughter_volume_symmetry"] = np.minimum(v1, v2) / np.maximum(v1, v2).replace(0, np.nan)
    data["daughter_volume_ratio_min"] = np.minimum(v1, v2) / vm
    data["daughter_volume_ratio_max"] = np.maximum(v1, v2) / vm

    breakdown = data["m_end_breakdown"].where(data["m_end_breakdown"] >= 0)
    formation1 = data["d1_start_formation"].where(data["d1_start_formation"] >= 0)
    formation2 = data["d2_start_formation"].where(data["d2_start_formation"] >= 0)

    event_gap1 = formation1 - breakdown
    event_gap2 = formation2 - breakdown

    data["formation_gap_min"] = np.fmin(event_gap1, event_gap2)
    data["formation_gap_max"] = np.fmax(event_gap1, event_gap2)
    data["formation_gap_difference"] = abs(event_gap1 - event_gap2)
    data["formation_count"] = formation1.notna().astype(int) + formation2.notna().astype(int)
    data["nebd_to_mother_end"] = data["m_end_index_sequence"] - breakdown

    data[FEATURES] = data[FEATURES].replace([np.inf, -np.inf], np.nan)

    return data


def attach_labels(data, divisions):
    columns = ["colony", "mother_original", "daughter_1_original", "daughter_2_original", "daughter_1_id", "daughter_2_id", "split"]
    truth = divisions[columns].copy()

    truth = truth.rename(columns={
        "mother_original": "mother_id",
        "daughter_1_id": "true_curated_d1",
        "daughter_2_id": "true_curated_d2",
        "split": "truth_split"
    })

    truth["true_d1"] = np.minimum(truth["daughter_1_original"], truth["daughter_2_original"])
    truth["true_d2"] = np.maximum(truth["daughter_1_original"], truth["daughter_2_original"])

    data = data.merge(truth, on=MOTHER_KEYS, how="left", validate="many_to_one")

    known_mother = data["truth_split"].notna()
    correct_pair = (data["daughter_1_id"] == data["true_d1"]) & (data["daughter_2_id"] == data["true_d2"])

    wrong_d1 = (
        data["d1_curated_id"].notna() &
        (data["d1_curated_id"] != data["true_curated_d1"]) &
        (data["d1_curated_id"] != data["true_curated_d2"])
    )

    wrong_d2 = (
        data["d2_curated_id"].notna() &
        (data["d2_curated_id"] != data["true_curated_d1"]) &
        (data["d2_curated_id"] != data["true_curated_d2"])
    )

    data["label"] = -1
    data.loc[known_mother & (wrong_d1 | wrong_d2), "label"] = 0
    data.loc[known_mother & correct_pair, "label"] = 1

    data["same_split"] = (
        (data["m_split"] == data["truth_split"]) &
        (data["d1_split"] == data["truth_split"]) &
        (data["d2_split"] == data["truth_split"])
    )

    data["usable_supervised"] = data["same_split"] & data["label"].isin([0, 1])

    return data


def report_labels(data):
    print("\n" + "=" * 65)
    print("SUPERVISED DATASET")
    print("=" * 65)

    print("\nAll candidate-pair labels:")
    print(data["label"].value_counts().sort_index().to_string())

    supervised = data[data["usable_supervised"]]

    print("\nUsable labels by split:")
    print(pd.crosstab(supervised["truth_split"], supervised["label"]).to_string())

    print("\nUsable labels by colony and split:")
    print(pd.crosstab([supervised["colony"], supervised["truth_split"]], supervised["label"]).to_string())


def build_sample_weights(train, hard_negative=False):
    weights = pd.Series(1.0, index=train.index)
    positive = train["label"] == 1
    negative = train["label"] == 0

    if hard_negative:
        negatives = train.loc[negative].copy()
        ranks = negatives.groupby(MOTHER_KEYS)["distance_sum"].rank(method="average", ascending=True)
        weights.loc[negative] = 1 + 2 / ranks.fillna(1)

    weights.loc[positive] *= len(train) / (2 * weights.loc[positive].sum())
    weights.loc[negative] *= len(train) / (2 * weights.loc[negative].sum())

    return weights.to_numpy()


def create_xgboost():
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1
    )


def train_models(data):
    train = data[(data["truth_split"] == "train") & data["usable_supervised"]].copy()

    x = train[FEATURES]
    y = train["label"]

    if y.nunique() != 2:
        raise ValueError("Training dataset must contain both positive and negative examples.")

    models = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
        ),
        "quadratic_logistic": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)
        ),
        "svm_rbf": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            SVC(kernel="rbf", C=0.1, gamma=0.1, class_weight="balanced", cache_size=512, random_state=SEED)
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=1,
                max_features="sqrt",
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1
            )
        ),
        "xgboost": create_xgboost(),
        "xgboost_hard_negative": create_xgboost()
    }

    for name, model in models.items():
        print(f"\nTraining {name} on {len(train):,} candidate pairs...")

        if name.startswith("xgboost"):
            weights = build_sample_weights(train, hard_negative=name == "xgboost_hard_negative")
            model.fit(x, y, sample_weight=weights)
        else:
            model.fit(x, y)

    return models


def score_candidates(data, models):
    data = data.copy()
    data["nearest_neighbor_score"] = -data["distance_sum"]

    for name, model in models.items():
        print(f"Scoring candidates with {name}...")

        if name == "svm_rbf":
            data[f"{name}_score"] = model.decision_function(data[FEATURES])
        else:
            data[f"{name}_score"] = model.predict_proba(data[FEATURES])[:, 1]

    return data


def rank_candidates(data, score_column):
    sort_columns = MOTHER_KEYS + [score_column, "daughter_1_id", "daughter_2_id"]
    ranked = data.sort_values(sort_columns, ascending=[True, True, False, True, True]).copy()
    ranked["rank"] = ranked.groupby(MOTHER_KEYS).cumcount() + 1

    return ranked


def evaluate(data, divisions, score_column, split):
    truth = divisions[divisions["split"] == split].copy()
    truth = truth.rename(columns={"mother_id": "mother_curated", "mother_original": "mother_id"})

    mother_keys = truth[MOTHER_KEYS]
    candidates = data.merge(mother_keys, on=MOTHER_KEYS, how="inner")
    ranked = rank_candidates(candidates, score_column)

    true_ranks = ranked.loc[ranked["label"] == 1, MOTHER_KEYS + ["rank", score_column]]
    true_ranks = true_ranks.rename(columns={"rank": "true_rank", score_column: "true_score"})

    best = ranked.drop_duplicates(MOTHER_KEYS, keep="first")

    best = best[KEYS + [score_column]].rename(columns={
        "daughter_1_id": "pred_d1",
        "daughter_2_id": "pred_d2",
        score_column: "best_score"
    })

    truth = truth.merge(true_ranks, on=MOTHER_KEYS, how="left", validate="one_to_one")
    truth = truth.merge(best, on=MOTHER_KEYS, how="left", validate="one_to_one")

    truth["retrievable"] = truth["true_rank"].notna()

    total = len(truth)
    recovered = int(truth["retrievable"].sum())

    metrics = {
        "candidate_recall": recovered / total,
        "mrr": (1 / truth["true_rank"]).fillna(0).mean()
    }

    print(f"\n{score_column.removesuffix('_score').upper()} — {split.upper()}")
    print(f"Candidate recall: {recovered}/{total} ({metrics['candidate_recall']:.2%})")

    for k in TOP_K:
        correct = int((truth["true_rank"] <= k).sum())
        metrics[f"top_{k}"] = correct / total
        conditional = correct / recovered if recovered else np.nan

        print(f"Top-{k}: {correct}/{total} ({metrics[f'top_{k}']:.2%}) | Conditional: {conditional:.2%}")

    print(f"Mean reciprocal rank: {metrics['mrr']:.4f}")

    print("\nTop-1 by colony:")

    for colony, group in truth.groupby("colony"):
        correct = int((group["true_rank"] == 1).sum())
        print(f"  {colony}: {correct}/{len(group)} ({correct / len(group):.2%})")

    return metrics, truth


def analyze_failures(results, mothers):
    print("\n" + "=" * 65)
    print("VALIDATION FAILURE ANALYSIS")
    print("=" * 65)

    detected = set(zip(mothers["colony"], mothers["original_id"]))

    results = results.copy()
    results["mother_detected"] = [(c, m) in detected for c, m in zip(results["colony"], results["mother_id"])]

    missed_mothers = results[~results["mother_detected"]]
    missed_pairs = results[results["mother_detected"] & ~results["retrievable"]]
    ranking_errors = results[results["retrievable"] & (results["true_rank"] > 1)].copy()

    print(f"Missed mother detections: {len(missed_mothers)}")
    print(f"Missed daughter-pair retrievals: {len(missed_pairs)}")
    print(f"Incorrect pair rankings: {len(ranking_errors)}")
    print(f"Correct top-1 associations: {(results['true_rank'] == 1).sum()}")

    if not ranking_errors.empty:
        print("\nGround-truth rank among ranking failures:")
        print(ranking_errors["true_rank"].describe().round(2).to_string())

        print("\nRanking errors by colony:")
        print(ranking_errors.groupby("colony").size().to_string())

        print("\nRanking errors by fragmentation:")
        print(ranking_errors["unfragmented"].value_counts().to_string())

        ranking_errors["score_margin"] = ranking_errors["best_score"] - ranking_errors["true_score"]

        columns = ["colony", "mother_id", "daughter_1_original", "daughter_2_original", "pred_d1", "pred_d2", "true_rank", "score_margin"]

        print("\nTen worst ranking failures:")
        print(ranking_errors.nlargest(10, "true_rank")[columns].to_string(index=False))


def report_feature_importance(models):
    print("\n" + "=" * 65)
    print("FEATURE IMPORTANCE")
    print("=" * 65)

    pipeline = models["random_forest"]
    names = pipeline.named_steps["simpleimputer"].get_feature_names_out(FEATURES)
    importance = pipeline.named_steps["randomforestclassifier"].feature_importances_

    print("\nRandom forest:")
    print(pd.Series(importance, index=names).sort_values(ascending=False).round(4).to_string())

    for name in ["xgboost", "xgboost_hard_negative"]:
        importance = models[name].feature_importances_

        print(f"\n{name}:")
        print(pd.Series(importance, index=FEATURES).sort_values(ascending=False).round(4).to_string())


def main():
    tracks, pairs, divisions, mothers = load_data()

    print(f"Total candidate mothers: {len(mothers):,}")
    print(f"Total candidate pairs: {len(pairs):,}")

    data = build_features(tracks, pairs)
    data = attach_labels(data, divisions)

    report_labels(data)

    models = train_models(data)
    data = score_candidates(data, models)

    score_columns = ["nearest_neighbor_score"] + [f"{name}_score" for name in models]

    print("\n" + "=" * 65)
    print("VALIDATION RESULTS")
    print("=" * 65)

    validation_metrics = {}
    validation_details = {}

    for score in score_columns:
        metrics, details = evaluate(data, divisions, score, "val")
        validation_metrics[score] = metrics
        validation_details[score] = details

    summary = pd.DataFrame(validation_metrics).T

    print("\nVALIDATION COMPARISON:")
    print(summary.sort_values("top_1", ascending=False).round(4).to_string())

    best_score = max(validation_metrics, key=lambda s: (validation_metrics[s]["top_1"], validation_metrics[s]["mrr"]))

    print(f"\nSelected model: {best_score.removesuffix('_score')}")

    analyze_failures(validation_details[best_score], mothers)

    print("\n" + "=" * 65)
    print("HELD-OUT TEST RESULTS")
    print("=" * 65)

    test_metrics = {}

    for score in score_columns:
        metrics, _ = evaluate(data, divisions, score, "test")
        test_metrics[score] = metrics

    print("\nTEST COMPARISON:")
    print(pd.DataFrame(test_metrics).T.sort_values("top_1", ascending=False).round(4).to_string())

    report_feature_importance(models)

    MODELS.mkdir(parents=True, exist_ok=True)

    output = {
        "models": models,
        "features": FEATURES,
        "selected_score": best_score,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics
    }

    joblib.dump(output, MODELS / "association_models.joblib")
    data[KEYS + score_columns].to_csv(DATA / "scored_daughter_pairs.csv", index=False)

    print("\nSaved association_models.joblib")
    print("Saved scored_daughter_pairs.csv")


if __name__ == "__main__":
    main()