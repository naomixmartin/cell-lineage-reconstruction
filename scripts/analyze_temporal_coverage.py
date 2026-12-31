import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPORAL = ROOT / "data/processed/temporal"
OUTPUT = ROOT / "results/figures/temporal_coverage"
OUTPUT.mkdir(parents=True, exist_ok=True)

EXAMPLES_PER_CATEGORY = 3
RANDOM_SEED = 42

KEYS = ["colony", "mother_id"]
ROLES = ["mother", "daughter_1", "daughter_2"]
COLORS = {"mother": "cyan", "daughter_1": "lime", "daughter_2": "magenta"}
LABEL_NAMES = {1: "correct", 0: "incorrect", -1: "unknown"}

candidates = pd.read_csv(TEMPORAL / "temporal_candidates.csv")
masks = pd.read_csv(TEMPORAL / "temporal_mask_index.csv")
frames = pd.read_csv(TEMPORAL / "temporal_frame_index.csv")

mask_lookup = masks.set_index(KEYS + ["track_id", "frame"], verify_integrity=True)
frame_lookup = frames.set_index(KEYS + ["frame"], verify_integrity=True)


def attach_endpoint_qc(candidates):
    result = candidates.copy()

    for role in ROLES:
        columns = KEYS + [f"{role}_frame"]

        if role != "mother":
            columns.append(f"{role}_id")

        endpoints = candidates[columns].copy()
        endpoints["track_id"] = candidates[f"{role}_id"]
        endpoints["frame"] = candidates[f"{role}_frame"]

        lookup = endpoints.merge(
            masks[KEYS + ["track_id", "frame", "status"]],
            on=KEYS + ["track_id", "frame"],
            how="left",
            validate="many_to_one"
        )

        result[f"{role}_status"] = lookup["status"].fillna("missing_observation").to_numpy()

    status_columns = [f"{role}_status" for role in ROLES]
    statuses = result[status_columns]

    outside = statuses.eq("centroid_outside_crop").any(axis=1)
    partial = statuses.eq("touches_crop_edge").any(axis=1)
    other = ~statuses.isin(["ok", "touches_crop_edge", "centroid_outside_crop"]).all(axis=1)

    result["coverage"] = np.select(
        [outside, other, partial],
        ["outside_crop", "other_qc_issue", "partially_visible"],
        default="fully_visible"
    )

    return result


def report_coverage(data):
    print("\n" + "=" * 80)
    print("ASSOCIATION-LEVEL ENDPOINT COVERAGE")
    print("=" * 80)

    counts = pd.crosstab([data["split"], data["label"]], data["coverage"])
    percentages = counts.div(counts.sum(axis=1), axis=0) * 100

    print("\nCounts:")
    print(counts.to_string())

    print("\nPercentages:")
    print(percentages.round(2).to_string())

    print("\nCoverage across all splits:")
    print(pd.crosstab(data["label"], data["coverage"]).to_string())

    print("\nCoverage percentages across all splits:")
    print(pd.crosstab(data["label"], data["coverage"], normalize="index").mul(100).round(2).to_string())

    print("\nEndpoint QC by association label:")

    for role in ROLES:
        print(f"\n{role.upper()}")
        table = pd.crosstab(data["label"], data[f"{role}_status"], normalize="index")
        print(table.mul(100).round(2).to_string())


def plot_association(row):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    panels = []

    for role in ROLES:
        track_id = int(row[f"{role}_id"])
        frame = int(row[f"{role}_frame"])

        frame_key = (row["colony"], row["mother_id"], frame)
        mask_key = (row["colony"], row["mother_id"], track_id, frame)

        frame_row = frame_lookup.loc[frame_key]

        with np.load(ROOT / frame_row["cache_path"]) as data:
            fluorescence = data["fluorescence"]
            origin_y, origin_x = data["origin_yx"]
            valid = data["valid"]
            cached_masks = data["masks"]
            label_ids = data["label_ids"]

        target_mask = None
        centroid = None
        status = "missing_observation"

        if mask_key in mask_lookup.index:
            observation = mask_lookup.loc[mask_key]
            status = observation["status"]

            cy = observation["centroid_y"] - origin_y
            cx = observation["centroid_x"] - origin_x
            centroid = (cx, cy)

            indices = np.flatnonzero(label_ids == observation["label_id"])

            if len(indices) == 1:
                target_mask = cached_masks[indices[0]]

        panels.append({
            "role": role,
            "track_id": track_id,
            "frame": frame,
            "fluorescence": fluorescence,
            "valid": valid,
            "mask": target_mask,
            "centroid": centroid,
            "status": status
        })

    x_min, x_max = -10, 266
    y_min, y_max = -10, 266

    for panel in panels:
        if panel["centroid"] is not None:
            cx, cy = panel["centroid"]
            x_min = min(x_min, cx - 15)
            x_max = max(x_max, cx + 15)
            y_min = min(y_min, cy - 15)
            y_max = max(y_max, cy + 15)

    for ax, panel in zip(axes, panels):
        role = panel["role"]
        color = COLORS[role]
        fluorescence = panel["fluorescence"]
        valid = panel["valid"]

        pixels = fluorescence[valid]

        if pixels.size == 0:
            pixels = fluorescence.ravel()

        vmin, vmax = np.percentile(pixels, [1, 99])

        ax.set_facecolor("#292929")
        ax.imshow(fluorescence, cmap="gray", vmin=vmin, vmax=max(vmax, vmin + 1))

        ax.add_patch(Rectangle(
            (-0.5, -0.5), 256, 256,
            fill=False, edgecolor="yellow", linewidth=1.5, linestyle="--"
        ))

        if panel["mask"] is not None and panel["mask"].any():
            ax.contour(panel["mask"], levels=[0.5], colors=[color], linewidths=1.5)

        if panel["centroid"] is not None:
            cx, cy = panel["centroid"]
            ax.scatter(cx, cy, marker="+", color=color, s=130, linewidths=2)

            dx = cx - 127.5
            dy = cy - 127.5
            distance = np.hypot(dx, dy) * 0.271

            ax.set_xlabel(f"Distance from crop center: {distance:.1f} µm")
        else:
            ax.set_xlabel("Centroid unavailable")

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_max, y_min)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

        ax.set_title(
            f"{role.replace('_', ' ').title()} {panel['track_id']}\n"
            f"Frame {panel['frame']} | {panel['status']}",
            fontsize=10
        )

    label = LABEL_NAMES[int(row["label"])]

    fig.suptitle(
        f"{row['colony']} | Mother {row['mother_id']} | "
        f"{label.upper()} | {row['coverage']}\n"
        f"SVM score: {row['svm_rbf_score']:.3f}",
        fontsize=13
    )

    fig.tight_layout()

    filename = (
        f"{label}_{row['coverage']}_{row['colony']}_"
        f"m{row['mother_id']}_d{row['daughter_1_id']}_"
        f"d{row['daughter_2_id']}.png"
    )

    fig.savefig(OUTPUT / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_examples(data):
    print("\n" + "=" * 80)
    print("GENERATING COVERAGE EXAMPLES")
    print("=" * 80)

    training = data[data["split"] == "train"]

    for label in [1, 0]:
        for category in ["outside_crop", "partially_visible", "fully_visible"]:
            subset = training[
                (training["label"] == label) &
                (training["coverage"] == category)
            ]

            subset = subset.sample(frac=1, random_state=RANDOM_SEED)
            subset = subset.drop_duplicates(KEYS)
            examples = subset.head(EXAMPLES_PER_CATEGORY)

            print(f"{LABEL_NAMES[label]} | {category}: {len(examples)} examples")

            for _, row in examples.iterrows():
                plot_association(row)

    print(f"\nFigures saved to {OUTPUT}")


def main():
    data = attach_endpoint_qc(candidates)

    report_coverage(data)
    generate_examples(data)

    output_path = TEMPORAL / "temporal_candidate_coverage.csv"
    data.to_csv(output_path, index=False)

    print(f"\nCoverage index saved to {output_path}")


if __name__ == "__main__":
    main()