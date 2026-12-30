from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import fsspec
import zarr

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/tracking"
PROCESSED = ROOT / "data/processed"

BASE = "https://allencell.s3.amazonaws.com/aics/nuc-morph-dataset/hipsc_fov_nuclei_timelapse_dataset/"
BASE += "hipsc_fov_nuclei_timelapse_data_used_for_analysis/baseline_colonies_fov_timelapse_dataset"

COLONIES = {"small": "20200323_09_small", "medium": "20200323_06_medium"}
MARGIN = 60


def open_group(url):
    if int(zarr.__version__.split(".")[0]) >= 3:
        from zarr.storage import FsspecStore
        store = FsspecStore.from_url(url, read_only=True)
    else:
        store = fsspec.get_mapper(url)

    return zarr.open_group(store=store, mode="r")


def inspect_metadata(group, name):
    attrs = dict(group.attrs)

    print(f"\n{name} METADATA:")
    print(json.dumps(attrs, indent=2))

    print(f"\n{name} ARRAYS:")

    for key, array in group.arrays():
        print(f"Level {key}: shape={array.shape}, chunks={array.chunks}, dtype={array.dtype}")


def verify_axes(group):
    metadata = group.attrs.get("multiscales", [])

    if not metadata:
        raise ValueError("Missing OME-Zarr multiscale metadata.")

    axes = metadata[0]["axes"]
    names = [axis["name"] if isinstance(axis, dict) else axis for axis in axes]

    if names != ["t", "c", "z", "y", "x"]:
        raise ValueError(f"Unexpected axis order: {names}")

    print("Verified axis order:", names)


def load_tracking(prefix):
    columns = ["track_id", "index_sequence", "centroid_x", "centroid_y", "centroid_z", "label_img", "roi", "scale_micron"]

    tracking = pd.read_csv(RAW / f"{prefix}_morflowgenesis_output.csv", usecols=columns)

    return tracking.sort_values(["track_id", "index_sequence"])


def select_division(tracking, divisions, colony):
    eligible = divisions[
        (divisions["colony"] == colony) &
        (divisions["split"] == "train") &
        divisions["controlled"] &
        divisions["gap_1"].between(4, 12) &
        divisions["gap_2"].between(4, 12)
    ].copy()

    if eligible.empty:
        raise ValueError(f"{colony}: no suitable preview divisions.")

    endpoints = tracking.groupby("track_id").tail(1).set_index("track_id")
    x_center = tracking["centroid_x"].median()
    y_center = tracking["centroid_y"].median()

    eligible["x"] = eligible["mother_original"].map(endpoints["centroid_x"])
    eligible["y"] = eligible["mother_original"].map(endpoints["centroid_y"])
    eligible["center_distance"] = np.hypot(eligible["x"] - x_center, eligible["y"] - y_center)

    return eligible.sort_values("center_distance").iloc[0]


def get_endpoints(tracking, division):
    mother = tracking[tracking["track_id"] == division["mother_original"]].iloc[-1]
    d1 = tracking[tracking["track_id"] == division["daughter_1_original"]].iloc[0]
    d2 = tracking[tracking["track_id"] == division["daughter_2_original"]].iloc[0]

    return pd.DataFrame([mother, d1, d2], index=["mother", "daughter_1", "daughter_2"])


def map_coordinates(coords, source_shape, target_shape):
    source_shape = np.asarray(source_shape, dtype=float)
    target_shape = np.asarray(target_shape, dtype=float)

    ratio = target_shape / source_shape

    return (coords + 0.5) * ratio - 0.5


def check_label(array, row, coords):
    t = int(row["index_sequence"])
    z, y, x = np.round(coords).astype(int)

    if not (0 <= t < array.shape[0]):
        return False

    if not all(0 <= v < n for v, n in zip([z, y, x], array.shape[-3:])):
        print("Centroid outside image boundaries.")
        return False

    expected = int(row["label_img"])
    observed = int(array[t, 0, z, y, x])

    print(f"Frame={t}, coordinate={(z, y, x)}, expected label={expected}, observed label={observed}")

    return observed == expected


def inspect_alignment(seg0, seg1, endpoints):
    print("\nCENTROID AND LABEL ALIGNMENT:")

    matches0, matches1 = [], []

    for role, row in endpoints.iterrows():
        coords = row[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(dtype=float)

        print(f"\n{role.upper()} — segmentation level 0:")
        matches0.append(check_label(seg0, row, coords))

        mapped = map_coordinates(coords, seg0.shape[-3:], seg1.shape[-3:])

        print(f"{role.upper()} — mapped to segmentation level 1:")
        matches1.append(check_label(seg1, row, mapped))

    print(f"\nLevel 0 centroid label matches: {sum(matches0)}/{len(matches0)}")
    print(f"Mapped level 1 centroid label matches: {sum(matches1)}/{len(matches1)}")

    return all(matches0) and all(matches1)


def display_limits(images):
    values = np.concatenate([im.ravel() for im in images])
    low, high = np.percentile(values, [1, 99.5])

    if high <= low:
        high = low + 1

    return low, high


def preview_division(raw, seg1, seg0, endpoints, colony):
    if raw.shape[-3:] != seg1.shape[-3:]:
        raise ValueError("Raw level 0 and segmentation level 1 have different spatial shapes.")

    coords = endpoints[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(dtype=float)
    mapped = map_coordinates(coords, seg0.shape[-3:], raw.shape[-3:])

    z = int(round(mapped[:, 0].mean()))
    z = np.clip(z, 0, raw.shape[-3] - 1)

    y0 = max(0, int(np.floor(mapped[:, 1].min())) - MARGIN)
    y1 = min(raw.shape[-2], int(np.ceil(mapped[:, 1].max())) + MARGIN)

    x0 = max(0, int(np.floor(mapped[:, 2].min())) - MARGIN)
    x1 = min(raw.shape[-1], int(np.ceil(mapped[:, 2].max())) + MARGIN)

    mother_id = int(endpoints.loc["mother", "track_id"])
    mother_end = int(endpoints.loc["mother", "index_sequence"])
    daughters_start = int(endpoints.loc[["daughter_1", "daughter_2"], "index_sequence"].max())
    midpoint = (mother_end + daughters_start) // 2

    frames = sorted(set([max(0, mother_end - 2), mother_end, midpoint, daughters_start]))

    if max(frames) >= min(raw.shape[0], seg1.shape[0]):
        raise ValueError("Preview frame exceeds available image timepoints.")

    fluorescence, brightfield, fluorescence_slices, segmentations = [], [], [], []

    for t in frames:
        print(f"Loading {colony} frame {t}, ROI=({y0}:{y1}, {x0}:{x1})")

        fl_stack = np.asarray(raw[t, 0, :, y0:y1, x0:x1])
        bf_slice = np.asarray(raw[t, 1, z, y0:y1, x0:x1])
        seg_slice = np.asarray(seg1[t, 0, z, y0:y1, x0:x1])

        fluorescence.append(fl_stack.max(axis=0))
        fluorescence_slices.append(fl_stack[z])
        brightfield.append(bf_slice)
        segmentations.append(seg_slice)

        print(f"  Fluorescence intensity range: {fl_stack.min()}–{fl_stack.max()}")
        print(f"  Bright-field intensity range: {bf_slice.min()}–{bf_slice.max()}")

    fl_min, fl_max = display_limits(fluorescence)
    bf_min, bf_max = display_limits(brightfield)
    sl_min, sl_max = display_limits(fluorescence_slices)

    fig, axes = plt.subplots(3, len(frames), figsize=(3.5 * len(frames), 10), squeeze=False)

    for i, t in enumerate(frames):
        axes[0, i].imshow(fluorescence[i], cmap="gray", vmin=fl_min, vmax=fl_max)
        axes[1, i].imshow(brightfield[i], cmap="gray", vmin=bf_min, vmax=bf_max)
        axes[2, i].imshow(fluorescence_slices[i], cmap="gray", vmin=sl_min, vmax=sl_max)

        foreground = segmentations[i] > 0

        if foreground.any() and not foreground.all():
            axes[2, i].contour(foreground, levels=[0.5], colors=["cyan"], linewidths=0.5)

        axes[0, i].set_title(f"Frame {t} ({(t - mother_end) * 5:+d} min)")

        for row in range(3):
            axes[row, i].axis("off")

    row_labels = ["Lamin B1\nMaximum projection", "Bright-field\nZ slice", "Lamin B1\nSegmentation overlay"]

    for row, label in enumerate(row_labels):
        axes[row, 0].text(-0.12, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, ha="center", va="center", fontsize=11)

    fig.suptitle(f"{colony.capitalize()} colony — Mother {mother_id}")
    fig.tight_layout(rect=[0.05, 0, 1, 0.96])

    output_dir = ROOT / "results/figures/microscopy"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{colony}_mother_{mother_id}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Saved {output_path}")


def inspect_colony(colony, prefix, divisions):
    print("\n" + "=" * 70)
    print(f"COLONY: {colony.upper()}")
    print("=" * 70)

    raw_group = open_group(f"{BASE}/{prefix}/raw.ome.zarr")
    seg_group = open_group(f"{BASE}/{prefix}/seg.ome.zarr")

    inspect_metadata(raw_group, "RAW")
    inspect_metadata(seg_group, "SEGMENTATION")

    verify_axes(raw_group)
    verify_axes(seg_group)

    raw = raw_group["0"]
    seg0 = seg_group["0"]
    seg1 = seg_group["1"]

    print("\nSPATIAL SHAPES:")
    print("Raw level 0:", raw.shape[-3:])
    print("Segmentation level 0:", seg0.shape[-3:])
    print("Segmentation level 1:", seg1.shape[-3:])

    ratio = np.asarray(raw.shape[-3:]) / np.asarray(seg0.shape[-3:])
    print("Provisional segmentation-to-raw scale (ZYX):", ratio)

    tracking = load_tracking(prefix)
    division = select_division(tracking, divisions, colony)
    endpoints = get_endpoints(tracking, division)

    print("\nSELECTED DIVISION:")
    print(endpoints.to_string())

    aligned = inspect_alignment(seg0, seg1, endpoints)

    if not aligned:
        print("\nWARNING: Centroid alignment is not fully verified. Preview remains provisional.")

    preview_division(raw, seg1, seg0, endpoints, colony)


def main():
    divisions = pd.read_csv(PROCESSED / "divisions.csv")

    for colony, prefix in COLONIES.items():
        inspect_colony(colony, prefix, divisions)

    plt.show()


if __name__ == "__main__":
    main()