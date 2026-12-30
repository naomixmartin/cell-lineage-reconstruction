from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from inspect_microscopy import BASE, COLONIES, open_group, verify_axes, load_tracking, map_coordinates
from train_association import attach_labels

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
CACHE = ROOT / "data/cache/temporal_mip_seg_v1"
FIGURES = ROOT / "results/figures/temporal"

PREVIEW_MOTHERS = {"small": 7205, "medium": 7126}
PREVIEW_EXAMPLES_PER_COLONY = 5
PREVIEW_SIZES = [160, 192, 256]

CROP_SIZE = 192
CACHE_SIZE = max(PREVIEW_SIZES)
CONTEXT_FRAMES = 2
CHANNEL = 0
SEED = 42
MAX_RETRIES = 3
LABEL_NEAR_PIXELS = 8
FRAMES_PER_FIGURE = 8

KEYS = ["colony", "mother_id", "daughter_1_id", "daughter_2_id"]
ROLES = ["mother", "daughter_1", "daughter_2"]
COLORS = {"mother": "cyan", "daughter_1": "lime", "daughter_2": "magenta"}
RGB_COLORS = {"mother": (0, 1, 1), "daughter_1": (0, 1, 0), "daughter_2": (1, 0, 1)}


def load_candidates():
    pairs = pd.read_csv(PROCESSED / "scored_daughter_pairs.csv", usecols=KEYS + ["svm_rbf_score"])
    tracks = pd.read_csv(PROCESSED / "tracks.csv")
    divisions = pd.read_csv(PROCESSED / "divisions.csv")

    if pairs.duplicated(KEYS).any():
        raise ValueError("Duplicate candidate pairs.")

    if tracks.duplicated(["colony", "original_id"]).any():
        raise ValueError("Duplicate track IDs.")

    if (pairs["daughter_1_id"] > pairs["daughter_2_id"]).any():
        raise ValueError("Unexpected candidate daughter ordering.")

    data = pairs.copy()

    for role, column in zip(["m", "d1", "d2"], KEYS[1:]):
        lookup = tracks[["colony", "original_id", "curated_id", "split"]].rename(columns={"original_id": column, "curated_id": f"{role}_curated_id", "split": f"{role}_split"})
        data = data.merge(lookup, on=["colony", column], how="left", validate="many_to_one")

    data = attach_labels(data, divisions)
    train = data.loc[data["usable_supervised"] & data["truth_split"].eq("train")].copy()

    counts = train["label"].value_counts().to_dict()

    print(f"Candidate pairs: {len(pairs):,}")
    print(f"Positive training pairs: {counts.get(1, 0):,}")
    print(f"Negative training pairs: {counts.get(0, 0):,}")

    if counts != {0: 6459, 1: 765}:
        raise ValueError("Training labels differ from the classical baseline.")

    return tracks, train


def select_previews(train, colony, count):
    local = train.loc[train["colony"].eq(colony)]

    positive_ids = set(local.loc[local["label"].eq(1), "mother_id"])
    negative_ids = set(local.loc[local["label"].eq(0), "mother_id"])
    eligible = sorted(positive_ids & negative_ids)

    preferred = PREVIEW_MOTHERS[colony]
    selected = [preferred] if preferred in eligible else []

    if preferred not in eligible:
        print(f"Reference mother {preferred} lacks a usable positive/negative pair.")

    remaining = [m for m in eligible if m not in selected]

    rng = np.random.default_rng(SEED)
    n = min(count - len(selected), len(remaining))
    selected += rng.choice(remaining, size=n, replace=False).tolist()

    if not selected:
        raise ValueError(f"No eligible preview mothers in {colony}.")

    output = []

    for mother in selected:
        group = local.loc[local["mother_id"].eq(mother)]

        for label in [1, 0]:
            pair = group.loc[group["label"].eq(label)].sort_values(["svm_rbf_score", "daughter_1_id", "daughter_2_id"], ascending=[False, True, True]).iloc[0]
            output.append(pair.to_dict())

    return output


def endpoint_table(tracks, raw_tracking, colony, pairs, source_shape, target_shape):
    track_index = tracks.loc[tracks["colony"].eq(colony)].set_index("original_id")
    raw_index = raw_tracking.set_index(["track_id", "index_sequence"])

    if not raw_index.index.is_unique:
        raise ValueError(f"{colony}: duplicate raw tracking rows.")

    result = {}

    for pair in pairs:
        for role in ROLES:
            track_id = int(pair[f"{role}_id"])
            kind = "end" if role == "mother" else "start"
            key = (role, track_id)

            if key in result:
                continue

            frame = int(track_index.loc[track_id, f"{kind}_index_sequence"])

            if (track_id, frame) not in raw_index.index:
                raise ValueError(f"Missing raw tracking row: {colony}, track {track_id}, frame {frame}")

            row = raw_index.loc[(track_id, frame)]

            coords = row[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(dtype=float)
            expected = track_index.loc[track_id, [f"{kind}_centroid_z", f"{kind}_centroid_y", f"{kind}_centroid_x"]].to_numpy(dtype=float)

            if not np.isfinite(coords).all() or not np.allclose(coords, expected, atol=1.0):
                raise ValueError(f"Centroid mismatch for {colony}, {role}, {track_id}: {coords} vs {expected}")

            mapped = np.rint(map_coordinates(coords, source_shape, target_shape)).astype(int)

            if not ((mapped >= 0) & (mapped < np.asarray(target_shape))).all():
                raise ValueError(f"Mapped centroid outside image: {colony}, {role}, {track_id}")

            if pd.isna(row["label_img"]) or int(row["label_img"]) <= 0:
                raise ValueError(f"Invalid segmentation label: {colony}, {role}, {track_id}")

            result[key] = {
                "track_id": track_id,
                "frame": frame,
                "label_id": int(row["label_img"]),
                "z": int(mapped[0]),
                "y": int(mapped[1]),
                "x": int(mapped[2])
            }

    return result


def window(center_y, center_x, size, height, width):
    y0 = center_y - size // 2
    x0 = center_x - size // 2
    y1 = y0 + size
    x1 = x0 + size

    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y1, height), min(x1, width)

    padding = ((sy0 - y0, y1 - sy1), (sx0 - x0, x1 - sx1))

    return (y0, x0), (sy0, sy1, sx0, sx1), padding


def read_remote(array, frame, channel, bounds):
    y0, y1, x0, x1 = bounds

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return np.asarray(array[frame, channel, :, y0:y1, x0:x1])

        except Exception as exc:
            if attempt == MAX_RETRIES:
                raise

            print(f"Read attempt {attempt}/{MAX_RETRIES} failed: {exc}")
            time.sleep(2 ** attempt)


def frame_path(colony, mother_id, center, frame):
    y, x = center
    return CACHE / colony / f"mother_{mother_id}_y{y}_x{x}_s{CACHE_SIZE}" / f"frame_{frame:04d}.npz"


def cache_frame(raw, seg, colony, mother_id, center, frame):
    path = frame_path(colony, mother_id, center, frame)

    if path.exists():
        return path

    origin, bounds, pad = window(*center, CACHE_SIZE, *raw.shape[-2:])

    fluorescence = read_remote(raw, frame, CHANNEL, bounds).max(axis=0)
    segmentation = read_remote(seg, frame, 0, bounds)

    if not np.issubdtype(segmentation.dtype, np.integer):
        raise ValueError("Expected integer segmentation labels.")

    valid = np.pad(np.ones(fluorescence.shape, dtype=bool), pad, constant_values=False)
    fluorescence = np.pad(fluorescence, pad, mode="constant", constant_values=np.median(fluorescence))
    segmentation = np.pad(segmentation, ((0, 0), *pad), mode="constant", constant_values=0)

    if fluorescence.shape != (CACHE_SIZE, CACHE_SIZE):
        raise ValueError("Incorrect fluorescence crop shape.")

    if segmentation.shape != (seg.shape[-3], CACHE_SIZE, CACHE_SIZE):
        raise ValueError("Incorrect segmentation crop shape.")

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".tmp")

    with tmp.open("wb") as handle:
        np.savez_compressed(handle, fluorescence=fluorescence, segmentation=segmentation, valid=valid, origin_yx=np.asarray(origin), frame=frame)

    tmp.replace(path)

    return path


def center_crop(array, size):
    start = (CACHE_SIZE - size) // 2
    return array[..., start:start + size, start:start + size]


def frame_arrays(path, size):
    with np.load(path, allow_pickle=False) as cached:
        fluorescence = center_crop(cached["fluorescence"], size)
        segmentation = center_crop(cached["segmentation"], size)
        valid = center_crop(cached["valid"], size)
        origin = cached["origin_yx"] + (CACHE_SIZE - size) // 2

    if fluorescence.shape != (size, size) or segmentation.shape[-2:] != fluorescence.shape or valid.shape != fluorescence.shape:
        raise ValueError(f"Invalid cached image shape: {path}")

    return fluorescence, segmentation, valid, origin


def pair_endpoints(pair, endpoints):
    return {role: endpoints[(role, int(pair[f"{role}_id"]))] for role in ROLES}


def frames_for(points, n_frames):
    start = points["mother"]["frame"]
    end = max(points[role]["frame"] for role in ROLES[1:])

    if any(points[role]["frame"] < start for role in ROLES[1:]):
        raise ValueError("Daughter starts before mother termination.")

    if start < 0 or end >= n_frames:
        raise ValueError("Endpoint outside available frames.")

    return list(range(max(0, start - CONTEXT_FRAMES), min(n_frames, end + CONTEXT_FRAMES + 1)))


def endpoint_mask(segmentation, origin, point, valid):
    mask = np.any(segmentation == point["label_id"], axis=0) & valid

    y = point["y"] - origin[0]
    x = point["x"] - origin[1]
    z = point["z"]

    inside = 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and valid[y, x]

    voxel_match = bool(inside and 0 <= z < segmentation.shape[0] and segmentation[z, y, x] == point["label_id"])

    nearest = np.nan

    if mask.any():
        yy, xx = np.nonzero(mask)
        nearest = float(np.sqrt(np.min((yy - y) ** 2 + (xx - x) ** 2)))

    if not inside:
        status = "centroid_outside_crop"
    elif not mask.any():
        status = "label_missing"
    elif nearest > LABEL_NEAR_PIXELS:
        status = "label_far_from_centroid"
    elif voxel_match:
        status = "voxel_match"
    else:
        status = "label_near_centroid"

    touches_edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())

    return mask, status, nearest, voxel_match, touches_edge


def pair_qc(pair, points, paths, size):
    rows = []

    for role, point in points.items():
        _, segmentation, valid, origin = frame_arrays(paths[point["frame"]], size)

        mask, status, distance, voxel_match, touches_edge = endpoint_mask(segmentation, origin, point, valid)

        rows.append({
            **{k: pair[k] for k in KEYS},
            "association_label": pair["label"],
            "role": role,
            "track_id": point["track_id"],
            "frame": point["frame"],
            "segmentation_label": point["label_id"],
            "crop_size": size,
            "status": status,
            "mask_area_px": int(mask.sum()),
            "centroid_distance_px": distance,
            "centroid_voxel_match": voxel_match,
            "mask_touches_crop_edge": touches_edge,
            "padding_fraction": float(1 - valid.mean())
        })

    return rows


def draw_frame(ax, arrays, points, frame, limits, mode):
    fluorescence, segmentation, valid, origin = arrays

    foreground = np.any(segmentation > 0, axis=0) & valid

    if mode == "foreground":
        ax.imshow(foreground, cmap="gray", vmin=0, vmax=1, interpolation="nearest")

    elif mode == "targets":
        rgb = np.zeros((*fluorescence.shape, 3), dtype=np.float32)

        for role, point in points.items():
            if point["frame"] == frame:
                mask, *_ = endpoint_mask(segmentation, origin, point, valid)
                rgb[mask] = np.maximum(rgb[mask], RGB_COLORS[role])

        ax.imshow(rgb, interpolation="nearest")

    else:
        ax.imshow(fluorescence, cmap="gray", vmin=limits[0], vmax=limits[1], interpolation="nearest")

        if mode == "overlay":
            for role, point in points.items():
                if point["frame"] != frame:
                    continue

                mask, status, *_ = endpoint_mask(segmentation, origin, point, valid)

                if mask.any() and not mask.all():
                    ax.contour(mask, levels=[0.5], colors=[COLORS[role]], linewidths=0.9)

                y = point["y"] - origin[0]
                x = point["x"] - origin[1]

                if 0 <= y < fluorescence.shape[0] and 0 <= x < fluorescence.shape[1]:
                    ax.plot(x, y, "+", color=COLORS[role], markersize=5)

                    if status not in {"voxel_match", "label_near_centroid"}:
                        ax.text(x, y, " !", color="yellow", fontsize=10)

    ax.set_xlim(-0.5, fluorescence.shape[1] - 0.5)
    ax.set_ylim(fluorescence.shape[0] - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def limits_for(paths, frames):
    values = []

    for frame in frames:
        fluorescence, _, valid, _ = frame_arrays(paths[frame], CACHE_SIZE)
        values.append(fluorescence[valid])

    low, high = np.percentile(np.concatenate(values), [1, 99.5])

    return float(low), float(max(high, low + 1))


def plot_pair(pair, points, frames, paths, limits):
    name = f"{pair['colony']}_m{pair['mother_id']}_d{pair['daughter_1_id']}_{pair['daughter_2_id']}"
    association = "Correct association" if pair["label"] == 1 else "Incorrect association"

    title = f"{name} — {association}"
    legend = "Cyan: Mother | Green: Daughter 1 | Magenta: Daughter 2 | +: Centroid | !: QC warning"

    mother_frame = points["mother"]["frame"]

    modes = ["raw", "foreground", "overlay", "targets"]
    row_names = ["Lamin B1 MIP", "All nuclei", "Candidate overlay", "Target masks"]

    for page, offset in enumerate(range(0, len(frames), FRAMES_PER_FIGURE), 1):
        subset = frames[offset:offset + FRAMES_PER_FIGURE]

        fig, axes = plt.subplots(4, len(subset), figsize=(2.5 * len(subset) + 1, 10), squeeze=False)

        for col, frame in enumerate(subset):
            arrays = frame_arrays(paths[frame], CROP_SIZE)

            for row, mode in enumerate(modes):
                draw_frame(axes[row, col], arrays, points, frame, limits, mode)

                if col == 0:
                    axes[row, col].set_ylabel(row_names[row])

            axes[0, col].set_title(f"Frame {frame}\n{5 * (frame - mother_frame):+d} min")

        fig.suptitle(f"{title}\n{legend}", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(FIGURES / f"{name}_sequence_{page}.png", dpi=160)
        plt.close(fig)

    endpoint_frames = sorted(set(point["frame"] for point in points.values()))

    fig, axes = plt.subplots(len(endpoint_frames), len(PREVIEW_SIZES), figsize=(10, 3.2 * len(endpoint_frames)), squeeze=False)

    for row, frame in enumerate(endpoint_frames):
        for col, size in enumerate(PREVIEW_SIZES):
            arrays = frame_arrays(paths[frame], size)

            draw_frame(axes[row, col], arrays, points, frame, limits, "overlay")

            if row == 0:
                axes[row, col].set_title(f"{size} × {size} px")

            if col == 0:
                axes[row, col].set_ylabel(f"Frame {frame}")

    fig.suptitle(f"{title}\n{legend}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / f"{name}_crop_sizes.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples-per-colony", type=int, default=PREVIEW_EXAMPLES_PER_COLONY)
    args = parser.parse_args()

    if args.examples_per_colony < 1:
        parser.error("--examples-per-colony must be >= 1")

    CACHE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("TEMPORAL LAMIN B1 IMAGE PREPARATION")
    print("=" * 65)
    print("Mode: Preview only")
    print(f"Examples per colony: {args.examples_per_colony}")
    print(f"Crop sizes: {PREVIEW_SIZES}")
    print(f"Default crop size: {CROP_SIZE}")
    print(f"Context frames: {CONTEXT_FRAMES}")
    print("Fluorescence: Maximum-intensity projection")
    print("Segmentation: Level 1 integer labels")

    tracks, train = load_candidates()

    qc_rows = []
    index_rows = []

    for colony, prefix in COLONIES.items():
        print("\n" + "=" * 65)
        print(f"COLONY: {colony.upper()}")
        print("=" * 65)

        pairs = select_previews(train, colony, args.examples_per_colony)

        raw_group = open_group(f"{BASE}/{prefix}/raw.ome.zarr")
        seg_group = open_group(f"{BASE}/{prefix}/seg.ome.zarr")

        verify_axes(raw_group)
        verify_axes(seg_group)

        raw = raw_group["0"]
        seg0 = seg_group["0"]
        seg1 = seg_group["1"]

        if raw.shape[-3:] != seg1.shape[-3:] or raw.shape[0] != seg1.shape[0]:
            raise ValueError(f"{colony}: raw and segmentation shapes do not match.")

        print(f"Raw shape: {raw.shape}")
        print(f"Segmentation level 0: {seg0.shape}")
        print(f"Segmentation level 1: {seg1.shape}")
        print(f"Segmentation dtype: {seg1.dtype}")

        raw_tracking = load_tracking(prefix)
        endpoints = endpoint_table(tracks, raw_tracking, colony, pairs, seg0.shape[-3:], raw.shape[-3:])

        for mother_id in dict.fromkeys(int(pair["mother_id"]) for pair in pairs):
            hypotheses = [pair for pair in pairs if int(pair["mother_id"]) == mother_id]

            mother = endpoints[("mother", mother_id)]
            center = (mother["y"], mother["x"])

            point_sets = [pair_endpoints(pair, endpoints) for pair in hypotheses]
            sequences = [frames_for(points, raw.shape[0]) for points in point_sets]

            all_frames = sorted(set(frame for sequence in sequences for frame in sequence))

            print(f"\nMother: {mother_id}")
            print(f"Center YX: {center}")
            print(f"Frames: {all_frames[0]}–{all_frames[-1]}")
            print(f"Total unique frames: {len(all_frames)}")

            paths = {}

            progress = tqdm(all_frames, desc=f"{colony} mother {mother_id}", unit="frame")

            for frame in progress:
                already_cached = frame_path(colony, mother_id, center, frame).exists()

                progress.set_postfix(frame=frame, source="cache" if already_cached else "remote")

                paths[frame] = cache_frame(raw, seg1, colony, mother_id, center, frame)

            limits = limits_for(paths, all_frames)

            for pair, points, frames in zip(hypotheses, point_sets, sequences):
                association = "Correct" if pair["label"] == 1 else "Incorrect"

                print(f"  {association}: daughters {pair['daughter_1_id']}, {pair['daughter_2_id']}")
                print(f"  Frames: {frames[0]}–{frames[-1]}")

                for size in PREVIEW_SIZES:
                    qc_rows.extend(pair_qc(pair, points, paths, size))

                plot_pair(pair, points, frames, paths, limits)

                for frame in frames:
                    row = {
                        **{k: pair[k] for k in KEYS},
                        "label": pair["label"],
                        "split": "train",
                        "frame": frame,
                        "cache_path": str(paths[frame].relative_to(ROOT)),
                        "center_y": center[0],
                        "center_x": center[1],
                        "cache_size": CACHE_SIZE
                    }

                    for role, point in points.items():
                        row.update({f"{role}_{key}": point[key] for key in ["frame", "label_id", "z", "y", "x"]})

                    index_rows.append(row)

            pd.DataFrame(qc_rows).to_csv(FIGURES / "preview_mask_qc.csv", index=False)
            pd.DataFrame(index_rows).to_csv(FIGURES / "preview_candidate_index.csv", index=False)

    qc = pd.DataFrame(qc_rows)

    print("\n" + "=" * 65)
    print("MASK COVERAGE AND ALIGNMENT")
    print("=" * 65)

    print(pd.crosstab([qc["crop_size"], qc["role"]], qc["status"]).to_string())

    print("\nEndpoint masks touching crop boundaries:")
    print(qc.groupby("crop_size")["mask_touches_crop_edge"].sum().to_string())

    used_paths = {row["cache_path"] for row in index_rows}
    size_mb = sum((ROOT / path).stat().st_size for path in used_paths) / 1e6

    print(f"\nUnique cached frames: {len(used_paths)}")
    print(f"Cache size: {size_mb:.2f} MB")
    print(f"Cache directory: {CACHE}")
    print(f"Figures and QC results: {FIGURES}")


if __name__ == "__main__":
    main()