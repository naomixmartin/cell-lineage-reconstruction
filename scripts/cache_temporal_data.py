from pathlib import Path
from collections import defaultdict
import argparse
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

from inspect_microscopy import BASE, COLONIES, open_group, verify_axes, load_tracking, map_coordinates
from prepare_temporal_data import endpoint_table, read_remote, window, frame_path, frame_arrays
from train_association import attach_labels


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
CACHE = ROOT / "data/cache/temporal_256"
OUTPUT = PROCESSED / "temporal"

CROP_SIZE = 256
CONTEXT_FRAMES = 5
CHANNEL = 0
LABEL_NEAR_PIXELS = 8

KEYS = ["colony", "mother_id", "daughter_1_id", "daughter_2_id"]
MOTHER_KEYS = ["colony", "mother_id"]
ROLES = ["mother", "daughter_1", "daughter_2"]


def load_data():
    pairs = pd.read_csv(PROCESSED / "scored_daughter_pairs.csv")
    tracks = pd.read_csv(PROCESSED / "tracks.csv")
    divisions = pd.read_csv(PROCESSED / "divisions.csv")

    if pairs.duplicated(KEYS).any():
        raise ValueError("Duplicate candidate pairs.")

    if tracks.duplicated(["colony", "original_id"]).any():
        raise ValueError("Duplicate tracks.")

    for role, column in zip(["m", "d1", "d2"], KEYS[1:]):
        lookup = tracks[["colony", "original_id", "curated_id", "split"]].rename(columns={"original_id": column, "curated_id": f"{role}_curated_id", "split": f"{role}_split"})
        pairs = pairs.merge(lookup, on=["colony", column], how="left", validate="many_to_one")

    data = attach_labels(pairs, divisions)

    train = data[data["truth_split"].eq("train") & data["usable_supervised"]].copy()
    val = data[data["truth_split"].eq("val")].copy()
    test = data[data["truth_split"].eq("test")].copy()

    positives = int(train["label"].eq(1).sum())
    negatives = int(train["label"].eq(0).sum())

    if (positives, negatives) != (765, 6459):
        raise ValueError("Training labels differ from previous baseline.")

    print("\nDATASET")
    print(f"Training positives: {positives:,}")
    print(f"Training negatives: {negatives:,}")
    print(f"Validation candidates: {len(val):,}")
    print(f"Test candidates: {len(test):,}")

    selected = pd.concat([train, val, test], ignore_index=True)

    print(f"Total selected candidates: {len(selected):,}")
    print(f"Unique mothers: {len(selected[MOTHER_KEYS].drop_duplicates()):,}")

    return data, selected, tracks


def get_cache_path(colony, mother_id, center, frame):
    y, x = center

    return CACHE / colony / f"mother_{mother_id}_y{y}_x{x}" / f"frame_{frame:04d}.npz"


def tracking_point(raw_index, track_id, frame, source_shape, target_shape):
    key = (track_id, frame)

    if key not in raw_index.index:
        return None

    row = raw_index.loc[key]

    coords = row[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(dtype=float)

    if not np.isfinite(coords).all() or pd.isna(row["label_img"]):
        return None

    label = int(row["label_img"])

    if label <= 0:
        return None

    mapped = np.rint(map_coordinates(coords, source_shape, target_shape)).astype(int)

    return dict(track_id=track_id, frame=frame, label_id=label, z=int(mapped[0]), y=int(mapped[1]), x=int(mapped[2]))


def build_requests(colony, selected, all_pairs, tracks, tracking, source_shape, target_shape, n_frames):
    local = selected[selected["colony"].eq(colony)]
    all_local = all_pairs[all_pairs["colony"].eq(colony)]

    track_index = tracks[tracks["colony"].eq(colony)].set_index("original_id")
    raw_index = tracking.set_index(["track_id", "index_sequence"])

    if not raw_index.index.is_unique:
        raise ValueError("Duplicate raw tracking observations.")

    endpoints = endpoint_table(tracks, tracking, colony, local[KEYS].to_dict("records"), source_shape, target_shape)

    requests = defaultdict(list)
    candidate_rows = []

    for mother_id, group in tqdm(local.groupby("mother_id"), desc=f"Planning {colony}", unit="mother"):
        mother_id = int(mother_id)
        mother = endpoints[("mother", mother_id)]
        mother_end = mother["frame"]
        center = (mother["y"], mother["x"])

        # Use all originally generated candidates to determine the shared time window,
        # rather than using the known correct daughters.
        original_candidates = all_local[all_local["mother_id"].eq(mother_id)]

        original_daughters = set(original_candidates["daughter_1_id"]) | set(original_candidates["daughter_2_id"])

        latest_start = int(track_index.loc[list(original_daughters), "start_index_sequence"].max())

        first_frame = max(0, mother_end - CONTEXT_FRAMES)
        last_frame = min(n_frames - 1, latest_start + CONTEXT_FRAMES)

        points_by_frame = defaultdict(dict)

        # Mother observations before the segmentation gap.
        for frame in range(first_frame, mother_end + 1):
            point = tracking_point(raw_index, mother_id, frame, source_shape, target_shape)

            if point is not None:
                points_by_frame[frame][mother_id] = point

        if mother_id not in points_by_frame[mother_end]:
            raise ValueError(f"Missing mother endpoint: {colony}, {mother_id}")

        daughter_ids = set(group["daughter_1_id"]) | set(group["daughter_2_id"])

        # Candidate daughters and their first two subsequent observations.
        for daughter_id in daughter_ids:
            daughter_id = int(daughter_id)
            endpoint = endpoints.get(("daughter_1", daughter_id), endpoints.get(("daughter_2", daughter_id)))

            start = endpoint["frame"]

            if not mother_end <= start <= last_frame:
                raise ValueError(f"Invalid daughter start frame: {colony}, {daughter_id}")

            for frame in range(start, min(last_frame, start + CONTEXT_FRAMES) + 1):
                point = tracking_point(raw_index, daughter_id, frame, source_shape, target_shape)

                if point is not None:
                    points_by_frame[frame][daughter_id] = point

            if daughter_id not in points_by_frame[start]:
                raise ValueError(f"Missing daughter endpoint: {colony}, {daughter_id}")

        for frame in range(first_frame, last_frame + 1):
            requests[frame].append(dict(colony=colony, mother_id=mother_id, center=center, frame=frame, points=list(points_by_frame[frame].values())))

        for row in group.itertuples(index=False):
            d1 = endpoints[("daughter_1", int(row.daughter_1_id))]
            d2 = endpoints[("daughter_2", int(row.daughter_2_id))]

            candidate_rows.append(dict(
                colony=colony, mother_id=mother_id,
                daughter_1_id=int(row.daughter_1_id), daughter_2_id=int(row.daughter_2_id),
                label=int(row.label), split=row.truth_split,
                mother_frame=mother_end, daughter_1_frame=d1["frame"], daughter_2_frame=d2["frame"],
                first_frame=first_frame, last_frame=last_frame,
                sequence_length=last_frame - first_frame + 1,
                center_y=center[0], center_x=center[1],
                crop_size=CROP_SIZE, svm_rbf_score=row.svm_rbf_score
            ))

    return requests, candidate_rows


def valid_cache(path, request):
    if not path.exists():
        return False

    expected_labels = sorted({p["label_id"] for p in request["points"]})
    expected_origin = np.asarray(request["center"]) - CROP_SIZE // 2

    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                data["fluorescence"].shape == (CROP_SIZE, CROP_SIZE) and
                data["foreground"].shape == (CROP_SIZE, CROP_SIZE) and
                data["valid"].shape == (CROP_SIZE, CROP_SIZE) and
                data["masks"].shape == (len(expected_labels), CROP_SIZE, CROP_SIZE) and
                np.array_equal(data["origin_yx"], expected_origin) and
                np.array_equal(data["label_ids"], expected_labels) and
                int(data["frame"]) == request["frame"]
            )

    except (OSError, ValueError, KeyError, EOFError):
        return False


def save_cache(path, request, fluorescence, segmentation, valid, origin):
    label_ids = sorted({p["label_id"] for p in request["points"]})

    foreground = np.any(segmentation > 0, axis=0) & valid

    masks = np.zeros((len(label_ids), CROP_SIZE, CROP_SIZE), dtype=bool)

    for i, label_id in enumerate(label_ids):
        masks[i] = np.any(segmentation == label_id, axis=0) & valid

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle, fluorescence=fluorescence, foreground=foreground,
            masks=masks, label_ids=np.asarray(label_ids, dtype=np.int64),
            valid=valid, origin_yx=np.asarray(origin), frame=request["frame"]
        )

    temporary.replace(path)


def reuse_preview(request, path):
    preview = frame_path(request["colony"], request["mother_id"], request["center"], request["frame"])

    if not preview.exists():
        return False

    fluorescence, segmentation, valid, origin = frame_arrays(preview, CROP_SIZE)

    save_cache(path, request, fluorescence, segmentation, valid, origin)

    return True


def extract_crop(fluorescence, segmentation, request, path):
    origin, bounds, pad = window(*request["center"], CROP_SIZE, *fluorescence.shape)

    y0, y1, x0, x1 = bounds

    fl = fluorescence[y0:y1, x0:x1]
    seg = segmentation[:, y0:y1, x0:x1]

    if fl.size == 0:
        raise ValueError(f"Empty crop: {request}")

    valid = np.pad(np.ones(fl.shape, dtype=bool), pad, constant_values=False)

    fl = np.pad(fl, pad, mode="constant", constant_values=np.median(fl))
    seg = np.pad(seg, ((0, 0), *pad), mode="constant", constant_values=0)

    if fl.shape != (CROP_SIZE, CROP_SIZE):
        raise ValueError("Unexpected crop dimensions.")

    save_cache(path, request, fl, seg, valid, origin)


def inspect_masks(path, request):
    rows = []

    with np.load(path, allow_pickle=False) as data:
        valid = data["valid"]
        masks = data["masks"]
        origin = data["origin_yx"]
        label_lookup = {int(label): i for i, label in enumerate(data["label_ids"])}

        for point in request["points"]:
            mask_index = label_lookup[point["label_id"]]
            mask = masks[mask_index]

            y = point["y"] - origin[0]
            x = point["x"] - origin[1]

            inside = 0 <= y < CROP_SIZE and 0 <= x < CROP_SIZE and valid[y, x]

            distance = np.nan

            if mask.any():
                yy, xx = np.nonzero(mask)
                distance = float(np.sqrt(np.min((yy - y) ** 2 + (xx - x) ** 2)))

            touches_edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())

            if not inside:
                status = "centroid_outside_crop"
            elif not mask.any():
                status = "label_missing"
            elif distance > LABEL_NEAR_PIXELS:
                status = "label_far_from_centroid"
            elif touches_edge:
                status = "touches_crop_edge"
            else:
                status = "ok"

            rows.append(dict(
                colony=request["colony"], mother_id=request["mother_id"],
                track_id=point["track_id"], frame=request["frame"],
                label_id=point["label_id"], mask_index=mask_index,
                centroid_z=point["z"], centroid_y=point["y"], centroid_x=point["x"],
                mask_area_px=int(mask.sum()), centroid_distance_px=distance,
                touches_crop_edge=touches_edge,
                padding_fraction=float(1 - valid.mean()), status=status,
                cache_path=str(path.relative_to(ROOT))
            ))

    return rows


def process_colony(colony, prefix, selected, all_pairs, tracks, plan_only):
    print("\n" + "=" * 65)
    print(f"COLONY: {colony.upper()}")
    print("=" * 65)

    raw_group = open_group(f"{BASE}/{prefix}/raw.ome.zarr")
    seg_group = open_group(f"{BASE}/{prefix}/seg.ome.zarr")

    verify_axes(raw_group)
    verify_axes(seg_group)

    raw = raw_group["0"]
    seg0 = seg_group["0"]
    seg1 = seg_group["1"]

    if raw.shape[-3:] != seg1.shape[-3:] or raw.shape[0] != seg1.shape[0]:
        raise ValueError("Raw and segmentation shapes differ.")

    if not np.issubdtype(seg1.dtype, np.integer):
        raise ValueError("Expected integer segmentation labels.")

    print(f"Raw shape: {raw.shape}")
    print(f"Raw chunks: {raw.chunks}")
    print(f"Segmentation shape: {seg1.shape}")
    print(f"Segmentation chunks: {seg1.chunks}")
    print(f"Segmentation dtype: {seg1.dtype}")

    tracking = load_tracking(prefix)

    requests, candidates = build_requests(colony, selected, all_pairs, tracks, tracking, seg0.shape[-3:], raw.shape[-3:], raw.shape[0])

    total_crops = sum(len(items) for items in requests.values())
    total_masks = sum(len(item["points"]) for items in requests.values() for item in items)

    print(f"\nCandidate associations: {len(candidates):,}")
    print(f"Unique requested timepoints: {len(requests):,}")
    print(f"Unique temporal crops: {total_crops:,}")
    print(f"Requested track observations: {total_masks:,}")

    if candidates:
        lengths = pd.DataFrame(candidates)["sequence_length"]
        print(f"Sequence lengths: {lengths.min()}–{lengths.max()} frames")
        print(f"Median sequence length: {lengths.median():.1f} frames")

    payload_gb = total_crops * CROP_SIZE ** 2 * np.dtype(raw.dtype).itemsize / 1e9

    print(f"Uncompressed fluorescence payload: {payload_gb:.2f} GB")
    print("Segmentation masks will be stored as compressed binary arrays.")

    if plan_only:
        return [], [], candidates

    height, width = raw.shape[-2:]

    frame_rows = []
    mask_rows = []

    reused = 0
    downloaded = 0
    new_crops = 0

    start_time = time.time()

    progress = tqdm(sorted(requests), desc=f"Extracting {colony}", unit="frame")

    for frame in progress:
        missing = []
        frame_requests = requests[frame]

        for request in frame_requests:
            path = get_cache_path(colony, request["mother_id"], request["center"], frame)

            if valid_cache(path, request):
                reused += 1

            elif reuse_preview(request, path):
                reused += 1

            else:
                missing.append((request, path))

        if missing:
            # Download each complete timepoint only once.
            fluorescence = read_remote(raw, frame, CHANNEL, (0, height, 0, width)).max(axis=0)

            segmentation = read_remote(seg1, frame, 0, (0, height, 0, width))

            downloaded += 1

            # Extract every requested mother ROI from these shared arrays.
            for request, path in missing:
                extract_crop(fluorescence, segmentation, request, path)
                new_crops += 1

            del fluorescence, segmentation

        for request in frame_requests:
            path = get_cache_path(colony, request["mother_id"], request["center"], frame)

            frame_rows.append(dict(
                colony=colony, mother_id=request["mother_id"], frame=frame,
                center_y=request["center"][0], center_x=request["center"][1],
                crop_size=CROP_SIZE, cache_path=str(path.relative_to(ROOT))
            ))

            mask_rows.extend(inspect_masks(path, request))

        progress.set_postfix(frame=frame, crops=new_crops, reused=reused, downloads=downloaded)

    print(f"\nNew crops cached: {new_crops:,}")
    print(f"Reused crops: {reused:,}")
    print(f"Remote timepoints retrieved: {downloaded:,}")
    print(f"Elapsed time: {(time.time() - start_time) / 60:.2f} minutes")

    return frame_rows, mask_rows, candidates


def report_results(frames, masks, candidates):
    print("\n" + "=" * 65)
    print("TEMPORAL DATASET SUMMARY")
    print("=" * 65)

    print("\nCandidate associations:")
    print(pd.crosstab(candidates["split"], candidates["label"]).to_string())

    print("\nSegmentation mask QC:")
    print(masks["status"].value_counts().to_string())

    print("\nMask QC percentages:")
    print((masks["status"].value_counts(normalize=True) * 100).round(2).to_string())

    print(f"\nUnique cached frames: {len(frames):,}")
    print(f"Indexed track masks: {len(masks):,}")

    paths = frames["cache_path"].unique()

    missing = [path for path in paths if not (ROOT / path).exists()]

    if missing:
        raise ValueError(f"Missing cache files: {len(missing)}")

    total_bytes = sum((ROOT / path).stat().st_size for path in paths)

    print(f"Missing cache files: {len(missing)}")
    print(f"Total cache size: {total_bytes / 1e9:.3f} GB")

    print("\nAll candidates retained regardless of mask QC.")
    print("Review QC before deciding how uncovered candidates should be handled.")


def save_indexes(frames, masks, candidates):
    OUTPUT.mkdir(parents=True, exist_ok=True)

    datasets = {
        "temporal_frame_index.csv": frames,
        "temporal_mask_index.csv": masks,
        "temporal_candidates.csv": candidates
    }

    for name, table in datasets.items():
        path = OUTPUT / name
        temporary = path.with_suffix(".tmp")

        table.to_csv(temporary, index=False)
        temporary.replace(path)

        print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    print("=" * 65)
    print("LAMIN B1 TEMPORAL ASSOCIATION DATA PREPARATION")
    print("=" * 65)

    print(f"Plan only: {args.plan_only}")
    print(f"Crop size: {CROP_SIZE} × {CROP_SIZE}")
    print(f"Context frames: {CONTEXT_FRAMES}")
    print("Image representation: Maximum-intensity Z projection")
    print("Segmentation: Allen instance masks projected into XY")
    print("Denoising: None")
    print("Normalization: Deferred until training")

    all_pairs, selected, tracks = load_data()

    frame_rows, mask_rows, candidate_rows = [], [], []

    for colony, prefix in COLONIES.items():
        frames, masks, candidates = process_colony(colony, prefix, selected, all_pairs, tracks, args.plan_only)

        frame_rows.extend(frames)
        mask_rows.extend(masks)
        candidate_rows.extend(candidates)

    if args.plan_only:
        print("\nPlanning complete. No image volumes downloaded.")
        return

    frame_index = pd.DataFrame(frame_rows)
    mask_index = pd.DataFrame(mask_rows)
    candidate_index = pd.DataFrame(candidate_rows)

    if frame_index.duplicated(["colony", "mother_id", "frame"]).any():
        raise ValueError("Duplicate cached frames.")

    if candidate_index.duplicated(KEYS).any():
        raise ValueError("Duplicate candidate associations.")

    if len(candidate_index) != len(selected):
        raise ValueError("Candidate count changed during preparation.")

    save_indexes(frame_index, mask_index, candidate_index)
    report_results(frame_index, mask_index, candidate_index)

    print("\nExtraction complete.")


if __name__ == "__main__":
    main()