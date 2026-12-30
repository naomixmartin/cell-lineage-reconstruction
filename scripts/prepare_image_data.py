from pathlib import Path
from collections import defaultdict
import time
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from inspect_microscopy import BASE, COLONIES, open_group, verify_axes, map_coordinates, display_limits

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
FIGURES = ROOT / "results/figures/microscopy/crops"

PREVIEW_ONLY = False
PREVIEW_SIZES = [64, 96, 128]
PREVIEW_MOTHERS = {"small": 7205, "medium": 7126}
PREVIEW_EXAMPLES_PER_COLONY = 5
RANDOM_SEED = 42

CROP_SIZE = 96
CACHE = ROOT / f"data/cache/lamin_b1_mip_{CROP_SIZE}"
CHANNEL = 0
MAX_RETRIES = 3
PIXEL_SIZE = 0.27083333

PAIR_COLUMNS = ["colony", "mother_id", "daughter_1_id", "daughter_2_id"]
TRACK_FEATURES = ["index_sequence", "centroid_x", "centroid_y", "centroid_z"]
TRACK_COLUMNS = ["colony", "original_id"] + [f"{role}_{feature}" for role in ["start", "end"] for feature in TRACK_FEATURES]


def load_data():
    tracks = pd.read_csv(PROCESSED / "tracks.csv", usecols=TRACK_COLUMNS)
    pairs = pd.read_csv(PROCESSED / "scored_daughter_pairs.csv", usecols=PAIR_COLUMNS)

    print(f"Automated tracks: {len(tracks):,}")
    print(f"Candidate pairs: {len(pairs):,}")

    if tracks.duplicated(["colony", "original_id"]).any():
        raise ValueError("Duplicate automated track IDs.")

    if pairs.isna().any().any():
        raise ValueError("Missing candidate pair identifiers.")

    return tracks, pairs


def build_image_requests(tracks, pairs):
    mothers = pairs[["colony", "mother_id"]].rename(columns={"mother_id": "original_id"}).drop_duplicates()
    daughters_1 = pairs[["colony", "daughter_1_id"]].rename(columns={"daughter_1_id": "original_id"})
    daughters_2 = pairs[["colony", "daughter_2_id"]].rename(columns={"daughter_2_id": "original_id"})

    daughters = pd.concat([daughters_1, daughters_2], ignore_index=True).drop_duplicates()

    mothers["role"] = "mother"
    daughters["role"] = "daughter"

    requests = pd.concat([mothers, daughters], ignore_index=True)
    requests = requests.merge(tracks, on=["colony", "original_id"], how="left", validate="many_to_one", indicator=True)

    if (requests["_merge"] != "both").any():
        raise ValueError("Some candidate tracks are missing from tracks.csv.")

    is_mother = requests["role"] == "mother"

    for feature in TRACK_FEATURES:
        requests[feature] = np.where(is_mother, requests[f"end_{feature}"], requests[f"start_{feature}"])

    requests = requests[["colony", "original_id", "role"] + TRACK_FEATURES].copy()

    if requests.isna().any().any():
        raise ValueError("Missing image request coordinates or timepoints.")

    requests["original_id"] = requests["original_id"].astype(int)
    requests["frame"] = requests["index_sequence"].astype(int)
    requests = requests.drop(columns="index_sequence")

    requests["image_path"] = [
        str((CACHE / row.colony / row.role / f"{row.original_id}.npy").relative_to(ROOT))
        for row in requests.itertuples(index=False)
    ]

    requests = requests.sort_values(["colony", "frame", "role", "original_id"]).reset_index(drop=True)

    print("\nIMAGE REQUESTS:")
    print(requests.groupby(["colony", "role"]).size().to_string())
    print(f"\nTotal unique endpoint crops: {len(requests):,}")

    return requests


def map_requests(requests, raw, seg0):
    requests = requests.copy()

    coords = requests[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(dtype=float)
    mapped = map_coordinates(coords, seg0.shape[-3:], raw.shape[-3:])

    requests[["raw_z", "raw_y", "raw_x"]] = np.rint(mapped).astype(int)

    invalid = (
        (requests["frame"] < 0) |
        (requests["frame"] >= raw.shape[0]) |
        (requests["raw_y"] < 0) |
        (requests["raw_y"] >= raw.shape[-2]) |
        (requests["raw_x"] < 0) |
        (requests["raw_x"] >= raw.shape[-1]) |
        (requests["raw_z"] < 0) |
        (requests["raw_z"] >= raw.shape[-3])
    )

    if invalid.any():
        print(requests.loc[invalid].to_string())
        raise ValueError("Mapped coordinates outside raw image boundaries.")

    return requests


def build_crop(row, height, width, dtype, size):
    half = size // 2

    requested_y0 = int(row.raw_y) - half
    requested_x0 = int(row.raw_x) - half
    requested_y1 = requested_y0 + size
    requested_x1 = requested_x0 + size

    y0 = max(0, requested_y0)
    y1 = min(height, requested_y1)
    x0 = max(0, requested_x0)
    x1 = min(width, requested_x1)

    padding = ((y0 - requested_y0, requested_y1 - y1), (x0 - requested_x0, requested_x1 - x1))

    return {
        "path": ROOT / row.image_path,
        "y0": y0,
        "y1": y1,
        "x0": x0,
        "x1": x1,
        "padding": padding,
        "image": np.empty((y1 - y0, x1 - x0), dtype=dtype)
    }


def build_tiles(crops, chunk_y, chunk_x):
    tiles = defaultdict(list)

    for i, crop in enumerate(crops):
        first_y = crop["y0"] // chunk_y
        last_y = (crop["y1"] - 1) // chunk_y
        first_x = crop["x0"] // chunk_x
        last_x = (crop["x1"] - 1) // chunk_x

        for tile_y in range(first_y, last_y + 1):
            for tile_x in range(first_x, last_x + 1):
                tiles[(tile_y, tile_x)].append(i)

    return tiles


def read_tile(raw, frame, y0, y1, x0, x1):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            volume = np.asarray(raw[frame, CHANNEL, :, y0:y1, x0:x1])
            return volume.max(axis=0)

        except Exception as exc:
            print(f"Read attempt {attempt}/{MAX_RETRIES} failed: {exc}")

            if attempt == MAX_RETRIES:
                raise

            time.sleep(2 ** attempt)


def copy_tile_to_crop(tile, crop, tile_y0, tile_x0):
    tile_y1 = tile_y0 + tile.shape[0]
    tile_x1 = tile_x0 + tile.shape[1]

    y0 = max(crop["y0"], tile_y0)
    y1 = min(crop["y1"], tile_y1)
    x0 = max(crop["x0"], tile_x0)
    x1 = min(crop["x1"], tile_x1)

    if y1 <= y0 or x1 <= x0:
        return

    source_y = slice(y0 - tile_y0, y1 - tile_y0)
    source_x = slice(x0 - tile_x0, x1 - tile_x0)

    target_y = slice(y0 - crop["y0"], y1 - crop["y0"])
    target_x = slice(x0 - crop["x0"], x1 - crop["x0"])

    crop["image"][target_y, target_x] = tile[source_y, source_x]


def save_crop(crop):
    image = np.pad(crop["image"], crop["padding"], mode="constant", constant_values=np.median(crop["image"]))

    if image.shape != (CROP_SIZE, CROP_SIZE):
        raise ValueError(f"Unexpected crop shape: {image.shape}")

    path = crop["path"]
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(".tmp")

    with temp_path.open("wb") as file:
        np.save(file, image)

    temp_path.replace(path)


def process_frame(raw, frame, requests):
    height, width = raw.shape[-2:]
    chunk_y, chunk_x = raw.chunks[-2:]

    crops = [build_crop(row, height, width, raw.dtype, CROP_SIZE) for row in requests.itertuples(index=False)]
    tiles = build_tiles(crops, chunk_y, chunk_x)

    for tile_y, tile_x in sorted(tiles):
        y0 = tile_y * chunk_y
        y1 = min(height, y0 + chunk_y)

        x0 = tile_x * chunk_x
        x1 = min(width, x0 + chunk_x)

        tile = read_tile(raw, frame, y0, y1, x0, x1)

        for crop_index in tiles[(tile_y, tile_x)]:
            copy_tile_to_crop(tile, crops[crop_index], y0, x0)

    for crop in crops:
        save_crop(crop)

    return len(crops), len(tiles)


def process_colony(colony, requests):
    print("\n" + "=" * 60)
    print(f"COLONY: {colony.upper()}")
    print("=" * 60)

    cached = requests["image_path"].map(lambda path: (ROOT / path).exists())
    pending = requests.loc[~cached].copy()

    print(f"Total requested images: {len(requests):,}")
    print(f"Already cached: {cached.sum():,}")
    print(f"Remaining images: {len(pending):,}")

    if pending.empty:
        print("All images already cached.")
        return

    prefix = COLONIES[colony]

    raw_group = open_group(f"{BASE}/{prefix}/raw.ome.zarr")
    seg_group = open_group(f"{BASE}/{prefix}/seg.ome.zarr")

    verify_axes(raw_group)
    verify_axes(seg_group)

    raw = raw_group["0"]
    seg0 = seg_group["0"]

    print(f"Raw shape: {raw.shape}")
    print(f"Raw chunks: {raw.chunks}")
    print(f"Raw dtype: {raw.dtype}")

    pending = map_requests(pending, raw, seg0)

    total_frames = pending["frame"].nunique()
    completed = 0
    total_tiles = 0
    start_time = time.perf_counter()

    with tqdm(total=len(requests), initial=int(cached.sum()), desc=f"Extracting {colony}", unit="crop", dynamic_ncols=True) as progress:
        for i, (frame, frame_requests) in enumerate(pending.groupby("frame"), start=1):
            frame_start = time.perf_counter()

            n_crops, n_tiles = process_frame(raw, int(frame), frame_requests)

            completed += n_crops
            total_tiles += n_tiles

            elapsed = time.perf_counter() - frame_start

            progress.update(n_crops)
            progress.set_postfix(frame=f"{i}/{total_frames}", tiles=n_tiles, seconds=f"{elapsed:.1f}")

    elapsed = time.perf_counter() - start_time

    print(f"\nNew images cached: {completed:,}")
    print(f"Spatial tiles retrieved: {total_tiles:,}")
    print(f"Elapsed time: {elapsed / 60:.2f} minutes")


def inspect_cached_images(requests):
    print("\n" + "=" * 60)
    print("CACHED IMAGE SUMMARY")
    print("=" * 60)

    missing = 0
    total_bytes = 0
    intensity_min = np.inf
    intensity_max = -np.inf
    dtypes = set()

    for row in requests.itertuples(index=False):
        path = ROOT / row.image_path

        if not path.exists():
            missing += 1
            continue

        image = np.load(path, mmap_mode="r")

        if image.shape != (CROP_SIZE, CROP_SIZE):
            raise ValueError(f"Invalid cached image shape: {path}")

        dtypes.add(str(image.dtype))
        total_bytes += path.stat().st_size
        intensity_min = min(intensity_min, float(image.min()))
        intensity_max = max(intensity_max, float(image.max()))

    print(f"Expected images: {len(requests):,}")
    print(f"Missing images: {missing:,}")
    print(f"Cached image shape: {(CROP_SIZE, CROP_SIZE)}")
    print(f"Data types: {sorted(dtypes)}")
    print(f"Intensity range: {intensity_min}–{intensity_max}")
    print(f"Total cache size: {total_bytes / 1e6:.2f} MB")

    if missing:
        raise ValueError("Image extraction is incomplete.")


def extract_preview_crop(raw, row, size):
    height, width = raw.shape[-2:]
    crop = build_crop(row, height, width, raw.dtype, size)

    image = read_tile(raw, int(row.frame), crop["y0"], crop["y1"], crop["x0"], crop["x1"])
    image = np.pad(image, crop["padding"], mode="constant", constant_values=np.median(image))

    return image

def preview_crops(tracks):
    divisions = pd.read_csv(PROCESSED / "divisions.csv")
    max_size = max(PREVIEW_SIZES)

    FIGURES.mkdir(parents=True, exist_ok=True)

    for colony, initial_mother in PREVIEW_MOTHERS.items():
        eligible = divisions[(divisions["colony"] == colony) & (divisions["split"] == "train")].copy()

        original = eligible[eligible["mother_original"] == initial_mother]
        remaining = eligible[eligible["mother_original"] != initial_mother]

        n_additional = min(PREVIEW_EXAMPLES_PER_COLONY - len(original), len(remaining))
        additional = remaining.sample(n=n_additional, random_state=RANDOM_SEED)

        examples = pd.concat([original, additional], ignore_index=True)

        prefix = COLONIES[colony]
        raw = open_group(f"{BASE}/{prefix}/raw.ome.zarr")["0"]
        seg0 = open_group(f"{BASE}/{prefix}/seg.ome.zarr")["0"]

        for _, division in examples.iterrows():
            mother_id = int(division["mother_original"])

            print("\n" + "=" * 60)
            print(f"PREVIEW: {colony.upper()} — MOTHER {mother_id}")
            print("=" * 60)

            preview_pairs = pd.DataFrame([{
                "colony": colony,
                "mother_id": mother_id,
                "daughter_1_id": int(division["daughter_1_original"]),
                "daughter_2_id": int(division["daughter_2_original"])
            }])

            requests = build_image_requests(tracks, preview_pairs)
            requests = map_requests(requests, raw, seg0)
            requests = requests.sort_values(["role", "original_id"], ascending=[False, True])

            images = []

            for row in requests.itertuples(index=False):
                print(f"Loading {colony}: {row.role} {row.original_id}, frame {row.frame}")
                images.append(extract_preview_crop(raw, row, max_size))

            low, high = display_limits(images)

            fig, axes = plt.subplots(len(images), len(PREVIEW_SIZES), figsize=(10, 10), squeeze=False)

            for i, (row, image) in enumerate(zip(requests.itertuples(index=False), images)):
                for j, size in enumerate(PREVIEW_SIZES):
                    offset = (max_size - size) // 2
                    crop = image[offset:offset + size, offset:offset + size]

                    ax = axes[i, j]
                    ax.imshow(crop, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
                    ax.axis("off")

                    if i == 0:
                        ax.set_title(f"{size} × {size}\n{size * PIXEL_SIZE:.1f} µm")

                label = f"{row.role.capitalize()} {row.original_id}\nFrame {row.frame}"
                axes[i, 0].text(-0.12, 0.5, label, transform=axes[i, 0].transAxes, rotation=90, ha="center", va="center")

            fig.suptitle(f"{colony.capitalize()} colony — Mother {mother_id}: Crop size comparison")
            fig.tight_layout(rect=[0.05, 0, 1, 0.96])

            output_path = FIGURES / f"{colony}_mother_{mother_id}_crop_comparison.png"
            fig.savefig(output_path, dpi=300, bbox_inches="tight")

            print(f"Saved {output_path}")

            plt.close(fig)


def main():
    print("=" * 60)
    print("LAMIN B1 ASSOCIATION IMAGE PREPARATION")
    print("=" * 60)

    print(f"Preview only: {PREVIEW_ONLY}")
    print(f"Crop size: {CROP_SIZE} × {CROP_SIZE} pixels")
    print("Image representation: Maximum-intensity Z projection")
    print("Denoising: None")
    print("Normalization: Deferred until training")

    tracks, pairs = load_data()

    if PREVIEW_ONLY:
        preview_crops(tracks)
        return

    requests = build_image_requests(tracks, pairs)

    estimated_bytes = len(requests) * CROP_SIZE ** 2 * 2
    print(f"Estimated image payload (uint16): {estimated_bytes / 1e6:.2f} MB")

    for colony, colony_requests in requests.groupby("colony"):
        process_colony(colony, colony_requests)

    inspect_cached_images(requests)

    output_path = PROCESSED / "image_index.csv"
    requests.to_csv(output_path, index=False)

    print(f"\nSaved {output_path}")
    print(f"Indexed images: {len(requests):,}")


if __name__ == "__main__":
    main()