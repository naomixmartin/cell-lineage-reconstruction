from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, median_filter
from skimage.exposure import equalize_adapthist
from skimage.restoration import denoise_nl_means, estimate_sigma
from inspect_microscopy import BASE, COLONIES, MARGIN, open_group, load_tracking, get_endpoints, map_coordinates, display_limits

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
CACHE = ROOT / "data/cache/microscopy"
FIGURES = ROOT / "results/figures/preprocessing"

EXAMPLES = {"small": 7205, "medium": 7126}
SHOW_FIGURES = False

PARAMETERS = {
    "gaussian": [0.5, 1.0, 2.0],
    "median": [3, 5, 7],
    "nonlocal_means": [0.5, 0.8, 1.2],
    "anisotropic_diffusion": [5, 10, 20],
    "background_subtraction": [10, 20, 40],
    "clahe": [0.005, 0.01, 0.03],
    "auto_contrast": [(1, 3), (2, 5), (3, 10)],
    "percentile_normalization": [(0.1, 99.9), (1, 99.5), (2, 98)]
}


def load_volume(colony, mother_id):
    cache_path = CACHE / f"{colony}_mother_{mother_id}.npz"

    if cache_path.exists():
        print(f"Loading cached images: {cache_path.name}")

        with np.load(cache_path) as data:
            return data["volumes"], data["frames"], int(data["mother_end"].item())

    prefix = COLONIES[colony]
    tracking = load_tracking(prefix)
    divisions = pd.read_csv(PROCESSED / "divisions.csv")

    selected = divisions[
        (divisions["colony"] == colony) &
        (divisions["mother_original"] == mother_id) &
        (divisions["split"] == "train")
    ]

    if len(selected) != 1:
        raise ValueError(f"Expected one training division for {colony}, mother {mother_id}.")

    endpoints = get_endpoints(tracking, selected.iloc[0])

    raw = open_group(f"{BASE}/{prefix}/raw.ome.zarr")["0"]
    seg0 = open_group(f"{BASE}/{prefix}/seg.ome.zarr")["0"]

    coords = endpoints[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(dtype=float)
    mapped = map_coordinates(coords, seg0.shape[-3:], raw.shape[-3:])

    y0 = max(0, int(np.floor(mapped[:, 1].min())) - MARGIN)
    y1 = min(raw.shape[-2], int(np.ceil(mapped[:, 1].max())) + MARGIN)

    x0 = max(0, int(np.floor(mapped[:, 2].min())) - MARGIN)
    x1 = min(raw.shape[-1], int(np.ceil(mapped[:, 2].max())) + MARGIN)

    mother_end = int(endpoints.loc["mother", "index_sequence"])
    daughters_start = int(endpoints.loc[["daughter_1", "daughter_2"], "index_sequence"].max())
    midpoint = (mother_end + daughters_start) // 2

    frames = sorted(set([max(0, mother_end - 2), mother_end, midpoint, daughters_start]))

    volumes = []

    for t in frames:
        print(f"Downloading {colony}, frame {t}")
        volumes.append(np.asarray(raw[t, 0, :, y0:y1, x0:x1]))

    volumes = np.stack(volumes)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, volumes=volumes, frames=frames, mother_end=mother_end)

    print(f"Cached: {cache_path}")
    print(f"Cache size: {cache_path.stat().st_size / 1e6:.2f} MB")

    return volumes, np.asarray(frames), mother_end


def normalize(images, low=None, high=None):
    images = images.astype(np.float32)

    low = images.min() if low is None else low
    high = images.max() if high is None else high

    if high <= low:
        return np.zeros_like(images)

    return np.clip((images - low) / (high - low), 0, 1)


def nonlocal_means(volumes, strength):
    result = np.empty_like(volumes)

    for t in range(volumes.shape[0]):
        for z in range(volumes.shape[1]):
            image = volumes[t, z]
            sigma = float(estimate_sigma(image, channel_axis=None))

            if not np.isfinite(sigma) or sigma <= 0:
                result[t, z] = image
                continue

            result[t, z] = denoise_nl_means(
                image, h=strength * sigma, sigma=sigma,
                patch_size=5, patch_distance=5, fast_mode=True, preserve_range=True
            )

    return result


def anisotropic_diffusion(volumes, iterations, conductance=0.05, time_step=0.2):
    result = volumes.copy()

    for _ in range(iterations):
        gradient_y = np.diff(result, axis=-2)
        gradient_x = np.diff(result, axis=-1)

        flux_y = gradient_y * np.exp(-(gradient_y / conductance) ** 2)
        flux_x = gradient_x * np.exp(-(gradient_x / conductance) ** 2)

        update = np.zeros_like(result)

        update[..., :-1, :] += flux_y
        update[..., 1:, :] -= flux_y
        update[..., :, :-1] += flux_x
        update[..., :, 1:] -= flux_x

        result += time_step * update

    return result


def apply_preprocessing(volumes, method, parameter):
    if method == "gaussian":
        result = gaussian_filter(volumes, sigma=(0, 0, parameter, parameter))

    elif method == "median":
        result = median_filter(volumes, size=(1, 1, parameter, parameter))

    elif method == "nonlocal_means":
        result = nonlocal_means(volumes, parameter)

    elif method == "anisotropic_diffusion":
        result = anisotropic_diffusion(volumes, iterations=parameter)

    elif method == "background_subtraction":
        background = gaussian_filter(volumes, sigma=(0, 0, parameter, parameter))
        result = np.maximum(volumes - background, 0)

    elif method == "auto_contrast":
        a, b = parameter
        mean, std = volumes.mean(), volumes.std()
        result = normalize(volumes, mean - a * std, mean + b * std)

    elif method == "percentile_normalization":
        low, high = np.percentile(volumes, parameter)
        result = normalize(volumes, low, high)

    elif method == "clahe":
        projections = volumes.max(axis=1)
        return np.stack([equalize_adapthist(image, kernel_size=(32, 32), clip_limit=parameter) for image in projections])

    else:
        raise ValueError(f"Unknown preprocessing method: {method}")

    return result.max(axis=1)


def parameter_title(method, parameter):
    if method in ["gaussian", "background_subtraction"]:
        return f"Sigma = {parameter}"

    if method == "median":
        return f"Kernel = {parameter} × {parameter}"

    if method == "nonlocal_means":
        return f"h = {parameter}σ"

    if method == "anisotropic_diffusion":
        return f"Iterations = {parameter}"

    if method == "clahe":
        return f"Clip limit = {parameter}"

    if method == "auto_contrast":
        return f"Bounds = ({parameter[0]}, {parameter[1]})σ"

    if method == "percentile_normalization":
        return f"Percentiles = {parameter}"


def plot_comparison(volumes, method, frames, mother_end, colony, mother_id):
    original = volumes.max(axis=1)
    low, high = display_limits(original)

    results = [original]
    titles = ["Original (min-max)"]

    for parameter in PARAMETERS[method]:
        print(f"  {method}: {parameter}")
        results.append(apply_preprocessing(volumes, method, parameter))
        titles.append(parameter_title(method, parameter))

    n_rows, n_cols = len(frames), len(results)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3 * n_rows), squeeze=False)

    for row, t in enumerate(frames):
        for col, images in enumerate(results):
            ax = axes[row, col]
            ax.imshow(images[row], cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            ax.axis("off")

            if row == 0:
                ax.set_title(titles[col])

        label = f"Frame {t}\n{(int(t) - mother_end) * 5:+d} min"
        axes[row, 0].text(-0.12, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, ha="center", va="center", fontsize=11)

    method_name = method.replace("_", " ").title()

    fig.suptitle(f"{colony.capitalize()} colony — Mother {mother_id}: {method_name}")
    fig.tight_layout(rect=[0.05, 0, 1, 0.96])

    FIGURES.mkdir(parents=True, exist_ok=True)

    output_path = FIGURES / f"{colony}_mother_{mother_id}_{method}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Saved {output_path}")

    if not SHOW_FIGURES:
        plt.close(fig)


def main():
    for colony, mother_id in EXAMPLES.items():
        print("\n" + "=" * 60)
        print(f"{colony.upper()} — MOTHER {mother_id}")
        print("=" * 60)

        volumes, frames, mother_end = load_volume(colony, mother_id)

        print(f"Volume dimensions (TZYX): {volumes.shape}")
        print(f"Original data type: {volumes.dtype}")
        print(f"Original intensity range: {volumes.min()}–{volumes.max()}")

        volumes = normalize(volumes)

        for method in PARAMETERS:
            print(f"\nTesting {method}")
            plot_comparison(volumes, method, frames, mother_end, colony, mother_id)

    if SHOW_FIGURES:
        plt.show()


if __name__ == "__main__":
    main()