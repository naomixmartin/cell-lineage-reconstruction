from pathlib import Path
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://allencell.s3.amazonaws.com/aics/nuc-morph-dataset"

FILES = {
    "tracking": (
        "supplemental_files/morflowgenesis_outputs",
        ["20200323_09_small_morflowgenesis_output.csv", "20200323_06_medium_morflowgenesis_output.csv"],
    ),
    "annotations": (
        "supplemental_files/manual_annotations",
        ["2024-06-20_small_manual_annotations.csv", "2024-06-20_medium_manual_annotations.csv"],
    ),
    "analysis": (
        "hipsc_single_nuclei_timelapse_analysis_datasets",
        ["lineage-annotated_analysis_dataset.csv", "dataset_feature_documentation.csv"],
    ),
}


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        print(f"Already exists: {destination.name}")
        return

    temporary = destination.with_suffix(".part")

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))

        with temporary.open("wb") as f, tqdm(total=total or None, unit="B", unit_scale=True, desc=destination.name,) as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                progress.update(len(chunk))

    temporary.rename(destination)


if __name__ == "__main__":
    for category, (remote_directory, filenames) in FILES.items():
        for filename in filenames:
            download(f"{BASE}/{remote_directory}/{filename}", ROOT / "data" / "raw" / category / filename,)
