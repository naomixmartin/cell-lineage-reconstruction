from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"

COLONIES = {"small": "20200323_09_small", "medium": "20200323_06_medium"}

ORIGINAL = "morflowgenesis_track_id"
MERGED = "merged_morflowgenesis_track_id"
SEED = 42

TRACK_COLUMNS = ["track_id", "index_sequence", "centroid_x", "centroid_y", "centroid_z", "volume", "formation", "breakdown"]


def family_ids(identities):
    ids = set(identities["curated_id"].astype(int))
    parent = {x: x for x in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for child, mother in identities[["curated_id", "parent_id"]].itertuples(index=False, name=None):
        if pd.notna(mother) and int(mother) in ids and int(mother) != int(child):
            parent[find(int(child))] = find(int(mother))

    return {x: find(x) for x in ids}


def split_families(identities, seed):
    families = identities["family_id"].drop_duplicates().to_numpy(copy=True)
    rng = np.random.default_rng(seed)
    rng.shuffle(families)

    n_train = round(0.70 * len(families))
    n_val = round(0.15 * len(families))

    return {family: "train" if i < n_train else "val" if i < n_train + n_val else "test" for i, family in enumerate(families)}


def build_tracks(tracking, colony):
    tracking = tracking.sort_values(["track_id", "index_sequence"])
    grouped = tracking.groupby("track_id", sort=True)

    first = grouped.first()
    last = grouped.last()
    counts = grouped.size()

    tracks = pd.DataFrame(index=counts.index)
    tracks.index.name = "original_id"
    tracks["n_detections"] = counts

    for name, frame in [("start", first), ("end", last)]:
        for column in TRACK_COLUMNS[1:]:
            tracks[f"{name}_{column}"] = frame[column]

    tracks["duration_frames"] = tracks["end_index_sequence"] - tracks["start_index_sequence"] + 1
    tracks["volume_change"] = tracks["end_volume"] - tracks["start_volume"]
    tracks["volume_ratio"] = tracks["end_volume"] / tracks["start_volume"].replace(0, np.nan)

    tracks["displacement_xy"] = np.sqrt(
        (tracks["end_centroid_x"] - tracks["start_centroid_x"]) ** 2 +
        (tracks["end_centroid_y"] - tracks["start_centroid_y"]) ** 2
    )

    tracks["breakdown_detected"] = (
        tracks["end_breakdown"].notna() &
        (tracks["end_breakdown"] >= 0)
    ).astype(int)

    tracks["formation_detected"] = (
        tracks["start_formation"].notna() &
        (tracks["start_formation"] >= 0)
    ).astype(int)

    tracks["breakdown_to_end"] = np.where(
        tracks["breakdown_detected"] == 1,
        tracks["end_index_sequence"] - tracks["end_breakdown"],
        np.nan
    )

    tracks = tracks.reset_index()
    tracks.insert(0, "colony", colony)

    return tracks


def build_lineages(ann, tracks, colony, seed):
    mapping = ann[[ORIGINAL, MERGED]].drop_duplicates().rename(columns={ORIGINAL: "original_id", MERGED: "curated_id"})

    if mapping["original_id"].duplicated().any():
        raise ValueError(f"{colony}: conflicting track mappings")

    relationships = ann[[MERGED, "parent_id"]].drop_duplicates().rename(columns={MERGED: "curated_id"})

    if relationships["curated_id"].duplicated().any():
        raise ValueError(f"{colony}: conflicting parent assignments")

    relationships["curated_id"] = relationships["curated_id"].astype(int)
    relationships["parent_id"] = pd.to_numeric(relationships["parent_id"], errors="coerce")
    relationships.loc[relationships["parent_id"] < 0, "parent_id"] = np.nan

    segments = mapping.groupby("curated_id")["original_id"].agg(list)

    identities = relationships.copy()
    identities["n_segments"] = identities["curated_id"].map(segments.map(len))

    families = family_ids(identities)
    identities["family_id"] = identities["curated_id"].map(families)

    splits = split_families(identities, seed)
    identities["split"] = identities["family_id"].map(splits)
    identities.insert(0, "colony", colony)

    tracks = tracks.merge(mapping, on="original_id", how="left", validate="one_to_one")
    tracks = tracks.merge(identities[["curated_id", "family_id", "split"]], on="curated_id", how="left", validate="many_to_one")

    track_index = tracks.set_index("original_id")
    boundaries = {}

    for curated_id, originals in segments.items():
        available = [int(t) for t in originals if t in track_index.index]

        if not available:
            continue

        start = min(available, key=lambda t: (track_index.at[t, "start_index_sequence"], t))
        end = max(available, key=lambda t: (track_index.at[t, "end_index_sequence"], t))

        boundaries[int(curated_id)] = (start, end)

    return tracks, identities, segments, boundaries


def build_divisions(identities, tracks, segments, boundaries):
    children = identities[identities["parent_id"].notna()].copy()
    children["parent_id"] = children["parent_id"].astype(int)

    track_index = tracks.set_index("original_id")
    identity_index = identities.set_index("curated_id")
    records = []

    for mother, group in children.groupby("parent_id"):
        daughters = sorted(group["curated_id"].astype(int).tolist())

        if len(daughters) != 2:
            continue

        if mother not in boundaries or any(d not in boundaries for d in daughters):
            continue

        m = boundaries[mother][1]
        a, b = [boundaries[d][0] for d in daughters]

        gap_a = track_index.at[a, "start_index_sequence"] - track_index.at[m, "end_index_sequence"]
        gap_b = track_index.at[b, "start_index_sequence"] - track_index.at[m, "end_index_sequence"]

        events = [track_index.at[m, "end_breakdown"], track_index.at[a, "start_formation"], track_index.at[b, "start_formation"]]

        complete = all(pd.notna(v) and v >= 0 for v in events)
        unfragmented = all(len(segments.loc[t]) == 1 for t in [mother, *daughters])

        records.append({
            "colony": identity_index.at[mother, "colony"],
            "mother_id": mother,
            "daughter_1_id": daughters[0],
            "daughter_2_id": daughters[1],
            "mother_original": m,
            "daughter_1_original": a,
            "daughter_2_original": b,
            "gap_1": gap_a,
            "gap_2": gap_b,
            "unfragmented": bool(unfragmented),
            "complete_events": bool(complete),
            "controlled": bool(unfragmented and complete and gap_a > 0 and gap_b > 0),
            "family_id": identity_index.at[mother, "family_id"],
            "split": identity_index.at[mother, "split"]
        })

    return pd.DataFrame(records)


def add_detection_labels(tracks, divisions):
    tracks = tracks.copy()

    # 1 = confirmed binary-division mother
    # -1 = unknown; not a confirmed negative
    tracks["division_label"] = -1

    positive_ids = set(divisions["mother_original"].astype(int))
    tracks.loc[tracks["original_id"].isin(positive_ids), "division_label"] = 1

    tracks["is_curated_terminal_segment"] = False

    annotated = tracks[tracks["curated_id"].notna()].copy()

    if not annotated.empty:
        terminal_indices = annotated.groupby("curated_id")["end_index_sequence"].idxmax()
        tracks.loc[terminal_indices, "is_curated_terminal_segment"] = True

    return tracks


def print_summary(colony, tracks, identities, divisions):
    print(f"\n{'=' * 60}")
    print(f"COLONY: {colony.upper()}")
    print(f"{'=' * 60}")
    print("Original tracks:", len(tracks))
    print("Curated identities:", len(identities))
    print("Annotated binary divisions:", len(divisions))
    print("Controlled divisions:", int(divisions["controlled"].sum()))
    print("Division splits:", divisions["split"].value_counts().to_dict())
    print("Confirmed dividing mother tracks:", int((tracks["division_label"] == 1).sum()))
    print("Unknown division labels:", int((tracks["division_label"] == -1).sum()))

    for label, subset in [("Confirmed mothers", tracks[tracks["division_label"] == 1]), ("Other tracks", tracks[tracks["division_label"] == -1])]:
        if len(subset):
            print(f"{label} with predicted breakdown: {subset['breakdown_detected'].mean():.2%}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    all_tracks = []
    all_lineages = []
    all_divisions = []

    for i, (colony, prefix) in enumerate(COLONIES.items()):
        ann = pd.read_csv(RAW / "annotations" / f"2024-06-20_{colony}_manual_annotations.csv")
        tracking = pd.read_csv(RAW / "tracking" / f"{prefix}_morflowgenesis_output.csv", usecols=TRACK_COLUMNS)

        tracks = build_tracks(tracking, colony)
        tracks, identities, segments, boundaries = build_lineages(ann, tracks, colony, SEED + i)
        divisions = build_divisions(identities, tracks, segments, boundaries)
        tracks = add_detection_labels(tracks, divisions)

        print_summary(colony, tracks, identities, divisions)

        all_tracks.append(tracks)
        all_lineages.append(identities)
        all_divisions.append(divisions)

    outputs = {
        "tracks": pd.concat(all_tracks, ignore_index=True),
        "lineages": pd.concat(all_lineages, ignore_index=True),
        "divisions": pd.concat(all_divisions, ignore_index=True)
    }

    for name, data in outputs.items():
        data.to_csv(OUT / f"{name}.csv", index=False)
        print(f"Saved {name}.csv: {len(data)} rows")

    old_candidates = OUT / "association_candidates.csv"

    if old_candidates.exists():
        old_candidates.unlink()
        print("Removed obsolete association_candidates.csv")


if __name__ == "__main__":
    main()
