
from pathlib import Path
import ast
import numpy as np
import pandas as pd
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"

COLONIES = {"small": "20200323_09_small", "medium": "20200323_06_medium"}

ORIGINAL = "morflowgenesis_track_id"
MERGED = "merged_morflowgenesis_track_id"
NEW = "track_id_newly_annotated_2023_segmentations"

TRACKING_FEATURES = ["track_id", "index_sequence", "label_img", "centroid_x", "centroid_y", "centroid_z", "volume", "roi", "formation", "breakdown"]
COORDS = ["centroid_x", "centroid_y", "centroid_z"]
EVENTS = ["formation", "breakdown"]


def section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def summarize(data):
    if len(data) == 0:
        print("No records.")
        return

    stats = data.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(3)

    if isinstance(stats, pd.DataFrame):
        stats = stats.T

    print(stats.to_string())


def load_tracking(path):
    columns = pd.read_csv(path, nrows=0).columns
    selected = [c for c in TRACKING_FEATURES if c in columns]

    missing = set(TRACKING_FEATURES) - set(selected)
    if missing:
        raise ValueError(f"Missing tracking columns: {missing}")

    tracking = pd.read_csv(path, usecols=selected, low_memory=False)
    return tracking


def inspect_annotations(ann):
    section("MANUAL ANNOTATIONS")

    print("Shape:", ann.shape)
    print("Missing values:", ann.isna().sum().to_string())
    print("Unique values:", ann.nunique().to_string())
    print("Duplicate records:", ann.duplicated().sum())

    print("\nTermination counts:")
    print(ann["termination"].value_counts(dropna=False).sort_index().to_string())

    parents = set(ann["parent_id"].dropna())
    print("\nParent ID correspondence:")

    for col in [ORIGINAL, MERGED, NEW]:
        print(f"{col}: {len(parents & set(ann[col]))}/{len(parents)}")

    print("Unmatched parent IDs:", parents - set(ann[MERGED]))

    changed = ann[ann[ORIGINAL] != ann[MERGED]]
    print("\nChanged original IDs:", len(changed))
    print(changed.head(10).to_string(index=False))

    print("\nMerged group sizes:")
    print(ann.groupby(MERGED).size().value_counts().sort_index().to_string())

    print("\nMapping inconsistencies:")
    for source, target in [(ORIGINAL, MERGED), (MERGED, NEW), (NEW, MERGED)]:
        print(f"{source} -> {target}:", (ann.groupby(source)[target].nunique() > 1).sum())

    print("Conflicting parent annotations:", (ann.groupby(MERGED)["parent_id"].nunique() > 1).sum())
    print("Conflicting termination annotations:", (ann.groupby(MERGED)["termination"].nunique() > 1).sum())


def extract_lineages(ann):
    section("LINEAGE STRUCTURE")

    links = ann[[MERGED, "parent_id"]].dropna().drop_duplicates()
    links = links[links["parent_id"].isin(ann[MERGED])].copy()
    links.columns = ["daughter_id", "mother_id"]
    links = links.astype(int)

    print("Unique parent-daughter links:", len(links))
    print("Self-links:", (links["mother_id"] == links["daughter_id"]).sum())

    links = links[links["mother_id"] != links["daughter_id"]].copy()

    mothers_per_daughter = links.groupby("daughter_id").size()
    print("Daughters with multiple mothers:", (mothers_per_daughter > 1).sum())

    graph = nx.from_pandas_edgelist(links, source="mother_id", target="daughter_id", create_using=nx.DiGraph)
    graph.add_nodes_from(ann[MERGED].unique())

    print("Graph nodes:", graph.number_of_nodes())
    print("Graph edges:", graph.number_of_edges())
    print("Acyclic:", nx.is_directed_acyclic_graph(graph))
    print("Connected components:", nx.number_weakly_connected_components(graph))

    daughter_counts = links.groupby("mother_id").size()

    print("\nDaughters per mother:")
    print(daughter_counts.value_counts().sort_index().to_string())

    pairs = links.groupby("mother_id")["daughter_id"].agg(list)
    pairs = pairs[pairs.map(len) == 2]

    ambiguous = set(mothers_per_daughter[mothers_per_daughter > 1].index)
    pairs = pairs[~pairs.map(lambda daughters: any(d in ambiguous for d in daughters))]

    print("Unambiguous annotated binary divisions:", len(pairs))

    return links, pairs


def inspect_tracking_quality(tracking):
    section("AUTOMATED TRACKING QUALITY")

    print("Shape:", tracking.shape)
    print("Unique original tracks:", tracking["track_id"].nunique())
    print("Frame range:", tracking["index_sequence"].min(), tracking["index_sequence"].max())
    print("Duplicate track/frame records:", tracking.duplicated(["track_id", "index_sequence"]).sum())

    print("\nMissing values:")
    print(tracking.isna().sum().to_string())

    ordered = tracking.sort_values(["track_id", "index_sequence"])
    grouped = ordered.groupby("track_id")

    lengths = grouped["index_sequence"].agg(first="min", last="max", detections="nunique")
    lengths["span_frames"] = lengths["last"] - lengths["first"] + 1
    lengths["missing_frames"] = lengths["span_frames"] - lengths["detections"]

    print("\nTrajectory statistics:")
    summarize(lengths)

    print("\nTrack length categories:")
    for label, mask in {
        "1 frame": lengths["detections"] == 1,
        "2-4 frames": lengths["detections"].between(2, 4),
        "5-19 frames": lengths["detections"].between(5, 19),
        "20-99 frames": lengths["detections"].between(20, 99),
        "100+ frames": lengths["detections"] >= 100
    }.items():
        print(f"{label}: {mask.sum()} ({mask.mean():.1%})")

    print("Tracks with missing internal frames:", (lengths["missing_frames"] > 0).sum())

    return lengths


def inspect_event_semantics(tracking, lengths):
    section("FORMATION / BREAKDOWN EVENT SEMANTICS")

    grouped = tracking.groupby("track_id")

    events = grouped[EVENTS].first()
    events = events.join(lengths[["first", "last", "detections"]])

    print("Tracks with varying event values, including NaN transitions:")

    for col in EVENTS:
        values = grouped[col].agg(lambda x: x.nunique(dropna=False))
        print(f"{col}: {(values > 1).sum()} / {len(values)}")

    print("\nTrack-level event categories:")

    for col in EVENTS:
        values = events[col]

        categories = {
            "NaN": values.isna(),
            "-1": values == -1,
            "Nonnegative": values >= 0,
            "Other negative": values.notna() & (values < -1)
        }

        print(f"\n{col}:")
        for name, mask in categories.items():
            print(f"  {name}: {mask.sum()} ({mask.mean():.1%})")

    print("\nFormation relative to track start:")

    formation = events[events["formation"] >= 0].copy()
    formation["offset"] = formation["formation"] - formation["first"]

    summarize(formation["offset"])

    print("Formation before start:", (formation["offset"] < 0).sum())
    print("Formation at start:", (formation["offset"] == 0).sum())
    print("Formation after start:", (formation["offset"] > 0).sum())
    print("Formation after track end:", (formation["formation"] > formation["last"]).sum())

    print("\nBreakdown relative to track end:")

    breakdown = events[events["breakdown"] >= 0].copy()
    breakdown["offset"] = breakdown["breakdown"] - breakdown["last"]

    summarize(breakdown["offset"])

    print("Breakdown before end:", (breakdown["offset"] < 0).sum())
    print("Breakdown at end:", (breakdown["offset"] == 0).sum())
    print("Breakdown after end:", (breakdown["offset"] > 0).sum())
    print("Breakdown before track start:", (breakdown["breakdown"] < breakdown["first"]).sum())

    print("\nEvent missingness versus recording boundaries:")

    first_frame = tracking["index_sequence"].min()
    last_frame = tracking["index_sequence"].max()

    for col, boundary in [("formation", "first"), ("breakdown", "last")]:
        for category, mask in [("NaN", events[col].isna()), ("-1", events[col] == -1), ("Nonnegative", events[col] >= 0)]:
            subset = events.loc[mask]
            edge = first_frame if col == "formation" else last_frame
            print(f"{col} {category}: {len(subset)} tracks; boundary at recording edge: {(subset[boundary] == edge).sum()}")

    print("\nTracks with both nonnegative event predictions:")

    both = events[(events["formation"] >= 0) & (events["breakdown"] >= 0)].copy()
    both["event_duration"] = both["breakdown"] - both["formation"]

    print("Count:", len(both))
    print("Formation before breakdown:", (both["event_duration"] > 0).sum())
    print("Formation equals breakdown:", (both["event_duration"] == 0).sum())
    print("Formation after breakdown:", (both["event_duration"] < 0).sum())
    summarize(both["event_duration"])

    print("\nSample tracks with unexpected event ordering:")
    print(both[both["event_duration"] < 0].head(10).to_string())

    return events


def map_tracks(tracking, ann):
    section("ORIGINAL-TO-CURATED TRACK MAPPING")

    if ann[ORIGINAL].duplicated().any():
        raise ValueError("Original annotation IDs are not unique")

    mapping = ann.set_index(ORIGINAL)[MERGED]

    mapped = tracking.copy()
    mapped["curated_id"] = mapped["track_id"].map(mapping)

    print("Annotated original tracks absent from tracking:", len(set(ann[ORIGINAL]) - set(tracking["track_id"])))
    print("Unannotated original tracks:", len(set(tracking["track_id"]) - set(ann[ORIGINAL])))
    print("Mapped detections:", mapped["curated_id"].notna().sum())
    print("Unmapped detections:", mapped["curated_id"].isna().sum())

    mapped = mapped.dropna(subset=["curated_id"]).copy()
    mapped["curated_id"] = mapped["curated_id"].astype(int)

    duplicates = mapped.duplicated(["curated_id", "index_sequence"], keep=False)
    ambiguous = set(mapped.loc[duplicates, "curated_id"])

    print("Overlapping curated track/frame records:", duplicates.sum())
    print("Curated identities with overlapping frames:", len(ambiguous))

    fragments = mapped.groupby("curated_id")["track_id"].nunique()

    print("\nOriginal fragments per curated identity:")
    print(fragments.value_counts().sort_index().to_string())

    print("\nCurated identities requiring merging:", (fragments > 1).sum())

    return mapped, ambiguous, fragments


def inspect_divisions(mapped, pairs, ambiguous, fragments, events):
    section("DIVISION AND EVENT ALIGNMENT")

    ordered = mapped.sort_values("index_sequence")
    starts = ordered.drop_duplicates("curated_id", keep="first").set_index("curated_id")
    ends = ordered.drop_duplicates("curated_id", keep="last").set_index("curated_id")

    records = []

    for mother, daughters in pairs.items():
        d1, d2 = daughters

        if any(t not in starts.index for t in [mother, d1, d2]):
            continue

        if any(t in ambiguous for t in [mother, d1, d2]):
            continue

        m = ends.loc[mother]
        a = starts.loc[d1]
        b = starts.loc[d2]

        mother_original = int(m["track_id"])
        d1_original = int(a["track_id"])
        d2_original = int(b["track_id"])

        record = {
            "mother_id": mother,
            "daughter_1_id": d1,
            "daughter_2_id": d2,
            "mother_original_id": mother_original,
            "daughter_1_original_id": d1_original,
            "daughter_2_original_id": d2_original,
            "mother_end": int(m["index_sequence"]),
            "daughter_1_start": int(a["index_sequence"]),
            "daughter_2_start": int(b["index_sequence"]),
            "gap_1": int(a["index_sequence"] - m["index_sequence"]),
            "gap_2": int(b["index_sequence"] - m["index_sequence"]),
            "mother_fragments": int(fragments[mother]),
            "daughter_1_fragments": int(fragments[d1]),
            "daughter_2_fragments": int(fragments[d2]),
            "mother_breakdown": events.loc[mother_original, "breakdown"],
            "daughter_1_formation": events.loc[d1_original, "formation"],
            "daughter_2_formation": events.loc[d2_original, "formation"]
        }

        pm = m[COORDS].to_numpy(dtype=float)
        pa = a[COORDS].to_numpy(dtype=float)
        pb = b[COORDS].to_numpy(dtype=float)

        record["mother_d1_xy"] = np.linalg.norm((pm - pa)[:2])
        record["mother_d2_xy"] = np.linalg.norm((pm - pb)[:2])
        record["sister_distance_xy"] = np.linalg.norm((pa - pb)[:2])
        record["midpoint_distance_xy"] = np.linalg.norm((pm - (pa + pb) / 2)[:2])
        record["mother_d1_3d_unscaled"] = np.linalg.norm(pm - pa)
        record["mother_d2_3d_unscaled"] = np.linalg.norm(pm - pb)

        vm, va, vb = float(m["volume"]), float(a["volume"]), float(b["volume"])

        record["mother_volume"] = vm
        record["daughter_1_volume"] = va
        record["daughter_2_volume"] = vb
        record["combined_volume_ratio"] = (va + vb) / vm if vm > 0 else np.nan
        record["sister_volume_symmetry"] = min(va, vb) / max(va, vb) if max(va, vb) > 0 else np.nan

        records.append(record)

    divisions = pd.DataFrame(records)

    print("Annotated binary divisions:", len(pairs))
    print("Recoverable divisions:", len(divisions))

    if divisions.empty:
        return divisions

    valid_time = (divisions["gap_1"] > 0) & (divisions["gap_2"] > 0)
    unfragmented = (divisions[["mother_fragments", "daughter_1_fragments", "daughter_2_fragments"]] == 1).all(axis=1)

    print("Positive endpoint gaps:", valid_time.sum())
    print("Three unfragmented tracks:", unfragmented.sum())
    print("Both conditions:", (valid_time & unfragmented).sum())

    print("\nPreliminary division measurements:")
    columns = ["gap_1", "gap_2", "mother_d1_xy", "mother_d2_xy", "sister_distance_xy", "midpoint_distance_xy", "combined_volume_ratio", "sister_volume_symmetry"]
    summarize(divisions.loc[valid_time, columns])

    print("\nNonpositive temporal gap cases:")
    print(divisions.loc[~valid_time, ["mother_id", "daughter_1_id", "daughter_2_id", "mother_end", "daughter_1_start", "daughter_2_start"]].to_string(index=False))

    event_cols = ["mother_breakdown", "daughter_1_formation", "daughter_2_formation"]
    event_valid = (divisions[event_cols] >= 0).all(axis=1)

    print("\nEvent prediction availability:")
    for col in event_cols:
        print(f"{col}: {(divisions[col] >= 0).sum()} / {len(divisions)}")

    print("All three events predicted:", event_valid.sum())

    valid = divisions.loc[event_valid].copy()

    if not valid.empty:
        valid["breakdown_to_d1"] = valid["daughter_1_formation"] - valid["mother_breakdown"]
        valid["breakdown_to_d2"] = valid["daughter_2_formation"] - valid["mother_breakdown"]
        valid["mother_event_offset"] = valid["mother_breakdown"] - valid["mother_end"]
        valid["d1_event_offset"] = valid["daughter_1_formation"] - valid["daughter_1_start"]
        valid["d2_event_offset"] = valid["daughter_2_formation"] - valid["daughter_2_start"]

        print("\nPredicted event timing relative to division:")
        summarize(valid[["breakdown_to_d1", "breakdown_to_d2", "mother_event_offset", "d1_event_offset", "d2_event_offset"]])

        biologically_ordered = (valid["breakdown_to_d1"] > 0) & (valid["breakdown_to_d2"] > 0)
        print("Both daughter formations after mother breakdown:", biologically_ordered.sum(), "/", len(valid))

        print("\nExamples of inconsistent event ordering:")
        print(valid.loc[~biologically_ordered, ["mother_id", "daughter_1_id", "daughter_2_id", "mother_breakdown", "daughter_1_formation", "daughter_2_formation"]].head(10).to_string(index=False))

    return divisions


def inspect_coordinates(tracking):
    section("COORDINATES AND ROI GEOMETRY")

    print("Centroid coordinate ranges:")
    summarize(tracking[COORDS])

    print("\nCentroid integer-valued fractions:")
    for col in COORDS:
        values = tracking[col].dropna().to_numpy()
        print(f"{col}: {np.mean(values == np.round(values)):.2%}")

    print("\nROI sample:")
    print(tracking["roi"].head(5).to_string(index=False))

    parsed = []
    invalid = 0

    for value in tracking["roi"]:
        try:
            roi = ast.literal_eval(value) if isinstance(value, str) else value
            if len(roi) != 6:
                invalid += 1
                continue
            parsed.append(roi)
        except (ValueError, SyntaxError, TypeError):
            invalid += 1

    print("Valid six-element ROIs:", len(parsed))
    print("Invalid ROIs:", invalid)

    if parsed:
        roi = np.asarray(parsed, dtype=float)
        spans = roi[:, [1, 3, 5]] - roi[:, [0, 2, 4]]

        print("\nROI dimension statistics (coordinate units):")
        summarize(pd.DataFrame(spans, columns=["z_span", "y_span", "x_span"]))

        print("Nonpositive ROI dimensions:", (spans <= 0).any(axis=1).sum())

    print("\nPhysical voxel spacing: NOT established from CSV.")
    print("Raw/segmentation coordinate transformation: NOT established from CSV.")
    print("These require OME-Zarr metadata and/or source pipeline documentation.")


def inspect_research_dataset(colony_data):
    section("FILTERED RESEARCH DATASET")

    path = RAW / "analysis" / "lineage-annotated_analysis_dataset.csv"

    available = pd.read_csv(path, nrows=0).columns
    selected = [c for c in ["track_id", "parent_id", "family_id", "index_sequence", "label_img"] if c in available]

    research = pd.read_csv(path, usecols=selected)

    print("Shape:", research.shape)
    print("Missing values:\n", research.isna().sum().to_string())
    print("Unique values:\n", research.nunique().to_string())

    print("\nResearch track-parent consistency:")
    for col in ["parent_id", "family_id"]:
        if col in research.columns:
            conflicts = (research.groupby("track_id")[col].nunique(dropna=False) > 1).sum()
            print(f"Tracks with multiple {col} values:", conflicts)

    print("\nResearch track lengths:")
    summarize(research.groupby("track_id")["index_sequence"].nunique())

    print("\nIdentity overlap by colony:")

    research_ids = set(research["track_id"].dropna().astype(int))

    for colony, data in colony_data.items():
        ann = data["annotations"]
        tracking = data["tracking"]

        print(f"\n{colony.upper()}:")
        for name, ids in [("Original", set(tracking["track_id"])), ("Merged", set(ann[MERGED])), ("Newly annotated", set(ann[NEW]))]:
            print(f"{name} ID overlap: {len(research_ids & ids)} / {len(research_ids)}")

    print("\nMatching research detections by (frame, segmentation label):")

    research_keys = research[["index_sequence", "label_img", "track_id"]].drop_duplicates()

    for colony, data in colony_data.items():
        tracking = data["tracking"]
        ann = data["annotations"]

        lookup = tracking[["index_sequence", "label_img", "track_id"]].drop_duplicates()
        lookup = lookup.rename(columns={"track_id": "original_id"})

        matches = research_keys.merge(lookup, on=["index_sequence", "label_img"], how="inner")

        print(f"\n{colony.upper()}:")
        print("Matched research detections:", len(matches))
        print("Unique matched research tracks:", matches["track_id"].nunique())

        ambiguous_keys = lookup.duplicated(["index_sequence", "label_img"], keep=False)
        print("Ambiguous original frame/label keys:", ambiguous_keys.sum())

        if matches.empty:
            continue

        candidate = matches.groupby("track_id")["original_id"].nunique()

        print("Research tracks matching one original ID:", (candidate == 1).sum())
        print("Research tracks matching multiple original IDs:", (candidate > 1).sum())

        mapping = ann.set_index(ORIGINAL)[MERGED]
        matches["curated_id"] = matches["original_id"].map(mapping)

        curated = matches.dropna(subset=["curated_id"]).groupby("track_id")["curated_id"].nunique()

        print("Research tracks matching one curated ID:", (curated == 1).sum())
        print("Research tracks matching multiple curated IDs:", (curated > 1).sum())

        print("\nSample matched identities:")
        print(matches[["track_id", "original_id", "curated_id"]].drop_duplicates().head(10).to_string(index=False))

    print("\nImportant: frame/label matches are candidate correspondences.")
    print("A reliable mapping requires confirming colony provenance and segmentation identity.")


def inspect_colony(colony, prefix):
    section(f"COLONY: {colony.upper()}")

    annotation_path = RAW / "annotations" / f"2024-06-20_{colony}_manual_annotations.csv"
    tracking_path = RAW / "tracking" / f"{prefix}_morflowgenesis_output.csv"

    ann = pd.read_csv(annotation_path)
    tracking = load_tracking(tracking_path)

    inspect_annotations(ann)
    links, pairs = extract_lineages(ann)
    lengths = inspect_tracking_quality(tracking)
    events = inspect_event_semantics(tracking, lengths)
    mapped, ambiguous, fragments = map_tracks(tracking, ann)
    divisions = inspect_divisions(mapped, pairs, ambiguous, fragments, events)
    inspect_coordinates(tracking)

    return {"annotations": ann, "tracking": tracking, "links": links, "divisions": divisions}


def main():
    colony_data = {}

    for colony, prefix in COLONIES.items():
        colony_data[colony] = inspect_colony(colony, prefix)

    inspect_research_dataset(colony_data)

    section("FINAL INSPECTION SUMMARY")

    for colony, data in colony_data.items():
        divisions = data["divisions"]

        print(f"\n{colony.upper()}:")
        print("Original detections:", len(data["tracking"]))
        print("Original tracks:", data["tracking"]["track_id"].nunique())
        print("Annotated lineage links:", len(data["links"]))
        print("Recoverable binary divisions:", len(divisions))

        if not divisions.empty:
            valid_time = (divisions["gap_1"] > 0) & (divisions["gap_2"] > 0)
            unfragmented = (divisions[["mother_fragments", "daughter_1_fragments", "daughter_2_fragments"]] == 1).all(axis=1)
            event_valid = (divisions[["mother_breakdown", "daughter_1_formation", "daughter_2_formation"]] >= 0).all(axis=1)

            print("Positive temporal gaps:", valid_time.sum())
            print("Unfragmented divisions:", unfragmented.sum())
            print("Complete predicted event triplets:", event_valid.sum())
            print("All three conditions:", (valid_time & unfragmented & event_valid).sum())

    section("INVESTIGATION COMPLETE")


if __name__ == "__main__":
    main()
