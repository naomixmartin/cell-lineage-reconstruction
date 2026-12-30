from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"

MAX_TIME_GAP = 20
MAX_XY_DISTANCE = 500
MAX_DAUGHTERS = 20


def generate_candidates(tracks, mothers):
    edges, pairs = [], []

    for colony, colony_mothers in mothers.groupby("colony"):
        colony_tracks = tracks[tracks["colony"] == colony].copy()
        track_lookup = colony_tracks.set_index("original_id")

        print(f"\nProcessing {colony}: {len(colony_mothers):,} mother candidates")

        for mother in colony_mothers.itertuples(index=False):
            mother_id = mother.original_id

            if mother_id not in track_lookup.index:
                continue

            m = track_lookup.loc[mother_id]
            mother_end = m["end_index_sequence"]

            eligible = colony_tracks[
                (colony_tracks["original_id"] != mother_id) &
                (colony_tracks["start_index_sequence"] > mother_end) &
                (colony_tracks["start_index_sequence"] <= mother_end + MAX_TIME_GAP)
                ].copy()

            if eligible.empty:
                continue

            eligible["distance_xy"] = np.hypot(eligible["start_centroid_x"] - m["end_centroid_x"], eligible["start_centroid_y"] - m["end_centroid_y"])
            eligible = eligible[eligible["distance_xy"] <= MAX_XY_DISTANCE].nsmallest(MAX_DAUGHTERS, "distance_xy")

            if eligible.empty:
                continue

            daughters = list(eligible.itertuples(index=False))

            for d in daughters:
                edges.append({
                    "colony": colony, "mother_id": mother_id, "daughter_id": d.original_id,
                    "time_gap": d.start_index_sequence - mother_end, "distance_xy": d.distance_xy,
                    "mother_end_frame": mother_end, "daughter_start_frame": d.start_index_sequence,
                    "mother_end_volume": m["end_volume"], "daughter_start_volume": d.start_volume,
                    "daughter_start_formation": d.start_formation
                })

            for d1, d2 in combinations(daughters, 2):
                sister_distance = np.hypot(d1.start_centroid_x - d2.start_centroid_x, d1.start_centroid_y - d2.start_centroid_y)
                midpoint_x = (d1.start_centroid_x + d2.start_centroid_x) / 2
                midpoint_y = (d1.start_centroid_y + d2.start_centroid_y) / 2
                midpoint_distance = np.hypot(midpoint_x - m["end_centroid_x"], midpoint_y - m["end_centroid_y"])
                mother_volume = m["end_volume"]
                daughter_volume_sum = d1.start_volume + d2.start_volume
                v_min = min(d1.start_volume, d2.start_volume)
                v_max = max(d1.start_volume, d2.start_volume)

                pairs.append({
                    "colony": colony, "mother_id": mother_id,
                    "daughter_1_id": min(d1.original_id, d2.original_id),
                    "daughter_2_id": max(d1.original_id, d2.original_id),
                    "mother_d1_distance_xy": d1.distance_xy, "mother_d2_distance_xy": d2.distance_xy,
                    "sister_distance_xy": sister_distance, "midpoint_distance_xy": midpoint_distance,
                    "d1_time_gap": d1.start_index_sequence - mother_end,
                    "d2_time_gap": d2.start_index_sequence - mother_end,
                    "daughter_start_gap": abs(d1.start_index_sequence - d2.start_index_sequence),
                    "mother_end_volume": mother_volume,
                    "daughter_1_volume": d1.start_volume, "daughter_2_volume": d2.start_volume,
                    "daughter_volume_ratio": v_min / v_max if v_max > 0 else np.nan,
                    "combined_volume_ratio": daughter_volume_sum / mother_volume if mother_volume > 0 else np.nan,
                    "daughter_1_formation": d1.start_formation, "daughter_2_formation": d2.start_formation
                })

    return pd.DataFrame(edges), pd.DataFrame(pairs)


def evaluate_recall(edges, pairs, divisions, mothers, tracks):
    print("\n" + "=" * 60)
    print("GROUND-TRUTH CANDIDATE RECALL")
    print("=" * 60)

    mother_keys = set(zip(mothers["colony"], mothers["original_id"]))
    edge_cols = ["colony", "mother_id", "daughter_id"]
    pair_cols = ["colony", "mother_id", "daughter_1_id", "daughter_2_id"]
    edge_keys = set(edges[edge_cols].itertuples(index=False, name=None)) if not edges.empty else set()
    pair_keys = set(pairs[pair_cols].itertuples(index=False, name=None)) if not pairs.empty else set()
    track_lookup = tracks.set_index(["colony", "original_id"])

    results = []

    for d in divisions.itertuples(index=False):
        daughter_ids = sorted([d.daughter_1_original, d.daughter_2_original])
        mother_key = (d.colony, d.mother_original)
        mother_found = mother_key in mother_keys
        daughter_1_found = (d.colony, d.mother_original, daughter_ids[0]) in edge_keys
        daughter_2_found = (d.colony, d.mother_original, daughter_ids[1]) in edge_keys
        recovered = (d.colony, d.mother_original, daughter_ids[0], daughter_ids[1]) in pair_keys

        time_gaps, distances = [], []

        if mother_key in track_lookup.index:
            m = track_lookup.loc[mother_key]

            for daughter_id in daughter_ids:
                daughter_key = (d.colony, daughter_id)

                if daughter_key in track_lookup.index:
                    daughter = track_lookup.loc[daughter_key]
                    time_gaps.append(daughter["start_index_sequence"] - m["end_index_sequence"])
                    distances.append(np.hypot(daughter["start_centroid_x"] - m["end_centroid_x"], daughter["start_centroid_y"] - m["end_centroid_y"]))

        results.append({
            "colony": d.colony, "mother_id": d.mother_original,
            "daughter_1_id": daughter_ids[0], "daughter_2_id": daughter_ids[1],
            "mother_found": mother_found, "daughter_1_found": daughter_1_found,
            "daughter_2_found": daughter_2_found, "recovered": recovered,
            "max_true_time_gap": max(time_gaps) if time_gaps else np.nan,
            "max_true_distance_xy": max(distances) if distances else np.nan
        })

    results = pd.DataFrame(results)

    for colony, group in results.groupby("colony"):
        recovered = group["recovered"].sum()
        print(f"{colony}: {recovered:,}/{len(group):,} ({recovered / len(group):.2%})")

    recovered = results["recovered"].sum()
    total = len(results)
    print(f"\nOverall: {recovered:,}/{total:,} ({recovered / total:.2%})")
    print(f"Mothers found: {results['mother_found'].sum():,}/{total:,}")
    print(f"Both daughters found: {(results['daughter_1_found'] & results['daughter_2_found']).sum():,}/{total:,}")

    print("\nGROUND-TRUTH TIME GAPS (frames):")
    print(results["max_true_time_gap"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_string())

    print("\nGROUND-TRUTH MAXIMUM XY DISTANCES (pixels):")
    print(results["max_true_distance_xy"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_string())

    results.to_csv(PROCESSED / "candidate_recall.csv", index=False)


def main():
    tracks = pd.read_csv(PROCESSED / "tracks.csv")
    mothers = pd.read_csv(PROCESSED / "candidate_mothers.csv")
    divisions = pd.read_csv(PROCESSED / "divisions.csv")

    print("=" * 60)
    print("DAUGHTER CANDIDATE GENERATION")
    print("=" * 60)
    print(f"Maximum time gap: {MAX_TIME_GAP} frames")
    print(f"Maximum XY distance: {MAX_XY_DISTANCE} pixels")
    print(f"Maximum daughters per mother: {MAX_DAUGHTERS}")
    print(f"Total tracks: {len(tracks):,}")
    print(f"Mother candidates: {len(mothers):,}")

    edges, pairs = generate_candidates(tracks, mothers)

    edges.to_csv(PROCESSED / "daughter_candidates.csv", index=False)
    pairs.to_csv(PROCESSED / "daughter_pairs.csv", index=False)

    print("\n" + "=" * 60)
    print("CANDIDATE GENERATION RESULTS")
    print("=" * 60)
    print(f"Daughter candidate edges: {len(edges):,}")
    print(f"Daughter candidate pairs: {len(pairs):,}")

    if not edges.empty:
        print(f"Mothers with daughters: {edges[['colony', 'mother_id']].drop_duplicates().shape[0]:,}")
        print("\nTime gap distribution:")
        print(edges["time_gap"].describe().to_string())
        print("\nXY distance distribution:")
        print(edges["distance_xy"].describe().to_string())

    if not pairs.empty:
        print("\nPairs by colony:")
        print(pairs.groupby("colony").size().to_string())

    evaluate_recall(edges, pairs, divisions, mothers, tracks)


if __name__ == "__main__":
    main()
