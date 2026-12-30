from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"

TRACKS_FILE = DATA / "tracks.csv"
DIVISIONS_FILE = DATA / "divisions.csv"
OUTPUT_FILE = DATA / "candidate_mothers.csv"

MAX_EXAMPLES = 10


def identify_candidate_mothers(tracks):
    """
    Identify potential mothers using automated Morflowgenesis predictions
    """
    candidates = tracks.loc[tracks["breakdown_detected"] == 1].copy()

    candidates["predicted_nebd_frame"] = candidates["end_breakdown"]

    candidates["nebd_to_track_end"] = (candidates["end_index_sequence"] - candidates["predicted_nebd_frame"])

    candidates["nebd_within_track"] = (
        (candidates["predicted_nebd_frame"] >= candidates["start_index_sequence"]) &
        (candidates["predicted_nebd_frame"] <= candidates["end_index_sequence"])
    )

    candidates["single_detection_track"] = candidates["n_detections"] == 1

    candidates["mean_xy_displacement_per_frame"] = (candidates["displacement_xy"] / (candidates["duration_frames"] - 1).replace(0, np.nan))

    # These are diagnostics, not filters.
    # Retain all NEBD-positive tracks for subsequent analysis.
    candidates = candidates.sort_values(["colony", "predicted_nebd_frame", "original_id"]).reset_index(drop=True)

    inference_columns = [
        "colony",
        "original_id",
        "start_index_sequence",
        "end_index_sequence",
        "n_detections",
        "duration_frames",
        "start_centroid_x",
        "start_centroid_y",
        "start_centroid_z",
        "end_centroid_x",
        "end_centroid_y",
        "end_centroid_z",
        "start_volume",
        "end_volume",
        "volume_change",
        "volume_ratio",
        "displacement_xy",
        "start_formation",
        "end_breakdown",
        "predicted_nebd_frame",
        "nebd_to_track_end",
        "nebd_within_track",
        "single_detection_track",
        "mean_xy_displacement_per_frame"
    ]

    return candidates[inference_columns]


def evaluate_candidates(tracks, candidates, divisions):
    """
    Ground truth is used only after candidate selection.
    It does not change the candidate list.
    """
    print("\n" + "=" * 65)
    print("GROUND-TRUTH EVALUATION")
    print("=" * 65)

    for colony in sorted(tracks["colony"].unique()):
        colony_tracks = tracks[tracks["colony"] == colony]
        colony_candidates = candidates[candidates["colony"] == colony]
        colony_divisions = divisions[divisions["colony"] == colony]

        known_mothers = set(colony_divisions["mother_original"].astype(int))
        predicted_mothers = set(colony_candidates["original_id"].astype(int))

        true_positives = known_mothers & predicted_mothers
        missed_mothers = known_mothers - predicted_mothers
        other_candidates = predicted_mothers - known_mothers

        recall = len(true_positives) / len(known_mothers) if known_mothers else np.nan

        print(f"\nCOLONY: {colony.upper()}")
        print(f"Total automated tracks: {len(colony_tracks):,}")
        print(f"NEBD-positive candidate mothers: {len(colony_candidates):,}")
        print(f"Annotated binary-division mothers: {len(known_mothers):,}")
        print(f"Annotated mothers recovered: {len(true_positives):,}")
        print(f"Annotated mothers missed: {len(missed_mothers):,}")
        print(f"Recall on annotated mothers: {recall:.2%}")
        print(f"Additional NEBD-positive tracks: {len(other_candidates):,}")

        # Annotation diagnostics: never used to filter inference candidates.
        other = colony_candidates[
            colony_candidates["original_id"].isin(other_candidates)
        ].merge(
            colony_tracks[["original_id", "curated_id", "is_curated_terminal_segment"]],
            on="original_id",
            how="left",
            validate="one_to_one"
        )

        print("\nAdditional NEBD-positive track annotations:")
        print(f"Mapped to curated identities: {other['curated_id'].notna().sum():,}")
        print(f"Unmapped to curated identities: {other['curated_id'].isna().sum():,}")
        print(f"Curated terminal segments: {other['is_curated_terminal_segment'].sum():,}")

        if missed_mothers:
            print("\nMissed annotated mother IDs:")
            print(sorted(missed_mothers)[:MAX_EXAMPLES])


def report_candidate_properties(candidates):
    print("\n" + "=" * 65)
    print("INFERENCE CANDIDATE DIAGNOSTICS")
    print("=" * 65)

    for colony, group in candidates.groupby("colony"):
        print(f"\nCOLONY: {colony.upper()}")
        print(f"Candidate mothers: {len(group):,}")
        print(f"Single-detection tracks: {group['single_detection_track'].sum():,}")
        print(f"NEBD within observed track: {group['nebd_within_track'].sum():,}")
        print(f"NEBD outside observed track: {(~group['nebd_within_track']).sum():,}")

        print("\nTrack duration (frames):")
        print(group["duration_frames"].describe().round(2).to_string())

        print("\nNEBD-to-track-end offset (frames):")
        print(group["nebd_to_track_end"].describe().round(2).to_string())

        print("\nEndpoint volume:")
        print(group["end_volume"].describe().round(2).to_string())

        print("\nExample candidate mothers:")
        columns = [
            "original_id",
            "start_index_sequence",
            "end_index_sequence",
            "predicted_nebd_frame",
            "nebd_to_track_end",
            "n_detections"
        ]
        print(group[columns].head(MAX_EXAMPLES).to_string(index=False))


def main():
    tracks = pd.read_csv(TRACKS_FILE)
    divisions = pd.read_csv(DIVISIONS_FILE)

    # Stage 1: Inference without ground truth
    candidates = identify_candidate_mothers(tracks)

    candidates.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {OUTPUT_FILE}")
    print(f"Total candidate mothers: {len(candidates):,}")

    # Diagnostics using automated measurements only
    report_candidate_properties(candidates)

    # Separate evaluation against ground truth
    evaluate_candidates(tracks, candidates, divisions)


if __name__ == "__main__":
    main()
