from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"

COLONIES = {"small": "20200323_09_small", "medium": "20200323_06_medium"}

def inspect_colony(colony, prefix):
    tracking = pd.read_csv(RAW / "tracking" / f"{prefix}_morflowgenesis_output.csv")
    annotations = pd.read_csv(RAW / "annotations" / f"2024-06-20_{colony}_manual_annotations.csv")

    original = "morflowgenesis_track_id"
    merged = "merged_morflowgenesis_track_id"
    new = "track_id_newly_annotated_2023_segmentations"

    print(f"\n{'=' * 70}")
    print(f"COLONY: {colony.upper()}")
    print(f"{'=' * 70}")

    print("\nAUTOMATED TRACKING COLUMNS:")
    print(tracking.columns.tolist())

    print("\nMANUAL ANNOTATION COLUMNS:")
    print(annotations.columns.tolist())

    automated_ids = set(tracking["track_id"].dropna().astype(int))
    annotated_ids = set(annotations[original].dropna().astype(int))

    print("\nTRACK COVERAGE:")
    print(f"Automated track IDs: {len(automated_ids):,}")
    print(f"Original IDs in annotations: {len(annotated_ids):,}")
    print(f"Automated tracks with annotations: {len(automated_ids & annotated_ids):,}")
    print(f"Automated tracks without annotations: {len(automated_ids - annotated_ids):,}")
    print(f"Annotation IDs missing from tracking CSV: {len(annotated_ids - automated_ids):,}")

    merged_groups = annotations.groupby(merged)[original].nunique()
    fragmented = merged_groups[merged_groups > 1]

    print("\nTRACK MERGING:")
    print(f"Curated identities: {len(merged_groups):,}")
    print(f"Identities merging multiple original tracks: {len(fragmented):,}")
    print(f"Original tracks in merged identities: {int(fragmented.sum()):,}")
    print(f"Largest number of original tracks merged: {int(merged_groups.max())}")

    changed = annotations[annotations[original] != annotations[merged]]

    print("\nID COMPARISON:")
    print(f"Rows where original ID differs from merged ID: {len(changed):,}")
    print("\nExample changed mappings:")
    print(changed[[original, merged, new, "parent_id", "termination"]].head(15).to_string(index=False))

    print("\nTERMINATION LABELS:")
    print(annotations["termination"].value_counts(dropna=False).to_string())

    print("\nPARENT RELATIONSHIPS:")
    print(f"Rows with parent ID: {annotations['parent_id'].notna().sum():,}")
    print(f"Unique parent IDs: {annotations['parent_id'].dropna().nunique():,}")

    print("\nEXAMPLE MERGED IDENTITIES:")
    for curated_id in fragmented.head(5).index:
        rows = annotations[annotations[merged] == curated_id]
        print(f"\nCurated identity {curated_id}:")
        print(rows[[original, merged, "parent_id", "termination"]].to_string(index=False))


def main():
    for colony, prefix in COLONIES.items():
        inspect_colony(colony, prefix)


if __name__ == "__main__":
    main()
