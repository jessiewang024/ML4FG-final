
from pathlib import Path
import pandas as pd

input_dir = Path("data/unfiltered_crosslinks")
output_dir = Path("data/deduplicated_crosslinks")
output_dir.mkdir(parents=True, exist_ok=True)

keys = ["chrom", "position", "strand"]
summary = []

files = sorted(input_dir.glob("*.tsv.gz"))

assert len(files) == 6, f"Expected 6 files, found {len(files)}"

for file in files:
    print(f"\nProcessing: {file.name}")

    # Files are already decompressed despite the .gz extension
    df = pd.read_csv(
        file,
        sep="\t",
        compression=None,
        low_memory=False
    )

    df["score"] = pd.to_numeric(df["score"], errors="raise")
    df["FDR"] = pd.to_numeric(df["FDR"], errors="raise")

    n_original = len(df)

    # Check duplicated genomic positions
    duplicated = df[df.duplicated(keys, keep=False)]

    # Verify that scores agree across duplicated rows
    inconsistent = (
        duplicated.groupby(keys)["score"]
        .nunique()
        .gt(1)
        .sum()
    )

    print(f"Original records: {n_original:,}")
    print(f"Inconsistent score positions: {inconsistent:,}")

    if inconsistent > 0:
        raise ValueError(
            f"Inconsistent duplicate scores in {file.name}"
        )

    # Keep one score per genomic position.
    # Preserve the range of gene-specific FDR values.
    dedup = (
        df.groupby(keys, as_index=False, sort=False)
        .agg(
            score=("score", "first"),
            FDR_min=("FDR", "min"),
            FDR_max=("FDR", "max"),
            annotation_count=("FDR", "size")
        )
    )

    n_unique = len(dedup)
    n_removed = n_original - n_unique
    total_score = dedup["score"].sum()

    output_name = file.name.replace(
        ".tsv.gz", "_dedup.tsv.gz"
    )

    dedup.to_csv(
        output_dir / output_name,
        sep="\t",
        index=False,
        compression="gzip"
    )

    print(f"Unique positions: {n_unique:,}")
    print(f"Duplicates removed: {n_removed:,}")
    print(f"Total score: {total_score:,}")

    summary.append({
        "sample": file.name.split("_mapped")[0],
        "original_records": n_original,
        "unique_positions": n_unique,
        "duplicates_removed": n_removed,
        "inconsistent_scores": inconsistent,
        "total_score": total_score
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    output_dir / "deduplication_summary.csv",
    index=False
)

print("\n========== SUMMARY ==========")
print(summary_df.to_string(index=False))
print("\nDeduplication completed.")
