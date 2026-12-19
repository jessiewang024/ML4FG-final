
from pathlib import Path
import pandas as pd

input_dir = Path("data/deduplicated_crosslinks")
output_dir = Path("data/normalized_crosslinks")
output_dir.mkdir(parents=True, exist_ok=True)

files = sorted(input_dir.glob("*_dedup.tsv.gz"))

assert len(files) == 6, f"Expected 6 files, found {len(files)}"

summary = []

for file in files:
    print(f"\nProcessing: {file.name}")

    df = pd.read_csv(
        file,
        sep="\t",
        compression="gzip"
    )

    assert df["score"].notna().all()
    assert (df["score"] >= 0).all()

    total_score = df["score"].sum()
    assert total_score > 0

    # CPM normalization
    df["CPM"] = df["score"] / total_score * 1e6

    sample = file.name.split("_mapped")[0]

    group = "WT" if "-d7-" in sample else "KO"

    output_name = f"{sample}_normalized.tsv.gz"

    df.to_csv(
        output_dir / output_name,
        sep="\t",
        index=False,
        compression="gzip"
    )

    summary.append({
        "sample": sample,
        "group": group,
        "unique_positions": len(df),
        "total_score": total_score,
        "normalization_factor": 1e6 / total_score,
        "total_CPM": df["CPM"].sum(),
        "median_CPM": df["CPM"].median(),
        "max_CPM": df["CPM"].max()
    })

    print(f"Group: {group}")
    print(f"Unique positions: {len(df):,}")
    print(f"Total score: {total_score:,}")
    print(f"Total CPM: {df['CPM'].sum():,.2f}")
    print(f"Median CPM: {df['CPM'].median():.6f}")
    print(f"Max CPM: {df['CPM'].max():.6f}")

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    output_dir / "normalization_summary.csv",
    index=False
)

print("\n========== SUMMARY ==========")
print(summary_df.to_string(index=False))

print("\nNormalization completed.")
