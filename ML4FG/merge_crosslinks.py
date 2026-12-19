
from pathlib import Path
import pandas as pd
import numpy as np

input_dir = Path("data/normalized_crosslinks")
output_dir = Path("data/merged_crosslinks")
output_dir.mkdir(parents=True, exist_ok=True)

keys = ["chrom", "position", "strand"]

samples = {
    "WT1": "d7-rep1",
    "WT2": "d7-rep2",
    "WT3": "d7-rep3",
    "KO1": "ko-rep1",
    "KO2": "ko-rep2",
    "KO3": "ko-rep3"
}

frames = []
total_scores = {}

for sample, pattern in samples.items():

    matches = list(
        input_dir.glob(f"*{pattern}_normalized.tsv.gz")
    )

    assert len(matches) == 1, (
        f"Expected one file for {sample}"
    )

    file = matches[0]

    print(f"Loading {sample}: {file.name}")

    df = pd.read_csv(
        file,
        sep="\t",
        dtype={"chrom": str},
        usecols=keys + ["score", "CPM", "FDR_min"]
    )

    assert not df.duplicated(keys).any()

    total_scores[sample] = df["score"].sum()

    df = df.rename(columns={
        "score": f"{sample}_score",
        "CPM": f"{sample}_CPM",
        "FDR_min": f"{sample}_FDR"
    })

    df = df.set_index(keys)

    frames.append(df)

print("\nMerging six replicates...")

merged = pd.concat(
    frames,
    axis=1,
    join="outer"
).reset_index()

for sample in samples:

    for suffix in ["score", "CPM"]:
        col = f"{sample}_{suffix}"
        merged[col] = merged[col].fillna(0)

# Missing FDR values remain NaN:
# no crosslink was observed in that replicate.

wt = ["WT1", "WT2", "WT3"]
ko = ["KO1", "KO2", "KO3"]

wt_scores = [f"{s}_score" for s in wt]
ko_scores = [f"{s}_score" for s in ko]

wt_cpms = [f"{s}_CPM" for s in wt]
ko_cpms = [f"{s}_CPM" for s in ko]

# Replicate reproducibility
merged["WT_support"] = (
    merged[wt_scores] > 0
).sum(axis=1)

merged["KO_support"] = (
    merged[ko_scores] > 0
).sum(axis=1)

# Total raw scores
merged["WT_total_score"] = (
    merged[wt_scores].sum(axis=1)
)

merged["KO_total_score"] = (
    merged[ko_scores].sum(axis=1)
)

# Mean normalized signals
merged["WT_mean_CPM"] = (
    merged[wt_cpms].mean(axis=1)
)

merged["KO_mean_CPM"] = (
    merged[ko_cpms].mean(axis=1)
)

# Depth-weighted pooled signals
merged["WT_pooled_CPM"] = (
    merged["WT_total_score"]
    / sum(total_scores[s] for s in wt)
    * 1e6
)

merged["KO_pooled_CPM"] = (
    merged["KO_total_score"]
    / sum(total_scores[s] for s in ko)
    * 1e6
)

# Exploratory enrichment score
merged["log2_WT_KO"] = np.log2(
    (merged["WT_pooled_CPM"] + 1)
    / (merged["KO_pooled_CPM"] + 1)
)

# Count WT replicates with at least one
# annotation-specific FDR <= 0.05
wt_fdr = [f"{s}_FDR" for s in wt]

merged["WT_significant_support"] = (
    merged[wt_fdr] <= 0.05
).sum(axis=1)

print("\n========== SUMMARY ==========")

print(f"Total genomic positions: {len(merged):,}")

print("\nWT replicate support:")
print(
    merged["WT_support"]
    .value_counts()
    .sort_index()
)

print("\nKO replicate support:")
print(
    merged["KO_support"]
    .value_counts()
    .sort_index()
)

print("\nWT significant support:")
print(
    merged["WT_significant_support"]
    .value_counts()
    .sort_index()
)

print("\nWT/KO overlap:")

for n in [1, 2, 3]:

    subset = merged[merged["WT_support"] >= n]

    print(f"\nWT support >= {n}")
    print(f"Total positions: {len(subset):,}")

    print(
        "Detected in any KO:",
        f"{(subset['KO_support'] > 0).sum():,}"
    )

    print(
        "Not detected in KO:",
        f"{(subset['KO_support'] == 0).sum():,}"
    )

    print(
        "WT significant support >= 2:",
        f"{(subset['WT_significant_support'] >= 2).sum():,}"
    )

print("\nSaving merged matrix...")

merged.to_csv(
    output_dir / "crosslink_matrix.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

print("\nMerging completed.")
