
from pathlib import Path
import pandas as pd
import numpy as np

input_file = Path(
    "data/merged_crosslinks/crosslink_matrix.tsv.gz"
)

output_dir = Path("data/binding_candidates")
output_dir.mkdir(parents=True, exist_ok=True)

columns = [
    "chrom", "position", "strand",
    "WT_support", "KO_support",
    "WT_significant_support",
    "WT_total_score", "KO_total_score",
    "WT_mean_CPM", "KO_mean_CPM",
    "WT_pooled_CPM", "KO_pooled_CPM",
    "WT1_score", "WT2_score", "WT3_score",
    "KO1_score", "KO2_score", "KO3_score",
    "WT1_CPM", "WT2_CPM", "WT3_CPM",
    "KO1_CPM", "KO2_CPM", "KO3_CPM"
]

print("Loading merged crosslink matrix...")

df = pd.read_csv(
    input_file,
    sep="\t",
    dtype={"chrom": str},
    usecols=columns
)

# Candidate definitions
reproducible = df["WT_support"] >= 2
significant = df["WT_significant_support"] >= 2
no_ko = df["KO_support"] == 0

# Exploratory WT/KO enrichment
df["pooled_fold_change"] = (
    (df["WT_pooled_CPM"] + 1)
    / (df["KO_pooled_CPM"] + 1)
)

df["mean_fold_change"] = (
    (df["WT_mean_CPM"] + 1)
    / (df["KO_mean_CPM"] + 1)
)

# Sensitivity analysis excluding low-coverage KO2
df["KO_mean_CPM_without_KO2"] = (
    df[["KO1_CPM", "KO3_CPM"]].mean(axis=1)
)

df["fold_change_without_KO2"] = (
    (df["WT_mean_CPM"] + 1)
    / (df["KO_mean_CPM_without_KO2"] + 1)
)

strategies = {
    "A_reproducible": reproducible,

    "B_reproducible_no_KO":
        reproducible & no_ko,

    "C_significant":
        significant,

    "C1_significant_no_KO":
        significant & no_ko,

    "C2_significant_pooled_FC2":
        significant & (df["pooled_fold_change"] >= 2),

    "C3_significant_pooled_FC4":
        significant & (df["pooled_fold_change"] >= 4),

    "C4_significant_mean_FC2":
        significant & (df["mean_fold_change"] >= 2),

    "C5_significant_mean_FC2_without_KO2":
        significant & (
            df["fold_change_without_KO2"] >= 2
        )
}

summary = []

print("\n========== FILTERING STRATEGIES ==========")

for name, mask in strategies.items():

    subset = df.loc[mask]

    result = {
        "strategy": name,
        "n_positions": len(subset),
        "detected_in_KO": int(
            (subset["KO_support"] > 0).sum()
        ),
        "not_detected_in_KO": int(
            (subset["KO_support"] == 0).sum()
        ),
        "median_WT_score": subset[
            "WT_total_score"
        ].median(),
        "median_WT_CPM": subset[
            "WT_pooled_CPM"
        ].median(),
        "median_KO_CPM": subset[
            "KO_pooled_CPM"
        ].median()
    }

    summary.append(result)

    print(f"\n{name}")
    print(f"Positions: {len(subset):,}")
    print(
        f"Detected in KO: "
        f"{result['detected_in_KO']:,}"
    )
    print(
        f"Not detected in KO: "
        f"{result['not_detected_in_KO']:,}"
    )

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    output_dir / "filtering_summary.csv",
    index=False
)

# Save significant candidates for further analysis
df.loc[significant].to_csv(
    output_dir / "significant_WT_candidates.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

# Save every detected WT position.
# These will be used to exclude observed
# crosslinks during negative sample selection.
df.loc[
    df["WT_support"] >= 1,
    ["chrom", "position", "strand"]
].to_csv(
    output_dir / "all_detected_WT_positions.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

print("\n========== SUMMARY ==========")
print(summary_df.to_string(index=False))

print("\nAnalysis completed.")
