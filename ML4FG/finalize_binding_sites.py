
from pathlib import Path
import pandas as pd

input_dir = Path("data/binding_candidates")
output_dir = Path("data/final_binding_sites")
output_dir.mkdir(parents=True, exist_ok=True)

keys = ["chrom", "position", "strand"]

df = pd.read_csv(
    input_dir / "significant_WT_candidates.tsv.gz",
    sep="\t",
    dtype={"chrom": str}
)

assert not df.duplicated(keys).any()

# Main analysis: conservative positive candidates
positive = df[
    (df["WT_significant_support"] >= 2)
    & (df["KO_support"] == 0)
].copy()

# Alternative definition for sensitivity analysis
alternative = df[
    (df["WT_significant_support"] >= 2)
    & (df["pooled_fold_change"] >= 2)
].copy()

# All detected WT positions for negative exclusion
exclusion = pd.read_csv(
    input_dir / "all_detected_WT_positions.tsv.gz",
    sep="\t",
    dtype={"chrom": str}
)

assert not exclusion.duplicated(keys).any()

positive.to_csv(
    output_dir / "positive_candidates_C1.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

alternative.to_csv(
    output_dir / "positive_candidates_C2.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

exclusion.to_csv(
    output_dir / "negative_exclusion_positions.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

print("\n========== FINAL SUMMARY ==========")

print(f"Main positive candidates: {len(positive):,}")
print(f"Alternative candidates: {len(alternative):,}")
print(f"Negative exclusion positions: {len(exclusion):,}")

print("\nPositive candidates by chromosome:")
print(positive["chrom"].value_counts().to_string())

print("\nExample positive candidates:")
print(positive[keys].head(10).to_string(index=False))

print("\nFinal candidate export completed.")
