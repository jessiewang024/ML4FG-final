
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent

output_dir = base / "revision/results_unfiltered"
output_dir.mkdir(parents=True, exist_ok=True)

sites = pd.read_csv(
    base / "data/mapped_3utr/C1_3utr_site_gene_pairs.tsv.gz",
    sep="\t"
)

expressed = pd.read_csv(
    base / "revision/results/CD8_expressed_genes.tsv",
    sep="\t"
)

keys = ["Chromosome", "Start", "End", "Strand"]

print("Original site-gene pairs:", len(sites))
print("Original unique sites:",
      len(sites.drop_duplicates(keys)))
print("Original unique genes:",
      sites["gene_id"].nunique())

# Remove ambiguous gene assignments
gene_counts = sites.groupby(
    keys, observed=True
)["gene_id"].transform("nunique")

sites = sites[gene_counts == 1].copy()

print("\nAfter ambiguous gene exclusion:")
print("Sites:", len(sites))

# Restrict to CD8-expressed genes
expressed_ids = set(expressed["Gene_ID"])

sites = sites[
    sites["gene_id"].isin(expressed_ids)
].copy()

print("\nAfter CD8 expression filtering:")
print("Sites:", len(sites))
print("Genes:", sites["gene_id"].nunique())

# Convert to the previous pipeline's format
output = pd.DataFrame({
    "chromosome": sites["Chromosome"],
    "position": sites["Start"] + 1,
    "strand": sites["Strand"],
    "Gene_name": sites["gene_name"],
    "Gene_ID": sites["gene_id"],
    "Feature": "UTR3",
    "nReplicates": sites["WT_significant_support"],
    "WT_detected_replicates": sites["WT_support"],
    "sum_score": sites["WT_total_score"],
    "KO_support": sites["KO_support"]
})

assert not output.duplicated(
    ["chromosome", "position", "strand"]
).any()

assert (output["KO_support"] == 0).all()
assert (output["nReplicates"] >= 2).all()

output_file = (
    output_dir / "new_positive_3utr_sites.tsv"
)

output.to_csv(
    output_file,
    sep="\t",
    index=False
)

print("\n========== FINAL SUMMARY ==========")
print("Positive sites:", len(output))
print("Unique genes:", output["Gene_ID"].nunique())

print("\nExample rows:")
print(output.head().to_string(index=False))

print("\nSaved:", output_file)
