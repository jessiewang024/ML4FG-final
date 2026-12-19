from pathlib import Path
from collections import defaultdict
import gzip
import re
import pandas as pd

base = Path(__file__).resolve().parents[2]

expression_dir = base / "revision/data/CD8_expression"
results_dir = base / "revision/results"
gtf_file = base / "reference/mouse_mm10.gtf.gz"

FPKM_THRESHOLD = 1.0
MIN_REPLICATES = 2

files = sorted(expression_dir.glob("*.fpkm.txt.gz"))

if len(files) != 3:
    raise ValueError("Expected exactly three WT RNA-seq replicates.")

# Step 1: Read expression data from each replicate

expression = []

for i, file in enumerate(files, start=1):

    df = pd.read_csv(file, sep="\t")

    df["FPKM"] = pd.to_numeric(
        df["FPKM"], errors="coerce"
    )

    df = df[
        (df["status"] == "OK") &
        (df["condition"] == "WT_Stim") &
        df["gene_short_name"].notna() &
        (df["gene_short_name"] != "-") &
        df["FPKM"].notna() &
        (df["FPKM"] >= 0)
    ].copy()

    gene_expression = (
        df.groupby("gene_short_name")["FPKM"]
        .max()
        .rename(f"FPKM_rep{i}")
    )

    expression.append(gene_expression)

    print(f"Replicate {i}: {file.name}")
    print(f"Valid gene names: {len(gene_expression):,}")

# Step 2: Combine replicates

combined = pd.concat(expression, axis=1)

rep_cols = [
    "FPKM_rep1",
    "FPKM_rep2",
    "FPKM_rep3"
]

combined["n_expressed_replicates"] = (
    combined[rep_cols] >= FPKM_THRESHOLD
).sum(axis=1)

expressed = combined[
    combined["n_expressed_replicates"] >= MIN_REPLICATES
].copy()

expressed = expressed.reset_index()

print("\nGenes passing expression filter:",
      len(expressed))

# Step 3: Map gene names to Ensembl gene IDs

gene_mapping = defaultdict(set)

with gzip.open(gtf_file, "rt") as f:

    for line in f:

        if line.startswith("#"):
            continue

        fields = line.rstrip("\n").split("\t")

        if len(fields) != 9 or fields[2] != "gene":
            continue

        attributes = fields[8]

        gene_id = re.search(
            r'gene_id "([^"]+)"', attributes
        )

        gene_name = re.search(
            r'gene_name "([^"]+)"', attributes
        )

        if gene_id and gene_name:

            gene_mapping[gene_name.group(1)].add(
                gene_id.group(1)
            )

unique_mapping = {
    name: next(iter(ids))
    for name, ids in gene_mapping.items()
    if len(ids) == 1
}

expressed["Gene_ID"] = (
    expressed["gene_short_name"].map(unique_mapping)
)

mapped = expressed.dropna(
    subset=["Gene_ID"]
).copy()

mapped = mapped.rename(
    columns={"gene_short_name": "Gene_name"}
)

mapped = mapped[
    ["Gene_ID", "Gene_name"] +
    rep_cols +
    ["n_expressed_replicates"]
]

# Step 4: Save results

output = results_dir / "CD8_expressed_genes.tsv"

mapped.to_csv(output, sep="\t", index=False)

print("\nExpression filtering summary:")
print("Genes passing FPKM filter:", len(expressed))
print("Uniquely mapped genes:", len(mapped))
print("Unmapped or ambiguous genes:",
      len(expressed) - len(mapped))

print("\nReplicate support:")
print(mapped["n_expressed_replicates"].value_counts())

print("\nSaved:", output)