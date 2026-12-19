from pathlib import Path
from collections import defaultdict
import gzip
import re

import pandas as pd
from pyfaidx import Fasta

base = Path(__file__).resolve().parents[1]
project = base.parent
results = base / "results_unfiltered"
old_results = base / "results"

MIN_LENGTH = 101

# Load CD8-expressed genes

expressed = pd.read_csv(
    old_results / "CD8_expressed_genes.tsv",
    sep="\t"
)

expressed_ids = set(expressed["Gene_ID"])

gene_names = dict(zip(
    expressed["Gene_ID"],
    expressed["Gene_name"]
))

# Load experimental targets

targets = pd.read_csv(
    old_results / "author_target_genes.tsv",
    sep="\t"
)

target_ids = set(targets["Gene_ID"])

new_targets = pd.read_csv(
    results / "new_experimental_target_genes.tsv",
    sep="\t"
)

new_target_ids = set(new_targets["Gene_ID"])

# Identify genes previously seen by the CNN

dataset = pd.read_csv(
    results / "provisional_AU_matched_dataset.tsv",
    sep="\t"
)

assert dataset.groupby(
    "Gene_ID"
)["split"].nunique().max() == 1

gene_split = (
    dataset[["Gene_ID", "split"]]
    .drop_duplicates()
    .set_index("Gene_ID")["split"]
    .to_dict()
)

# Load reference genome

print("Loading reference genome...")

genome = Fasta(
    str(
        project / "reference" /
        "Mus_musculus.GRCm38.dna.toplevel.fa"
    )
)

gtf_file = (
    project / "reference" / "mouse_mm10.gtf.gz"
)

canonical = set(
    [str(i) for i in range(1, 20)]
    + ["X", "Y", "MT"]
)

regions = defaultdict(set)

# Read 3' UTR annotation

print("Reading 3' UTR annotations...")

with gzip.open(gtf_file, "rt") as handle:

    for line in handle:

        if line.startswith("#"):
            continue

        fields = line.rstrip("\n").split("\t")

        if len(fields) != 9:
            continue

        chrom, _, feature, start, end, _, strand, _, attrs = fields

        if feature.lower() not in {
            "three_prime_utr", "3utr"
        }:
            continue

        chrom = chrom.removeprefix("chr")

        if chrom == "M":
            chrom = "MT"

        if chrom not in canonical:
            continue

        match = re.search(
            r'gene_id "([^"]+)"', attrs
        )

        if match is None:
            continue

        gene_id = match.group(1)

        if gene_id not in expressed_ids:
            continue

        regions[gene_id].add((
            chrom,
            int(start),
            int(end),
            strand
        ))

# Calculate non-redundant UTR length

def union_length(intervals):

    groups = defaultdict(list)

    for chrom, start, end, strand in intervals:
        groups[(chrom, strand)].append((start, end))

    total = 0

    for intervals in groups.values():

        current_start = None
        current_end = None

        for start, end in sorted(intervals):

            if current_start is None:
                current_start = start
                current_end = end

            elif start <= current_end + 1:
                current_end = max(current_end, end)

            else:
                total += current_end - current_start + 1
                current_start = start
                current_end = end

        if current_start is not None:
            total += current_end - current_start + 1

    return total

# Extract strand-aware RNA sequences

complement = str.maketrans(
    "ACGTN", "TGCAN"
)

region_rows = []
gene_rows = []

print("Extracting candidate sequences...")

for gene_id, intervals in sorted(regions.items()):

    n_regions = 0

    for chrom, start, end, strand in sorted(intervals):

        length = end - start + 1

        if length < MIN_LENGTH:
            continue

        sequence = str(
            genome[chrom][start - 1:end]
        ).upper()

        assert len(sequence) == length

        if strand == "-":
            sequence = sequence.translate(
                complement
            )[::-1]

        sequence = sequence.replace("T", "U")

        region_rows.append({
            "Gene_ID": gene_id,
            "Gene_name": gene_names[gene_id],
            "chromosome": chrom,
            "start": start,
            "end": end,
            "strand": strand,
            "length": length,
            "sequence": sequence
        })

        n_regions += 1

    if n_regions == 0:
        continue

    split = gene_split.get(
        gene_id, "unseen"
    )

    gene_rows.append({
        "Gene_ID": gene_id,
        "Gene_name": gene_names[gene_id],
        "UTR_length": union_length(intervals),
        "n_eligible_regions": n_regions,
        "experimental_target": int(
            gene_id in target_ids
        ),
        "high_confidence_target": int(
            gene_id in new_target_ids
        ),
        "CNN_dataset_split": split,
        "seen_during_model_development": int(
            split in {"train", "validation"}
        )
    })

assert gene_rows, "No eligible genes found."

region_df = pd.DataFrame(region_rows)
gene_df = pd.DataFrame(gene_rows)

region_file = (
    results / "candidate_3utr_sequences.tsv"
)

gene_file = (
    results / "candidate_gene_metadata.tsv"
)

region_df.to_csv(
    region_file,
    sep="\t",
    index=False
)

gene_df.to_csv(
    gene_file,
    sep="\t",
    index=False
)

print("\nCandidate gene summary:")

print("CD8 expressed genes:", len(expressed_ids))
print("Eligible candidate genes:", len(gene_df))
print("Eligible UTR regions:", len(region_df))

print(
    "Experimental targets:",
    gene_df["experimental_target"].sum()
)

print("\nPrevious CNN dataset membership:")

print(
    gene_df["CNN_dataset_split"].value_counts()
)

print("\nUTR length distribution:")

print(gene_df["UTR_length"].describe())

print("\nSaved:")
print(region_file)
print(gene_file)