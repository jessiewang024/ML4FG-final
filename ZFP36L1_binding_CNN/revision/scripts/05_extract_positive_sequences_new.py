from pathlib import Path
from collections import defaultdict, Counter
import gzip
import re
import pandas as pd
from pyfaidx import Fasta

base = Path(__file__).resolve().parents[2]

fasta_file = (
    base / "reference/Mus_musculus.GRCm38.dna.toplevel.fa"
)

gtf_file = base / "reference/mouse_mm10.gtf.gz"

positive_file = (
    base / "revision/results_unfiltered/new_positive_3utr_sites.tsv"
)

output_file = (
    base / "revision/results_unfiltered/positive_sequences.tsv"
)

WINDOW_SIZE = 101
FLANK = WINDOW_SIZE // 2


# Step 1: Standardize chromosome names

def normalize_chrom(chrom):
    chrom = str(chrom).removeprefix("chr")
    return "MT" if chrom == "M" else chrom


# Step 2: Load reference genome

print("Loading reference genome...")

genome = Fasta(
    str(fasta_file),
    as_raw=True,
    sequence_always_upper=True
)

print("Reference genome loaded.")


# Step 3: Load 3' UTR annotations

print("Loading 3' UTR annotations...")

utr_regions = defaultdict(set)

with gzip.open(gtf_file, "rt") as f:

    for line in f:

        if line.startswith("#"):
            continue

        fields = line.rstrip("\n").split("\t")

        if len(fields) != 9:
            continue

        if fields[2].lower() not in {
            "three_prime_utr", "3utr", "utr3"
        }:
            continue

        gene_match = re.search(
            r'gene_id "([^"]+)"', fields[8]
        )

        if gene_match is None:
            continue

        gene_id = gene_match.group(1)
        chrom = normalize_chrom(fields[0])
        strand = fields[6]

        start = int(fields[3])
        end = int(fields[4])

        key = (gene_id, chrom, strand)

        utr_regions[key].add((start, end))

if not utr_regions:
    raise ValueError("No 3' UTR annotations found.")

print("Gene-chromosome-strand groups:",
      len(utr_regions))


# Step 4: Load positive binding sites

sites = pd.read_csv(positive_file, sep="\t")

print("Total input positive sites:", len(sites))

results = []
excluded = Counter()

complement = str.maketrans("ACGT", "TGCA")


# Step 5: Extract RNA sequence windows

for row in sites.to_dict("records"):

    chrom = normalize_chrom(row["chromosome"])

    position = int(row["position"])
    strand = row["strand"]
    gene_id = row["Gene_ID"]

    if strand not in {"+", "-"}:
        excluded["Invalid strand"] += 1
        continue

    # Convert 1-based binding position to window

    start = position - FLANK
    end = position + FLANK

    if chrom not in genome:
        excluded["Chromosome not found"] += 1
        continue

    if start < 1 or end > len(genome[chrom]):
        excluded["Outside chromosome"] += 1
        continue

    # Require the entire window to lie within
    # a single annotated 3' UTR interval

    key = (gene_id, chrom, strand)

    regions = utr_regions.get(key, [])

    if not any(
        utr_start <= start and end <= utr_end
        for utr_start, utr_end in regions
    ):
        excluded["Outside continuous 3' UTR"] += 1
        continue

    # FASTA uses 0-based, half-open slicing

    sequence = str(
        genome[chrom][start - 1:end]
    ).upper()

    if len(sequence) != WINDOW_SIZE:
        excluded["Incorrect sequence length"] += 1
        continue

    if not set(sequence).issubset({"A", "C", "G", "T"}):
        excluded["Ambiguous nucleotide"] += 1
        continue

    # Orient sequences in the RNA 5' to 3' direction

    if strand == "-":
        sequence = sequence.translate(complement)[::-1]

    # Convert DNA sequence to RNA sequence

    rna_sequence = sequence.replace("T", "U")

    au_content = (
        rna_sequence.count("A") +
        rna_sequence.count("U")
    ) / WINDOW_SIZE

    results.append({
        **row,
        "window_start": start,
        "window_end": end,
        "sequence": rna_sequence,
        "AU_content": au_content,
        "label": 1
    })


# Step 6: Save positive sequence dataset

if not results:
    raise ValueError("No valid positive sequences extracted.")

positive = pd.DataFrame(results)

positive.to_csv(
    output_file,
    sep="\t",
    index=False
)

print("\nSequence extraction summary:")
print("Input sites:", len(sites))
print("Valid positive sequences:", len(positive))
print("Excluded sites:", sum(excluded.values()))

print("\nExclusion reasons:")

for reason, count in excluded.items():
    print(f"{reason}: {count}")

print("\nSequence length distribution:")
print(positive["sequence"].str.len().value_counts())

print("\nAU content summary:")
print(positive["AU_content"].describe())

print("\nUnique genes:", positive["Gene_ID"].nunique())

print("\nSaved:", output_file)