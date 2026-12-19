
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from pyfaidx import Fasta

base = Path(__file__).resolve().parent
results_dir = base / "revision/results_unfiltered"

WINDOW_SIZE = 101
FLANK = 50
STRIDE = 101

def normalize_chrom(chrom):
    chrom = str(chrom).removeprefix("chr")
    return "MT" if chrom == "M" else chrom

# ----------------------------------------
# 1. Load reference genome
# ----------------------------------------

print("Loading reference genome...")

genome = Fasta(
    str(base / "reference/Mus_musculus.GRCm38.dna.toplevel.fa"),
    as_raw=True,
    sequence_always_upper=True
)

# ----------------------------------------
# 2. Load expressed genes and positives
# ----------------------------------------

expressed = pd.read_csv(
    base / "revision/results/CD8_expressed_genes.tsv",
    sep="\t"
)

positive = pd.read_csv(
    results_dir / "positive_sequences.tsv",
    sep="\t"
)

expressed_ids = set(expressed["Gene_ID"])
positive_genes = set(positive["Gene_ID"])
positive_sequences = set(positive["sequence"])

print("CD8 expressed genes:", len(expressed_ids))
print("Positive sequences:", len(positive))
print("Positive genes:", len(positive_genes))

# ----------------------------------------
# 3. Load all unfiltered WT crosslinks
# ----------------------------------------

print("\nLoading all WT detected positions...")

wt = pd.read_csv(
    base / "data/final_binding_sites/negative_exclusion_positions.tsv.gz",
    sep="\t",
    dtype={"chrom": str}
)

wt["chrom"] = wt["chrom"].map(normalize_chrom)

# Convert 0-based positions to 1-based
wt["position"] = wt["position"] + 1

wt_positions = {
    key: np.sort(
        group["position"].unique()
    )
    for key, group in wt.groupby(
        ["chrom", "strand"]
    )
}

print("Total WT exclusion positions:", len(wt))

# ----------------------------------------
# 4. Load annotated 3' UTR intervals
# ----------------------------------------

utr = pd.read_csv(
    base / "data/mapped_3utr/reference_3utr_intervals.tsv.gz",
    sep="\t"
)

utr = utr[
    utr["gene_id"].isin(expressed_ids)
].copy()

utr["chromosome"] = utr["Chromosome"].map(
    normalize_chrom
)

# Convert BED intervals to 1-based inclusive
utr["start"] = utr["Start"] + 1
utr["end"] = utr["End"]

utr = utr.rename(columns={
    "gene_id": "Gene_ID",
    "Strand": "strand"
})

utr = utr[
    [
        "Gene_ID",
        "chromosome",
        "start",
        "end",
        "strand"
    ]
].drop_duplicates()

utr = utr[
    utr["end"] - utr["start"] + 1 >= WINDOW_SIZE
].copy()

print("\nEligible 3' UTR intervals:", len(utr))
print("Eligible genes:", utr["Gene_ID"].nunique())

# ----------------------------------------
# 5. Extract negative sequence windows
# ----------------------------------------

results = []
excluded = Counter()

seen_windows = set()
seen_sequences = set()

complement = str.maketrans("ACGT", "TGCA")

empty_positions = np.array([], dtype=np.int64)

groups = utr.groupby(
    ["Gene_ID", "chromosome", "strand"]
)

print("\nExtracting negative sequences...")

for i, (key, group) in enumerate(groups, start=1):

    gene_id, chrom, strand = key

    if chrom not in genome:
        excluded["Chromosome not found"] += 1
        continue

    positions = wt_positions.get(
        (chrom, strand),
        empty_positions
    )

    last_end = 0

    group = group.sort_values(["start", "end"])

    for row in group.itertuples():

        start = max(int(row.start), last_end + 1)

        while start + WINDOW_SIZE - 1 <= int(row.end):

            end = start + WINDOW_SIZE - 1
            center = start + FLANK

            window_key = (
                chrom, start, end, strand
            )

            # Reject any window containing a
            # detected WT crosslink
            left = np.searchsorted(
                positions, start, side="left"
            )

            right = np.searchsorted(
                positions, end, side="right"
            )

            if right > left:
                excluded["Contains WT crosslink"] += 1
                start += STRIDE
                continue

            if window_key in seen_windows:
                excluded["Duplicate window"] += 1
                start += STRIDE
                continue

            sequence = str(
                genome[chrom][start - 1:end]
            ).upper()

            if len(sequence) != WINDOW_SIZE:
                excluded["Incorrect length"] += 1
                start += STRIDE
                continue

            if not set(sequence).issubset(
                {"A", "C", "G", "T"}
            ):
                excluded["Ambiguous nucleotide"] += 1
                start += STRIDE
                continue

            if strand == "-":
                sequence = sequence.translate(
                    complement
                )[::-1]

            sequence = sequence.replace("T", "U")

            if sequence in positive_sequences:
                excluded["Identical to positive"] += 1
                start += STRIDE
                continue

            if sequence in seen_sequences:
                excluded["Duplicate sequence"] += 1
                start += STRIDE
                continue

            au_content = (
                sequence.count("A")
                + sequence.count("U")
            ) / WINDOW_SIZE

            results.append({
                "Gene_ID": gene_id,
                "chromosome": chrom,
                "position": center,
                "strand": strand,
                "window_start": start,
                "window_end": end,
                "sequence": sequence,
                "AU_content": au_content,
                "label": 0
            })

            seen_windows.add(window_key)
            seen_sequences.add(sequence)

            last_end = end
            start += STRIDE

    if i % 1000 == 0:
        print(
            f"Processed {i:,}/{len(groups):,} groups "
            f"| Negatives: {len(results):,}",
            flush=True
        )

# ----------------------------------------
# 6. Validate and save
# ----------------------------------------

negative = pd.DataFrame(results)

assert not negative.empty
assert negative["sequence"].str.len().eq(101).all()
assert negative["sequence"].is_unique
assert not (
    set(negative["sequence"]) & positive_sequences
)

# Independently validate WT exclusion
for key, group in negative.groupby(
    ["chromosome", "strand"]
):

    positions = wt_positions.get(
        key, empty_positions
    )

    left = np.searchsorted(
        positions,
        group["window_start"].to_numpy(),
        side="left"
    )

    right = np.searchsorted(
        positions,
        group["window_end"].to_numpy(),
        side="right"
    )

    assert np.all(left == right), (
        f"WT overlap detected in {key}"
    )

output = results_dir / "provisional_negative_sequences.tsv"

negative.to_csv(
    output,
    sep="\t",
    index=False
)

print("\n========== FINAL SUMMARY ==========")

print("Valid negative sequences:", len(negative))
print("Unique negative genes:",
      negative["Gene_ID"].nunique())

shared_genes = (
    set(negative["Gene_ID"]) & positive_genes
)

print("Genes containing both classes:",
      len(shared_genes))

print("\nExcluded windows:")

for reason, count in excluded.items():
    print(f"{reason}: {count:,}")

print("\nNegative AU content:")
print(negative["AU_content"].describe())

print("\nPositive AU content:")
print(positive["AU_content"].describe())

print("\nAll WT exclusion checks passed.")
print("Saved:", output)
