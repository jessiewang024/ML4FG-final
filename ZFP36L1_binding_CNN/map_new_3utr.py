
from pathlib import Path
import gzip
import re
import pandas as pd
import pyranges as pr

base = Path(__file__).resolve().parent

input_dir = base / "data/final_binding_sites"
output_dir = base / "data/mapped_3utr"

output_dir.mkdir(parents=True, exist_ok=True)

gtf_file = base / "reference/mouse_mm10.gtf.gz"

# Standard mouse chromosomes
standard_chromosomes = {
    f"chr{i}" for i in range(1, 20)
} | {"chrX", "chrY", "chrM"}


def normalize_chrom(chrom):
    chrom = str(chrom)

    if chrom in {"MT", "M", "chrMT", "chrM"}:
        return "chrM"

    if chrom.startswith("chr"):
        return chrom

    return "chr" + chrom


def get_attribute(attributes, key):
    match = re.search(
        rf'(?:^|;\s*){key}\s+"([^"]+)"',
        attributes
    )
    return match.group(1) if match else None


# ----------------------------------------
# 1. Load 3' UTR annotations
# ----------------------------------------

print("Loading GTF annotations...")

utr_rows = []

with gzip.open(gtf_file, "rt") as f:

    for line in f:

        if line.startswith("#"):
            continue

        fields = line.rstrip("\n").split("\t")

        if len(fields) < 9:
            continue

        chrom, source, feature, start, end, \
            score, strand, frame, attributes = fields

        if feature not in (
            "three_prime_utr",
            "three_prime_UTR"
        ):
            continue

        chrom = normalize_chrom(chrom)

        if chrom not in standard_chromosomes:
            continue

        utr_rows.append({
            "Chromosome": chrom,
            "Start": int(start) - 1,
            "End": int(end),
            "Strand": strand,
            "gene_id": get_attribute(
                attributes, "gene_id"
            ),
            "gene_name": get_attribute(
                attributes, "gene_name"
            ),
            "transcript_id": get_attribute(
                attributes, "transcript_id"
            )
        })

utr = pd.DataFrame(utr_rows).drop_duplicates()

assert not utr.empty
assert utr["gene_id"].notna().all()

print(f"3' UTR intervals: {len(utr):,}")
print(f"Annotated genes: {utr['gene_id'].nunique():,}")

utr.to_csv(
    output_dir / "reference_3utr_intervals.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

utr_gr = pr.PyRanges(utr)


# ----------------------------------------
# 2. Map positive binding candidates
# ----------------------------------------

def map_candidates(filename, label):

    print(f"\n========== {label} ==========")

    sites = pd.read_csv(
        input_dir / filename,
        sep="\t",
        dtype={"chrom": str}
    )

    original_count = len(sites)

    sites["Chromosome"] = sites["chrom"].map(
        normalize_chrom
    )

    sites = sites[
        sites["Chromosome"].isin(
            standard_chromosomes
        )
    ].copy()

    sites["Start"] = sites["position"]
    sites["End"] = sites["position"] + 1
    sites["Strand"] = sites["strand"]

    assert (sites["Start"] >= 0).all()
    assert sites["Strand"].isin(["+", "-"]).all()

    keys = [
        "Chromosome", "Start", "End", "Strand"
    ]

    assert not sites.duplicated(keys).any()

    sites_gr = pr.PyRanges(sites)

    # Require matching genomic strand
    overlaps = sites_gr.join(
        utr_gr,
        strandedness="same"
    ).df

    if overlaps.empty:
        raise ValueError(
            f"No 3' UTR overlaps for {label}"
        )

    unique_sites = overlaps.drop_duplicates(
        subset=keys
    )

    site_gene_pairs = overlaps.drop_duplicates(
        subset=keys + ["gene_id"]
    )

    # Check sites assigned to multiple genes
    gene_counts = site_gene_pairs.groupby(
        keys,
        observed=True
    )["gene_id"].nunique()

    ambiguous_sites = (gene_counts > 1).sum()

    print(f"Original candidates: {original_count:,}")
    print(f"Standard chromosome sites: {len(sites):,}")
    print(f"3' UTR overlaps: {len(overlaps):,}")
    print(f"Unique 3' UTR sites: {len(unique_sites):,}")
    print(f"Unique site-gene pairs: {len(site_gene_pairs):,}")
    print(f"Unique genes: {overlaps['gene_id'].nunique():,}")
    print(f"Ambiguous gene assignments: {ambiguous_sites:,}")

    print(
        f"3' UTR mapping rate: "
        f"{len(unique_sites) / original_count:.2%}"
    )

    print("\nStrand distribution:")
    print(unique_sites["Strand"].value_counts())

    # Preserve all transcript-level overlaps
    overlaps.to_csv(
        output_dir / f"{label}_3utr_overlaps.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip"
    )

    # Preserve all site-gene associations
    site_gene_pairs.to_csv(
        output_dir / f"{label}_3utr_site_gene_pairs.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip"
    )

    # One row per genomic site for sequence extraction
    # Gene assignment remains in the separate table.
    sequence_sites = unique_sites[
        keys + [
            "WT_support",
            "WT_significant_support",
            "WT_total_score",
            "KO_support"
        ]
    ].copy()

    sequence_sites.to_csv(
        output_dir / f"{label}_positive_3utr_sites.tsv",
        sep="\t",
        index=False
    )

    return {
        "strategy": label,
        "original_candidates": original_count,
        "standard_chromosome_sites": len(sites),
        "unique_3utr_sites": len(unique_sites),
        "unique_genes": overlaps["gene_id"].nunique(),
        "ambiguous_gene_assignments": ambiguous_sites,
        "mapping_rate": len(unique_sites) / original_count
    }


# ----------------------------------------
# 3. Main and sensitivity analysis
# ----------------------------------------

summary = []

summary.append(
    map_candidates(
        "positive_candidates_C1.tsv.gz",
        "C1"
    )
)

summary.append(
    map_candidates(
        "positive_candidates_C2.tsv.gz",
        "C2"
    )
)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    output_dir / "mapping_summary.csv",
    index=False
)

print("\n========== FINAL SUMMARY ==========")
print(summary_df.to_string(index=False))

print("\n3' UTR mapping completed.")
