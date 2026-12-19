
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
results_dir = base / "revision/results_unfiltered"

SEED = 42
rng = np.random.default_rng(SEED)

# ----------------------------------------
# 1. Load positive and negative sequences
# ----------------------------------------

positive = pd.read_csv(
    results_dir / "positive_sequences.tsv",
    sep="\t"
)

negative = pd.read_csv(
    results_dir / "provisional_negative_sequences.tsv",
    sep="\t"
)

columns = [
    "Gene_ID",
    "chromosome",
    "position",
    "strand",
    "window_start",
    "window_end",
    "sequence",
    "AU_content",
    "label"
]

data = pd.concat(
    [positive[columns], negative[columns]],
    ignore_index=True
)

print("Original dataset:")
print(data["label"].value_counts())

# ----------------------------------------
# 2. Standardize chromosome names
# ----------------------------------------

data["chromosome"] = (
    data["chromosome"].astype(str)
    .str.replace(r"^chr", "", regex=True)
    .replace({"M": "MT"})
)

canonical = {
    str(i) for i in range(1, 20)
} | {"X", "Y", "MT"}

data = data[
    data["chromosome"].isin(canonical)
].copy()

assert data["sequence"].str.len().eq(101).all()

# ----------------------------------------
# 3. Remove conflicting and duplicate sequences
# ----------------------------------------

label_counts = data.groupby(
    "sequence"
)["label"].transform("nunique")

data = data[label_counts == 1].copy()

data = data.drop_duplicates(
    subset=["sequence"]
).copy()

print("\nAfter sequence deduplication:")
print(data["label"].value_counts())

# ----------------------------------------
# 4. Remove overlapping genomic windows
# ----------------------------------------

# Select non-overlapping positive windows first.
# Then retain negatives that do not overlap
# any selected positive or negative window.

selected_indices = []

for chrom, group in data.groupby("chromosome"):

    pos = group[group["label"] == 1].sort_values(
        ["window_end", "window_start"]
    )

    neg = group[group["label"] == 0].sort_values(
        ["window_end", "window_start"]
    )

    positive_intervals = []
    last_end = 0

    for row in pos.itertuples():

        if row.window_start > last_end:

            selected_indices.append(row.Index)

            positive_intervals.append(
                (row.window_start, row.window_end)
            )

            last_end = row.window_end

    pos_starts = np.array(
        [x[0] for x in positive_intervals],
        dtype=np.int64
    )

    pos_ends = np.array(
        [x[1] for x in positive_intervals],
        dtype=np.int64
    )

    last_end = 0

    for row in neg.itertuples():

        if row.window_start <= last_end:
            continue

        idx = np.searchsorted(
            pos_ends,
            row.window_start,
            side="left"
        )

        if (
            idx < len(pos_starts)
            and pos_starts[idx] <= row.window_end
        ):
            continue

        selected_indices.append(row.Index)
        last_end = row.window_end

data = data.loc[selected_indices].copy()

print("\nAfter genomic overlap removal:")
print(data["label"].value_counts())

# Verify no genomic overlap on either strand

for chrom, group in data.groupby("chromosome"):

    group = group.sort_values("window_start")

    starts = group["window_start"].to_numpy()
    ends = group["window_end"].to_numpy()

    assert np.all(starts[1:] > ends[:-1]), (
        f"Overlapping windows on {chrom}"
    )

# ----------------------------------------
# 5. Calculate exact AU counts
# ----------------------------------------

data["AU_count"] = data["sequence"].str.count("[AU]")
data["AU_content"] = data["AU_count"] / 101

# ----------------------------------------
# 6. Gene-level splitting
# ----------------------------------------

# Stratify genes according to whether they
# contain positives, negatives, or both.

gene_summary = (
    data.groupby("Gene_ID")["label"]
    .agg(["min", "max"])
)

gene_summary["category"] = np.select(
    [
        gene_summary["min"].eq(1),
        gene_summary["max"].eq(0)
    ],
    [
        "positive_only",
        "negative_only"
    ],
    default="both_classes"
)

print("\nGene categories:")
print(gene_summary["category"].value_counts())

split_map = {}

for category, group in gene_summary.groupby("category"):

    genes = rng.permutation(
        sorted(group.index)
    )

    n = len(genes)

    n_val = int(round(n * 0.15))
    n_test = int(round(n * 0.15))
    n_train = n - n_val - n_test

    assignments = {
        "train": genes[:n_train],
        "validation": genes[
            n_train:n_train + n_val
        ],
        "test": genes[n_train + n_val:]
    }

    for split, gene_list in assignments.items():

        for gene in gene_list:

            assert gene not in split_map
            split_map[gene] = split

data["split"] = data["Gene_ID"].map(split_map)

assert data["split"].notna().all()

assert data.groupby(
    "Gene_ID"
)["split"].nunique().max() == 1

data.to_csv(
    results_dir / "provisional_dataset_before_matching.tsv",
    sep="\t",
    index=False
)

print("\nBefore AU matching:")

print(pd.crosstab(
    data["split"],
    data["label"]
))

# ----------------------------------------
# 7. Exact AU matching within each split
# ----------------------------------------

selected = []

for split in ["train", "validation", "test"]:

    subset = data[data["split"] == split]

    for au_count in sorted(
        subset["AU_count"].unique()
    ):

        group = subset[
            subset["AU_count"] == au_count
        ]

        pos_indices = group[
            group["label"] == 1
        ].index.to_numpy()

        neg_indices = group[
            group["label"] == 0
        ].index.to_numpy()

        n_match = min(
            len(pos_indices),
            len(neg_indices)
        )

        if n_match == 0:
            continue

        selected.extend(
            rng.choice(
                pos_indices,
                n_match,
                replace=False
            ).tolist()
        )

        selected.extend(
            rng.choice(
                neg_indices,
                n_match,
                replace=False
            ).tolist()
        )

matched = data.loc[selected].copy()

matched = matched.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# ----------------------------------------
# 8. Quality control
# ----------------------------------------

assert matched["sequence"].is_unique

assert matched["sequence"].str.len().eq(101).all()

assert matched.groupby(
    "Gene_ID"
)["split"].nunique().max() == 1

for split in ["train", "validation", "test"]:

    subset = matched[matched["split"] == split]

    assert set(subset["label"]) == {0, 1}

    pos = subset[subset["label"] == 1]
    neg = subset[subset["label"] == 0]

    assert len(pos) == len(neg)

    assert (
        sorted(pos["AU_count"])
        == sorted(neg["AU_count"])
    )

# Explicit gene leakage check

train_genes = set(
    matched.loc[
        matched["split"] == "train",
        "Gene_ID"
    ]
)

val_genes = set(
    matched.loc[
        matched["split"] == "validation",
        "Gene_ID"
    ]
)

test_genes = set(
    matched.loc[
        matched["split"] == "test",
        "Gene_ID"
    ]
)

assert not train_genes & val_genes
assert not train_genes & test_genes
assert not val_genes & test_genes

# ----------------------------------------
# 9. Save final matched dataset
# ----------------------------------------

output = (
    results_dir / "provisional_AU_matched_dataset.tsv"
)

matched.to_csv(
    output,
    sep="\t",
    index=False
)

print("\n========== FINAL SUMMARY ==========")

print("\nAfter AU matching:")

print(pd.crosstab(
    matched["split"],
    matched["label"]
))

print("\nAU content by split and label:")

print(
    matched.groupby(
        ["split", "label"]
    )["AU_content"].agg(
        ["count", "mean", "std", "min", "max"]
    )
)

print("\nUnique genes by split:")

print(
    matched.groupby("split")["Gene_ID"].nunique()
)

print("\nTotal matched sequences:", len(matched))

print(
    "Final positive sequences:",
    (matched["label"] == 1).sum()
)

print(
    "Final negative sequences:",
    (matched["label"] == 0).sum()
)

print("\nGene leakage: None detected")
print("Exact AU matching: Passed")
print("Duplicate sequence check: Passed")
print("Genomic overlap check: Passed")

print("\nSaved:", output)
