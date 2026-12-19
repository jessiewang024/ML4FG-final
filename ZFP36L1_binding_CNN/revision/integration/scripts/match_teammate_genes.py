from pathlib import Path
import pandas as pd

# ==========================================
# 1. File paths
# ==========================================

base = Path(__file__).resolve().parents[3]

teammate = base / "revision/integration/teammate_data"
cnn_dir = base / "revision/results_unfiltered"
output = base / "revision/integration/results"

output.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. Load data
# ==========================================

eligible = pd.read_csv(
    teammate / "eligible_genes.csv"
)

selected = pd.read_csv(
    teammate / "classifier_selected_genes.csv"
)

cnn = pd.read_csv(
    cnn_dir / "CNN_predicted_gene_scores.tsv",
    sep="\t"
)

unseen = pd.read_csv(
    cnn_dir / "CNN_unseen_gene_scores.tsv",
    sep="\t"
)

print("\n========== INPUT DATA ==========")

print("Eligible gene rows:", len(eligible))
print("Selected gene rows:", len(selected))
print("All CNN genes:", len(cnn))
print("Strictly unseen CNN genes:", len(unseen))

assert eligible["Gene_ID"].is_unique
assert selected["Gene_ID"].is_unique
assert cnn["Gene_ID"].is_unique
assert unseen["Gene_ID"].is_unique

assert set(selected["Gene_ID"]).issubset(
    set(eligible["Gene_ID"])
)

# ==========================================
# 3. Add classifier selection labels
# ==========================================

eligible["classifier_selected"] = (
    eligible["Gene_ID"]
    .isin(selected["Gene_ID"])
    .astype(int)
)

frequency = selected.set_index(
    "Gene_ID"
)["selection_frequency"]

eligible["selection_frequency"] = (
    eligible["Gene_ID"]
    .map(frequency)
    .fillna(0)
)

# ==========================================
# 4. Clean gene names
# ==========================================

for df in [eligible, cnn, unseen]:
    df["Gene_name"] = (
        df["Gene_name"]
        .astype("string")
        .str.strip()
    )

# Identify ambiguous gene names

eligible_duplicates = eligible[
    eligible["Gene_name"].duplicated(keep=False)
]

cnn_duplicates = cnn[
    cnn["Gene_name"].duplicated(keep=False)
]

ambiguous_names = (
    set(eligible_duplicates["Gene_name"].dropna())
    | set(cnn_duplicates["Gene_name"].dropna())
)

print("\n========== MAPPING QUALITY ==========")

print(
    "Ambiguous teammate rows:",
    len(eligible_duplicates)
)

print(
    "Ambiguous CNN rows:",
    len(cnn_duplicates)
)

print(
    "Total ambiguous gene names:",
    len(ambiguous_names)
)

eligible_duplicates.to_csv(
    output / "ambiguous_teammate_genes.tsv",
    sep="\t",
    index=False
)

cnn_duplicates.to_csv(
    output / "ambiguous_CNN_genes.tsv",
    sep="\t",
    index=False
)

# ==========================================
# 5. Exclude ambiguous gene names
# ==========================================

def clean_genes(df):
    return df[
        df["Gene_name"].notna()
        & df["Gene_name"].ne("")
        & ~df["Gene_name"].isin(ambiguous_names)
    ].copy()

eligible_clean = clean_genes(eligible)
cnn_clean = clean_genes(cnn)
unseen_clean = clean_genes(unseen)

eligible_clean = eligible_clean.rename(
    columns={"Gene_ID": "Expression_Gene_ID"}
)

# ==========================================
# 6. Match gene names
# ==========================================

datasets = {
    "all_CNN_genes": cnn_clean,
    "strictly_unseen_genes": unseen_clean
}

summary = []

for name, scores in datasets.items():

    merged = eligible_clean.merge(
        scores,
        on="Gene_name",
        how="inner",
        validate="one_to_one",
        suffixes=("_expression", "")
    )

    n_selected = int(
        merged["classifier_selected"].sum()
    )

    n_other = len(merged) - n_selected

    unmatched = eligible_clean[
        ~eligible_clean["Gene_name"].isin(
            scores["Gene_name"]
        )
    ]

    print(f"\n========== {name} ==========")

    print("Matched genes:", len(merged))
    print("Matched selected genes:", n_selected)
    print("Matched non-selected genes:", n_other)

    print(
        "Overall coverage:",
        f"{len(merged) / len(eligible):.2%}"
    )

    print(
        "Selected gene coverage:",
        f"{n_selected / len(selected):.2%}"
    )

    print(
        "Non-selected gene coverage:",
        f"{n_other / (len(eligible)-len(selected)):.2%}"
    )

    print(
        "Unmatched non-ambiguous genes:",
        len(unmatched)
    )

    merged.to_csv(
        output / f"matched_{name}.tsv",
        sep="\t",
        index=False
    )

    unmatched.to_csv(
        output / f"unmatched_{name}.tsv",
        sep="\t",
        index=False
    )

    summary.append({
        "Dataset": name,
        "Matched_genes": len(merged),
        "Selected_genes": n_selected,
        "Non_selected_genes": n_other,
        "Overall_coverage": (
            len(merged) / len(eligible)
        ),
        "Selected_coverage": (
            n_selected / len(selected)
        ),
        "Non_selected_coverage": (
            n_other / (len(eligible)-len(selected))
        )
    })

pd.DataFrame(summary).to_csv(
    output / "gene_matching_summary.tsv",
    sep="\t",
    index=False
)

print("\nAll results saved to:", output)