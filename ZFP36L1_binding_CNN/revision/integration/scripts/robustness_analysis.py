from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import (
    fisher_exact,
    mannwhitneyu,
    spearmanr,
    binomtest
)

from statsmodels.stats.multitest import multipletests

# ==========================================
# 1. Paths
# ==========================================

base = Path(__file__).resolve().parents[3]

integration = base / "revision/integration"
output = integration / "results"
teammate = integration / "teammate_data"

original_dir = base / "revision/results"
unfiltered_dir = base / "revision/results_unfiltered"

# ==========================================
# 2. Load data
# ==========================================

eligible = pd.read_csv(
    teammate / "eligible_genes.csv"
)

selected = pd.read_csv(
    teammate / "classifier_selected_genes.csv"
)

de = pd.read_csv(
    teammate / "paired_differential_expression.csv"
)

expression = pd.read_csv(
    teammate / "gene_expression_matrix.csv"
)

metadata = pd.read_csv(
    teammate / "sample_metadata.csv"
)

integrated = pd.read_csv(
    output / "integrated_gene_data.tsv",
    sep="\t"
)

original = pd.read_csv(
    original_dir / "CNN_predicted_gene_scores.tsv",
    sep="\t"
)

unfiltered = pd.read_csv(
    unfiltered_dir / "CNN_predicted_gene_scores.tsv",
    sep="\t"
)

original_training = pd.read_csv(
    original_dir / "provisional_AU_matched_dataset.tsv",
    sep="\t"
)

unfiltered_training = pd.read_csv(
    unfiltered_dir / "provisional_AU_matched_dataset.tsv",
    sep="\t"
)

# ==========================================
# 3. Verify experimental target definitions
# ==========================================

print("\n========== TARGET LABEL AUDIT ==========")

print(pd.crosstab(
    unfiltered["experimental_target"],
    unfiltered["high_confidence_target"],
    margins=True
))

label_disagreement = unfiltered[
    unfiltered["experimental_target"].eq(0)
    & unfiltered["high_confidence_target"].eq(1)
]

print(
    "High-confidence but not experimental:",
    len(label_disagreement)
)

label_disagreement.to_csv(
    output / "target_label_disagreement.tsv",
    sep="\t",
    index=False
)

# ==========================================
# 4. Coverage bias analysis
# ==========================================

coverage = eligible.copy()

coverage["classifier_selected"] = (
    coverage["Gene_ID"]
    .isin(selected["Gene_ID"])
    .astype(int)
)

coverage["included_unseen"] = (
    coverage["Gene_ID"]
    .isin(integrated["Expression_Gene_ID"])
    .astype(int)
)

sample_cols = metadata["sample_name"].tolist()

expression["mean_expression"] = (
    expression[sample_cols].mean(axis=1)
)

coverage = coverage.merge(
    expression[["Gene_ID", "mean_expression"]],
    on="Gene_ID",
    how="left",
    validate="one_to_one"
)

coverage = coverage.merge(
    de[["Gene_ID", "logFC", "p_value"]],
    on="Gene_ID",
    how="left",
    validate="one_to_one"
)

coverage["abs_logFC"] = coverage["logFC"].abs()

coverage["DE_strength"] = -np.log10(
    coverage["p_value"].clip(lower=1e-300)
)

coverage_table = pd.crosstab(
    coverage["classifier_selected"],
    coverage["included_unseen"]
)

print("\n========== COVERAGE TABLE ==========")

print(coverage_table)

odds_ratio, p = fisher_exact(coverage_table)

print("Coverage odds ratio:", odds_ratio)
print("Coverage Fisher p-value:", p)

coverage_rows = []

for group_name, sub in {
    "All_eligible": coverage,
    "Classifier_selected": coverage[
        coverage["classifier_selected"].eq(1)
    ],
    "Non_selected": coverage[
        coverage["classifier_selected"].eq(0)
    ]
}.items():

    for variable in [
        "mean_expression",
        "abs_logFC",
        "DE_strength"
    ]:

        included = sub.loc[
            sub["included_unseen"].eq(1),
            variable
        ].dropna()

        excluded = sub.loc[
            sub["included_unseen"].eq(0),
            variable
        ].dropna()

        u, p = mannwhitneyu(
            included,
            excluded,
            alternative="two-sided"
        )

        coverage_rows.append({
            "Group": group_name,
            "Variable": variable,
            "Included_N": len(included),
            "Excluded_N": len(excluded),
            "Included_median": included.median(),
            "Excluded_median": excluded.median(),
            "Rank_AUC": u / (
                len(included) * len(excluded)
            ),
            "P_value": p
        })

# ==========================================
# 5. Define common unseen genes
# ==========================================

original_unseen = original[
    original["CNN_dataset_split"].eq("unseen")
    & original[
        "seen_during_model_development"
    ].eq(0)
].copy()

unfiltered_unseen = unfiltered[
    unfiltered["CNN_dataset_split"].eq("unseen")
    & unfiltered[
        "seen_during_model_development"
    ].eq(0)
].copy()

used_genes = (
    set(original_training["Gene_ID"])
    | set(unfiltered_training["Gene_ID"])
)

common_ids = (
    set(original_unseen["Gene_ID"])
    & set(unfiltered_unseen["Gene_ID"])
) - used_genes

common = integrated[
    integrated["Gene_ID"].isin(common_ids)
].copy()

original_scores = original_unseen[[
    "Gene_ID",
    "sequence_top10_mean",
    "structure_top10_mean",
    "experimental_target"
]].rename(columns={
    "sequence_top10_mean": "original_sequence",
    "structure_top10_mean": "original_structure",
    "experimental_target": "original_target"
})

common = common.merge(
    original_scores,
    on="Gene_ID",
    how="inner",
    validate="one_to_one"
)

assert not set(common["Gene_ID"]) & used_genes

print("\n========== COMMON UNSEEN GENES ==========")

print("Original unseen:", len(original_unseen))
print("Unfiltered unseen:", len(unfiltered_unseen))
print("Common matched unseen:", len(common))

print(
    "Classifier-selected:",
    common["classifier_selected"].sum()
)

# ==========================================
# 6. Compare both CNN pipelines
# ==========================================

predictors = {
    "Original_sequence": "original_sequence",
    "Original_structure": "original_structure",
    "Unfiltered_sequence": "sequence_top10_mean",
    "Unfiltered_structure": "structure_top10_mean"
}

model_rows = []
regression_rows = []

def zscore(x):
    return (x - x.mean()) / x.std(ddof=0)

# Same complete-case population for all models

common = common.dropna(subset=[
    *predictors.values(),
    "UTR_length",
    "mean_window_AU",
    "mean_expression",
    "AUUUA_density"
]).copy()

for model, col in predictors.items():

    y = common["classifier_selected"].astype(int)

    positive = common.loc[y.eq(1), col]
    negative = common.loc[y.eq(0), col]

    u, p = mannwhitneyu(
        positive,
        negative,
        alternative="two-sided"
    )

    model_rows.append({
        "Model": model,
        "Selected_N": len(positive),
        "Other_N": len(negative),
        "Selected_mean": positive.mean(),
        "Other_mean": negative.mean(),
        "Mean_difference": (
            positive.mean() - negative.mean()
        ),
        "Rank_AUC": u / (
            len(positive) * len(negative)
        ),
        "P_value": p
    })

    X = pd.DataFrame({
        "CNN_score_z": zscore(common[col]),
        "UTR_length_z": zscore(
            np.log1p(common["UTR_length"])
        ),
        "AU_content_z": zscore(
            common["mean_window_AU"]
        ),
        "Expression_z": zscore(
            common["mean_expression"]
        ),
        "Motif_z": zscore(
            common["AUUUA_density"]
        )
    })

    X = sm.add_constant(X)

    fit = sm.Logit(y, X).fit(
        disp=False,
        maxiter=200
    )

    ci = fit.conf_int()

    regression_rows.append({
        "Model": model,
        "N_genes": len(common),
        "Odds_ratio": np.exp(
            fit.params["CNN_score_z"]
        ),
        "CI_lower": np.exp(
            ci.loc["CNN_score_z", 0]
        ),
        "CI_upper": np.exp(
            ci.loc["CNN_score_z", 1]
        ),
        "P_value": fit.pvalues["CNN_score_z"],
        "Converged": fit.mle_retvals["converged"]
    })

# ==========================================
# 7. Cross-model agreement
# ==========================================

agreement_rows = []

for model, col1, col2 in [
    (
        "Sequence",
        "original_sequence",
        "sequence_top10_mean"
    ),
    (
        "Sequence_structure",
        "original_structure",
        "structure_top10_mean"
    )
]:

    rho, p = spearmanr(
        common[col1],
        common[col2]
    )

    agreement_rows.append({
        "Model": model,
        "N_genes": len(common),
        "Spearman_rho": rho,
        "P_value": p
    })

# ==========================================
# 8. Direct classifier vs. DE comparison
# ==========================================

# Shared genes are excluded because they
# belong to both selection methods.

classifier_only = integrated[
    integrated["classifier_selected"].eq(1)
    & integrated["DE_selected"].eq(0)
]

de_only = integrated[
    integrated["classifier_selected"].eq(0)
    & integrated["DE_selected"].eq(1)
]

print("\n========== EXCLUSIVE GENE SETS ==========")

print("Classifier only:", len(classifier_only))
print("DE only:", len(de_only))

direct_rows = []

for col in [
    "experimental_target",
    "high_confidence_target"
]:

    a = int(classifier_only[col].sum())
    b = len(classifier_only) - a

    c = int(de_only[col].sum())
    d = len(de_only) - c

    odds_ratio, p = fisher_exact(
        [[a, b], [c, d]]
    )

    direct_rows.append({
        "Metric": col,
        "Classifier_only_N": len(classifier_only),
        "DE_only_N": len(de_only),
        "Classifier_value": a / len(classifier_only),
        "DE_value": c / len(de_only),
        "Effect_size": odds_ratio,
        "Effect_type": "Odds_ratio",
        "P_value": p
    })

for col in [
    "AUUUA_density",
    "sequence_top10_mean",
    "structure_top10_mean"
]:

    a = classifier_only[col].dropna()
    b = de_only[col].dropna()

    u, p = mannwhitneyu(
        a,
        b,
        alternative="two-sided"
    )

    direct_rows.append({
        "Metric": col,
        "Classifier_only_N": len(a),
        "DE_only_N": len(b),
        "Classifier_value": a.mean(),
        "DE_value": b.mean(),
        "Effect_size": u / (len(a) * len(b)),
        "Effect_type": "Rank_AUC",
        "P_value": p
    })

# ==========================================
# 9. Save results
# ==========================================

tables = {
    "robustness_coverage": pd.DataFrame(
        coverage_rows
    ),
    "robustness_model_comparison": pd.DataFrame(
        model_rows
    ),
    "robustness_adjusted_regression": pd.DataFrame(
        regression_rows
    ),
    "robustness_model_agreement": pd.DataFrame(
        agreement_rows
    ),
    "robustness_direct_classifier_vs_DE": pd.DataFrame(
        direct_rows
    )
}

for name, table in tables.items():

    mask = table["P_value"].notna()

    if "Converged" in table.columns:
        mask &= table["Converged"]

    table["Adjusted_p"] = np.nan

    if mask.any():

        table.loc[mask, "Adjusted_p"] = (
            multipletests(
                table.loc[mask, "P_value"],
                method="fdr_bh"
            )[1]
        )

    table.to_csv(
        output / f"{name}.tsv",
        sep="\t",
        index=False
    )

    print(f"\n========== {name} ==========")

    print(table.round(5).to_string(index=False))

common.to_csv(
    output / "robustness_common_unseen_genes.tsv",
    sep="\t",
    index=False
)

coverage.to_csv(
    output / "robustness_coverage_gene_data.tsv",
    sep="\t",
    index=False
)

print("\nAll results saved to:", output)