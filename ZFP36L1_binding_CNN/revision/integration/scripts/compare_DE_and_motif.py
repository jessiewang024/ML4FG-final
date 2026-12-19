from pathlib import Path
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests

# ==========================================
# 1. Paths
# ==========================================

base = Path(__file__).resolve().parents[3]

integration = base / "revision/integration"
teammate = integration / "teammate_data"
output = integration / "results"
cnn_dir = base / "revision/results_unfiltered"

# ==========================================
# 2. Load data
# ==========================================

df = pd.read_csv(
    output / "matched_strictly_unseen_genes.tsv",
    sep="\t"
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

utr = pd.read_csv(
    cnn_dir / "candidate_3utr_sequences.tsv",
    sep="\t"
)

assert df["Gene_ID"].is_unique
assert df["Expression_Gene_ID"].is_unique
assert df["CNN_dataset_split"].eq("unseen").all()

print("\n========== INPUT DATA ==========")

print("Matched unseen genes:", len(df))
print("DE rows:", len(de))
print("Expression rows:", len(expression))
print("UTR regions:", len(utr))

# ==========================================
# 3. Merge DE results
# ==========================================

de = de.rename(
    columns={"Gene_ID": "Expression_Gene_ID"}
)

df = df.merge(
    de[[
        "Expression_Gene_ID",
        "logFC",
        "p_value",
        "adjusted_p_value"
    ]],
    on="Expression_Gene_ID",
    how="left",
    validate="one_to_one"
)

assert df["p_value"].notna().all()

# ==========================================
# 4. Calculate mean expression
# ==========================================

sample_cols = metadata["sample_name"].tolist()

expression["mean_expression"] = (
    expression[sample_cols].mean(axis=1)
)

expression = expression.rename(
    columns={"Gene_ID": "Expression_Gene_ID"}
)

df = df.merge(
    expression[[
        "Expression_Gene_ID",
        "mean_expression"
    ]],
    on="Expression_Gene_ID",
    how="left",
    validate="one_to_one"
)

assert df["mean_expression"].notna().all()

# ==========================================
# 5. Calculate AUUUA motif density
# ==========================================

utr = utr.drop_duplicates(
    subset=[
        "Gene_ID",
        "chromosome",
        "start",
        "end",
        "strand"
    ]
).copy()

utr["sequence"] = (
    utr["sequence"]
    .str.upper()
    .str.replace("T", "U", regex=False)
)

# Count overlapping AUUUA motifs

def count_motif(sequence):
    return len(
        re.findall(r"(?=AUUUA)", sequence)
    )

utr["AUUUA_count"] = (
    utr["sequence"].apply(count_motif)
)

utr["sequence_length"] = (
    utr["sequence"].str.len()
)

utr["motif_opportunities"] = (
    utr["sequence_length"] - 4
).clip(lower=0)

motif = utr.groupby("Gene_ID").agg(
    AUUUA_count=("AUUUA_count", "sum"),
    motif_sequence_length=("sequence_length", "sum"),
    motif_opportunities=("motif_opportunities", "sum")
).reset_index()

motif["AUUUA_density"] = (
    1000 * motif["AUUUA_count"]
    / motif["motif_opportunities"].replace(0, np.nan)
)

motif["has_AUUUA"] = (
    motif["AUUUA_count"] > 0
).astype(int)

df = df.merge(
    motif,
    on="Gene_ID",
    how="left",
    validate="one_to_one"
)

print("\n========== MOTIF COVERAGE ==========")

print(
    "Genes with motif information:",
    df["AUUUA_density"].notna().sum()
)

print(
    "Genes with at least one AUUUA:",
    df["has_AUUUA"].sum()
)

print(
    "Genes missing motif information:",
    df["AUUUA_density"].isna().sum()
)

# ==========================================
# 6. Define equally sized DE group
# ==========================================

n_selected = int(
    df["classifier_selected"].sum()
)

df["abs_logFC"] = df["logFC"].abs()

ranked_de = df.sort_values(
    ["p_value", "abs_logFC", "Gene_ID"],
    ascending=[True, False, True]
)

top_de_ids = set(
    ranked_de.head(n_selected)["Gene_ID"]
)

df["DE_selected"] = (
    df["Gene_ID"]
    .isin(top_de_ids)
    .astype(int)
)

overlap = int(
    (
        (df["classifier_selected"] == 1)
        & (df["DE_selected"] == 1)
    ).sum()
)

print("\n========== GENE SELECTION ==========")

print("Classifier-selected:", n_selected)
print("Top DE-ranked:", df["DE_selected"].sum())
print("Overlap:", overlap)

print(
    "Jaccard similarity:",
    overlap / (2 * n_selected - overlap)
)

print(
    "FDR-significant DE genes:",
    (df["adjusted_p_value"] < 0.05).sum()
)

# ==========================================
# 7. Experimental target enrichment
# ==========================================

groups = {
    "Classifier": "classifier_selected",
    "Top_DE": "DE_selected"
}

targets = {
    "Experimental": "experimental_target",
    "High_confidence": "high_confidence_target"
}

enrichment_rows = []

for group_name, group_col in groups.items():

    selected = df[group_col].eq(1)

    for target_name, target_col in targets.items():

        target = df[target_col].eq(1)

        a = int((selected & target).sum())
        b = int((selected & ~target).sum())
        c = int((~selected & target).sum())
        d = int((~selected & ~target).sum())

        odds_ratio, p = fisher_exact(
            [[a, b], [c, d]],
            alternative="two-sided"
        )

        selected_rate = a / (a + b)
        other_rate = c / (c + d)

        enrichment_rows.append({
            "Group": group_name,
            "Target": target_name,
            "Selected_targets": a,
            "Selected_total": a + b,
            "Other_targets": c,
            "Other_total": c + d,
            "Selected_rate": selected_rate,
            "Other_rate": other_rate,
            "Fold_enrichment": (
                selected_rate / other_rate
                if other_rate > 0 else np.nan
            ),
            "Odds_ratio": odds_ratio,
            "P_value": p
        })

# ==========================================
# 8. Compare binding scores and motif density
# ==========================================

predictors = {
    "AUUUA_motif": "AUUUA_density",
    "Sequence_CNN": "sequence_top10_mean",
    "Sequence_structure_CNN": "structure_top10_mean"
}

score_rows = []

for group_name, group_col in groups.items():

    for predictor_name, score_col in predictors.items():

        sub = df.dropna(subset=[score_col])

        positive = sub.loc[
            sub[group_col] == 1,
            score_col
        ]

        negative = sub.loc[
            sub[group_col] == 0,
            score_col
        ]

        u, p = mannwhitneyu(
            positive,
            negative,
            alternative="two-sided"
        )

        rank_auc = u / (
            len(positive) * len(negative)
        )

        score_rows.append({
            "Group": group_name,
            "Predictor": predictor_name,
            "Selected_N": len(positive),
            "Other_N": len(negative),
            "Selected_mean": positive.mean(),
            "Other_mean": negative.mean(),
            "Selected_median": positive.median(),
            "Other_median": negative.median(),
            "Rank_AUC": rank_auc,
            "P_value": p
        })

# ==========================================
# 9. Adjusted regression
# ==========================================

def standardize(x):
    return (x - x.mean()) / x.std(ddof=0)

regression_rows = []
incremental_rows = []

for group_name, group_col in groups.items():

    for predictor_name, score_col in predictors.items():

        sub = df.dropna(
            subset=[
                score_col,
                "AUUUA_density",
                "UTR_length",
                "mean_window_AU",
                "mean_expression"
            ]
        ).copy()

        y = sub[group_col].astype(int)

        X = pd.DataFrame({
            "Predictor_z": standardize(
                sub[score_col]
            ),
            "UTR_length_z": standardize(
                np.log1p(sub["UTR_length"])
            ),
            "AU_content_z": standardize(
                sub["mean_window_AU"]
            ),
            "Expression_z": standardize(
                sub["mean_expression"]
            )
        })

        # For CNN models, additionally control
        # for the canonical AUUUA motif.

        if predictor_name != "AUUUA_motif":

            X["Motif_density_z"] = standardize(
                sub["AUUUA_density"]
            )

        X = sm.add_constant(X)

        try:

            fit = sm.Logit(y, X).fit(
                disp=False,
                maxiter=200
            )

            ci = fit.conf_int()

            regression_rows.append({
                "Group": group_name,
                "Predictor": predictor_name,
                "N_genes": len(sub),
                "N_selected": int(y.sum()),
                "Odds_ratio": np.exp(
                    fit.params["Predictor_z"]
                ),
                "CI_lower": np.exp(
                    ci.loc["Predictor_z", 0]
                ),
                "CI_upper": np.exp(
                    ci.loc["Predictor_z", 1]
                ),
                "P_value": fit.pvalues["Predictor_z"],
                "Converged": fit.mle_retvals[
                    "converged"
                ]
            })

            # Compare motif-only model with
            # motif + CNN model.

            if predictor_name != "AUUUA_motif":

                reduced = sm.Logit(
                    y,
                    X.drop(columns="Predictor_z")
                ).fit(
                    disp=False,
                    maxiter=200
                )

                from scipy.stats import chi2

                lr = max(
                    0,
                    2 * (fit.llf - reduced.llf)
                )

                incremental_rows.append({
                    "Group": group_name,
                    "CNN_model": predictor_name,
                    "Motif_model_AIC": reduced.aic,
                    "Motif_plus_CNN_AIC": fit.aic,
                    "Likelihood_ratio": lr,
                    "P_value": chi2.sf(lr, df=1),
                    "Converged": (
                        fit.mle_retvals["converged"]
                        and reduced.mle_retvals["converged"]
                    )
                })

        except Exception as e:

            print(
                "Regression failed:",
                group_name,
                predictor_name,
                str(e)
            )

# ==========================================
# 10. Multiple testing correction
# ==========================================

enrichment = pd.DataFrame(enrichment_rows)
scores = pd.DataFrame(score_rows)
regression = pd.DataFrame(regression_rows)
incremental = pd.DataFrame(incremental_rows)

for table in [
    enrichment,
    scores,
    regression,
    incremental
]:

    if table.empty:
        continue

    table["Adjusted_p"] = np.nan

    mask = table["P_value"].notna()

    if "Converged" in table.columns:
        mask &= table["Converged"]

    if mask.any():

        table.loc[mask, "Adjusted_p"] = (
            multipletests(
                table.loc[mask, "P_value"],
                method="fdr_bh"
            )[1]
        )

# ==========================================
# 11. Save results
# ==========================================

df.to_csv(
    output / "integrated_gene_data.tsv",
    sep="\t",
    index=False
)

tables = {
    "classifier_vs_DE_enrichment": enrichment,
    "classifier_vs_DE_scores": scores,
    "motif_adjusted_regression": regression,
    "CNN_incremental_value": incremental
}

for name, table in tables.items():

    table.to_csv(
        output / f"{name}.tsv",
        sep="\t",
        index=False
    )

    print(f"\n========== {name} ==========")

    print(
        table.round(5).to_string(index=False)
    )

print("\nAll results saved to:", output)