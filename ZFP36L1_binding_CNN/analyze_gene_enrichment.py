
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from scipy.stats import mannwhitneyu, fisher_exact
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)
from statsmodels.stats.multitest import multipletests

# ----------------------------------------
# 1. Load strictly unseen genes
# ----------------------------------------

base = Path(__file__).resolve().parent
results = base / "revision/results_unfiltered"
output = results / "gene_enrichment"

output.mkdir(exist_ok=True)

df = pd.read_csv(
    results / "CNN_unseen_gene_scores.tsv",
    sep="\t"
)

assert df["Gene_ID"].is_unique
assert df["CNN_dataset_split"].eq("unseen").all()

models = {
    "Sequence": "sequence_top10_mean",
    "Sequence_structure": "structure_top10_mean"
}

targets = {
    "Original": "experimental_target",
    "High_confidence": "high_confidence_target"
}

print("Total unseen genes:", len(df))

# ----------------------------------------
# 2. Prepare covariates
# ----------------------------------------

df["log_UTR_length"] = np.log1p(
    df["UTR_length"]
)

def standardize(x):
    return (x - x.mean()) / x.std(ddof=0)

df["UTR_length_z"] = standardize(
    df["log_UTR_length"]
)

df["AU_content_z"] = standardize(
    df["mean_window_AU"]
)

summary_rows = []
enrichment_rows = []
regression_rows = []

# ----------------------------------------
# 3. Gene-level evaluation
# ----------------------------------------

for target_name, target_col in targets.items():

    y = df[target_col].astype(int)

    assert set(y.unique()) == {0, 1}

    prevalence = y.mean()

    for model_name, score_col in models.items():

        scores = df[score_col]

        positive = scores[y == 1]
        negative = scores[y == 0]

        auroc = roc_auc_score(y, scores)

        auprc = average_precision_score(
            y, scores
        )

        u, p = mannwhitneyu(
            positive,
            negative,
            alternative="two-sided"
        )

        summary_rows.append({
            "Target_definition": target_name,
            "Model": model_name,
            "N_genes": len(df),
            "N_targets": int(y.sum()),
            "Target_prevalence": prevalence,
            "Target_mean_score": positive.mean(),
            "Other_mean_score": negative.mean(),
            "Mean_difference": (
                positive.mean() - negative.mean()
            ),
            "AUROC": auroc,
            "AUPRC": auprc,
            "Random_AUPRC": prevalence,
            "AUPRC_fold_over_random": (
                auprc / prevalence
            ),
            "Mann_Whitney_U": u,
            "Mann_Whitney_p": p
        })

        # --------------------------------
        # 4. Top-ranked gene enrichment
        # --------------------------------

        ranked = df.sort_values(
            [score_col, "Gene_ID"],
            ascending=[False, True]
        )

        for fraction in [0.01, 0.05, 0.10, 0.20]:

            k = int(np.ceil(len(df) * fraction))

            top = ranked.iloc[:k]

            a = int(top[target_col].sum())
            b = k - a
            c = int(y.sum()) - a
            d = len(df) - k - c

            odds_ratio, fisher_p = fisher_exact(
                [[a, b], [c, d]],
                alternative="greater"
            )

            enrichment_rows.append({
                "Target_definition": target_name,
                "Model": model_name,
                "Top_fraction": fraction,
                "Top_N": k,
                "Observed_targets": a,
                "Expected_targets": k * prevalence,
                "Precision": a / k,
                "Recall": a / y.sum(),
                "Fold_enrichment": (
                    (a / k) / prevalence
                ),
                "Odds_ratio": odds_ratio,
                "Fisher_p": fisher_p
            })

        # --------------------------------
        # 5. Adjusted logistic regression
        # --------------------------------

        X = pd.DataFrame({
            "CNN_score_z": standardize(scores),
            "UTR_length_z": df["UTR_length_z"],
            "AU_content_z": df["AU_content_z"]
        })

        X = sm.add_constant(X)

        try:
            fit = sm.Logit(y, X).fit(
                disp=False,
                maxiter=200
            )

            ci = fit.conf_int()

            for variable in X.columns:

                regression_rows.append({
                    "Target_definition": target_name,
                    "Model": model_name,
                    "Variable": variable,
                    "Coefficient": fit.params[variable],
                    "Odds_ratio": np.exp(
                        fit.params[variable]
                    ),
                    "CI_lower": np.exp(
                        ci.loc[variable, 0]
                    ),
                    "CI_upper": np.exp(
                        ci.loc[variable, 1]
                    ),
                    "P_value": fit.pvalues[variable],
                    "Converged": fit.mle_retvals[
                        "converged"
                    ]
                })

        except Exception as e:
            print(
                "Regression failed:",
                target_name,
                model_name,
                str(e)
            )

        # --------------------------------
        # 6. Save top 100 predicted genes
        # --------------------------------

        ranked.head(100).to_csv(
            output / (
                f"{model_name}_{target_name}_"
                "top100.tsv"
            ),
            sep="\t",
            index=False
        )

# ----------------------------------------
# 7. Multiple testing correction
# ----------------------------------------

summary = pd.DataFrame(summary_rows)
enrichment = pd.DataFrame(enrichment_rows)
regression = pd.DataFrame(regression_rows)

summary["Adjusted_p"] = multipletests(
    summary["Mann_Whitney_p"],
    method="fdr_bh"
)[1]

enrichment["Adjusted_p"] = multipletests(
    enrichment["Fisher_p"],
    method="fdr_bh"
)[1]

if not regression.empty:

    regression["Adjusted_p"] = np.nan

    mask = (
        regression["Variable"].eq("CNN_score_z")
        & regression["Converged"]
        & regression["P_value"].notna()
    )

    if mask.any():
        regression.loc[mask, "Adjusted_p"] = (
            multipletests(
                regression.loc[mask, "P_value"],
                method="fdr_bh"
            )[1]
        )

# ----------------------------------------
# 8. Save results
# ----------------------------------------

summary.to_csv(
    output / "gene_prediction_metrics.tsv",
    sep="\t",
    index=False
)

enrichment.to_csv(
    output / "top_ranked_enrichment.tsv",
    sep="\t",
    index=False
)

regression.to_csv(
    output / "adjusted_logistic_regression.tsv",
    sep="\t",
    index=False
)

# ----------------------------------------
# 9. Plot score distributions
# ----------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 8)
)

for i, (target_name, target_col) in enumerate(
    targets.items()
):

    for j, (model_name, score_col) in enumerate(
        models.items()
    ):

        ax = axes[i, j]

        positive = df.loc[
            df[target_col] == 1,
            score_col
        ]

        negative = df.loc[
            df[target_col] == 0,
            score_col
        ]

        ax.boxplot(
            [negative, positive],
            showfliers=False
        )

        ax.set_xticks([1, 2])
        ax.set_xticklabels([
            f"Other\n(n={len(negative)})",
            f"Target\n(n={len(positive)})"
        ])

        ax.set_title(
            f"{target_name} | {model_name}"
        )

        ax.set_ylabel("CNN binding score")

plt.tight_layout()

plt.savefig(
    output / "gene_score_distributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ----------------------------------------
# 10. Precision-recall curves
# ----------------------------------------

for target_name, target_col in targets.items():

    y = df[target_col]

    plt.figure(figsize=(6, 5))

    for model_name, score_col in models.items():

        precision, recall, _ = (
            precision_recall_curve(
                y, df[score_col]
            )
        )

        ap = average_precision_score(
            y, df[score_col]
        )

        plt.plot(
            recall,
            precision,
            label=f"{model_name} (AP={ap:.4f})"
        )

    plt.axhline(
        y.mean(),
        linestyle="--",
        label=f"Random ({y.mean():.4f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{target_name} targets")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / f"PR_curve_{target_name}.png",
        dpi=300
    )

    plt.close()

# ----------------------------------------
# 11. Print final results
# ----------------------------------------

print("\n========== GENE PREDICTION ==========")

print(summary[[
    "Target_definition",
    "Model",
    "N_targets",
    "Target_mean_score",
    "Other_mean_score",
    "AUROC",
    "AUPRC",
    "AUPRC_fold_over_random",
    "Adjusted_p"
]].to_string(index=False))

print("\n========== TOP 10% ENRICHMENT ==========")

print(
    enrichment[
        enrichment["Top_fraction"] == 0.10
    ].to_string(index=False)
)

print("\n========== ADJUSTED REGRESSION ==========")

if not regression.empty:

    print(
        regression[
            regression["Variable"] == "CNN_score_z"
        ].to_string(index=False)
    )

print("\nAll results saved to:", output)
