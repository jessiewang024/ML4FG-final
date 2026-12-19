from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import (
    fisher_exact,
    mannwhitneyu,
    spearmanr
)

from statsmodels.stats.multitest import multipletests

# ==========================================
# 1. Paths and analysis settings
# ==========================================

base = Path(__file__).resolve().parents[3]
output = base / "revision/integration/results"

datasets = {
    "Strictly_unseen": "matched_strictly_unseen_genes.tsv",
    "All_CNN": "matched_all_CNN_genes.tsv"
}

models = {
    "Sequence": "sequence_top10_mean",
    "Sequence_structure": "structure_top10_mean"
}

targets = {
    "Experimental": "experimental_target",
    "High_confidence": "high_confidence_target"
}

experimental_rows = []
score_rows = []
regression_rows = []
stability_rows = []


def standardize(x):
    return (x - x.mean()) / x.std(ddof=0)


# ==========================================
# 2. Analyze both datasets
# ==========================================

for dataset_name, filename in datasets.items():

    df = pd.read_csv(
        output / filename,
        sep="\t"
    )

    assert df["Gene_ID"].is_unique

    y = df["classifier_selected"].astype(int)

    if dataset_name == "Strictly_unseen":
        assert df["CNN_dataset_split"].eq("unseen").all()
        assert df["seen_during_model_development"].eq(0).all()

    assert set(y.unique()) == {0, 1}

    print(f"\n========== {dataset_name} ==========")

    print("Total genes:", len(df))
    print("Selected:", int(y.sum()))
    print("Non-selected:", int((y == 0).sum()))

    # ======================================
    # 3. Experimental target enrichment
    # ======================================

    for target_name, target_col in targets.items():

        target = df[target_col].astype(int)

        a = int(((y == 1) & (target == 1)).sum())
        b = int(((y == 1) & (target == 0)).sum())
        c = int(((y == 0) & (target == 1)).sum())
        d = int(((y == 0) & (target == 0)).sum())

        odds_ratio, p = fisher_exact(
            [[a, b], [c, d]],
            alternative="two-sided"
        )

        selected_rate = a / (a + b)
        other_rate = c / (c + d)

        experimental_rows.append({
            "Dataset": dataset_name,
            "Target_definition": target_name,
            "Selected_targets": a,
            "Selected_total": a + b,
            "Other_targets": c,
            "Other_total": c + d,
            "Selected_target_rate": selected_rate,
            "Other_target_rate": other_rate,
            "Fold_enrichment": (
                selected_rate / other_rate
                if other_rate > 0 else np.nan
            ),
            "Odds_ratio": odds_ratio,
            "P_value": p
        })

    # ======================================
    # 4. CNN binding score comparison
    # ======================================

    for model_name, score_col in models.items():

        scores = df[score_col]

        positive = scores[y == 1]
        negative = scores[y == 0]

        u, p = mannwhitneyu(
            positive,
            negative,
            alternative="two-sided"
        )

        rank_auc = u / (
            len(positive) * len(negative)
        )

        score_rows.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Selected_N": len(positive),
            "Other_N": len(negative),
            "Selected_mean": positive.mean(),
            "Other_mean": negative.mean(),
            "Selected_median": positive.median(),
            "Other_median": negative.median(),
            "Mean_difference": (
                positive.mean() - negative.mean()
            ),
            "Rank_AUC": rank_auc,
            "Rank_biserial": 2 * rank_auc - 1,
            "Mann_Whitney_U": u,
            "P_value": p
        })

        # ==================================
        # 5. Adjusted logistic regression
        # ==================================

        X = pd.DataFrame({
            "CNN_score_z": standardize(scores),
            "UTR_length_z": standardize(
                np.log1p(df["UTR_length"])
            ),
            "AU_content_z": standardize(
                df["mean_window_AU"]
            )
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
                    "Dataset": dataset_name,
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
                dataset_name,
                model_name,
                str(e)
            )

        # ==================================
        # 6. Selection frequency analysis
        # ==================================

        selected_only = df[y == 1].copy()

        rho, p = spearmanr(
            selected_only["selection_frequency"],
            selected_only[score_col]
        )

        stability_rows.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "N_selected": len(selected_only),
            "Spearman_rho": rho,
            "P_value": p
        })


# ==========================================
# 7. Multiple testing correction
# ==========================================

experimental = pd.DataFrame(experimental_rows)
scores = pd.DataFrame(score_rows)
regression = pd.DataFrame(regression_rows)
stability = pd.DataFrame(stability_rows)

for table in [experimental, scores, stability]:

    table["Adjusted_p"] = np.nan

    mask = table["P_value"].notna()

    if mask.any():

        table.loc[mask, "Adjusted_p"] = (
            multipletests(
                table.loc[mask, "P_value"],
                method="fdr_bh"
            )[1]
        )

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


# ==========================================
# 8. Save results
# ==========================================

experimental.to_csv(
    output / "teammate_experimental_enrichment.tsv",
    sep="\t",
    index=False
)

scores.to_csv(
    output / "teammate_CNN_score_comparison.tsv",
    sep="\t",
    index=False
)

regression.to_csv(
    output / "teammate_adjusted_regression.tsv",
    sep="\t",
    index=False
)

stability.to_csv(
    output / "teammate_selection_stability.tsv",
    sep="\t",
    index=False
)


# ==========================================
# 9. Print results
# ==========================================

print("\n========== EXPERIMENTAL ENRICHMENT ==========")

print(
    experimental.round(5).to_string(index=False)
)

print("\n========== CNN SCORE COMPARISON ==========")

print(
    scores.round(5).to_string(index=False)
)

print("\n========== ADJUSTED REGRESSION ==========")

if not regression.empty:

    print(
        regression[
            regression["Variable"] == "CNN_score_z"
        ].round(5).to_string(index=False)
    )

print("\n========== SELECTION STABILITY ==========")

print(
    stability.round(5).to_string(index=False)
)

print("\nAll results saved to:", output)