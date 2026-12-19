from pathlib import Path
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score
)

base = Path(__file__).resolve().parents[2]
results_dir = base / "revision/results_unfiltered"

# Load preliminary AU-matched dataset

data = pd.read_csv(
    results_dir / "provisional_AU_matched_dataset.tsv",
    sep="\t"
)

# Count overlapping AUUUA motifs

def count_motif(seq):
    return sum(
        seq[i:i+5] == "AUUUA"
        for i in range(len(seq) - 4)
    )

data["AUUUA_count"] = data["sequence"].apply(count_motif)

print("AUUUA motif distribution:")

print(
    data.groupby("label")["AUUUA_count"].describe()
)

print("\nFraction containing AUUUA:")

print(
    data.groupby("label")["AUUUA_count"]
    .apply(lambda x: (x > 0).mean())
)

# Load existing gene-level splits

train = data[data["split"] == "train"]
val = data[data["split"] == "validation"]

# Define baseline models

models = {
    "AU_only": ["AU_content"],
    "AUUUA_motif": ["AUUUA_count"]
}

results = []

for name, features in models.items():

    model = LogisticRegression(
        random_state=42,
        max_iter=1000
    )

    model.fit(
        train[features],
        train["label"]
    )

    probabilities = model.predict_proba(
        val[features]
    )[:, 1]

    predictions = model.predict(val[features])

    result = {
        "Model": name,
        "Split": "validation",
        "AUROC": roc_auc_score(
            val["label"], probabilities
        ),
        "AUPRC": average_precision_score(
            val["label"], probabilities
        ),
        "Accuracy": accuracy_score(
            val["label"], predictions
        ),
        "F1": f1_score(
            val["label"], predictions
        ),
        "Coefficient": model.coef_[0][0]
    }

    results.append(result)

    data[f"{name}_probability"] = (
        model.predict_proba(data[features])[:, 1]
    )

# Save results

metrics = pd.DataFrame(results)

print("\nBaseline results:")
print(metrics.to_string(index=False))

metrics.to_csv(
    results_dir / "provisional_baseline_metrics.tsv",
    sep="\t",
    index=False
)

data.to_csv(
    results_dir / "provisional_baseline_predictions.tsv",
    sep="\t",
    index=False
)

print("\nBaseline results saved.")
print("Test evaluation reserved for final comparison.")