from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
)

base = Path(__file__).resolve().parents[1]
results = base / "results_unfiltered"

model_dir = results / "processed_sites_cnn_comparison"

data = pd.read_csv(
    results / "provisional_AU_matched_dataset.tsv",
    sep="\t"
)

with np.load(
    results / "provisional_rna_structure.npz",
    allow_pickle=False
) as features:

    structure = features["unpaired"].astype(np.float32)

    assert np.array_equal(
        data["sequence"].to_numpy(dtype=str),
        features["sequences"]
    )

assert structure.shape == (len(data), 101)

assert data.groupby("Gene_ID")["split"].nunique().max() == 1
assert data["sequence"].is_unique

train = data[data["split"] == "train"]
test = data[data["split"] == "test"]

test_idx = test.index.to_numpy()

y_train = train["label"].to_numpy()
y_test = test["label"].to_numpy()

print("Training sequences:", len(train))
print("Test sequences:", len(test))
print("Test genes:", test["Gene_ID"].nunique())
print("Gene-level leakage check passed.")

records = []

prediction_table = test[
    ["Gene_ID", "chromosome", "position", "label"]
].copy()


def evaluate(name, seed, probabilities):

    predictions = probabilities >= 0.5

    metrics = {
        "Model": name,
        "Seed": seed,
        "AUROC": roc_auc_score(
            y_test, probabilities
        ),
        "AUPRC": average_precision_score(
            y_test, probabilities
        ),
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "F1": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),
    }

    records.append(metrics)

    prediction_table[
        f"{name}_{seed}"
    ] = probabilities

    print(metrics)


# AU-content baseline

au_model = LogisticRegression(
    random_state=42
)

au_model.fit(
    train[["AU_content"]],
    y_train
)

evaluate(
    "AU_only",
    42,
    au_model.predict_proba(
        test[["AU_content"]]
    )[:, 1]
)


# AUUUA motif baseline

def motif_count(sequence):

    return len(
        re.findall(r"(?=AUUUA)", sequence)
    )


train_motif = (
    train["sequence"]
    .map(motif_count)
    .to_numpy()
    .reshape(-1, 1)
)

test_motif = (
    test["sequence"]
    .map(motif_count)
    .to_numpy()
    .reshape(-1, 1)
)

motif_model = LogisticRegression(
    random_state=42
)

motif_model.fit(
    train_motif,
    y_train
)

evaluate(
    "AUUUA_motif",
    42,
    motif_model.predict_proba(
        test_motif
    )[:, 1]
)


# CNN inputs

mapping = {
    "A": 0,
    "C": 1,
    "G": 2,
    "U": 3
}

X_sequence = np.zeros(
    (len(test), 4, 101),
    dtype=np.float32
)

for i, sequence in enumerate(test["sequence"]):

    for j, nucleotide in enumerate(sequence):

        X_sequence[i, mapping[nucleotide], j] = 1.0

X_structure = np.concatenate(
    [
        X_sequence,
        structure[test_idx][:, None, :]
    ],
    axis=1
)


# CNN architecture

class BindingCNN(nn.Module):

    def __init__(self, input_channels):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(
                input_channels, 32, 7, padding=3
            ),

            nn.ReLU(),

            nn.Conv1d(
                32, 32, 5, padding=2
            ),

            nn.ReLU(),

            nn.AdaptiveMaxPool1d(1)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.3),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.classifier(
            self.features(x)
        ).squeeze(1)


# Evaluate previously saved models

seeds = [42, 123, 2026]

experiments = [
    ("sequence_only", X_sequence),
    ("sequence_structure", X_structure)
]

for name, X in experiments:

    seed_predictions = []

    for seed in seeds:

        model = BindingCNN(X.shape[1])

        state = torch.load(
            model_dir / f"{name}_seed{seed}.pt",
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state)

        model.eval()

        with torch.no_grad():

            probabilities = torch.sigmoid(
                model(torch.from_numpy(X))
            ).numpy()

        seed_predictions.append(probabilities)

        evaluate(name, seed, probabilities)

    # Equal-weight ensemble across all three seeds

    ensemble = np.mean(
        seed_predictions,
        axis=0
    )

    evaluate(
        name + "_ensemble",
        "all",
        ensemble
    )


# Save results

metrics = pd.DataFrame(records)

metrics.to_csv(
    model_dir / "test_metrics.tsv",
    sep="\t",
    index=False
)

prediction_table.to_csv(
    model_dir / "test_predictions.tsv",
    sep="\t",
    index=False
)

summary = metrics.groupby("Model")[
    ["AUROC", "AUPRC", "Accuracy", "F1"]
].agg(["mean", "std"])

summary.to_csv(
    model_dir / "test_summary.tsv",
    sep="\t"
)

print("\nHeld-out test performance:")

print(summary)

print("\nAll test results saved.")