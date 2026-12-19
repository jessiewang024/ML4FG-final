from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
)

# Configuration

SEEDS = [42, 123, 2026]
MAX_EPOCHS = 30
PATIENCE = 6
BATCH_SIZE = 64
LEARNING_RATE = 0.001

device = torch.device("cpu")

base = Path(__file__).resolve().parents[1]
results = base / "results_unfiltered"

output = results / "processed_sites_cnn_comparison"
output.mkdir(parents=True, exist_ok=True)

dataset_file = results / "provisional_AU_matched_dataset.tsv"

data = pd.read_csv(dataset_file, sep="\t")

with np.load(
    results / "provisional_rna_structure.npz",
    allow_pickle=False
) as features:

    structure = features["unpaired"].astype(np.float32)
    saved_sequences = features["sequences"]

# Quality control

assert np.array_equal(
    data["sequence"].to_numpy(dtype=str),
    saved_sequences
)

assert structure.shape == (len(data), 101)

assert np.isfinite(structure).all()

assert ((structure >= 0) & (structure <= 1)).all()

assert data.groupby("Gene_ID")["split"].nunique().max() == 1

assert data["sequence"].is_unique

print("Dataset size:", len(data))
print("Gene-level leakage check passed.")
print("Sequence duplication check passed.")
print("RNA structure alignment check passed.")

# One-hot encoding

mapping = {
    "A": 0,
    "C": 1,
    "G": 2,
    "U": 3
}

X_sequence = np.zeros(
    (len(data), 4, 101),
    dtype=np.float32
)

for i, seq in enumerate(data["sequence"]):

    assert len(seq) == 101

    for j, nucleotide in enumerate(seq):
        X_sequence[i, mapping[nucleotide], j] = 1.0

X_structure = np.concatenate(
    [X_sequence, structure[:, None, :]],
    axis=1
)

labels = data["label"].to_numpy(dtype=np.float32)

train_idx = np.flatnonzero(
    data["split"].to_numpy() == "train"
)

val_idx = np.flatnonzero(
    data["split"].to_numpy() == "validation"
)

# Shared CNN architecture

class BindingCNN(nn.Module):

    def __init__(self, input_channels):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(
                input_channels,
                32,
                kernel_size=7,
                padding=3
            ),

            nn.ReLU(),

            nn.Conv1d(
                32,
                32,
                kernel_size=5,
                padding=2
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


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(X, indices, shuffle, seed):

    dataset = TensorDataset(

        torch.from_numpy(X[indices]),

        torch.from_numpy(labels[indices])
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator
    )


def evaluate(model, loader, criterion):

    model.eval()

    predictions = []
    observed = []
    total_loss = 0.0

    with torch.no_grad():

        for X, y in loader:

            X = X.to(device)
            y = y.to(device)

            logits = model(X)

            loss = criterion(logits, y)

            total_loss += loss.item() * len(y)

            predictions.extend(
                torch.sigmoid(logits).cpu().numpy()
            )

            observed.extend(
                y.cpu().numpy()
            )

    predictions = np.asarray(predictions)
    observed = np.asarray(observed)

    binary_predictions = predictions >= 0.5

    return {

        "loss": total_loss / len(observed),

        "AUROC": roc_auc_score(
            observed, predictions
        ),

        "AUPRC": average_precision_score(
            observed, predictions
        ),

        "Accuracy": accuracy_score(
            observed, binary_predictions
        ),

        "F1": f1_score(
            observed,
            binary_predictions,
            zero_division=0
        )
    }


# Train both architectures

all_results = []
all_history = []

experiments = [
    ("sequence_only", X_sequence),
    ("sequence_structure", X_structure)
]

for model_name, X in experiments:

    for seed in SEEDS:

        print("\n" + "=" * 60)

        print(
            f"Model: {model_name} | Seed: {seed}"
        )

        set_seed(seed)

        train_loader = make_loader(
            X, train_idx, True, seed
        )

        val_loader = make_loader(
            X, val_idx, False, seed
        )

        model = BindingCNN(
            X.shape[1]
        ).to(device)

        criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        best_auc = -np.inf
        best_state = None
        best_metrics = None
        best_epoch = None

        epochs_without_improvement = 0

        for epoch in range(1, MAX_EPOCHS + 1):

            model.train()

            train_loss = 0.0

            for batch_X, batch_y in train_loader:

                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                optimizer.zero_grad()

                logits = model(batch_X)

                loss = criterion(
                    logits, batch_y
                )

                loss.backward()
                optimizer.step()

                train_loss += (
                    loss.item() * len(batch_y)
                )

            train_loss /= len(train_idx)

            metrics = evaluate(
                model, val_loader, criterion
            )

            all_history.append({
                "Model": model_name,
                "Seed": seed,
                "Epoch": epoch,
                "Train_loss": train_loss,
                **metrics
            })

            print(
                f"Epoch {epoch:02d} | "
                f"Train loss: {train_loss:.4f} | "
                f"Val AUROC: {metrics['AUROC']:.4f} | "
                f"Val AUPRC: {metrics['AUPRC']:.4f}"
            )

            if metrics["AUROC"] > best_auc:

                best_auc = metrics["AUROC"]

                best_state = copy.deepcopy(
                    model.state_dict()
                )

                best_metrics = metrics.copy()

                best_epoch = epoch

                epochs_without_improvement = 0

            else:

                epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:

                print("Early stopping.")
                break

        torch.save(
            best_state,
            output / f"{model_name}_seed{seed}.pt"
        )

        all_results.append({

            "Model": model_name,

            "Seed": seed,

            "Best_epoch": best_epoch,

            **best_metrics
        })

        print("Best epoch:", best_epoch)

        print("Best metrics:", best_metrics)

        # Save after every completed experiment

        pd.DataFrame(all_results).to_csv(
            output / "validation_results.tsv",
            sep="\t",
            index=False
        )

        pd.DataFrame(all_history).to_csv(
            output / "training_history.tsv",
            sep="\t",
            index=False
        )

# Summarize variation across random seeds

results_df = pd.DataFrame(all_results)

summary = results_df.groupby("Model")[
    ["AUROC", "AUPRC", "Accuracy", "F1"]
].agg(["mean", "std"])

print("\nValidation performance across seeds:")

print(summary)

summary.to_csv(
    output / "validation_summary.tsv",
    sep="\t"
)

print("\nAll experiments completed.")
print("Test set remains untouched.")
print("Saved to:", output)