from pathlib import Path
from multiprocessing import get_context
import time

import numpy as np
import pandas as pd


WINDOW_SIZE = 101
STRIDE = 50
BATCH_SIZE = 512
N_WORKERS = 4
SEEDS = [42, 123, 2026]


def compute_accessibility(seq):

    import RNA

    matrix = RNA.pfl_fold_up(
        seq, 1, 80, 40
    )

    return np.asarray(
        [
            matrix[i][1]
            for i in range(1, len(seq) + 1)
        ],
        dtype=np.float32
    )


def main():

    import torch
    import torch.nn as nn

    torch.set_num_threads(2)

    base = Path(__file__).resolve().parents[1]

    results = base / "results_unfiltered"

    model_dir = (
        results / "processed_sites_cnn_comparison"
    )

    device = torch.device("cpu")

    # Load candidate genes and regions

    regions = pd.read_csv(
        results / "candidate_3utr_sequences.tsv",
        sep="\t",
        dtype={"chromosome": str}
    )

    metadata = pd.read_csv(
        results / "candidate_gene_metadata.tsv",
        sep="\t"
    )

    development_data = pd.read_csv(
        results / "provisional_AU_matched_dataset.tsv",
        sep="\t"
    )

    development_sequences = set(
        development_data.loc[
            development_data["split"].isin(
                ["train", "validation"]
            ),
            "sequence"
        ]
    )

    # Same architecture as CNN training

    class BindingCNN(nn.Module):

        def __init__(self, input_channels):

            super().__init__()

            self.features = nn.Sequential(
                nn.Conv1d(
                    input_channels, 32,
                    kernel_size=7, padding=3
                ),
                nn.ReLU(),
                nn.Conv1d(
                    32, 32,
                    kernel_size=5, padding=2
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

    def load_models(name, channels):

        models = []

        for seed in SEEDS:

            model = BindingCNN(channels)

            state = torch.load(
                model_dir / f"{name}_seed{seed}.pt",
                map_location=device,
                weights_only=True
            )

            model.load_state_dict(state)

            model.to(device)
            model.eval()

            models.append(model)

        return models

    sequence_models = load_models(
        "sequence_only", 4
    )

    structure_models = load_models(
        "sequence_structure", 5
    )

    print("All six CNN checkpoints loaded.")

    # One-hot encoding

    lookup = np.zeros(256, dtype=np.int64)

    for i, nt in enumerate(b"ACGU"):
        lookup[nt] = i

    identity = np.eye(4, dtype=np.float32)

    def encode(sequences):

        raw = np.frombuffer(
            "".join(sequences).encode("ascii"),
            dtype=np.uint8
        ).reshape(-1, WINDOW_SIZE)

        return identity[
            lookup[raw]
        ].transpose(0, 2, 1).copy()

    def ensemble_predict(models, X):

        tensor = torch.from_numpy(
            X
        ).to(device)

        with torch.no_grad():

            predictions = [
                torch.sigmoid(
                    model(tensor)
                ).cpu().numpy()
                for model in models
            ]

        return np.mean(
            predictions, axis=0
        )

    # Generate sliding windows

    def generate_windows(group):

        windows = {}

        for row in group.itertuples(index=False):

            seq = row.sequence

            offsets = set(range(
                0,
                len(seq) - WINDOW_SIZE + 1,
                STRIDE
            ))

            offsets.add(
                len(seq) - WINDOW_SIZE
            )

            for offset in sorted(offsets):

                window = seq[
                    offset:offset + WINDOW_SIZE
                ]

                if len(window) != WINDOW_SIZE:
                    continue

                if not set(window).issubset(
                    {"A", "C", "G", "U"}
                ):
                    continue

                if window in development_sequences:
                    continue

                if row.strand == "+":

                    start = row.start + offset

                else:

                    start = (
                        row.end
                        - offset
                        - WINDOW_SIZE
                        + 1
                    )

                key = (
                    row.chromosome,
                    start,
                    start + WINDOW_SIZE - 1,
                    row.strand
                )

                if key in windows:

                    assert windows[key] == window

                else:

                    windows[key] = window

        return list(windows.values())

    # Gene-level aggregation

    def top10_mean(scores):

        scores = np.asarray(scores)

        k = max(
            1, int(np.ceil(len(scores) * 0.1))
        )

        return float(
            np.sort(scores)[-k:].mean()
        )

    print("Candidate genes:", len(metadata))
    print("Candidate UTR regions:", len(regions))

    start_time = time.time()

    rows = []
    total_windows = 0
    excluded_genes = 0

    groups = regions.groupby(
        "Gene_ID", sort=True
    )

    with get_context("spawn").Pool(
        N_WORKERS
    ) as pool:

        for i, (gene_id, group) in enumerate(
            groups, start=1
        ):

            sequences = generate_windows(group)

            if not sequences:

                excluded_genes += 1
                continue

            sequence_scores = []
            structure_scores = []

            for start in range(
                0, len(sequences), BATCH_SIZE
            ):

                batch = sequences[
                    start:start + BATCH_SIZE
                ]

                X_sequence = encode(batch)

                accessibility = np.stack(
                    pool.map(
                        compute_accessibility,
                        batch,
                        chunksize=16
                    )
                )

                assert np.isfinite(
                    accessibility
                ).all()

                assert (
                    (accessibility >= 0)
                    & (accessibility <= 1.000001)
                ).all()

                X_structure = np.concatenate(
                    [
                        X_sequence,
                        accessibility[:, None, :]
                    ],
                    axis=1
                )

                sequence_scores.extend(
                    ensemble_predict(
                        sequence_models,
                        X_sequence
                    )
                )

                structure_scores.extend(
                    ensemble_predict(
                        structure_models,
                        X_structure
                    )
                )

            n_windows = len(sequences)

            total_windows += n_windows

            mean_au = np.mean([
                (seq.count("A") + seq.count("U"))
                / WINDOW_SIZE
                for seq in sequences
            ])

            rows.append({

                "Gene_ID": gene_id,

                "n_windows": n_windows,

                "mean_window_AU": mean_au,

                "sequence_mean":
                    np.mean(sequence_scores),

                "sequence_max":
                    np.max(sequence_scores),

                "sequence_top10_mean":
                    top10_mean(sequence_scores),

                "structure_mean":
                    np.mean(structure_scores),

                "structure_max":
                    np.max(structure_scores),

                "structure_top10_mean":
                    top10_mean(structure_scores)

            })

            if i % 100 == 0:

                elapsed = time.time() - start_time

                print(
                    f"Genes: {i}/{len(groups)} | "
                    f"Windows: {total_windows:,} | "
                    f"Elapsed: {elapsed / 60:.1f} min",
                    flush=True
                )

                pd.DataFrame(rows).to_csv(
                    results / "candidate_scores.partial.tsv",
                    sep="\t",
                    index=False
                )

    scores = pd.DataFrame(rows)

    merged = metadata.merge(
        scores,
        on="Gene_ID",
        how="inner",
        validate="one_to_one"
    )

    merged = merged.sort_values(
        "structure_top10_mean",
        ascending=False
    )

    output = (
        results / "CNN_predicted_gene_scores.tsv"
    )

    merged.to_csv(
        output,
        sep="\t",
        index=False
    )

    independent = merged[
        merged["seen_during_model_development"] == 0
    ]

    independent.to_csv(
        results / "CNN_independent_gene_scores.tsv",
        sep="\t",
        index=False
    )


    unseen = merged[
        merged["CNN_dataset_split"] == "unseen"
    ].copy()

    unseen.to_csv(
        results / "CNN_unseen_gene_scores.tsv",
        sep="\t",
        index=False
    )

    print("Strictly unseen genes:", len(unseen))

    print("\nPrediction completed.")

    print("Scored genes:", len(merged))
    print("Excluded genes:", excluded_genes)
    print("Total scored windows:", total_windows)
    print("Independent genes:", len(independent))

    print("\nTop 10 predicted genes:")

    print(
        merged[
            [
                "Gene_name",
                "experimental_target",
                "structure_top10_mean",
                "CNN_dataset_split"
            ]
        ].head(10)
    )

    print(
        "Total minutes:",
        (time.time() - start_time) / 60
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()