from pathlib import Path
import time
import numpy as np
import pandas as pd
import RNA

base = Path(__file__).resolve().parents[2]
results_dir = base / "revision/results_unfiltered"

input_file = (
    results_dir / "provisional_AU_matched_dataset.tsv"
)

output_file = (
    results_dir / "provisional_rna_structure.npz"
)

WINDOW_SIZE = 80
MAX_BP_SPAN = 40
UNPAIRED_LENGTH = 1
SEQUENCE_LENGTH = 101

# Step 1: Load dataset

data = pd.read_csv(input_file, sep="\t")

sequences = data["sequence"].tolist()

print("ViennaRNA version:", RNA.__version__)
print("Total sequences:", len(sequences))

# Step 2: Calculate unpaired probabilities

def compute_structure(sequence):

    matrix = RNA.pfl_fold_up(
        sequence,
        UNPAIRED_LENGTH,
        WINDOW_SIZE,
        MAX_BP_SPAN
    )

    probabilities = np.array([
        matrix[i][1]
        for i in range(1, len(sequence) + 1)
    ], dtype=np.float32)

    assert len(probabilities) == SEQUENCE_LENGTH

    assert np.isfinite(probabilities).all()

    assert probabilities.min() >= -1e-6

    assert probabilities.max() <= 1 + 1e-6

    return np.clip(probabilities, 0, 1)


# Step 3: Batch processing

start_time = time.time()

structures = []

for i, sequence in enumerate(sequences, start=1):

    features = compute_structure(sequence)

    structures.append(features)

    if i % 100 == 0 or i == len(sequences):

        elapsed = time.time() - start_time

        print(
            f"Processed {i}/{len(sequences)} "
            f"({100 * i / len(sequences):.1f}%) "
            f"| Elapsed: {elapsed:.1f}s",
            flush=True
        )

structures = np.stack(structures)

# Step 4: Validate structure feature matrix

assert structures.shape == (
    len(sequences),
    SEQUENCE_LENGTH
)

assert np.isfinite(structures).all()

# Step 5: Save structure features with sequence IDs

np.savez_compressed(
    output_file,
    sequences=np.array(sequences),
    unpaired=structures,
    window_size=WINDOW_SIZE,
    max_bp_span=MAX_BP_SPAN,
    unpaired_length=UNPAIRED_LENGTH,
    viennarna_version=RNA.__version__
)

print("\nStructure feature summary:")

print("Shape:", structures.shape)
print("Minimum:", structures.min())
print("Maximum:", structures.max())
print("Mean:", structures.mean())

print(
    "Total processing time:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("\nSaved:", output_file)