from pathlib import Path
import gzip
import csv

base = Path(__file__).resolve().parents[2]
output_dir = base / "revision/data/author_method"
output_dir.mkdir(parents=True, exist_ok=True)

wt_samples = {
    "GSM5362633": "WT_rep1",
    "GSM5362634": "WT_rep2",
    "GSM5362635": "WT_rep3",
}

for sample, label in wt_samples.items():

    files = list(base.glob(f"{sample}*.bedgraph.gz"))

    if len(files) != 1:
        raise ValueError(f"Expected one file for {sample}")

    input_file = files[0]
    output_file = output_dir / f"{label}.txt"

    n_sites = 0

    with gzip.open(input_file, "rt") as fin, \
         open(output_file, "w", newline="") as fout:

        writer = csv.writer(fout, delimiter="\t")

        writer.writerow([
            "chrom",
            "position",
            "strand",
            "score"
        ])

        for line in fin:

            if line.startswith(("track", "#", "browser")):
                continue

            if not line.strip():
                continue

            chrom, start, end, signal = line.split()

            start = int(start)
            end = int(end)
            signal = float(signal)

            if end - start != 1:
                raise ValueError("Expected single-nucleotide sites")

            if signal == 0:
                raise ValueError("Cannot determine strand from zero signal")

            strand = "+" if signal > 0 else "-"

            writer.writerow([
                chrom,
                start + 1,
                strand,
                abs(signal)
            ])

            n_sites += 1

    print(f"{label}: {n_sites:,} sites")
    print(f"Saved: {output_file.name}")