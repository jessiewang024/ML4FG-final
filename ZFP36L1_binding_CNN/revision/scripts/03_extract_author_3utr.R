library(tidyverse)

# Load combined WT binding sites
sites <- read_tsv(
  "revision/results/author_WT_combined.tsv",
  show_col_types = FALSE
)

cat("Total combined WT records:", nrow(sites), "\n")

# Genomic feature distribution
cat("\nFeature distribution:\n")
print(table(sites$Feature))

# Select 3' UTR binding sites
utr3_sites <- sites %>%
  filter(Feature == "UTR3") %>%
  filter(!is.na(Gene_ID))

# Save binding sites
write_tsv(
  utr3_sites,
  "revision/results/author_positive_3utr_sites.tsv"
)

# Extract unique target genes
target_genes <- utr3_sites %>%
  distinct(Gene_ID, Gene_name)

write_tsv(
  target_genes,
  "revision/results/author_target_genes.tsv"
)

cat("\n3' UTR binding-site records:",
    nrow(utr3_sites), "\n")

cat("Unique 3' UTR binding positions:",
    nrow(distinct(utr3_sites, chromosome, position, strand)), "\n")

cat("Unique target genes:",
    n_distinct(target_genes$Gene_ID), "\n")

cat("\nReplicate support:\n")
print(table(utr3_sites$nReplicates))