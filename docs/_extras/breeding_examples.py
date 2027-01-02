"""Named inputs shared by the five generated breeding examples."""

INPUTS = {
    "models.genomic.hybrid_gblup": (
        ("mother", "father"),
        "Concatenate maternal and paternal marker counts per plot. Supply disjoint parent labels.",
    ),
    "models.genomic.two_stage": (
        ("genotype", "trial"),
        "Supply a marker row and a yield per plot, with replication of genotypes in each trial.",
    ),
    "utilities.genomic.inbred_parents": (
        ("mother", "father"),
        "Use F1 calls in X and one label for each parent per cross.",
    ),
    "utilities.genomic.candidate_rank": (
        ("id",),
        "Use a column of predicted values in X and one unique label per candidate.",
    ),
    "diagnostics.genomic.panel_stability": (
        ("chromosome", "maf_bin"),
        "Use a binary replicate by marker matrix X and a chromosome and frequency bin per marker.",
    ),
}
