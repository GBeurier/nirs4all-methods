"""Named inputs shared by the generated breeding examples."""

INPUTS = {
    "models.genomic.hybrid_gblup": (
        ("mother", "father"),
        "Concatenate maternal and paternal marker counts per plot. Mothers and fathers belong to two pools without a common label.",
    ),
    "models.genomic.two_stage": (
        ("genotype", "trial"),
        "Supply a marker row and a yield per plot, with replication of genotypes in each trial.",
    ),
    "utilities.genomic.inbred_parents": (
        ("mother", "father"),
        "Use F1 calls in X and one label for each parent per cross.",
    ),
    "utilities.genomic.parent_probabilities": (
        ("mother", "father"),
        "Use one row of marker calls per plant in X, with the labels of its two parents.",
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

# Procedures that read named inputs only. A kernel goes with the labels of its rows.
WITHOUT_X = {
    "utilities.genomic.pedigree": (
        "factors",
        {"id": "id", "mother": "mother", "father": "father"},
        "Use one label per individual, in any order. Write 0 for an unknown parent.",
    ),
    "utilities.genomic.single_step": (
        "kernels",
        {"A": "ids", "G": "genotyped"},
        "A is the pedigree relationship of the individuals ids. G is the genomic relationship of the individuals genotyped.",
    ),
}
