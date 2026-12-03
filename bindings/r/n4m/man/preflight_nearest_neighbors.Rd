\name{preflight_nearest_neighbors}
\alias{preflight_nearest_neighbors}
\alias{preflight_local_contrast}
\alias{preflight_tolerance_pairs}
\alias{preflight_factor_association}
\title{Native Preflight Neighborhoods and Target Diagnostics}
\description{Compare neighboring observations and estimate target associations using native Methods diagnostics.}
\usage{
preflight_nearest_neighbors(query, reference, k, query_groups = NULL,
                            reference_groups = NULL)
preflight_local_contrast(targets, neighbors, groups = NULL, categorical = FALSE)
preflight_tolerance_pairs(query, tolerance, reference = NULL, max_pairs = 0L,
                          query_groups = NULL, reference_groups = NULL)
preflight_factor_association(codes, targets, categorical = FALSE,
                             permutations = 0L, seed = 0)
}
\arguments{
  \item{query,reference}{Numeric observation-by-feature matrices. Omit the
  reference for pairs within the query matrix.}
  \item{k}{Positive number of neighbor slots per row.}
  \item{query_groups,reference_groups,groups}{Optional integer group codes per
  observation. Equal-group rows are excluded. Both codes are required for
  grouped comparisons across two matrices.}
  \item{targets}{One numeric target or integer category code per observation.}
  \item{neighbors}{Observation-by-slot neighbor index matrix. Indices start at 0.
  Missing slots use -1.}
  \item{categorical}{Whether the targets are category codes.}
  \item{tolerance}{Positive root-mean-square distance cutoff.}
  \item{max_pairs}{Maximum number of pairs returned. Counts and endpoint flags
  include all accepted pairs even with zero storage.}
  \item{codes}{Integer factor code for every target.}
  \item{permutations}{Number of target permutations.}
  \item{seed}{Exact nonnegative number or decimal uint64 string.}
}
\value{
Neighbor and pair indices are zero-based. Neighbor results contain aligned
index and distance matrices. Pair results include indices, distances, group
endpoint flags and total and candidate counts. Contrast and association
report their numerical estimates and supporting diagnostics.
}
