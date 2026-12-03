\name{permdisp}
\alias{permdisp}
\title{Permutation Test of Group Dispersions}
\usage{permdisp(x, groups, permutations = 0L, seed = 0L)}
\arguments{
  \item{x}{Finite numeric matrix with observations in rows.}
  \item{groups}{One integer group code per row.}
  \item{permutations}{Integer number of unrestricted residual draws, up to one million.}
  \item{seed}{Exact nonnegative numeric seed or a decimal unsigned 64-bit string.}
}
\value{
A named list of centroid distances, group means in ascending code order,
F statistic, degrees of freedom, permutation results and numerical resolution.
Multiply distances and means by two raised to the returned distance exponent
to recover their original units.
}
\description{Compare dispersions around Euclidean group centroids using one-way
ANOVA and optional residual permutations.}
