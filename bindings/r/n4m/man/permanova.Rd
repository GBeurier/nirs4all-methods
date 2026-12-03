\name{permanova}
\alias{permanova}
\title{Euclidean Permutational Multivariate Analysis of Variance}
\usage{permanova(x, groups, strata = NULL, conditions = NULL,
                 permutations = 0L, seed = 0L)}
\arguments{
  \item{x}{Finite numeric matrix with observations in rows.}
  \item{groups}{One integer term code per row.}
  \item{strata}{Optional integer stratum code per row for within-stratum permutations.}
  \item{conditions}{Optional numeric matrix of integer factor codes with observations
    in rows, for Freedman-Lane residual permutations. Mutually exclusive with strata.}
  \item{permutations}{Integer number of permutation draws, up to one million.}
  \item{seed}{Exact nonnegative numeric seed or a decimal unsigned 64-bit string.}
}
\value{
A named list of sums of squares, effect sizes, pseudo-F, degrees of freedom,
design dimensions, permutation results and numerical resolution. Multiply sums
of squares by two raised to the returned \code{ss_exponent} for their original units.
}
\description{Test a categorical term in Euclidean coordinates using unrestricted,
within-stratum or Freedman-Lane residual permutations.}
