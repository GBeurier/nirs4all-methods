\name{energy_distance}
\alias{energy_distance}
\title{Energy Distance Between Groups}
\usage{energy_distance(x, groups, n_groups, permutations = 0L, seed = 0L)}
\arguments{
  \item{x}{Finite numeric matrix with observations in rows.}
  \item{groups}{One integer group code in \code{0:(n_groups - 1)} per row.}
  \item{n_groups}{Integer number of nonempty groups, at least two.}
  \item{permutations}{Integer number of unrestricted label draws, up to one million.}
  \item{seed}{Exact nonnegative numeric seed or a decimal unsigned 64-bit string.}
}
\value{
A named list of energy distances and their error estimates, mean Euclidean
distances, the test statistic and its error estimate, log10 arrangement count,
ordinary and conservative permutation p-values, and the draw counts.
}
\description{
Use the energy V-statistic with self-pairs included. With zero draws,
permutation p-values are \code{NaN}.
}
