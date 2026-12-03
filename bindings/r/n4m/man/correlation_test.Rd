\name{correlation_test}
\alias{correlation_test}
\title{Test Pearson or Spearman correlation}
\usage{
correlation_test(x, y, method = "pearson", permutations = 0L, seed = 0L)
}
\arguments{
  \item{x,y}{Paired real numeric vectors of exchangeable observations.}
  \item{method}{Either \code{"pearson"} or \code{"spearman"}.}
  \item{permutations}{Number of unrestricted, two-sided Monte Carlo draws.}
  \item{seed}{A nonnegative integer through 2^53 - 1 as a number, or a decimal string for the full unsigned 64-bit range.}
}
\description{Compute correlation and an optional seeded permutation test.}
\value{
A named numeric vector containing the coefficient, distinct-value counts,
log10 permutation bound, p-value, exceedance count and executed draw count.
The coefficient is undefined for constant input. The p-value is undefined
when no permutations execute.
}
