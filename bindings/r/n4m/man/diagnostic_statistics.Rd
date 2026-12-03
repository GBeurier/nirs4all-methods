\name{diagnostic_statistics}
\alias{adjusted_rand_index}
\alias{bh_adjust}
\alias{holm_adjust}
\title{Partition Agreement and Multiple-Testing Adjustments}
\usage{
adjusted_rand_index(labels_a, labels_b)

bh_adjust(p_values)

holm_adjust(p_values)
}
\arguments{
  \item{labels_a, labels_b}{Equal-length numeric label vectors with integer
  values between \eqn{-2^{53}} and \eqn{2^{53}}, inclusive. Negative values
  are ordinary labels. Filter observations in both vectors before calling if
  a label denotes noise to exclude.}
  \item{p_values}{Nonempty numeric vector of p-values in \eqn{[0, 1]}.
  Nonzero subnormal p-values are outside the supported numeric domain.}
}
\value{
\code{adjusted_rand_index} returns a numeric scalar. It returns \code{NaN}
for fewer than two observations or when both partitions consist of a single
class or both consist entirely of singleton classes.
\code{bh_adjust} and \code{holm_adjust} return adjusted p-values in input order.
}
\description{
Compute the Hubert-Arabie adjusted Rand index or apply the Benjamini-Hochberg
or Holm multiple-testing adjustment to one family of hypotheses using the
Methods native library.
}
