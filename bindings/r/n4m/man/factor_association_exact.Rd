\name{factor_association_exact}
\alias{factor_association_exact}
\title{Exact Factor Association Test}
\usage{
factor_association_exact(factor_codes, target, categorical = FALSE,
                         max_arrangements = 10000000L)
}
\arguments{
  \item{factor_codes}{Numeric vector of integer level codes in
    \eqn{[-2^{53}, 2^{53}]}, one per target observation.}
  \item{target}{Numeric target vector.}
  \item{categorical}{Use Cramer's V squared when true and eta squared otherwise.}
  \item{max_arrangements}{Upper bound on distinct permutations, between one
    and ten million. The native library refuses larger permutation spaces.}
}
\value{
A named vector with the number of distinct arrangements, exact p-value,
smallest attainable p-value and maximum statistic in the permutation space.
}
\description{
Evaluate a factor's association with a target using the exact permutation
distribution. Every distinct arrangement of the factor codes has equal weight.
}
