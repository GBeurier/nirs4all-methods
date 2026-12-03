\name{paired_relative_gain}
\alias{paired_relative_gain}
\title{Summarize paired relative gains}
\usage{
paired_relative_gain(baseline, candidate, present, variances = NULL)
}
\arguments{
  \item{baseline,candidate}{Numeric vectors of paired losses. Present losses must be finite and strictly positive.}
  \item{present}{Logical or numeric 0/1 vector marking present pairs.}
  \item{variances}{Optional sampling variances of the relative effects, including paired covariance. Present variances must be finite and strictly positive.}
}
\description{
Computes \code{(baseline - candidate) / baseline} over present pairs.
The optional DerSimonian--Laird summaries require independent study effects.
}
\value{
A named list with \code{n}, \code{mean_gain}, \code{sample_sd}, \code{pooled_gain},
\code{standard_error}, \code{tau_squared}, \code{q}, and \code{i_squared}.
Random-effects fields are missing when variances are absent or fewer than two pairs are present.
}
