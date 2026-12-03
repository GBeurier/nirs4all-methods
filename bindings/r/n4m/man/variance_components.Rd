\name{variance_components}
\alias{variance_components}
\title{Fit one-way random-effects variance components}
\description{Estimate REML variance components per feature and compute exact and optional cluster-bootstrap confidence intervals.}
\usage{
variance_components(x, groups, clusters = NULL, valid_mask = NULL,
  confidence = 0.95, bootstrap_draws = 0L, seed = 0)
}
\arguments{
  \item{x}{Real matrix with observations in rows and features in columns.}
  \item{groups}{Integer-valued group code for each row.}
  \item{clusters}{Optional integer-valued resampling unit for each row. A group must belong to one unit.}
  \item{valid_mask}{Optional logical matrix matching \code{x}, with \code{TRUE} marking valid observations.}
  \item{confidence}{Interval confidence level between zero and one.}
  \item{bootstrap_draws}{Nonnegative replicate count. Zero skips the bootstrap.}
  \item{seed}{Exact nonnegative numeric value or decimal unsigned 64-bit string.}
}
\value{A list. Each row of \code{estimates} contains between variance, within variance, ICC, log-likelihood, group count, observation count, candidate count and iteration count.
Each row of \code{bounds} contains the lower and upper endpoints for exact within-group SD, balanced ANOVA ICC, bootstrap within-group SD and bootstrap REML ICC.
\code{band_status} gives the native diagnostic code for each feature and \code{valid_replicates} gives its bootstrap replicate count. Undefined values are NaN.}
