\name{regression_diagnostics}
\alias{group_means}
\alias{regression_scores}
\title{Summarize groups and regression scores}
\usage{
group_means(x, groups, n_groups)
regression_scores(actual, forecast)
}
\arguments{
  \item{x}{Real-valued matrix, with one observation per row.}
  \item{groups}{One zero-based integer group code per row. Every group must be represented.}
  \item{n_groups}{Number of groups.}
  \item{actual,forecast}{Paired numeric vectors of observations and predictions.}
}
\description{Compute equal-weight group summaries or native regression scores.}
\value{
\code{group_means} returns the matrix of means in group order and the
corresponding observation counts. \code{regression_scores} returns RMSE, MAE,
and the significand and exponent of R-squared. R-squared is the significand
times two to the exponent. The significand is undefined for constant observations.
}
