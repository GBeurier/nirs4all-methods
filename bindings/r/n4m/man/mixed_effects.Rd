\name{mixed_effects}
\alias{mixed_effects}
\title{Native Gaussian Random-Intercept Model}
\description{Fit a Gaussian model with independent random intercepts for each supplied group column.}
\usage{
mixed_effects(x, y, groups, reml = NULL, max_evaluations = NULL,
              tolerance = NULL, rank_tolerance = NULL, boundary_tolerance = NULL)
}
\arguments{
  \item{x}{Numeric fixed-effects matrix. Include any fixed intercept explicitly.}
  \item{y}{Numeric response vector.}
  \item{groups}{One group-code column per random intercept. Use exact nonnegative
  numerics or decimal strings for larger nonnegative int64 codes. Codes for a
  nested factor must include its parent context.}
  \item{reml}{Use restricted maximum likelihood, or false for maximum likelihood.}
  \item{max_evaluations,tolerance,rank_tolerance,boundary_tolerance}{Optional native optimizer settings.}
}
\value{
Coefficients, covariance, conditional plug-in standard errors, residual and
group variances, and fit diagnostics. Statistical refusals retain diagnostics
and withhold estimates. Disabled native backends return an unavailable state.
}
