\name{preflight_repeatability}
\alias{preflight_repeatability}
\alias{preflight_noise_proxy}
\alias{preflight_snv}
\title{Native Preflight Repeatability, Noise and Standardization}
\description{Compute spectral repeatability, a residual noise proxy, or per-row standard normal variates.}
\usage{
preflight_repeatability(x, groups, valid_mask = NULL)
preflight_noise_proxy(x, window_length, polyorder, valid_mask = NULL)
preflight_snv(x, groups = NULL, n_groups = nrow(x))
}
\arguments{
  \item{x}{Numeric observation-by-feature matrix.}
  \item{groups}{One integer group code per row. For grouped SNV, use dense zero-based codes and supply \code{n_groups}.}
  \item{valid_mask}{Optional logical matrix matching \code{x}. False entries are excluded.}
  \item{window_length,polyorder}{Savitzky--Golay smoothing window and polynomial degree.}
  \item{n_groups}{Number of nonempty groups for grouped SNV.}
}
\value{
Repeatability returns pooled within-group SD, balanced ICC(1,1), group
counts and band status. Noise returns per-band estimates and counts, pooled
noise and the residual gain. SNV returns the standardized rows or group
means and their absolute rounding bounds.
}
