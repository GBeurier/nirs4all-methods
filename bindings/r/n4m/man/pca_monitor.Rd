\name{pca_monitor}
\alias{pca_monitor}
\title{PCA Monitoring With Out-of-Fold Limits}
\usage{pca_monitor(reference, monitored, max_components, n_folds, alpha = 0.05)}
\arguments{
  \item{reference}{Numeric matrix of calibration rows.}
  \item{monitored}{Numeric matrix of held-out rows in the same feature space.}
  \item{max_components}{Positive integer cap on components.}
  \item{n_folds}{Number of round-robin calibration folds, at least two.}
  \item{alpha}{Tail probability strictly between zero and one.}
}
\value{
A named list of eigenvalues, calibration and monitored T-squared and Q,
effective component count, and counts above and within the tolerance bands.
Each count vector orders T-squared, Q and either. The named summary contains
limits, variances, centroid distances, and numerical tolerance information.
}
\description{Fit the calibration PCA and compare held-out rows against the
empirical out-of-fold limits.}
