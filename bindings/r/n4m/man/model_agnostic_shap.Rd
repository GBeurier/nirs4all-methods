\name{model_agnostic_shap}
\alias{model_agnostic_shap}
\title{Model-Agnostic Group SHAP}
\description{Explain a fitted predictor by evaluating native coalition batches.}
\usage{
model_agnostic_shap(
  x, background, predict_batch,
  method = c("permutation_shap", "exact_shap", "kernel_shap"),
  baseline = c("background", "mean", "interpolate"),
  feature_group = NULL, n_outputs = 1L, n_permutations = 10L,
  n_coalitions = 0L, max_batch_rows = 4096L, seed = 0
)
}
\arguments{
  \item{x}{Numeric observation-by-feature matrix in the predictor's feature space.}
  \item{background}{Numeric background-by-feature matrix. May be \code{NULL}
  for interpolation.}
  \item{predict_batch}{Function mapping a batch matrix to a numeric matrix with
  the same row count and \code{n_outputs} columns. A vector is also accepted
  for a single output.}
  \item{method}{Exact SHAP (up to 16 groups), antithetic permutation SHAP, or
  Kernel SHAP.}
  \item{baseline}{Average predictions across background replacements
  (\code{background}), replace with background column means (\code{mean}), or
  bridge absent spectra between present features (\code{interpolate}).}
  \item{feature_group}{Optional zero-based integer group code for each feature.
  Codes must be consecutive and each group must be used. Interpolation also
  requires each group to be contiguous in feature order.}
  \item{n_outputs}{Number of prediction columns.}
  \item{n_permutations}{Number of antithetic pairs per explained row.}
  \item{n_coalitions}{Kernel SHAP coalition budget. Zero uses the native default.}
  \item{max_batch_rows}{Maximum rows passed to a single predictor call.}
  \item{seed}{Exact nonnegative integer sampling seed up to \eqn{2^{53}}.}
}
\value{
A list with \code{attributions} (observation-by-group-by-output array),
\code{expected} and \code{predictions} (observation-by-output matrices), and
\code{std_error} (permutation Monte Carlo standard errors in attribution
order, \code{NaN} for a single antithetic pair, or \code{NULL} for the other
methods). Callback errors propagate to the caller.
}
