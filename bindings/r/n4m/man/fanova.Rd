\name{fanova}
\alias{fanova}
\title{Native Surrogate Variance Decomposition}
\description{Fit a forest and integrate its variance under independent uniform product domains.}
\usage{
fanova(x, y, feature_types, bounds, x_validation = NULL, y_validation = NULL,
       num_trees = NULL, max_depth = NULL, min_samples_leaf = NULL,
       max_features = NULL, seed = NULL, max_order = NULL,
       max_marginal_evaluations = NULL)
}
\arguments{
  \item{x,y}{Numeric feature matrix and response vector.}
  \item{feature_types}{One integer per feature. Zero is continuous. Positive values are category counts.}
  \item{bounds}{Feature-by-two matrix giving lower and upper domain bounds.}
  \item{x_validation,y_validation}{Optional validation matrix and response, supplied together.}
  \item{num_trees,max_depth,min_samples_leaf,max_features,max_order,max_marginal_evaluations}{Optional native fit and integration settings.}
  \item{seed}{Exact nonnegative numerics or a decimal uint64 string.}
}
\value{
Variance fractions and across-tree sample standard deviations by feature and
feature pair, plus fitted diagnostics. Pair effects use an R array with two
feature axes followed by a statistics axis. First-order-only fits leave all pair values
undefined. Tree dispersion is descriptive and cannot be interpreted as a
confidence interval. Disabled native backends return an unavailable state.
}
