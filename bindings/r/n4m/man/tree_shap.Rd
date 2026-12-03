\name{tree_shap}
\alias{tree_shap}
\title{Native Path-Dependent TreeSHAP}
\description{Compute path-dependent Shapley values for a flat tree ensemble.}
\usage{
tree_shap(x, ensemble, feature_group = NULL,
          n_groups = if (is.null(feature_group)) ncol(x) else max(feature_group) + 1)
}
\arguments{
  \item{x}{Numeric observation-by-feature matrix.}
  \item{ensemble}{List with \code{tree_offsets}, \code{feature}, \code{threshold},
  \code{left}, \code{right}, \code{cover}, and a nodes-by-outputs \code{value}
  matrix. Tree offsets, split features and within-tree child indices start at
  zero, with -1 for leaf features and children. Optional fields are logical
  \code{default_left}, numeric \code{base_offset}, \code{decision_type} (0 for
  less than or equal, 1 for strictly less), and \code{tree_scale}.}
  \item{feature_group}{Optional zero-based group codes, one per feature.}
  \item{n_groups}{Number of feature groups.}
}
\value{
Attributions in an observation-by-group-by-output array, expected values, and
predictions. Grouped attributions sum values computed for individual features.
}
