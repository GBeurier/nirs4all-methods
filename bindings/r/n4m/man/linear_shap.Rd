\name{linear_shap}
\alias{linear_shap}
\title{Interventional SHAP for Linear Models}
\usage{
linear_shap(x, coefficients, reference, intercept = NULL,
            feature_group = NULL,
            n_groups = if (is.null(feature_group)) ncol(x) else max(feature_group) + 1)
}
\arguments{
  \item{x}{Numeric matrix of observations in the coefficient feature space.}
  \item{coefficients}{Numeric matrix with features in rows and outputs in columns.}
  \item{reference}{Numeric vector of background means, one per feature.}
  \item{intercept}{Optional numeric vector with one intercept per output.}
  \item{feature_group}{Optional zero-based integer partition of features into groups.}
  \item{n_groups}{Number of feature groups, each of which must be nonempty.}
}
\value{
A named list with attributions indexed by row, group and output, and matrices
of expected and predicted values indexed by row and output.
}
\description{Compute exact interventional linear SHAP for an affine model with
a fixed reference vector. Grouped attributions are exact for the resulting
group game.}
