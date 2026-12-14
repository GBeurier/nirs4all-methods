\name{n4m_explain_linear}
\alias{n4m_explain_linear}
\title{Exact linear SHAP in input space}
\usage{n4m_explain_linear(est_or_pipeline, X, background, feature_group = NULL)}
\arguments{
  \item{est_or_pipeline}{A fitted affine native estimator or role pipeline.}
  \item{X}{Numeric matrix of queries.}
  \item{background}{Numeric matrix of reference rows with the same features.}
  \item{feature_group}{Optional zero-based group codes, one per feature.}
}
\description{Explain predictions relative to the background column means.}
\value{A list of row by group by output attributions, expected values and predictions.}
