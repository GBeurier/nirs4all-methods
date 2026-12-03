\name{preflight_pca}
\alias{preflight_pca}
\alias{preflight_summary}
\title{Native Preflight PCA and Finite-Value Summary}
\description{Compute resolved spectral PCA or summarize finite observations using the native Methods diagnostics.}
\usage{
preflight_pca(x, components)
preflight_summary(values, valid_mask = NULL)
}
\arguments{
  \item{x}{Numeric matrix with observations in rows and features in columns.}
  \item{components}{Number of principal components to return.}
  \item{values}{Numeric vector.}
  \item{valid_mask}{Optional logical vector. False entries exclude observations.}
}
\value{
\code{preflight_pca} returns scores, loadings, eigenvalues, full-spectrum
moments, resolution and per-component unresolved flags. Loadings are rows.
\code{preflight_summary} returns a named numeric vector with the count,
minimum, maximum, mean, sample standard deviation and type-7 quartiles.
}
