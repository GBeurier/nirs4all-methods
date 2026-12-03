\name{hdbscan}
\alias{hdbscan}
\title{Fit Euclidean HDBSCAN}
\usage{hdbscan(x, min_cluster_size, min_samples, selection = c("eom", "leaf"),
        allow_single_cluster = FALSE)}
\arguments{
  \item{x}{Real numeric observation matrix.}
  \item{min_cluster_size}{Minimum cluster size.}
  \item{min_samples}{Number of observations including the sample itself.}
  \item{selection}{Excess of mass or leaf selection.}
  \item{allow_single_cluster}{Whether to allow selection of the root cluster.}
}
\description{Run the native Euclidean HDBSCAN kernel and return its condensed tree.}
\value{A list with zero-based cluster labels (-1 for noise), relative membership strengths,
GLOSH outlier scores, cluster persistence and condensed-tree fields. Infinite-density
subtrees may yield infinite lambdas and undefined (NaN) GLOSH values.}
