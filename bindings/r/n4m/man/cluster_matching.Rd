\name{cluster_matching}
\alias{cluster_jaccard_matrix}
\alias{linear_sum_assignment}
\title{Compare and match clusters}
\usage{
cluster_jaccard_matrix(labels_a, labels_b, n_clusters_a, n_clusters_b)
linear_sum_assignment(cost, maximize = FALSE)
}
\arguments{
  \item{labels_a,labels_b}{Equal-length numeric vectors of exactly represented integer labels. Cluster labels are zero-based. Negative labels are unassigned.}
  \item{n_clusters_a,n_clusters_b}{Nonnegative cluster counts, including empty clusters.}
  \item{cost}{Numeric matrix of assignment costs. Positive infinity forbids a pair for minimization, and negative infinity forbids a pair for maximization.}
  \item{maximize}{Logical scalar selecting maximization.}
}
\value{
\code{cluster_jaccard_matrix} returns the Jaccard and intersection matrices and
the two cluster-size vectors. Jaccard overlap is undefined for two empty clusters.
\code{linear_sum_assignment} returns one-based row and column indices for
a rectangular assignment.
}
\description{Compute native overlap statistics or an optimal one-to-one assignment.}
