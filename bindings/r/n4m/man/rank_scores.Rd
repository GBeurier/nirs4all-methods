\name{rank_scores}
\alias{rank_scores}
\title{Rank Candidates Within Comparable Blocks}
\usage{rank_scores(scores, present, method = 0L, higher_is_better = FALSE)}
\arguments{
  \item{scores}{Real numeric matrix with one comparable block per row and one candidate per column.}
  \item{present}{Matching logical or zero-or-one matrix of observed scores.}
  \item{method}{Native ranking method code: 0 average rank, 1 Elo, 2 Bradley–Terry,
  3 pairwise TrueSkill, 4 Weng–Lin Bradley–Terry. Other method options use native defaults.}
  \item{higher_is_better}{Whether larger scores win within a block.}
}
\description{Apply the native comparable-block ranking kernel. Caller-supplied blocks
carry the pairing and independence assumptions. Friedman inference uses complete blocks.}
\value{A list with a candidate-by-field \code{candidates} matrix and named \code{summary} vector.}
