\name{composite_filter}
\alias{composite_filter}
\title{Fit and apply a native composite sample filter}
\usage{composite_filter(train, probe, filters, mode = "any")}
\arguments{
  \item{train}{Real calibration matrix for fitting leverage members.}
  \item{probe}{Real matrix to filter.}
  \item{filters}{A list of named lists. Each gives a \code{kind} of
    \code{"leverage"} or \code{"quality"} and optional native parameters.
    Leverage parameters are \code{method} (\code{"hat"} or \code{"pca"}),
    \code{threshold_multiplier}, \code{absolute_threshold}, \code{n_components}
    and \code{center}. Quality parameters are \code{max_nan_ratio},
    \code{max_zero_ratio}, \code{min_variance}, \code{max_value},
    \code{min_value} and \code{check_inf}.}
  \item{mode}{Exclude rows flagged by any member or by all members.}
}
\description{Apply the native composite to application rows after fitting the leverage members on calibration rows.}
\value{A list of the logical keep mask, total, retained and excluded counts, and exclusion rate.}
