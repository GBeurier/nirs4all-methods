\name{normalize_loss}
\alias{normalize_loss}
\title{Normalize Losses Against Baselines}
\usage{normalize_loss(values, baselines)}
\arguments{
  \item{values}{Nonempty numeric vector of finite nonnegative losses.}
  \item{baselines}{Numeric vector of equally many finite positive baselines.}
}
\value{A numeric vector of loss-to-baseline ratios in input order.}
\description{Compute dimensionless paired ratios using the native Methods kernel.
The kernel reports an error for invalid values or overflow.}
