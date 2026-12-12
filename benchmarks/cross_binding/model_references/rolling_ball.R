# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "common.R"))
job <- read_job(args[[1L]])
result <- baseline::baseline.rollingBall(
  job$arrays$X, wm = job$params$half_window, ws = job$params$smooth_half_window
)
versions <- package_versions("baseline")
versions$baseline <- utils::packageDescription("baseline")$Version
write_result(job$dir, result, versions)
