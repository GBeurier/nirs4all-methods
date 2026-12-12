# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# stats::p.adjust (R core), the primary reference of diagnostics.bh_adjust (BH)
# and diagnostics.holm_adjust (holm).
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
adjusted <- stats::p.adjust(as.numeric(job$arrays$p), method = job$params$method)
write_result(job$dir, list(adjusted = adjusted), list(R = package_versions()$R, stats = "base"))
