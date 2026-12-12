# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
write_result(job$dir, list(spectra = prospectr::standardNormalVariate(job$arrays$X)),
             package_versions("prospectr"))
