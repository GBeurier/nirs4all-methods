# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1L]])), "common.R"))

x <- read_input("source")
y <- read_input("target")
query <- read_input("evaluate")
if (operation == "ds") {
  model <- specProc::ds(x1 = y, x2 = x, ncomp = NULL)
} else if (operation == "pds") {
  model <- specProc::pds(x1 = y, x2 = x, win = params$radius,
                        ncomp = 2L * params$radius + 1L, alpha = 0)
} else if (operation == "slope_bias") {
  model <- specProc::slope_bias(predicted = as.vector(x), reference = as.vector(y))
  query <- as.vector(query)
} else {
  stop("unknown operation ", operation)
}
write_output("corrected", predict(model, query))
finish("specProc")
