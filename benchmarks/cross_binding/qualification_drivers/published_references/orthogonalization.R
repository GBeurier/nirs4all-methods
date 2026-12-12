# Published orthogonalization references: R rchemo::eposvd (Roger et al. 2003 EPO).
#
#   eposvd   rchemo::eposvd(D, nlv): M = I - P P' with P the first nlv right singular vectors of the non-centred D;
#            the documented use is corrected = X %*% M. Returns M and P.
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1L]])), "common.R"))

if (operation == "eposvd") {
  suppressMessages(library(rchemo))
  result <- rchemo::eposvd(read_input("D"), nlv = params$nlv)
  write_output("M", result$M)
  write_output("P", result$P)
  finish("rchemo")
} else {
  stop("unknown operation ", operation)
}
