# Published splitter references: R stats::kmeans (Lloyd) with the starting centres injected.
#
#   kmeans_lloyd   centers = the observed rows named by the native k-means++ draws; Lloyd iterations to convergence
#                  (iter.max = max_iter); the training set is the nearest observed row of every fitted centre,
#                  deduplicated (Methods split_kmeans contract); ties go to the first row
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1L]])), "common.R"))

x <- read_input("x")
if (operation == "kmeans_lloyd") {
  centers <- read_input("centers")
  fit <- stats::kmeans(x, centers = centers, iter.max = params$max_iter, algorithm = "Lloyd")
  nearest <- vapply(seq_len(nrow(fit$centers)), function(k) {
    which.min(colSums((t(x) - fit$centers[k, ])^2))
  }, integer(1L))
  write_output("train", matrix(sort(unique(nearest)) - 1, ncol = 1L))
  finish("stats", list(iter = fit$iter, ifault = fit$ifault))
} else {
  stop("unknown operation ", operation)
}
