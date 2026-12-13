# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Record the stock carsAlgo calls to base sample without replacing their values.
driver <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1L]])
source(file.path(dirname(driver), "common.R"))
if (utils::packageVersion("carsAlgo") != "0.5.0") stop("Expected carsAlgo 0.5.0")
if (utils::packageVersion("pls") != "2.8.5") stop("Expected pls 2.8.5")

records <- list()
record_sample <- function(x, result) {
  if (length(x) == 1L) {
    positions <- result
  } else if (anyDuplicated(x) == 0L) {
    positions <- match(result, x)
  } else {
    # CV shuffles a repeated vector of fold labels. Enumerate equal labels in
    # their original order to encode the observed output as a permutation.
    positions <- integer(length(result))
    for (label in unique(x)) positions[result == label] <- which(x == label)
  }
  records[[length(records) + 1L]] <<- positions - 1L
}

x <- read_input("X")
y <- as.vector(read_input("y"))
config <- carsAlgo::CARSAlgorithm(
  max_iter = params$max_iter, N = params$n_monte_carlo,
  cv_folds = params$n_folds, random_state = params$seed
)
# The default plot=TRUE assigns the package's return field p. A null device
# prevents the stock call from producing an unrelated output file.
grDevices::pdf(NULL)
trace("sample", where = baseenv(), print = FALSE, exit = quote({
  if (any(vapply(sys.calls(), function(call) {
    as.character(call[[1L]])[1L] %in%
      c(".run_monte_carlo", ".adaptive_reweighted_sampling", ".pls_rmsecv")
  }, logical(1L)))) get("record_sample", envir = globalenv())(x, returnValue())
}))
fit <- carsAlgo::fit(config, x, y, max_components = params$n_components)
untrace("sample", where = baseenv())
grDevices::dev.off()

write_output("selected_indices", fit$best_features - 1L)
write_output("best_rmsecv", fit$best_rmsecv)
write_output("rmsecv_history", fit$rmsecv_history)
write_output("num_features_history", fit$num_features_history)
write_output("draw_lengths", lengths(records))
write_output("draw_values", unlist(records, use.names = FALSE))
finish(c("carsAlgo", "pls"))
