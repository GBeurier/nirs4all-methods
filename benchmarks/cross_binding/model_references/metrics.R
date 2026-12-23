# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Prediction metrics of published packages called with their own functions:
#   kind = "labels", "binary_scores", "probabilities": yardstick (classification)
#   kind = "regression": yardstick
#   kind = "rminer":     mmetric of rminer, from the source file that `source` names
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- job$arrays$X; y <- job$arrays$y
kind <- job$params$kind

if (kind == "rminer") {
  api <- new.env()
  sys.source(job$params$source, envir = api)
  value <- function(name) api$mmetric(y, X, name)
  result <- list(nmse = value("RSE") / 100, consistency = 1 - value("RRSE") / 100,
                 nmae = value("NMAE") / 100, mse = value("MSE"), max_error = value("MaxAE"),
                 median_ae = value("MdAE"), mape = value("MAPE") / 100,
                 explained_variance = value("EV"), pearson_r = value("COR"))
  # The caller checked the SHA-256 of the source of this release.
  versions <- list(rminer = "1.5.0")
} else {
  library(yardstick)
  versions <- package_versions("yardstick")
  codes <- sort(unique(y))
  truth <- factor(y, levels = codes)
  if (kind == "labels") {
    estimate <- factor(X[, 1L], levels = codes)
    result <- list(accuracy = accuracy_vec(truth, estimate),
                   matthews_corrcoef = mcc_vec(truth, estimate),
                   cohen_kappa = kap_vec(truth, estimate),
                   specificity_macro = spec_vec(truth, estimate, estimator = "macro"))
    averages <- c(weighted = "macro_weighted", macro = "macro", micro = "micro")
    for (name in names(averages)) {
      estimator <- averages[[name]]
      result[[paste0("precision_", name)]] <- precision_vec(truth, estimate, estimator = estimator)
      result[[paste0("recall_", name)]] <- recall_vec(truth, estimate, estimator = estimator)
      result[[paste0("f1_", name)]] <- f_meas_vec(truth, estimate, estimator = estimator)
    }
    if (length(codes) == 2L)
      result$specificity_binary <- spec_vec(truth, estimate, event_level = "second")
  } else if (kind == "regression") {
    result <- list(nrmse_range = rmse_relative_vec(y, X), mse = mse_vec(y, X),
                   mape = mape_vec(y, X) / 100)
  } else if (ncol(X) <= 2L) {
    score <- X[, ncol(X)]
    result <- list(roc_auc = roc_auc_vec(truth, score, event_level = "second"))
    if (kind == "probabilities")
      result$log_loss <- mn_log_loss_vec(truth, score, event_level = "second")
  } else {
    result <- list(roc_auc = roc_auc_vec(truth, X, estimator = "macro_weighted"),
                   log_loss = mn_log_loss_vec(truth, X))
  }
}
write_result(job$dir, result, versions)
