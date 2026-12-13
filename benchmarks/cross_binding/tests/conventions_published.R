# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
operation <- args[1]
package <- args[2]
installed <- requireNamespace(package, quietly = TRUE)
chillr_source <- Sys.getenv("N4M_CHILLR_METRICS_SOURCE")
if (!installed && !(package == "chillR" && file.exists(chillr_source))) {
  quit(save = "no", status = 77L)
}
if (operation == "metrics") {
  pins <- c(yardstick = "1.5.0", chillR = "0.77", rchemo = "0.1-4",
            mdatools = "0.15.0", valmetrics = "1.0.0", modelskill = "0.1.1",
            caret = "6.0-94")
  if (installed && package %in% names(pins) &&
      utils::packageDescription(package, fields = "Version") != pins[[package]]) {
    stop("Metric comparison package version differs from the declared pin")
  }
}
data <- jsonlite::fromJSON(paste(readLines(file("stdin")), collapse = "\n"))

if (operation == "kernel") {
  gamma <- as.numeric(args[5])
  coef0 <- as.numeric(args[6])
  degree <- as.integer(args[7])
  if (package == "bigPLSR") {
    `%||%` <- function(x, y) if (is.null(x)) y else x
    kernel <- switch(args[3], linear = "linear", rbf = "rbf", polynomial = "poly")
    fit <- bigPLSR::pls_fit(data$X, data$y, ncomp = as.integer(args[4]),
                           algorithm = "rkhs", backend = "arma", kernel = kernel,
                           gamma = gamma, coef0 = coef0, degree = degree, tol = 1e-13)
    result <- matrix(predict(fit, data$test), nrow = nrow(data$test))
  } else {
    kernel <- switch(args[3], linear = "kpol", rbf = "krbf", polynomial = "kpol")
    parameters <- switch(args[3],
      linear = list(degree = 1L, gamma = 1, coef0 = 0),
      rbf = list(gamma = gamma),
      polynomial = list(degree = degree, gamma = gamma, coef0 = coef0)
    )
    fit <- do.call(rchemo::kplsr, c(list(
      X = data$X, Y = data$y, nlv = as.integer(args[4]),
      kern = kernel, tol = 1e-13, maxit = 500L
    ), parameters))
    result <- predict(fit, data$test)$pred
  }
} else {
  y <- data$y
  p <- data$pred
  result <- switch(package,
    stats = list(sd = sd(y), sep = sd(p - y), rpd = sd(y) / sd(p - y)),
    yardstick = list(rpd = yardstick::rpd_vec(y, p), rpiq = yardstick::rpiq_vec(y, p),
                     r2 = yardstick::rsq_vec(y, p)),
    chillR = {
      api <- if (installed) asNamespace("chillR") else {
        expected <- "c052aeb684e8e6eefbcab66ea7ba045a8606ca9e076166d4e6921e3a6cd14fc0"
        if (digest::digest(file = chillr_source, algo = "sha256") != expected) {
          stop("chillR 0.77 RMSEP_RPD.R SHA-256 differs from the declared pin")
        }
        env <- new.env()
        sys.source(chillr_source, envir = env)
        env
      }
      list(rpd = api$RPD(p, y), rpiq = api$RPIQ(p, y), rmsep = api$RMSEP(p, y))
    },
    rchemo = list(rpd = rchemo::rpd(p, y), sep = rchemo::sep(p, y),
                  rmsep = rchemo::rmsep(p, y)),
    mdatools = {
      fit <- mdatools::regres(array(p, c(length(p), 1L, 1L)), matrix(y, ncol = 1L))
      list(rpd = as.numeric(fit$rpd), sep = as.numeric(fit$sep), rmsep = as.numeric(fit$rmse))
    },
    valmetrics = list(rpd = valmetrics::rpd(y, p)),
    modelskill = list(rpd = modelskill::rpd(y, p), sep = modelskill::sep(y, p),
                      rpiq = modelskill::rpiq(y, p)),
    caret = {
      values <- caret::postResample(p, y)
      list(rmsep = values[["RMSE"]], r2 = values[["Rsquared"]], mae = values[["MAE"]])
    }
  )
}
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = NA))
