# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Execute stock and adapted mdatools diagnostics in the R SDK.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript mdatools_monitoring.R PLAN", call. = FALSE)
plan <- jsonlite::read_json(args[[1L]], simplifyVector = TRUE)

as_matrix <- function(tensor) {
  shape <- tensor$shape
  if (length(shape) == 1L) shape <- c(shape, 1L)
  stopifnot(length(shape) == 2L, prod(shape) == length(tensor$values))
  matrix(tensor$values, nrow = shape[[1L]], ncol = shape[[2L]], byrow = TRUE)
}

make_result <- function(cal_t2, cal_q, t2, q, t2_limit, q_limit, alpha) {
  alarms_t2 <- t2 > t2_limit
  alarms_q <- q > q_limit
  list(
    t2 = t2, q = q, t2_reference = cal_t2, q_reference = cal_q,
    t2_alarms = as.integer(alarms_t2), q_alarms = as.integer(alarms_q),
    any_alarms = as.integer(alarms_t2 | alarms_q),
    t2_threshold = t2_limit, q_threshold = q_limit, alpha = alpha
  )
}

fit_x <- as_matrix(plan$dataset$fit$x)
fit_ids <- plan$dataset$fit$sample_ids
rownames(fit_x) <- fit_ids
fit_y <- as.numeric(as_matrix(plan$dataset$auxiliary$target))
names(fit_y) <- fit_ids
monitoring <- !is.null(plan$dataset$auxiliary$target_domain)
if (monitoring) query <- as_matrix(plan$dataset$auxiliary$target_domain)
params <- plan$parameters
if (params$n_components != 1L || params$center_x != params$center_y ||
    params$scale_x != params$scale_y || nrow(fit_x) != length(fit_y)) {
  stop("The shared mdatools profile requires one component and matching X and y preprocessing.", call. = FALSE)
}

captured <- new.env()
stock_call <- function(X, y) {
    if (!identical(unname(X), unname(fit_x)) ||
        !identical(as.numeric(y), as.numeric(fit_y))) {
      stop("The R SDK changed the stored calibration operands.", call. = FALSE)
    }
    alpha <- if (monitoring) params$alpha else 0.05
    model <- mdatools::pls(X, matrix(y, ncol = 1L), ncomp = params$n_components,
                           center = params$center_x, scale = params$scale_x,
                           cv = NULL, method = "simpls", lim.type = "ddmoments", alpha = alpha)
    cal <- model$res$cal$xdecomp
    cal_q <- as.numeric(cal$Q[, 1L])
    scores <- as.numeric(cal$scores[, 1L])
    variance <- stats::var(scores)
    cal_t2 <- scores^2 / variance
    captured$geometry <- list(calibration_score_mean = mean(scores), calibration_score_variance = variance,
                              package_score_denominator = as.numeric(model$xeigenvals[1L]))
    if (!monitoring) {
      q_sum <- sum(cal_q)
      stopifnot(nrow(X) > 2L, is.finite(q_sum), q_sum > 0)
      fields <- list(q = cal_q, dmodx = sqrt(cal_q * (nrow(X) - 2L) / q_sum),
                     n_components = model$ncomp, n_latent_directions = ncol(cal$scores),
                     n_features = ncol(X), dmodx_reference_degenerate = 0L)
      captured$raw <- c(list(t2 = as.numeric(cal$T2[, 1L])), fields)
      captured$adapted <- c(list(t2 = cal_t2), fields)
      return(list())
    }
    evaluated <- stats::predict(model, query)$xdecomp
    q <- as.numeric(evaluated$Q[, 1L])
    captured$raw <- make_result(
      as.numeric(cal$T2[, 1L]), cal_q, as.numeric(evaluated$T2[, 1L]), q,
      as.numeric(model$T2lim["Extremes limits", 1L]), as.numeric(model$Qlim["Extremes limits", 1L]),
      params$alpha
    )
    t2 <- as.numeric(evaluated$scores[, 1L])^2 / variance
    threshold <- function(values) as.numeric(stats::quantile(values, 1 - params$alpha, type = 7L))
    captured$adapted <- make_result(cal_t2, cal_q, t2, q, threshold(cal_t2), threshold(cal_q), params$alpha)
    list()
}
direct <- identical(plan$mode, "direct")
if (!direct) {
  source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "sdk_fit.R"))
  # Core calls these functions in another R process, which receives a copy of these objects and leaves its record in a file.
  record <- tempfile(fileext = ".rds")
  controller <- local({
    environment(stock_call) <- environment()
    nirs4all::nirs4all_controller(function(X, y) {
      if (nrow(X) == length(fit_ids)) {
        stock_call(X, y)
        saveRDS(as.list(captured), record)
      }
      list()
    }, function(state, X) numeric(nrow(X)))
  }, list2env(as.list(globalenv())))
}
started <- Sys.time()
if (direct) {
  invisible(stock_call(fit_x, fit_y))
} else {
  invisible(fit_recipe(list(list(model = controller)), fit_x, fit_y, rownames(fit_x)))
}
elapsed_ms <- as.double(difftime(Sys.time(), started, units = "secs")) * 1000
if (!direct) captured <- readRDS(record)
stopifnot(is.list(captured$raw), is.list(captured$adapted))
runtime <- list(
  sdk = if (direct) NULL else "nirs4all-r",
  sdk_version = if (direct) NULL else as.character(utils::packageVersion("nirs4all")),
  entrypoint = if (direct) "mdatools::pls" else "nirs4all::nirs4all_run",
  language_version = as.character(getRversion()),
  library = "mdatools", library_version = as.character(utils::packageVersion("mdatools")),
  elapsed_ms = elapsed_ms,
  timing_scope = if (direct) "Stock fit and both diagnostic profiles" else
    if (monitoring) "R SDK fit and both monitoring profiles" else "R SDK fit and both calibration diagnostics"
)
cat(jsonlite::toJSON(list(runtime = runtime, raw = captured$raw, adapted = captured$adapted,
                          geometry = captured$geometry), auto_unbox = TRUE, digits = 17))
