# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Call the published selector, then put its results in the native field convention.
args <- commandArgs(trailingOnly = TRUE)
request <- jsonlite::fromJSON(args[1])
p <- request$params
x <- matrix(readBin(args[2], "double", prod(request$shape), endian = "little"),
            nrow = request$shape[1], byrow = TRUE)
y <- readBin(args[3], "double", nrow(x), endian = "little")
method <- request$method
package <- request$package
if (!length(find.package(package, quiet = TRUE))) quit(status = 77)
loadNamespace(package)
if (method == "shaving") pls::pls.options(plsralg = "simpls")

top <- function(scores, k) head(order(scores, decreasing = TRUE), k) - 1L
native_intervals <- function(limits) as.vector(t(cbind(limits[, 1] - 1L,
                                                      limits[, 2] - limits[, 1] + 1L)))
fit <- switch(method,
  bipls =, interval_select = function() {
    mdatools::ipls(x, y, glob.ncomp = p$ncomp, int.ncomp = p$ncomp,
                  cv = p$folds, center = TRUE, scale = FALSE, cv.scope = "local",
                  int.limits = p$limits, int.niter = p$iterations, method = p$direction,
                  ncomp.selcrit = "min", full = TRUE, silent = TRUE)
  },
  shaving = function() {
    plsVarSel::shaving(y, x, ncomp = p$ncomp, method = "RC", prop = p$prop,
                       min.left = p$min_left, comp.type = "max", validation = "CV",
                       segments = p$segments, type = "consecutive")
  },
  spa = function() {
    plsVarSel::spa_pls(y, x, ncomp = p$ncomp, N = p$replicates,
                      ratio = p$ratio, Qv = p$qv, SPA.threshold = p$threshold)
  },
  t2 = function() {
    test <- which(p$folds == 1L)
    plsVarSel::T2_pls(y[-test], x[-test, , drop = FALSE],
                     y[test], x[test, , drop = FALSE], ncomp = p$ncomp, alpha = p$alpha)
  },
  variable_select = function() {
    model <- pls::plsr(y ~ x, ncomp = p$ncomp, method = p$solver, scale = FALSE)
    switch(p$criterion,
      coefficient = plsVarSel::RC(model, p$ncomp),
      selectivity_ratio = plsVarSel::SR(model, p$ncomp, scale(x, scale = FALSE)),
      vip = plsVarSel::VIP(model, p$ncomp))
  },
  wvc =, wvc_threshold = function() {
    plsVarSel::WVC_pls(y, x, ncomp = p$ncomp, normalize = p$normalize,
                       threshold = p$threshold)
  }
)

# T2_pls draws a chart as part of the call. Keep the output in the scratch directory.
if (method == "t2") grDevices::pdf(file = NULL)
run <- function() {
  set.seed(request$seed)
  invisible(utils::capture.output({
    started <- Sys.time()
    result <- fit()
    elapsed <- as.numeric(difftime(Sys.time(), started, units = "secs"))
  }))
  list(result = result, ms = 1000 * elapsed)
}
warmup <- run()
elapsed <- if (request$repeats) replicate(request$repeats, run()$ms) else numeric()
r <- warmup$result
if (method == "t2") {
  # Capture the per-alpha fields the public wrapper condenses to two rows.
  charts <- list()
  trace("t2_calc", where = asNamespace("plsVarSel"), print = FALSE,
        exit = quote(charts[[length(charts) + 1L]] <<- returnValue()))
  trace("T2_pls", where = asNamespace("plsVarSel"), print = FALSE,
        exit = quote(t2_path <<- R))
  r <- run()$result
}
fields <- switch(method,
  bipls = list(selected = r$var.selected - 1L,
               intervals = native_intervals(r$int.limits),
               rmse_path = r$int.stat$RMSE,
               removed_intervals = r$int.stat$n[-1] - 1L,
               active_counts = nrow(r$int.limits) - seq_len(nrow(r$int.stat)) + 1L),
  interval_select = list(selected = r$var.selected - 1L,
                         intervals = native_intervals(r$int.limits),
                         rmse = r$glob.stat$RMSE[-1],
                         r2 = r$glob.stat$R2[-1],
                         best_interval_index = r$int.selected - 1L,
                         best_rmse = r$int.stat$RMSE[2],
                         best_start = min(r$var.selected) - 1L),
  shaving = list(selected = r$variables[[r$min.red + 1L]] - 1L,
                 rmse_by_step = r$error, retained_counts = r$nvar,
                 best_step = r$min.red, best_rmse = r$min.error),
  spa = list(selected = r$spa.selection - 1L),
  t2 = list(selected = r$mv[["min. error"]] - 1L,
            selected_indices_min_set = sort(r$mv[["min. set"]] - 1L),
            t2_scores = as.vector(charts[[1]]$t2),
            ucl_by_alpha = vapply(charts, function(chart) chart$ucl, numeric(1)),
            selected_counts = unname(t2_path[, "nvar"]),
            rmse_by_alpha = unname(t2_path[, "RMSE test"]),
            best_rmse = r$mR["min. error", "RMSE test"],
            min_set_rmse = r$mR["min. set", "RMSE test"]),
  variable_select = list(selected = top(r, p$top_k), scores = as.numeric(r)),
  wvc = {
    # Fix the arbitrary joint sign of W, P and Q using the largest weight.
    signs <- sign(r$W[cbind(apply(abs(r$W), 2, which.max), seq_len(p$ncomp))])
    list(selected = top(r$WVC[, p$ncomp], p$top_k),
         weights_w = sweep(r$W, 2, signs, "*"),
         loadings_p = sweep(r$P, 2, signs, "*"),
         y_loadings_q = sweep(r$Q, 2, signs, "*"),
         final_scores = r$WVC[, p$ncomp],
         # The current ABI exposes the first p entries of the row-major p x A buffer.
         wvc_scores = head(as.vector(t(r$WVC)), ncol(x)))
  },
  wvc_threshold = {
    scores <- r$WVC[, p$ncomp]
    list(selected = which(r$W[, p$ncomp] != 0) - 1L, final_scores = scores,
         mean_score = mean(scores))
  }
)
versions <- setNames(list(as.character(packageVersion(package))), package)
if (package == "plsVarSel") versions$pls <- as.character(packageVersion("pls"))
versions$R <- as.character(getRversion())
details <- switch(method,
  bipls = list(path_components = r$int.stat$nComp),
  interval_select = list(window_components = r$glob.stat$nComp[-1]),
  shaving = list(subsets = lapply(r$variables, function(columns) columns - 1L)),
  t2 = list(refit_components = unname(t2_path[, "ncomp"])),
  NULL
)
jsonlite::write_json(list(result = fields, elapsed_ms = elapsed, versions = versions,
                          details = details),
                     args[4], digits = NA)
