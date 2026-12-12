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

top <- function(scores, k) head(order(scores, decreasing = TRUE), k) - 1L
native_intervals <- function(limits) as.vector(t(cbind(limits[, 1] - 1L,
                                                      limits[, 2] - limits[, 1] + 1L)))
fit <- switch(method,
  bipls =, interval_select = function() {
    mdatools::ipls(x, y, glob.ncomp = p$ncomp, int.ncomp = p$ncomp,
                  cv = p$folds, center = TRUE, scale = FALSE, cv.scope = "local",
                  int.limits = p$limits, int.niter = p$iterations, method = p$direction,
                  ncomp.selcrit = if (is.null(p$criterion)) "min" else p$criterion,
                  full = if (is.null(p$full)) TRUE else isTRUE(p$full), silent = TRUE)
  },
  spa = function() {
    plsVarSel::spa_pls(y, x, ncomp = p$ncomp, N = p$replicates,
                      ratio = p$ratio, Qv = p$qv, SPA.threshold = p$threshold)
  },
  variable_select = function() {
    model <- pls::plsr(y ~ x, ncomp = p$ncomp, method = p$solver, scale = FALSE)
    switch(p$criterion,
      coefficient = plsVarSel::RC(model, p$ncomp),
      selectivity_ratio = plsVarSel::SR(model, p$ncomp, scale(x, scale = FALSE)),
      vip = plsVarSel::VIP(model, p$ncomp))
  },
  wvc = function() {
    plsVarSel::WVC_pls(y, x, ncomp = p$ncomp, normalize = p$normalize,
                       threshold = p$threshold)
  }
)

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
  spa = list(selected = r$spa.selection - 1L),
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
  }
)
versions <- setNames(list(as.character(packageVersion(package))), package)
if (package == "plsVarSel") versions$pls <- as.character(packageVersion("pls"))
versions$R <- as.character(getRversion())
details <- switch(method,
  bipls = list(path_components = r$int.stat$nComp),
  interval_select = list(window_components = r$glob.stat$nComp[-1],
                         path_components = r$int.stat$nComp,
                         rmse_path = r$int.stat$RMSE,
                         added_intervals = r$int.stat$n[-1] - 1L),
  NULL
)
jsonlite::write_json(list(result = fields, elapsed_ms = elapsed, versions = versions,
                          details = details),
                     args[4], digits = NA)
