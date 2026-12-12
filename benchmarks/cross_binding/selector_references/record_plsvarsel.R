# Run an R plsVarSel selector with its random calls recorded.
#
#   Rscript record_plsvarsel.R <input.json> <output.json>
#
# The input holds method (bve, rep, ipw, st, shaving, t2, wvc_threshold, or the
# secondary mcuve), X, y,
# params, seed and optionally time_repeats (unrecorded timed runs first). Every
# value returned by base::sample, stats::runif and stats::rnorm is recorded in
# call order (outermost calls only), with the selector's internal criteria
# captured at its exit: the caller converts the records into the `draws` fit
# input of the native selector.
suppressPackageStartupMessages({
  library(plsVarSel)
  library(jsonlite)
})

.rec <- new.env()
.rec$calls <- list()
.rec$depth <- 0L
.state <- new.env()
assign(".rec_push", function(kind, v) {
  .rec$calls[[length(.rec$calls) + 1L]] <- list(kind = kind, value = as.numeric(v))
}, envir = globalenv())
assign(".grab", function(...) {
  l <- list(...)
  for (k in names(l)) assign(k, l[[k]], envir = .state)
}, envir = globalenv())


args <- commandArgs(TRUE)
grDevices::pdf(file = NULL)  # T2_pls plots its charts
d <- fromJSON(args[1])
X <- as.matrix(d$X)
y <- as.numeric(d$y)
p <- d$params
run_once <- function() switch(d$method,
  bve = {
    r <- bve_pls(y, X, ncomp = p$n_components, ratio = p$ratio,
                 VIP.threshold = p$vip_threshold)
    list(selected = r$bve.selection - 1, test_error = as.numeric(.state$Pg))
  },
  rep = {
    r <- rep_pls(y, X, ncomp = p$n_components, ratio = p$ratio,
                 VIP.threshold = p$vip_threshold, N = p$n_repeats)
    list(selected = r$rep.selection - 1, probability = as.numeric(.state$prob))
  },
  ipw = {
    r <- ipw_pls(y, X, ncomp = p$n_components, no.iter = p$n_iterations,
                 IPW.threshold = p$threshold, scale = p$scale)
    list(selected = r$ipw.selection - 1, importance = as.numeric(r$ipw.importance))
  },
  st = {
    dd <- data.frame(y = y)
    dd$X <- I(X)
    m <- stpls(y ~ X, data = dd, ncomp = p$n_components, shrink = p$shrink,
               validation = "CV", segments = p$n_segments)
    press <- m$validation$PRESS  # response x component x shrinkage
    tot <- apply(press, c(2, 3), sum)
    k <- which.min(tot)
    a <- (k - 1) %% dim(tot)[1] + 1
    s <- (k - 1) %/% dim(tot)[1] + 1
    B <- matrix(m$coefficients[, , a, s], nrow = ncol(X))
    list(selected = which(apply(B != 0, 1, any)) - 1, press = as.numeric(press),
         coef = as.numeric(t(B)))
  },
  shaving = {
    # Integer segments: random cvsegments, or the "consecutive" ones when the
    # native side passes the matching fold_ids.
    r <- if (isTRUE(p$consecutive)) {
      shaving(y, X, ncomp = p$n_components, method = p$method, prop = p$prop,
              min.left = p$min_left, comp.type = p$comp_type, validation = "CV",
              segments = p$n_segments, type = "consecutive")
    } else {
      shaving(y, X, ncomp = p$n_components, method = p$method, prop = p$prop,
              min.left = p$min_left, comp.type = p$comp_type, validation = "CV",
              segments = p$n_segments)
    }
    list(selected = r$variables[[r$min.red + 1L]] - 1, rmse_by_step = r$error,
         components_by_step = r$comps, retained_counts = r$nvar,
         best_step = r$min.red, best_rmse = r$min.error)
  },
  t2 = {
    # The calibration/test split of the native role (bve_pls's convention):
    # the first floor(n ratio) rows of sample(n) calibrate, the others test.
    K <- floor(nrow(X) * p$ratio)
    cal <- sample(nrow(X))[seq_len(K)]
    .state$charts <- list()
    r <- T2_pls(y[cal], X[cal, , drop = FALSE], y[-cal], X[-cal, , drop = FALSE],
                ncomp = p$n_components, alpha = p$alpha_thresholds)
    R <- .state$R
    list(selected = sort(r$mv[["min. error"]]) - 1,
         selected_indices_min_set = sort(r$mv[["min. set"]]) - 1,
         t2_scores = if (length(.state$charts)) as.numeric(.state$charts[[1]]$t2),
         ucl_by_alpha = vapply(.state$charts, function(ch) ch$ucl, numeric(1)),
         rmse_train_by_alpha = if (!is.null(R)) unname(R[, "RMSE train"]),
         rmse_by_alpha = if (!is.null(R)) unname(R[, "RMSE test"]),
         components_by_alpha = if (!is.null(R)) unname(R[, "ncomp"]),
         selected_counts = if (!is.null(R)) unname(R[, "nvar"]),
         best_rmse = r$mR["min. error", "RMSE test"],
         min_set_rmse = r$mR["min. set", "RMSE test"])
  },
  wvc_threshold = {
    r <- WVC_pls(y, X, ncomp = p$n_components, normalize = p$normalize,
                 threshold = p$threshold)
    W <- r$W
    # One joint sign per component: the largest |weight| is positive.
    signs <- sign(W[cbind(apply(abs(W), 2, which.max), seq_len(ncol(W)))])
    list(selected = which(rowSums(W != 0) > 0) - 1,
         weights_w = as.numeric(t(sweep(W, 2, signs, "*"))),
         loadings_p = as.numeric(t(sweep(r$P, 2, signs, "*"))),
         y_loadings_q = as.numeric(sweep(r$Q, 2, signs, "*")),
         wvc_scores = as.numeric(t(r$WVC)),
         final_scores = as.numeric(r$WVC[, ncol(r$WVC)]))
  },
  mcuve = {
    r <- mcuve_pls(y, X, ncomp = p$n_components, N = p$n_repeats, ratio = p$ratio)
    list(selected = r$mcuve.selection - 1)
  },
  stop("unknown method ", d$method))

# Timing: the published call alone, in process, with its own seeded stream and
# no recording (the traces below are installed afterwards).
reps <- if (is.null(d$time_repeats)) 0L else as.integer(d$time_repeats)
elapsed_ms <- numeric(0)
for (rep in seq_len(reps + (reps > 0))) {  # the first call is a discarded warm-up
  set.seed(d$seed)
  started <- Sys.time()
  invisible(run_once())
  if (rep > 1L) {
    elapsed_ms <- c(elapsed_ms, 1000 * as.numeric(difftime(Sys.time(), started, units = "secs")))
  }
}

suppressMessages({
  trace("sample", exit = quote(.rec_push("sample", returnValue())), print = FALSE,
        where = baseenv())
  trace("runif", exit = quote(.rec_push("runif", returnValue())), print = FALSE,
        where = asNamespace("stats"))
  trace("rnorm", exit = quote(.rec_push("rnorm", returnValue())), print = FALSE,
        where = asNamespace("stats"))
  trace("bve_pls", exit = quote(.grab(Pg = Pg)), print = FALSE)
  trace("rep_pls", exit = quote(.grab(prob = selection.prob)), print = FALSE)
  trace("T2_pls", exit = quote(.grab(R = R)), print = FALSE)
  trace("t2_calc", exit = quote(.state$charts[[length(.state$charts) + 1L]] <- returnValue()),
        print = FALSE, where = asNamespace("plsVarSel"))
})

set.seed(d$seed)
res <- run_once()
writeLines(toJSON(list(result = res, calls = .rec$calls, elapsed_ms = I(elapsed_ms),
                       versions = list(plsVarSel = as.character(packageVersion("plsVarSel")),
                                       pls = as.character(packageVersion("pls")),
                                       R = as.character(getRversion()))),
                  digits = NA, auto_unbox = TRUE), args[2])
