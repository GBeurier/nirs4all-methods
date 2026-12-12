# Run an R plsVarSel selector with its random calls recorded.
#
#   Rscript record_plsvarsel.R <input.json> <output.json>
#
# The input holds method (bve, rep, ipw, st, or the secondary mcuve), X, y,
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
})

set.seed(d$seed)
res <- run_once()
writeLines(toJSON(list(result = res, calls = .rec$calls, elapsed_ms = I(elapsed_ms),
                       versions = list(plsVarSel = as.character(packageVersion("plsVarSel")),
                                       pls = as.character(packageVersion("pls")),
                                       R = as.character(getRversion()))),
                  digits = NA, auto_unbox = TRUE), args[2])
