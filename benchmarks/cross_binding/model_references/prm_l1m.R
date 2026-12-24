# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# chemometrics::prm(opt = "l1m", usesvd = FALSE) with an L1 median exact to rounding.
# pcaPP::l1median stops at 1e-8 in absolute terms, which is too loose for the
# equivalence budget: Newton steps on the same sum of distances finish it. It also
# stops with an error on one column, where the L1 median is the median, so stock
# prm cannot fit one component. With recycled = FALSE each score loses its own
# median; the stock line `dt <- T - mt` repeats the medians in column-major order.
prm_l1m <- function(X, y, a, fairct, recycled) {
  l1median <- function(X) {
    if (ncol(X) == 1L) return(median(X))
    m <- pcaPP::l1median(X)
    for (step in 1:4) {
      d <- sweep(X, 2L, m, "-")
      r <- sqrt(rowSums(d^2))
      m <- m + solve(diag(sum(1 / r), ncol(X)) - crossprod(d / r^1.5), colSums(d / r))
    }
    m
  }
  code <- deparse(chemometrics::prm)
  line <- grep("dt <- T - mt", code, fixed = TRUE)
  stopifnot(length(line) == 1L)
  if (!recycled) code[line] <- "dt <- sweep(T, 2L, mt)"
  prm <- eval(parse(text = code), list2env(list(l1median = l1median), parent = asNamespace("chemometrics")))
  fit <- prm(X, y, a = a, fairct = fairct, opt = "l1m", usesvd = FALSE)
  if (recycled) {  # the stock function, within its own stopping error
    stock <- chemometrics::prm(X, y, a = a, fairct = fairct, opt = "l1m", usesvd = FALSE)
    stopifnot(max(abs(stock$coef - fit$coef)) <= 1e-6 * max(abs(fit$coef)))
  }
  fit
}
