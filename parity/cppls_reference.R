# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#
# Reference values of R pls::cppls (lower = upper = gamma) for models.pls.cppls.
# cppls does not centre the responses in its canonical step. With several
# responses, `as_given` is cppls(Y) and `centered` is cppls on centred responses.
# Run with R 4 and the packages pls 2.8.5 and jsonlite:
#   Rscript parity/cppls_reference.R parity/fixtures/cppls_gamma_v1.json
suppressMessages(library(pls))
stopifnot(packageVersion("pls") == "2.8.5")
out <- commandArgs(trailingOnly = TRUE)[1]
RNGversion("4.0.0")
set.seed(20261224)

simulated <- function(n, p, new = 5) {
  rows <- n + new
  X <- matrix(rnorm(rows * 4), rows) %*% matrix(rnorm(4 * p), 4) +
    0.3 * matrix(rnorm(rows * p), rows)
  X <- round(sweep(X, 2, seq(0.4, 2.5, length.out = p), "*") + 2, 4)
  Y <- X[, 1:4] %*% matrix(rnorm(12), 4) + matrix(rnorm(rows * 3), rows)
  Y <- round(Y + rep(c(5, 0, -2), each = rows), 4)
  train <- seq_len(n)
  list(X = X[train, ], Y = Y[train, ], X_new = X[-train, ], n_components = 4)
}
small_x <- matrix(c(1, 0, 2, 3, 2, 1, 0, 2, 3, 2, 1, 0, 4, 1, 3, 1, 5, 3, 2, 4,
                    6, 2, 4, 2, 7, 4, 1, 5, 8, 3, 5, 3), 8, byrow = TRUE)
small_y <- matrix(c(3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3), 8, byrow = TRUE)
designs <- list(
  tall = simulated(40, 9),
  wide = simulated(18, 45),
  small = list(X = small_x, Y = small_y, X_new = small_x[1:2, ] + 0.5, n_components = 2)
)

cases <- list()
for (name in names(designs)) {
  d <- designs[[name]]
  for (q in c(1, ncol(d$Y))) {
    for (gamma in c(0, 0.1, 0.3, 0.5, 0.8, 1)) {
      for (responses in c("as_given", if (q > 1) "centered")) {
        y <- d$Y[, seq_len(q), drop = FALSE]
        means <- if (responses == "centered") colMeans(y) else rep(0, q)
        train <- list(x = d$X, y = sweep(y, 2, means))
        fit <- cppls(y ~ x, ncomp = d$n_components, data = train, lower = gamma, upper = gamma)
        predicted <- predict(fit, list(x = d$X_new), ncomp = d$n_components)
        cases[[length(cases) + 1]] <- list(
          design = name, n_targets = q, gamma = gamma, responses = responses,
          coefficients = matrix(fit$coefficients[, , d$n_components], ncol(d$X)),
          predictions = sweep(matrix(predicted, nrow(d$X_new)), 2, means, "+")
        )
      }
    }
  }
}
writeLines(jsonlite::toJSON(
  list(schema = "cppls_gamma_v1", generator = "parity/cppls_reference.R",
       reference = "R pls::cppls(lower = gamma, upper = gamma)",
       versions = list(R = as.character(getRversion()), "R pls" = "2.8.5"),
       designs = designs, cases = cases),
  auto_unbox = TRUE, digits = I(17)), out)
