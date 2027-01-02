# Live, results-only checks. Rscript mixed_inference.R [native-test-binary]
# Package datasets stay in this process and a transient pipe to the test.
suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(sommer))
options(digits = 16)
print(R.version.string)
for (pkg in c("lme4", "nlme", "sommer", "stats", "MASS")) {
  print(c(pkg, packageDescription(pkg)$Version, packageDescription(pkg)$License))
}
binary <- commandArgs(trailingOnly = TRUE)
compare <- function(data, formula, fixed, theta = NULL) {
  model <- lmer(formula, data, control = lmerControl(
    optimizer = "bobyqa", optCtrl = list(rhoend = 1e-10)
  ))
  X <- model.matrix(fixed, data)
  v <- c(VarCorr(model)$a[1], VarCorr(model)$b[1], sigma(model)^2)
  l <- as.numeric(logLik(model))
  print(c(l, v, fixef(model)))
  V <- v[1] * outer(data$a, data$a, "==") + v[2] * outer(data$b, data$b, "==") +
    diag(v[3], nrow(data))
  C <- solve(crossprod(X, solve(V, X)))
  stopifnot(max(abs(C - as.matrix(vcov(model)))) < 1e-8)
  if (!is.null(theta)) {
    print(theta)
    stopifnot(max(abs(theta - v) / pmax(1, v)) < 1e-5)
  }
  # Marginal predictions for the first two levels of a at the same
  # reference grid. Full prediction error covariance, including fixed effects.
  J <- solve(V)
  H <- v[1] * outer(1:2, as.integer(data$a), "==")
  L <- rbind(colMeans(X), colMeans(X))
  A <- L - H %*% J %*% X
  pev <- diag(v[1], 2) - H %*% J %*% t(H) + A %*% C %*% t(A)
  pred <- drop(L %*% fixef(model)) + ranef(model)$a[1:2, 1]
  if (length(binary)) {
    values <- c(nrow(X), ncol(X), nlevels(data$a), nlevels(data$b),
                as.numeric(data$a) - 1, as.numeric(data$b) - 1, t(X), data$y,
                l, v, fixef(model), C, pred, pev)
    status <- system2(binary, "reference", input = sprintf("%.17g", values))
    stopifnot(status == 0)
  }
}
i <- 0:182
a <- factor(i %% 9)
b <- factor((i %/% 9) %% 7)
x <- sin(i * 0.8)
y <- 3 + x / 4 + sin(as.numeric(a)) + cos(2 * as.numeric(b)) + cos(i * 1.7) / 2
crossed <- data.frame(y, a, b, x)
control <- mmes_control(
  formulation = "henderson",
  convergence = list(maxIters = 100, likelihoodTol = 1e-11, parameterTol = 1e-10),
  diagnostics = list(verbose = FALSE, dateWarning = FALSE)
)
s <- mmes(y ~ x, random = ~ a + b, data = crossed, control = control)
compare(crossed, y ~ x + (1 | a) + (1 | b), ~ x, as.numeric(unlist(s$theta)))

b <- interaction(a, i %% 4)
y <- 3 + x / 4 + sin(as.numeric(a)) + cos(2 * as.numeric(b)) + sin(i * 1.7) / 2
nested <- data.frame(y, a, b, x)
model <- nlme::lme(y ~ x, random = ~ 1 | a / b, data = nested,
                   control = nlme::lmeControl(tolerance = 1e-10))
compare(nested, y ~ x + (1 | a) + (1 | b), ~ x,
        as.numeric(nlme::VarCorr(model)[c(2, 4, 5), "Variance"]))
o <- MASS::oats
o$y <- o$Y
o$a <- o$B
o$b <- interaction(o$B, o$V)
o$N <- factor(o$N, ordered = FALSE)
compare(o, y ~ V * N + (1 | a) + (1 | b), ~ V * N)
stopifnot(identical(rank(-c(2, 1, 2, 3), ties.method = "min"), c(2L, 4L, 2L, 1L)))
panels <- expand.grid(1:2, 3:5)
j <- outer(1:6, 1:6, Vectorize(function(i, j) {
  a <- unlist(panels[i, ])
  b <- unlist(panels[j, ])
  length(intersect(a, b)) / length(union(a, b))
}))
stopifnot(abs(mean(j) - 1 / 3) < 1e-14)
