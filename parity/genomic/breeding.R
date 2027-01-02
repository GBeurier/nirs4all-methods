# Live references, estimates only. No package data is redistributed.
suppressPackageStartupMessages(library(n4m))
suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(sommer))
options(digits = 12)
for (pkg in c("lme4", "nlme", "sommer")) print(c(pkg, packageDescription(pkg)$Version))
scaled <- function(a, b) max(abs(drop(a) - drop(b)) / pmax(1, abs(drop(b))))
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])),
                 "stock_fits.R"))
sc <- hybrid_control()
slopes <- function() {
  d <- as.data.frame(sleepstudy)
  ctl <- lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-10))
  for (reml in c(TRUE, FALSE)) {
    fit <- n4m_mixed_model(Reaction ~ Days, ~ Subject + Days:Subject, data = d, reml = reml)
    native <- n4m_fit_result(fit)
    l <- lmer(Reaction ~ Days + (1 | Subject) + (0 + Days | Subject),
              d, REML = reml, control = ctl)
    var <- c(vapply(VarCorr(l), function(x) x[1], 0), sigma(l)^2)
    pred <- n4m_estimator_query(fit, "predict", factors = d["Subject"], covariates = d["Days"])
    delta <- c(lme4 = scaled(native$variance, var), means = scaled(pred$mean, fitted(l)),
               loglik = abs(native$likelihood - as.numeric(logLik(l))) / df.residual(l))
    print(delta)
    stopifnot(max(delta) < 1e-5, delta["loglik"] < 1e-7)
  }
  set.seed(12)
  data <- expand.grid(g = factor(1:24), site = factor(c("A", "B")), rep = 1:6)
  n <- nrow(data)
  data$x <- rnorm(n)
  data$y <- with(data, 10 + 3*x + rnorm(24, sd=2)[g] + rnorm(n, sd=c(.7,1.6)[site]))
  fit <- n4m_mixed_model(y ~ x, ~ g, ~ dsum(~ units | site), data = data)
  ref <- nlme::lme(y ~ x, random = ~1 | g, weights = nlme::varIdent(form = ~1 | site),
    data = data, control = nlme::lmeControl(tolerance = 1e-10, msTol = 1e-12, niterEM = 200))
  v <- c(as.numeric(nlme::VarCorr(ref)[1,1]), sigma(ref)^2 *
         coef(ref$modelStruct$varStruct, unconstrained = FALSE, allCoef = TRUE)[c("A","B")]^2)
  err <- scaled(n4m_fit_result(fit)$variance[1:3],v)
  print(c(nlme = err))
  stopifnot(err < 1e-5)
}
slopes()
hybrid <- function() {
  set.seed(375)
  markers <- function(n) matrix(2 * rbinom(n*30, 1, .45), n)
  A <- markers(8)
  B <- markers(7)
  h <- expand.grid(i = seq_len(nrow(A)), j = seq_len(nrow(B)), r = 1:4)
  X <- cbind(A[h$i,], B[h$j,])
  design <- parent_design(A, B, h)
  m <- design$m
  f <- design$f
  s <- design$s
  h$y <- drop(20 + m %*% rnorm(ncol(m)) + f %*% rnorm(ncol(f)) +
              s %*% rnorm(ncol(s), sd=.5) + rnorm(nrow(h)))
  test <- h$i == 1 & h$j == 1
  native <- n4m_estimator_fit(n4m_hybrid_gblup(), X[!test,], h$y[!test],
    factors = list(mother=paste0("M", h$i[!test]), father=paste0("F", h$j[!test])))
  ref <- hybrid_stock(h, m, f, s, test, sc)
  err <- c(sommer = scaled(n4m_fit_result(native)$variance, ref$variance),
           held_out = scaled(predict(native, X[test,]), ref$mean))
  print(err)
  stopifnot(max(err) < 1e-5)
}
hybrid()

diallel <- function() {
  set.seed(379)
  M <- matrix(2 * rbinom(8*40, 1, .5), 8)
  h <- expand.grid(i = 1:8, j = 1:8, r = 1:3)
  h <- h[h$i != h$j,]
  z <- diallel_design(M, h)
  h$y <- drop(5 + z$general %*% rnorm(ncol(z$general)) + z$specific %*% rnorm(ncol(z$specific), sd=.9) +
              z$reciprocal %*% rnorm(ncol(z$reciprocal), sd=.8) + rnorm(nrow(h)))
  test <- h$i == 1 & h$j == 2
  X <- cbind(M[h$i,], M[h$j,])
  native <- n4m_estimator_fit(n4m_hybrid_gblup(pools = "shared", reciprocal = "general"),
    X[!test,], h$y[!test], factors = list(mother=paste0("P", h$i[!test]), father=paste0("P", h$j[!test])))
  ref <- hybrid_stock(h, z$general, z$specific, z$reciprocal, test, sc)
  print(ref$variance)
  err <- c(sommer = scaled(n4m_fit_result(native)$variance, ref$variance),
           held_out = scaled(predict(native, X[test,]), ref$mean))
  print(err)
  stopifnot(min(ref$variance) > 1e-3, max(err) < 1e-5)
}
diallel()
