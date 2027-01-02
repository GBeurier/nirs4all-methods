test_that("a labelled mixed fit and a foreign N4ME give the same inference", {
  d <- data.frame(y = c(1,2,3,4,5,6,8,9,10,12,13,14), g = rep(LETTERS[1:4], each = 3))
  check <- function(fit) {
    out <- predict(fit, classify = "g")
    expect_equal(out$pvals$level, LETTERS[1:4])
    expect_equal(out$pvals$predicted.value[1], 2.07636363636364)
    expect_equal(out$sed[2,1], 0.81053667219299)
    expect_equal(vpredict(fit, h2 ~ V1 / (V1 + V2))$Estimate, 271 / 283)
  }
  fit <- n4m_mixed_model(fixed = y ~ 1, random = ~ g, data = d)
  check(fit)
  check(n4m_estimator_import(n4m_estimator_export(fit)))
  K <- diag(4)
  dimnames(K) <- rep(list(rev(LETTERS[1:4])), 2)
  check(n4m_mixed_model(y ~ 1, ~ vm(g, K), data = d))
  path <- Sys.getenv("N4M_MIXED_STATE")
  if (nzchar(path)) check(n4m_estimator_import(readBin(path, "raw", file.size(path))))
})

test_that("a contrast can name a vector in its formula environment", {
  d <- data.frame(Y = c(3, 5, 6, 8, 8, 10, 12, 12), N = gl(4, 2))
  L <- c(3, 1, -1, -3)
  m <- n4m_mixed_model(Y ~ C(N, L), data = d)
  ref <- lm(d$Y ~ L[as.integer(d$N)])
  expect_equal(as.numeric(n4m_fit_result(m)$blue), unname(coef(ref)))
  expect_error(n4m_mixed_model(Y ~ N, data = d, weights = "absent"), "weights")
  ran <- FALSE
  expect_error(n4m_mixed_model(Y ~ system(ran <- TRUE), data = d), "unknown function")
  expect_false(ran)
})

test_that("a missing trait leaves the other measurement available", {
  d <- data.frame(g = rep(LETTERS[1:4], each = 4),
                  a = c(1,2,3,5,4,5,7,6,8,9,10,10,10,11,13,14),
                  b = c(4,NA,6,7,5,6,7,6,7,9,10,9,11,12,13,12))
  v <- c(2, 0.5, 1.3, 1, 0.3, 0.8)
  fit <- n4m_mixed_model(cbind(a,b) ~ trait, ~ us(trait):g, ~ units:us(trait),
                         data = d, lower = v, upper = v)
  check <- function(model) {
    out <- predict(model, classify = "g:trait")
    expect_equal(out$mean[1], 3.2743191869999486, tolerance = 1e-11)
    expect_equal(out$std_error[1], 0.4786443434262155, tolerance = 1e-11)
    expect_equal(vpredict(model, e ~ V5)$Estimate, 1)
  }
  check(fit)
  check(n4m_estimator_import(n4m_estimator_export(fit)))
  path <- Sys.getenv("N4M_TRAIT_STATE")
  if (nzchar(path)) check(n4m_estimator_import(readBin(path, "raw", file.size(path))))
})

test_that("a spline takes its knots from knot.points", {
  d <- data.frame(x = c(118, 484, 664, 1004, 1231, 1372, 1582),
                  y = c(30, 58, 87, 115, 120, 142, 145))
  v <- c(0.09102007, 1) * 49.15204735
  fit <- function(...) n4m_mixed_model(y ~ x, ~spl(x), data = d, lower = v, upper = v, ...)
  few <- fit(knot.points = list(x = c(118, 800, 1582)))
  # One inner knot leaves one random coefficient, the scaled value of its curve.
  h <- diff((c(118, 800, 1582) - 118) * 9 / (1582 - 118))
  q <- c(1 / h[1], -sum(1 / h), 1 / h[2])
  B <- splinefun(c(118, 800, 1582), q / sum(q^2), method = "natural")(d$x) * sqrt(sum(h) / 3)
  V <- v[1] * tcrossprod(B) + v[2] * diag(7)
  X <- cbind(1, d$x)
  P <- solve(V)
  r <- d$y - X %*% solve(t(X) %*% P %*% X, t(X) %*% P %*% d$y)
  ll <- -(5 * log(2 * pi) + log(det(V)) + log(det(t(X) %*% P %*% X)) + t(r) %*% P %*% r) / 2
  expect_equal(n4m_fit_result(few)$likelihood, drop(ll), tolerance = 1e-9)
  expect_false(isTRUE(all.equal(n4m_fit_result(fit())$likelihood, drop(ll), tolerance = 1e-6)))
  expect_error(fit(knot.points = list(z = 1:3)), "knot.points")
})
