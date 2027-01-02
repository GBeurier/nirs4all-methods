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
